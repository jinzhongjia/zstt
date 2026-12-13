//! ZSTT Pack (`.zpack`) single-file model container.
//!
//! The format is deliberately simple and mmap friendly: a fixed-size header,
//! fixed-size tensor/blob directories, then 64-byte aligned raw tensor payloads.
//! There is no general-purpose compression layer because compressed weights
//! cannot be used in place from a memory map.  Size reduction comes from the
//! tensor encoding itself (normally q4_0 or q8_0), so low-end machines can use
//! the file directly without a whole-model decompression pass.

const std = @import("std");
const dt = @import("dtype.zig");
const gguf = @import("gguf.zig");

pub const magic = "ZSTTPK01";
pub const version: u32 = 1;
pub const header_size: u64 = 64;
pub const tensor_entry_size: u64 = 176;
pub const blob_entry_size: u64 = 128;
pub const tensor_name_max: usize = 111;
pub const blob_name_max: usize = 63;
pub const max_tensors: usize = 100_000;
pub const max_blobs: usize = 4096;
pub const max_ndim: usize = 4;
pub const payload_alignment: u64 = 64;
pub const flag_crc32: u32 = 1;

pub const LoadError = dt.LoadError;

pub const QuantMode = enum {
    f32,
    f16,
    bf16,
    q8_0,
    q4_0,

    pub fn targetDtype(self: QuantMode) dt.DType {
        return switch (self) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q8_0 => .q8_0,
            .q4_0 => .q4_0,
        };
    }
};

/// Match `text` against a small shell-style glob language containing only
/// literal bytes, `?` (one byte) and `*` (zero or more bytes).  Tensor names
/// are ASCII in practice, but the matcher deliberately operates on bytes so it
/// remains deterministic for any future UTF-8 names.
pub fn globMatch(pattern: []const u8, text: []const u8) bool {
    var p: usize = 0;
    var t: usize = 0;
    var star: ?usize = null;
    var star_text: usize = 0;
    while (t < text.len) {
        if (p < pattern.len and (pattern[p] == '?' or pattern[p] == text[t])) {
            p += 1;
            t += 1;
        } else if (p < pattern.len and pattern[p] == '*') {
            star = p;
            p += 1;
            star_text = t;
        } else if (star) |sp| {
            p = sp + 1;
            star_text += 1;
            t = star_text;
        } else {
            return false;
        }
    }
    while (p < pattern.len and pattern[p] == '*') p += 1;
    return p == pattern.len;
}

pub fn matchesAnyGlob(patterns: []const []const u8, text: []const u8) bool {
    for (patterns) |pattern| {
        if (globMatch(pattern, text)) return true;
    }
    return false;
}

pub const TensorWrite = struct {
    name: []const u8,
    shape: []const usize,
    view: dt.TensorView,
    dtype: dt.DType,
};

pub const BlobWrite = struct {
    name: []const u8,
    bytes: []const u8,
};

pub const TensorInfo = struct {
    name: []const u8,
    dtype: dt.DType,
    shape: [max_ndim]usize,
    ndim: usize,
    bytes: []const u8,
    crc32: u32,
};

pub const BlobInfo = struct {
    name: []const u8,
    bytes: []const u8,
    crc32: u32,
};

pub const Parsed = struct {
    tensors: []TensorInfo,
    blobs: []BlobInfo,
    file_size: u64,

    pub fn blob(self: *const Parsed, name: []const u8) ?[]const u8 {
        for (self.blobs) |b| {
            if (std.mem.eql(u8, b.name, name)) return b.bytes;
        }
        return null;
    }
};

fn dtypeFromTag(tag: u32) ?dt.DType {
    return switch (tag) {
        0 => .f32,
        1 => .f16,
        2 => .q4_0,
        8 => .q8_0,
        12 => .q4_k,
        30 => .bf16,
        else => null,
    };
}

fn dtypeTag(dtype: dt.DType) ?u32 {
    return switch (dtype) {
        .f32 => 0,
        .f16 => 1,
        .q4_0 => 2,
        .q8_0 => 8,
        .q4_k => 12,
        .bf16 => 30,
        else => null,
    };
}

fn checkedNumel(shape: []const usize) LoadError!usize {
    if (shape.len == 0) return error.DimensionMismatch;
    var n: usize = 1;
    for (shape) |d| {
        if (d == 0) return error.DimensionMismatch;
        const p = @mulWithOverflow(n, d);
        if (p[1] != 0) return error.ShapeOverflow;
        n = p[0];
    }
    return n;
}

pub fn encodedLen(dtype: dt.DType, numel: usize) LoadError!usize {
    if (dtype.blockInfo()) |bi| {
        if (numel % bi.elems != 0) return error.DimensionMismatch;
        const blocks = numel / bi.elems;
        const p = @mulWithOverflow(blocks, bi.bytes);
        if (p[1] != 0) return error.ShapeOverflow;
        return p[0];
    }
    const esz: usize = switch (dtype) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return error.UnsupportedDtype,
    };
    const p = @mulWithOverflow(numel, esz);
    if (p[1] != 0) return error.ShapeOverflow;
    return p[0];
}

fn alignForward(v: u64) u64 {
    return (v + payload_alignment - 1) & ~(payload_alignment - 1);
}

fn validName(name: []const u8, max_len: usize) bool {
    return name.len > 0 and name.len <= max_len and std.mem.indexOfScalar(u8, name, 0) == null;
}

fn readName(raw: []const u8) LoadError![]const u8 {
    const end = std.mem.indexOfScalar(u8, raw, 0) orelse return error.InvalidHeader;
    if (end == 0) return error.InvalidHeader;
    for (raw[end..]) |b| if (b != 0) return error.InvalidHeader;
    return raw[0..end];
}

fn writeNameField(dst: []u8, name: []const u8) void {
    @memset(dst, 0);
    @memcpy(dst[0..name.len], name);
}

fn writeTensorEntry(dst: []u8, name: []const u8, dtype: dt.DType, shape: []const usize, offset: u64, size: u64, crc: u32) LoadError!void {
    if (dst.len != tensor_entry_size or shape.len == 0 or shape.len > max_ndim) return error.InvalidHeader;
    @memset(dst, 0);
    writeNameField(dst[0..112], name);
    std.mem.writeInt(u32, dst[112..116], dtypeTag(dtype) orelse return error.UnsupportedDtype, .little);
    std.mem.writeInt(u32, dst[116..120], @intCast(shape.len), .little);
    for (0..max_ndim) |i| {
        if (i < shape.len and shape[i] > std.math.maxInt(u32)) return error.ShapeOverflow;
        const d: u32 = if (i < shape.len) @intCast(shape[i]) else 0;
        std.mem.writeInt(u32, dst[120 + i * 4 ..][0..4], d, .little);
    }
    std.mem.writeInt(u64, dst[136..144], offset, .little);
    std.mem.writeInt(u64, dst[144..152], size, .little);
    std.mem.writeInt(u32, dst[152..156], crc, .little);
}

fn writeBlobEntry(dst: []u8, name: []const u8, offset: u64, size: u64, crc: u32) void {
    @memset(dst, 0);
    writeNameField(dst[0..64], name);
    std.mem.writeInt(u64, dst[64..72], offset, .little);
    std.mem.writeInt(u64, dst[72..80], size, .little);
    std.mem.writeInt(u32, dst[80..84], crc, .little);
}

fn writeHeader(sw: *gguf.StreamWriter, tensor_count: u32, blob_count: u32, data_offset: u64, file_size: u64) LoadError!void {
    var h: [header_size]u8 = @splat(0);
    @memcpy(h[0..8], magic);
    std.mem.writeInt(u32, h[8..12], version, .little);
    std.mem.writeInt(u32, h[12..16], flag_crc32, .little);
    std.mem.writeInt(u32, h[16..20], tensor_count, .little);
    std.mem.writeInt(u32, h[20..24], blob_count, .little);
    std.mem.writeInt(u64, h[24..32], header_size, .little);
    std.mem.writeInt(u64, h[32..40], data_offset, .little);
    std.mem.writeInt(u64, h[40..48], file_size, .little);
    try sw.writeAll(h[0..]);
}

fn encodeChunk(dtype: dt.DType, vals: []const f32, out: []u8) LoadError!usize {
    switch (dtype) {
        .f32 => {
            const need = vals.len * 4;
            if (out.len < need) return error.DimensionMismatch;
            for (vals, 0..) |v, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
            return need;
        },
        .f16 => {
            const need = vals.len * 2;
            if (out.len < need) return error.DimensionMismatch;
            for (vals, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], dt.f32ToF16(v), .little);
            return need;
        },
        .bf16 => {
            const need = vals.len * 2;
            if (out.len < need) return error.DimensionMismatch;
            for (vals, 0..) |v, i| {
                const bits: u32 = @bitCast(v);
                // Round-to-nearest-even before truncating the low 16 bits.
                const rounded = bits +% 0x7fff +% ((bits >> 16) & 1);
                std.mem.writeInt(u16, out[i * 2 ..][0..2], @intCast(rounded >> 16), .little);
            }
            return need;
        },
        .q8_0 => {
            if (vals.len % 32 != 0) return error.DimensionMismatch;
            const need = vals.len / 32 * 34;
            if (out.len < need) return error.DimensionMismatch;
            var oi: usize = 0;
            var i: usize = 0;
            while (i < vals.len) : (i += 32) {
                const block = vals[i..][0..32];
                var mx: f32 = 0;
                for (block) |v| mx = @max(mx, @abs(v));
                const scale: f32 = if (mx == 0) 0 else mx / 127.0;
                std.mem.writeInt(u16, out[oi..][0..2], dt.f32ToF16(scale), .little);
                oi += 2;
                const sf = dt.f16ToF32(dt.f32ToF16(scale));
                for (block) |v| {
                    const q: i32 = if (sf == 0) 0 else @intFromFloat(@round(v / sf));
                    const clamped = @max(-128, @min(127, q));
                    out[oi] = @bitCast(@as(i8, @intCast(clamped)));
                    oi += 1;
                }
            }
            return need;
        },
        .q4_0 => {
            if (vals.len % 32 != 0) return error.DimensionMismatch;
            const need = vals.len / 32 * 18;
            if (out.len < need) return error.DimensionMismatch;
            var oi: usize = 0;
            var i: usize = 0;
            while (i < vals.len) : (i += 32) {
                const block = vals[i..][0..32];
                var max_signed: f32 = 0;
                var max_abs: f32 = 0;
                for (block) |v| {
                    const av = @abs(v);
                    if (av > max_abs) {
                        max_abs = av;
                        max_signed = v;
                    }
                }
                // q4_0 stores signed nibbles in [-8, 7].  Choose the sign of
                // the scale from the largest-magnitude value, as in GGUF's
                // q4_0 encoding, so that extreme is exactly representable
                // instead of being clipped at the asymmetric +7 end.
                const scale: f32 = if (max_signed == 0) 0 else max_signed / -8.0;
                std.mem.writeInt(u16, out[oi..][0..2], dt.f32ToF16(scale), .little);
                oi += 2;
                const sf = dt.f16ToF32(dt.f32ToF16(scale));
                var packed_bytes: [16]u8 = @splat(0);
                for (block, 0..) |v, j| {
                    const q: i32 = if (sf == 0) 0 else @intFromFloat(@round(v / sf));
                    const clamped = @max(-8, @min(7, q));
                    const nib: u8 = @intCast(clamped + 8);
                    // GGUF q4_0 order: byte i holds element i in its low
                    // nibble and element i+16 in its high nibble.
                    if (j < 16) {
                        packed_bytes[j] |= nib;
                    } else {
                        packed_bytes[j - 16] |= nib << 4;
                    }
                }
                @memcpy(out[oi..][0..16], packed_bytes[0..]);
                oi += 16;
            }
            return need;
        },
        else => return error.UnsupportedDtype,
    }
}

fn payloadOffsets(alloc: std.mem.Allocator, count: usize, lens: []const usize, start: u64) LoadError![]u64 {
    const offs = try alloc.alloc(u64, count);
    var pos = start;
    for (lens, 0..) |len, i| {
        pos = alignForward(pos);
        offs[i] = pos;
        pos += len;
    }
    return offs;
}

/// Write a complete `.zpack` file.  Tensor payloads are converted in bounded
/// chunks; peak extra memory is the caller-provided scratch plus a small
/// encoded-chunk buffer, independent of model size.
pub fn writeFile(io: std.Io, alloc: std.mem.Allocator, out_path: []const u8, tensors: []const TensorWrite, blobs: []const BlobWrite, scratch: []f32) LoadError!void {
    if (tensors.len > max_tensors or blobs.len > max_blobs or scratch.len < 32) return error.InvalidHeader;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aalloc = arena.allocator();

    const tlens = try aalloc.alloc(usize, tensors.len);
    const shapes = try aalloc.alloc([]const usize, tensors.len);
    for (tensors, 0..) |t, i| {
        if (!validName(t.name, tensor_name_max)) return error.InvalidHeader;
        if (t.shape.len == 0 or t.shape.len > max_ndim) return error.DimensionMismatch;
        if (dtypeTag(t.dtype) == null) return error.UnsupportedDtype;
        const n = try checkedNumel(t.shape);
        if ((try t.view.numel()) != n) return error.DimensionMismatch;
        if (t.dtype.blockInfo() != null) {
            if (t.shape.len != 2 or t.shape[1] % 32 != 0) return error.DimensionMismatch;
        }
        tlens[i] = try encodedLen(t.dtype, n);
        shapes[i] = t.shape;
    }
    const blens = try aalloc.alloc(usize, blobs.len);
    for (blobs, 0..) |b, i| {
        if (!validName(b.name, blob_name_max)) return error.InvalidHeader;
        blens[i] = b.bytes.len;
    }

    const dir_end = header_size + tensor_entry_size * tensors.len + blob_entry_size * blobs.len;
    const data_start = alignForward(dir_end);
    const blob_offsets = try payloadOffsets(aalloc, blobs.len, blens, data_start);
    const tensor_start = if (blobs.len == 0) data_start else alignForward(blob_offsets[blobs.len - 1] + blens[blobs.len - 1]);
    const tensor_offsets = try payloadOffsets(aalloc, tensors.len, tlens, tensor_start);
    var file_size = data_start;
    if (tensors.len > 0) {
        file_size = alignForward(tensor_offsets[tensors.len - 1] + tlens[tensors.len - 1]);
    } else if (blobs.len > 0) {
        file_size = alignForward(blob_offsets[blobs.len - 1] + blens[blobs.len - 1]);
    }

    const f = std.Io.Dir.cwd().createFile(io, out_path, .{}) catch return error.InvalidHeader;
    defer f.close(io);
    var wbuf: [65536]u8 = undefined;
    var fw = f.writer(io, &wbuf);
    var sw = gguf.StreamWriter{ .w = &fw.interface };

    try writeHeader(&sw, @intCast(tensors.len), @intCast(blobs.len), data_start, file_size);
    for (tensors, 0..) |t, i| {
        var ent: [tensor_entry_size]u8 = undefined;
        try writeTensorEntry(ent[0..], t.name, t.dtype, shapes[i], tensor_offsets[i], tlens[i], 0);
        try sw.writeAll(ent[0..]);
    }
    for (blobs, 0..) |b, i| {
        var ent: [blob_entry_size]u8 = undefined;
        writeBlobEntry(ent[0..], b.name, blob_offsets[i], b.bytes.len, std.hash.Crc32.hash(b.bytes));
        try sw.writeAll(ent[0..]);
    }
    try sw.padToAlignment(payload_alignment);
    if (sw.pos != data_start) return error.InvalidHeader;

    for (blobs, 0..) |b, i| {
        if (sw.pos != blob_offsets[i]) return error.InvalidHeader;
        try sw.writeAll(b.bytes);
        try sw.padToAlignment(payload_alignment);
    }

    const crcs = try aalloc.alloc(u32, tensors.len);
    const enc_cap = try encodedLen(.f32, scratch.len);
    const enc = try aalloc.alloc(u8, enc_cap);
    for (tensors, 0..) |t, ti| {
        if (sw.pos != tensor_offsets[ti]) return error.InvalidHeader;
        var crc = std.hash.Crc32.init();
        var start: usize = 0;
        const total = try t.view.numel();
        while (start < total) {
            // Keep chunks block aligned so quantizers never split a 32-wide
            // quantization block across scratch fills.
            const chunk_len = @min(scratch.len - (scratch.len % 32), total - start);
            if (chunk_len == 0) return error.DimensionMismatch;
            const got = try gguf.fillF32Chunk(t.view, start, scratch[0..chunk_len]);
            if (got == 0) return error.DimensionMismatch;
            if (got % 32 != 0 and t.dtype.blockInfo() != null) return error.DimensionMismatch;
            const nenc = try encodeChunk(t.dtype, scratch[0..got], enc);
            crc.update(enc[0..nenc]);
            try sw.writeAll(enc[0..nenc]);
            start += got;
        }
        crcs[ti] = crc.final();
        try sw.padToAlignment(payload_alignment);
    }
    if (sw.pos != file_size) return error.InvalidHeader;
    try sw.flush();

    for (crcs, 0..) |crc, i| {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, b[0..4], crc, .little);
        const at = header_size + tensor_entry_size * i + 152;
        f.writePositionalAll(io, b[0..], at) catch return error.InvalidHeader;
    }
}

const Range = struct { off: u64, len: u64 };

fn rangeLess(_: void, a: Range, b: Range) bool {
    return a.off < b.off;
}

fn requireZeroPadding(bytes: []const u8) LoadError!void {
    for (bytes) |b| if (b != 0) return error.InvalidHeader;
}

fn checkRanges(ranges: []Range, bytes: []const u8, data_offset: u64) LoadError!void {
    std.mem.sort(Range, ranges, {}, rangeLess);
    var cursor = data_offset;
    for (ranges) |r| {
        if (r.len == 0) return error.InvalidHeader;
        const end = std.math.add(u64, r.off, r.len) catch return error.InvalidHeader;
        if (end > bytes.len or r.off < data_offset) return error.InvalidHeader;
        if (r.off % payload_alignment != 0) return error.InvalidHeader;
        if (r.off < cursor) return error.InvalidHeader;
        try requireZeroPadding(bytes[@intCast(cursor)..@intCast(r.off)]);
        cursor = end;
    }
    try requireZeroPadding(bytes[@intCast(cursor)..]);
}

/// Validate and parse a mmap'ed `.zpack` image, then insert tensor views into
/// `table`.  Tensor bytes are borrowed slices into `bytes`; they are zero-copy.
pub fn parseIntoTable(alloc: std.mem.Allocator, bytes: []const u8, table: anytype) LoadError!Parsed {
    if (bytes.len < header_size) return error.InvalidHeader;
    if (!std.mem.eql(u8, bytes[0..8], magic)) return error.InvalidHeader;
    if (dt.readU32(bytes[8..12]) != version) return error.UnsupportedFormat;
    const flags = dt.readU32(bytes[12..16]);
    if ((flags & flag_crc32) == 0 or (flags & ~flag_crc32) != 0) return error.InvalidHeader;
    for (48..header_size) |z| if (bytes[z] != 0) return error.InvalidHeader;
    const tensor_count: usize = dt.readU32(bytes[16..20]);
    const blob_count: usize = dt.readU32(bytes[20..24]);
    if (tensor_count == 0 or tensor_count > max_tensors or blob_count > max_blobs) return error.InvalidHeader;
    if (dt.readU64(bytes[24..32]) != header_size) return error.InvalidHeader;
    const data_offset = dt.readU64(bytes[32..40]);
    const stored_file_size = dt.readU64(bytes[40..48]);
    if (stored_file_size != bytes.len) return error.InvalidHeader;
    const dir_end = header_size + tensor_entry_size * tensor_count + blob_entry_size * blob_count;
    if (dir_end > bytes.len or data_offset != alignForward(dir_end) or data_offset > bytes.len) return error.InvalidHeader;

    var tensors = try alloc.alloc(TensorInfo, tensor_count);
    var blobs = try alloc.alloc(BlobInfo, blob_count);
    var ranges = try alloc.alloc(Range, tensor_count + blob_count);
    var seen_names = std.StringHashMap(void).init(alloc);
    defer seen_names.deinit();

    for (0..tensor_count) |i| {
        const base: usize = @intCast(header_size + tensor_entry_size * i);
        const ent = bytes[base..][0..tensor_entry_size];
        const name = try readName(ent[0..112]);
        const dtype = dtypeFromTag(dt.readU32(ent[112..116])) orelse return error.UnsupportedDtype;
        const ndim: usize = dt.readU32(ent[116..120]);
        if (ndim == 0 or ndim > max_ndim) return error.DimensionMismatch;
        var shape: [max_ndim]usize = .{ 0, 0, 0, 0 };
        for (0..ndim) |d| {
            const v = dt.readU32(ent[120 + d * 4 ..][0..4]);
            if (v == 0) return error.DimensionMismatch;
            shape[d] = v;
        }
        for (ndim..max_ndim) |d| {
            if (dt.readU32(ent[120 + d * 4 ..][0..4]) != 0) return error.InvalidHeader;
        }
        const n = try checkedNumel(shape[0..ndim]);
        if (dtype.blockInfo() != null and (ndim != 2 or shape[1] % 32 != 0)) return error.DimensionMismatch;
        const expect_len = try encodedLen(dtype, n);
        const off = dt.readU64(ent[136..144]);
        const size = dt.readU64(ent[144..152]);
        if (size != expect_len) return error.InvalidHeader;
        const end = std.math.add(u64, off, size) catch return error.InvalidHeader;
        if (off < data_offset or end > bytes.len) return error.InvalidHeader;
        if (seen_names.contains(name)) return error.InvalidHeader;
        seen_names.put(name, {}) catch return error.OutOfMemory;
        const crc = dt.readU32(ent[152..156]);
        if (dt.readU32(ent[156..160]) != 0) return error.InvalidHeader;
        for (160..176) |z| if (ent[z] != 0) return error.InvalidHeader;
        const view_bytes = bytes[@intCast(off)..@intCast(off + size)];
        const key = try alloc.dupe(u8, name);
        try table.put(key, .{ .bytes = view_bytes, .dtype = dtype, .shape = shape, .ndim = @intCast(ndim) });
        tensors[i] = .{ .name = key, .dtype = dtype, .shape = shape, .ndim = ndim, .bytes = view_bytes, .crc32 = crc };
        ranges[i] = .{ .off = off, .len = size };
    }

    for (0..blob_count) |i| {
        const base: usize = @intCast(header_size + tensor_entry_size * tensor_count + blob_entry_size * i);
        const ent = bytes[base..][0..blob_entry_size];
        const name = try readName(ent[0..64]);
        const off = dt.readU64(ent[64..72]);
        const size = dt.readU64(ent[72..80]);
        if (size == 0 or size > 64 * 1024 * 1024) return error.InvalidHeader;
        const end = std.math.add(u64, off, size) catch return error.InvalidHeader;
        if (off < data_offset or end > bytes.len) return error.InvalidHeader;
        if (seen_names.contains(name)) return error.InvalidHeader;
        seen_names.put(name, {}) catch return error.OutOfMemory;
        if (dt.readU32(ent[84..88]) != 0) return error.InvalidHeader;
        for (88..128) |z| if (ent[z] != 0) return error.InvalidHeader;
        const payload = bytes[@intCast(off)..@intCast(off + size)];
        blobs[i] = .{ .name = name, .bytes = payload, .crc32 = dt.readU32(ent[80..84]) };
        ranges[tensor_count + i] = .{ .off = off, .len = size };
    }
    try checkRanges(ranges, bytes, data_offset);
    return .{ .tensors = tensors, .blobs = blobs, .file_size = stored_file_size };
}

/// Check all payload CRC32/ISO-HDLC values.  This is intentionally separate
/// from parsing: normal model loading remains mmap fast and does not scan all
/// weights, while callers that distribute artifacts can explicitly verify them.
pub fn verifyPayloads(parsed: *const Parsed) bool {
    for (parsed.tensors) |t| {
        if (std.hash.Crc32.hash(t.bytes) != t.crc32) return false;
    }
    for (parsed.blobs) |b| {
        if (std.hash.Crc32.hash(b.bytes) != b.crc32) return false;
    }
    return true;
}

test "q4 encode matches dequantizer" {
    var vals: [32]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i)) - 15.5) * 0.03125;
    var enc: [18]u8 = undefined;
    const n = try encodeChunk(.q4_0, vals[0..], enc[0..]);
    try std.testing.expectEqual(@as(usize, 18), n);
    var dec: [32]f32 = undefined;
    dt.dequantQ4_0(enc[0..], dec[0..]);
    for (dec, vals) |got, src| {
        try std.testing.expect(@abs(got - src) <= 0.07);
    }
}

test "glob tensor name matching" {
    try std.testing.expect(globMatch("model.decoder.*.self_attn.*.weight", "model.decoder.layers.3.self_attn.v_proj.weight"));
    try std.testing.expect(!globMatch("model.decoder.*.self_attn.*.weight", "model.decoder.layers.3.encoder_attn.v_proj.weight"));
    try std.testing.expect(globMatch("layers.1?.feed_forward", "layers.16.feed_forward"));
    try std.testing.expect(!globMatch("layers.1?.feed_forward", "layers.1.feed_forward"));
    try std.testing.expect(globMatch("exact.name", "exact.name"));
    try std.testing.expect(!globMatch("exact.name", "xexact.name"));
    try std.testing.expect(matchesAnyGlob(&.{ "*.encoder_attn.*", "*.self_attn.*" }, "model.decoder.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(!matchesAnyGlob(&.{ "*.encoder_attn.*", "*.self_attn.*" }, "model.encoder.layers.0.mlp.weight"));
}
