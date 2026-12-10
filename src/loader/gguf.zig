const std = @import("std");
const builtin = @import("builtin");
const dt = @import("dtype.zig");
const st = @import("safetensors.zig");

pub const LoadError = dt.LoadError;

pub const max_kv: usize = 4096;
pub const max_tensors: usize = 100_000;
pub const max_string_bytes: usize = 16 * 1024 * 1024;
pub const max_ndim: usize = 4;

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    bf16 = 30,

    pub fn toDType(t: GgmlType) ?dt.DType {
        return switch (t) {
            .f32 => .f32,
            .f16 => .f16,
            .bf16 => .bf16,
            .q8_0 => .q8_0,
            .q4_0 => .q4_0,
            .q4_k => .q4_k,
            else => null,
        };
    }
};

pub const MetaValue = union(enum) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    float64: f64,
    uint64: u64,
    int64: i64,
    boolean: bool,
    string: []const u8,
    array: ArrayVal,
    pub const ArrayVal = struct {
        elem_type: u32,
        count: u64,
        strings: []const []const u8 = &.{},
        ints: []const i64 = &.{},
        first_int: i64 = 0,
        first_float: f64 = 0,
    };
    pub fn asInt(self: MetaValue) ?i64 {
        return switch (self) {
            .uint8 => |v| v,
            .int8 => |v| v,
            .uint16 => |v| v,
            .int16 => |v| v,
            .uint32 => |v| v,
            .int32 => |v| v,
            .int64 => |v| v,
            .uint64 => |v| if (v <= @as(u64, @intCast(std.math.maxInt(i64)))) @as(i64, @intCast(v)) else null,
            else => null,
        };
    }
    pub fn asFloat(self: MetaValue) ?f64 {
        return switch (self) {
            .float32 => |v| v,
            .float64 => |v| v,
            .uint8, .int8, .uint16, .int16, .uint32, .int32, .int64 => @floatFromInt(self.asInt().?),
            else => null,
        };
    }
    pub fn asString(self: MetaValue) ?[]const u8 {
        return if (self == .string) self.string else null;
    }
};

pub const Parsed = struct {
    meta: std.StringHashMap(MetaValue),
    alignment: u64 = 32,
    data_start: usize,
    version: u32,
    pub fn getMeta(self: Parsed, key: []const u8) ?MetaValue {
        return self.meta.get(key);
    }
};

const Reader = struct {
    b: []const u8,
    pos: usize = 0,
    alloc: std.mem.Allocator,
    version: u32,

    fn need(self: *Reader, n: usize) LoadError!void {
        if (self.pos +| n > self.b.len or n > self.b.len) return error.Truncated;
        if (self.pos > self.b.len) return error.Truncated;
    }
    fn u8v(self: *Reader) LoadError!u8 {
        try self.need(1);
        defer self.pos += 1;
        return self.b[self.pos];
    }
    fn u16v(self: *Reader) LoadError!u16 {
        try self.need(2);
        defer self.pos += 2;
        return dt.readU16(self.b[self.pos..]);
    }
    fn u32v(self: *Reader) LoadError!u32 {
        try self.need(4);
        defer self.pos += 4;
        return dt.readU32(self.b[self.pos..]);
    }
    fn u64v(self: *Reader) LoadError!u64 {
        try self.need(8);
        defer self.pos += 8;
        return dt.readU64(self.b[self.pos..]);
    }
    fn i32v(self: *Reader) LoadError!i32 {
        return @bitCast(try self.u32v());
    }
    fn f32v(self: *Reader) LoadError!f32 {
        return @bitCast(try self.u32v());
    }
    fn f64v(self: *Reader) LoadError!f64 {
        return @bitCast(try self.u64v());
    }
    fn str(self: *Reader) LoadError![]const u8 {
        const len64 = if (self.version >= 3) try self.u64v() else try self.u32v();
        if (len64 > max_string_bytes) return error.InvalidHeader;
        const len: usize = @intCast(len64);
        try self.need(len);
        defer self.pos += len;
        return self.b[self.pos .. self.pos + len];
    }
    fn count64(self: *Reader) LoadError!u64 {
        return if (self.version >= 3) try self.u64v() else try self.u32v();
    }
};

fn readMetaValue(r: *Reader, alloc: std.mem.Allocator) LoadError!MetaValue {
    const ty = try r.u32v();
    return switch (ty) {
        0 => .{ .uint8 = try r.u8v() },
        1 => .{ .int8 = @bitCast(try r.u8v()) },
        2 => .{ .uint16 = try r.u16v() },
        3 => .{ .int16 = @bitCast(try r.u16v()) },
        4 => .{ .uint32 = try r.u32v() },
        5 => .{ .int32 = try r.i32v() },
        6 => .{ .float32 = try r.f32v() },
        7 => .{ .boolean = (try r.u8v()) != 0 },
        10 => .{ .uint64 = try r.u64v() },
        11 => .{ .int64 = @bitCast(try r.u64v()) },
        12 => .{ .float64 = try r.f64v() },
        8 => .{ .string = try r.str() },
        9 => blk: {
            const elem_ty = try r.u32v();
            const cnt = try r.count64();
            if (cnt > 1_000_000) return error.InvalidHeader;
            var strings: []const []const u8 = &.{};
            var ints: []i64 = &.{};
            var first_int: i64 = 0;
            var first_float: f64 = 0;
            if (elem_ty == 8) {
                const arr = alloc.alloc([]const u8, @intCast(cnt)) catch return error.OutOfMemory;
                for (0..@as(usize, @intCast(cnt))) |i| arr[i] = try r.str();
                strings = arr;
            } else {
                const collect_ints = cnt <= 4096 and (elem_ty <= 5 or elem_ty == 10 or elem_ty == 11);
                if (collect_ints) ints = alloc.alloc(i64, @intCast(cnt)) catch return error.OutOfMemory;
                var i: u64 = 0;
                while (i < cnt) : (i += 1) {
                    const before = r.pos;
                    _ = before;
                    const width: usize = switch (elem_ty) {
                        0, 1, 7 => 1,
                        2, 3 => 2,
                        4, 5, 6 => 4,
                        10, 11, 12 => 8,
                        else => return error.InvalidHeader,
                    };
                    try r.need(width);
                    if (collect_ints) {
                        const idx: usize = @intCast(i);
                        ints[idx] = switch (elem_ty) {
                            0 => r.b[r.pos],
                            1 => @as(i8, @bitCast(r.b[r.pos])),
                            2 => dt.readU16(r.b[r.pos..]),
                            3 => @as(i16, @intCast(dt.readU16(r.b[r.pos..]))),
                            4 => dt.readU32(r.b[r.pos..]),
                            5 => dt.readI32(r.b[r.pos..]),
                            10 => blk10: {
                                const u = dt.readU64(r.b[r.pos..]);
                                break :blk10 if (u <= @as(u64, @intCast(std.math.maxInt(i64)))) @as(i64, @intCast(u)) else std.math.maxInt(i64);
                            },
                            11 => @bitCast(dt.readU64(r.b[r.pos..])),
                            else => unreachable,
                        };
                    }
                    if (i == 0) {
                        switch (elem_ty) {
                            0 => first_int = r.b[r.pos],
                            1 => first_int = @as(i8, @bitCast(r.b[r.pos])),
                            2 => first_int = dt.readU16(r.b[r.pos..]),
                            3 => first_int = @as(i16, @intCast(dt.readU16(r.b[r.pos..]))),
                            4 => first_int = dt.readU32(r.b[r.pos..]),
                            5 => first_int = dt.readI32(r.b[r.pos..]),
                            6 => first_float = @as(f64, @floatCast(@as(f32, @bitCast(dt.readU32(r.b[r.pos..]))))),
                            7 => first_int = if (r.b[r.pos] != 0) 1 else 0,
                            10 => first_int = blk10: {
                                const u = dt.readU64(r.b[r.pos..]);
                                break :blk10 if (u <= @as(u64, @intCast(std.math.maxInt(i64)))) @as(i64, @intCast(u)) else std.math.maxInt(i64);
                            },
                            11 => first_int = @bitCast(dt.readU64(r.b[r.pos..])),
                            12 => first_float = @bitCast(dt.readU64(r.b[r.pos..])),
                            else => unreachable,
                        }
                    }
                    r.pos += width;
                }
            }
            break :blk .{ .array = .{ .elem_type = elem_ty, .count = cnt, .strings = strings, .ints = ints, .first_int = first_int, .first_float = first_float } };
        },
        else => return error.UnsupportedFormat,
    };
}

pub fn loadGguf(alloc: std.mem.Allocator, file_bytes: []const u8, table: *st.TensorTable, out: *Parsed) LoadError!void {
    if (file_bytes.len < 24) return error.Truncated;
    if (!std.mem.eql(u8, file_bytes[0..4], "GGUF")) return error.InvalidHeader;
    var r = Reader{ .b = file_bytes, .alloc = alloc, .version = 0 };
    r.pos = 4;
    const version = try r.u32v();
    if (version != 2 and version != 3) return error.UnsupportedFormat;
    r.version = version;
    // GGUF spec order: tensor_count, then metadata_kv_count.
    const n_tensors = try r.count64();
    const n_kv = try r.count64();
    if (n_kv > max_kv or n_tensors > max_tensors) return error.InvalidHeader;

    var meta = std.StringHashMap(MetaValue).init(alloc);
    errdefer meta.deinit();
    var i: u64 = 0;
    while (i < n_kv) : (i += 1) {
        const key = try r.str();
        const val = try readMetaValue(&r, alloc);
        meta.put(key, val) catch return error.OutOfMemory;
    }
    var alignment: u64 = 32;
    if (meta.get("general.alignment")) |v| {
        if (v.asInt()) |ai| {
            if (ai <= 0 or ai > 4096) return error.InvalidHeader;
            alignment = @intCast(ai);
        }
    }

    const TensorInfo = struct { name: []const u8, ne: [max_ndim]u64, n_dims: u32, ty: u32, offset: u64 };
    const infos = alloc.alloc(TensorInfo, @intCast(n_tensors)) catch return error.OutOfMemory;
    defer alloc.free(infos);
    i = 0;
    while (i < n_tensors) : (i += 1) {
        const name = try r.str();
        const n_dims = try r.u32v();
        if (n_dims == 0 or n_dims > max_ndim) return error.InvalidHeader;
        var ne: [max_ndim]u64 = .{ 1, 1, 1, 1 };
        var d: u32 = 0;
        while (d < n_dims) : (d += 1) ne[d] = try r.count64();
        const ty = try r.u32v();
        const offset = try r.u64v();
        infos[@intCast(i)] = .{ .name = name, .ne = ne, .n_dims = n_dims, .ty = ty, .offset = offset };
    }
    const data_start_raw = r.pos;
    const aligned64 = ( @as(u64, @intCast(data_start_raw)) + alignment - 1) / alignment * alignment;
    if (aligned64 > file_bytes.len) return error.Truncated;
    const aligned: usize = @intCast(aligned64);

    var ti: usize = 0;
    while (ti < infos.len) : (ti += 1) {
        const info = infos[ti];
        const gtype: GgmlType = std.enums.fromInt(GgmlType, @as(u32, @intCast(info.ty))) orelse return error.UnsupportedDtype;
        const dtype = gtype.toDType() orelse return error.UnsupportedDtype;
        var shape: [4]usize = .{ 0, 0, 0, 0 };
        var d: u32 = 0;
        while (d < info.n_dims) : (d += 1) {
            const logical_idx = info.n_dims - 1 - d;
            const v = info.ne[d];
            if (v == 0 or v > std.math.maxInt(usize)) return error.DimensionMismatch;
            shape[logical_idx] = @intCast(v);
        }
        var view = dt.TensorView{
            .bytes = &.{},
            .dtype = dtype,
            .shape = shape,
            .ndim = @intCast(info.n_dims),
        };
        const n = try view.numel();
        const need_bytes: usize = blk: {
            if (dtype.blockInfo()) |bi| {
                if (n % bi.elems != 0) return error.DimensionMismatch;
                break :blk (n / bi.elems) * bi.bytes;
            }
            break :blk n * (dtype.elemSize() orelse return error.UnsupportedDtype);
        };
        const off_usize: usize = @intCast(info.offset);
        if (aligned +| off_usize +| need_bytes > file_bytes.len) return error.OffsetOutOfBounds;
        view.bytes = file_bytes[aligned + off_usize .. aligned + off_usize + need_bytes];
        const name_copy = alloc.dupe(u8, info.name) catch return error.OutOfMemory;
        try table.put(name_copy, view);
    }

    out.* = .{ .meta = meta, .alignment = alignment, .data_start = aligned, .version = version };
}


pub const WriteEntry = struct {
    name: []const u8,
    shape: []const usize,
    data: []const f32,
    quantize_q8_0: bool,

    pub fn isQuantized(self: WriteEntry) bool {
        return self.quantize_q8_0 and self.shape.len == 2;
    }
};

/// Metadata-only tensor description for the streaming writer: everything
/// needed to size the header and every tensor offset without holding any
/// tensor payload in memory.
pub const HeaderEntry = struct {
    name: []const u8,
    shape: []const usize,
    numel: usize,
    quantize_q8_0: bool,

    pub fn isQuantized(self: HeaderEntry) bool {
        return self.quantize_q8_0 and self.shape.len == 2;
    }

    /// On-disk payload size. Mirrors the historical in-memory writer
    /// exactly: q8_0 tensors store `(numel / 32) * 34` bytes (a 2-byte
    /// fp16 scale plus 32 int8 values per block), everything else stores
    /// raw little-endian f32 (`numel * 4`).
    pub fn byteLen(self: HeaderEntry) LoadError!u64 {
        if (self.isQuantized()) {
            if (self.numel % 32 != 0) return error.DimensionMismatch;
            return @intCast((self.numel / 32) * 34);
        }
        const r = @mulWithOverflow(self.numel, @as(usize, 4));
        if (r[1] != 0) return error.ShapeOverflow;
        return @intCast(r[0]);
    }

    pub fn fromWriteEntry(e: WriteEntry) HeaderEntry {
        return .{
            .name = e.name,
            .shape = e.shape,
            .numel = e.data.len,
            .quantize_q8_0 = e.quantize_q8_0,
        };
    }
};

/// Counting wrapper around `std.Io.Writer` so the streaming writer can
/// track the logical file position (the `Io.Writer` interface itself does
/// not expose a total). IO failures surface as `write_failed_error`:
/// `error.InvalidHeader` for file writers (matching the historical
/// file-writing call sites), or `error.OutOfMemory` when wrapping an
/// `Allocating` writer while building an in-memory image.
pub const StreamWriter = struct {
    w: *std.Io.Writer,
    pos: u64 = 0,
    write_failed_error: LoadError = error.InvalidHeader,

    pub fn writeAll(self: *StreamWriter, bytes: []const u8) LoadError!void {
        if (bytes.len == 0) return;
        self.w.writeAll(bytes) catch return self.write_failed_error;
        self.pos += @intCast(bytes.len);
    }

    pub fn flush(self: *StreamWriter) LoadError!void {
        self.w.flush() catch return self.write_failed_error;
    }

    pub fn padToAlignment(self: *StreamWriter, alignment: u64) LoadError!void {
        if (alignment <= 1) return;
        const rem = self.pos % alignment;
        if (rem == 0) return;
        var remaining: usize = @intCast(alignment - rem);
        const zeros: [64]u8 = @splat(0);
        while (remaining > 0) {
            const n = @min(remaining, zeros.len);
            try self.writeAll(zeros[0..n]);
            remaining -= n;
        }
    }

    /// Pad to the 32-byte tensor alignment the format requires before
    /// each tensor payload.
    pub fn beginTensor(self: *StreamWriter) LoadError!void {
        try self.padToAlignment(32);
    }

    pub fn writeU32Le(self: *StreamWriter, v: u32) LoadError!void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try self.writeAll(&b);
    }

    pub fn writeU64Le(self: *StreamWriter, v: u64) LoadError!void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        try self.writeAll(&b);
    }

    pub fn writeStr(self: *StreamWriter, s: []const u8) LoadError!void {
        try self.writeU64Le(@intCast(s.len));
        try self.writeAll(s);
    }
};

pub const MetaKV = struct { k: []const u8, v: i64 };
pub const MetaStr = struct { k: []const u8, v: []const u8 };
pub const MetaStrArray = struct { k: []const u8, values: []const []const u8 };

pub fn writeGguf(alloc: std.mem.Allocator, architecture: []const u8, extra_meta: []const MetaKV, entries: []const WriteEntry) LoadError![]u8 {
    return writeGgufMeta(alloc, architecture, extra_meta, &.{}, &.{}, entries);
}

pub fn writeGgufMeta(alloc: std.mem.Allocator, architecture: []const u8, extra_meta: []const MetaKV, str_metas: []const MetaStr, str_arrays: []const MetaStrArray, entries: []const WriteEntry) LoadError![]u8 {
    const headers = alloc.alloc(HeaderEntry, entries.len) catch return error.OutOfMemory;
    defer alloc.free(headers);
    for (entries, 0..) |e, idx| headers[idx] = HeaderEntry.fromWriteEntry(e);
    const offsets = try computeOffsets(alloc, headers);
    defer alloc.free(offsets);
    var aw: std.Io.Writer.Allocating = .init(alloc);
    errdefer aw.deinit();
    var sw = StreamWriter{ .w = &aw.writer, .write_failed_error = error.OutOfMemory };
    try writeHeader(&sw, architecture, extra_meta, str_metas, str_arrays, headers, offsets);
    for (entries) |e| {
        try sw.beginTensor();
        try writeWriteEntry(&sw, e);
    }
    try sw.flush();
    return aw.toOwnedSlice() catch return error.OutOfMemory;
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) / a * a;
}

/// Per-tensor payload offsets (relative to the aligned data start),
/// computed from metadata alone using the format's 32-byte alignment.
pub fn computeOffsets(alloc: std.mem.Allocator, entries: []const HeaderEntry) LoadError![]u64 {
    const offsets = alloc.alloc(u64, entries.len) catch return error.OutOfMemory;
    errdefer alloc.free(offsets);
    var offset: u64 = 0;
    for (entries, 0..) |e, idx| {
        offset = alignUp(offset, 32);
        offsets[idx] = offset;
        const bl = try e.byteLen();
        const r = @addWithOverflow(offset, bl);
        if (r[1] != 0) return error.ShapeOverflow;
        offset = r[0];
    }
    return offsets;
}

/// Write magic, version, counts, metadata KV pairs and tensor infos,
/// then pad with zeroes to the 32-byte data alignment. Byte-for-byte
/// identical to the header the historical in-memory writer produced.
pub fn writeHeader(s: *StreamWriter, architecture: []const u8, extra_meta: []const MetaKV, str_metas: []const MetaStr, str_arrays: []const MetaStrArray, entries: []const HeaderEntry, offsets: []const u64) LoadError!void {
    if (offsets.len != entries.len) return error.DimensionMismatch;
    try s.writeAll("GGUF");
    try s.writeU32Le(3);
    try s.writeU64Le(@intCast(entries.len));
    try s.writeU64Le(@intCast(2 + extra_meta.len + str_metas.len + str_arrays.len));
    try s.writeStr("general.architecture");
    try s.writeU32Le(8);
    try s.writeStr(architecture);
    try s.writeStr("general.alignment");
    try s.writeU32Le(4);
    try s.writeU32Le(32);
    for (extra_meta) |m| {
        try s.writeStr(m.k);
        try s.writeU32Le(5);
        try s.writeU32Le(@bitCast(@as(i32, @intCast(m.v))));
    }
    for (str_metas) |m| {
        try s.writeStr(m.k);
        try s.writeU32Le(8);
        try s.writeStr(m.v);
    }
    for (str_arrays) |sa| {
        try s.writeStr(sa.k);
        try s.writeU32Le(9);
        try s.writeU32Le(8);
        try s.writeU64Le(@intCast(sa.values.len));
        for (sa.values) |v| try s.writeStr(v);
    }
    for (entries, 0..) |e, eidx| {
        try s.writeStr(e.name);
        try s.writeU32Le(@intCast(e.shape.len));
        var i: usize = e.shape.len;
        while (i > 0) {
            i -= 1;
            try s.writeU64Le(@intCast(e.shape[i]));
        }
        try s.writeU32Le(if (e.isQuantized()) 8 else 0);
        try s.writeU64Le(offsets[eidx]);
    }
    try s.padToAlignment(32);
}

/// Write raw little-endian f32 values.
pub fn writeF32Slice(s: *StreamWriter, data: []const f32) LoadError!void {
    if (comptime builtin.cpu.arch.endian() == .little) {
        try s.writeAll(std.mem.sliceAsBytes(data));
        return;
    }
    var buf: [4096]u8 = undefined;
    var i: usize = 0;
    while (i < data.len) {
        const n = @min(data.len - i, buf.len / 4);
        for (data[i..][0..n], 0..) |v, j| {
            std.mem.writeInt(u32, buf[j * 4 ..][0..4], @bitCast(v), .little);
        }
        try s.writeAll(buf[0 .. n * 4]);
        i += n;
    }
}

/// Write q8_0 payload for an f32 slice whose length is a multiple of 32.
/// Block semantics are identical to the historical quantizer: per
/// 32-element block, fp16 scale = maxabs / 127 (0 when maxabs is 0),
/// values are `round(v / scale)` clamped to [-128, 127].
pub fn writeQ8_0Slice(s: *StreamWriter, data: []const f32) LoadError!void {
    if (data.len % 32 != 0) return error.DimensionMismatch;
    var outbuf: [34 * 256]u8 = undefined;
    var outlen: usize = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 32) {
        const block = data[i..][0..32];
        var mx: f32 = 0;
        for (block) |v| mx = @max(mx, @abs(v));
        const scale: f32 = if (mx == 0) 0 else mx / 127.0;
        const sh = dt.f32ToF16(scale);
        std.mem.writeInt(u16, outbuf[outlen..][0..2], sh, .little);
        outlen += 2;
        for (block) |v| {
            var q: i32 = 0;
            if (scale != 0) q = @intFromFloat(@round(v / scale));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            outbuf[outlen] = @bitCast(@as(i8, @intCast(q)));
            outlen += 1;
        }
        if (outlen == outbuf.len) {
            try s.writeAll(outbuf[0..outlen]);
            outlen = 0;
        }
    }
    if (outlen > 0) try s.writeAll(outbuf[0..outlen]);
}

pub fn writeWriteEntry(s: *StreamWriter, e: WriteEntry) LoadError!void {
    if (e.isQuantized()) {
        try writeQ8_0Slice(s, e.data);
    } else {
        try writeF32Slice(s, e.data);
    }
}

/// Fill `dst` with the `materializeF32` values of `view` starting at
/// element `start`. Returns the number of elements filled (less than
/// `dst.len` only at the end of the tensor). This is the chunked
/// equivalent of `TensorView.materializeF32`: f32/f16/bf16 are converted
/// elementwise and blocked dtypes are dequantized block by block with
/// the same `dequantBlock` calls, so the produced f32 values are
/// bit-identical to materializing the whole tensor.
pub fn fillF32Chunk(view: dt.TensorView, start: usize, dst: []f32) LoadError!usize {
    const n_total = try view.numel();
    if (start >= n_total or dst.len == 0) return 0;
    const count = @min(dst.len, n_total - start);
    switch (view.dtype) {
        .f32 => {
            const byte_start = @mulWithOverflow(start, @as(usize, 4));
            const byte_count = @mulWithOverflow(count, @as(usize, 4));
            if (byte_start[1] != 0 or byte_count[1] != 0) return error.ShapeOverflow;
            if (byte_start[0] + byte_count[0] > view.bytes.len) return error.DimensionMismatch;
            if (comptime builtin.cpu.arch.endian() == .little) {
                @memcpy(std.mem.sliceAsBytes(dst[0..count]), view.bytes[byte_start[0]..][0..byte_count[0]]);
            } else {
                for (0..count) |i| dst[i] = @bitCast(dt.readU32(view.bytes[(start + i) * 4 ..]));
            }
        },
        .f16 => {
            const byte_start = @mulWithOverflow(start, @as(usize, 2));
            const byte_count = @mulWithOverflow(count, @as(usize, 2));
            if (byte_start[1] != 0 or byte_count[1] != 0) return error.ShapeOverflow;
            if (byte_start[0] + byte_count[0] > view.bytes.len) return error.DimensionMismatch;
            for (0..count) |i| dst[i] = dt.f16ToF32(dt.readU16(view.bytes[(start + i) * 2 ..]));
        },
        .bf16 => {
            const byte_start = @mulWithOverflow(start, @as(usize, 2));
            const byte_count = @mulWithOverflow(count, @as(usize, 2));
            if (byte_start[1] != 0 or byte_count[1] != 0) return error.ShapeOverflow;
            if (byte_start[0] + byte_count[0] > view.bytes.len) return error.DimensionMismatch;
            for (0..count) |i| dst[i] = dt.bf16ToF32(dt.readU16(view.bytes[(start + i) * 2 ..]));
        },
        .q8_0, .q4_0, .q4_k => {
            const bi = view.dtype.blockInfo().?;
            var filled: usize = 0;
            while (filled < count) {
                const idx = start + filled;
                const block_idx = idx / bi.elems;
                const within = idx % bi.elems;
                const byte_off = @mulWithOverflow(block_idx, bi.bytes);
                if (byte_off[1] != 0) return error.ShapeOverflow;
                if (byte_off[0] + bi.bytes > view.bytes.len) return error.DimensionMismatch;
                var buf: [256]f32 = undefined;
                dt.dequantBlock(view.dtype, view.bytes[byte_off[0]..][0..bi.bytes], buf[0..bi.elems]);
                const take = @min(count - filled, bi.elems - within);
                @memcpy(dst[filled..][0..take], buf[within..][0..take]);
                filled += take;
            }
        },
        .unknown => return error.UnsupportedDtype,
    }
    return count;
}

/// Stream one tensor payload from its source view, converting and
/// quantizing in bounded chunks through the caller-owned `scratch`
/// buffer (never a whole-tensor f32 copy). The caller must have padded
/// to the tensor alignment (`StreamWriter.beginTensor`). Writes
/// exactly `entry.byteLen()` bytes.
pub fn writeTensorViewPayload(s: *StreamWriter, view: dt.TensorView, entry: HeaderEntry, scratch: []f32) LoadError!void {
    const n_total = try view.numel();
    if (n_total != entry.numel) return error.DimensionMismatch;
    _ = try entry.byteLen();
    if (entry.isQuantized()) {
        if (scratch.len == 0 or scratch.len % 32 != 0) return error.DimensionMismatch;
        var start: usize = 0;
        while (start < n_total) {
            const want = @min(scratch.len, n_total - start);
            const got = try fillF32Chunk(view, start, scratch[0..want]);
            if (got == 0) break;
            try writeQ8_0Slice(s, scratch[0..got]);
            start += got;
        }
        return;
    }
    if (view.dtype == .f32 and comptime builtin.cpu.arch.endian() == .little) {
        const bc = @mulWithOverflow(n_total, @as(usize, 4));
        if (bc[1] != 0) return error.ShapeOverflow;
        if (bc[0] > view.bytes.len) return error.DimensionMismatch;
        var off: usize = 0;
        while (off < bc[0]) {
            const end = @min(off + (1 << 20), bc[0]);
            try s.writeAll(view.bytes[off..end]);
            off = end;
        }
        return;
    }
    if (scratch.len == 0) return error.DimensionMismatch;
    var start: usize = 0;
    while (start < n_total) {
        const want = @min(scratch.len, n_total - start);
        const got = try fillF32Chunk(view, start, scratch[0..want]);
        if (got == 0) break;
        try writeF32Slice(s, scratch[0..got]);
        start += got;
    }
}

/// Bitwise equality of two views' `materializeF32` images, computed in
/// bounded chunks through the caller-owned scratch buffers. Identical
/// encoded bytes under the same dtype short-circuit to `true` (the same
/// bytes dequantize/convert to the same f32 bits); otherwise the f32
/// images are compared chunk by chunk, which also covers cross-dtype
/// pairs whose materialized values are equal.
pub fn tensorViewsEqualF32(a: dt.TensorView, b: dt.TensorView, scratch_a: []f32, scratch_b: []f32) LoadError!bool {
    if (a.dtype == .unknown or b.dtype == .unknown) return error.UnsupportedDtype;
    const na = try a.numel();
    const nb = try b.numel();
    if (na != nb) return false;
    if (a.dtype == b.dtype and a.bytes.len == b.bytes.len and std.mem.eql(u8, a.bytes, b.bytes)) return true;
    const chunk = @min(scratch_a.len, scratch_b.len);
    if (chunk == 0) {
        for (0..na) |i| {
            const av: f32 = a.valueAtF32(i);
            const bv: f32 = b.valueAtF32(i);
            if (@as(u32, @bitCast(av)) != @as(u32, @bitCast(bv))) return false;
        }
        return true;
    }
    var start: usize = 0;
    while (start < na) {
        const want = @min(chunk, na - start);
        const ga = try fillF32Chunk(a, start, scratch_a[0..want]);
        const gb = try fillF32Chunk(b, start, scratch_b[0..want]);
        if (ga != gb) return false;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(scratch_a[0..ga]), std.mem.sliceAsBytes(scratch_b[0..gb]))) return false;
        start += ga;
    }
    return true;
}

test "gguf roundtrip f32 and q8" {
    const a = std.testing.allocator;
    const d1 = [_]f32{ 1, 2, 3, 4 };
    const entries = [_]WriteEntry{
        .{ .name = "a.b", .shape = &[_]usize{ 2, 2 }, .data = d1[0..], .quantize_q8_0 = false },
    };
    const bytes = try writeGguf(a, "whisper", &.{}, entries[0..]);
    defer a.free(bytes);
    var table = st.TensorTable.init(a);
    defer table.deinit();
    var parsed: Parsed = undefined;
    try loadGguf(a, bytes, &table, &parsed);
    defer parsed.meta.deinit();
    const v = table.getRequired("a.b") catch unreachable;
    try std.testing.expectEqual(@as(f32, 3), v.valueAtF32(2));

    const big = try a.alloc(f32, 64);
    defer a.free(big);
    for (big, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.5;
    const e2 = [_]WriteEntry{
        .{ .name = "w", .shape = &[_]usize{ 2, 32 }, .data = big, .quantize_q8_0 = true },
    };
    const b2 = try writeGguf(a, "whisper", &.{}, e2[0..]);
    defer a.free(b2);
    var t2 = st.TensorTable.init(a);
    defer t2.deinit();
    var p2: Parsed = undefined;
    try loadGguf(a, b2, &t2, &p2);
    defer p2.meta.deinit();
    const wv = t2.getRequired("w") catch unreachable;
    try std.testing.expectEqual(dt.DType.q8_0, wv.dtype);
    try std.testing.expectEqual(@as(usize, 68), wv.bytes.len);
    const deq = try wv.materializeF32(a);
    defer a.free(deq);
    for (big, 0..) |want, i| {
        try std.testing.expectApproxEqAbs(want, deq[i], 0.2);
        try std.testing.expectEqual(deq[i], wv.valueAtF32(i));
    }
    const odd1 = [_]f32{ 1, 2, 3 };
    const odd2 = [_]f32{ 4, 5, 6, 7, 8, 9, 10 };
    const odd3 = [_]f32{ -1, -2 };
    const e3 = [_]WriteEntry{
        .{ .name = "odd1", .shape = &[_]usize{3}, .data = odd1[0..], .quantize_q8_0 = false },
        .{ .name = "odd2", .shape = &[_]usize{7}, .data = odd2[0..], .quantize_q8_0 = false },
        .{ .name = "odd3", .shape = &[_]usize{ 1, 2 }, .data = odd3[0..], .quantize_q8_0 = false },
        .{ .name = "odd4", .shape = &[_]usize{ 2, 32 }, .data = big, .quantize_q8_0 = true },
    };
    const b3 = try writeGguf(a, "cohere_asr_v2", &.{}, e3[0..]);
    defer a.free(b3);
    var t4 = st.TensorTable.init(a);
    defer t4.deinit();
    var p4: Parsed = undefined;
    try loadGguf(a, b3, &t4, &p4);
    defer p4.meta.deinit();
    try std.testing.expectEqual(@as(f32, 3), (t4.getRequired("odd1") catch unreachable).valueAtF32(2));
    try std.testing.expectEqual(@as(f32, 10), (t4.getRequired("odd2") catch unreachable).valueAtF32(6));
    try std.testing.expectEqual(@as(f32, -2), (t4.getRequired("odd3") catch unreachable).valueAtF32(1));
    try std.testing.expectApproxEqAbs(@as(f32, -16), (t4.getRequired("odd4") catch unreachable).valueAtF32(0), 0.2);

    var bad = try a.dupe(u8, b2);
    defer a.free(bad);
    bad[0] = 'X';
    var t3 = st.TensorTable.init(a);
    defer t3.deinit();
    try std.testing.expectError(error.InvalidHeader, loadGguf(a, bad, &t3, &p2));
}

test "gguf streaming writer matches in-memory writer" {
    const a = std.testing.allocator;
    // Odd sizes exercise the alignment padding between tensors.
    const d1 = [_]f32{ 1, 2, 3 };
    const d2data = try a.alloc(f32, 96);
    defer a.free(d2data);
    for (d2data, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 48)) * 0.25;
    const e_mixed = [_]WriteEntry{
        .{ .name = "odd", .shape = &[_]usize{3}, .data = d1[0..], .quantize_q8_0 = false },
        .{ .name = "w", .shape = &[_]usize{ 3, 32 }, .data = d2data, .quantize_q8_0 = true },
        .{ .name = "scalarish", .shape = &[_]usize{1}, .data = d1[0..1], .quantize_q8_0 = true },
    };
    const metas = [_]MetaKV{.{ .k = "zstt.x", .v = -7 }};
    const expected = try writeGgufMeta(a, "whisper", metas[0..], &.{}, &.{.{ .k = "zstt.s", .values = &.{ "a", "bb" } }}, e_mixed[0..]);
    defer a.free(expected);

    const headers = try a.alloc(HeaderEntry, e_mixed.len);
    defer a.free(headers);
    for (e_mixed, 0..) |e, idx| headers[idx] = HeaderEntry.fromWriteEntry(e);
    const offsets = try computeOffsets(a, headers[0..]);
    defer a.free(offsets);
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    var sw = StreamWriter{ .w = &aw.writer };
    try writeHeader(&sw, "whisper", metas[0..], &.{}, &.{.{ .k = "zstt.s", .values = &.{ "a", "bb" } }}, headers[0..], offsets);
    for (e_mixed) |e| {
        try sw.beginTensor();
        try writeWriteEntry(&sw, e);
    }
    try sw.flush();
    try std.testing.expectEqualSlices(u8, expected, aw.written());
}

test "gguf streaming tensor-view payloads match materialized writes" {
    const a = std.testing.allocator;
    // bf16 source (2x32) quantized and written raw; f32 source (2x32)
    // raw; both must match writing their materialized f32 images.
    const vals = try a.alloc(f32, 64);
    defer a.free(vals);
    for (vals, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.5;
    const bf16_bytes = try a.alloc(u8, vals.len * 2);
    defer a.free(bf16_bytes);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, bf16_bytes[i * 2 ..][0..2], dt.f32ToBf16(v), .little);
    const bf16_view = dt.TensorView{ .bytes = bf16_bytes, .dtype = .bf16, .shape = .{ 2, 32, 0, 0 }, .ndim = 2 };
    const f32_view = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vals), .dtype = .f32, .shape = .{ 2, 32, 0, 0 }, .ndim = 2 };
    // Values survive bf16 exactly (multiples of 0.5 in [-4, 4]).
    var scratch_a: [16]f32 = undefined;
    var scratch_b: [16]f32 = undefined;
    try std.testing.expect(try tensorViewsEqualF32(bf16_view, f32_view, scratch_a[0..], scratch_b[0..]));
    const changed = try a.alloc(u8, bf16_bytes.len);
    defer a.free(changed);
    @memcpy(changed, bf16_bytes);
    changed[0] ^= 0xff;
    const changed_view = dt.TensorView{ .bytes = changed, .dtype = .bf16, .shape = .{ 2, 32, 0, 0 }, .ndim = 2 };
    try std.testing.expect(!(try tensorViewsEqualF32(changed_view, f32_view, scratch_a[0..], scratch_b[0..])));

    // Fill in odd-sized chunks (not block aligned) and compare against
    // the full materialization, for bf16 and for a blocked q8_0 source.
    const mat = try bf16_view.materializeF32(a);
    defer a.free(mat);
    var pos: usize = 0;
    var one: [7]f32 = undefined;
    while (pos < mat.len) {
        const got = try fillF32Chunk(bf16_view, pos, one[0..]);
        try std.testing.expectEqualSlices(f32, mat[pos..][0..got], one[0..got]);
        pos += got;
    }
    // Blocked q8_0 source: scale 0.5 (f16 0x3800), values -16..15 twice.
    var q8_bytes: [68]u8 = undefined;
    for (0..2) |b| {
        std.mem.writeInt(u16, q8_bytes[b * 34 ..][0..2], 0x3800, .little);
        for (0..32) |i| q8_bytes[b * 34 + 2 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 16)));
    }
    const q8_view = dt.TensorView{ .bytes = q8_bytes[0..], .dtype = .q8_0, .shape = .{ 2, 32, 0, 0 }, .ndim = 2 };
    const qmat = try q8_view.materializeF32(a);
    defer a.free(qmat);
    pos = 0;
    while (pos < qmat.len) {
        const got = try fillF32Chunk(q8_view, pos, one[0..]);
        try std.testing.expectEqualSlices(f32, qmat[pos..][0..got], one[0..got]);
        pos += got;
    }

    const scratch = try a.alloc(f32, 32);
    defer a.free(scratch);
    const mk = struct {
        fn payload(alloc: std.mem.Allocator, view: dt.TensorView, quant: bool, scr: []f32) ![]u8 {
            const hdr = HeaderEntry{ .name = "w", .shape = &[_]usize{ 2, 32 }, .numel = 64, .quantize_q8_0 = quant };
            const headers = try alloc.alloc(HeaderEntry, 1);
            defer alloc.free(headers);
            headers[0] = hdr;
            const offsets = try computeOffsets(alloc, headers);
            defer alloc.free(offsets);
            var aw: std.Io.Writer.Allocating = .init(alloc);
            defer aw.deinit();
            var sw = StreamWriter{ .w = &aw.writer };
            try writeHeader(&sw, "whisper", &.{}, &.{}, &.{}, headers, offsets);
            try sw.beginTensor();
            try writeTensorViewPayload(&sw, view, hdr, scr);
            return aw.toOwnedSlice();
        }
    }.payload;
    for ([_]bool{ false, true }) |quant| {
        const want = try mk(a, f32_view, quant, scratch);
        defer a.free(want);
        const got = try mk(a, bf16_view, quant, scratch);
        defer a.free(got);
        try std.testing.expectEqualSlices(u8, want, got);
    }
}
