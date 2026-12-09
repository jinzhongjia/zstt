const std = @import("std");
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
};

pub const MetaKV = struct { k: []const u8, v: i64 };
pub const MetaStr = struct { k: []const u8, v: []const u8 };
pub const MetaStrArray = struct { k: []const u8, values: []const []const u8 };

pub fn writeGguf(alloc: std.mem.Allocator, architecture: []const u8, extra_meta: []const MetaKV, entries: []const WriteEntry) LoadError![]u8 {
    return writeGgufMeta(alloc, architecture, extra_meta, &.{}, &.{}, entries);
}

pub fn writeGgufMeta(alloc: std.mem.Allocator, architecture: []const u8, extra_meta: []const MetaKV, str_metas: []const MetaStr, str_arrays: []const MetaStrArray, entries: []const WriteEntry) LoadError![]u8 {
    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(alloc);
    const w = &out_list;
    w.appendSlice(alloc, "GGUF") catch return error.OutOfMemory;
    putU32(alloc, w, 3);
    putU64(alloc, w, @intCast(entries.len));
    putU64(alloc, w, @intCast(2 + extra_meta.len + str_metas.len + str_arrays.len));
    putStr(alloc, w, "general.architecture");
    putU32(alloc, w, 8);
    putStr(alloc, w, architecture);
    putStr(alloc, w, "general.alignment");
    putU32(alloc, w, 4);
    putU32(alloc, w, 32);
    for (extra_meta) |m| {
        putStr(alloc, w, m.k);
        putU32(alloc, w, 5);
        putU32(alloc, w, @bitCast(@as(i32, @intCast(m.v))));
    }
    for (str_metas) |m| {
        putStr(alloc, w, m.k);
        putU32(alloc, w, 8);
        putStr(alloc, w, m.v);
    }
    for (str_arrays) |sa| {
        putStr(alloc, w, sa.k);
        putU32(alloc, w, 9);
        putU32(alloc, w, 8);
        putU64(alloc, w, @intCast(sa.values.len));
        for (sa.values) |s| putStr(alloc, w, s);
    }
    var offset: u64 = 0;
    const offsets = alloc.alloc(u64, entries.len) catch return error.OutOfMemory;
    defer alloc.free(offsets);
    for (entries, 0..) |e, idx| {
        offset = alignUp(offset, 32);
        offsets[idx] = offset;
        offset += entryBytes(e);
    }
    for (entries, 0..) |e, eidx| {
        putStr(alloc, w, e.name);
        putU32(alloc, w, @intCast(e.shape.len));
        var i: usize = e.shape.len;
        while (i > 0) {
            i -= 1;
            putU64(alloc, w, @intCast(e.shape[i]));
        }
        putU32(alloc, w, if (e.quantize_q8_0 and e.shape.len == 2) 8 else 0);
        putU64(alloc, w, offsets[eidx]);
    }
    while (out_list.items.len % 32 != 0) w.append(alloc, 0) catch return error.OutOfMemory;
    for (entries, 0..) |e, idx| {
        while (out_list.items.len % 32 != 0 and idx > 0) w.append(alloc, 0) catch return error.OutOfMemory;
        _ = offsets[idx];
        if (e.quantize_q8_0 and e.shape.len == 2) {
            writeQ8_0(alloc, w, e);
        } else {
            for (e.data) |v| {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, @bitCast(v), .little);
                w.appendSlice(alloc, b[0..]) catch return error.OutOfMemory;
            }
        }
    }
    return w.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

fn alignUp(v: u64, a: u64) u64 {
    return (v + a - 1) / a * a;
}
fn entryBytes(e: WriteEntry) u64 {
    if (e.quantize_q8_0 and e.shape.len == 2) {
        const n = e.data.len;
        return @intCast((n / 32) * 34);
    }
    return @intCast(e.data.len * 4);
}
fn putU32(alloc: std.mem.Allocator, w: *std.ArrayList(u8), v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    w.appendSlice(alloc, b[0..]) catch unreachable;
}
fn putU64(alloc: std.mem.Allocator, w: *std.ArrayList(u8), v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    w.appendSlice(alloc, b[0..]) catch unreachable;
}
fn putStr(alloc: std.mem.Allocator, w: *std.ArrayList(u8), s: []const u8) void {
    putU64(alloc, w, @intCast(s.len));
    w.appendSlice(alloc, s) catch unreachable;
}
fn writeQ8_0(alloc: std.mem.Allocator, w: *std.ArrayList(u8), e: WriteEntry) void {
    var i: usize = 0;
    while (i < e.data.len) : (i += 32) {
        var mx: f32 = 0;
        for (e.data[i..][0..32]) |v| mx = @max(mx, @abs(v));
        const scale: f32 = if (mx == 0) 0 else mx / 127.0;
        const sh = dt.f32ToF16(scale);
        var b2: [2]u8 = undefined;
        std.mem.writeInt(u16, &b2, sh, .little);
        w.appendSlice(alloc, b2[0..]) catch unreachable;
        for (e.data[i..][0..32]) |v| {
            var q: i32 = 0;
            if (scale != 0) q = @intFromFloat(@round(v / scale));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            w.append(alloc, @bitCast(@as(i8, @intCast(q)))) catch unreachable;
        }
    }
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
