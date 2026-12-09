//! safetensors 标准格式解析（单文件 + 多分片索引），零拷贝视图指向映射数据区。
//! 畸形输入全校验：头长上限、偏移边界、乘积溢出、dtype、shape。
const std = @import("std");
const json = @import("json.zig");
const dt = @import("dtype.zig");

pub const LoadError = dt.LoadError;

pub const max_header_bytes: usize = 8 * 1024 * 1024;
pub const max_tensors: usize = 200_000;
pub const max_ndim: usize = 4;

pub const TensorTable = struct {
    alloc: std.mem.Allocator,
    map: std.StringHashMap(dt.TensorView),

    pub fn init(alloc: std.mem.Allocator) TensorTable {
        return .{ .alloc = alloc, .map = std.StringHashMap(dt.TensorView).init(alloc) };
    }
    /// 释放表与键副本；键必须由 self.alloc 分配（load 函数已复制键）。
    pub fn deinit(self: *TensorTable) void {
        var it = self.map.keyIterator();
        while (it.next()) |k| self.alloc.free(k.*);
        self.map.deinit();
    }
    pub fn put(self: *TensorTable, name: []const u8, view: dt.TensorView) LoadError!void {
        self.map.put(name, view) catch return error.OutOfMemory;
    }
    pub fn get(self: TensorTable, name: []const u8) ?dt.TensorView {
        return self.map.get(name);
    }
    pub fn getRequired(self: TensorTable, name: []const u8) LoadError!dt.TensorView {
        return self.map.get(name) orelse return error.MissingTensor;
    }
    /// 后缀查找（实体键为完整路径时定位 "...<suffix>"），找不到返回 null。
    /// 仅加载期使用：键数通常 < 2000，线性扫描成本可接受，且结果在模型结构中缓存。
    pub fn getBySuffix(self: TensorTable, suffix: []const u8) ?dt.TensorView {
        var it = self.map.keyIterator();
        while (it.next()) |k| {
            if (std.mem.endsWith(u8, k.*, suffix)) return self.map.get(k.*);
        }
        return null;
    }
    pub fn getBySuffixName(self: TensorTable, suffix: []const u8) ?[]const u8 {
        var it = self.map.keyIterator();
        while (it.next()) |k| {
            if (std.mem.endsWith(u8, k.*, suffix)) return k.*;
        }
        return null;
    }
    pub fn count(self: TensorTable) usize {
        return self.map.count();
    }
};

/// 解析单个 safetensors 文件的字节到表（视图指向 file_bytes 数据区）。
pub fn loadSafetensorsFile(alloc: std.mem.Allocator, file_bytes: []const u8, table: *TensorTable) LoadError!void {
    if (file_bytes.len < 8) return error.Truncated;
    const header_len64 = dt.readU64(file_bytes[0..8]);
    if (header_len64 > max_header_bytes) return error.InvalidHeader;
    const header_len: usize = @intCast(header_len64);
    if (file_bytes.len < 8 + header_len) return error.Truncated;
    const header_src = file_bytes[8 .. 8 + header_len];
    const root = json.parse(alloc, header_src) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (root != .object) return error.InvalidHeader;
    const data_base = 8 + header_len;
    var n_tensors: usize = 0;
    for (root.object) |field| {
        if (std.mem.eql(u8, field.key, "__metadata__")) continue;
        n_tensors += 1;
        if (n_tensors > max_tensors) return error.InvalidHeader;
        const info = field.value;
        if (info != .object) return error.InvalidHeader;
        const dtype_name = (info.get("dtype") orelse return error.InvalidHeader).asString() orelse return error.InvalidHeader;
        const dtype = dt.DType.fromSafetensors(dtype_name);
        const shape_val = info.get("shape") orelse return error.InvalidHeader;
        if (shape_val.* != .array) return error.InvalidHeader;
        if (shape_val.array.len > max_ndim) return error.InvalidHeader;
        var shape: [4]usize = .{ 0, 0, 0, 0 };
        for (shape_val.array, 0..) |dval, i| {
            const d = dval.asInt() orelse return error.InvalidHeader;
            if (d < 0) return error.InvalidHeader;
            shape[i] = @intCast(d);
        }
        const off_val = info.get("data_offsets") orelse return error.InvalidHeader;
        if (off_val.* != .array or off_val.array.len != 2) return error.InvalidHeader;
        const start_i = off_val.array[0].asInt() orelse return error.InvalidHeader;
        const end_i = off_val.array[1].asInt() orelse return error.InvalidHeader;
        if (start_i < 0 or end_i < start_i) return error.OffsetOutOfBounds;
        const start: usize = @intCast(start_i);
        const end: usize = @intCast(end_i);
        if (data_base +| end > file_bytes.len) return error.OffsetOutOfBounds;
        // 非浮点缓冲张量（如 BatchNorm num_batches_tracked 的 I64）推理不需要，校验边界后跳过。
        if (dtype == .unknown) continue;
        var view = dt.TensorView{
            .bytes = file_bytes[data_base + start .. data_base + end],
            .dtype = dtype,
            .shape = shape,
            .ndim = @intCast(shape_val.array.len),
        };
        view.validate() catch |e| return e;
        // 名称复制进表（键属于映射内存可能随文件关闭失效，统一复制到 Arena）。
        const name_copy = alloc.dupe(u8, field.key) catch return error.OutOfMemory;
        table.put(name_copy, view) catch return error.OutOfMemory;
    }
}

/// 解析 model.safetensors.index.json 的 weight_map（名称 → 分片文件名）。
pub fn parseIndexWeightMap(alloc: std.mem.Allocator, index_bytes: []const u8) LoadError!std.StringHashMap([]const u8) {
    const root = json.parse(alloc, index_bytes) catch |e| switch (e) {
        error.InvalidJson => return error.InvalidHeader,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (root != .object) return error.InvalidHeader;
    const wm = (root.get("weight_map") orelse return error.InvalidHeader).*;
    if (wm != .object) return error.InvalidHeader;
    var map = std.StringHashMap([]const u8).init(alloc);
    errdefer map.deinit();
    for (wm.object) |f| {
        const fname = f.value.asString() orelse return error.InvalidHeader;
        const k = alloc.dupe(u8, f.key) catch return error.OutOfMemory;
        const v = alloc.dupe(u8, fname) catch return error.OutOfMemory;
        map.put(k, v) catch return error.OutOfMemory;
    }
    return map;
}

/// 写出单张量 safetensors 文件字节（测试/玩具权重工具用）。
pub fn writeSafetensorsForTest(alloc: std.mem.Allocator, entries: []const TestEntry) LoadError![]u8 {
    var header: std.Io.Writer.Allocating = .init(alloc);
    defer header.deinit();
    const hw = &header.writer;
    hw.writeAll("{") catch return error.OutOfMemory;
    var total: usize = 0;
    for (entries, 0..) |e, idx| {
        if (idx > 0) hw.writeAll(",") catch return error.OutOfMemory;
        hw.print("\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{e.name}) catch return error.OutOfMemory;
        for (e.shape, 0..) |d, i| {
            if (i > 0) hw.writeAll(",") catch return error.OutOfMemory;
            hw.print("{d}", .{d}) catch return error.OutOfMemory;
        }
        const nbytes = e.data.len * 4;
        hw.print("],\"data_offsets\":[{d},{d}]}}", .{ total, total + nbytes }) catch return error.OutOfMemory;
        total += nbytes;
    }
    hw.writeAll("}") catch return error.OutOfMemory;
    const h = header.written();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var lenb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lenb, @intCast(h.len), .little);
    out.appendSlice(alloc, lenb[0..]) catch return error.OutOfMemory;
    out.appendSlice(alloc, h) catch return error.OutOfMemory;
    for (entries) |e| {
        for (e.data) |v| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(v), .little);
            out.appendSlice(alloc, b[0..]) catch return error.OutOfMemory;
        }
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

pub const TestEntry = struct { name: []const u8, shape: []const usize, data: []const f32 };

test "safetensors roundtrip and rejects" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const entries = [_]TestEntry{
        .{ .name = "w", .shape = &[_]usize{ 2, 3 }, .data = &[_]f32{ 1, 2, 3, 4, 5, 6 } },
        .{ .name = "b", .shape = &[_]usize{3}, .data = &[_]f32{ 7, 8, 9 } },
    };
    const bytes = try writeSafetensorsForTest(a, entries[0..]);
    defer a.free(bytes);
    var table = TensorTable.init(aa);
    defer table.deinit();
    try loadSafetensorsFile(aa, bytes, &table);
    const w = table.getRequired("w") catch unreachable;
    try std.testing.expectEqual(@as(usize, 6), try w.numel());
    try std.testing.expectEqual(@as(f32, 5), w.valueAtF32(4));
    // 畸形：截断
    var t2 = TensorTable.init(aa);
    defer t2.deinit();
    try std.testing.expectError(error.Truncated, loadSafetensorsFile(aa, bytes[0..10], &t2));
    // 畸形：头长上限
    var bad = try a.dupe(u8, bytes);
    defer a.free(bad);
    std.mem.writeInt(u64, bad[0..8], max_header_bytes + 1, .little);
    try std.testing.expectError(error.InvalidHeader, loadSafetensorsFile(aa, bad, &t2));
    // 畸形：偏移越界（把数据全截掉一半）
    var t3 = TensorTable.init(aa);
    defer t3.deinit();
    try std.testing.expectError(error.OffsetOutOfBounds, loadSafetensorsFile(aa, bytes[0 .. bytes.len - 2], &t3));
}
