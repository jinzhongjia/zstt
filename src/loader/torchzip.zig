const std = @import("std");
const dt = @import("dtype.zig");
const st = @import("safetensors.zig");

pub const LoadError = dt.LoadError;

const max_entries: usize = 200_000;
const max_pickle_bytes: usize = 64 * 1024 * 1024;
const max_stack: usize = 8192;
const max_memo: usize = 1_000_000;

fn u16le(b: []const u8, off: usize) LoadError!u16 {
    if (off + 2 > b.len) return error.Truncated;
    return std.mem.readInt(u16, b[off..][0..2], .little);
}
fn u32le(b: []const u8, off: usize) LoadError!u32 {
    if (off + 4 > b.len) return error.Truncated;
    return std.mem.readInt(u32, b[off..][0..4], .little);
}

const ZipEntry = struct { name: []const u8, data: []const u8 };

/// Parse a ZIP archive (stored entries only, central directory) into a name map.
/// Torch `torch.save` zip files store tensor payloads uncompressed, so the
/// returned slices are zero-copy views into `file_bytes`.
fn parseZip(alloc: std.mem.Allocator, file_bytes: []const u8) LoadError!std.StringHashMap(ZipEntry) {
    if (file_bytes.len < 22) return error.Truncated;
    // Find End Of Central Directory record by scanning backwards.
    const scan_start = if (file_bytes.len > 65557) file_bytes.len - 65557 else 0;
    var eocd: ?usize = null;
    var i: usize = file_bytes.len - 22;
    while (true) {
        if (std.mem.readInt(u32, file_bytes[i..][0..4], .little) == 0x06054b50) {
            eocd = i;
            break;
        }
        if (i == scan_start) break;
        i -= 1;
    }
    const eocd_off = eocd orelse return error.InvalidHeader;
    const count = try u16le(file_bytes, eocd_off + 10);
    const cd_size64 = try u32le(file_bytes, eocd_off + 12);
    const cd_off64 = try u32le(file_bytes, eocd_off + 16);
    if (count == 0xffff or cd_size64 == 0xffffffff or cd_off64 == 0xffffffff) return error.UnsupportedFormat;
    if (count > max_entries) return error.InvalidHeader;
    const cd_off: usize = @intCast(cd_off64);
    const cd_size: usize = @intCast(cd_size64);
    if (cd_off +| cd_size > eocd_off) return error.OffsetOutOfBounds;
    var map = std.StringHashMap(ZipEntry).init(alloc);
    errdefer map.deinit();
    var p = cd_off;
    var idx: usize = 0;
    while (idx < count) : (idx += 1) {
        if (p + 46 > file_bytes.len) return error.Truncated;
        if (try u32le(file_bytes, p) != 0x02014b50) return error.InvalidHeader;
        const compression = try u16le(file_bytes, p + 10);
        const comp_size64 = try u32le(file_bytes, p + 20);
        const name_len: usize = try u16le(file_bytes, p + 28);
        const extra_len: usize = try u16le(file_bytes, p + 30);
        const comment_len: usize = try u16le(file_bytes, p + 32);
        const local_off64 = try u32le(file_bytes, p + 42);
        if (compression != 0) return error.UnsupportedFormat;
        if (comp_size64 == 0xffffffff or local_off64 == 0xffffffff) return error.UnsupportedFormat;
        const header_len = 46 + name_len + extra_len + comment_len;
        if (p +| header_len > file_bytes.len) return error.Truncated;
        const name = file_bytes[p + 46 ..][0..name_len];
        const local_off: usize = @intCast(local_off64);
        if (local_off + 30 > file_bytes.len) return error.Truncated;
        if (try u32le(file_bytes, local_off) != 0x04034b50) return error.InvalidHeader;
        const lname_len: usize = try u16le(file_bytes, local_off + 26);
        const lextra_len: usize = try u16le(file_bytes, local_off + 28);
        if (lname_len != name_len) return error.InvalidHeader;
        const lname = file_bytes[local_off + 30 ..][0..lname_len];
        if (!std.mem.eql(u8, lname, name)) return error.InvalidHeader;
        const data_start = local_off + 30 + lname_len + lextra_len;
        const comp_size: usize = @intCast(comp_size64);
        if (data_start +| comp_size > file_bytes.len) return error.OffsetOutOfBounds;
        try map.put(name, .{ .name = name, .data = file_bytes[data_start..][0..comp_size] });
        p += header_len;
    }
    return map;
}

const GlobalKind = enum {
    ordered_dict,
    rebuild_tensor,
    storage_float,
    storage_half,
    storage_bfloat16,
    storage_double,
    storage_long,
    storage_int,
    storage_other,

    fn dtype(self: GlobalKind) dt.DType {
        return switch (self) {
            .storage_float => .f32,
            .storage_half => .f16,
            .storage_bfloat16 => .bf16,
            .storage_double => .unknown,
            .storage_long, .storage_int, .storage_other => .unknown,
            else => .unknown,
        };
    }
};

const StorageRef = struct { id: []const u8, dtype: dt.DType };
const TensorVal = struct {
    storage: StorageRef,
    offset: usize,
    shape: []usize,
    stride: []usize,
    has_stride: bool,
};
const DictEntry = struct { k: Val, v: Val };
const Val = union(enum) {
    none,
    boolean: bool,
    int: i64,
    float: f64,
    str: []const u8,
    tup: []Val,
    list: *std.ArrayList(Val),
    dict: *std.ArrayList(DictEntry),
    storage: StorageRef,
    tensor: TensorVal,
    global: GlobalKind,
    mark,
};

fn globalKind(module: []const u8, name: []const u8) LoadError!GlobalKind {
    if (std.mem.eql(u8, module, "collections") and std.mem.eql(u8, name, "OrderedDict")) return .ordered_dict;
    if (std.mem.eql(u8, module, "torch._utils") and std.mem.eql(u8, name, "_rebuild_tensor_v2")) return .rebuild_tensor;
    if (std.mem.eql(u8, module, "torch")) {
        if (std.mem.eql(u8, name, "FloatStorage")) return .storage_float;
        if (std.mem.eql(u8, name, "HalfStorage")) return .storage_half;
        if (std.mem.eql(u8, name, "BFloat16Storage")) return .storage_bfloat16;
        if (std.mem.eql(u8, name, "DoubleStorage")) return .storage_double;
        if (std.mem.eql(u8, name, "LongStorage")) return .storage_long;
        if (std.mem.eql(u8, name, "IntStorage")) return .storage_int;
        if (std.mem.endsWith(u8, name, "Storage")) return .storage_other;
    }
    return error.UnsupportedFormat;
}

const Unpickler = struct {
    alloc: std.mem.Allocator,
    src: []const u8,
    pos: usize = 0,
    stack: std.ArrayList(Val) = .empty,
    memo: std.AutoHashMap(usize, Val),

    fn init(alloc: std.mem.Allocator, src: []const u8) Unpickler {
        return .{ .alloc = alloc, .src = src, .memo = std.AutoHashMap(usize, Val).init(alloc) };
    }
    fn deinit(self: *Unpickler) void {
        self.stack.deinit(self.alloc);
        self.memo.deinit();
    }
    fn byte(self: *Unpickler) LoadError!u8 {
        if (self.pos >= self.src.len) return error.Truncated;
        defer self.pos += 1;
        return self.src[self.pos];
    }
    fn take(self: *Unpickler, n: usize) LoadError![]const u8 {
        if (self.pos +| n > self.src.len) return error.Truncated;
        defer self.pos += n;
        return self.src[self.pos..][0..n];
    }
    fn readLine(self: *Unpickler) LoadError![]const u8 {
        const start = self.pos;
        while (self.pos < self.src.len and self.src[self.pos] != '\n') self.pos += 1;
        if (self.pos >= self.src.len) return error.Truncated;
        defer self.pos += 1;
        return self.src[start..self.pos];
    }
    fn push(self: *Unpickler, v: Val) LoadError!void {
        if (self.stack.items.len >= max_stack) return error.InvalidHeader;
        self.stack.append(self.alloc, v) catch return error.OutOfMemory;
    }
    fn pop(self: *Unpickler) LoadError!Val {
        return self.stack.pop() orelse return error.InvalidHeader;
    }
    fn popMark(self: *Unpickler) LoadError![]Val {
        var idx: usize = self.stack.items.len;
        while (idx > 0) {
            idx -= 1;
            if (self.stack.items[idx] == .mark) {
                const items = self.stack.items[idx + 1 ..];
                const owned = self.alloc.alloc(Val, items.len) catch return error.OutOfMemory;
                @memcpy(owned, items);
                self.stack.shrinkRetainingCapacity(idx);
                return owned;
            }
        }
        return error.InvalidHeader;
    }

    fn run(self: *Unpickler) LoadError!Val {
        while (true) {
            const op = try self.byte();
            switch (op) {
                0x80 => { // PROTO
                    _ = try self.byte();
                },
                '.' => { // STOP
                    return self.pop();
                },
                '(' => try self.push(.mark),
                ')' => try self.push(.{ .tup = &.{} }),
                ']' => {
                    const lst = self.alloc.create(std.ArrayList(Val)) catch return error.OutOfMemory;
                    lst.* = .empty;
                    try self.push(.{ .list = lst });
                },
                '}' => {
                    const d = self.alloc.create(std.ArrayList(DictEntry)) catch return error.OutOfMemory;
                    d.* = .empty;
                    try self.push(.{ .dict = d });
                },
                'N' => try self.push(.none),
                0x88 => try self.push(.{ .boolean = true }),
                0x89 => try self.push(.{ .boolean = false }),
                'J' => {
                    const b = try self.take(4);
                    try self.push(.{ .int = std.mem.readInt(i32, b[0..4], .little) });
                },
                'K' => {
                    const v = try self.byte();
                    try self.push(.{ .int = v });
                },
                'M' => {
                    const b = try self.take(2);
                    try self.push(.{ .int = std.mem.readInt(u16, b[0..2], .little) });
                },
                'I' => {
                    const line = try self.readLine();
                    if (std.mem.eql(u8, line, "01")) {
                        try self.push(.{ .boolean = true });
                    } else if (std.mem.eql(u8, line, "00")) {
                        try self.push(.{ .boolean = false });
                    } else {
                        const v = std.fmt.parseInt(i64, std.mem.trim(u8, line, " "), 10) catch return error.InvalidHeader;
                        try self.push(.{ .int = v });
                    }
                },
                'F' => {
                    const line = try self.readLine();
                    const v = std.fmt.parseFloat(f64, std.mem.trim(u8, line, " ")) catch return error.InvalidHeader;
                    try self.push(.{ .float = v });
                },
                'X' => {
                    const b = try self.take(4);
                    const len: usize = std.mem.readInt(u32, b[0..4], .little);
                    const s = try self.take(len);
                    try self.push(.{ .str = s });
                },
                0x8c => {
                    const len = try self.byte();
                    const s = try self.take(len);
                    try self.push(.{ .str = s });
                },
                'C' => {
                    const len = try self.byte();
                    const s = try self.take(len);
                    try self.push(.{ .str = s });
                },
                'B' => {
                    const b = try self.take(4);
                    const len: usize = std.mem.readInt(u32, b[0..4], .little);
                    const s = try self.take(len);
                    try self.push(.{ .str = s });
                },
                'q' => {
                    const idx = try self.byte();
                    const top = self.stack.items[self.stack.items.len - 1];
                    self.memo.put(idx, top) catch return error.OutOfMemory;
                    if (self.memo.count() > max_memo) return error.InvalidHeader;
                },
                'r' => {
                    const b = try self.take(4);
                    const idx: usize = std.mem.readInt(u32, b[0..4], .little);
                    if (self.stack.items.len == 0) return error.InvalidHeader;
                    const top = self.stack.items[self.stack.items.len - 1];
                    self.memo.put(idx, top) catch return error.OutOfMemory;
                    if (self.memo.count() > max_memo) return error.InvalidHeader;
                },
                'h' => {
                    const idx = try self.byte();
                    try self.push(self.memo.get(idx) orelse return error.InvalidHeader);
                },
                'j' => {
                    const b = try self.take(4);
                    const idx: usize = std.mem.readInt(u32, b[0..4], .little);
                    try self.push(self.memo.get(idx) orelse return error.InvalidHeader);
                },
                'c' => {
                    const module = try self.readLine();
                    const name = try self.readLine();
                    try self.push(.{ .global = try globalKind(module, name) });
                },
                0x93 => { // STACK_GLOBAL
                    const name_v = try self.pop();
                    const mod_v = try self.pop();
                    if (mod_v != .str or name_v != .str) return error.InvalidHeader;
                    try self.push(.{ .global = try globalKind(mod_v.str, name_v.str) });
                },
                'Q' => { // BINPERSID
                    const pid = try self.pop();
                    try self.push(try self.persistentLoad(pid));
                },
                'R' => try self.reduce(),
                't' => {
                    const items = try self.popMark();
                    try self.push(.{ .tup = items });
                },
                0x85 => {
                    const a = try self.pop();
                    const one = self.alloc.alloc(Val, 1) catch return error.OutOfMemory;
                    one[0] = a;
                    try self.push(.{ .tup = one });
                },
                0x86 => {
                    const b = try self.pop();
                    const a = try self.pop();
                    const two = self.alloc.alloc(Val, 2) catch return error.OutOfMemory;
                    two[0] = a;
                    two[1] = b;
                    try self.push(.{ .tup = two });
                },
                0x87 => {
                    const c = try self.pop();
                    const b = try self.pop();
                    const a = try self.pop();
                    const three = self.alloc.alloc(Val, 3) catch return error.OutOfMemory;
                    three[0] = a;
                    three[1] = b;
                    three[2] = c;
                    try self.push(.{ .tup = three });
                },
                's' => { // SETITEM
                    const v = try self.pop();
                    const k = try self.pop();
                    if (self.stack.items.len == 0) return error.InvalidHeader;
                    const top = &self.stack.items[self.stack.items.len - 1];
                    if (top.* != .dict) return error.InvalidHeader;
                    top.dict.append(self.alloc, .{ .k = k, .v = v }) catch return error.OutOfMemory;
                },
                'u' => { // SETITEMS
                    const items = try self.popMark();
                    if (items.len % 2 != 0) return error.InvalidHeader;
                    if (self.stack.items.len == 0) return error.InvalidHeader;
                    const top = &self.stack.items[self.stack.items.len - 1];
                    if (top.* != .dict) return error.InvalidHeader;
                    var i: usize = 0;
                    while (i < items.len) : (i += 2) {
                        top.dict.append(self.alloc, .{ .k = items[i], .v = items[i + 1] }) catch return error.OutOfMemory;
                    }
                },
                'a', 'e' => { // APPEND / APPENDS (list building)
                    if (op == 'a') {
                        const v = try self.pop();
                        if (self.stack.items.len == 0) return error.InvalidHeader;
                        const top = &self.stack.items[self.stack.items.len - 1];
                        if (top.* != .list) return error.InvalidHeader;
                        top.list.append(self.alloc, v) catch return error.OutOfMemory;
                    } else {
                        const items = try self.popMark();
                        if (self.stack.items.len == 0) return error.InvalidHeader;
                        const top = &self.stack.items[self.stack.items.len - 1];
                        if (top.* != .list) return error.InvalidHeader;
                        top.list.appendSlice(self.alloc, items) catch return error.OutOfMemory;
                    }
                },
                'b' => { // BUILD: only support the OrderedDict (None, metadata) pattern; ignore state.
                    _ = try self.pop();
                    if (self.stack.items.len == 0) return error.InvalidHeader;
                    if (self.stack.items[self.stack.items.len - 1] != .dict) return error.InvalidHeader;
                },
                '0' => {
                    _ = try self.pop();
                },
                '1' => {
                    _ = try self.popMark();
                },
                '2' => { // DUP
                    if (self.stack.items.len == 0) return error.InvalidHeader;
                    try self.push(self.stack.items[self.stack.items.len - 1]);
                },
                else => return error.UnsupportedFormat,
            }
        }
    }

    fn persistentLoad(self: *Unpickler, pid: Val) LoadError!Val {
        _ = self;
        if (pid != .tup) return error.InvalidHeader;
        const t = pid.tup;
        if (t.len < 3) return error.InvalidHeader;
        if (t[0] != .str or !std.mem.eql(u8, t[0].str, "storage")) return error.UnsupportedFormat;
        if (t[1] != .global) return error.InvalidHeader;
        if (t[2] != .str) return error.InvalidHeader;
        return .{ .storage = .{ .id = t[2].str, .dtype = t[1].global.dtype() } };
    }

    fn intTuple(self: *Unpickler, v: Val) LoadError![]usize {
        if (v == .none) return &.{};
        if (v != .tup) return error.InvalidHeader;
        var out = self.alloc.alloc(usize, v.tup.len) catch return error.OutOfMemory;
        for (v.tup, 0..) |e, i| {
            if (e != .int or e.int < 0) return error.InvalidHeader;
            out[i] = @intCast(e.int);
        }
        return out;
    }

    fn reduce(self: *Unpickler) LoadError!void {
        const args = try self.pop();
        const callable = try self.pop();
        if (callable != .global) return error.UnsupportedFormat;
        if (args != .tup) return error.InvalidHeader;
        switch (callable.global) {
            .ordered_dict => {
                if (args.tup.len != 0) return error.InvalidHeader;
                const d = self.alloc.create(std.ArrayList(DictEntry)) catch return error.OutOfMemory;
                d.* = .empty;
                try self.push(.{ .dict = d });
            },
            .rebuild_tensor => {
                const a = args.tup;
                if (a.len < 3) return error.InvalidHeader;
                if (a[0] != .storage) return error.InvalidHeader;
                if (a[1] != .int or a[1].int < 0) return error.InvalidHeader;
                const shape = try self.intTuple(a[2]);
                if (shape.len > 4) return error.InvalidHeader;
                var stride: []usize = &.{};
                var has_stride = false;
                if (a.len >= 4 and a[3] != .none) {
                    stride = try self.intTuple(a[3]);
                    has_stride = true;
                    if (stride.len != shape.len) return error.InvalidHeader;
                }
                try self.push(.{ .tensor = .{
                    .storage = a[0].storage,
                    .offset = @intCast(a[1].int),
                    .shape = shape,
                    .stride = stride,
                    .has_stride = has_stride,
                } });
            },
            else => return error.UnsupportedFormat,
        }
    }
};

/// Load a PyTorch zip checkpoint (`model.pt`) into `table`, zero-copy where
/// possible. Only the pickle subset emitted by `torch.save` for a plain
/// state-dict of tensors is supported; anything else is rejected cleanly.
pub fn loadTorchZip(alloc: std.mem.Allocator, file_bytes: []const u8, table: *st.TensorTable) LoadError!void {
    var entries = try parseZip(alloc, file_bytes);
    defer entries.deinit();
    var pkl_name: ?[]const u8 = null;
    var prefix: []const u8 = "";
    var pit = entries.keyIterator();
    while (pit.next()) |k| {
        if (std.mem.eql(u8, k.*, "data.pkl") or std.mem.endsWith(u8, k.*, "/data.pkl")) {
            pkl_name = k.*;
            if (std.mem.lastIndexOfScalar(u8, k.*, '/')) |slash| prefix = k.*[0 .. slash + 1];
            break;
        }
    }
    const pname = pkl_name orelse return error.InvalidHeader;
    const pkl = entries.get(pname).?.data;
    if (pkl.len > max_pickle_bytes) return error.InvalidHeader;
    var up = Unpickler.init(alloc, pkl);
    defer up.deinit();
    const root = try up.run();
    if (root != .dict) return error.UnsupportedFormat;
    var count: usize = 0;
    for (root.dict.items) |entry| {
        if (entry.k != .str) continue;
        if (entry.v != .tensor) continue;
        const tv = entry.v.tensor;
        const es = tv.storage.dtype.elemSize() orelse continue;
        var name_buf: [1024]u8 = undefined;
        const entry_name = std.fmt.bufPrint(&name_buf, "{s}data/{s}", .{ prefix, tv.storage.id }) catch return error.InvalidHeader;
        const storage = entries.get(entry_name) orelse return error.InvalidHeader;
        var numel: usize = 1;
        for (tv.shape) |d| {
            if (d == 0) return error.DimensionMismatch;
            const r = @mulWithOverflow(numel, d);
            if (r[1] != 0) return error.ShapeOverflow;
            numel = r[0];
        }
        if (tv.shape.len == 0) numel = 1;
        if (tv.has_stride and tv.shape.len > 0) {
            var expect: usize = 1;
            var si: usize = tv.shape.len;
            while (si > 0) {
                si -= 1;
                if (tv.stride[si] != expect) return error.UnsupportedFormat;
                expect *= tv.shape[si];
            }
        }
        const need = @mulWithOverflow(numel, es);
        if (need[1] != 0) return error.ShapeOverflow;
        const byte_off = @mulWithOverflow(tv.offset, es);
        if (byte_off[1] != 0) return error.ShapeOverflow;
        if (byte_off[0] +| need[0] > storage.data.len) return error.OffsetOutOfBounds;
        var shape: [4]usize = .{ 0, 0, 0, 0 };
        for (tv.shape, 0..) |d, i| shape[i] = d;
        var view = dt.TensorView{
            .bytes = storage.data[byte_off[0]..][0..need[0]],
            .dtype = tv.storage.dtype,
            .shape = shape,
            .ndim = @intCast(tv.shape.len),
        };
        try view.validate();
        const name_copy = alloc.dupe(u8, entry.k.str) catch return error.OutOfMemory;
        table.put(name_copy, view) catch return error.OutOfMemory;
        count += 1;
        if (count > st.max_tensors) return error.InvalidHeader;
    }
    if (count == 0) return error.MissingTensor;
}

fn testZipEntry(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, centrals: *std.ArrayList([]u8), name: []const u8, data: []const u8) !void {
    const local_off = buf.items.len;
    var hdr: [30]u8 = @splat(0);
    std.mem.writeInt(u32, hdr[0..4], 0x04034b50, .little);
    std.mem.writeInt(u16, hdr[26..28], @intCast(name.len), .little);
    std.mem.writeInt(u32, hdr[18..22], @intCast(data.len), .little);
    std.mem.writeInt(u32, hdr[22..26], @intCast(data.len), .little);
    try buf.appendSlice(alloc, &hdr);
    try buf.appendSlice(alloc, name);
    try buf.appendSlice(alloc, data);
    var cen: [46]u8 = @splat(0);
    std.mem.writeInt(u32, cen[0..4], 0x02014b50, .little);
    std.mem.writeInt(u32, cen[20..24], @intCast(data.len), .little);
    std.mem.writeInt(u16, cen[28..30], @intCast(name.len), .little);
    std.mem.writeInt(u32, cen[42..46], @intCast(local_off), .little);
    const name_copy = try alloc.dupe(u8, name);
    const cen_buf = try alloc.alloc(u8, 46 + name.len);
    @memcpy(cen_buf[0..46], &cen);
    @memcpy(cen_buf[46..], name_copy);
    try centrals.append(alloc, cen_buf);
}

test "torch zip pickle subset roundtrip" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    // Pickle: OrderedDict{"w": _rebuild_tensor_v2(persid("storage",FloatStorage,"0","cpu",4),0,(2,2),(2,1),False,OrderedDict())}
    var pkl: std.ArrayList(u8) = .empty;
    defer pkl.deinit(alloc);
    const appendPkl = struct {
        fn f(list: *std.ArrayList(u8), al: std.mem.Allocator, bytes: []const u8) !void {
            try list.appendSlice(al, bytes);
        }
    }.f;
    try appendPkl(&pkl, alloc, "\x80\x02");
    try appendPkl(&pkl, alloc, "ccollections\nOrderedDict\n");
    try appendPkl(&pkl, alloc, ")R"); // OrderedDict()
    try appendPkl(&pkl, alloc, "X\x01\x00\x00\x00w"); // "w"
    try appendPkl(&pkl, alloc, "ctorch._utils\n_rebuild_tensor_v2\n");
    try appendPkl(&pkl, alloc, "("); // MARK args
    try appendPkl(&pkl, alloc, "(X\x07\x00\x00\x00storagectorch\nFloatStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x04tQ"); // persid
    try appendPkl(&pkl, alloc, "K\x00"); // offset 0
    try appendPkl(&pkl, alloc, "K\x02K\x02\x86"); // size (2,2)
    try appendPkl(&pkl, alloc, "K\x02K\x01\x86"); // stride (2,1)
    try appendPkl(&pkl, alloc, "\x89"); // False
    try appendPkl(&pkl, alloc, "ccollections\nOrderedDict\n)R"); // hooks
    try appendPkl(&pkl, alloc, "tR"); // tuple args + reduce
    try appendPkl(&pkl, alloc, "s."); // SETITEM, STOP

    const wdata = [_]f32{ 1, 2, 3, 4 };
    var zip: std.ArrayList(u8) = .empty;
    defer zip.deinit(alloc);
    var centrals: std.ArrayList([]u8) = .empty;
    defer centrals.deinit(alloc);
    try testZipEntry(&zip, alloc, &centrals, "model/data.pkl", pkl.items);
    try testZipEntry(&zip, alloc, &centrals, "model/data/0", std.mem.sliceAsBytes(wdata[0..]));
    const cd_off = zip.items.len;
    var cd_size: usize = 0;
    for (centrals.items) |c| {
        try zip.appendSlice(alloc, c);
        cd_size += c.len;
    }
    var eocd: [22]u8 = @splat(0);
    std.mem.writeInt(u32, eocd[0..4], 0x06054b50, .little);
    std.mem.writeInt(u16, eocd[8..10], @intCast(centrals.items.len), .little);
    std.mem.writeInt(u16, eocd[10..12], @intCast(centrals.items.len), .little);
    std.mem.writeInt(u32, eocd[12..16], @intCast(cd_size), .little);
    std.mem.writeInt(u32, eocd[16..20], @intCast(cd_off), .little);
    try zip.appendSlice(alloc, &eocd);

    var table = st.TensorTable.init(alloc);
    defer table.deinit();
    try loadTorchZip(alloc, zip.items, &table);
    const view = table.get("w") orelse return error.MissingTensor;
    try std.testing.expectEqual(@as(usize, 2), view.dim(0));
    try std.testing.expectEqual(@as(usize, 2), view.dim(1));
    try std.testing.expectEqual(@as(f32, 3), view.valueAtF32(2));
    // Truncated archive must error, not panic.
    var t2 = st.TensorTable.init(alloc);
    defer t2.deinit();
    try std.testing.expectError(error.Truncated, loadTorchZip(alloc, zip.items[0..20], &t2));
}
