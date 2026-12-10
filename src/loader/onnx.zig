//! Minimal ONNX (protobuf) model parser with no external dependencies.
//!
//! Only the structural subset needed by the graph interpreter is decoded:
//! ModelProto.graph (7) + metadata_props (14), GraphProto.nodes (1),
//! initializers (5), inputs (11) and outputs (12), plus the TensorProto and
//! AttributeProto payloads. Everything else is skipped by wire type.
//!
//! Memory model: byte strings (tensor names, raw_data, attribute strings,
//! metadata keys/values) borrow from the caller-provided `bytes` slice, which
//! must outlive the returned Graph. All structural arrays and unpacked numeric
//! payloads are owned by an `ArenaAllocator` embedded in the Graph (over the
//! allocator passed to `parse`); `Graph.deinit` releases the arena in one go.
//! The Graph is a move-only value: call `deinit` exactly once on the value
//! returned by `parse`. The `StringHashMap`s inside nodes must not be mutated
//! or deinited directly - their stored allocator is only valid while the
//! arena is alive.

const std = @import("std");
const dt = @import("dtype.zig");

pub const LoadError = dt.LoadError;

/// Hard limits so a malformed/hostile file cannot request unbounded memory.
pub const max_nodes: usize = 1_000_000;
pub const max_tensors: usize = 1_000_000;
pub const max_value_infos: usize = 1_000_000;
pub const max_dims: usize = 64;
pub const max_attr_elems: usize = 1 << 24;
pub const max_metadata: usize = 4096;

pub const TensorProto = struct {
    name: []const u8 = "",
    dims: []const usize = &.{},
    dtype: i32 = 0, // ONNX enum: 1=f32, 6=i32, 7=i64, 10=f16, ...
    raw: ?[]const u8 = null,
    floats: ?[]const f32 = null, // float_data, copied into aligned memory
    int64s: ?[]const i64 = null,
    int32s: ?[]const i32 = null,
};

pub const Attr = union(enum) {
    f: f32,
    i: i64,
    s: []const u8,
    t: TensorProto,
    floats: []const f32,
    ints: []const i64,
    strings: []const []const u8,
    /// Subgraph (If/Loop branch). Points into the owning Graph arena.
    g: *const GraphParts,
};

pub const Node = struct {
    op: []const u8 = "",
    name: []const u8 = "",
    inputs: []const []const u8 = &.{},
    outputs: []const []const u8 = &.{},
    attrs: std.StringHashMap(Attr), // keys borrowed from the file bytes
};

pub const ValueInfo = struct {
    name: []const u8 = "",
    dtype: i32 = 0, // ONNX elem_type (1=f32, 7=i64)
    dims: []const i64 = &.{}, // dim_value per dimension; dim_param -> -1
};

pub const MetadataProp = struct { key: []const u8, value: []const u8 };

pub const Graph = struct {
    nodes: []Node = &.{},
    initializers: []TensorProto = &.{},
    inputs: []ValueInfo = &.{},
    outputs: []ValueInfo = &.{},
    metadata: []MetadataProp = &.{},
    arena: std.heap.ArenaAllocator,

    pub fn init(alloc: std.mem.Allocator, bytes: []const u8) LoadError!Graph {
        return parse(alloc, bytes);
    }

    /// Releases every allocation owned by the Graph. Afterwards the Graph is
    /// empty; a second call is harmless. `bytes` is untouched (caller-owned).
    pub fn deinit(self: *Graph) void {
        self.arena.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.arena.child_allocator);
        self.nodes = &.{};
        self.initializers = &.{};
        self.inputs = &.{};
        self.outputs = &.{};
        self.metadata = &.{};
    }

    pub fn findInit(self: Graph, name: []const u8) ?TensorProto {
        for (self.initializers) |t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    pub fn attr(node: Node, key: []const u8) ?Attr {
        return node.attrs.get(key);
    }
};

// ---------------------------------------------------------------------------
// Protobuf primitives
// ---------------------------------------------------------------------------

fn readVarint(src: []const u8, pos: *usize) LoadError!u64 {
    var result: u64 = 0;
    var shift: u6 = 0;
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        if (pos.* >= src.len) return error.Truncated;
        const byte = src[pos.*];
        pos.* += 1;
        result |= @as(u64, byte & 0x7f) << shift;
        if (byte & 0x80 == 0) return result;
        if (i == 9) break;
        shift += 7;
    }
    return error.InvalidHeader;
}

fn readLen(src: []const u8, pos: *usize) LoadError![]const u8 {
    const len64 = try readVarint(src, pos);
    if (len64 > src.len - pos.*) return error.Truncated;
    const len: usize = @intCast(len64);
    const out = src[pos.*..][0..len];
    pos.* += len;
    return out;
}

fn readFixed32(src: []const u8, pos: *usize) LoadError!u32 {
    if (src.len - pos.* < 4) return error.Truncated;
    defer pos.* += 4;
    return std.mem.readInt(u32, src[pos.*..][0..4], .little);
}

fn asI32(v: u64) i32 {
    return @truncate(@as(i64, @bitCast(v)));
}

fn skipField(src: []const u8, pos: *usize, wire: u64) LoadError!void {
    switch (wire) {
        0 => _ = try readVarint(src, pos),
        1 => {
            if (src.len - pos.* < 8) return error.Truncated;
            pos.* += 8;
        },
        2 => _ = try readLen(src, pos),
        5 => {
            if (src.len - pos.* < 4) return error.Truncated;
            pos.* += 4;
        },
        else => return error.InvalidHeader,
    }
}

// ---------------------------------------------------------------------------
// TensorProto
// ---------------------------------------------------------------------------

fn parseTensor(alloc: std.mem.Allocator, src: []const u8) LoadError!TensorProto {
    var tp = TensorProto{};
    var dims: std.ArrayList(usize) = .empty;
    var floats: std.ArrayList(f32) = .empty;
    var i64s: std.ArrayList(i64) = .empty;
    var i32s: std.ArrayList(i32) = .empty;
    var has_floats = false;
    var has_i64s = false;
    var has_i32s = false;
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => { // dims: repeated int64, packed or not
                if (wire == 0) {
                    const d = try readVarint(src, &pos);
                    if (dims.items.len >= max_dims) return error.InvalidHeader;
                    dims.append(alloc, std.math.cast(usize, d) orelse return error.InvalidHeader) catch return error.OutOfMemory;
                } else if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    var sp: usize = 0;
                    while (sp < sub.len) {
                        const d = try readVarint(sub, &sp);
                        if (dims.items.len >= max_dims) return error.InvalidHeader;
                        dims.append(alloc, std.math.cast(usize, d) orelse return error.InvalidHeader) catch return error.OutOfMemory;
                    }
                } else try skipField(src, &pos, wire);
            },
            2 => { // data_type
                if (wire == 0) {
                    tp.dtype = asI32(try readVarint(src, &pos));
                } else try skipField(src, &pos, wire);
            },
            4 => { // float_data: packed fixed32 or repeated fixed32
                if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    if (sub.len % 4 != 0) return error.InvalidHeader;
                    const n = sub.len / 4;
                    if (floats.items.len + n > max_attr_elems) return error.InvalidHeader;
                    for (0..n) |idx| {
                        const bits = std.mem.readInt(u32, sub[idx * 4 ..][0..4], .little);
                        floats.append(alloc, @bitCast(bits)) catch return error.OutOfMemory;
                    }
                    has_floats = true;
                } else if (wire == 5) {
                    if (floats.items.len >= max_attr_elems) return error.InvalidHeader;
                    floats.append(alloc, @bitCast(try readFixed32(src, &pos))) catch return error.OutOfMemory;
                    has_floats = true;
                } else try skipField(src, &pos, wire);
            },
            5 => { // int32_data: packed varint or repeated varint
                if (wire == 0) {
                    if (i32s.items.len >= max_attr_elems) return error.InvalidHeader;
                    i32s.append(alloc, asI32(try readVarint(src, &pos))) catch return error.OutOfMemory;
                    has_i32s = true;
                } else if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    var sp: usize = 0;
                    while (sp < sub.len) {
                        if (i32s.items.len >= max_attr_elems) return error.InvalidHeader;
                        i32s.append(alloc, asI32(try readVarint(sub, &sp))) catch return error.OutOfMemory;
                    }
                    has_i32s = true;
                } else try skipField(src, &pos, wire);
            },
            7 => { // int64_data: packed varint or repeated varint
                if (wire == 0) {
                    if (i64s.items.len >= max_attr_elems) return error.InvalidHeader;
                    i64s.append(alloc, @bitCast(try readVarint(src, &pos))) catch return error.OutOfMemory;
                    has_i64s = true;
                } else if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    var sp: usize = 0;
                    while (sp < sub.len) {
                        if (i64s.items.len >= max_attr_elems) return error.InvalidHeader;
                        i64s.append(alloc, @bitCast(try readVarint(sub, &sp))) catch return error.OutOfMemory;
                    }
                    has_i64s = true;
                } else try skipField(src, &pos, wire);
            },
            8 => {
                if (wire == 2) tp.name = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            9 => {
                if (wire == 2) tp.raw = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    if (dims.items.len > 0) tp.dims = dims.toOwnedSlice(alloc) catch return error.OutOfMemory;
    if (has_floats) tp.floats = floats.toOwnedSlice(alloc) catch return error.OutOfMemory;
    if (has_i64s) tp.int64s = i64s.toOwnedSlice(alloc) catch return error.OutOfMemory;
    if (has_i32s) tp.int32s = i32s.toOwnedSlice(alloc) catch return error.OutOfMemory;
    return tp;
}

// ---------------------------------------------------------------------------
// AttributeProto
// ---------------------------------------------------------------------------

const AttrKV = struct { name: []const u8, value: Attr };

const AttrKind = enum { none, f, i, s, t, floats, ints, strings, g };

/// Maximum nesting depth for subgraph attributes (If branches).
pub const max_graph_depth: usize = 8;

fn parseAttr(alloc: std.mem.Allocator, src: []const u8, depth: usize) LoadError!?AttrKV {
    var name: []const u8 = "";
    var f: ?f32 = null;
    var i: ?i64 = null;
    var s: ?[]const u8 = null;
    var t: ?TensorProto = null;
    var g: ?*const GraphParts = null;
    var atype: i64 = 0;
    var has_floats = false;
    var has_ints = false;
    var has_strings = false;
    var floats: std.ArrayList(f32) = .empty;
    var ints: std.ArrayList(i64) = .empty;
    var strings: std.ArrayList([]const u8) = .empty;

    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        // Field numbers follow onnx.proto (AttributeProto):
        // name=1 f=2 i=3 s=4 t=5 g=6 floats=7 ints=8 strings=9 type=20.
        switch (field) {
            1 => {
                if (wire == 2) name = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            2 => {
                if (wire == 5) f = @bitCast(try readFixed32(src, &pos)) else try skipField(src, &pos, wire);
            },
            3 => {
                if (wire == 0) i = @bitCast(try readVarint(src, &pos)) else try skipField(src, &pos, wire);
            },
            4 => {
                if (wire == 2) s = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            5 => {
                if (wire == 2) t = try parseTensor(alloc, try readLen(src, &pos)) else try skipField(src, &pos, wire);
            },
            6 => { // g: subgraph (GraphProto), used by If branches
                if (wire == 2) {
                    const parts = try parseGraph(alloc, try readLen(src, &pos), depth + 1);
                    const holder = alloc.create(GraphParts) catch return error.OutOfMemory;
                    holder.* = parts;
                    g = holder;
                } else try skipField(src, &pos, wire);
            },
            7 => { // floats
                if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    if (sub.len % 4 != 0) return error.InvalidHeader;
                    const n = sub.len / 4;
                    if (floats.items.len + n > max_attr_elems) return error.InvalidHeader;
                    for (0..n) |idx| {
                        floats.append(alloc, @bitCast(std.mem.readInt(u32, sub[idx * 4 ..][0..4], .little))) catch return error.OutOfMemory;
                    }
                    has_floats = true;
                } else if (wire == 5) {
                    if (floats.items.len >= max_attr_elems) return error.InvalidHeader;
                    floats.append(alloc, @bitCast(try readFixed32(src, &pos))) catch return error.OutOfMemory;
                    has_floats = true;
                } else try skipField(src, &pos, wire);
            },
            8 => { // ints
                if (wire == 0) {
                    if (ints.items.len >= max_attr_elems) return error.InvalidHeader;
                    ints.append(alloc, @bitCast(try readVarint(src, &pos))) catch return error.OutOfMemory;
                    has_ints = true;
                } else if (wire == 2) {
                    const sub = try readLen(src, &pos);
                    var sp: usize = 0;
                    while (sp < sub.len) {
                        if (ints.items.len >= max_attr_elems) return error.InvalidHeader;
                        ints.append(alloc, @bitCast(try readVarint(sub, &sp))) catch return error.OutOfMemory;
                    }
                    has_ints = true;
                } else try skipField(src, &pos, wire);
            },
            9 => { // strings
                if (wire == 2) {
                    strings.append(alloc, try readLen(src, &pos)) catch return error.OutOfMemory;
                    has_strings = true;
                } else try skipField(src, &pos, wire);
            },
            20 => { // type
                if (wire == 0) atype = @bitCast(try readVarint(src, &pos)) else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }

    // AttributeType: 1 FLOAT, 2 INT, 3 STRING, 4 TENSOR, 5 GRAPH,
    // 6 FLOATS, 7 INTS, 8 STRINGS. Anything else (sparse tensor, type
    // proto, ...) is not representable in `Attr` and is dropped.
    const kind: AttrKind = blk: {
        if (atype != 0) {
            break :blk switch (atype) {
                1 => if (f != null) .f else .none,
                2 => if (i != null) .i else .none,
                3 => if (s != null) .s else .none,
                4 => if (t != null) .t else .none,
                5 => if (g != null) .g else .none,
                6 => .floats,
                7 => .ints,
                8 => .strings,
                else => .none,
            };
        }
        if (g != null) break :blk .g;
        if (t != null) break :blk .t;
        if (s != null) break :blk .s;
        if (has_floats) break :blk .floats;
        if (has_ints) break :blk .ints;
        if (has_strings) break :blk .strings;
        if (f != null) break :blk .f;
        if (i != null) break :blk .i;
        break :blk .none;
    };
    if (name.len == 0 or kind == .none) return null;
    return .{ .name = name, .value = switch (kind) {
        .none => unreachable,
        .f => .{ .f = f.? },
        .i => .{ .i = i.? },
        .s => .{ .s = s.? },
        .t => .{ .t = t.? },
        .g => .{ .g = g.? },
        .floats => .{ .floats = floats.toOwnedSlice(alloc) catch return error.OutOfMemory },
        .ints => .{ .ints = ints.toOwnedSlice(alloc) catch return error.OutOfMemory },
        .strings => .{ .strings = strings.toOwnedSlice(alloc) catch return error.OutOfMemory },
    } };
}

// ---------------------------------------------------------------------------
// NodeProto
// ---------------------------------------------------------------------------

fn parseNode(alloc: std.mem.Allocator, src: []const u8, depth: usize) LoadError!Node {
    var node = Node{ .attrs = std.StringHashMap(Attr).init(alloc) };
    var inputs: std.ArrayList([]const u8) = .empty;
    var outputs: std.ArrayList([]const u8) = .empty;
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => {
                if (wire == 2) {
                    inputs.append(alloc, try readLen(src, &pos)) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            2 => {
                if (wire == 2) {
                    outputs.append(alloc, try readLen(src, &pos)) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            3 => {
                if (wire == 2) node.name = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            4 => {
                if (wire == 2) node.op = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            5 => {
                if (wire == 2) {
                    if (try parseAttr(alloc, try readLen(src, &pos), depth)) |kv| {
                        node.attrs.put(kv.name, kv.value) catch return error.OutOfMemory;
                    }
                } else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    node.inputs = inputs.toOwnedSlice(alloc) catch return error.OutOfMemory;
    node.outputs = outputs.toOwnedSlice(alloc) catch return error.OutOfMemory;
    return node;
}

// ---------------------------------------------------------------------------
// ValueInfoProto / TypeProto
// ---------------------------------------------------------------------------

fn parseDim(alloc: std.mem.Allocator, src: []const u8, dims: *std.ArrayList(i64)) LoadError!void {
    var value: i64 = -1; // unknown / symbolic dimension
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => { // dim_value
                if (wire == 0) value = @bitCast(try readVarint(src, &pos)) else try skipField(src, &pos, wire);
            },
            2 => { // dim_param (symbolic) -> -1
                if (wire == 2) {
                    _ = try readLen(src, &pos);
                    value = -1;
                } else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    if (dims.items.len >= max_dims) return error.InvalidHeader;
    dims.append(alloc, value) catch return error.OutOfMemory;
}

fn parseShape(alloc: std.mem.Allocator, src: []const u8, dims: *std.ArrayList(i64)) LoadError!void {
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        if (field == 1 and wire == 2) {
            try parseDim(alloc, try readLen(src, &pos), dims);
        } else try skipField(src, &pos, wire);
    }
}

fn parseTensorType(alloc: std.mem.Allocator, src: []const u8, vi: *ValueInfo, dims: *std.ArrayList(i64)) LoadError!void {
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => { // elem_type
                if (wire == 0) vi.dtype = asI32(try readVarint(src, &pos)) else try skipField(src, &pos, wire);
            },
            2 => { // shape
                if (wire == 2) {
                    try parseShape(alloc, try readLen(src, &pos), dims);
                } else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
}

fn parseTypeProto(alloc: std.mem.Allocator, src: []const u8, vi: *ValueInfo, dims: *std.ArrayList(i64)) LoadError!void {
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        if (field == 1 and wire == 2) { // tensor_type
            try parseTensorType(alloc, try readLen(src, &pos), vi, dims);
        } else try skipField(src, &pos, wire);
    }
}

fn parseValueInfo(alloc: std.mem.Allocator, src: []const u8) LoadError!ValueInfo {
    var vi = ValueInfo{};
    var dims: std.ArrayList(i64) = .empty;
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => {
                if (wire == 2) vi.name = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            2 => { // type
                if (wire == 2) {
                    try parseTypeProto(alloc, try readLen(src, &pos), &vi, &dims);
                } else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    if (dims.items.len > 0) vi.dims = dims.toOwnedSlice(alloc) catch return error.OutOfMemory;
    return vi;
}

// ---------------------------------------------------------------------------
// GraphProto / ModelProto
// ---------------------------------------------------------------------------

pub const GraphParts = struct {
    nodes: []Node,
    initializers: []TensorProto,
    inputs: []ValueInfo,
    outputs: []ValueInfo,
};

fn parseGraph(alloc: std.mem.Allocator, src: []const u8, depth: usize) LoadError!GraphParts {
    if (depth > max_graph_depth) return error.InvalidHeader;
    var nodes: std.ArrayList(Node) = .empty;
    var inits: std.ArrayList(TensorProto) = .empty;
    var inputs: std.ArrayList(ValueInfo) = .empty;
    var outputs: std.ArrayList(ValueInfo) = .empty;
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => { // node
                if (wire == 2) {
                    if (nodes.items.len >= max_nodes) return error.InvalidHeader;
                    nodes.append(alloc, try parseNode(alloc, try readLen(src, &pos), depth)) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            5 => { // initializer
                if (wire == 2) {
                    if (inits.items.len >= max_tensors) return error.InvalidHeader;
                    inits.append(alloc, try parseTensor(alloc, try readLen(src, &pos))) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            11 => { // input
                if (wire == 2) {
                    if (inputs.items.len >= max_value_infos) return error.InvalidHeader;
                    inputs.append(alloc, try parseValueInfo(alloc, try readLen(src, &pos))) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            12 => { // output
                if (wire == 2) {
                    if (outputs.items.len >= max_value_infos) return error.InvalidHeader;
                    outputs.append(alloc, try parseValueInfo(alloc, try readLen(src, &pos))) catch return error.OutOfMemory;
                } else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    return .{
        .nodes = nodes.toOwnedSlice(alloc) catch return error.OutOfMemory,
        .initializers = inits.toOwnedSlice(alloc) catch return error.OutOfMemory,
        .inputs = inputs.toOwnedSlice(alloc) catch return error.OutOfMemory,
        .outputs = outputs.toOwnedSlice(alloc) catch return error.OutOfMemory,
    };
}

fn parseMetadataProp(src: []const u8) LoadError!MetadataProp {
    var mp = MetadataProp{ .key = "", .value = "" };
    var pos: usize = 0;
    while (pos < src.len) {
        const tag = try readVarint(src, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            1 => {
                if (wire == 2) mp.key = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            2 => {
                if (wire == 2) mp.value = try readLen(src, &pos) else try skipField(src, &pos, wire);
            },
            else => try skipField(src, &pos, wire),
        }
    }
    return mp;
}

pub fn parse(alloc: std.mem.Allocator, bytes: []const u8) LoadError!Graph {
    var arena = std.heap.ArenaAllocator.init(alloc);
    errdefer arena.deinit();
    const aa = arena.allocator();

    var graph_bytes: ?[]const u8 = null;
    var metadata: std.ArrayList(MetadataProp) = .empty;
    var pos: usize = 0;
    while (pos < bytes.len) {
        const tag = try readVarint(bytes, &pos);
        const field = tag >> 3;
        const wire = tag & 7;
        if (field == 0) return error.InvalidHeader;
        switch (field) {
            7 => { // graph
                if (wire == 2) {
                    graph_bytes = try readLen(bytes, &pos);
                } else try skipField(bytes, &pos, wire);
            },
            14 => { // metadata_props
                if (wire == 2) {
                    if (metadata.items.len >= max_metadata) return error.InvalidHeader;
                    metadata.append(aa, try parseMetadataProp(try readLen(bytes, &pos))) catch return error.OutOfMemory;
                } else try skipField(bytes, &pos, wire);
            },
            else => try skipField(bytes, &pos, wire),
        }
    }
    const gsrc = graph_bytes orelse return error.InvalidHeader;
    const parts = try parseGraph(aa, gsrc, 0);
    return .{
        .nodes = parts.nodes,
        .initializers = parts.initializers,
        .inputs = parts.inputs,
        .outputs = parts.outputs,
        .metadata = metadata.toOwnedSlice(aa) catch return error.OutOfMemory,
        .arena = arena,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Tiny protobuf writer used by the unit tests only.
const Pb = struct {
    fn varint(list: *std.ArrayList(u8), alloc: std.mem.Allocator, value: u64) !void {
        var v = value;
        while (v >= 0x80) {
            try list.append(alloc, @as(u8, @truncate(v)) | 0x80);
            v >>= 7;
        }
        try list.append(alloc, @truncate(v));
    }
    fn tag(list: *std.ArrayList(u8), alloc: std.mem.Allocator, field: u64, wire: u64) !void {
        try varint(list, alloc, (field << 3) | wire);
    }
    fn bytes(list: *std.ArrayList(u8), alloc: std.mem.Allocator, field: u64, data: []const u8) !void {
        try tag(list, alloc, field, 2);
        try varint(list, alloc, data.len);
        try list.appendSlice(alloc, data);
    }
    fn f32s(list: *std.ArrayList(u8), alloc: std.mem.Allocator, field: u64, values: []const f32) !void {
        var payload: std.ArrayList(u8) = .empty;
        for (values) |v| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(v), .little);
            try payload.appendSlice(alloc, &b);
        }
        try bytes(list, alloc, field, payload.items);
    }
    fn i64s(list: *std.ArrayList(u8), alloc: std.mem.Allocator, field: u64, values: []const i64) !void {
        var payload: std.ArrayList(u8) = .empty;
        for (values) |v| try varint(&payload, alloc, @bitCast(v));
        try bytes(list, alloc, field, payload.items);
    }
};

test "parse tiny onnx model with node, initializer, value infos and metadata" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    // AttributeProto: name="axis", i=3, type=INT(2).
    var attr: std.ArrayList(u8) = .empty;
    try Pb.bytes(&attr, aa, 1, "axis");
    try Pb.tag(&attr, aa, 3, 0);
    try Pb.varint(&attr, aa, 3);
    try Pb.tag(&attr, aa, 20, 0);
    try Pb.varint(&attr, aa, 2);

    // AttributeProto: name="alpha", f=0.5 (float).
    var attr_f: std.ArrayList(u8) = .empty;
    try Pb.bytes(&attr_f, aa, 1, "alpha");
    try Pb.tag(&attr_f, aa, 2, 5);
    var fb: [4]u8 = undefined;
    std.mem.writeInt(u32, &fb, @bitCast(@as(f32, 0.5)), .little);
    try attr_f.appendSlice(aa, &fb);

    // NodeProto: input "x", output "y", name "add0", op "Add", attributes.
    var node: std.ArrayList(u8) = .empty;
    try Pb.bytes(&node, aa, 1, "x");
    try Pb.bytes(&node, aa, 2, "y");
    try Pb.bytes(&node, aa, 3, "add0");
    try Pb.bytes(&node, aa, 4, "Add");
    try Pb.bytes(&node, aa, 5, attr.items);
    try Pb.bytes(&node, aa, 5, attr_f.items);

    // TensorProto: dims=[2,3], data_type=f32, float_data=1..6, name="w".
    var tp: std.ArrayList(u8) = .empty;
    try Pb.i64s(&tp, aa, 1, &[_]i64{ 2, 3 });
    try Pb.tag(&tp, aa, 2, 0);
    try Pb.varint(&tp, aa, 1);
    try Pb.f32s(&tp, aa, 4, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    try Pb.bytes(&tp, aa, 8, "w");

    // ValueInfoProto input: name="x", type -> tensor_type(elem_type=f32,
    // shape [1, 128, symbolic "seq"]).
    var shape: std.ArrayList(u8) = .empty;
    for ([_]i64{ 1, 128 }) |d| {
        var dim: std.ArrayList(u8) = .empty;
        try Pb.tag(&dim, aa, 1, 0);
        try Pb.varint(&dim, aa, @intCast(d));
        try Pb.bytes(&shape, aa, 1, dim.items);
    }
    var sym_dim: std.ArrayList(u8) = .empty;
    try Pb.bytes(&sym_dim, aa, 2, "seq");
    try Pb.bytes(&shape, aa, 1, sym_dim.items);
    var tensor_type: std.ArrayList(u8) = .empty;
    try Pb.tag(&tensor_type, aa, 1, 0);
    try Pb.varint(&tensor_type, aa, 1);
    try Pb.bytes(&tensor_type, aa, 2, shape.items);
    var type_proto: std.ArrayList(u8) = .empty;
    try Pb.bytes(&type_proto, aa, 1, tensor_type.items);
    var vi_in: std.ArrayList(u8) = .empty;
    try Pb.bytes(&vi_in, aa, 1, "x");
    try Pb.bytes(&vi_in, aa, 2, type_proto.items);

    // ValueInfoProto output: name="y" only.
    var vi_out: std.ArrayList(u8) = .empty;
    try Pb.bytes(&vi_out, aa, 1, "y");

    // GraphProto.
    var graph: std.ArrayList(u8) = .empty;
    try Pb.bytes(&graph, aa, 1, node.items);
    try Pb.bytes(&graph, aa, 5, tp.items);
    try Pb.bytes(&graph, aa, 11, vi_in.items);
    try Pb.bytes(&graph, aa, 12, vi_out.items);

    // ModelProto: graph + one metadata prop.
    var model: std.ArrayList(u8) = .empty;
    try Pb.bytes(&model, aa, 7, graph.items);
    var meta: std.ArrayList(u8) = .empty;
    try Pb.bytes(&meta, aa, 1, "model_type");
    try Pb.bytes(&meta, aa, 2, "zipformer");
    try Pb.bytes(&model, aa, 14, meta.items);

    var g = try parse(a, model.items);
    defer g.deinit();

    try std.testing.expectEqual(@as(usize, 1), g.nodes.len);
    const n = g.nodes[0];
    try std.testing.expectEqualStrings("Add", n.op);
    try std.testing.expectEqualStrings("add0", n.name);
    try std.testing.expectEqual(@as(usize, 1), n.inputs.len);
    try std.testing.expectEqualStrings("x", n.inputs[0]);
    try std.testing.expectEqualStrings("y", n.outputs[0]);
    try std.testing.expectEqual(@as(i64, 3), Graph.attr(n, "axis").?.i);
    try std.testing.expectEqual(@as(f32, 0.5), Graph.attr(n, "alpha").?.f);

    const w = g.findInit("w").?;
    try std.testing.expectEqualSlices(usize, &[_]usize{ 2, 3 }, w.dims);
    try std.testing.expectEqual(@as(i32, 1), w.dtype);
    try std.testing.expectEqual(@as(f32, 5), w.floats.?[4]);
    try std.testing.expect(g.findInit("nope") == null);

    try std.testing.expectEqual(@as(usize, 1), g.inputs.len);
    try std.testing.expectEqualStrings("x", g.inputs[0].name);
    try std.testing.expectEqual(@as(i32, 1), g.inputs[0].dtype);
    try std.testing.expectEqualSlices(i64, &[_]i64{ 1, 128, -1 }, g.inputs[0].dims);
    try std.testing.expectEqualStrings("y", g.outputs[0].name);

    try std.testing.expectEqual(@as(usize, 1), g.metadata.len);
    try std.testing.expectEqualStrings("model_type", g.metadata[0].key);
    try std.testing.expectEqualStrings("zipformer", g.metadata[0].value);
}

test "parse subgraph attribute (If branch)" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    // Branch GraphProto: one Identity node xid -> tout, output tout.
    var bnode: std.ArrayList(u8) = .empty;
    try Pb.bytes(&bnode, aa, 1, "xid");
    try Pb.bytes(&bnode, aa, 2, "tout");
    try Pb.bytes(&bnode, aa, 4, "Identity");
    var bout: std.ArrayList(u8) = .empty;
    try Pb.bytes(&bout, aa, 1, "tout");
    var branch: std.ArrayList(u8) = .empty;
    try Pb.bytes(&branch, aa, 1, bnode.items);
    try Pb.bytes(&branch, aa, 12, bout.items);

    // AttributeProto: name="then_branch", g=<branch>, type=GRAPH(5).
    var attr: std.ArrayList(u8) = .empty;
    try Pb.bytes(&attr, aa, 1, "then_branch");
    try Pb.bytes(&attr, aa, 6, branch.items);
    try Pb.tag(&attr, aa, 20, 0);
    try Pb.varint(&attr, aa, 5);

    // NodeProto: If, input "cond", output "y", with the branch attr.
    var node: std.ArrayList(u8) = .empty;
    try Pb.bytes(&node, aa, 1, "cond");
    try Pb.bytes(&node, aa, 2, "y");
    try Pb.bytes(&node, aa, 4, "If");
    try Pb.bytes(&node, aa, 5, attr.items);

    var graph: std.ArrayList(u8) = .empty;
    try Pb.bytes(&graph, aa, 1, node.items);
    var model: std.ArrayList(u8) = .empty;
    try Pb.bytes(&model, aa, 7, graph.items);

    var g = try parse(a, model.items);
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 1), g.nodes.len);
    const n = g.nodes[0];
    try std.testing.expectEqualStrings("If", n.op);
    const sub = Graph.attr(n, "then_branch").?;
    try std.testing.expect(sub == .g);
    try std.testing.expectEqual(@as(usize, 1), sub.g.nodes.len);
    try std.testing.expectEqualStrings("Identity", sub.g.nodes[0].op);
    try std.testing.expectEqualStrings("xid", sub.g.nodes[0].inputs[0]);
    try std.testing.expectEqual(@as(usize, 1), sub.g.outputs.len);
    try std.testing.expectEqualStrings("tout", sub.g.outputs[0].name);
}

test "malformed onnx input returns errors instead of panicking" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidHeader, parse(a, ""));
    // field 7 (graph), wire 2, length 5 but only one byte follows -> truncated
    try std.testing.expectError(error.Truncated, parse(a, "\x3a\x05\x00"));
    // field 1, wire 7 (invalid) -> InvalidHeader
    try std.testing.expectError(error.InvalidHeader, parse(a, "\x0f"));
    // unterminated 10-byte varint -> InvalidHeader (no shift overflow)
    try std.testing.expectError(error.InvalidHeader, parse(a, "\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"));
    // graph present but empty -> valid empty graph
    var g = try parse(a, "\x3a\x00");
    defer g.deinit();
    try std.testing.expectEqual(@as(usize, 0), g.nodes.len);
    try std.testing.expectEqual(@as(usize, 0), g.metadata.len);
}
