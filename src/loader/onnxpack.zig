//! ONNX protobuf slimming helpers for `.zpack` conversion.
//!
//! This is deliberately a byte-level protobuf transformer rather than a
//! semantic ONNX rewrite.  All unknown fields, nodes, attributes and subgraphs
//! are copied unchanged.  Only selected top-level graph initializer payloads
//! are removed; their TensorProto metadata (name, dtype and dimensions) is
//! preserved so the runtime can bind the same graph while resolving the data
//! from zpack's external tensor table.

const std = @import("std");
const dt = @import("dtype.zig");

pub const LoadError = dt.LoadError;

const Field = struct {
    number: u32,
    wire: u64,
    tag_start: usize,
    end: usize,
    payload: []const u8,
};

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

fn appendVarint(out: *std.ArrayList(u8), alloc: std.mem.Allocator, value: u64) LoadError!void {
    var v = value;
    while (true) {
        const byte: u8 = @intCast(v & 0x7f);
        v >>= 7;
        out.append(alloc, if (v == 0) byte else byte | 0x80) catch return error.OutOfMemory;
        if (v == 0) break;
    }
}

fn nextField(src: []const u8, pos: *usize) LoadError!Field {
    const tag_start = pos.*;
    const tag = try readVarint(src, pos);
    const number64 = tag >> 3;
    if (number64 == 0 or number64 > std.math.maxInt(u32)) return error.InvalidHeader;
    const wire = tag & 7;
    var payload: []const u8 = "";
    switch (wire) {
        0 => {
            const start = pos.*;
            _ = try readVarint(src, pos);
            payload = src[start..pos.*];
        },
        1 => {
            if (src.len - pos.* < 8) return error.Truncated;
            payload = src[pos.*..][0..8];
            pos.* += 8;
        },
        2 => {
            const len64 = try readVarint(src, pos);
            if (len64 > src.len - pos.*) return error.Truncated;
            const len: usize = @intCast(len64);
            payload = src[pos.*..][0..len];
            pos.* += len;
        },
        5 => {
            if (src.len - pos.* < 4) return error.Truncated;
            payload = src[pos.*..][0..4];
            pos.* += 4;
        },
        else => return error.InvalidHeader,
    }
    return .{ .number = @intCast(number64), .wire = wire, .tag_start = tag_start, .end = pos.*, .payload = payload };
}

fn appendFieldCopy(out: *std.ArrayList(u8), alloc: std.mem.Allocator, src: []const u8, field: Field) LoadError!void {
    out.appendSlice(alloc, src[field.tag_start..field.end]) catch return error.OutOfMemory;
}

fn appendLenDelimited(out: *std.ArrayList(u8), alloc: std.mem.Allocator, number: u32, payload: []const u8) LoadError!void {
    try appendVarint(out, alloc, (@as(u64, number) << 3) | 2);
    try appendVarint(out, alloc, payload.len);
    out.appendSlice(alloc, payload) catch return error.OutOfMemory;
}

fn nameIsExtracted(name: []const u8, extracted: []const []const u8) bool {
    for (extracted) |candidate| {
        if (std.mem.eql(u8, name, candidate)) return true;
    }
    return false;
}

fn tensorName(src: []const u8) LoadError![]const u8 {
    var pos: usize = 0;
    while (pos < src.len) {
        const field = try nextField(src, &pos);
        if (field.number == 8 and field.wire == 2) return field.payload;
    }
    return "";
}

fn slimTensor(alloc: std.mem.Allocator, src: []const u8) LoadError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (pos < src.len) {
        const field = try nextField(src, &pos);
        // TensorProto.raw_data is field 9.  Extracted tensors keep every
        // other field, including dims/data_type/name and any unknown fields.
        if (field.number == 9) continue;
        try appendFieldCopy(&out, alloc, src, field);
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

fn slimGraph(alloc: std.mem.Allocator, src: []const u8, extracted: []const []const u8) LoadError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var pos: usize = 0;
    while (pos < src.len) {
        const field = try nextField(src, &pos);
        if (field.number == 5 and field.wire == 2) {
            const name = try tensorName(field.payload);
            if (nameIsExtracted(name, extracted)) {
                const slim = try slimTensor(alloc, field.payload);
                defer alloc.free(slim);
                try appendLenDelimited(&out, alloc, 5, slim);
            } else {
                try appendFieldCopy(&out, alloc, src, field);
            }
        } else {
            try appendFieldCopy(&out, alloc, src, field);
        }
    }
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// Copy an ONNX ModelProto while removing `raw_data` from the named
/// top-level graph initializers.  `extracted` names are the original ONNX
/// initializer names, without any zpack namespace prefix.
pub fn slimModel(alloc: std.mem.Allocator, src: []const u8, extracted: []const []const u8) LoadError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var saw_graph = false;
    var pos: usize = 0;
    while (pos < src.len) {
        const field = try nextField(src, &pos);
        if (field.number == 7 and field.wire == 2) {
            saw_graph = true;
            const graph = try slimGraph(alloc, field.payload, extracted);
            defer alloc.free(graph);
            try appendLenDelimited(&out, alloc, 7, graph);
        } else {
            try appendFieldCopy(&out, alloc, src, field);
        }
    }
    if (!saw_graph) return error.InvalidHeader;
    return out.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

test "slimModel removes only selected raw initializer payloads" {
    const alloc = std.testing.allocator;
    // TensorProto: dims=[2], data_type=f32, name="w", raw_data eight bytes.
    var tensor: std.ArrayList(u8) = .empty;
    defer tensor.deinit(alloc);
    try appendVarint(&tensor, alloc, (1 << 3) | 0);
    try appendVarint(&tensor, alloc, 2);
    try appendVarint(&tensor, alloc, (2 << 3) | 0);
    try appendVarint(&tensor, alloc, 1);
    try appendLenDelimited(&tensor, alloc, 8, "w");
    try appendLenDelimited(&tensor, alloc, 9, "12345678");

    // GraphProto: one initializer.
    var graph: std.ArrayList(u8) = .empty;
    defer graph.deinit(alloc);
    try appendLenDelimited(&graph, alloc, 5, tensor.items);

    // ModelProto: one graph plus an unknown varint field that must survive.
    var model: std.ArrayList(u8) = .empty;
    defer model.deinit(alloc);
    try appendLenDelimited(&model, alloc, 7, graph.items);
    try appendVarint(&model, alloc, (99 << 3) | 0);
    try appendVarint(&model, alloc, 17);

    const slim = try slimModel(alloc, model.items, &.{"w"});
    defer alloc.free(slim);
    try std.testing.expect(std.mem.indexOf(u8, slim, "12345678") == null);
    try std.testing.expect(std.mem.indexOf(u8, slim, "w") != null);

    const unchanged = try slimModel(alloc, model.items, &.{"other"});
    defer alloc.free(unchanged);
    try std.testing.expect(std.mem.indexOf(u8, unchanged, "12345678") != null);
}
