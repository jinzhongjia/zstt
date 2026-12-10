//! Minimal ONNX graph interpreter: a subset of the ops used by the
//! Zipformer/X-ASR exports, with f32 and i64 tensors (bool is i64 0/1).
//! Shapes are computed at runtime, exactly like the ONNX graph does.
const std = @import("std");
pub const onnx = @import("onnx.zig");
const dt = @import("dtype.zig");
const dispatch = @import("../kernels/dispatch.zig");
const pool = @import("../kernels/pool.zig");

pub const LoadError = dt.LoadError;

pub const Tensor = struct {
    shape: []usize,
    kind: Kind,
    owned: bool = true,

    pub const Kind = union(enum) {
        f32: []f32,
        i64: []i64,
    };

    pub fn numel(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }
    pub fn f(self: Tensor) []f32 {
        return self.kind.f32;
    }
    pub fn i(self: Tensor) []i64 {
        return self.kind.i64;
    }
    pub fn deinit(self: Tensor, alloc: std.mem.Allocator) void {
        alloc.free(self.shape);
        if (!self.owned) return;
        switch (self.kind) {
            .f32 => |d| alloc.free(d),
            .i64 => |d| alloc.free(d),
        }
    }
};

fn prod(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

fn dupeShape(alloc: std.mem.Allocator, shape: []const usize) LoadError![]usize {
    return alloc.dupe(usize, shape) catch return error.OutOfMemory;
}

pub const Session = struct {
    alloc: std.mem.Allocator,
    graph: onnx.Graph,
    env: std.StringHashMap(Tensor),
    refs: std.StringHashMap(usize),
    keep: std.StringHashMap(void),
    trans_cache: std.StringHashMap([]f32),
    initialized: bool = false,

    pub fn init(alloc: std.mem.Allocator, graph: onnx.Graph) LoadError!Session {
        return .{
            .alloc = alloc,
            .graph = graph,
            .env = std.StringHashMap(Tensor).init(alloc),
            .refs = std.StringHashMap(usize).init(alloc),
            .keep = std.StringHashMap(void).init(alloc),
            .trans_cache = std.StringHashMap([]f32).init(alloc),
        };
    }

    pub fn deinit(self: *Session) void {
        var it = self.env.valueIterator();
        while (it.next()) |t| t.deinit(self.alloc);
        self.env.deinit();
        self.refs.deinit();
        self.keep.deinit();
        self.trans_cache.deinit();
    }

    fn bumpRef(self: *Session, name: []const u8) LoadError!void {
        if (name.len == 0) return;
        const gop = self.refs.getOrPut(name) catch return error.OutOfMemory;
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
    }

    /// Materialize initializers and compute reference counts.
    pub fn start(self: *Session) LoadError!void {
        for (self.graph.initializers) |tp| {
            const t = try tensorFromProto(self.alloc, tp);
            self.env.put(tp.name, t) catch return error.OutOfMemory;
            self.keep.put(tp.name, {}) catch return error.OutOfMemory;
        }
        for (self.graph.nodes) |node| {
            for (node.inputs) |in| try self.bumpRef(in);
            for (node.outputs) |out| {
                if (out.len > 0) {
                    const gop = self.refs.getOrPut(out) catch return error.OutOfMemory;
                    if (!gop.found_existing) gop.value_ptr.* = 0;
                }
            }
        }
        for (self.graph.outputs) |out| try self.bumpRef(out.name);
        self.initialized = true;
    }

    /// Drop everything from the previous run except initializers, so the same
    /// Session can execute the graph again (e.g. per streaming chunk).
    pub fn resetRun(self: *Session) LoadError!void {
        var doomed: std.ArrayList([]const u8) = .empty;
        defer doomed.deinit(self.alloc);
        var it = self.env.keyIterator();
        while (it.next()) |k| {
            if (self.keep.contains(k.*)) continue;
            doomed.append(self.alloc, k.*) catch return error.OutOfMemory;
        }
        for (doomed.items) |k| {
            if (self.env.fetchRemove(k)) |kv| kv.value.deinit(self.alloc);
        }
        self.refs.clearRetainingCapacity();
        for (self.graph.nodes) |node| {
            for (node.inputs) |in| try self.bumpRef(in);
            for (node.outputs) |out| {
                if (out.len > 0) {
                    const gop = self.refs.getOrPut(out) catch return error.OutOfMemory;
                    if (!gop.found_existing) gop.value_ptr.* = 0;
                }
            }
        }
        for (self.graph.outputs) |out| try self.bumpRef(out.name);
    }

    pub fn setInput(self: *Session, name: []const u8, t: Tensor) LoadError!void {
        if (!self.initialized) try self.start();
        // Count the graph input like one extra consumer.
        const gop = self.refs.getOrPut(name) catch return error.OutOfMemory;
        if (!gop.found_existing) gop.value_ptr.* = 0;
        gop.value_ptr.* += 1;
        self.env.put(name, t) catch return error.OutOfMemory;
    }

    pub fn get(self: *Session, name: []const u8) ?Tensor {
        return self.env.get(name);
    }

    fn input(self: *Session, name: []const u8) LoadError!Tensor {
        if (name.len == 0) return error.InvalidHeader;
        return self.env.get(name) orelse error.MissingTensor;
    }

    fn releaseInput(self: *Session, name: []const u8) void {
        if (name.len == 0) return;
        const gop = self.refs.getEntry(name) orelse return;
        if (gop.value_ptr.* > 0) gop.value_ptr.* -= 1;
        if (gop.value_ptr.* == 0) {
            // Initializers stay owned by the session until deinit.
            if (self.keep.contains(name)) return;
            if (self.env.fetchRemove(name)) |kv| kv.value.deinit(self.alloc);
        }
    }

    fn putOutput(self: *Session, name: []const u8, t: Tensor) LoadError!void {
        if (name.len == 0) return;
        self.env.put(name, t) catch return error.OutOfMemory;
    }

    /// Run all nodes. Graph outputs stay in `env`.
    pub fn run(self: *Session) LoadError!void {
        if (!self.initialized) try self.start();
        for (self.graph.nodes) |node| {
            try runNode(self, node);
            for (node.inputs) |in| self.releaseInput(in);
        }
    }
};

fn tensorFromProto(alloc: std.mem.Allocator, tp: onnx.TensorProto) LoadError!Tensor {
    const shape = alloc.dupe(usize, tp.dims) catch return error.OutOfMemory;
    errdefer alloc.free(shape);
    const n = prod(shape);
    switch (tp.dtype) {
        1 => { // f32
            const data = alloc.alloc(f32, n) catch return error.OutOfMemory;
            if (tp.raw) |raw| {
                if (raw.len < n * 4) return error.Truncated;
                @memcpy(std.mem.sliceAsBytes(data), raw[0 .. n * 4]);
            } else if (tp.floats) |fl| {
                for (0..n) |i| data[i] = if (i < fl.len) fl[i] else 0;
            } else return error.InvalidHeader;
            return .{ .shape = shape, .kind = .{ .f32 = data }, .owned = true };
        },
        7 => { // i64
            const data = alloc.alloc(i64, n) catch return error.OutOfMemory;
            if (tp.raw) |raw| {
                if (raw.len < n * 8) return error.Truncated;
                @memcpy(std.mem.sliceAsBytes(data), raw[0 .. n * 8]);
            } else if (tp.int64s) |il| {
                for (0..n) |i| data[i] = if (i < il.len) il[i] else 0;
            } else if (tp.int32s) |i32s| {
                for (0..n) |i| data[i] = if (i < i32s.len) i32s[i] else 0;
            } else return error.InvalidHeader;
            return .{ .shape = shape, .kind = .{ .i64 = data }, .owned = true };
        },
        9 => { // bool -> i64 0/1
            const data = alloc.alloc(i64, n) catch return error.OutOfMemory;
            if (tp.raw) |raw| {
                if (raw.len < n) return error.Truncated;
                for (0..n) |i| data[i] = @intFromBool(raw[i] != 0);
            } else if (tp.int32s) |i32s| {
                for (0..n) |i| data[i] = @intFromBool(i < i32s.len and i32s[i] != 0);
            } else return error.InvalidHeader;
            return .{ .shape = shape, .kind = .{ .i64 = data }, .owned = true };
        },
        else => return error.UnsupportedFormat,
    }
}

// ---------------------------------------------------------------------------
// Tensor construction helpers
// ---------------------------------------------------------------------------

fn newF32(alloc: std.mem.Allocator, shape: []const usize) LoadError!Tensor {
    const sh = try dupeShape(alloc, shape);
    errdefer alloc.free(sh);
    const data = alloc.alloc(f32, prod(shape)) catch return error.OutOfMemory;
    return .{ .shape = sh, .kind = .{ .f32 = data } };
}

fn newI64(alloc: std.mem.Allocator, shape: []const usize) LoadError!Tensor {
    const sh = try dupeShape(alloc, shape);
    errdefer alloc.free(sh);
    const data = alloc.alloc(i64, prod(shape)) catch return error.OutOfMemory;
    return .{ .shape = sh, .kind = .{ .i64 = data } };
}

fn cloneTensor(alloc: std.mem.Allocator, t: Tensor) LoadError!Tensor {
    const sh = try dupeShape(alloc, t.shape);
    errdefer alloc.free(sh);
    switch (t.kind) {
        .f32 => |d| {
            const c = alloc.dupe(f32, d) catch return error.OutOfMemory;
            return .{ .shape = sh, .kind = .{ .f32 = c } };
        },
        .i64 => |d| {
            const c = alloc.dupe(i64, d) catch return error.OutOfMemory;
            return .{ .shape = sh, .kind = .{ .i64 = c } };
        },
    }
}

fn attrInt(node: onnx.Node, key: []const u8, def: i64) i64 {
    const a = node.attrs.get(key) orelse return def;
    return switch (a) {
        .i => |v| v,
        else => def,
    };
}

fn attrInts(node: onnx.Node, key: []const u8) ?[]const i64 {
    const a = node.attrs.get(key) orelse return null;
    return switch (a) {
        .ints => |v| v,
        else => null,
    };
}

fn attrFloats(node: onnx.Node, key: []const u8) ?[]const f32 {
    const a = node.attrs.get(key) orelse return null;
    return switch (a) {
        .floats => |v| v,
        else => null,
    };
}

// ---------------------------------------------------------------------------
// Broadcasting helpers
// ---------------------------------------------------------------------------

fn broadcastShape(alloc: std.mem.Allocator, a: []const usize, b: []const usize) LoadError![]usize {
    const rank = @max(a.len, b.len);
    const out = alloc.alloc(usize, rank) catch return error.OutOfMemory;
    for (0..rank) |i| {
        const ad = if (i < rank - a.len) 1 else a[i - (rank - a.len)];
        const bd = if (i < rank - b.len) 1 else b[i - (rank - b.len)];
        if (ad != bd and ad != 1 and bd != 1) return error.DimensionMismatch;
        out[i] = @max(ad, bd);
    }
    return out;
}

pub const BinOp = enum { add, sub, mul, div, pow, max };

fn applyBinF(op: BinOp, x: f32, y: f32) f32 {
    return switch (op) {
        .add => x + y,
        .sub => x - y,
        .mul => x * y,
        .div => x / y,
        .pow => std.math.pow(f32, x, y),
        .max => @max(x, y),
    };
}

fn applyBinI(op: BinOp, x: i64, y: i64) i64 {
    return switch (op) {
        .add => x + y,
        .sub => x - y,
        .mul => x * y,
        .div => if (y == 0) 0 else @divTrunc(x, y),
        .pow => std.math.pow(i64, x, y),
        .max => @max(x, y),
    };
}

fn binaryF32(alloc: std.mem.Allocator, a: Tensor, b: Tensor, op: BinOp) LoadError!Tensor {
    const out_shape = try broadcastShape(alloc, a.shape, b.shape);
    errdefer alloc.free(out_shape);
    const n = prod(out_shape);
    const data = alloc.alloc(f32, n) catch return error.OutOfMemory;
    const av = a.kind.f32;
    const bv = b.kind.f32;
    const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
    defer alloc.free(idx);
    @memset(idx, 0);
    const astrides = try stridesFor(alloc, a.shape, out_shape);
    defer alloc.free(astrides);
    const bstrides = try stridesFor(alloc, b.shape, out_shape);
    defer alloc.free(bstrides);
    var ao: usize = 0;
    var bo: usize = 0;
    for (0..n) |e| {
        data[e] = applyBinF(op, av[ao], bv[bo]);
        // increment multi-index (last dim fastest)
        var k: usize = out_shape.len;
        while (k > 0) {
            k -= 1;
            idx[k] += 1;
            if (k < astrides.len) ao += astrides[k];
            if (k < bstrides.len) bo += bstrides[k];
            if (idx[k] < out_shape[k]) break;
            idx[k] = 0;
            if (k < astrides.len) ao -= astrides[k] * out_shape[k];
            if (k < bstrides.len) bo -= bstrides[k] * out_shape[k];
        }
    }
    return .{ .shape = out_shape, .kind = .{ .f32 = data } };
}

/// Strides of `shape` broadcast into `out_shape` (leading dims ignored).
fn stridesFor(alloc: std.mem.Allocator, shape: []const usize, out_shape: []const usize) LoadError![]usize {
    const out = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
    @memset(out, 0);
    const shift = out_shape.len - shape.len;
    var stride: usize = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        out[shift + i] = if (shape[i] == 1) 0 else stride;
        stride *= shape[i];
    }
    return out;
}

fn advance(shape: []const usize, idx: []usize, as: []const usize, bs: []const usize, ao: *usize, bo: *usize) void {
    var q: usize = shape.len;
    while (q > 0) {
        q -= 1;
        idx[q] += 1;
        ao.* += as[q];
        bo.* += bs[q];
        if (idx[q] < shape[q]) break;
        idx[q] = 0;
        ao.* -= as[q] * shape[q];
        bo.* -= bs[q] * shape[q];
    }
}

fn binaryI64(alloc: std.mem.Allocator, a: Tensor, b: Tensor, op: BinOp) LoadError!Tensor {
    const out_shape = try broadcastShape(alloc, a.shape, b.shape);
    errdefer alloc.free(out_shape);
    const n = prod(out_shape);
    const data = alloc.alloc(i64, n) catch return error.OutOfMemory;
    const av = a.kind.i64;
    const bv = b.kind.i64;
    const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
    defer alloc.free(idx);
    @memset(idx, 0);
    const astrides = try stridesFor(alloc, a.shape, out_shape);
    defer alloc.free(astrides);
    const bstrides = try stridesFor(alloc, b.shape, out_shape);
    defer alloc.free(bstrides);
    var ao: usize = 0;
    var bo: usize = 0;
    for (0..n) |e| {
        data[e] = applyBinI(op, av[ao], bv[bo]);
        var k: usize = out_shape.len;
        while (k > 0) {
            k -= 1;
            idx[k] += 1;
            if (k < astrides.len) ao += astrides[k];
            if (k < bstrides.len) bo += bstrides[k];
            if (idx[k] < out_shape[k]) break;
            idx[k] = 0;
            if (k < astrides.len) ao -= astrides[k] * out_shape[k];
            if (k < bstrides.len) bo -= bstrides[k] * out_shape[k];
        }
    }
    return .{ .shape = out_shape, .kind = .{ .i64 = data } };
}

// ---------------------------------------------------------------------------
// Node dispatch
// ---------------------------------------------------------------------------

fn runNode(s: *Session, node: onnx.Node) LoadError!void {
    const alloc = s.alloc;
    const op = node.op;
    if (std.mem.eql(u8, op, "Constant")) {
        if (node.attrs.get("value")) |a| {
            switch (a) {
                .t => |tp| try s.putOutput(node.outputs[0], try tensorFromProto(alloc, tp)),
                else => return error.UnsupportedFormat,
            }
            return;
        }
        if (node.attrs.get("value_float")) |v| {
            const out = try newF32(alloc, &.{});
            out.kind.f32[0] = v.f;
            try s.putOutput(node.outputs[0], out);
            return;
        }
        if (node.attrs.get("value_int")) |v| {
            const out = try newI64(alloc, &.{});
            out.kind.i64[0] = v.i;
            try s.putOutput(node.outputs[0], out);
            return;
        }
        if (node.attrs.get("value_floats")) |v| {
            const out = try newF32(alloc, &.{v.floats.len});
            @memcpy(out.kind.f32, v.floats);
            try s.putOutput(node.outputs[0], out);
            return;
        }
        if (node.attrs.get("value_ints")) |v| {
            const out = try newI64(alloc, &.{v.ints.len});
            @memcpy(out.kind.i64, v.ints);
            try s.putOutput(node.outputs[0], out);
            return;
        }
        return error.InvalidHeader;
    }
    if (std.mem.eql(u8, op, "Add") or std.mem.eql(u8, op, "Sub") or std.mem.eql(u8, op, "Mul") or std.mem.eql(u8, op, "Div") or std.mem.eql(u8, op, "Pow") or std.mem.eql(u8, op, "Max")) {
        const a = try s.input(node.inputs[0]);
        const b = try s.input(node.inputs[1]);
        const bop: BinOp = if (std.mem.eql(u8, op, "Add")) .add else if (std.mem.eql(u8, op, "Sub")) .sub else if (std.mem.eql(u8, op, "Mul")) .mul else if (std.mem.eql(u8, op, "Div")) .div else if (std.mem.eql(u8, op, "Pow")) .pow else .max;
        const out = switch (a.kind) {
            .f32 => try binaryF32(alloc, a, b, bop),
            .i64 => try binaryI64(alloc, a, b, bop),
        };
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Neg") or std.mem.eql(u8, op, "Abs") or std.mem.eql(u8, op, "Exp") or std.mem.eql(u8, op, "Log") or std.mem.eql(u8, op, "Sigmoid") or std.mem.eql(u8, op, "Tanh") or std.mem.eql(u8, op, "Relu") or std.mem.eql(u8, op, "Sqrt")) {
        const a = try s.input(node.inputs[0]);
        switch (a.kind) {
            .f32 => |v| {
                const out = try newF32(alloc, a.shape);
                const o = out.kind.f32;
                for (v, o) |x, *y| {
                    y.* = if (std.mem.eql(u8, op, "Neg")) -x else if (std.mem.eql(u8, op, "Abs")) @abs(x) else if (std.mem.eql(u8, op, "Exp")) @exp(x) else if (std.mem.eql(u8, op, "Log")) @log(x) else if (std.mem.eql(u8, op, "Sigmoid")) 1.0 / (1.0 + @exp(-x)) else if (std.mem.eql(u8, op, "Tanh")) std.math.tanh(x) else if (std.mem.eql(u8, op, "Relu")) @max(x, 0) else @sqrt(x);
                }
                try s.putOutput(node.outputs[0], out);
            },
            .i64 => |v| {
                const out = try newI64(alloc, a.shape);
                const o = out.kind.i64;
                for (v, o) |x, *y| y.* = if (std.mem.eql(u8, op, "Neg")) -x else if (std.mem.eql(u8, op, "Abs")) @intCast(@abs(x)) else return error.UnsupportedFormat;
                try s.putOutput(node.outputs[0], out);
            },
        }
        return;
    }
    if (std.mem.eql(u8, op, "Cast")) {
        const a = try s.input(node.inputs[0]);
        const to = attrInt(node, "to", 1);
        if (to == 1) {
            const out = try newF32(alloc, a.shape);
            const o = out.kind.f32;
            switch (a.kind) {
                .f32 => |v| @memcpy(o, v),
                .i64 => |v| for (v, o) |x, *y| {
                    y.* = @floatFromInt(x);
                },
            }
            try s.putOutput(node.outputs[0], out);
        } else if (to == 7 or to == 6) {
            const out = try newI64(alloc, a.shape);
            const o = out.kind.i64;
            switch (a.kind) {
                .f32 => |v| for (v, o) |x, *y| {
                    y.* = @intFromFloat(x);
                },
                .i64 => |v| @memcpy(o, v),
            }
            try s.putOutput(node.outputs[0], out);
        } else if (to == 9) { // bool as i64
            const out = try newI64(alloc, a.shape);
            const o = out.kind.i64;
            switch (a.kind) {
                .f32 => |v| for (v, o) |x, *y| {
                    y.* = @intFromBool(x != 0);
                },
                .i64 => |v| for (v, o) |x, *y| {
                    y.* = @intFromBool(x != 0);
                },
            }
            try s.putOutput(node.outputs[0], out);
        } else if (to == 10 or to == 11) { // f16/f64 -> f32
            const out = try newF32(alloc, a.shape);
            const o = out.kind.f32;
            switch (a.kind) {
                .f32 => |v| @memcpy(o, v),
                .i64 => |v| for (v, o) |x, *y| {
                    y.* = @floatFromInt(x);
                },
            }
            try s.putOutput(node.outputs[0], out);
        } else return error.UnsupportedFormat;
        return;
    }
    if (std.mem.eql(u8, op, "Shape")) {
        const a = try s.input(node.inputs[0]);
        const rank = a.shape.len;
        var start = attrInt(node, "start", 0);
        var end = attrInt(node, "end", @intCast(rank));
        if (start < 0) start += @intCast(rank);
        if (end < 0) end += @intCast(rank);
        const s0: usize = @intCast(std.math.clamp(start, 0, @as(i64, @intCast(rank))));
        const e0: usize = @intCast(std.math.clamp(end, 0, @as(i64, @intCast(rank))));
        if (e0 < s0) return error.InvalidHeader;
        const out = try newI64(alloc, &.{e0 - s0});
        for (a.shape[s0..e0], out.kind.i64) |d, *y| y.* = @intCast(d);
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Gather")) {
        const a = try s.input(node.inputs[0]);
        const idx = try s.input(node.inputs[1]);
        const axis_i = attrInt(node, "axis", 0);
        const rank = a.shape.len;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        const outer = prod(a.shape[0..axis]);
        const inner = prod(a.shape[axis + 1 ..]);
        const dim = a.shape[axis];
        const nidx = idx.numel();
        const out_shape = alloc.alloc(usize, rank - 1 + idx.shape.len) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        @memcpy(out_shape[0..axis], a.shape[0..axis]);
        @memcpy(out_shape[axis..][0..idx.shape.len], idx.shape);
        @memcpy(out_shape[axis + idx.shape.len ..], a.shape[axis + 1 ..]);
        switch (a.kind) {
            .f32 => {
                const out = try newF32(alloc, out_shape);
                const src = a.kind.f32;
                const dst = out.kind.f32;
                const iv = idx.kind.i64;
                for (0..outer) |o| {
                    for (0..nidx) |q| {
                        var ii = iv[q];
                        if (ii < 0) ii += @intCast(dim);
                        const base = o * dim * inner + @as(usize, @intCast(ii)) * inner;
                        @memcpy(dst[(o * nidx + q) * inner ..][0..inner], src[base..][0..inner]);
                    }
                }
                try s.putOutput(node.outputs[0], out);
            },
            .i64 => {
                const out = try newI64(alloc, out_shape);
                const src = a.kind.i64;
                const dst = out.kind.i64;
                const iv = idx.kind.i64;
                for (0..outer) |o| {
                    for (0..nidx) |q| {
                        var ii = iv[q];
                        if (ii < 0) ii += @intCast(dim);
                        const base = o * dim * inner + @as(usize, @intCast(ii)) * inner;
                        @memcpy(dst[(o * nidx + q) * inner ..][0..inner], src[base..][0..inner]);
                    }
                }
                try s.putOutput(node.outputs[0], out);
            },
        }
        return;
    }
    if (std.mem.eql(u8, op, "Concat")) {
        const axis_i = attrInt(node, "axis", 0);
        var rank: usize = 0;
        var n_in: usize = 0;
        for (node.inputs) |in| {
            if (in.len == 0) continue;
            const t = try s.input(in);
            rank = t.shape.len;
            n_in += 1;
        }
        if (n_in == 0) return error.InvalidHeader;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        const out_shape = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        const first = try s.input(node.inputs[0]);
        @memcpy(out_shape, first.shape);
        var axis_total: usize = first.shape[axis];
        for (node.inputs[1..]) |in| {
            if (in.len == 0) continue;
            const t = try s.input(in);
            axis_total += t.shape[axis];
        }
        out_shape[axis] = axis_total;
        const is_f32 = first.kind == .f32;
        if (is_f32) {
            const out = try newF32(alloc, out_shape);
            var off: usize = 0;
            const outer = prod(out_shape[0..axis]);
            for (0..outer) |o| {
                for (node.inputs) |in| {
                    if (in.len == 0) continue;
                    const t = try s.input(in);
                    const piece = t.shape[axis] * prod(out_shape[axis + 1 ..]);
                    @memcpy(out.kind.f32[off..][0..piece], t.kind.f32[o * piece ..][0..piece]);
                    off += piece;
                }
            }
            try s.putOutput(node.outputs[0], out);
        } else {
            const out = try newI64(alloc, out_shape);
            var off: usize = 0;
            const outer = prod(out_shape[0..axis]);
            for (0..outer) |o| {
                for (node.inputs) |in| {
                    if (in.len == 0) continue;
                    const t = try s.input(in);
                    const piece = t.shape[axis] * prod(out_shape[axis + 1 ..]);
                    @memcpy(out.kind.i64[off..][0..piece], t.kind.i64[o * piece ..][0..piece]);
                    off += piece;
                }
            }
            try s.putOutput(node.outputs[0], out);
        }
        return;
    }
    if (std.mem.eql(u8, op, "Unsqueeze") or std.mem.eql(u8, op, "Squeeze")) {
        const a = try s.input(node.inputs[0]);
        var axes: []const i64 = &.{};
        if (attrInts(node, "axes")) |v| {
            axes = v;
        } else if (node.inputs.len > 1 and node.inputs[1].len > 0) {
            axes = (try s.input(node.inputs[1])).kind.i64;
        }
        if (std.mem.eql(u8, op, "Unsqueeze")) {
            const out_shape = alloc.alloc(usize, a.shape.len + axes.len) catch return error.OutOfMemory;
            defer alloc.free(out_shape);
            @memcpy(out_shape[0..a.shape.len], a.shape);
            // insert 1s in sorted axis order
            var sorted_buf: [16]i64 = undefined;
            const rank = a.shape.len + axes.len;
            if (axes.len > sorted_buf.len) return error.UnsupportedFormat;
            for (axes, 0..) |ax, i| {
                sorted_buf[i] = if (ax < 0) @as(i64, @intCast(rank)) + ax else ax;
                if (sorted_buf[i] < 0 or sorted_buf[i] >= @as(i64, @intCast(rank))) return error.InvalidHeader;
            }
            std.mem.sort(i64, sorted_buf[0..axes.len], {}, std.sort.asc(i64));
            var dst: usize = 0;
            var si: usize = 0;
            for (0..rank) |i| {
                var is_axis = false;
                if (si < axes.len and sorted_buf[si] == @as(i64, @intCast(i))) {
                    is_axis = true;
                    si += 1;
                }
                if (is_axis) {
                    out_shape[i] = 1;
                } else {
                    out_shape[i] = a.shape[dst];
                    dst += 1;
                }
            }
            try s.putOutput(node.outputs[0], try reshapeTensor(alloc, a, out_shape));
        } else {
            // squeeze: remove axes (dims must be 1); if axes empty remove all 1s
            var out_shape: std.ArrayList(usize) = .empty;
            defer out_shape.deinit(alloc);
            for (a.shape, 0..) |d, i| {
                var remove = false;
                if (axes.len == 0) {
                    remove = d == 1;
                } else {
                    for (axes) |ax| {
                        const axu: usize = if (ax < 0) @intCast(@as(i64, @intCast(a.shape.len)) + ax) else @intCast(ax);
                        if (axu == i) remove = true;
                    }
                }
                if (!remove) out_shape.append(alloc, d) catch return error.OutOfMemory;
            }
            try s.putOutput(node.outputs[0], try reshapeTensor(alloc, a, out_shape.items));
        }
        return;
    }
    if (std.mem.eql(u8, op, "Reshape")) {
        const a = try s.input(node.inputs[0]);
        const shp = try s.input(node.inputs[1]);
        const target = alloc.alloc(usize, shp.numel()) catch return error.OutOfMemory;
        defer alloc.free(target);
        var known: usize = 1;
        var infer: ?usize = null;
        const total = a.numel();
        for (shp.kind.i64, 0..) |v, i| {
            if (v == 0) {
                if (i >= a.shape.len) return error.InvalidHeader;
                target[i] = a.shape[i];
                known *= target[i];
            } else if (v == -1) {
                target[i] = 1;
                infer = i;
            } else {
                if (v < 0) return error.InvalidHeader;
                target[i] = @intCast(v);
                known *= target[i];
            }
        }
        if (infer) |ii| {
            if (known == 0) return error.DimensionMismatch;
            target[ii] = total / known;
        } else if (known != total) return error.DimensionMismatch;
        try s.putOutput(node.outputs[0], try reshapeTensor(alloc, a, target));
        return;
    }
    if (std.mem.eql(u8, op, "Transpose")) {
        const a = try s.input(node.inputs[0]);
        const rank = a.shape.len;
        var perm: []const i64 = undefined;
        var default_perm: [8]i64 = undefined;
        if (attrInts(node, "perm")) |p| {
            perm = p;
        } else {
            for (0..rank) |i| default_perm[i] = @intCast(rank - 1 - i);
            perm = default_perm[0..rank];
        }
        const out_shape = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        for (perm, 0..) |p, i| out_shape[i] = a.shape[@intCast(p)];
        const out = switch (a.kind) {
            .f32 => try newF32(alloc, out_shape),
            .i64 => try newI64(alloc, out_shape),
        };
        // iterate output multi-index
        const idx = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const in_strides = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(in_strides);
        var stride: usize = 1;
        var k: usize = rank;
        while (k > 0) {
            k -= 1;
            in_strides[k] = stride;
            stride *= a.shape[k];
        }
        const n = prod(out_shape);
        for (0..n) |e| {
            var off: usize = 0;
            for (perm, 0..) |p, i| off += idx[i] * in_strides[@intCast(p)];
            switch (a.kind) {
                .f32 => |v| out.kind.f32[e] = v[off],
                .i64 => |v| out.kind.i64[e] = v[off],
            }
            var q: usize = rank;
            while (q > 0) {
                q -= 1;
                idx[q] += 1;
                if (idx[q] < out_shape[q]) break;
                idx[q] = 0;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Softmax") or std.mem.eql(u8, op, "LogSoftmax")) {
        const is_log = std.mem.eql(u8, op, "LogSoftmax");
        const a = try s.input(node.inputs[0]);
        const axis_i = attrInt(node, "axis", -1);
        const rank = a.shape.len;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        const out = try newF32(alloc, a.shape);
        const v = a.kind.f32;
        const o = out.kind.f32;
        @memcpy(o, v);
        const outer = prod(a.shape[0..axis]);
        const inner = prod(a.shape[axis + 1 ..]);
        const dim = a.shape[axis];
        for (0..outer) |ou| {
            for (0..inner) |in| {
                const base = ou * dim * inner + in;
                var mx: f32 = -std.math.inf(f32);
                for (0..dim) |dd| mx = @max(mx, o[base + dd * inner]);
                var sum: f32 = 0;
                for (0..dim) |dd| {
                    const e = @exp(o[base + dd * inner] - mx);
                    o[base + dd * inner] = e;
                    sum += e;
                }
                if (is_log) {
                    const lsum = @log(sum);
                    for (0..dim) |dd| o[base + dd * inner] = @log(o[base + dd * inner]) - lsum;
                } else {
                    const inv = 1.0 / sum;
                    for (0..dim) |dd| o[base + dd * inner] *= inv;
                }
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "MatMul")) {
        const a = try s.input(node.inputs[0]);
        const b = try s.input(node.inputs[1]);
        try matmul(s, node, a, b);
        return;
    }
    if (std.mem.eql(u8, op, "Gemm")) {
        const a = try s.input(node.inputs[0]);
        const b = try s.input(node.inputs[1]);
        const alpha: f32 = blk: {
            const at = node.attrs.get("alpha") orelse break :blk 1.0;
            break :blk switch (at) {
                .f => |v| v,
                else => 1.0,
            };
        };
        const beta: f32 = blk: {
            const at = node.attrs.get("beta") orelse break :blk 1.0;
            break :blk switch (at) {
                .f => |v| v,
                else => 1.0,
            };
        };
        const ta = attrInt(node, "transA", 0) != 0;
        const tb = attrInt(node, "transB", 0) != 0;
        const m = if (ta) a.shape[1] else a.shape[0];
        const k = if (ta) a.shape[0] else a.shape[1];
        const kb = if (tb) b.shape[1] else b.shape[0];
        const n = if (tb) b.shape[0] else b.shape[1];
        if (k != kb) return error.DimensionMismatch;
        const out = try newF32(alloc, &.{ m, n });
        const av = a.kind.f32;
        const bv = b.kind.f32;
        const o = out.kind.f32;
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| {
                    const va = if (ta) av[kk * m + i] else av[i * k + kk];
                    const vb = if (tb) bv[j * k + kk] else bv[kk * n + j];
                    acc += va * vb;
                }
                o[i * n + j] = alpha * acc;
            }
        }
        if (node.inputs.len > 2 and node.inputs[2].len > 0) {
            const c = try s.input(node.inputs[2]);
            const cv = c.kind.f32;
            if (c.numel() == 1) {
                for (o) |*v| v.* += beta * cv[0];
            } else if (c.shape.len == 1) {
                for (0..m) |i| {
                    for (0..n) |j| o[i * n + j] += beta * cv[j];
                }
            } else {
                for (o, cv) |*v, cval| v.* += beta * cval;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Slice")) {
        try sliceOp(s, node);
        return;
    }
    if (std.mem.eql(u8, op, "Range")) {
        const start = try s.input(node.inputs[0]);
        const limit = try s.input(node.inputs[1]);
        const delta = try s.input(node.inputs[2]);
        if (start.kind != .i64) return error.UnsupportedFormat;
        const st0 = start.kind.i64[0];
        const li0 = limit.kind.i64[0];
        const de0 = delta.kind.i64[0];
        if (de0 == 0) return error.InvalidHeader;
        const span = li0 - st0;
        const count: usize = if (de0 > 0)
            @intCast(@max(0, @divTrunc(span + de0 - 1, de0)))
        else
            @intCast(@max(0, @divTrunc(span + de0 + 1, de0)));
        const out = try newI64(alloc, &.{count});
        for (0..count) |i| out.kind.i64[i] = st0 + @as(i64, @intCast(i)) * de0;
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Expand")) {
        const a = try s.input(node.inputs[0]);
        const shp = try s.input(node.inputs[1]);
        const target = alloc.alloc(usize, shp.numel()) catch return error.OutOfMemory;
        defer alloc.free(target);
        for (shp.kind.i64, 0..) |v, i| target[i] = @intCast(v);
        const out_shape = try broadcastShape(alloc, a.shape, target);
        defer alloc.free(out_shape);
        const out = switch (a.kind) {
            .f32 => try newF32(alloc, out_shape),
            .i64 => try newI64(alloc, out_shape),
        };
        const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const strides = try stridesFor(alloc, a.shape, out_shape);
        defer alloc.free(strides);
        const n = prod(out_shape);
        var off: usize = 0;
        for (0..n) |e| {
            switch (a.kind) {
                .f32 => |v| out.kind.f32[e] = v[off],
                .i64 => |v| out.kind.i64[e] = v[off],
            }
            var q: usize = out_shape.len;
            while (q > 0) {
                q -= 1;
                idx[q] += 1;
                off += strides[q];
                if (idx[q] < out_shape[q]) break;
                idx[q] = 0;
                off -= strides[q] * out_shape[q];
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "ConstantOfShape")) {
        const shp = try s.input(node.inputs[0]);
        const target = alloc.alloc(usize, shp.numel()) catch return error.OutOfMemory;
        defer alloc.free(target);
        for (shp.kind.i64, 0..) |v, i| target[i] = @intCast(v);
        var val_f: f32 = 0;
        var val_i: i64 = 0;
        var is_i64 = false;
        if (node.attrs.get("value")) |at| {
            switch (at) {
                .t => |tp| {
                    const tt = try tensorFromProto(alloc, tp);
                    defer tt.deinit(alloc);
                    switch (tt.kind) {
                        .f32 => |v| val_f = v[0],
                        .i64 => |v| {
                            val_i = v[0];
                            is_i64 = true;
                        },
                    }
                },
                else => {},
            }
        }
        if (is_i64) {
            const out = try newI64(alloc, target);
            @memset(out.kind.i64, val_i);
            try s.putOutput(node.outputs[0], out);
        } else {
            const out = try newF32(alloc, target);
            @memset(out.kind.f32, val_f);
            try s.putOutput(node.outputs[0], out);
        }
        return;
    }
    if (std.mem.eql(u8, op, "Tile")) {
        const a = try s.input(node.inputs[0]);
        const reps = try s.input(node.inputs[1]);
        const rank = @max(a.shape.len, reps.numel());
        const target = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(target);
        for (0..rank) |i| {
            const ar = if (i < rank - a.shape.len) 1 else a.shape[i - (rank - a.shape.len)];
            const rr: usize = if (i < rank - reps.numel()) 1 else @intCast(reps.kind.i64[i - (rank - reps.numel())]);
            target[i] = ar * rr;
        }
        const out = switch (a.kind) {
            .f32 => try newF32(alloc, target),
            .i64 => try newI64(alloc, target),
        };
        const idx = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const src_shape = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(src_shape);
        for (0..rank) |i| src_shape[i] = if (i < rank - a.shape.len) 1 else a.shape[i - (rank - a.shape.len)];
        const src_strides = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(src_strides);
        {
            var stride: usize = 1;
            var i: usize = rank;
            while (i > 0) {
                i -= 1;
                src_strides[i] = stride;
                stride *= src_shape[i];
            }
        }
        const n = prod(target);
        for (0..n) |e| {
            var off: usize = 0;
            for (0..rank) |i| off += (idx[i] % src_shape[i]) * src_strides[i];
            switch (a.kind) {
                .f32 => |v| out.kind.f32[e] = v[off],
                .i64 => |v| out.kind.i64[e] = v[off],
            }
            var q: usize = rank;
            while (q > 0) {
                q -= 1;
                idx[q] += 1;
                if (idx[q] < target[q]) break;
                idx[q] = 0;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Where")) {
        const cond = try s.input(node.inputs[0]);
        const a = try s.input(node.inputs[1]);
        const b = try s.input(node.inputs[2]);
        if (cond.kind != .i64 or std.meta.activeTag(a.kind) != std.meta.activeTag(b.kind)) return error.UnsupportedFormat;
        const sh1 = try broadcastShape(alloc, cond.shape, a.shape);
        defer alloc.free(sh1);
        const out_shape = try broadcastShape(alloc, sh1, b.shape);
        defer alloc.free(out_shape);
        const cs = try stridesFor(alloc, cond.shape, out_shape);
        defer alloc.free(cs);
        const as = try stridesFor(alloc, a.shape, out_shape);
        defer alloc.free(as);
        const bs = try stridesFor(alloc, b.shape, out_shape);
        defer alloc.free(bs);
        const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const n = prod(out_shape);
        switch (a.kind) {
            .f32 => {
                const out = try newF32(alloc, out_shape);
                var co: usize = 0;
                var ao: usize = 0;
                var bo: usize = 0;
                for (0..n) |e| {
                    out.kind.f32[e] = if (cond.kind.i64[co] != 0) a.kind.f32[ao] else b.kind.f32[bo];
                    var q: usize = out_shape.len;
                    while (q > 0) {
                        q -= 1;
                        idx[q] += 1;
                        co += cs[q];
                        ao += as[q];
                        bo += bs[q];
                        if (idx[q] < out_shape[q]) break;
                        idx[q] = 0;
                        co -= cs[q] * out_shape[q];
                        ao -= as[q] * out_shape[q];
                        bo -= bs[q] * out_shape[q];
                    }
                }
                try s.putOutput(node.outputs[0], out);
            },
            .i64 => {
                const out = try newI64(alloc, out_shape);
                var co: usize = 0;
                var ao: usize = 0;
                var bo: usize = 0;
                for (0..n) |e| {
                    out.kind.i64[e] = if (cond.kind.i64[co] != 0) a.kind.i64[ao] else b.kind.i64[bo];
                    var q: usize = out_shape.len;
                    while (q > 0) {
                        q -= 1;
                        idx[q] += 1;
                        co += cs[q];
                        ao += as[q];
                        bo += bs[q];
                        if (idx[q] < out_shape[q]) break;
                        idx[q] = 0;
                        co -= cs[q] * out_shape[q];
                        ao -= as[q] * out_shape[q];
                        bo -= bs[q] * out_shape[q];
                    }
                }
                try s.putOutput(node.outputs[0], out);
            },
        }
        return;
    }
    if (std.mem.eql(u8, op, "Equal") or std.mem.eql(u8, op, "LessOrEqual") or std.mem.eql(u8, op, "GreaterOrEqual")) {
        const a = try s.input(node.inputs[0]);
        const b = try s.input(node.inputs[1]);
        const out_shape = try broadcastShape(alloc, a.shape, b.shape);
        defer alloc.free(out_shape);
        const out = try newI64(alloc, out_shape);
        const as = try stridesFor(alloc, a.shape, out_shape);
        defer alloc.free(as);
        const bs = try stridesFor(alloc, b.shape, out_shape);
        defer alloc.free(bs);
        const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const n = out.numel();
        var ao: usize = 0;
        var bo: usize = 0;
        const is_eq = std.mem.eql(u8, op, "Equal");
        const is_le = std.mem.eql(u8, op, "LessOrEqual");
        switch (a.kind) {
            .f32 => {
                const av = a.kind.f32;
                if (b.kind != .f32) return error.UnsupportedFormat;
                const bv = b.kind.f32;
                for (0..n) |e| {
                    const x = av[ao];
                    const y = bv[bo];
                    out.kind.i64[e] = if (is_eq) @intFromBool(x == y) else if (is_le) @intFromBool(x <= y) else @intFromBool(x >= y);
                    advance(out_shape, idx, as, bs, &ao, &bo);
                }
            },
            .i64 => {
                const av = a.kind.i64;
                if (b.kind != .i64) return error.UnsupportedFormat;
                const bv = b.kind.i64;
                for (0..n) |e| {
                    const x = av[ao];
                    const y = bv[bo];
                    out.kind.i64[e] = if (is_eq) @intFromBool(x == y) else if (is_le) @intFromBool(x <= y) else @intFromBool(x >= y);
                    advance(out_shape, idx, as, bs, &ao, &bo);
                }
            },
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "ReduceMean") or std.mem.eql(u8, op, "ReduceSum")) {
        const a = try s.input(node.inputs[0]);
        var axes: []const i64 = &.{};
        if (attrInts(node, "axes")) |v| {
            axes = v;
        } else if (node.inputs.len > 1 and node.inputs[1].len > 0) {
            axes = (try s.input(node.inputs[1])).kind.i64;
        }
        const keep = attrInt(node, "keepdims", 1) != 0;
        var mask_buf: [16]bool = @splat(false);
        if (axes.len == 0) {
            for (0..a.shape.len) |i| mask_buf[i] = true;
        } else {
            for (axes) |ax| {
                const axu: usize = if (ax < 0) @intCast(@as(i64, @intCast(a.shape.len)) + ax) else @intCast(ax);
                mask_buf[axu] = true;
            }
        }
        var out_shape_list: std.ArrayList(usize) = .empty;
        defer out_shape_list.deinit(alloc);
        for (a.shape, 0..) |d, i| {
            if (mask_buf[i]) {
                if (keep) out_shape_list.append(alloc, 1) catch return error.OutOfMemory;
            } else out_shape_list.append(alloc, d) catch return error.OutOfMemory;
        }
        const out_shape = out_shape_list.items;
        const out = try newF32(alloc, out_shape);
        const v = a.kind.f32;
        const o = out.kind.f32;
        @memset(o, 0);
        const idx = alloc.alloc(usize, a.shape.len) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        const in_strides = alloc.alloc(usize, a.shape.len) catch return error.OutOfMemory;
        defer alloc.free(in_strides);
        var stride: usize = 1;
        var k: usize = a.shape.len;
        while (k > 0) {
            k -= 1;
            in_strides[k] = stride;
            stride *= a.shape[k];
        }
        const out_strides = alloc.alloc(usize, a.shape.len) catch return error.OutOfMemory;
        defer alloc.free(out_strides);
        stride = 1;
        k = a.shape.len;
        while (k > 0) {
            k -= 1;
            out_strides[k] = if (mask_buf[k]) 0 else stride;
            if (!mask_buf[k]) stride *= a.shape[k];
        }
        for (0..v.len) |e| {
            var oo: usize = 0;
            for (0..a.shape.len) |i| oo += idx[i] * out_strides[i];
            o[oo] += v[e];
            var q: usize = a.shape.len;
            while (q > 0) {
                q -= 1;
                idx[q] += 1;
                if (idx[q] < a.shape[q]) break;
                idx[q] = 0;
            }
        }
        if (std.mem.eql(u8, op, "ReduceMean")) {
            var denom: usize = 1;
            for (0..a.shape.len) |i| if (mask_buf[i]) {
                denom *= a.shape[i];
            };
            for (o) |*ov| ov.* /= @floatFromInt(denom);
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Conv")) {
        try convOp(s, node);
        return;
    }
    if (std.mem.eql(u8, op, "GatherElements")) {
        const a = try s.input(node.inputs[0]);
        const idx = try s.input(node.inputs[1]);
        const axis_i = attrInt(node, "axis", 0);
        const rank = a.shape.len;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        if (a.kind != .f32) return error.UnsupportedFormat;
        const out = try newF32(alloc, idx.shape);
        const v = a.kind.f32;
        const iv = idx.kind.i64;
        const o = out.kind.f32;
        const in_strides = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(in_strides);
        var stride: usize = 1;
        var k: usize = rank;
        while (k > 0) {
            k -= 1;
            in_strides[k] = stride;
            stride *= a.shape[k];
        }
        const idx_strides = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(idx_strides);
        stride = 1;
        k = rank;
        while (k > 0) {
            k -= 1;
            idx_strides[k] = stride;
            stride *= idx.shape[k];
        }
        const ii = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(ii);
        @memset(ii, 0);
        for (0..idx.numel()) |e| {
            var off: usize = 0;
            for (0..rank) |ax| {
                if (ax == axis) {
                    var gi = iv[e];
                    if (gi < 0) gi += @intCast(a.shape[ax]);
                    off += @as(usize, @intCast(gi)) * in_strides[ax];
                } else {
                    off += ii[ax] * in_strides[ax];
                }
            }
            o[e] = v[off];
            var q: usize = rank;
            while (q > 0) {
                q -= 1;
                ii[q] += 1;
                if (ii[q] < idx.shape[q]) break;
                ii[q] = 0;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    if (std.mem.eql(u8, op, "Clip")) {
        const a = try s.input(node.inputs[0]);
        var lo: f32 = -std.math.inf(f32);
        var hi: f32 = std.math.inf(f32);
        if (node.attrs.get("min")) |m| switch (m) {
            .f => |v| lo = v,
            else => {},
        };
        if (node.attrs.get("max")) |m| switch (m) {
            .f => |v| hi = v,
            else => {},
        };
        if (node.inputs.len > 1 and node.inputs[1].len > 0) lo = scalarF(try s.input(node.inputs[1]));
        if (node.inputs.len > 2 and node.inputs[2].len > 0) hi = scalarF(try s.input(node.inputs[2]));
        switch (a.kind) {
            .f32 => |v| {
                const out = try newF32(alloc, a.shape);
                for (v, out.kind.f32) |x, *o| o.* = @min(@max(x, lo), hi);
                try s.putOutput(node.outputs[0], out);
            },
            .i64 => |v| {
                const li: i64 = if (lo == -std.math.inf(f32)) std.math.minInt(i64) else @intFromFloat(lo);
                const hi_: i64 = if (hi == std.math.inf(f32)) std.math.maxInt(i64) else @intFromFloat(hi);
                const out = try newI64(alloc, a.shape);
                for (v, out.kind.i64) |x, *o| o.* = std.math.clamp(x, li, hi_);
                try s.putOutput(node.outputs[0], out);
            },
        }
        return;
    }
    return error.UnsupportedFormat;
}

fn scalarF(t: Tensor) f32 {
    return switch (t.kind) {
        .f32 => |v| v[0],
        .i64 => |v| @floatFromInt(v[0]),
    };
}

fn reshapeTensor(alloc: std.mem.Allocator, a: Tensor, target: []const usize) LoadError!Tensor {
    if (a.numel() != prod(target)) return error.DimensionMismatch;
    // Copy rather than alias: tensors have single ownership (see releaseInput).
    const out = switch (a.kind) {
        .f32 => try newF32(alloc, target),
        .i64 => try newI64(alloc, target),
    };
    switch (a.kind) {
        .f32 => |d| @memcpy(out.kind.f32, d),
        .i64 => |d| @memcpy(out.kind.i64, d),
    }
    return out;
}

/// A @ B for row-major [M,K] x [K,N] (B in its native ONNX layout, N
/// contiguous): 4 rows x 8 columns register blocking, each B vector loaded
/// once and reused for 4 A rows. Avoids materializing a transposed copy of B.
fn gemmNT(a: []const f32, b: []const f32, out: []f32, M: usize, K: usize, N: usize) void {
    const V = @Vector(8, f32);
    var j: usize = 0;
    while (j + 8 <= N) : (j += 8) {
        var i: usize = 0;
        while (i + 4 <= M) : (i += 4) {
            var acc0: V = @splat(0);
            var acc1: V = @splat(0);
            var acc2: V = @splat(0);
            var acc3: V = @splat(0);
            for (0..K) |k| {
                const w: V = b[k * N + j ..][0..8].*;
                acc0 = @mulAdd(V, @as(V, @splat(a[i * K + k])), w, acc0);
                acc1 = @mulAdd(V, @as(V, @splat(a[(i + 1) * K + k])), w, acc1);
                acc2 = @mulAdd(V, @as(V, @splat(a[(i + 2) * K + k])), w, acc2);
                acc3 = @mulAdd(V, @as(V, @splat(a[(i + 3) * K + k])), w, acc3);
            }
            out[i * N + j ..][0..8].* = acc0;
            out[(i + 1) * N + j ..][0..8].* = acc1;
            out[(i + 2) * N + j ..][0..8].* = acc2;
            out[(i + 3) * N + j ..][0..8].* = acc3;
        }
        while (i < M) : (i += 1) {
            var acc: V = @splat(0);
            for (0..K) |k| acc = @mulAdd(V, @as(V, @splat(a[i * K + k])), @as(V, b[k * N + j ..][0..8].*), acc);
            out[i * N + j ..][0..8].* = acc;
        }
    }
    while (j < N) : (j += 1) {
        for (0..M) |i| {
            var acc: f32 = 0;
            for (0..K) |k| acc += a[i * K + k] * b[k * N + j];
            out[i * N + j] = acc;
        }
    }
}

/// Matrix-vector [K] x [K,N] -> [N], vectorized over the contiguous N axis.
/// Each k-sweep covers 64 output columns with 8 independent accumulator
/// chains, so each B cache line is used 8 times and FMA latency is hidden.
fn gemvNT(a: []const f32, b: []const f32, out: []f32, K: usize, N: usize) void {
    // Big GEMVs are memory-bound on one core; split the columns across workers.
    const nblk = (N + 63) / 64;
    if (K * N >= (1 << 20) and nblk > 1) {
        var ctx = GemvCtx{ .a = a, .b = b, .out = out, .K = K, .N = N };
        pool.parRows(GemvCtx, &ctx, nblk, @min(pool.defaultThreads(), 4), gemvBlockFn);
        return;
    }
    gemvCols(a, b, out, K, N, 0, N);
}

const GemvCtx = struct { a: []const f32, b: []const f32, out: []f32, K: usize, N: usize };

fn gemvBlockFn(ctx: *GemvCtx, blk: usize) void {
    const j0 = blk * 64;
    gemvCols(ctx.a, ctx.b, ctx.out, ctx.K, ctx.N, j0, @min(64, ctx.N - j0));
}

fn gemvCols(a: []const f32, b: []const f32, out: []f32, K: usize, N: usize, j0: usize, width: usize) void {
    const V = @Vector(8, f32);
    var j: usize = j0;
    const end = j0 + width;
    while (j + 64 <= end) : (j += 64) {
        var acc0: V = @splat(0);
        var acc1: V = @splat(0);
        var acc2: V = @splat(0);
        var acc3: V = @splat(0);
        var acc4: V = @splat(0);
        var acc5: V = @splat(0);
        var acc6: V = @splat(0);
        var acc7: V = @splat(0);
        for (0..K) |k| {
            const av: V = @splat(a[k]);
            const row = b[k * N + j ..];
            acc0 = @mulAdd(V, av, @as(V, row[0..8].*), acc0);
            acc1 = @mulAdd(V, av, @as(V, row[8..16].*), acc1);
            acc2 = @mulAdd(V, av, @as(V, row[16..24].*), acc2);
            acc3 = @mulAdd(V, av, @as(V, row[24..32].*), acc3);
            acc4 = @mulAdd(V, av, @as(V, row[32..40].*), acc4);
            acc5 = @mulAdd(V, av, @as(V, row[40..48].*), acc5);
            acc6 = @mulAdd(V, av, @as(V, row[48..56].*), acc6);
            acc7 = @mulAdd(V, av, @as(V, row[56..64].*), acc7);
        }
        out[j..][0..8].* = acc0;
        out[j + 8 ..][0..8].* = acc1;
        out[j + 16 ..][0..8].* = acc2;
        out[j + 24 ..][0..8].* = acc3;
        out[j + 32 ..][0..8].* = acc4;
        out[j + 40 ..][0..8].* = acc5;
        out[j + 48 ..][0..8].* = acc6;
        out[j + 56 ..][0..8].* = acc7;
    }
    while (j + 32 <= end) : (j += 32) {
        var acc0: V = @splat(0);
        var acc1: V = @splat(0);
        var acc2: V = @splat(0);
        var acc3: V = @splat(0);
        for (0..K) |k| {
            const av: V = @splat(a[k]);
            const row = b[k * N + j ..];
            acc0 = @mulAdd(V, av, @as(V, row[0..8].*), acc0);
            acc1 = @mulAdd(V, av, @as(V, row[8..16].*), acc1);
            acc2 = @mulAdd(V, av, @as(V, row[16..24].*), acc2);
            acc3 = @mulAdd(V, av, @as(V, row[24..32].*), acc3);
        }
        out[j..][0..8].* = acc0;
        out[j + 8 ..][0..8].* = acc1;
        out[j + 16 ..][0..8].* = acc2;
        out[j + 24 ..][0..8].* = acc3;
    }
    while (j + 8 <= end) : (j += 8) {
        var acc: V = @splat(0);
        for (0..K) |k| acc = @mulAdd(V, @as(V, @splat(a[k])), @as(V, b[k * N + j ..][0..8].*), acc);
        out[j..][0..8].* = acc;
    }
    while (j < end) : (j += 1) {
        var acc: f32 = 0;
        for (0..K) |k| acc = @mulAdd(f32, a[k], b[k * N + j], acc);
        out[j] = acc;
    }
}

fn matmul(s: *Session, node: onnx.Node, a: Tensor, b: Tensor) LoadError!void {
    const alloc = s.alloc;
    if (a.kind != .f32 or b.kind != .f32) return error.UnsupportedFormat;
    const ar = a.shape.len;
    const br = b.shape.len;
    if (ar == 0 or br == 0) return error.DimensionMismatch;
    const av = a.kind.f32;
    const bv = b.kind.f32;
    // vector x vector
    if (ar == 1 and br == 1) {
        if (a.shape[0] != b.shape[0]) return error.DimensionMismatch;
        const out = try newF32(alloc, &.{});
        out.kind.f32[0] = dispatch.dotF32(av, bv);
        try s.putOutput(node.outputs[0], out);
        return;
    }
    // vector x matrix: [K] x [...,K,N] -> [...,N]
    if (ar == 1) {
        const K = a.shape[0];
        if (b.shape[br - 2] != K) return error.DimensionMismatch;
        const N = b.shape[br - 1];
        const batch = b.shape[0 .. br - 2];
        const out_shape = alloc.alloc(usize, batch.len + 1) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        @memcpy(out_shape[0..batch.len], batch);
        out_shape[batch.len] = N;
        const out = try newF32(alloc, out_shape);
        const n_batch = prod(batch);
        for (0..n_batch) |ba| {
            for (0..N) |n| {
                var acc: f32 = 0;
                for (0..K) |k| acc += av[k] * bv[(ba * K + k) * N + n];
                out.kind.f32[ba * N + n] = acc;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    // matrix x vector: [...,M,K] x [K] -> [...,M]
    if (br == 1) {
        const K = a.shape[ar - 1];
        if (b.shape[0] != K) return error.DimensionMismatch;
        const M = a.shape[ar - 2];
        const batch = a.shape[0 .. ar - 2];
        const out_shape = alloc.alloc(usize, batch.len + 1) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        @memcpy(out_shape[0..batch.len], batch);
        out_shape[batch.len] = M;
        const out = try newF32(alloc, out_shape);
        const n_batch = prod(batch);
        for (0..n_batch) |ba| {
            for (0..M) |i| {
                var acc: f32 = 0;
                for (0..K) |k| acc += av[(ba * M + i) * K + k] * bv[k];
                out.kind.f32[ba * M + i] = acc;
            }
        }
        try s.putOutput(node.outputs[0], out);
        return;
    }
    const M = a.shape[ar - 2];
    const K = a.shape[ar - 1];
    if (b.shape[br - 2] != K) return error.DimensionMismatch;
    const N = b.shape[br - 1];
    const batch = try broadcastShape(alloc, a.shape[0 .. ar - 2], b.shape[0 .. br - 2]);
    defer alloc.free(batch);
    const out_shape = alloc.alloc(usize, batch.len + 2) catch return error.OutOfMemory;
    defer alloc.free(out_shape);
    @memcpy(out_shape[0..batch.len], batch);
    out_shape[batch.len] = M;
    out_shape[batch.len + 1] = N;
    const out = try newF32(alloc, out_shape);
    const as = try stridesFor(alloc, a.shape, out_shape);
    defer alloc.free(as);
    const bs = try stridesFor(alloc, b.shape, out_shape);
    defer alloc.free(bs);
    const idx = alloc.alloc(usize, batch.len) catch return error.OutOfMemory;
    defer alloc.free(idx);
    @memset(idx, 0);
    const os = alloc.alloc(usize, batch.len) catch return error.OutOfMemory;
    defer alloc.free(os);
    {
        var stride: usize = M * N;
        var q: usize = batch.len;
        while (q > 0) {
            q -= 1;
            os[q] = stride;
            stride *= batch[q];
        }
    }
    const n_batch = prod(batch);
    var ao: usize = 0;
    var bo: usize = 0;
    var oo: usize = 0;
    for (0..n_batch) |_| {
        if (M == 1) {
            gemvNT(av[ao..][0..K], bv[bo..][0 .. K * N], out.kind.f32[oo..][0..N], K, N);
        } else {
            gemmNT(av[ao..][0 .. M * K], bv[bo..][0 .. K * N], out.kind.f32[oo..][0 .. M * N], M, K, N);
        }
        var q: usize = batch.len;
        while (q > 0) {
            q -= 1;
            idx[q] += 1;
            ao += as[q];
            bo += bs[q];
            oo += os[q];
            if (idx[q] < batch[q]) break;
            idx[q] = 0;
            ao -= as[q] * batch[q];
            bo -= bs[q] * batch[q];
            oo -= os[q] * batch[q];
        }
    }
    try s.putOutput(node.outputs[0], out);
}

fn sliceOp(s: *Session, node: onnx.Node) LoadError!void {
    const alloc = s.alloc;
    const a = try s.input(node.inputs[0]);
    const rank = a.shape.len;
    var starts_v: []const i64 = undefined;
    var ends_v: []const i64 = undefined;
    var axes_v: []const i64 = undefined;
    var steps_v: []const i64 = undefined;
    var tmp_axes: [16]i64 = undefined;
    var tmp_steps: [16]i64 = undefined;
    if (node.inputs.len > 1 and node.inputs[1].len > 0) {
        starts_v = (try s.input(node.inputs[1])).kind.i64;
        ends_v = (try s.input(node.inputs[2])).kind.i64;
        if (node.inputs.len > 3 and node.inputs[3].len > 0) {
            axes_v = (try s.input(node.inputs[3])).kind.i64;
        } else {
            for (0..starts_v.len) |i| tmp_axes[i] = @intCast(i);
            axes_v = tmp_axes[0..starts_v.len];
        }
        if (node.inputs.len > 4 and node.inputs[4].len > 0) {
            steps_v = (try s.input(node.inputs[4])).kind.i64;
        } else {
            for (0..starts_v.len) |i| tmp_steps[i] = 1;
            steps_v = tmp_steps[0..starts_v.len];
        }
    } else {
        starts_v = attrInts(node, "starts") orelse return error.InvalidHeader;
        ends_v = attrInts(node, "ends") orelse return error.InvalidHeader;
        axes_v = attrInts(node, "axes") orelse blk: {
            for (0..starts_v.len) |i| tmp_axes[i] = @intCast(i);
            break :blk tmp_axes[0..starts_v.len];
        };
        steps_v = attrInts(node, "steps") orelse blk: {
            for (0..starts_v.len) |i| tmp_steps[i] = 1;
            break :blk tmp_steps[0..starts_v.len];
        };
    }
    var start_i: [16]i64 = @splat(0);
    var step_i: [16]i64 = @splat(1);
    var out_shape: [16]usize = undefined;
    @memcpy(out_shape[0..rank], a.shape);
    for (axes_v, 0..) |ax, q| {
        const axu: usize = if (ax < 0) @intCast(@as(i64, @intCast(rank)) + ax) else @intCast(ax);
        const dim: i64 = @intCast(a.shape[axu]);
        const sp = steps_v[q];
        if (sp == 0) return error.InvalidHeader;
        var st0 = starts_v[q];
        var en = ends_v[q];
        if (st0 < 0) st0 += dim;
        if (en < 0) en += dim;
        if (sp > 0) {
            st0 = std.math.clamp(st0, 0, dim);
            en = std.math.clamp(en, 0, dim);
            if (st0 > en) st0 = en;
            out_shape[axu] = @intCast(@divTrunc(en - st0 + sp - 1, sp));
        } else {
            st0 = std.math.clamp(st0, 0, dim - 1);
            en = std.math.clamp(en, -1, dim - 1);
            const nsp = -sp;
            const cnt = @divTrunc(st0 - en + nsp - 1, nsp);
            out_shape[axu] = @intCast(@max(0, cnt));
        }
        start_i[axu] = st0;
        step_i[axu] = sp;
    }
    const out = switch (a.kind) {
        .f32 => try newF32(alloc, out_shape[0..rank]),
        .i64 => try newI64(alloc, out_shape[0..rank]),
    };
    const in_strides = alloc.alloc(usize, rank) catch return error.OutOfMemory;
    defer alloc.free(in_strides);
    var stride: usize = 1;
    var k: usize = rank;
    while (k > 0) {
        k -= 1;
        in_strides[k] = stride;
        stride *= a.shape[k];
    }
    const idx = alloc.alloc(usize, rank) catch return error.OutOfMemory;
    defer alloc.free(idx);
    @memset(idx, 0);
    const n = out.numel();
    for (0..n) |e| {
        var off: usize = 0;
        for (0..rank) |ax| {
            const pos = start_i[ax] + @as(i64, @intCast(idx[ax])) * step_i[ax];
            off += @as(usize, @intCast(pos)) * in_strides[ax];
        }
        switch (a.kind) {
            .f32 => |v| out.kind.f32[e] = v[off],
            .i64 => |v| out.kind.i64[e] = v[off],
        }
        var q: usize = rank;
        while (q > 0) {
            q -= 1;
            idx[q] += 1;
            if (idx[q] < out_shape[q]) break;
            idx[q] = 0;
        }
    }
    try s.putOutput(node.outputs[0], out);
}

fn convOp(s: *Session, node: onnx.Node) LoadError!void {
    const alloc = s.alloc;
    const x = try s.input(node.inputs[0]);
    const w = try s.input(node.inputs[1]);
    const has_bias = node.inputs.len > 2 and node.inputs[2].len > 0;
    const bias: ?Tensor = if (has_bias) try s.input(node.inputs[2]) else null;
    if (x.kind != .f32) return error.UnsupportedFormat;
    const rank = x.shape.len;
    if (w.shape.len != rank) return error.DimensionMismatch;
    const group = attrInt(node, "group", 1);
    const strides = attrInts(node, "strides");
    const pads = attrInts(node, "pads");
    const kernel = attrInts(node, "kernel_shape") orelse return error.InvalidHeader;
    const n_batch = x.shape[0];
    const c_in = x.shape[1];
    const c_out = w.shape[0];
    if (w.shape[1] != c_in / @as(usize, @intCast(group))) return error.DimensionMismatch;
    var out_shape: [6]usize = undefined;
    out_shape[0] = n_batch;
    out_shape[1] = c_out;
    for (0..rank - 2) |i| {
        const in_d = x.shape[2 + i];
        const kd: usize = @intCast(kernel[i]);
        const sd: usize = if (strides) |ss| @intCast(ss[i]) else 1;
        const pd: usize = if (pads) |pp| @intCast(pp[i]) else 0;
        out_shape[2 + i] = (in_d + 2 * pd - kd) / sd + 1;
    }
    const out = try newF32(alloc, out_shape[0..rank]);
    const xv = x.kind.f32;
    const wv = w.kind.f32;
    const ov = out.kind.f32;
    const out_spatial = prod(out_shape[2..rank]);
    const in_spatial = prod(x.shape[2..rank]);
    const group_in = c_in / @as(usize, @intCast(group));
    const group_out = c_out / @as(usize, @intCast(group));

    // Pointwise 1x1 conv (stride 1, no padding, one group) is a plain GEMM:
    // out[c_out, spatial] = W[c_out, c_in] @ X[c_in, spatial].
    var kernel_numel: usize = 1;
    for (kernel) |kd| kernel_numel *= @intCast(kd);
    if (group == 1 and n_batch == 1 and kernel_numel == 1) {
        var trivial = true;
        if (strides) |ss| for (ss) |sd| {
            if (sd != 1) trivial = false;
        };
        if (pads) |pp| for (pp) |pd| {
            if (pd != 0) trivial = false;
        };
        if (trivial) {
            gemmNT(wv, xv, ov, c_out, c_in, out_spatial);
            if (bias) |bb| {
                for (0..c_out) |co| {
                    const bv = bb.kind.f32[co];
                    for (ov[co * out_spatial ..][0..out_spatial]) |*v| v.* += bv;
                }
            }
            try s.putOutput(node.outputs[0], out);
            return;
        }
    }

    // Generic loop; 3/4-D only.
    if (rank != 3 and rank != 4) return error.UnsupportedFormat;
    const in_h: usize = if (rank == 4) x.shape[2] else 1;
    const in_w: usize = x.shape[rank - 1];
    const oh: usize = if (rank == 4) out_shape[2] else 1;
    const ow: usize = out_shape[rank - 1];
    const kh: usize = if (rank == 4) @intCast(kernel[0]) else 1;
    const kw: usize = @intCast(kernel[kernel.len - 1]);
    const sh: usize = if (rank == 4) (if (strides) |ss| @intCast(ss[0]) else 1) else 1;
    const sw: usize = if (strides) |ss| @intCast(ss[ss.len - 1]) else 1;
    const ph: usize = if (rank == 4) (if (pads) |pp| @intCast(pp[0]) else 0) else 0;
    const pw: usize = if (pads) |pp| (if (rank == 4) @intCast(pp[1]) else @intCast(pp[0])) else 0;
    _ = in_spatial;
    for (0..n_batch) |bn| {
        for (0..c_out) |co| {
            const g = co / group_out;
            for (0..oh) |ti| {
                for (0..ow) |fi| {
                    var acc: f32 = if (bias) |bb| bb.kind.f32[co] else 0;
                    for (0..group_in) |ci| {
                        const ic = g * group_in + ci;
                        for (0..kh) |kti| {
                            const src_h = @as(i64, @intCast(ti * sh + kti)) - @as(i64, @intCast(ph));
                            if (src_h < 0 or src_h >= @as(i64, @intCast(in_h))) continue;
                            for (0..kw) |kfi| {
                                const src_w = @as(i64, @intCast(fi * sw + kfi)) - @as(i64, @intCast(pw));
                                if (src_w < 0 or src_w >= @as(i64, @intCast(in_w))) continue;
                                const xi = if (rank == 4)
                                    ((bn * c_in + ic) * in_h + @as(usize, @intCast(src_h))) * in_w + @as(usize, @intCast(src_w))
                                else
                                    (bn * c_in + ic) * in_w + @as(usize, @intCast(src_w));
                                const wi = if (rank == 4)
                                    ((co * group_in + ci) * kh + kti) * kw + kfi
                                else
                                    (co * group_in + ci) * kw + kfi;
                                acc += xv[xi] * wv[wi];
                            }
                        }
                    }
                    const oi = if (rank == 4)
                        ((bn * c_out + co) * oh + ti) * ow + fi
                    else
                        (bn * c_out + co) * ow + fi;
                    ov[oi] = acc;
                }
            }
        }
    }
    try s.putOutput(node.outputs[0], out);
}

test "onnx interpreter runs a small matmul graph" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const attrs = std.StringHashMap(onnx.Attr).init(a);
    const nodes = [_]onnx.Node{
        .{ .op = "MatMul", .name = "mm", .inputs = &.{ "x", "w" }, .outputs = &.{"y"}, .attrs = attrs },
    };
    const inits = [_]onnx.TensorProto{
        .{ .name = "w", .dims = &.{ 2, 2 }, .dtype = 1, .raw = null, .floats = &.{ 1, 2, 3, 4 }, .int64s = null, .int32s = null },
    };
    const outs = [_]onnx.ValueInfo{.{ .name = "y" }};
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = @constCast(&inits), .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };
    var sess = try Session.init(a, graph);
    const xdata = try a.dupe(f32, &.{ 5, 6 });
    try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{ 1, 2 }), .kind = .{ .f32 = xdata } });
    try sess.run();
    const y = sess.get("y").?;
    try std.testing.expectEqual(@as(usize, 2), y.numel());
    try std.testing.expectApproxEqAbs(@as(f32, 23), y.kind.f32[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 34), y.kind.f32[1], 1e-6);
}

/// Local ONNX fixtures for the optional parity tests. Missing files (e.g. on
/// CI) simply skip the test.
fn onnxDir() ?[]const u8 {
    if (comptime @import("builtin").os.tag == .freestanding) return null;
    return "/private/var/folders/18/56mh_8j53vj704f_cfjpwcvw0000gn/T/opencode/models/x-asr/onnx";
}

test "decoder onnx parity" {
    const dir = onnxDir() orelse return;
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/decoder-160ms.onnx", .{dir});
    defer std.testing.allocator.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(64 << 20)) catch return;
    defer std.testing.allocator.free(bytes);
    var graph = try onnx.parse(std.testing.allocator, bytes);
    defer graph.deinit();
    var sess = try Session.init(std.testing.allocator, graph);
    const y = try std.testing.allocator.dupe(i64, &.{ -1, 0 });
    defer std.testing.allocator.free(y);
    try sess.setInput("y", .{ .shape = try std.testing.allocator.dupe(usize, &.{ 1, 2 }), .kind = .{ .i64 = y }, .owned = false });
    try sess.run();
    const out = sess.get("decoder_out").?;
    const expect = [_]f32{ -0.031062, -0.080569, -0.814391, 0.531888, 0.12914, 0.39823, 0.122644, -0.323614 };
    for (expect, 0..) |e, i| try std.testing.expectApproxEqAbs(e, out.kind.f32[i], 1e-4);
    sess.deinit();
}

fn readRawF32(alloc: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 30));
    defer alloc.free(bytes);
    const out = try alloc.alloc(f32, bytes.len / 4);
    for (0..out.len) |i| out[i] = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    return out;
}

test "x-asr encoder onnx first chunk" {
    const dir = onnxDir() orelse return;
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const path = try std.fmt.allocPrint(std.testing.allocator, "{s}/encoder-160ms.onnx", .{dir});
    defer std.testing.allocator.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1 << 30)) catch return;
    defer std.testing.allocator.free(bytes);
    var graph = try onnx.parse(std.testing.allocator, bytes);
    defer graph.deinit();
    var sess = try Session.init(std.testing.allocator, graph);
    defer sess.deinit();
    // Optional intermediate probes generated by onnxruntime (probe/manifest.txt).
    const probe_dir = try std.fmt.allocPrint(std.testing.allocator, "{s}/probe", .{dir});
    defer std.testing.allocator.free(probe_dir);
    const manifest_path = try std.fmt.allocPrint(std.testing.allocator, "{s}/manifest.txt", .{probe_dir});
    defer std.testing.allocator.free(manifest_path);
    const manifest = std.Io.Dir.cwd().readFileAlloc(io, manifest_path, std.testing.allocator, .limited(1 << 20)) catch "";
    defer if (manifest.len > 0) std.testing.allocator.free(manifest);
    if (manifest.len > 0) {
        var it = std.mem.splitScalar(u8, manifest, '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
            try sess.keep.put(line[0..tab], {});
        }
    }
    for (graph.inputs) |vi| {
        const dims = try std.testing.allocator.alloc(usize, vi.dims.len);
        for (vi.dims, 0..) |d, i| dims[i] = if (d < 0) 1 else @intCast(d);
        if (std.mem.eql(u8, vi.name, "x")) {
            const fp = try std.fmt.allocPrint(std.testing.allocator, "{s}/chunk_feats.raw", .{dir});
            defer std.testing.allocator.free(fp);
            const feats = try readRawF32(std.testing.allocator, io, fp);
            try sess.setInput("x", .{ .shape = dims, .kind = .{ .f32 = feats } });
        } else if (vi.dtype == 7) {
            const data = try std.testing.allocator.alloc(i64, prod(dims));
            @memset(data, 0);
            try sess.setInput(vi.name, .{ .shape = dims, .kind = .{ .i64 = data } });
        } else {
            const data = try std.testing.allocator.alloc(f32, prod(dims));
            @memset(data, 0);
            try sess.setInput(vi.name, .{ .shape = dims, .kind = .{ .f32 = data } });
        }
    }
    try sess.run();
    const out = sess.get("encoder_out").?;
    const ep = try std.fmt.allocPrint(std.testing.allocator, "{s}/chunk_enc.raw", .{dir});
    defer std.testing.allocator.free(ep);
    const expect = try readRawF32(std.testing.allocator, io, ep);
    defer std.testing.allocator.free(expect);
    try std.testing.expectEqual(expect.len, out.numel());
    var worst: f32 = 0;
    for (expect, out.kind.f32) |e, v| worst = @max(worst, @abs(e - v));
    std.debug.print("encoder first chunk max abs diff: {d}\n", .{worst});
    if (manifest.len > 0) {
        var it = std.mem.splitScalar(u8, manifest, '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            var parts = std.mem.splitScalar(u8, line, '\t');
            const name = parts.next().?;
            const fname = parts.next() orelse continue;
            const ref_path = try std.fmt.allocPrint(std.testing.allocator, "{s}/{s}.raw", .{ probe_dir, fname });
            defer std.testing.allocator.free(ref_path);
            const ref = try readRawF32(std.testing.allocator, io, ref_path);
            defer std.testing.allocator.free(ref);
            const got = sess.get(name) orelse {
                std.debug.print("probe missing: {s}\n", .{name});
                continue;
            };
            if (got.kind != .f32) {
                std.debug.print("probe {s}: unexpected kind\n", .{name});
                continue;
            }
            var w: f32 = 0;
            const n = @min(ref.len, got.kind.f32.len);
            for (ref[0..n], got.kind.f32[0..n]) |e, v| w = @max(w, @abs(e - v));
            std.debug.print("probe {s}: n={d}/{d} maxdiff={d:.6}\n", .{ name, got.kind.f32.len, ref.len, w });
        }
    }
    try std.testing.expect(worst < 1e-3);
}
