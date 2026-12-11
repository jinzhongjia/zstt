//! Minimal ONNX graph interpreter: a subset of the ops used by the
//! Zipformer/X-ASR exports, with f32 and i64 tensors (bool is i64 0/1).
//! Shapes are computed at runtime, exactly like the ONNX graph does.
const std = @import("std");
pub const onnx = @import("onnx.zig");
const dt = @import("dtype.zig");
const st = @import("safetensors.zig");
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

/// Op-kind resolved once per node at bind time; runNode dispatches on
/// this enum instead of re-comparing the op string for every node/run.
pub const OpKind = enum {
    constant,
    add, sub, mul, div, pow, max,
    neg, abs, exp, log, sigmoid, tanh, relu, sqrt,
    cast, shape, gather, concat, unsqueeze, squeeze, reshape,
    transpose, softmax, log_softmax, matmul, gemm, slice, range,
    expand, constant_of_shape, tile, where,
    equal, less_or_equal, greater_or_equal, less,
    reduce_mean, reduce_sum, conv, gather_elements, clip,
    identity, mod, sign, sin, cos, atan, scatter_nd, if_,
    other,
};

fn opKindOf(op: []const u8) OpKind {
    if (std.mem.eql(u8, op, "Constant")) return .constant;
    if (std.mem.eql(u8, op, "Add")) return .add;
    if (std.mem.eql(u8, op, "Sub")) return .sub;
    if (std.mem.eql(u8, op, "Mul")) return .mul;
    if (std.mem.eql(u8, op, "Div")) return .div;
    if (std.mem.eql(u8, op, "Pow")) return .pow;
    if (std.mem.eql(u8, op, "Max")) return .max;
    if (std.mem.eql(u8, op, "Neg")) return .neg;
    if (std.mem.eql(u8, op, "Abs")) return .abs;
    if (std.mem.eql(u8, op, "Exp")) return .exp;
    if (std.mem.eql(u8, op, "Log")) return .log;
    if (std.mem.eql(u8, op, "Sigmoid")) return .sigmoid;
    if (std.mem.eql(u8, op, "Tanh")) return .tanh;
    if (std.mem.eql(u8, op, "Relu")) return .relu;
    if (std.mem.eql(u8, op, "Sqrt")) return .sqrt;
    if (std.mem.eql(u8, op, "Cast")) return .cast;
    if (std.mem.eql(u8, op, "Shape")) return .shape;
    if (std.mem.eql(u8, op, "Gather")) return .gather;
    if (std.mem.eql(u8, op, "Concat")) return .concat;
    if (std.mem.eql(u8, op, "Unsqueeze")) return .unsqueeze;
    if (std.mem.eql(u8, op, "Squeeze")) return .squeeze;
    if (std.mem.eql(u8, op, "Reshape")) return .reshape;
    if (std.mem.eql(u8, op, "Transpose")) return .transpose;
    if (std.mem.eql(u8, op, "Softmax")) return .softmax;
    if (std.mem.eql(u8, op, "LogSoftmax")) return .log_softmax;
    if (std.mem.eql(u8, op, "MatMul")) return .matmul;
    if (std.mem.eql(u8, op, "Gemm")) return .gemm;
    if (std.mem.eql(u8, op, "Slice")) return .slice;
    if (std.mem.eql(u8, op, "Range")) return .range;
    if (std.mem.eql(u8, op, "Expand")) return .expand;
    if (std.mem.eql(u8, op, "ConstantOfShape")) return .constant_of_shape;
    if (std.mem.eql(u8, op, "Tile")) return .tile;
    if (std.mem.eql(u8, op, "Where")) return .where;
    if (std.mem.eql(u8, op, "Equal")) return .equal;
    if (std.mem.eql(u8, op, "LessOrEqual")) return .less_or_equal;
    if (std.mem.eql(u8, op, "GreaterOrEqual")) return .greater_or_equal;
    if (std.mem.eql(u8, op, "Less")) return .less;
    if (std.mem.eql(u8, op, "Identity")) return .identity;
    if (std.mem.eql(u8, op, "Mod")) return .mod;
    if (std.mem.eql(u8, op, "Sign")) return .sign;
    if (std.mem.eql(u8, op, "Sin")) return .sin;
    if (std.mem.eql(u8, op, "Cos")) return .cos;
    if (std.mem.eql(u8, op, "Atan")) return .atan;
    if (std.mem.eql(u8, op, "ScatterND")) return .scatter_nd;
    if (std.mem.eql(u8, op, "If")) return .if_;
    if (std.mem.eql(u8, op, "ReduceMean")) return .reduce_mean;
    if (std.mem.eql(u8, op, "ReduceSum")) return .reduce_sum;
    if (std.mem.eql(u8, op, "Conv")) return .conv;
    if (std.mem.eql(u8, op, "GatherElements")) return .gather_elements;
    if (std.mem.eql(u8, op, "Clip")) return .clip;
    return .other;
}

/// Load-time packed copy of a constant weight matrix: column panels of
/// `panel_cols` along N, K-major inside a panel (`[batch][panel][k][32]`,
/// zero-padded past N). Built once in `start` (or lazily on first use) and
/// reused by every run/chunk; never rebuilt per call.
pub const panel_cols: usize = 32;

pub const PackedWeight = struct {
    data: []f32,
    k: usize,
    n: usize,
    batch: usize,
    panels: usize,
    transposed: bool,

    pub fn batchSlice(self: PackedWeight, b: usize) []const f32 {
        const per = self.panels * self.k * panel_cols;
        return self.data[b * per ..][0..per];
    }
    pub fn bytes(self: PackedWeight) usize {
        return self.data.len * @sizeOf(f32);
    }
};

const PackKey = struct {
    name: []const u8,
    k: usize,
    n: usize,
    batch: usize,
    transposed: bool,
};

const PackKeyCtx = struct {
    pub fn hash(_: PackKeyCtx, key: PackKey) u64 {
        var h = std.hash.Wyhash.hash(0, key.name);
        h ^= @as(u64, @truncate(key.k *% 0x9e3779b1));
        h ^= @as(u64, @truncate(key.n *% 0x85ebca6b));
        h ^= @as(u64, @truncate(key.batch *% 0xc2b2ae35));
        if (key.transposed) h ^= 0x27d4eb2f;
        return h;
    }
    pub fn eql(_: PackKeyCtx, a: PackKey, b: PackKey) bool {
        return a.k == b.k and a.n == b.n and a.batch == b.batch and
            a.transposed == b.transposed and std.mem.eql(u8, a.name, b.name);
    }
};

const QuantUseScan = struct {
    count: usize = 0,
    ok: bool = true,
};

fn scanQuantUseNodes(nodes: []const onnx.Node, name: []const u8, scan: *QuantUseScan) void {
    if (!scan.ok) return;
    for (nodes) |node| {
        for (node.outputs) |output| {
            if (std.mem.eql(u8, output, name)) {
                scan.ok = false;
                return;
            }
        }
        for (node.inputs, 0..) |input, input_index| {
            if (!std.mem.eql(u8, input, name)) continue;
            if (!std.mem.eql(u8, node.op, "MatMul") or input_index != 1) {
                scan.ok = false;
                return;
            }
            scan.count += 1;
        }
        var ait = node.attrs.valueIterator();
        while (ait.next()) |attr| {
            if (attr.* == .g) {
                // Be conservative about ONNX scoping: a same-named branch-local
                // initializer/input/output may shadow the outer tensor, and any
                // non-MatMul capture would make dense semantics observable.
                for (attr.g.initializers) |tp| if (std.mem.eql(u8, tp.name, name)) {
                    scan.ok = false;
                    return;
                };
                for (attr.g.inputs) |vi| if (std.mem.eql(u8, vi.name, name)) {
                    scan.ok = false;
                    return;
                };
                for (attr.g.outputs) |vi| if (std.mem.eql(u8, vi.name, name)) {
                    scan.ok = false;
                    return;
                };
                scanQuantUseNodes(attr.g.nodes, name, scan);
                if (!scan.ok) return;
            }
        }
    }
}

/// A quantized external initializer may stay compressed only if every use is
/// as the right-hand input of a MatMul. Otherwise the runtime materializes it
/// to fp32 exactly like before; this is a correctness-first optimization gate.
fn quantUseIsMatMulBOnly(graph: onnx.Graph, name: []const u8) bool {
    for (graph.outputs) |vi| {
        if (std.mem.eql(u8, vi.name, name)) return false;
    }
    var scan = QuantUseScan{};
    scanQuantUseNodes(graph.nodes, name, &scan);
    return scan.ok and scan.count > 0;
}

fn validQuantExternal(tp: onnx.TensorProto, view: dt.TensorView) bool {
    if (tp.dtype != 1 or tp.dims.len != 2 or view.ndim != 2) return false;
    if (view.dtype != .q4_0 and view.dtype != .q8_0) return false;
    if (view.shape[0] != tp.dims[0] or view.shape[1] != tp.dims[1]) return false;
    return view.shape[1] % 32 == 0;
}

fn emptyQuantPlaceholder(alloc: std.mem.Allocator, tp: onnx.TensorProto) LoadError!Tensor {
    const shape = alloc.dupe(usize, tp.dims) catch return error.OutOfMemory;
    errdefer alloc.free(shape);
    const data = alloc.alloc(f32, 0) catch return error.OutOfMemory;
    return .{ .shape = shape, .kind = .{ .f32 = data }, .owned = true };
}

pub const ExternalInits = struct {
    /// Value copy of the engine tensor table. TensorTable itself is a small
    /// handle to the shared StringHashMap; copying it here avoids a
    /// self-referential pointer into the movable Engine value.
    table: st.TensorTable,
    /// Namespace prefix such as "xasr/encoder/".
    prefix: []const u8,
};

pub const Session = struct {
    alloc: std.mem.Allocator,
    /// Backs every tensor produced while executing nodes. Operator outputs
    /// are released out of allocation order, which an arena-like `alloc`
    /// cannot reclaim, so per-run tensors live here and resetRun() drops
    /// them all at once instead of accumulating in the model allocator.
    run_arena: std.heap.ArenaAllocator,
    graph: onnx.Graph,
    // Legacy maps kept for API compatibility; the slot table below is the
    // authoritative tensor store during runs (env/refs stay empty).
    env: std.StringHashMap(Tensor),
    refs: std.StringHashMap(usize),
    keep: std.StringHashMap(void),
    trans_cache: std.StringHashMap([]f32),
    packed_map: std.HashMap(PackKey, PackedWeight, PackKeyCtx, 80),
    packed_bytes: usize = 0,
    initialized: bool = false,
    /// Requested worker count for tensor kernels; 0 uses the pool default.
    threads: usize = 0,
    external_inits: ?ExternalInits = null,

    // Pre-bound graph: every tensor name (initializer, graph input/output,
    // node input/output) owns a stable slot index resolved once in start().
    // Per-run execution indexes slots directly -- no string hash lookups.
    slots: std.ArrayList(Slot) = .empty,
    slot_index: std.StringHashMap(usize),
    bound_nodes: []BoundNode = &.{},
    bound_ins: []i32 = &.{},
    bound_outs: []i32 = &.{},

    pub const Slot = struct {
        name: []const u8,
        tensor: ?Tensor = null,
        ref_base: usize = 0,
        ref: usize = 0,
        is_init: bool = false,
        // Initializer, or named in `keep`: never freed mid-run/reset.
        persistent: bool = false,
        // Tensor was produced by a node and lives in `run_arena`.
        run_owned: bool = false,
        // Quantized external initializer kept in the model mmap. Present only
        // when graph analysis proved every use is MatMul input B, so dense fp32
        // consumers can never observe the placeholder tensor.
        quant: ?dt.TensorView = null,
    };

    pub const BoundNode = struct {
        op: OpKind,
        ins: []const i32,
        outs: []const i32,
    };

    pub fn init(alloc: std.mem.Allocator, graph: onnx.Graph) LoadError!Session {
        return .{
            .alloc = alloc,
            .run_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator),
            .graph = graph,
            .env = std.StringHashMap(Tensor).init(alloc),
            .refs = std.StringHashMap(usize).init(alloc),
            .keep = std.StringHashMap(void).init(alloc),
            .trans_cache = std.StringHashMap([]f32).init(alloc),
            .packed_map = std.HashMap(PackKey, PackedWeight, PackKeyCtx, 80).init(alloc),
            .slot_index = std.StringHashMap(usize).init(alloc),
        };
    }

    pub fn setExternalInits(self: *Session, table: st.TensorTable, prefix: []const u8) void {
        self.external_inits = .{ .table = table, .prefix = prefix };
    }

    fn externalView(self: *Session, name: []const u8) LoadError!?dt.TensorView {
        const ext = self.external_inits orelse return null;
        const full = std.fmt.allocPrint(self.alloc, "{s}{s}", .{ ext.prefix, name }) catch return error.OutOfMemory;
        defer self.alloc.free(full);
        return ext.table.get(full);
    }

    pub fn deinit(self: *Session) void {
        for (self.slots.items) |*sl| self.dropTensor(sl);
        self.run_arena.deinit();
        self.slots.deinit(self.alloc);
        self.slot_index.deinit();
        self.alloc.free(self.bound_nodes);
        self.alloc.free(self.bound_ins);
        self.alloc.free(self.bound_outs);
        self.env.deinit();
        self.refs.deinit();
        self.keep.deinit();
        self.trans_cache.deinit();
        var pit = self.packed_map.valueIterator();
        while (pit.next()) |pw| self.alloc.free(pw.data);
        self.packed_map.deinit();
    }

    /// Release the per-run tensor arena and nothing else. Terminal for
    /// execution. Needed when `alloc` is an arena that gets bulk-freed
    /// without a session deinit (the engine teardown path): everything
    /// except `run_arena` dies with that arena, and full deinit() would
    /// free input shapes owned by already-dead transcription allocators
    /// into the wrong allocator.
    pub fn deinitRuntime(self: *Session) void {
        for (self.slots.items) |*sl| {
            if (sl.run_owned) {
                sl.tensor = null;
                sl.run_owned = false;
            }
        }
        self.run_arena.deinit();
    }

    /// Extra RAM held by packed weight copies (the unpacked initializer
    /// tensors are kept as well, for nodes that read them unpacked).
    pub fn packedRamBytes(self: *const Session) usize {
        return self.packed_bytes;
    }

    fn findPacked(self: *Session, key: PackKey) ?PackedWeight {
        return self.packed_map.get(key);
    }

    fn getOrPackPacked(self: *Session, key: PackKey, src: []const f32) LoadError!PackedWeight {
        if (self.packed_map.get(key)) |pw| return pw;
        const pw = if (key.transposed)
            try packTransposedWeight(self.alloc, src, key.k, key.n, key.batch)
        else
            try packNativeWeight(self.alloc, src, key.k, key.n, key.batch);
        self.packed_map.put(key, pw) catch return error.OutOfMemory;
        self.packed_bytes += pw.bytes();
        return pw;
    }

    fn runAlloc(self: *Session) std.mem.Allocator {
        return self.run_arena.allocator();
    }

    fn dropTensor(self: *Session, sl: *Slot) void {
        if (sl.tensor) |t| t.deinit(if (sl.run_owned) self.runAlloc() else self.alloc);
        sl.tensor = null;
        sl.run_owned = false;
    }

    fn ensureSlot(self: *Session, name: []const u8) LoadError!usize {
        if (self.slot_index.get(name)) |idx| return idx;
        const idx = self.slots.items.len;
        self.slots.append(self.alloc, .{ .name = name }) catch return error.OutOfMemory;
        self.slot_index.put(name, idx) catch return error.OutOfMemory;
        return idx;
    }

    fn slotByName(self: *Session, name: []const u8) ?*Slot {
        const idx = self.slot_index.get(name) orelse return null;
        return &self.slots.items[idx];
    }

    fn refreshPersistent(self: *Session) void {
        var it = self.keep.keyIterator();
        while (it.next()) |k| {
            if (self.slotByName(k.*)) |sl| sl.persistent = true;
        }
    }

    /// Register slots/refcounts for a subgraph's tensors (recursive
    /// for nested branches). See start() for why captures count.
    fn scanSubgraphRefs(self: *Session, parts: onnx.GraphParts) LoadError!void {
        for (parts.initializers) |tp| _ = try self.ensureSlot(tp.name);
        for (parts.inputs) |vi| _ = try self.ensureSlot(vi.name);
        for (parts.outputs) |vi| _ = try self.ensureSlot(vi.name);
        for (parts.nodes) |node| {
            for (node.inputs) |in| {
                if (in.len == 0) continue;
                const idx = try self.ensureSlot(in);
                self.slots.items[idx].ref_base += 1;
            }
            for (node.outputs) |out| {
                if (out.len > 0) _ = try self.ensureSlot(out);
            }
            var ait = node.attrs.valueIterator();
            while (ait.next()) |a| {
                if (a.* == .g) try self.scanSubgraphRefs(a.g.*);
            }
        }
    }

    /// Resolve all tensor names to slots, materialize initializers,
    /// precompute per-slot reference counts, bind node in/out slots and
    /// pack constant weights. Runs once; scopes of values/shapes still
    /// change per run(chunk) through the slots.
    pub fn start(self: *Session) LoadError!void {
        if (self.initialized) return;
        for (self.graph.initializers) |tp| {
            const external: ?dt.TensorView = if (protoHasData(tp)) null else try self.externalView(tp.name);
            var quant: ?dt.TensorView = null;
            if (external) |view| {
                if (validQuantExternal(tp, view) and quantUseIsMatMulBOnly(self.graph, tp.name)) quant = view;
            }
            const t = if (quant != null)
                try emptyQuantPlaceholder(self.alloc, tp)
            else if (external) |view|
                try tensorFromExternal(self.alloc, tp, view)
            else
                try tensorFromProto(self.alloc, tp);
            const idx = try self.ensureSlot(tp.name);
            self.slots.items[idx].tensor = t;
            self.slots.items[idx].is_init = true;
            self.slots.items[idx].persistent = true;
            self.slots.items[idx].quant = quant;
            self.keep.put(tp.name, {}) catch return error.OutOfMemory;
        }
        for (self.graph.inputs) |vi| _ = try self.ensureSlot(vi.name);
        // Reference counts: +1 per node-input occurrence, +1 per graph
        // output (so graph outputs survive the run for `get`).
        var total_in: usize = 0;
        var total_out: usize = 0;
        for (self.graph.nodes) |node| {
            total_in += node.inputs.len;
            total_out += node.outputs.len;
            for (node.inputs) |in| {
                if (in.len == 0) continue;
                const idx = try self.ensureSlot(in);
                self.slots.items[idx].ref_base += 1;
            }
            for (node.outputs) |out| {
                if (out.len > 0) _ = try self.ensureSlot(out);
            }
        }
        for (self.graph.outputs) |out| {
            const idx = try self.ensureSlot(out.name);
            self.slots.items[idx].ref_base += 1;
        }
        // Subgraph (If branch) node inputs are implicit captures of
        // outer tensors: count them as consumers too, or the outer
        // refcount release frees a captured tensor before the branch
        // that reads it runs. Branch-local names also get slots here.
        for (self.graph.nodes) |node| {
            var ait = node.attrs.valueIterator();
            while (ait.next()) |a| {
                if (a.* == .g) try self.scanSubgraphRefs(a.g.*);
            }
        }
        self.refreshPersistent();
        for (self.slots.items) |*sl| sl.ref = sl.ref_base;

        // Bind nodes to flat slot-index arrays.
        const bound_nodes = try self.alloc.alloc(BoundNode, self.graph.nodes.len);
        errdefer self.alloc.free(bound_nodes);
        const bound_ins = try self.alloc.alloc(i32, total_in);
        errdefer self.alloc.free(bound_ins);
        const bound_outs = try self.alloc.alloc(i32, total_out);
        errdefer self.alloc.free(bound_outs);
        var ii: usize = 0;
        var oi: usize = 0;
        for (self.graph.nodes, 0..) |node, ni| {
            const in0 = ii;
            for (node.inputs) |in| {
                bound_ins[ii] = if (in.len == 0) -1 else @intCast(self.slot_index.get(in) orelse return error.MissingTensor);
                ii += 1;
            }
            const out0 = oi;
            for (node.outputs) |out| {
                bound_outs[oi] = if (out.len == 0) -1 else @intCast(self.slot_index.get(out) orelse return error.MissingTensor);
                oi += 1;
            }
            bound_nodes[ni] = .{ .op = opKindOf(node.op), .ins = bound_ins[in0..ii], .outs = bound_outs[out0..oi] };
        }
        self.bound_nodes = bound_nodes;
        self.bound_ins = bound_ins;
        self.bound_outs = bound_outs;

        try self.packConstantWeights();
        self.initialized = true;
    }

    /// Pack every initializer weight used by a MatMul/Gemm/1x1-Conv node
    /// into panel layout, once. Tiny weights stay unpacked (the unpacked
    /// kernels are already efficient there and padding would dominate).
    fn packConstantWeights(self: *Session) LoadError!void {
        const min_elems: usize = 4096;
        for (self.graph.nodes) |node| {
            const op = node.op;
            if (std.mem.eql(u8, op, "MatMul")) {
                if (node.inputs.len < 2 or node.inputs[1].len == 0) continue;
                const sl = self.slotByName(node.inputs[1]) orelse continue;
                if (!sl.is_init or sl.quant != null) continue;
                const t = sl.tensor orelse continue;
                if (t.kind != .f32 or t.shape.len < 2) continue;
                const k = t.shape[t.shape.len - 2];
                const n = t.shape[t.shape.len - 1];
                const batch = prod(t.shape[0 .. t.shape.len - 2]);
                if (batch * k * n < min_elems) continue;
                const key = PackKey{ .name = node.inputs[1], .k = k, .n = n, .batch = batch, .transposed = false };
                _ = try self.getOrPackPacked(key, t.kind.f32);
            } else if (std.mem.eql(u8, op, "Gemm")) {
                if (node.inputs.len < 2 or node.inputs[1].len == 0) continue;
                const sl = self.slotByName(node.inputs[1]) orelse continue;
                if (!sl.is_init or sl.quant != null) continue;
                const t = sl.tensor orelse continue;
                if (t.kind != .f32 or t.shape.len != 2) continue;
                const tb = attrInt(node, "transB", 0) != 0;
                const k = if (tb) t.shape[1] else t.shape[0];
                const n = if (tb) t.shape[0] else t.shape[1];
                if (k * n < min_elems) continue;
                const key = PackKey{ .name = node.inputs[1], .k = k, .n = n, .batch = 1, .transposed = tb };
                _ = try self.getOrPackPacked(key, t.kind.f32);
            } else if (std.mem.eql(u8, op, "Conv")) {
                if (node.inputs.len < 2 or node.inputs[1].len == 0) continue;
                if (!convIsTrivial1x1(node)) continue;
                const sl = self.slotByName(node.inputs[1]) orelse continue;
                if (!sl.is_init or sl.quant != null) continue;
                const t = sl.tensor orelse continue;
                if (t.kind != .f32 or t.shape.len < 2) continue;
                const co = t.shape[0];
                const ci = t.shape[1];
                if (co * ci < min_elems) continue;
                // Packed operand is W^T ([ci, co] effective), panels over co.
                const key = PackKey{ .name = node.inputs[1], .k = ci, .n = co, .batch = 1, .transposed = true };
                _ = try self.getOrPackPacked(key, t.kind.f32);
            }
        }
    }

    /// Drop everything from the previous run except initializers/kept
    /// tensors, so the same Session can execute the graph again (e.g. per
    /// streaming chunk). Packed weights and slot bindings persist.
    pub fn resetRun(self: *Session) LoadError!void {
        if (!self.initialized) try self.start();
        self.refreshPersistent();
        for (self.slots.items) |*sl| {
            if (!sl.persistent) {
                self.dropTensor(sl);
            } else if (sl.run_owned) {
                // Kept node output: move it out of the run arena before reset.
                if (sl.tensor) |t| {
                    const c = try cloneTensor(self.alloc, t);
                    sl.tensor = c;
                    sl.run_owned = false;
                }
            }
            sl.ref = sl.ref_base;
        }
        _ = self.run_arena.reset(.retain_capacity);
    }

    pub fn setInput(self: *Session, name: []const u8, t: Tensor) LoadError!void {
        if (!self.initialized) try self.start();
        const idx = try self.ensureSlot(name);
        const sl = &self.slots.items[idx];
        self.dropTensor(sl);
        // Count the graph input like one extra consumer.
        sl.ref += 1;
        sl.tensor = t;
    }

    pub fn get(self: *Session, name: []const u8) ?Tensor {
        const sl = self.slotByName(name) orelse return null;
        return sl.tensor;
    }

    fn input(self: *Session, name: []const u8) LoadError!Tensor {
        if (name.len == 0) return error.InvalidHeader;
        const sl = self.slotByName(name) orelse return error.MissingTensor;
        return sl.tensor orelse error.MissingTensor;
    }

    fn inSlot(self: *Session, slot: i32) LoadError!Tensor {
        if (slot < 0) return error.InvalidHeader;
        return self.slots.items[@intCast(slot)].tensor orelse error.MissingTensor;
    }

    fn inAt(self: *Session, ins: []const i32, idx: usize) LoadError!Tensor {
        return self.inSlot(ins[idx]);
    }

    fn releaseSlot(self: *Session, slot: i32) void {
        if (slot < 0) return;
        const sl = &self.slots.items[@intCast(slot)];
        if (sl.ref > 0) sl.ref -= 1;
        if (sl.ref == 0 and !sl.persistent) self.dropTensor(sl);
    }

    fn putSlot(self: *Session, slot: i32, t: Tensor) void {
        if (slot < 0) return;
        const sl = &self.slots.items[@intCast(slot)];
        sl.tensor = t;
        sl.run_owned = true;
    }

    fn putAt(self: *Session, outs: []const i32, idx: usize, t: Tensor) void {
        self.putSlot(outs[idx], t);
    }

    fn putOutput(self: *Session, name: []const u8, t: Tensor) LoadError!void {
        if (name.len == 0) return;
        const idx = try self.ensureSlot(name);
        self.slots.items[idx].tensor = t;
        self.slots.items[idx].run_owned = true;
    }

    /// True when `slot` holds an initializer tensor (constant weight).
    fn slotIsInit(self: *Session, slot: i32) bool {
        if (slot < 0) return false;
        return self.slots.items[@intCast(slot)].is_init;
    }

    fn slotQuant(self: *Session, slot: i32) ?dt.TensorView {
        if (slot < 0) return null;
        return self.slots.items[@intCast(slot)].quant;
    }

    fn slotName(self: *Session, slot: i32) []const u8 {
        return self.slots.items[@intCast(slot)].name;
    }

    /// Run all nodes. Graph outputs stay in their slots.
    pub fn run(self: *Session) LoadError!void {
        if (!self.initialized) try self.start();
        self.refreshPersistent();
        for (self.graph.nodes, self.bound_nodes) |node, bnd| {
            try runNode(self, node, bnd);
            for (bnd.ins) |slot| self.releaseSlot(slot);
        }
    }
};
fn protoHasData(tp: onnx.TensorProto) bool {
    if (tp.raw != null) return true;
    return switch (tp.dtype) {
        1 => tp.floats != null,
        7 => tp.int64s != null or tp.int32s != null,
        9 => tp.int32s != null,
        else => false,
    };
}

fn tensorFromExternal(alloc: std.mem.Allocator, tp: onnx.TensorProto, view: dt.TensorView) LoadError!Tensor {
    if (tp.dtype != 1) return error.UnsupportedDtype;
    if (view.ndim != tp.dims.len) return error.DimensionMismatch;
    for (tp.dims, 0..) |d, i| {
        if (view.shape[i] != d) return error.DimensionMismatch;
    }
    const shape = alloc.dupe(usize, tp.dims) catch return error.OutOfMemory;
    errdefer alloc.free(shape);
    const data = try view.materializeF32(alloc);
    return .{ .shape = shape, .kind = .{ .f32 = data }, .owned = true };
}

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

fn shapesEqual(a: []const usize, b: []const usize) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x != y) return false;
    return true;
}

/// Vectorized elementwise loop over a flat range (equal shapes).
fn binF32Range(op: BinOp, av: []const f32, bv: []const f32, out: []f32) void {
    const V = @Vector(8, f32);
    var i: usize = 0;
    switch (op) {
        .add => {
            while (i + 8 <= out.len) : (i += 8) {
                const x: V = av[i..][0..8].*;
                const y: V = bv[i..][0..8].*;
                out[i..][0..8].* = x + y;
            }
        },
        .sub => {
            while (i + 8 <= out.len) : (i += 8) {
                const x: V = av[i..][0..8].*;
                const y: V = bv[i..][0..8].*;
                out[i..][0..8].* = x - y;
            }
        },
        .mul => {
            while (i + 8 <= out.len) : (i += 8) {
                const x: V = av[i..][0..8].*;
                const y: V = bv[i..][0..8].*;
                out[i..][0..8].* = x * y;
            }
        },
        .div => {
            while (i + 8 <= out.len) : (i += 8) {
                const x: V = av[i..][0..8].*;
                const y: V = bv[i..][0..8].*;
                out[i..][0..8].* = x / y;
            }
        },
        .max => {
            while (i + 8 <= out.len) : (i += 8) {
                const x: V = av[i..][0..8].*;
                const y: V = bv[i..][0..8].*;
                out[i..][0..8].* = @max(x, y);
            }
        },
        .pow => {},
    }
    while (i < out.len) : (i += 1) out[i] = applyBinF(op, av[i], bv[i]);
}

const BinCtx = struct {
    op: BinOp,
    av: []const f32,
    bv: []const f32,
    out: []f32,
    chunks: usize,
};

fn binTask(ctx: *BinCtx, task: usize) void {
    const n = ctx.out.len;
    const base = n / ctx.chunks;
    const rem = n % ctx.chunks;
    const start = task * base + @min(task, rem);
    const len = base + @as(usize, @intFromBool(task < rem));
    if (len == 0) return;
    binF32Range(ctx.op, ctx.av[start..][0..len], ctx.bv[start..][0..len], ctx.out[start..][0..len]);
}

fn binF32Equal(op: BinOp, av: []const f32, bv: []const f32, out: []f32, threads: usize) void {
    if (out.len >= (1 << 18)) {
        var ctx = BinCtx{ .op = op, .av = av, .bv = bv, .out = out, .chunks = 16 };
        pool.parRows(BinCtx, &ctx, 16, parThreads(threads), binTask);
        return;
    }
    binF32Range(op, av, bv, out);
}

/// The flat [N] row of a tensor shaped [1,1,...,N] (trailing broadcast),
/// or null when the shape is not of that form.
fn trailingVec(t: Tensor, last: usize) ?[]const f32 {
    if (t.shape.len == 0 or t.shape[t.shape.len - 1] != last) return null;
    for (t.shape[0 .. t.shape.len - 1]) |d| if (d != 1) return null;
    const v = t.kind.f32;
    if (v.len != last) return null;
    return v;
}

/// Trailing-dim broadcast: a [..., N] op b [N], row-wise vector loops.
/// With `swap`, the [N] operand is the left operand instead.
fn binF32Trailing(op: BinOp, av: []const f32, bv: []const f32, out: []f32, n: usize, swap: bool) void {
    const V = @Vector(8, f32);
    const rows = out.len / n;
    for (0..rows) |r| {
        const arow = av[r * n ..][0..n];
        const orow = out[r * n ..][0..n];
        var j: usize = 0;
        switch (op) {
            .add => while (j + 8 <= n) : (j += 8) {
                const x: V = arow[j..][0..8].*;
                const y: V = bv[j..][0..8].*;
                orow[j..][0..8].* = x + y;
            },
            .sub => while (j + 8 <= n) : (j += 8) {
                const x: V = arow[j..][0..8].*;
                const y: V = bv[j..][0..8].*;
                orow[j..][0..8].* = if (swap) y - x else x - y;
            },
            .mul => while (j + 8 <= n) : (j += 8) {
                const x: V = arow[j..][0..8].*;
                const y: V = bv[j..][0..8].*;
                orow[j..][0..8].* = x * y;
            },
            .div => while (j + 8 <= n) : (j += 8) {
                const x: V = arow[j..][0..8].*;
                const y: V = bv[j..][0..8].*;
                orow[j..][0..8].* = if (swap) y / x else x / y;
            },
            .max => while (j + 8 <= n) : (j += 8) {
                const x: V = arow[j..][0..8].*;
                const y: V = bv[j..][0..8].*;
                orow[j..][0..8].* = @max(x, y);
            },
            .pow => {},
        }
        while (j < n) : (j += 1) orow[j] = if (swap) applyBinF(op, bv[j], arow[j]) else applyBinF(op, arow[j], bv[j]);
    }
}

/// exp on 8 lanes (range reduction + degree-6 polynomial, clamps input).
fn expVec8Local(x: @Vector(8, f32)) @Vector(8, f32) {
    const V = @Vector(8, f32);
    const c87: V = @splat(87.0);
    const xc = @min(@max(x, -c87), c87);
    const kf = @floor(xc * @as(V, @splat(1.4426950408889634)) + @as(V, @splat(0.5)));
    const r = xc - kf * @as(V, @splat(0.6931471805599453));
    var p: V = @splat(1.0 / 720.0);
    p = p * r + @as(V, @splat(1.0 / 120.0));
    p = p * r + @as(V, @splat(1.0 / 24.0));
    p = p * r + @as(V, @splat(1.0 / 6.0));
    p = p * r + @as(V, @splat(0.5));
    p = p * r + @as(V, @splat(1.0));
    p = p * r + @as(V, @splat(1.0));
    const Vi = @Vector(8, i32);
    const ki: Vi = @intFromFloat(kf);
    const bits: Vi = (ki + @as(Vi, @splat(127))) << @as(Vi, @splat(23));
    return p * @as(V, @bitCast(bits));
}

fn scalarUnaryF(op: OpKind, x: f32) f32 {
    return switch (op) {
        .neg => -x,
        .abs => @abs(x),
        .exp => expVec8Local(@as(@Vector(8, f32), @splat(x)))[0],
        .log => @log(x),
        .sigmoid => 1.0 / (1.0 + @exp(-x)),
        .tanh => std.math.tanh(x),
        .relu => @max(x, 0),
        .sqrt => @sqrt(x),
        .sin => @sin(x),
        .cos => @cos(x),
        .atan => std.math.atan(x),
        .sign => if (x > 0) @as(f32, 1) else if (x < 0) @as(f32, -1) else @as(f32, 0),
        else => x,
    };
}

/// f32 unary op with the op selected once (vector loops per op).
fn unaryF32(op: OpKind, v: []const f32, o: []f32) void {
    const V = @Vector(8, f32);
    var i: usize = 0;
    switch (op) {
        .neg => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            o[i..][0..8].* = -x;
        },
        .abs => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            o[i..][0..8].* = @abs(x);
        },
        .exp => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            o[i..][0..8].* = expVec8Local(x);
        },
        .sigmoid => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            o[i..][0..8].* = @as(V, @splat(1.0)) / (@as(V, @splat(1.0)) + expVec8Local(-x));
        },
        .tanh => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            const ax = @abs(x);
            const e = expVec8Local(-@as(V, @splat(2.0)) * ax);
            const t = (@as(V, @splat(1.0)) - e) / (@as(V, @splat(1.0)) + e);
            const signv: V = @select(f32, x < @as(V, @splat(0)), @as(V, @splat(-1.0)), @as(V, @splat(1.0)));
            o[i..][0..8].* = signv * t;
        },
        .relu => while (i + 8 <= o.len) : (i += 8) {
            const x: V = v[i..][0..8].*;
            o[i..][0..8].* = @max(x, @as(V, @splat(0)));
        },
        .sqrt => {
            for (v, o) |x, *y| y.* = @sqrt(x);
            return;
        },
        .log => {
            for (v, o) |x, *y| y.* = @log(x);
            return;
        },
        else => {},
    }
    while (i < o.len) : (i += 1) o[i] = scalarUnaryF(op, v[i]);
}

fn binaryF32(alloc: std.mem.Allocator, a: Tensor, b: Tensor, op: BinOp, threads: usize) LoadError!Tensor {
    const out_shape = try broadcastShape(alloc, a.shape, b.shape);
    errdefer alloc.free(out_shape);
    const n = prod(out_shape);
    const data = alloc.alloc(f32, n) catch return error.OutOfMemory;
    const av = a.kind.f32;
    const bv = b.kind.f32;
    // Fast paths avoiding the generic broadcast index walk.
    if (shapesEqual(a.shape, b.shape)) {
        binF32Equal(op, av, bv, data, threads);
        return .{ .shape = out_shape, .kind = .{ .f32 = data } };
    }
    if (b.numel() == 1) {
        const bs: @Vector(8, f32) = @splat(bv[0]);
        var i: usize = 0;
        const V = @Vector(8, f32);
        while (i + 8 <= n) : (i += 8) {
            const x: V = av[i..][0..8].*;
            data[i..][0..8].* = switch (op) {
                .add => x + bs,
                .sub => x - bs,
                .mul => x * bs,
                .div => x / bs,
                .max => @max(x, bs),
                .pow => x,
            };
            if (op == .pow) break;
        }
        if (op == .pow) {
            for (0..n) |e| data[e] = applyBinF(op, av[e], bv[0]);
        } else {
            while (i < n) : (i += 1) data[i] = applyBinF(op, av[i], bv[0]);
        }
        return .{ .shape = out_shape, .kind = .{ .f32 = data } };
    }
    if (a.numel() == 1) {
        for (0..n) |e| data[e] = applyBinF(op, av[0], bv[e]);
        return .{ .shape = out_shape, .kind = .{ .f32 = data } };
    }
    if (a.shape.len >= 1 and b.shape.len >= 1 and out_shape.len >= 1) {
        const last = out_shape[out_shape.len - 1];
        if (a.shape[a.shape.len - 1] == last) {
            if (trailingVec(b, last)) |bv2| {
                binF32Trailing(op, av, bv2, data, last, false);
                return .{ .shape = out_shape, .kind = .{ .f32 = data } };
            }
        }
        if (b.shape[b.shape.len - 1] == last) {
            if (trailingVec(a, last)) |av2| {
                binF32Trailing(op, bv, av2, data, last, true);
                return .{ .shape = out_shape, .kind = .{ .f32 = data } };
            }
        }
        // Column broadcast [M,1] against [M,N] (either operand side).
        if (a.shape.len == 2 and b.shape.len == 2 and a.shape[0] == b.shape[0] and a.shape[1] == last and b.shape[1] == 1) {
            const V = @Vector(8, f32);
            for (0..a.shape[0]) |r| {
                const bs: V = @splat(bv[r]);
                const arow = av[r * last ..][0..last];
                const orow = data[r * last ..][0..last];
                var j: usize = 0;
                while (j + 8 <= last) : (j += 8) {
                    const x: V = arow[j..][0..8].*;
                    orow[j..][0..8].* = switch (op) {
                        .add => x + bs,
                        .sub => x - bs,
                        .mul => x * bs,
                        .div => x / bs,
                        .max => @max(x, bs),
                        .pow => x,
                    };
                    if (op == .pow) break;
                }
                if (op == .pow) {
                    for (0..last) |jj| orow[jj] = applyBinF(op, arow[jj], bv[r]);
                } else {
                    while (j < last) : (j += 1) orow[j] = applyBinF(op, arow[j], bv[r]);
                }
            }
            return .{ .shape = out_shape, .kind = .{ .f32 = data } };
        }
    }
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
    if (shapesEqual(a.shape, b.shape)) {
        for (0..n) |e| data[e] = applyBinI(op, av[e], bv[e]);
        return .{ .shape = out_shape, .kind = .{ .i64 = data } };
    }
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

fn runNode(s: *Session, node: onnx.Node, bnd: Session.BoundNode) LoadError!void {
    const alloc = s.runAlloc();
    if (bnd.op == .constant) {
        if (node.attrs.get("value")) |a| {
            switch (a) {
                .t => |tp| s.putAt(bnd.outs, 0, try tensorFromProto(alloc, tp)),
                else => return error.UnsupportedFormat,
            }
            return;
        }
        if (node.attrs.get("value_float")) |v| {
            const out = try newF32(alloc, &.{});
            out.kind.f32[0] = v.f;
            s.putAt(bnd.outs, 0, out);
            return;
        }
        if (node.attrs.get("value_int")) |v| {
            const out = try newI64(alloc, &.{});
            out.kind.i64[0] = v.i;
            s.putAt(bnd.outs, 0, out);
            return;
        }
        if (node.attrs.get("value_floats")) |v| {
            const out = try newF32(alloc, &.{v.floats.len});
            @memcpy(out.kind.f32, v.floats);
            s.putAt(bnd.outs, 0, out);
            return;
        }
        if (node.attrs.get("value_ints")) |v| {
            const out = try newI64(alloc, &.{v.ints.len});
            @memcpy(out.kind.i64, v.ints);
            s.putAt(bnd.outs, 0, out);
            return;
        }
        return error.InvalidHeader;
    }
    if (bnd.op == .add or bnd.op == .sub or bnd.op == .mul or bnd.op == .div or bnd.op == .pow or bnd.op == .max) {
        const a = try s.inAt(bnd.ins, 0);
        const b = try s.inAt(bnd.ins, 1);
        const bop: BinOp = if (bnd.op == .add) .add else if (bnd.op == .sub) .sub else if (bnd.op == .mul) .mul else if (bnd.op == .div) .div else if (bnd.op == .pow) .pow else .max;
        const out = switch (a.kind) {
            .f32 => try binaryF32(alloc, a, b, bop, s.threads),
            .i64 => try binaryI64(alloc, a, b, bop),
        };
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .neg or bnd.op == .abs or bnd.op == .exp or bnd.op == .log or bnd.op == .sigmoid or bnd.op == .tanh or bnd.op == .relu or bnd.op == .sqrt or bnd.op == .sin or bnd.op == .cos or bnd.op == .atan or bnd.op == .sign) {
        const a = try s.inAt(bnd.ins, 0);
        switch (a.kind) {
            .f32 => |v| {
                const out = try newF32(alloc, a.shape);
                unaryF32(bnd.op, v, out.kind.f32);
                s.putAt(bnd.outs, 0, out);
            },
            .i64 => |v| {
                const out = try newI64(alloc, a.shape);
                const o = out.kind.i64;
                for (v, o) |x, *y| y.* = if (bnd.op == .neg) -x else if (bnd.op == .abs) @intCast(@abs(x)) else if (bnd.op == .sign) @as(i64, if (x > 0) 1 else if (x < 0) -1 else 0) else return error.UnsupportedFormat;
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .cast) {
        const a = try s.inAt(bnd.ins, 0);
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
            s.putAt(bnd.outs, 0, out);
        } else if (to == 7 or to == 6) {
            const out = try newI64(alloc, a.shape);
            const o = out.kind.i64;
            switch (a.kind) {
                .f32 => |v| for (v, o) |x, *y| {
                    y.* = @intFromFloat(x);
                },
                .i64 => |v| @memcpy(o, v),
            }
            s.putAt(bnd.outs, 0, out);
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
            s.putAt(bnd.outs, 0, out);
        } else if (to == 10 or to == 11) { // f16/f64 -> f32
            const out = try newF32(alloc, a.shape);
            const o = out.kind.f32;
            switch (a.kind) {
                .f32 => |v| @memcpy(o, v),
                .i64 => |v| for (v, o) |x, *y| {
                    y.* = @floatFromInt(x);
                },
            }
            s.putAt(bnd.outs, 0, out);
        } else return error.UnsupportedFormat;
        return;
    }
    if (bnd.op == .shape) {
        const a = try s.inAt(bnd.ins, 0);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .gather) {
        const a = try s.inAt(bnd.ins, 0);
        const idx = try s.inAt(bnd.ins, 1);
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
                s.putAt(bnd.outs, 0, out);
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
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .concat) {
        const axis_i = attrInt(node, "axis", 0);
        var rank: usize = 0;
        var n_in: usize = 0;
        for (bnd.ins) |slot| {
            if (slot < 0) continue;
            const t = try s.inSlot(slot);
            rank = t.shape.len;
            n_in += 1;
        }
        if (n_in == 0) return error.InvalidHeader;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        const out_shape = alloc.alloc(usize, rank) catch return error.OutOfMemory;
        defer alloc.free(out_shape);
        const first = try s.inAt(bnd.ins, 0);
        @memcpy(out_shape, first.shape);
        var axis_total: usize = first.shape[axis];
        for (bnd.ins[1..]) |slot| {
            if (slot < 0) continue;
            const t = try s.inSlot(slot);
            axis_total += t.shape[axis];
        }
        out_shape[axis] = axis_total;
        const is_f32 = first.kind == .f32;
        if (is_f32) {
            const out = try newF32(alloc, out_shape);
            var off: usize = 0;
            const outer = prod(out_shape[0..axis]);
            for (0..outer) |o| {
                for (bnd.ins) |slot| {
                    if (slot < 0) continue;
                    const t = try s.inSlot(slot);
                    const piece = t.shape[axis] * prod(out_shape[axis + 1 ..]);
                    @memcpy(out.kind.f32[off..][0..piece], t.kind.f32[o * piece ..][0..piece]);
                    off += piece;
                }
            }
            s.putAt(bnd.outs, 0, out);
        } else {
            const out = try newI64(alloc, out_shape);
            var off: usize = 0;
            const outer = prod(out_shape[0..axis]);
            for (0..outer) |o| {
                for (bnd.ins) |slot| {
                    if (slot < 0) continue;
                    const t = try s.inSlot(slot);
                    const piece = t.shape[axis] * prod(out_shape[axis + 1 ..]);
                    @memcpy(out.kind.i64[off..][0..piece], t.kind.i64[o * piece ..][0..piece]);
                    off += piece;
                }
            }
            s.putAt(bnd.outs, 0, out);
        }
        return;
    }
    if (bnd.op == .unsqueeze or bnd.op == .squeeze) {
        const a = try s.inAt(bnd.ins, 0);
        var axes: []const i64 = &.{};
        if (attrInts(node, "axes")) |v| {
            axes = v;
        } else if (node.inputs.len > 1 and node.inputs[1].len > 0) {
            axes = (try s.inAt(bnd.ins, 1)).kind.i64;
        }
        if (bnd.op == .unsqueeze) {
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
            s.putAt(bnd.outs, 0, try reshapeTensor(alloc, a, out_shape));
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
            s.putAt(bnd.outs, 0, try reshapeTensor(alloc, a, out_shape.items));
        }
        return;
    }
    if (bnd.op == .reshape) {
        const a = try s.inAt(bnd.ins, 0);
        const shp = try s.inAt(bnd.ins, 1);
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
        s.putAt(bnd.outs, 0, try reshapeTensor(alloc, a, target));
        return;
    }
    if (bnd.op == .transpose) {
        const a = try s.inAt(bnd.ins, 0);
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
        const fast_done = switch (a.kind) {
            .f32 => |v| transposeFast(f32, v, out.kind.f32, a.shape, perm),
            .i64 => |v| transposeFast(i64, v, out.kind.i64, a.shape, perm),
        };
        if (fast_done) {
            s.putAt(bnd.outs, 0, out);
            return;
        }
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .softmax or bnd.op == .log_softmax) {
        const is_log = bnd.op == .log_softmax;
        const a = try s.inAt(bnd.ins, 0);
        const axis_i = attrInt(node, "axis", -1);
        const rank = a.shape.len;
        const axis: usize = if (axis_i < 0) @intCast(@as(i64, @intCast(rank)) + axis_i) else @intCast(axis_i);
        const out = try newF32(alloc, a.shape);
        const v = a.kind.f32;
        const o = out.kind.f32;
        const outer = prod(a.shape[0..axis]);
        const inner = prod(a.shape[axis + 1 ..]);
        const dim = a.shape[axis];
        if (inner == 1) {
            // Last-axis softmax: contiguous rows, vector exp/max/scale.
            // LogSoftmax needs no per-element log: x - (mx + log(sum)).
            const V = @Vector(8, f32);
            for (0..outer) |r| {
                const xrow = v[r * dim ..][0..dim];
                const orow = o[r * dim ..][0..dim];
                var mxv: V = @splat(-std.math.inf(f32));
                var i: usize = 0;
                while (i + 8 <= dim) : (i += 8) {
                    mxv = @max(mxv, @as(V, xrow[i..][0..8].*));
                }
                var mx: f32 = @reduce(.Max, mxv);
                while (i < dim) : (i += 1) mx = @max(mx, xrow[i]);
                const mx8: V = @splat(mx);
                var acc: V = @splat(0);
                i = 0;
                while (i + 8 <= dim) : (i += 8) {
                    const e = expVec8Local(@as(V, xrow[i..][0..8].*) - mx8);
                    orow[i..][0..8].* = e;
                    acc += e;
                }
                var sum: f32 = @reduce(.Add, acc);
                while (i < dim) : (i += 1) {
                    const e = expVec8Local(@as(V, @splat(xrow[i] - mx)))[0];
                    orow[i] = e;
                    sum += e;
                }
                if (is_log) {
                    const lse: V = @splat(mx + @log(sum));
                    i = 0;
                    while (i + 8 <= dim) : (i += 8) {
                        const x: V = xrow[i..][0..8].*;
                        orow[i..][0..8].* = x - lse;
                    }
                    while (i < dim) : (i += 1) orow[i] = xrow[i] - (mx + @log(sum));
                } else {
                    const inv: V = @splat(1.0 / sum);
                    i = 0;
                    while (i + 8 <= dim) : (i += 8) {
                        const e: V = orow[i..][0..8].*;
                        orow[i..][0..8].* = e * inv;
                    }
                    const invs = 1.0 / sum;
                    while (i < dim) : (i += 1) orow[i] *= invs;
                }
            }
            s.putAt(bnd.outs, 0, out);
            return;
        }
        @memcpy(o, v);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .matmul) {
        const a = try s.inAt(bnd.ins, 0);
        const b = try s.inAt(bnd.ins, 1);
        try matmul(s, node, bnd, a, b);
        return;
    }
    if (bnd.op == .gemm) {
        const a = try s.inAt(bnd.ins, 0);
        const b = try s.inAt(bnd.ins, 1);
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
        const fast: bool = blk: {
            if (a.shape.len != 2 or b.shape.len != 2) break :blk false;
            // Packed path (initializer B): the packed copy already encodes
            // the transB effective matrix, so it serves both tb values.
            const packed_b: ?PackedWeight = blk2: {
                if (!s.slotIsInit(bnd.ins[1])) break :blk2 null;
                const key = PackKey{ .name = s.slotName(bnd.ins[1]), .k = k, .n = n, .batch = 1, .transposed = tb };
                if (s.findPacked(key)) |pw| break :blk2 pw;
                if (k * n >= 4096) break :blk2 try s.getOrPackPacked(key, bv);
                break :blk2 null;
            };
            if (packed_b) |pw| {
                const pdata = pw.batchSlice(0);
                if (m == 1) {
                    packedGemv(av, pdata, o, k, n, alpha, s.threads);
                } else if (!ta) {
                    packedGemm(av, pdata, o, m, k, n, alpha, s.threads);
                } else break :blk false;
                break :blk true;
            }
            // Unpacked fast paths.
            if (ta) break :blk false;
            if (!tb) {
                if (m == 1) {
                    gemvNT(av, bv, o, k, n, s.threads);
                    if (alpha != 1.0) {
                        for (o) |*v| v.* = v.* * alpha;
                    }
                } else {
                    gemmNTPar(av, bv, o, m, k, n, s.threads);
                    if (alpha != 1.0) {
                        for (o) |*v| v.* = v.* * alpha;
                    }
                }
                break :blk true;
            }
            if (m == 1) {
                for (0..n) |j| o[j] = alpha * dispatch.dotF32(av, bv[j * k ..][0..k]);
                break :blk true;
            }
            break :blk false;
        };
        if (!fast) {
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
        }
        if (node.inputs.len > 2 and node.inputs[2].len > 0) {
            const c = try s.inAt(bnd.ins, 2);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .slice) {
        try sliceOp(s, node, bnd);
        return;
    }
    if (bnd.op == .range) {
        const start = try s.inAt(bnd.ins, 0);
        const limit = try s.inAt(bnd.ins, 1);
        const delta = try s.inAt(bnd.ins, 2);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .expand) {
        const a = try s.inAt(bnd.ins, 0);
        const shp = try s.inAt(bnd.ins, 1);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .constant_of_shape) {
        const shp = try s.inAt(bnd.ins, 0);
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
            s.putAt(bnd.outs, 0, out);
        } else {
            const out = try newF32(alloc, target);
            @memset(out.kind.f32, val_f);
            s.putAt(bnd.outs, 0, out);
        }
        return;
    }
    if (bnd.op == .tile) {
        const a = try s.inAt(bnd.ins, 0);
        const reps = try s.inAt(bnd.ins, 1);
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .where) {
        const cond = try s.inAt(bnd.ins, 0);
        const a = try s.inAt(bnd.ins, 1);
        const b = try s.inAt(bnd.ins, 2);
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
                s.putAt(bnd.outs, 0, out);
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
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .equal or bnd.op == .less_or_equal or bnd.op == .greater_or_equal or bnd.op == .less) {
        const a = try s.inAt(bnd.ins, 0);
        const b = try s.inAt(bnd.ins, 1);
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
        const is_eq = bnd.op == .equal;
        const is_le = bnd.op == .less_or_equal;
        const is_lt = bnd.op == .less;
        switch (a.kind) {
            .f32 => {
                const av = a.kind.f32;
                if (b.kind != .f32) return error.UnsupportedFormat;
                const bv = b.kind.f32;
                for (0..n) |e| {
                    const x = av[ao];
                    const y = bv[bo];
                    out.kind.i64[e] = if (is_eq) @intFromBool(x == y) else if (is_le) @intFromBool(x <= y) else if (is_lt) @intFromBool(x < y) else @intFromBool(x >= y);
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
                    out.kind.i64[e] = if (is_eq) @intFromBool(x == y) else if (is_le) @intFromBool(x <= y) else if (is_lt) @intFromBool(x < y) else @intFromBool(x >= y);
                    advance(out_shape, idx, as, bs, &ao, &bo);
                }
            },
        }
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .reduce_mean or bnd.op == .reduce_sum) {
        const a = try s.inAt(bnd.ins, 0);
        var axes: []const i64 = &.{};
        if (attrInts(node, "axes")) |v| {
            axes = v;
        } else if (node.inputs.len > 1 and node.inputs[1].len > 0) {
            axes = (try s.inAt(bnd.ins, 1)).kind.i64;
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
        if (bnd.op == .reduce_mean) {
            var denom: usize = 1;
            for (0..a.shape.len) |i| if (mask_buf[i]) {
                denom *= a.shape[i];
            };
            for (o) |*ov| ov.* /= @floatFromInt(denom);
        }
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .conv) {
        try convOp(s, node, bnd);
        return;
    }
    if (bnd.op == .gather_elements) {
        const a = try s.inAt(bnd.ins, 0);
        const idx = try s.inAt(bnd.ins, 1);
        const rank = a.shape.len;
        if (rank == 0 or idx.shape.len != rank) return error.DimensionMismatch;
        const axis_i = attrInt(node, "axis", 0);
        const axis_signed: i64 = if (axis_i < 0) @as(i64, @intCast(rank)) + axis_i else axis_i;
        if (axis_signed < 0 or axis_signed >= @as(i64, @intCast(rank))) return error.DimensionMismatch;
        const axis: usize = @intCast(axis_signed);
        if (a.kind != .f32 or idx.kind != .i64) return error.UnsupportedFormat;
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
                    if (gi < 0 or gi >= @as(i64, @intCast(a.shape[ax]))) return error.DimensionMismatch;
                    off += @as(usize, @intCast(gi)) * in_strides[ax];
                } else {
                    if (ii[ax] >= a.shape[ax]) return error.DimensionMismatch;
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
        s.putAt(bnd.outs, 0, out);
        return;
    }
    if (bnd.op == .clip) {
        const a = try s.inAt(bnd.ins, 0);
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
        if (node.inputs.len > 1 and node.inputs[1].len > 0) lo = scalarF(try s.inAt(bnd.ins, 1));
        if (node.inputs.len > 2 and node.inputs[2].len > 0) hi = scalarF(try s.inAt(bnd.ins, 2));
        switch (a.kind) {
            .f32 => |v| {
                const out = try newF32(alloc, a.shape);
                for (v, out.kind.f32) |x, *o| o.* = @min(@max(x, lo), hi);
                s.putAt(bnd.outs, 0, out);
            },
            .i64 => |v| {
                const li: i64 = if (lo == -std.math.inf(f32)) std.math.minInt(i64) else @intFromFloat(lo);
                const hi_: i64 = if (hi == std.math.inf(f32)) std.math.maxInt(i64) else @intFromFloat(hi);
                const out = try newI64(alloc, a.shape);
                for (v, out.kind.i64) |x, *o| o.* = std.math.clamp(x, li, hi_);
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .identity) {
        const a = try s.inAt(bnd.ins, 0);
        s.putAt(bnd.outs, 0, try cloneTensor(alloc, a));
        return;
    }
    if (bnd.op == .mod) {
        const a = try s.inAt(bnd.ins, 0);
        const b = try s.inAt(bnd.ins, 1);
        const fmod = attrInt(node, "fmod", 0) != 0;
        const out_shape = try broadcastShape(alloc, a.shape, b.shape);
        defer alloc.free(out_shape);
        const as = try stridesFor(alloc, a.shape, out_shape);
        defer alloc.free(as);
        const bs = try stridesFor(alloc, b.shape, out_shape);
        defer alloc.free(bs);
        const idx = alloc.alloc(usize, out_shape.len) catch return error.OutOfMemory;
        defer alloc.free(idx);
        @memset(idx, 0);
        var ao: usize = 0;
        var bo: usize = 0;
        switch (a.kind) {
            .f32 => {
                if (b.kind != .f32) return error.UnsupportedFormat;
                const out = try newF32(alloc, out_shape);
                const av = a.kind.f32;
                const bv = b.kind.f32;
                for (0..out.numel()) |e| {
                    const x = av[ao];
                    const y = bv[bo];
                    out.kind.f32[e] = if (y == 0) 0 else if (fmod) @rem(x, y) else @mod(x, y);
                    advance(out_shape, idx, as, bs, &ao, &bo);
                }
                s.putAt(bnd.outs, 0, out);
            },
            .i64 => {
                if (b.kind != .i64) return error.UnsupportedFormat;
                const out = try newI64(alloc, out_shape);
                const av = a.kind.i64;
                const bv = b.kind.i64;
                for (0..out.numel()) |e| {
                    const x = av[ao];
                    const y = bv[bo];
                    out.kind.i64[e] = if (y == 0) 0 else if (fmod) @rem(x, y) else @mod(x, y);
                    advance(out_shape, idx, as, bs, &ao, &bo);
                }
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .scatter_nd) {
        if (attrInt(node, "axis", 0) != 0) return error.UnsupportedFormat;
        const data = try s.inAt(bnd.ins, 0);
        const indices = try s.inAt(bnd.ins, 1);
        const updates = try s.inAt(bnd.ins, 2);
        if (indices.kind != .i64 or indices.shape.len == 0) return error.UnsupportedFormat;
        const k: usize = @intCast(indices.shape[indices.shape.len - 1]);
        if (k == 0 or k > data.shape.len) return error.DimensionMismatch;
        var outer: usize = 1;
        for (indices.shape[0 .. indices.shape.len - 1]) |d| outer *= d;
        var slice: usize = 1;
        for (data.shape[k..]) |d| slice *= d;
        if (updates.numel() != outer * slice) return error.DimensionMismatch;
        const idxv = indices.kind.i64;
        switch (data.kind) {
            .f32 => {
                if (updates.kind != .f32) return error.UnsupportedFormat;
                const out = try cloneTensor(alloc, data);
                const dst = out.kind.f32;
                const upd = updates.kind.f32;
                for (0..outer) |q| {
                    var off: usize = 0;
                    for (0..k) |kk| {
                        var ii = idxv[q * k + kk];
                        if (ii < 0) ii += @intCast(data.shape[kk]);
                        if (ii < 0 or ii >= @as(i64, @intCast(data.shape[kk]))) return error.DimensionMismatch;
                        off = off * data.shape[kk] + @as(usize, @intCast(ii));
                    }
                    @memcpy(dst[off * slice ..][0..slice], upd[q * slice ..][0..slice]);
                }
                s.putAt(bnd.outs, 0, out);
            },
            .i64 => {
                if (updates.kind != .i64) return error.UnsupportedFormat;
                const out = try cloneTensor(alloc, data);
                const dst = out.kind.i64;
                const upd = updates.kind.i64;
                for (0..outer) |q| {
                    var off: usize = 0;
                    for (0..k) |kk| {
                        var ii = idxv[q * k + kk];
                        if (ii < 0) ii += @intCast(data.shape[kk]);
                        if (ii < 0 or ii >= @as(i64, @intCast(data.shape[kk]))) return error.DimensionMismatch;
                        off = off * data.shape[kk] + @as(usize, @intCast(ii));
                    }
                    @memcpy(dst[off * slice ..][0..slice], upd[q * slice ..][0..slice]);
                }
                s.putAt(bnd.outs, 0, out);
            },
        }
        return;
    }
    if (bnd.op == .if_) {
        try runIf(s, node, bnd);
        return;
    }
    return error.UnsupportedFormat;
}

/// Execute the selected branch of an ONNX `If` node against the same
/// slot store as the enclosing graph. Branch tensors capture outer
/// tensors by name; branch-local slots are created on demand and
/// freed when the If completes, with branch outputs transferred to
/// the If node's output slots. No refcount releases happen inside a
/// branch (captured outer tensors keep their outer refcounts).
fn runIf(s: *Session, node: onnx.Node, bnd: Session.BoundNode) LoadError!void {
    const alloc = s.runAlloc();
    const cond = try s.inAt(bnd.ins, 0);
    const cond_true: bool = switch (cond.kind) {
        .f32 => |v| v.len > 0 and v[0] != 0,
        .i64 => |v| v.len > 0 and v[0] != 0,
    };
    const branch_attr = node.attrs.get(if (cond_true) "then_branch" else "else_branch") orelse return error.UnsupportedFormat;
    const branch: *const onnx.GraphParts = switch (branch_attr) {
        .g => |g| g,
        else => return error.UnsupportedFormat,
    };
    if (branch.outputs.len != node.outputs.len) return error.DimensionMismatch;
    const slot_start = s.slots.items.len;
    // Materialize branch-local initializers as persistent slots.
    for (branch.initializers) |tp| {
        const idx = try s.ensureSlot(tp.name);
        if (s.slots.items[idx].tensor == null) {
            s.slots.items[idx].tensor = try tensorFromProto(s.alloc, tp);
            s.slots.items[idx].is_init = true;
            s.slots.items[idx].persistent = true;
        }
    }
    for (branch.nodes) |bnode| {
        const ins = try alloc.alloc(i32, bnode.inputs.len);
        defer alloc.free(ins);
        for (bnode.inputs, 0..) |name, ii| {
            ins[ii] = if (name.len == 0) -1 else @intCast(try s.ensureSlot(name));
        }
        const outs = try alloc.alloc(i32, bnode.outputs.len);
        defer alloc.free(outs);
        for (bnode.outputs, 0..) |name, oo| {
            outs[oo] = if (name.len == 0) -1 else @intCast(try s.ensureSlot(name));
        }
        try runNode(s, bnode, .{ .op = opKindOf(bnode.op), .ins = ins, .outs = outs });
    }
    // Transfer branch outputs to the If output slots.
    for (branch.outputs, bnd.outs) |bo, out_slot| {
        if (out_slot < 0) continue;
        const bidx = s.slot_index.get(bo.name) orelse return error.MissingTensor;
        const bt = s.slots.items[bidx].tensor orelse return error.MissingTensor;
        const out_sl = &s.slots.items[@intCast(out_slot)];
        if (bidx >= slot_start and !s.slots.items[bidx].persistent) {
            out_sl.run_owned = s.slots.items[bidx].run_owned;
            s.slots.items[bidx].tensor = null;
            s.slots.items[bidx].run_owned = false;
            out_sl.tensor = bt;
        } else {
            out_sl.tensor = try cloneTensor(alloc, bt);
            out_sl.run_owned = true;
        }
    }
    // Free branch-local tensors created above (transferred slots are
    // null now; persistent initializers stay for later runs).
    var si: usize = slot_start;
    while (si < s.slots.items.len) : (si += 1) {
        const sl = &s.slots.items[si];
        if (!sl.persistent) s.dropTensor(sl);
    }
}

fn transpose2dTiled(comptime T: type, src: []const T, dst: []T, m: usize, n: usize) void {
    var ii0: usize = 0;
    while (ii0 < m) : (ii0 += 8) {
        var j0: usize = 0;
        while (j0 < n) : (j0 += 8) {
            var tmp: [8][8]T = undefined;
            const im = @min(8, m - ii0);
            const jm = @min(8, n - j0);
            for (0..im) |ii| for (0..jm) |jj| {
                tmp[ii][jj] = src[(ii0 + ii) * n + j0 + jj];
            };
            for (0..im) |ii| for (0..jm) |jj| {
                dst[(j0 + jj) * m + ii0 + ii] = tmp[ii][jj];
            };
        }
    }
}

/// Fast paths for common transpose perms; returns false for others.
fn transposeFast(comptime T: type, src: []const T, dst: []T, shape: []const usize, perm: []const i64) bool {
    // Identity: plain copy.
    var identity = true;
    for (perm, 0..) |p, i| if (p != @as(i64, @intCast(i))) {
        identity = false;
        break;
    };
    if (identity) {
        @memcpy(dst, src);
        return true;
    }
    if (shape.len == 2 and perm.len == 2 and perm[0] == 1 and perm[1] == 0) {
        transpose2dTiled(T, src, dst, shape[0], shape[1]);
        return true;
    }
    if (shape.len == 3 and perm.len == 3 and perm[0] == 0 and perm[1] == 2 and perm[2] == 1) {
        const b = shape[0];
        const m = shape[1];
        const n = shape[2];
        for (0..b) |bb| {
            transpose2dTiled(T, src[bb * m * n ..][0..m * n], dst[bb * m * n ..][0..m * n], m, n);
        }
        return true;
    }
    if (shape.len == 4 and perm.len == 4 and perm[0] == 0 and perm[1] == 2 and perm[2] == 1 and perm[3] == 3) {
        // [B,T,H,D] -> [B,H,T,D]: contiguous D-row copies.
        const b = shape[0];
        const t = shape[1];
        const h = shape[2];
        const d = shape[3];
        for (0..b * h * t) |idx| {
            const bb = idx / (h * t);
            const rem = idx % (h * t);
            const hh = rem / t;
            const tt = rem % t;
            @memcpy(dst[idx * d ..][0..d], src[((bb * t + tt) * h + hh) * d ..][0..d]);
        }
        return true;
    }
    return false;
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

// ---------------------------------------------------------------------------
// Packed weight layout + kernels
//
// Packed data is [batch][panel][k][panel_cols]: within a panel the whole
// K x 32 slab is contiguous, so one panel streams through L1/L2 while all
// row blocks reuse it, and panels are natural parallel tasks. The last
// panel is zero-padded past N (vector loads stay in bounds).
// ---------------------------------------------------------------------------

fn packNativeWeight(alloc: std.mem.Allocator, src: []const f32, k: usize, n: usize, batch: usize) LoadError!PackedWeight {
    const panels = (n + panel_cols - 1) / panel_cols;
    const total = batch * panels * k * panel_cols;
    const data = alloc.alloc(f32, total) catch return error.OutOfMemory;
    errdefer alloc.free(data);
    @memset(data, 0);
    const per = panels * k * panel_cols;
    for (0..batch) |b| {
        for (0..panels) |p| {
            const j0 = p * panel_cols;
            const w = @min(panel_cols, n - j0);
            const dst0 = b * per + p * k * panel_cols;
            for (0..k) |kk| {
                const srow = src[((b * k) + kk) * n + j0 ..][0..w];
                @memcpy(data[dst0 + kk * panel_cols ..][0..w], srow);
            }
        }
    }
    return .{ .data = data, .k = k, .n = n, .batch = batch, .panels = panels, .transposed = false };
}

/// Pack the effective matrix E[k][j] = src[j][k] (src is [N,K] per batch,
/// e.g. a transB Gemm operand or a Conv weight [co,ci,...] used as W^T).
fn packTransposedWeight(alloc: std.mem.Allocator, src: []const f32, k: usize, n: usize, batch: usize) LoadError!PackedWeight {
    const panels = (n + panel_cols - 1) / panel_cols;
    const total = batch * panels * k * panel_cols;
    const data = alloc.alloc(f32, total) catch return error.OutOfMemory;
    errdefer alloc.free(data);
    @memset(data, 0);
    const per = panels * k * panel_cols;
    for (0..batch) |b| {
        for (0..panels) |p| {
            const j0 = p * panel_cols;
            const w = @min(panel_cols, n - j0);
            const dst0 = b * per + p * k * panel_cols;
            for (0..k) |kk| {
                for (0..w) |jj| {
                    data[dst0 + kk * panel_cols + jj] = src[b * n * k + (j0 + jj) * k + kk];
                }
            }
        }
    }
    return .{ .data = data, .k = k, .n = n, .batch = batch, .panels = panels, .transposed = true };
}

/// True when a Conv node is the trivial pointwise case convOp routes to
/// GEMM (1x1 kernel, stride 1, no padding, one group).
fn convIsTrivial1x1(node: onnx.Node) bool {
    if (attrInt(node, "group", 1) != 1) return false;
    const kernel = attrInts(node, "kernel_shape") orelse return false;
    if (kernel.len == 0) return false;
    for (kernel) |kd| if (kd != 1) return false;
    if (attrInts(node, "strides")) |ss| for (ss) |sd| {
        if (sd != 1) return false;
    };
    if (attrInts(node, "pads")) |pp| for (pp) |pd| {
        if (pd != 0) return false;
    };
    return true;
}

const par_threads_cap: usize = 4;

fn parThreads(threads: usize) usize {
    const requested = if (threads == 0) pool.defaultThreads() else threads;
    return @min(requested, par_threads_cap);
}

test "requested ONNX worker counts are honored up to the cap" {
    try std.testing.expectEqual(@as(usize, 1), parThreads(1));
    try std.testing.expectEqual(@as(usize, 2), parThreads(2));
    try std.testing.expectEqual(@as(usize, 4), parThreads(8));
}

/// 4 rows x 16 cols tile against one packed panel slab.
fn packedTile16x4(a: []const f32, panel: []const f32, out: []f32, kdim: usize, n: usize, i: usize, col_off: usize, out_col: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc: [4][2]V = undefined;
    for (0..4) |r| {
        acc[r][0] = @splat(0);
        acc[r][1] = @splat(0);
    }
    for (0..kdim) |k| {
        const w0: V = panel[k * panel_cols + col_off ..][0..8].*;
        const w1: V = panel[k * panel_cols + col_off + 8 ..][0..8].*;
        acc[0][0] = @mulAdd(V, @as(V, @splat(a[i * kdim + k])), w0, acc[0][0]);
        acc[0][1] = @mulAdd(V, @as(V, @splat(a[i * kdim + k])), w1, acc[0][1]);
        acc[1][0] = @mulAdd(V, @as(V, @splat(a[(i + 1) * kdim + k])), w0, acc[1][0]);
        acc[1][1] = @mulAdd(V, @as(V, @splat(a[(i + 1) * kdim + k])), w1, acc[1][1]);
        acc[2][0] = @mulAdd(V, @as(V, @splat(a[(i + 2) * kdim + k])), w0, acc[2][0]);
        acc[2][1] = @mulAdd(V, @as(V, @splat(a[(i + 2) * kdim + k])), w1, acc[2][1]);
        acc[3][0] = @mulAdd(V, @as(V, @splat(a[(i + 3) * kdim + k])), w0, acc[3][0]);
        acc[3][1] = @mulAdd(V, @as(V, @splat(a[(i + 3) * kdim + k])), w1, acc[3][1]);
    }
    const av: V = @splat(alpha);
    for (0..4) |r| {
        out[(i + r) * n + out_col ..][0..8].* = acc[r][0] * av;
        out[(i + r) * n + out_col + 8 ..][0..8].* = acc[r][1] * av;
    }
}

fn packedTile16x1(a: []const f32, panel: []const f32, out: []f32, kdim: usize, n: usize, i: usize, col_off: usize, out_col: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    for (0..kdim) |k| {
        const av: V = @splat(a[i * kdim + k]);
        acc0 = @mulAdd(V, av, @as(V, panel[k * panel_cols + col_off ..][0..8].*), acc0);
        acc1 = @mulAdd(V, av, @as(V, panel[k * panel_cols + col_off + 8 ..][0..8].*), acc1);
    }
    const av: V = @splat(alpha);
    out[i * n + out_col ..][0..8].* = acc0 * av;
    out[i * n + out_col + 8 ..][0..8].* = acc1 * av;
}

fn packedTile8x4(a: []const f32, panel: []const f32, out: []f32, kdim: usize, n: usize, i: usize, col_off: usize, out_col: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc: [4]V = @splat(@as(V, @splat(0)));
    for (0..kdim) |k| {
        const w: V = panel[k * panel_cols + col_off ..][0..8].*;
        acc[0] = @mulAdd(V, @as(V, @splat(a[i * kdim + k])), w, acc[0]);
        acc[1] = @mulAdd(V, @as(V, @splat(a[(i + 1) * kdim + k])), w, acc[1]);
        acc[2] = @mulAdd(V, @as(V, @splat(a[(i + 2) * kdim + k])), w, acc[2]);
        acc[3] = @mulAdd(V, @as(V, @splat(a[(i + 3) * kdim + k])), w, acc[3]);
    }
    const av: V = @splat(alpha);
    for (0..4) |r| out[(i + r) * n + out_col ..][0..8].* = acc[r] * av;
}

fn packedTile8x1(a: []const f32, panel: []const f32, out: []f32, kdim: usize, n: usize, i: usize, col_off: usize, out_col: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc: V = @splat(0);
    for (0..kdim) |k| {
        acc = @mulAdd(V, @as(V, @splat(a[i * kdim + k])), @as(V, panel[k * panel_cols + col_off ..][0..8].*), acc);
    }
    out[i * n + out_col ..][0..8].* = acc * @as(V, @splat(alpha));
}

/// Rows [i0,i1) of one panel (panel index p) of a packed GEMM.
fn packedGemmPanelRows(a: []const f32, pdata: []const f32, out: []f32, kdim: usize, n: usize, alpha: f32, p: usize, row0: usize, row1: usize) void {
    const panel = pdata[p * kdim * panel_cols ..][0..kdim * panel_cols];
    const j0 = p * panel_cols;
    const width = @min(panel_cols, n - j0);
    var jj: usize = 0;
    while (jj + 16 <= width) : (jj += 16) {
        var i = row0;
        while (i + 4 <= row1) : (i += 4) packedTile16x4(a, panel, out, kdim, n, i, jj, j0 + jj, alpha);
        while (i < row1) : (i += 1) packedTile16x1(a, panel, out, kdim, n, i, jj, j0 + jj, alpha);
    }
    if (jj + 8 <= width) {
        var i = row0;
        while (i + 4 <= row1) : (i += 4) packedTile8x4(a, panel, out, kdim, n, i, jj, j0 + jj, alpha);
        while (i < row1) : (i += 1) packedTile8x1(a, panel, out, kdim, n, i, jj, j0 + jj, alpha);
        jj += 8;
    }
    while (jj < width) : (jj += 1) {
        for (row0..row1) |i| {
            var acc: f32 = 0;
            for (0..kdim) |k| acc += a[i * kdim + k] * panel[k * panel_cols + jj];
            out[i * n + j0 + jj] = alpha * acc;
        }
    }
}

fn packedGemmSerial(a: []const f32, pdata: []const f32, out: []f32, m: usize, kdim: usize, n: usize, alpha: f32) void {
    const panels = (n + panel_cols - 1) / panel_cols;
    for (0..panels) |p| {
        var i: usize = 0;
        while (i < m) : (i += 4) {
            packedGemmPanelRows(a, pdata, out, kdim, n, alpha, p, i, @min(i + 4, m));
        }
    }
}

const PackedGemmCtx = struct {
    a: []const f32,
    pdata: []const f32,
    out: []f32,
    m: usize,
    kdim: usize,
    n: usize,
    alpha: f32,
    row_blocks: usize,
};

fn packedGemmTask(ctx: *PackedGemmCtx, task: usize) void {
    const p = task / ctx.row_blocks;
    const rb = task % ctx.row_blocks;
    const row0 = rb * 4;
    packedGemmPanelRows(ctx.a, ctx.pdata, ctx.out, ctx.kdim, ctx.n, ctx.alpha, p, row0, @min(row0 + 4, ctx.m));
}

fn packedGemm(a: []const f32, pdata: []const f32, out: []f32, m: usize, kdim: usize, n: usize, alpha: f32, threads: usize) void {
    const work = @as(u128, m) * kdim * n;
    const panels = (n + panel_cols - 1) / panel_cols;
    const row_blocks = (m + 3) / 4;
    const tasks = panels * row_blocks;
    if (work < (1 << 20) or tasks < 2) {
        packedGemmSerial(a, pdata, out, m, kdim, n, alpha);
        return;
    }
    var ctx = PackedGemmCtx{ .a = a, .pdata = pdata, .out = out, .m = m, .kdim = kdim, .n = n, .alpha = alpha, .row_blocks = row_blocks };
    pool.parRows(PackedGemmCtx, &ctx, tasks, parThreads(threads), packedGemmTask);
}

/// Palette of one packed panel into out[j0..] (width <= 32, padded loads).
fn packedGemvPanel(a: []const f32, panel: []const f32, out: []f32, kdim: usize, n: usize, p: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc: [4]V = @splat(@as(V, @splat(0)));
    for (0..kdim) |k| {
        const av: V = @splat(a[k]);
        const row = panel[k * panel_cols ..];
        acc[0] = @mulAdd(V, av, @as(V, row[0..8].*), acc[0]);
        acc[1] = @mulAdd(V, av, @as(V, row[8..16].*), acc[1]);
        acc[2] = @mulAdd(V, av, @as(V, row[16..24].*), acc[2]);
        acc[3] = @mulAdd(V, av, @as(V, row[24..32].*), acc[3]);
    }
    const av: V = @splat(alpha);
    var tmp: [32]f32 = undefined;
    for (0..4) |q| tmp[q * 8 ..][0..8].* = acc[q] * av;
    const j0 = p * panel_cols;
    const width = @min(panel_cols, n - j0);
    @memcpy(out[j0..][0..width], tmp[0..width]);
}

/// Two adjacent panels as one 64-wide sweep (8 accumulator chains).
fn packedGemvPanelPair(a: []const f32, panel0: []const f32, panel1: []const f32, out: []f32, kdim: usize, n: usize, p: usize, alpha: f32) void {
    const V = @Vector(8, f32);
    var acc: [8]V = @splat(@as(V, @splat(0)));
    for (0..kdim) |k| {
        const av: V = @splat(a[k]);
        const r0 = panel0[k * panel_cols ..];
        const r1 = panel1[k * panel_cols ..];
        acc[0] = @mulAdd(V, av, @as(V, r0[0..8].*), acc[0]);
        acc[1] = @mulAdd(V, av, @as(V, r0[8..16].*), acc[1]);
        acc[2] = @mulAdd(V, av, @as(V, r0[16..24].*), acc[2]);
        acc[3] = @mulAdd(V, av, @as(V, r0[24..32].*), acc[3]);
        acc[4] = @mulAdd(V, av, @as(V, r1[0..8].*), acc[4]);
        acc[5] = @mulAdd(V, av, @as(V, r1[8..16].*), acc[5]);
        acc[6] = @mulAdd(V, av, @as(V, r1[16..24].*), acc[6]);
        acc[7] = @mulAdd(V, av, @as(V, r1[24..32].*), acc[7]);
    }
    const av: V = @splat(alpha);
    var tmp: [64]f32 = undefined;
    for (0..8) |q| tmp[q * 8 ..][0..8].* = acc[q] * av;
    const j0 = p * panel_cols;
    const width = @min(64, n - j0);
    @memcpy(out[j0..][0..width], tmp[0..width]);
}

fn packedGemvSerial(a: []const f32, pdata: []const f32, out: []f32, kdim: usize, n: usize, alpha: f32) void {
    const panels = (n + panel_cols - 1) / panel_cols;
    var p: usize = 0;
    while (p + 1 < panels) : (p += 2) {
        packedGemvPanelPair(a, pdata[p * kdim * panel_cols ..][0..kdim * panel_cols], pdata[(p + 1) * kdim * panel_cols ..][0..kdim * panel_cols], out, kdim, n, p, alpha);
    }
    if (p < panels) {
        packedGemvPanel(a, pdata[p * kdim * panel_cols ..][0..kdim * panel_cols], out, kdim, n, p, alpha);
    }
}

const PackedGemvCtx = struct {
    a: []const f32,
    pdata: []const f32,
    out: []f32,
    kdim: usize,
    n: usize,
    alpha: f32,
};

fn packedGemvTask(ctx: *PackedGemvCtx, p: usize) void {
    packedGemvPanel(ctx.a, ctx.pdata[p * ctx.kdim * panel_cols ..][0..ctx.kdim * panel_cols], ctx.out, ctx.kdim, ctx.n, p, ctx.alpha);
}

fn packedGemv(a: []const f32, pdata: []const f32, out: []f32, kdim: usize, n: usize, alpha: f32, threads: usize) void {
    const work = @as(u128, kdim) * n;
    const panels = (n + panel_cols - 1) / panel_cols;
    if (work < (1 << 16) or panels < 2) {
        packedGemvSerial(a, pdata, out, kdim, n, alpha);
        return;
    }
    var ctx = PackedGemvCtx{ .a = a, .pdata = pdata, .out = out, .kdim = kdim, .n = n, .alpha = alpha };
    pool.parRows(PackedGemvCtx, &ctx, panels, parThreads(threads), packedGemvTask);
}

/// Packed 1x1 conv: computes out[co][s] tiles directly from W^T panels
/// (panels over co). Tile: 4 spatial positions x 16 co, bias fused as the
/// accumulator seed. Co/s remainders fall back to scalar loops here.
fn packedConvPanelRows(x: []const f32, pdata: []const f32, out: []f32, cin: usize, co: usize, spatial: usize, bias: ?[]const f32, p: usize, s0: usize, s1: usize) void {
    const V = @Vector(8, f32);
    const panel = pdata[p * cin * panel_cols ..][0..cin * panel_cols];
    const c0 = p * panel_cols;
    const width = @min(panel_cols, co - c0);
    // Scalar remainder population (co tail < 16 handled by caller ranges
    // in 16/8 tiles; sub-8 widths use the scalar loop below).
    var jj: usize = 0;
    while (jj + 16 <= width) : (jj += 16) {
        var s = s0;
        while (s + 4 <= s1) : (s += 4) {
            var acc: [4][2]V = undefined;
            for (0..4) |r| {
                if (bias) |bv| {
                    acc[r][0] = bv[c0 + jj ..][0..8].*;
                    acc[r][1] = bv[c0 + jj + 8 ..][0..8].*;
                } else {
                    acc[r][0] = @splat(0);
                    acc[r][1] = @splat(0);
                }
            }
            for (0..cin) |k| {
                const w0: V = panel[k * panel_cols + jj ..][0..8].*;
                const w1: V = panel[k * panel_cols + jj + 8 ..][0..8].*;
                for (0..4) |r| {
                    const xv: V = @splat(x[k * spatial + s + r]);
                    acc[r][0] = @mulAdd(V, xv, w0, acc[r][0]);
                    acc[r][1] = @mulAdd(V, xv, w1, acc[r][1]);
                }
            }
            for (0..4) |r| {
                for (0..2) |h| {
                    const tmp8: [8]f32 = acc[r][h];
                    for (0..8) |lane| {
                        out[(c0 + jj + h * 8 + lane) * spatial + s + r] = tmp8[lane];
                    }
                }
            }
        }
        while (s < s1) : (s += 1) {
            var acc0: V = undefined;
            var acc1: V = undefined;
            if (bias) |bv| {
                acc0 = bv[c0 + jj ..][0..8].*;
                acc1 = bv[c0 + jj + 8 ..][0..8].*;
            } else {
                acc0 = @splat(0);
                acc1 = @splat(0);
            }
            for (0..cin) |k| {
                const xv: V = @splat(x[k * spatial + s]);
                acc0 = @mulAdd(V, xv, @as(V, panel[k * panel_cols + jj ..][0..8].*), acc0);
                acc1 = @mulAdd(V, xv, @as(V, panel[k * panel_cols + jj + 8 ..][0..8].*), acc1);
            }
            const t0: [8]f32 = acc0;
            const t1: [8]f32 = acc1;
            for (0..8) |lane| {
                out[(c0 + jj + lane) * spatial + s] = t0[lane];
                out[(c0 + jj + 8 + lane) * spatial + s] = t1[lane];
            }
        }
    }
    if (jj + 8 <= width) {
        var s = s0;
        while (s + 4 <= s1) : (s += 4) {
            var acc: [4]V = undefined;
            for (0..4) |r| {
                if (bias) |bv| {
                    acc[r] = bv[c0 + jj ..][0..8].*;
                } else {
                    acc[r] = @splat(0);
                }
            }
            for (0..cin) |k| {
                const w0: V = panel[k * panel_cols + jj ..][0..8].*;
                for (0..4) |r| {
                    acc[r] = @mulAdd(V, @as(V, @splat(x[k * spatial + s + r])), w0, acc[r]);
                }
            }
            for (0..4) |r| {
                const tmp8: [8]f32 = acc[r];
                for (0..8) |lane| out[(c0 + jj + lane) * spatial + s + r] = tmp8[lane];
            }
        }
        while (s < s1) : (s += 1) {
            var acc0: V = if (bias) |bv| bv[c0 + jj ..][0..8].* else @splat(0);
            for (0..cin) |k| {
                acc0 = @mulAdd(V, @as(V, @splat(x[k * spatial + s])), @as(V, panel[k * panel_cols + jj ..][0..8].*), acc0);
            }
            const t0: [8]f32 = acc0;
            for (0..8) |lane| out[(c0 + jj + lane) * spatial + s] = t0[lane];
        }
        jj += 8;
    }
    while (jj < width) : (jj += 1) {
        for (s0..s1) |s| {
            var acc: f32 = if (bias) |bv| bv[c0 + jj] else 0;
            for (0..cin) |k| acc += x[k * spatial + s] * panel[k * panel_cols + jj];
            out[(c0 + jj) * spatial + s] = acc;
        }
    }
}

const PackedConvCtx = struct {
    x: []const f32,
    pdata: []const f32,
    out: []f32,
    cin: usize,
    co: usize,
    spatial: usize,
    bias: ?[]const f32,
    s_blocks: usize,
};

fn packedConvTask(ctx: *PackedConvCtx, task: usize) void {
    const p = task / ctx.s_blocks;
    const sb = task % ctx.s_blocks;
    const s0 = sb * 4;
    packedConvPanelRows(ctx.x, ctx.pdata, ctx.out, ctx.cin, ctx.co, ctx.spatial, ctx.bias, p, s0, @min(s0 + 4, ctx.spatial));
}

fn packedConv1x1(x: []const f32, pdata: []const f32, out: []f32, cin: usize, co: usize, spatial: usize, bias: ?[]const f32, threads: usize) void {
    const work = @as(u128, co) * spatial * cin;
    const panels = (co + panel_cols - 1) / panel_cols;
    const s_blocks = (spatial + 3) / 4;
    const tasks = panels * s_blocks;
    if (work < (1 << 20) or tasks < 2) {
        for (0..panels) |p| {
            var s: usize = 0;
            while (s < spatial) : (s += 4) {
                packedConvPanelRows(x, pdata, out, cin, co, spatial, bias, p, s, @min(s + 4, spatial));
            }
        }
        return;
    }
    var ctx = PackedConvCtx{ .x = x, .pdata = pdata, .out = out, .cin = cin, .co = co, .spatial = spatial, .bias = bias, .s_blocks = s_blocks };
    pool.parRows(PackedConvCtx, &ctx, tasks, parThreads(threads), packedConvTask);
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

const GemmNtCtx = struct {
    a: []const f32,
    b: []const f32,
    out: []f32,
    m: usize,
    kdim: usize,
    n: usize,
};

fn gemmNtBlock(ctx: *GemmNtCtx, blk: usize) void {
    const row0 = blk * 4;
    const rows = @min(4, ctx.m - row0);
    gemmNT(ctx.a[row0 * ctx.kdim ..][0..rows * ctx.kdim], ctx.b, ctx.out[row0 * ctx.n ..][0..rows * ctx.n], rows, ctx.kdim, ctx.n);
}

/// gemmNT with row blocks spread over the pool for large dynamic-B calls.
fn gemmNTPar(a: []const f32, b: []const f32, out: []f32, m: usize, kdim: usize, n: usize, threads: usize) void {
    const work = @as(u128, m) * kdim * n;
    if (work < (1 << 20) or m < 8) {
        gemmNT(a, b, out, m, kdim, n);
        return;
    }
    var ctx = GemmNtCtx{ .a = a, .b = b, .out = out, .m = m, .kdim = kdim, .n = n };
    pool.parRows(GemmNtCtx, &ctx, (m + 3) / 4, parThreads(threads), gemmNtBlock);
}

const QuantKnCtx = struct {
    a: []const f32,
    w: dt.TensorView,
    out: []f32,
    m: usize,
    kdim: usize,
    n: usize,
    blocks: usize,
};

const QuantKnDecoded = struct {
    values: @Vector(32, f32),
    scale: f32,
};

/// Decode integer codes and their scale, but do not yet apply either the
/// scale or the integer zero offset. The offset is constant for every lane
/// (8 for q4, 128 for sign-flipped q8); because activation and scale are
/// scalar within one block, it can be factored out of the k accumulation.
fn decodeQuantKnBlockVec(comptime dtype: dt.DType, src: []const u8) QuantKnDecoded {
    const scale_bits = std.mem.readInt(u16, src[0..2], .little);
    const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
    const V32f = @Vector(32, f32);
    switch (dtype) {
        .q4_0 => {
            const packed_nibbles: @Vector(16, u8) = src[2..18].*;
            const lo = packed_nibbles & @as(@Vector(16, u8), @splat(0x0f));
            const hi = packed_nibbles >> @as(@Vector(16, u8), @splat(4));
            const q_u8 = std.simd.join(lo, hi);
            const qf: V32f = @floatFromInt(q_u8);
            return .{ .values = qf, .scale = scale };
        },
        .q8_0 => {
            const raw: @Vector(32, u8) = src[2..34].*;
            // xoring the sign bit maps signed q to unsigned q+128 exactly.
            // As with q4's +8 bias, the constant subtraction is factored out
            // of the whole k accumulation instead of happening per lane.
            const q_u8 = raw ^ @as(@Vector(32, u8), @splat(0x80));
            const qf: V32f = @floatFromInt(q_u8);
            return .{ .values = qf, .scale = scale };
        },
        else => unreachable,
    }
}

fn quantKnOffset(comptime dtype: dt.DType) f32 {
    return switch (dtype) {
        .q4_0 => 8,
        .q8_0 => 128,
        else => unreachable,
    };
}

fn quantKnRowTile(comptime rows: usize, comptime dtype: dt.DType, ctx: *const QuantKnCtx, row0: usize, block: usize) void {
    const V32f = @Vector(32, f32);
    const c0 = block * 32;
    const info = comptime dtype.blockInfo().?;
    const row_stride = (ctx.n / 32) * info.bytes;
    var acc: [rows]V32f = undefined;
    var scaled_sum: [rows]f32 = undefined;
    inline for (0..rows) |r| {
        acc[r] = @splat(0);
        scaled_sum[r] = 0;
    }
    for (0..ctx.kdim) |k| {
        const src = ctx.w.bytes[k * row_stride + block * info.bytes ..][0..info.bytes];
        const dec = decodeQuantKnBlockVec(dtype, src);
        inline for (0..rows) |r| {
            const asc = ctx.a[(row0 + r) * ctx.kdim + k] * dec.scale;
            scaled_sum[r] += asc;
            const av: V32f = @splat(asc);
            acc[r] = @mulAdd(V32f, av, dec.values, acc[r]);
        }
    }
    inline for (0..rows) |r| {
        const correction: V32f = @splat(quantKnOffset(dtype) * scaled_sum[r]);
        ctx.out[(row0 + r) * ctx.n + c0 ..][0..32].* = acc[r] - correction;
    }
}

/// Four adjacent 32-column blocks for the dominant streaming GEMV case
/// (M=1). The four independent accumulator chains hide dequantization and FMA
/// latency, and the four blocks are contiguous within every compressed row.
fn quantKnGemv4(comptime dtype: dt.DType, ctx: *const QuantKnCtx, block0: usize) void {
    const V32f = @Vector(32, f32);
    const info = comptime dtype.blockInfo().?;
    const row_stride = (ctx.n / 32) * info.bytes;
    var acc: [4]V32f = undefined;
    var scaled_sum: [4]f32 = .{ 0, 0, 0, 0 };
    inline for (0..4) |b| acc[b] = @splat(0);
    for (0..ctx.kdim) |k| {
        const row = ctx.w.bytes[k * row_stride ..];
        const x = ctx.a[k];
        inline for (0..4) |b| {
            const block = block0 + b;
            const src = row[block * info.bytes ..][0..info.bytes];
            const dec = decodeQuantKnBlockVec(dtype, src);
            const asc = x * dec.scale;
            scaled_sum[b] += asc;
            const av: V32f = @splat(asc);
            acc[b] = @mulAdd(V32f, av, dec.values, acc[b]);
        }
    }
    inline for (0..4) |b| {
        const correction: V32f = @splat(quantKnOffset(dtype) * scaled_sum[b]);
        ctx.out[(block0 + b) * 32 ..][0..32].* = acc[b] - correction;
    }
}

fn quantKnGemv1(comptime dtype: dt.DType, ctx: *const QuantKnCtx, block: usize) void {
    quantKnRowTile(1, dtype, ctx, 0, block);
}

/// One task covers up to four 32-column blocks. The M=1 fast path keeps four
/// independent accumulators; wider M uses row tiles per block to bound register
/// pressure.
fn quantKnBlock(comptime dtype: dt.DType, ctx: *QuantKnCtx, task: usize) void {
    const block0 = task * 4;
    if (ctx.m == 1) {
        if (block0 + 4 <= ctx.blocks) {
            quantKnGemv4(dtype, ctx, block0);
        } else {
            var block = block0;
            while (block < ctx.blocks) : (block += 1) quantKnGemv1(dtype, ctx, block);
        }
        return;
    }
    var block = block0;
    const end = @min(ctx.blocks, block0 + 4);
    while (block < end) : (block += 1) {
        var row: usize = 0;
        while (row + 4 <= ctx.m) : (row += 4) quantKnRowTile(4, dtype, ctx, row, block);
        const rem = ctx.m - row;
        if (rem >= 3) {
            quantKnRowTile(3, dtype, ctx, row, block);
            row += 3;
        }
        if (ctx.m - row >= 2) {
            quantKnRowTile(2, dtype, ctx, row, block);
            row += 2;
        }
        if (row < ctx.m) quantKnRowTile(1, dtype, ctx, row, block);
    }
}

fn quantKnBlockQ4(ctx: *QuantKnCtx, task: usize) void {
    quantKnBlock(.q4_0, ctx, task);
}

fn quantKnBlockQ8(ctx: *QuantKnCtx, task: usize) void {
    quantKnBlock(.q8_0, ctx, task);
}

/// Direct quantized A[M,K] x W[K,N] without materializing W. Quantized
/// zpack tensors are guaranteed rank-2 with N divisible by 32.
fn matmulQuantKN(a: []const f32, w: dt.TensorView, out: []f32, m: usize, kdim: usize, n: usize, threads: usize) void {
    const blocks = n / 32;
    var ctx = QuantKnCtx{ .a = a, .w = w, .out = out, .m = m, .kdim = kdim, .n = n, .blocks = blocks };
    const tasks = (blocks + 3) / 4;
    const work = @as(u128, m) * kdim * n;
    if (work < (1 << 20) or tasks == 1) {
        for (0..tasks) |b| {
            switch (w.dtype) {
                .q4_0 => quantKnBlockQ4(&ctx, b),
                .q8_0 => quantKnBlockQ8(&ctx, b),
                else => unreachable,
            }
        }
        return;
    }
    switch (w.dtype) {
        .q4_0 => pool.parRows(QuantKnCtx, &ctx, tasks, parThreads(threads), quantKnBlockQ4),
        .q8_0 => pool.parRows(QuantKnCtx, &ctx, tasks, parThreads(threads), quantKnBlockQ8),
        else => unreachable,
    }
}

/// Matrix-vector [K] x [K,N] -> [N], vectorized over the contiguous N axis.
/// Each k-sweep covers 64 output columns with 8 independent accumulator
/// chains, so each B cache line is used 8 times and FMA latency is hidden.
fn gemvNT(a: []const f32, b: []const f32, out: []f32, K: usize, N: usize, threads: usize) void {
    // Big GEMVs are memory-bound on one core; split the columns across workers.
    const nblk = (N + 63) / 64;
    if (K * N >= (1 << 20) and nblk > 1) {
        var ctx = GemvCtx{ .a = a, .b = b, .out = out, .K = K, .N = N };
        pool.parRows(GemvCtx, &ctx, nblk, parThreads(threads), gemvBlockFn);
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

fn matmul(s: *Session, node: onnx.Node, bnd: Session.BoundNode, a: Tensor, b: Tensor) LoadError!void {
    const alloc = s.runAlloc();
    if (a.kind != .f32 or b.kind != .f32) return error.UnsupportedFormat;
    const ar = a.shape.len;
    const br = b.shape.len;
    if (ar == 0 or br == 0) return error.DimensionMismatch;
    const av = a.kind.f32;
    const bv = b.kind.f32;
    const qweight: ?dt.TensorView = if (node.inputs.len >= 2 and bnd.ins.len >= 2) s.slotQuant(bnd.ins[1]) else null;
    // vector x vector
    if (ar == 1 and br == 1) {
        if (a.shape[0] != b.shape[0]) return error.DimensionMismatch;
        const out = try newF32(alloc, &.{});
        out.kind.f32[0] = dispatch.dotF32(av, bv);
        s.putAt(bnd.outs, 0, out);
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
        const packed_b: ?PackedWeight = blk: {
            if (qweight != null) break :blk null;
            if (node.inputs.len < 2 or node.inputs[1].len == 0) break :blk null;
            if (!s.slotIsInit(bnd.ins[1])) break :blk null;
            const key = PackKey{ .name = s.slotName(bnd.ins[1]), .k = K, .n = N, .batch = n_batch, .transposed = false };
            if (s.findPacked(key)) |pw| break :blk pw;
            if (n_batch * K * N >= 4096) break :blk try s.getOrPackPacked(key, bv);
            break :blk null;
        };
        for (0..n_batch) |ba| {
            if (qweight) |qw| {
                matmulQuantKN(av, qw, out.kind.f32[ba * N ..][0..N], 1, K, N, s.threads);
            } else if (packed_b) |pw| {
                packedGemv(av, pw.batchSlice(ba), out.kind.f32[ba * N ..][0..N], K, N, 1.0, s.threads);
            } else {
                gemvNT(av, bv[ba * K * N ..][0 .. K * N], out.kind.f32[ba * N ..][0..N], K, N, s.threads);
            }
        }
        s.putAt(bnd.outs, 0, out);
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
                out.kind.f32[ba * M + i] = dispatch.dotF32(av[(ba * M + i) * K ..][0..K], bv);
            }
        }
        s.putAt(bnd.outs, 0, out);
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
    const packed_b: ?PackedWeight = blk: {
        if (qweight != null) break :blk null;
        if (node.inputs.len < 2 or node.inputs[1].len == 0) break :blk null;
        if (!s.slotIsInit(bnd.ins[1])) break :blk null;
        // Number of KxN matrices in B as stored (batch may broadcast).
        const b_batch = prod(b.shape[0 .. br - 2]);
        const key = PackKey{ .name = s.slotName(bnd.ins[1]), .k = K, .n = N, .batch = b_batch, .transposed = false };
        if (s.findPacked(key)) |pw| break :blk pw;
        if (b_batch * K * N >= 4096) break :blk try s.getOrPackPacked(key, bv);
        break :blk null;
    };
    var ao: usize = 0;
    var bo: usize = 0;
    var oo: usize = 0;
    for (0..n_batch) |_| {
        if (qweight) |qw| {
            matmulQuantKN(av[ao..][0 .. M * K], qw, out.kind.f32[oo..][0 .. M * N], M, K, N, s.threads);
        } else if (packed_b) |pw| {
            const b_idx = if (K * N == 0) 0 else bo / (K * N);
            const pdata = pw.batchSlice(b_idx);
            if (M == 1) {
                packedGemv(av[ao..][0..K], pdata, out.kind.f32[oo..][0..N], K, N, 1.0, s.threads);
            } else {
                packedGemm(av[ao..][0 .. M * K], pdata, out.kind.f32[oo..][0 .. M * N], M, K, N, 1.0, s.threads);
            }
        } else if (M == 1) {
            gemvNT(av[ao..][0..K], bv[bo..][0 .. K * N], out.kind.f32[oo..][0..N], K, N, s.threads);
        } else {
            gemmNTPar(av[ao..][0 .. M * K], bv[bo..][0 .. K * N], out.kind.f32[oo..][0 .. M * N], M, K, N, s.threads);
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
    s.putAt(bnd.outs, 0, out);
}

fn sliceOp(s: *Session, node: onnx.Node, bnd: Session.BoundNode) LoadError!void {
    const alloc = s.runAlloc();
    const a = try s.inAt(bnd.ins, 0);
    const rank = a.shape.len;
    var starts_v: []const i64 = undefined;
    var ends_v: []const i64 = undefined;
    var axes_v: []const i64 = undefined;
    var steps_v: []const i64 = undefined;
    var tmp_axes: [16]i64 = undefined;
    var tmp_steps: [16]i64 = undefined;
    if (node.inputs.len > 1 and node.inputs[1].len > 0) {
        starts_v = (try s.inAt(bnd.ins, 1)).kind.i64;
        ends_v = (try s.inAt(bnd.ins, 2)).kind.i64;
        if (node.inputs.len > 3 and node.inputs[3].len > 0) {
            axes_v = (try s.inAt(bnd.ins, 3)).kind.i64;
        } else {
            for (0..starts_v.len) |i| tmp_axes[i] = @intCast(i);
            axes_v = tmp_axes[0..starts_v.len];
        }
        if (node.inputs.len > 4 and node.inputs[4].len > 0) {
            steps_v = (try s.inAt(bnd.ins, 4)).kind.i64;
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
    // Single-axis step-1 slice: contiguous segment copies per outer index.
    if (axes_v.len == 1) {
        const ax0 = axes_v[0];
        const axu: usize = if (ax0 < 0) @intCast(@as(i64, @intCast(rank)) + ax0) else @intCast(ax0);
        if (step_i[axu] == 1) {
            const outer = prod(a.shape[0..axu]);
            const inner = prod(a.shape[axu + 1 ..]);
            const seg_in = inner;
            const seg_out = out_shape[axu] * inner;
            for (0..outer) |o| {
                const soff = o * a.shape[axu] * seg_in + @as(usize, @intCast(start_i[axu])) * seg_in;
                const doff = o * seg_out;
                switch (a.kind) {
                    .f32 => |v| @memcpy(out.kind.f32[doff..][0..seg_out], v[soff..][0..seg_out]),
                    .i64 => |v| @memcpy(out.kind.i64[doff..][0..seg_out], v[soff..][0..seg_out]),
                }
            }
            s.putAt(bnd.outs, 0, out);
            return;
        }
    }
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
    s.putAt(bnd.outs, 0, out);
}

/// Depthwise conv (one output channel per input channel), stride 1 in
/// both spatial dims. One task = one (batch, channel, out-row): the row
/// is seeded with bias, then each tap adds a scaled shifted input row
/// with a vector loop over the contiguous width.
const DepthwiseCtx = struct {
    xv: []const f32,
    wv: []const f32,
    ov: []f32,
    bias: ?[]const f32,
    channels: usize,
    in_h: usize,
    in_w: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    ph: usize,
    pw: usize,
};

fn depthwiseRow(ctx: *DepthwiseCtx, task: usize) void {
    const V = @Vector(8, f32);
    const ti = task % ctx.oh;
    const tmp = task / ctx.oh;
    const c = tmp % ctx.channels;
    const bn = tmp / ctx.channels;
    const out_row = ctx.ov[((bn * ctx.channels + c) * ctx.oh + ti) * ctx.ow ..][0..ctx.ow];
    @memset(out_row, if (ctx.bias) |bv| bv[c] else 0);
    const wk = ctx.wv[c * ctx.kh * ctx.kw ..][0..ctx.kh * ctx.kw];
    const xchan = ctx.xv[(bn * ctx.channels + c) * ctx.in_h * ctx.in_w ..];
    for (0..ctx.kh) |kti| {
        const src_h = @as(i64, @intCast(ti + kti)) - @as(i64, @intCast(ctx.ph));
        if (src_h < 0 or src_h >= @as(i64, @intCast(ctx.in_h))) continue;
        const xrow = xchan[@as(usize, @intCast(src_h)) * ctx.in_w ..];
        for (0..ctx.kw) |kfi| {
            const wscalar: V = @splat(wk[kti * ctx.kw + kfi]);
            const off = @as(i64, @intCast(kfi)) - @as(i64, @intCast(ctx.pw));
            const fi_lo: usize = if (off < 0) @intCast(@min(@as(i64, @intCast(ctx.ow)), -off)) else 0;
            const fi_hi: usize = blk: {
                const lim = @as(i64, @intCast(ctx.in_w)) - off;
                break :blk @intCast(@min(@as(i64, @intCast(ctx.ow)), @max(0, lim)));
            };
            if (fi_lo >= fi_hi) continue;
            var fi = fi_lo;
            // fi + off >= 0 by fi_lo; compute the x offset once via a
            // signed-to-unsigned shift of the row pointer arithmetic.
            const xoff: usize = @intCast(@as(i64, @intCast(fi)) + off);
            while (fi + 8 <= fi_hi) : (fi += 8) {
                const xv8: V = xrow[fi + xoff - fi_lo ..][0..8].*;
                const ov8: V = out_row[fi..][0..8].*;
                out_row[fi..][0..8].* = @mulAdd(V, wscalar, xv8, ov8);
            }
            while (fi < fi_hi) : (fi += 1) {
                out_row[fi] += wk[kti * ctx.kw + kfi] * xrow[xoff + (fi - fi_lo)];
            }
        }
    }
}

fn depthwiseConvFast(xv: []const f32, wv: []const f32, ov: []f32, bias: ?[]const f32, n_batch: usize, channels: usize, in_h: usize, in_w: usize, oh: usize, ow: usize, kh: usize, kw: usize, ph: usize, pw: usize, threads: usize) void {
    var ctx = DepthwiseCtx{ .xv = xv, .wv = wv, .ov = ov, .bias = bias, .channels = channels, .in_h = in_h, .in_w = in_w, .oh = oh, .ow = ow, .kh = kh, .kw = kw, .ph = ph, .pw = pw };
    const rows = n_batch * channels * oh;
    const work = @as(u128, rows) * ow * kh * kw;
    if (work < (1 << 18) or rows < 2) {
        for (0..rows) |r| depthwiseRow(&ctx, r);
        return;
    }
    pool.parRows(DepthwiseCtx, &ctx, rows, parThreads(threads), depthwiseRow);
}

fn convOp(s: *Session, node: onnx.Node, bnd: Session.BoundNode) LoadError!void {
    const alloc = s.runAlloc();
    const x = try s.inAt(bnd.ins, 0);
    const w = try s.inAt(bnd.ins, 1);
    const has_bias = node.inputs.len > 2 and node.inputs[2].len > 0;
    const bias: ?Tensor = if (has_bias) try s.inAt(bnd.ins, 2) else null;
    if (x.kind != .f32) return error.UnsupportedFormat;
    const rank = x.shape.len;
    if (w.shape.len != rank) return error.DimensionMismatch;
    const group = attrInt(node, "group", 1);
    if (rank < 3 or rank > 6) return error.UnsupportedFormat;
    const strides = attrInts(node, "strides");
    const pads = attrInts(node, "pads");
    const kernel = attrInts(node, "kernel_shape") orelse return error.InvalidHeader;
    const spatial = rank - 2;
    if (kernel.len < spatial) return error.DimensionMismatch;
    if (strides) |ss| if (ss.len < spatial) return error.DimensionMismatch;
    if (pads) |pp| if (pp.len < spatial) return error.DimensionMismatch;
    const n_batch = x.shape[0];
    const c_in = x.shape[1];
    const c_out = w.shape[0];
    if (group < 1 or c_in % @as(usize, @intCast(group)) != 0) return error.DimensionMismatch;
    if (w.shape[1] != c_in / @as(usize, @intCast(group))) return error.DimensionMismatch;
    if (w.kind != .f32) return error.UnsupportedFormat;
    var out_shape: [6]usize = undefined;
    out_shape[0] = n_batch;
    out_shape[1] = c_out;
    for (0..rank - 2) |i| {
        const in_d = x.shape[2 + i];
        if (kernel[i] < 1) return error.DimensionMismatch;
        const kd: usize = @intCast(kernel[i]);
        const sd: usize = if (strides) |ss| @intCast(ss[i]) else 1;
        if (sd == 0) return error.DimensionMismatch;
        const pd: usize = if (pads) |pp| @intCast(pp[i]) else 0;
        if (in_d + 2 * pd < kd) return error.DimensionMismatch;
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
            const packed_w: ?PackedWeight = blk: {
                if (node.inputs.len < 2 or node.inputs[1].len == 0) break :blk null;
                if (!s.slotIsInit(bnd.ins[1])) break :blk null;
                const key = PackKey{ .name = s.slotName(bnd.ins[1]), .k = c_in, .n = c_out, .batch = 1, .transposed = true };
                if (s.findPacked(key)) |pw| break :blk pw;
                if (c_in * c_out >= 4096) break :blk try s.getOrPackPacked(key, wv);
                break :blk null;
            };
            if (packed_w) |pw| {
                const bias_slice: ?[]const f32 = if (bias) |bb| bb.kind.f32 else null;
                packedConv1x1(xv, pw.batchSlice(0), ov, c_in, c_out, out_spatial, bias_slice, s.threads);
            } else {
                gemmNTPar(wv, xv, ov, c_out, c_in, out_spatial, s.threads);
                if (bias) |bb| {
                    for (0..c_out) |co| {
                        const bv = bb.kind.f32[co];
                        for (ov[co * out_spatial ..][0..out_spatial]) |*v| v.* += bv;
                    }
                }
            }
            s.putAt(bnd.outs, 0, out);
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

    // Group-1 conv with an initializer weight: im2col + the packed
    // pointwise kernel (W treated as [c_out, c_in*kernel] and packed
    // transposed over c_out). Covers the big subsample convs; the
    // packed copy is built once and reused every chunk.
    if (group == 1 and n_batch == 1 and s.slotIsInit(bnd.ins[1])) {
        const k_eff = c_in * kernel_numel;
        const work = @as(u128, c_out) * out_spatial * k_eff;
        if (work >= (1 << 20)) {
            const key = PackKey{ .name = s.slotName(bnd.ins[1]), .k = k_eff, .n = c_out, .batch = 1, .transposed = true };
            const pwgt = try s.getOrPackPacked(key, wv);
            const cols = try alloc.alloc(f32, k_eff * out_spatial);
            defer alloc.free(cols);
            for (0..c_in) |ci| {
                for (0..kh) |kti| {
                    for (0..kw) |kfi| {
                        const r = (ci * kh + kti) * kw + kfi;
                        const crow = cols[r * out_spatial ..][0..out_spatial];
                        for (0..oh) |ti| {
                            const src_h = @as(i64, @intCast(ti * sh + kti)) - @as(i64, @intCast(ph));
                            const orow = crow[ti * ow ..][0..ow];
                            if (src_h < 0 or src_h >= @as(i64, @intCast(in_h))) {
                                @memset(orow, 0);
                                continue;
                            }
                            const xrow = xv[((ci * in_h) + @as(usize, @intCast(src_h))) * in_w ..];
                            for (0..ow) |fi| {
                                const src_w = @as(i64, @intCast(fi * sw + kfi)) - @as(i64, @intCast(pw));
                                orow[fi] = if (src_w < 0 or src_w >= @as(i64, @intCast(in_w))) 0 else xrow[@intCast(src_w)];
                            }
                        }
                    }
                }
            }
            const bias_slice: ?[]const f32 = if (bias) |bb| bb.kind.f32 else null;
            packedConv1x1(cols, pwgt.batchSlice(0), ov, k_eff, c_out, out_spatial, bias_slice, s.threads);
            s.putAt(bnd.outs, 0, out);
            return;
        }
    }
    // Depthwise conv (group == cin == cout), unit strides: vectorized
    // shifted-row accumulation, parallel over (batch, channel, row).
    if (group_in == 1 and group_out == 1 and sw == 1 and sh == 1 and w.kind == .f32) {
        const bias_slice: ?[]const f32 = if (bias) |bb| bb.kind.f32 else null;
        depthwiseConvFast(xv, wv, ov, bias_slice, n_batch, c_in, in_h, in_w, oh, ow, kh, kw, ph, pw, s.threads);
        s.putAt(bnd.outs, 0, out);
        return;
    }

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
    s.putAt(bnd.outs, 0, out);
}

test "packed gemm/gemv/conv match scalar reference on odd shapes" {
    const a_alloc = std.testing.allocator;
    const shapes = [_][3]usize{ .{ 1, 1, 1 }, .{ 3, 5, 7 }, .{ 5, 13, 33 }, .{ 4, 17, 32 }, .{ 7, 9, 65 }, .{ 2, 31, 16 } };
    for (shapes) |sh| {
        const m, const k, const n = sh;
        const av = try a_alloc.alloc(f32, m * k);
        defer a_alloc.free(av);
        for (av, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.37);
        const bv = try a_alloc.alloc(f32, k * n);
        defer a_alloc.free(bv);
        for (bv, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.19) * 0.7;

        const pw = try packNativeWeight(a_alloc, bv, k, n, 1);
        defer a_alloc.free(pw.data);
        const got = try a_alloc.alloc(f32, m * n);
        defer a_alloc.free(got);
        const pdata = pw.batchSlice(0);
        packedGemmSerial(av, pdata, got, m, k, n, 1.3);
        packedGemm(av, pdata, got, m, k, n, 1.3, 0);
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| acc += av[i * k + kk] * bv[kk * n + j];
                try std.testing.expectApproxEqAbs(1.3 * acc, got[i * n + j], 1e-4);
            }
        }
        if (m == 1) {
            packedGemvSerial(av, pdata, got, k, n, 0.7);
            packedGemv(av, pdata, got, k, n, 0.7, 0);
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| acc += av[kk] * bv[kk * n + j];
                try std.testing.expectApproxEqAbs(0.7 * acc, got[j], 1e-4);
            }
        }
        // Transposed pack: E[k][j] = bvT[j][k] must reproduce the same GEMM
        // when fed bvT = B^T stored [N,K].
        const bt = try a_alloc.alloc(f32, k * n);
        defer a_alloc.free(bt);
        for (0..n) |j| for (0..k) |kk| {
            bt[j * k + kk] = bv[kk * n + j];
        };
        const pwt = try packTransposedWeight(a_alloc, bt, k, n, 1);
        defer a_alloc.free(pwt.data);
        packedGemm(av, pwt.batchSlice(0), got, m, k, n, 1.0, 0);
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| acc += av[i * k + kk] * bv[kk * n + j];
                try std.testing.expectApproxEqAbs(acc, got[i * n + j], 1e-4);
            }
        }
        // Batched native pack (batch=2) second slab.
        const bv2 = try a_alloc.alloc(f32, 2 * k * n);
        defer a_alloc.free(bv2);
        @memcpy(bv2[0 .. k * n], bv);
        for (bv2[k * n ..], 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.11);
        const pw2 = try packNativeWeight(a_alloc, bv2, k, n, 2);
        defer a_alloc.free(pw2.data);
        packedGemm(av, pw2.batchSlice(1), got, m, k, n, 1.0, 0);
        for (0..m) |i| {
            for (0..n) |j| {
                var acc: f32 = 0;
                for (0..k) |kk| acc += av[i * k + kk] * bv2[k * n + kk * n + j];
                try std.testing.expectApproxEqAbs(acc, got[i * n + j], 1e-4);
            }
        }
    }
    // Packed 1x1 conv vs direct loops, odd co/spatial.
    {
        const cin: usize = 11;
        const co: usize = 37;
        const spatial: usize = 19;
        const xv = try a_alloc.alloc(f32, cin * spatial);
        defer a_alloc.free(xv);
        for (xv, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.23);
        const wv = try a_alloc.alloc(f32, co * cin);
        defer a_alloc.free(wv);
        for (wv, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.31) * 0.5;
        const bias = try a_alloc.alloc(f32, co);
        defer a_alloc.free(bias);
        for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 7)) * 0.05 - 0.1;
        const pw = try packTransposedWeight(a_alloc, wv, cin, co, 1);
        defer a_alloc.free(pw.data);
        const got = try a_alloc.alloc(f32, co * spatial);
        defer a_alloc.free(got);
        packedConv1x1(xv, pw.batchSlice(0), got, cin, co, spatial, bias, 0);
        for (0..co) |c| {
            for (0..spatial) |s| {
                var acc: f32 = bias[c];
                for (0..cin) |kk| acc += wv[c * cin + kk] * xv[kk * spatial + s];
                try std.testing.expectApproxEqAbs(acc, got[c * spatial + s], 1e-4);
            }
        }
        packedConv1x1(xv, pw.batchSlice(0), got, cin, co, spatial, null, 0);
        for (0..co) |c| {
            for (0..spatial) |s| {
                var acc: f32 = 0;
                for (0..cin) |kk| acc += wv[c * cin + kk] * xv[kk * spatial + s];
                try std.testing.expectApproxEqAbs(acc, got[c * spatial + s], 1e-4);
            }
        }
    }
}

test "depthwise conv fast path matches scalar reference" {
    const a_alloc = std.testing.allocator;
    const cfgs = [_][8]usize{
        .{ 2, 3, 5, 9, 2, 4, 1, 2 }, // batch,ch,oh,ow,kh,kw,ph,pw (oh/in_h derived below)
        .{ 1, 5, 1, 17, 1, 8, 0, 3 },
        .{ 3, 4, 7, 6, 3, 1, 2, 0 },
    };
    for (cfgs) |cfg| {
        const n_batch, const ch, const oh, const ow, const kh, const kw, const ph, const pw = cfg;
        const in_h = oh + ph * 2 - kh + 1;
        const in_w = ow + pw * 2 - kw + 1;
        if (in_h == 0 or in_w == 0) continue;
        const xv = try a_alloc.alloc(f32, n_batch * ch * in_h * in_w);
        defer a_alloc.free(xv);
        for (xv, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.41);
        const wv = try a_alloc.alloc(f32, ch * kh * kw);
        defer a_alloc.free(wv);
        for (wv, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.17);
        const bias = try a_alloc.alloc(f32, ch);
        defer a_alloc.free(bias);
        for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 5)) * 0.1;
        const got = try a_alloc.alloc(f32, n_batch * ch * oh * ow);
        defer a_alloc.free(got);
        depthwiseConvFast(xv, wv, got, bias, n_batch, ch, in_h, in_w, oh, ow, kh, kw, ph, pw, 0);
        for (0..n_batch) |bn| {
            for (0..ch) |c| {
                for (0..oh) |ti| {
                    for (0..ow) |fi| {
                        var acc: f32 = bias[c];
                        for (0..kh) |kti| {
                            const sh_ = @as(i64, @intCast(ti + kti)) - @as(i64, @intCast(ph));
                            if (sh_ < 0 or sh_ >= @as(i64, @intCast(in_h))) continue;
                            for (0..kw) |kfi| {
                                const sw_ = @as(i64, @intCast(fi + kfi)) - @as(i64, @intCast(pw));
                                if (sw_ < 0 or sw_ >= @as(i64, @intCast(in_w))) continue;
                                acc += xv[((bn * ch + c) * in_h + @as(usize, @intCast(sh_))) * in_w + @as(usize, @intCast(sw_))] * wv[(c * kh + kti) * kw + kfi];
                            }
                        }
                        try std.testing.expectApproxEqAbs(acc, got[((bn * ch + c) * oh + ti) * ow + fi], 1e-4);
                    }
                }
            }
        }
    }
}

test "vector unary and binary fast paths match scalar references" {
    const a_alloc = std.testing.allocator;
    const data = try a_alloc.alloc(f32, 103);
    defer a_alloc.free(data);
    for (data, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(idx)) - 50)) * 0.13;
    const got = try a_alloc.alloc(f32, 103);
    defer a_alloc.free(got);
    const unary_ops = [_]OpKind{ .neg, .abs, .exp, .log, .sigmoid, .tanh, .relu, .sqrt };
    for (unary_ops) |op| {
        unaryF32(op, data, got);
        for (data, 0..) |x, i| {
            var xx = x;
            if (op == .log or op == .sqrt) xx = @abs(x) + 0.25;
            const expect = scalarUnaryF(op, xx);
            const gv = if (op == .log or op == .sqrt) blk: {
                const d2 = try a_alloc.alloc(f32, 103);
                defer a_alloc.free(d2);
                for (data, 0..) |y, j| d2[j] = @abs(y) + 0.25;
                unaryF32(op, d2, got);
                break :blk got[i];
            } else got[i];
            try std.testing.expectApproxEqAbs(expect, gv, 1e-4);
        }
    }
    // Binary equal-shape + trailing broadcast vs scalar.
    const bdata = try a_alloc.alloc(f32, 103);
    defer a_alloc.free(bdata);
    for (bdata, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(idx % 13)) - 6)) * 0.07 + 0.11;
    const ta = try a_alloc.alloc(usize, 0);
    _ = ta;
    const a_t = Tensor{ .shape = try a_alloc.dupe(usize, &.{103}), .kind = .{ .f32 = data } };
    defer a_alloc.free(a_t.shape);
    const b_t = Tensor{ .shape = try a_alloc.dupe(usize, &.{103}), .kind = .{ .f32 = bdata } };
    defer a_alloc.free(b_t.shape);
    const bin_ops = [_]BinOp{ .add, .sub, .mul, .div, .max };
    for (bin_ops) |op| {
        const out_t = try binaryF32(a_alloc, a_t, b_t, op, 0);
        defer {
            a_alloc.free(out_t.shape);
            a_alloc.free(out_t.kind.f32);
        }
        for (data, bdata, 0..) |x, y, i| {
            try std.testing.expectApproxEqAbs(applyBinF(op, x, y), out_t.kind.f32[i], 1e-5);
        }
    }
    // exp accuracy spot checks incl. large magnitudes.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), expVec8Local(@as(@Vector(8, f32), @splat(0)))[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 22026.4659), expVec8Local(@as(@Vector(8, f32), @splat(10)))[0], 1.0);
}

test "transpose fast paths match scalar reference" {
    const a_alloc = std.testing.allocator;
    // [2,3,5,4] perm [0,2,1,3]
    {
        const shape = [_]usize{ 2, 3, 5, 4 };
        const src = try a_alloc.alloc(f32, 120);
        defer a_alloc.free(src);
        for (src, 0..) |*v, idx| v.* = @floatFromInt(@as(i64, @intCast(idx)) - 60);
        const dst = try a_alloc.alloc(f32, 120);
        defer a_alloc.free(dst);
        try std.testing.expect(transposeFast(f32, src, dst, &shape, &.{ 0, 2, 1, 3 }));
        for (0..2) |b| for (0..3) |t| for (0..5) |h| for (0..4) |d| {
            try std.testing.expectEqual(src[((b * 3 + t) * 5 + h) * 4 + d], dst[((b * 5 + h) * 3 + t) * 4 + d]);
        };
    }
    // [5,7] perm [1,0]
    {
        const shape = [_]usize{ 5, 7 };
        const src = try a_alloc.alloc(i64, 35);
        defer a_alloc.free(src);
        for (src, 0..) |*v, idx| v.* = @intCast(idx);
        const dst = try a_alloc.alloc(i64, 35);
        defer a_alloc.free(dst);
        try std.testing.expect(transposeFast(i64, src, dst, &shape, &.{ 1, 0 }));
        for (0..7) |j| for (0..5) |i| {
            try std.testing.expectEqual(src[i * 7 + j], dst[j * 5 + i]);
        };
    }
    // [2,3,5] perm [0,2,1] and identity
    {
        const shape = [_]usize{ 2, 3, 5 };
        const src = try a_alloc.alloc(f32, 30);
        defer a_alloc.free(src);
        for (src, 0..) |*v, idx| v.* = @floatFromInt(@as(i64, @intCast(idx)) - 15);
        const dst = try a_alloc.alloc(f32, 30);
        defer a_alloc.free(dst);
        try std.testing.expect(transposeFast(f32, src, dst, &shape, &.{ 0, 2, 1 }));
        for (0..2) |b| for (0..3) |i| for (0..5) |j| {
            try std.testing.expectEqual(src[(b * 3 + i) * 5 + j], dst[(b * 5 + j) * 3 + i]);
        };
        try std.testing.expect(transposeFast(f32, src, dst, &shape, &.{ 0, 1, 2 }));
        try std.testing.expectEqualSlices(f32, src, dst);
        try std.testing.expect(!transposeFast(f32, src, dst, &shape, &.{ 2, 0, 1 }));
    }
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

test "onnx interpreter resolves an external quantized initializer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const attrs = std.StringHashMap(onnx.Attr).init(a);
    const nodes = [_]onnx.Node{
        .{ .op = "MatMul", .name = "mm", .inputs = &.{ "x", "w" }, .outputs = &.{"y"}, .attrs = attrs },
    };
    // The slimmed ONNX initializer has shape/type metadata but no payload.
    const inits = [_]onnx.TensorProto{
        .{ .name = "w", .dims = &.{ 32, 32 }, .dtype = 1, .raw = null, .floats = null, .int64s = null, .int32s = null },
    };
    const outs = [_]onnx.ValueInfo{.{ .name = "y" }};
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = @constCast(&inits), .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };

    // q8_0 rows: 32 rows x one 34-byte block. scale=1/127 and q=127
    // dequantizes to approximately 1.0 for every weight.
    const qbytes = try a.alloc(u8, 32 * 34);
    for (0..32) |row| {
        const block = qbytes[row * 34 ..][0..34];
        std.mem.writeInt(u16, block[0..2], dt.f32ToF16(1.0 / 127.0), .little);
        @memset(block[2..], @bitCast(@as(i8, 127)));
    }
    var table = st.TensorTable.init(a);
    const key = try a.dupe(u8, "xasr/encoder/w");
    try table.put(key, .{ .bytes = qbytes, .dtype = .q8_0, .shape = .{ 32, 32, 0, 0 }, .ndim = 2 });

    var sess = try Session.init(a, graph);
    sess.setExternalInits(table, "xasr/encoder/");
    var xdata: [32]f32 = @splat(0);
    xdata[0] = 1;
    xdata[1] = 2;
    try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{ 1, 32 }), .kind = .{ .f32 = xdata[0..] } });
    try sess.run();
    const y = sess.get("y").?;
    try std.testing.expectEqual(@as(usize, 32), y.numel());
    for (y.kind.f32) |v| try std.testing.expectApproxEqAbs(@as(f32, 3), v, 1e-3);
}


test "direct q4 matmul matches scalar dequantized reference" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = 5;
    const kdim = 256;
    const n = 1024;
    const qbytes = try a.alloc(u8, kdim * (n / 32) * 18);
    var seed: u32 = 0x12345678;
    var pos: usize = 0;
    while (pos < qbytes.len) : (pos += 18) {
        seed = seed *% 1664525 +% 1013904223;
        const scale = @as(f32, @floatFromInt((seed >> 8) % 37 + 3)) / 512.0;
        std.mem.writeInt(u16, qbytes[pos..][0..2], dt.f32ToF16(scale), .little);
        for (pos + 2..pos + 18) |i| {
            seed = seed *% 1664525 +% 1013904223;
            qbytes[i] = @truncate(seed >> 16);
        }
    }
    const w: dt.TensorView = .{ .bytes = qbytes, .dtype = .q4_0, .shape = .{ kdim, n, 0, 0 }, .ndim = 2 };
    const x = try a.alloc(f32, m * kdim);
    for (x, 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt((i * 19 + 7) % 41)) / 32.0 - 0.625;
    }
    const out = try a.alloc(f32, m * n);
    matmulQuantKN(x, w, out, m, kdim, n, 4);

    for (0..m) |row| {
        for (0..n) |col| {
            var expect: f32 = 0;
            const block_in_row = col / 32;
            const lane = col % 32;
            for (0..kdim) |k| {
                const block = qbytes[(k * (n / 32) + block_in_row) * 18 ..][0..18];
                const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
                const byte = block[2 + lane % 16];
                const unsigned: i32 = if (lane < 16) byte & 0x0f else byte >> 4;
                const weight = @as(f32, @floatFromInt(unsigned - 8)) * scale;
                expect += x[row * kdim + k] * weight;
            }
            try std.testing.expectApproxEqAbs(expect, out[row * n + col], 1e-3);
        }
    }
}

test "direct q8 matmul matches scalar dequantized reference" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kdim = 256;
    const n = 1024;
    const qbytes = try a.alloc(u8, kdim * (n / 32) * 34);
    var seed: u32 = 0x87654321;
    var pos: usize = 0;
    while (pos < qbytes.len) : (pos += 34) {
        seed = seed *% 1664525 +% 1013904223;
        const scale = @as(f32, @floatFromInt((seed >> 8) % 31 + 2)) / 1024.0;
        std.mem.writeInt(u16, qbytes[pos..][0..2], dt.f32ToF16(scale), .little);
        for (pos + 2..pos + 34) |i| {
            seed = seed *% 1664525 +% 1013904223;
            qbytes[i] = @truncate(seed >> 16);
        }
    }
    const w: dt.TensorView = .{ .bytes = qbytes, .dtype = .q8_0, .shape = .{ kdim, n, 0, 0 }, .ndim = 2 };
    const x = try a.alloc(f32, kdim);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 13 + 5) % 37)) / 29.0 - 0.6;
    const out = try a.alloc(f32, n);
    matmulQuantKN(x, w, out, 1, kdim, n, 4);

    for (0..n) |col| {
        var expect: f32 = 0;
        const block_in_row = col / 32;
        const lane = col % 32;
        for (0..kdim) |k| {
            const block = qbytes[(k * (n / 32) + block_in_row) * 34 ..][0..34];
            const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))));
            const q: i8 = @bitCast(block[2 + lane]);
            expect += x[k] * (@as(f32, @floatFromInt(q)) * scale);
        }
        try std.testing.expectApproxEqAbs(expect, out[col], 1e-3);
    }
}

test "onnx direct q4 matmul covers row tiles and parallel blocks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const attrs = std.StringHashMap(onnx.Attr).init(a);
    const nodes = [_]onnx.Node{
        .{ .op = "MatMul", .name = "mm", .inputs = &.{ "x", "w" }, .outputs = &.{"y"}, .attrs = attrs },
    };
    const inits = [_]onnx.TensorProto{
        .{ .name = "w", .dims = &.{ 256, 1024 }, .dtype = 1, .raw = null, .floats = null, .int64s = null, .int32s = null },
    };
    const outs = [_]onnx.ValueInfo{.{ .name = "y" }};
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = @constCast(&inits), .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };

    // Every q4 value is exactly 1: scale=0.25 and signed nibble q=4.
    const kdim = 256;
    const n = 1024;
    const qbytes = try a.alloc(u8, kdim * (n / 32) * 18);
    var posn: usize = 0;
    while (posn < qbytes.len) : (posn += 18) {
        std.mem.writeInt(u16, qbytes[posn..][0..2], dt.f32ToF16(0.25), .little);
        @memset(qbytes[posn + 2 .. posn + 18], 0xcc);
    }
    var table = st.TensorTable.init(a);
    const key = try a.dupe(u8, "xasr/encoder/w");
    try table.put(key, .{ .bytes = qbytes, .dtype = .q4_0, .shape = .{ kdim, n, 0, 0 }, .ndim = 2 });

    var sess = try Session.init(a, graph);
    sess.setExternalInits(table, "xasr/encoder/");
    const xdata = try a.alloc(f32, 5 * kdim);
    var expected: [5]f32 = .{ 0, 0, 0, 0, 0 };
    for (0..5) |row| {
        for (0..kdim) |col| {
            const v = @as(f32, @floatFromInt((row * 17 + col * 3) % 29)) / 16 - 0.8;
            xdata[row * kdim + col] = v;
            expected[row] += v;
        }
    }
    try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{ 5, kdim }), .kind = .{ .f32 = xdata } });
    try sess.run();
    const y = sess.get("y").?;
    try std.testing.expectEqual(@as(usize, 5 * n), y.numel());
    for (0..5) |row| {
        for (0..n) |col| try std.testing.expectApproxEqAbs(expected[row], y.kind.f32[row * n + col], 1e-3);
    }
    // The direct path must not build an additional packed fp32 copy.
    try std.testing.expectEqual(@as(usize, 0), sess.packedRamBytes());
}

test "onnx quantized initializer falls back when used outside matmul" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const attrs = std.StringHashMap(onnx.Attr).init(a);
    const nodes = [_]onnx.Node{
        .{ .op = "MatMul", .name = "mm", .inputs = &.{ "x", "w" }, .outputs = &.{"y"}, .attrs = attrs },
        .{ .op = "Add", .name = "add", .inputs = &.{ "x", "w" }, .outputs = &.{"z"}, .attrs = attrs },
    };
    const inits = [_]onnx.TensorProto{
        .{ .name = "w", .dims = &.{ 32, 32 }, .dtype = 1, .raw = null, .floats = null, .int64s = null, .int32s = null },
    };
    const outs = [_]onnx.ValueInfo{ .{ .name = "y" }, .{ .name = "z" } };
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = @constCast(&inits), .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };

    const qbytes = try a.alloc(u8, 32 * 18);
    for (0..32) |row| {
        const block = qbytes[row * 18 ..][0..18];
        std.mem.writeInt(u16, block[0..2], dt.f32ToF16(0.25), .little);
        @memset(block[2..], 0xcc);
    }
    var table = st.TensorTable.init(a);
    const key = try a.dupe(u8, "xasr/encoder/w");
    try table.put(key, .{ .bytes = qbytes, .dtype = .q4_0, .shape = .{ 32, 32, 0, 0 }, .ndim = 2 });

    var sess = try Session.init(a, graph);
    sess.setExternalInits(table, "xasr/encoder/");
    const xdata = try a.alloc(f32, 32 * 32);
    @memset(xdata, 0.5);
    try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{ 32, 32 }), .kind = .{ .f32 = xdata } });
    try sess.run();
    // The Add consumer makes direct execution unsafe, so w is materialized as
    // a normal dense initializer and both consumers see the same values.
    for ((sess.get("y").?).kind.f32) |v| try std.testing.expectApproxEqAbs(@as(f32, 16), v, 1e-3);
    for ((sess.get("z").?).kind.f32) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.5), v, 1e-3);
}

test "onnx interpreter If branch, identity and capture lifetime" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const empty_attrs = std.StringHashMap(onnx.Attr).init(a);
    // then_branch: Identity xid -> tout
    const then_nodes = [_]onnx.Node{
        .{ .op = "Identity", .name = "id", .inputs = &.{"xid"}, .outputs = &.{"tout"}, .attrs = empty_attrs },
    };
    var then_parts = onnx.GraphParts{
        .nodes = @constCast(&then_nodes),
        .initializers = &.{},
        .inputs = &.{},
        .outputs = @constCast(&[_]onnx.ValueInfo{.{ .name = "tout" }}),
    };
    // else_branch: Constant(value_float=9) -> eout
    var const_attrs = std.StringHashMap(onnx.Attr).init(a);
    try const_attrs.put("value_float", .{ .f = 9.0 });
    const else_nodes = [_]onnx.Node{
        .{ .op = "Constant", .name = "c", .inputs = &.{}, .outputs = &.{"eout"}, .attrs = const_attrs },
    };
    var else_parts = onnx.GraphParts{
        .nodes = @constCast(&else_nodes),
        .initializers = &.{},
        .inputs = &.{},
        .outputs = @constCast(&[_]onnx.ValueInfo{.{ .name = "eout" }}),
    };
    _ = &then_parts;
    _ = &else_parts;
    var if_attrs = std.StringHashMap(onnx.Attr).init(a);
    try if_attrs.put("then_branch", .{ .g = &then_parts });
    try if_attrs.put("else_branch", .{ .g = &else_parts });
    const nodes = [_]onnx.Node{
        .{ .op = "Identity", .name = "id0", .inputs = &.{"x"}, .outputs = &.{"xid"}, .attrs = empty_attrs },
        .{ .op = "If", .name = "if0", .inputs = &.{"cond"}, .outputs = &.{"y"}, .attrs = if_attrs },
    };
    const outs = [_]onnx.ValueInfo{.{ .name = "y" }};
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = &.{}, .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };
    var sess = try Session.init(a, graph);
    defer sess.deinit();
    // cond=true: Identity branch over the captured outer tensor xid.
    {
        const xdata = try a.dupe(f32, &.{ 2, 3 });
        try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{2}), .kind = .{ .f32 = xdata }, .owned = false });
        const cdata = try a.dupe(i64, &.{1});
        try sess.setInput("cond", .{ .shape = try a.dupe(usize, &.{}), .kind = .{ .i64 = cdata }, .owned = false });
        try sess.run();
        const y = sess.get("y").?;
        try std.testing.expectEqualSlices(f32, &.{ 2, 3 }, y.kind.f32);
    }
    // cond=false: Constant branch.
    try sess.resetRun();
    {
        const xdata = try a.dupe(f32, &.{ 2, 3 });
        try sess.setInput("x", .{ .shape = try a.dupe(usize, &.{2}), .kind = .{ .f32 = xdata }, .owned = false });
        const cdata = try a.dupe(i64, &.{0});
        try sess.setInput("cond", .{ .shape = try a.dupe(usize, &.{}), .kind = .{ .i64 = cdata }, .owned = false });
        try sess.run();
        const y = sess.get("y").?;
        try std.testing.expectEqual(@as(usize, 1), y.numel());
        try std.testing.expectApproxEqAbs(@as(f32, 9), y.kind.f32[0], 1e-6);
    }
}

test "onnx interpreter mod less scatter_nd and unary trig/sign" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const empty_attrs = std.StringHashMap(onnx.Attr).init(a);
    var mod_attrs = std.StringHashMap(onnx.Attr).init(a);
    try mod_attrs.put("fmod", .{ .i = 1 });
    const nodes = [_]onnx.Node{
        .{ .op = "Mod", .name = "mod", .inputs = &.{ "mi", "mj" }, .outputs = &.{"mout"}, .attrs = mod_attrs },
        .{ .op = "Less", .name = "lt", .inputs = &.{ "lf", "lc" }, .outputs = &.{"lout"}, .attrs = empty_attrs },
        .{ .op = "ScatterND", .name = "sc", .inputs = &.{ "sdata", "sidx", "supd" }, .outputs = &.{"sout"}, .attrs = empty_attrs },
        .{ .op = "Sin", .name = "sin", .inputs = &.{"ux"}, .outputs = &.{"s1"}, .attrs = empty_attrs },
        .{ .op = "Cos", .name = "cos", .inputs = &.{"s1"}, .outputs = &.{"nout"}, .attrs = empty_attrs },
        .{ .op = "Atan", .name = "atan", .inputs = &.{"ux"}, .outputs = &.{"aout"}, .attrs = empty_attrs },
        .{ .op = "Sign", .name = "sign", .inputs = &.{"ux"}, .outputs = &.{"sgout"}, .attrs = empty_attrs },
    };
    const inits = [_]onnx.TensorProto{
        .{ .name = "lc", .dims = &.{1}, .dtype = 1, .floats = &.{3.0} },
        .{ .name = "sdata", .dims = &.{ 3, 2 }, .dtype = 1, .floats = &.{ 0, 0, 0, 0, 0, 0 } },
        .{ .name = "supd", .dims = &.{ 1, 2 }, .dtype = 1, .floats = &.{ 9, 8 } },
    };
    const outs = [_]onnx.ValueInfo{ .{ .name = "mout" }, .{ .name = "lout" }, .{ .name = "sout" }, .{ .name = "nout" }, .{ .name = "aout" }, .{ .name = "sgout" } };
    const graph = onnx.Graph{ .nodes = @constCast(&nodes), .initializers = @constCast(&inits), .inputs = &.{}, .outputs = @constCast(&outs), .metadata = &.{}, .arena = std.heap.ArenaAllocator.init(a) };
    var sess = try Session.init(a, graph);
    defer sess.deinit();
    try sess.setInput("mi", .{ .shape = try a.dupe(usize, &.{3}), .kind = .{ .i64 = try a.dupe(i64, &.{ -7, 7, 8 }) }, .owned = false });
    try sess.setInput("mj", .{ .shape = try a.dupe(usize, &.{1}), .kind = .{ .i64 = try a.dupe(i64, &.{3}) }, .owned = false });
    try sess.setInput("lf", .{ .shape = try a.dupe(usize, &.{3}), .kind = .{ .f32 = try a.dupe(f32, &.{ 1, 5, 3 }) }, .owned = false });
    try sess.setInput("sidx", .{ .shape = try a.dupe(usize, &.{ 1, 1 }), .kind = .{ .i64 = try a.dupe(i64, &.{1}) }, .owned = false });
    try sess.setInput("ux", .{ .shape = try a.dupe(usize, &.{3}), .kind = .{ .f32 = try a.dupe(f32, &.{ -2, 0, 0.5 }) }, .owned = false });
    try sess.run();
    // fmod=1: truncated remainder (sign of dividend).
    try std.testing.expectEqualSlices(i64, &.{ -1, 1, 2 }, sess.get("mout").?.kind.i64);
    try std.testing.expectEqualSlices(i64, &.{ 1, 0, 0 }, sess.get("lout").?.kind.i64);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 9, 8, 0, 0 }, sess.get("sout").?.kind.f32);
    const uxvals = [_]f32{ -2.0, 0.0, 0.5 };
    for (sess.get("nout").?.kind.f32, &uxvals) |got, x| {
        try std.testing.expectApproxEqAbs(@cos(@sin(x)), got, 1e-5);
    }
    for (sess.get("aout").?.kind.f32, &uxvals) |got, x| {
        try std.testing.expectApproxEqAbs(std.math.atan(x), got, 1e-5);
    }
    try std.testing.expectEqualSlices(f32, &.{ -1, 0, 1 }, sess.get("sgout").?.kind.f32);
}

/// Local ONNX fixtures for the optional parity tests. Missing files (e.g. on
/// CI) simply skip the test.
/// Test-only env lookup (page allocator, small leak is fine). Returns null on
/// freestanding targets where env access is not available; the parity tests
/// simply skip there.
fn testEnv(name: []const u8) ?[]const u8 {
    if (comptime @import("builtin").os.tag == .freestanding) return null;
    return std.testing.environ.getAlloc(std.heap.page_allocator, name) catch null;
}

fn onnxDir() ?[]const u8 {
    if (comptime @import("builtin").os.tag == .freestanding) return null;
    // Override with ZSTT_ONNX_DIR (dir holding encoder-160ms.onnx,
    // decoder-160ms.onnx, chunk_feats.raw/chunk_enc.raw probes);
    // fall back to the original macOS fixture location.
    if (testEnv("ZSTT_ONNX_DIR")) |dir| return dir;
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
