const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.QwenCfg;

fn reqSuffix(table: st.TensorTable, suffix: []const u8) LoadError!dt.TensorView {
    return table.getBySuffix(suffix) orelse return error.MissingTensor;
}
fn optSuffix(table: st.TensorTable, suffix: []const u8) ?dt.TensorView {
    return table.getBySuffix(suffix);
}
fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}
fn loadF32Suffix(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError![]f32 {
    const v = try reqSuffix(table, suffix);
    return v.materializeF32(alloc) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}
fn loadF32SuffixOpt(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError!?[]f32 {
    if (optSuffix(table, suffix)) |v| return try v.materializeF32(alloc);
    return null;
}

const AutLayer = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    q_w: dt.TensorView,
    q_b: ?[]const f32,
    k_w: dt.TensorView,
    k_b: ?[]const f32,
    v_w: dt.TensorView,
    v_b: ?[]const f32,
    o_w: dt.TensorView,
    o_b: ?[]const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: ?[]const f32,
    fc2_w: dt.TensorView,
    fc2_b: ?[]const f32,
};

const LlmLayer = struct {
    input_ln_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    q_norm_w: []const f32,
    k_norm_w: []const f32,
    post_ln_w: []const f32,
    gate_w: dt.TensorView,
    up_w: dt.TensorView,
    down_w: dt.TensorView,
};

pub const QwenModel = struct {
    cfg: Cfg,
    conv_w: [3][]const f32,
    conv_b: [3][]const f32,
    conv_in_channels: [3]usize,
    conv_out_channels: [3]usize,
    conv_out_w: dt.TensorView,
    enc_layers: []const AutLayer,
    ln_post_w: []const f32,
    ln_post_b: []const f32,
    proj1_w: dt.TensorView,
    proj1_b: ?[]const f32,
    proj2_w: dt.TensorView,
    proj2_b: ?[]const f32,
    llm_layers: []const LlmLayer,
    llm_final_w: []const f32,
    rope_cos: []const f32,
    rope_sin: []const f32,
    embed: dt.TensorView,
    lm_head: ?dt.TensorView,
    /// Set only by `loadLlmOnly` (Fun-ASR-Nano): run LLM GEMMs/GEMVs on
    /// the plain CPU block kernels instead of dispatch's packed-panel /
    /// GPU-upload paths, which measured slower for single-use weights at
    /// CLI sequence lengths. The Qwen3-ASR loader leaves this false and
    /// keeps the dispatched paths unchanged.
    cpu_block_gemm: bool = false,
};

fn tryConvNames(table: st.TensorTable, alloc: std.mem.Allocator, stage: usize) LoadError!struct { w: []const f32, b: []const f32 } {
    const cand_w = [_][]const u8{
        try fmtAlloc(alloc, ".conv2d{d}.weight", .{stage + 1}),
        try fmtAlloc(alloc, ".convs.{d}.weight", .{stage}),
        try fmtAlloc(alloc, ".conv.{d}.weight", .{stage}),
        try fmtAlloc(alloc, ".conv{d}.weight", .{stage + 1}),
    };
    const cand_b = [_][]const u8{
        try fmtAlloc(alloc, ".conv2d{d}.bias", .{stage + 1}),
        try fmtAlloc(alloc, ".convs.{d}.bias", .{stage}),
        try fmtAlloc(alloc, ".conv.{d}.bias", .{stage}),
        try fmtAlloc(alloc, ".conv{d}.bias", .{stage + 1}),
    };
    for (cand_w, 0..) |cw, idx| {
        if (optSuffix(table, cw)) |v| {
            const w = try v.materializeF32(alloc);
            const b = try loadF32SuffixOpt(table, alloc, cand_b[idx]);
            return .{ .w = w, .b = b orelse &.{} };
        }
    }
    return error.MissingTensor;
}

const NeoRopeTable = struct { cos: []const f32, sin: []const f32 };

fn buildNeoRopeTable(alloc: std.mem.Allocator, positions: usize, head_dim: usize, theta: f64) LoadError!NeoRopeTable {
    const half = head_dim / 2;
    if (half == 0) return error.InvalidConfig;
    const cos = alloc.alloc(f32, positions * half) catch return error.OutOfMemory;
    const sin = alloc.alloc(f32, positions * half) catch return error.OutOfMemory;
    for (0..positions) |pos| {
        for (0..half) |i| {
            const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim)));
            const ang = @as(f64, @floatFromInt(pos)) * freq;
            cos[pos * half + i] = @floatCast(@cos(ang));
            sin[pos * half + i] = @floatCast(@sin(ang));
        }
    }
    return .{ .cos = cos, .sin = sin };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!QwenModel {
    var conv_w: [3][]const f32 = .{ &.{}, &.{}, &.{} };
    var conv_b: [3][]const f32 = .{ &.{}, &.{}, &.{} };
    var conv_in: [3]usize = .{ 1, @intCast(cfg.conv_channels), @intCast(cfg.conv_channels) };
    var conv_out: [3]usize = .{ @intCast(cfg.conv_channels), @intCast(cfg.conv_channels), @intCast(cfg.conv_channels) };
    for (0..3) |s| {
        const cb = try tryConvNames(table, alloc, s);
        conv_w[s] = cb.w;
        conv_b[s] = cb.b;
        if (optSuffix(table, try fmtAlloc(alloc, ".conv2d{d}.weight", .{s + 1}))) |v| {
            if (v.ndim == 4) {
                conv_out[s] = v.dim(0);
                conv_in[s] = v.dim(1);
            }
        }
    }
    const enc = try alloc.alloc(AutLayer, cfg.audio_layers);
    for (0..cfg.audio_layers) |i| {
        const exact = try fmtAlloc(alloc, "thinker.audio_tower.layers.{d}.", .{i});
        const sfx = try fmtAlloc(alloc, ".audio_tower.layers.{d}.", .{i});
        const alt = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const base = if (table.get(try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{exact})) != null) exact else if (optSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{sfx})) != null) sfx else alt;
        enc[i] = .{
            .ln1_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn_layer_norm.weight", .{base})),
            .ln1_b = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn_layer_norm.bias", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .q_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.q_proj.bias", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .k_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.k_proj.bias", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .v_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.v_proj.bias", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.out_proj.weight", .{base})),
            .o_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.out_proj.bias", .{base})),
            .ln2_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}final_layer_norm.weight", .{base})),
            .ln2_b = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}final_layer_norm.bias", .{base})),
            .fc1_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}fc1.weight", .{base})),
            .fc1_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}fc1.bias", .{base})),
            .fc2_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}fc2.weight", .{base})),
            .fc2_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}fc2.bias", .{base})),
        };
    }
    const llm = try alloc.alloc(LlmLayer, cfg.text_layers);
    const llm_rope = try buildNeoRopeTable(alloc, 8192, if (cfg.head_dim != 0) cfg.head_dim else 128, cfg.rope_theta);
    for (0..cfg.text_layers) |i| {
        const exact = try fmtAlloc(alloc, "thinker.model.layers.{d}.", .{i});
        const pfx1 = try fmtAlloc(alloc, ".model.layers.{d}.", .{i});
        const pfx2 = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const base = if (table.get(try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{exact})) != null) exact else if (optSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{pfx1})) != null) pfx1 else pfx2;
        llm[i] = .{
            .input_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}input_layernorm.weight", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.o_proj.weight", .{base})),
            .q_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.q_norm.weight", .{base})),
            .k_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.k_norm.weight", .{base})),
            .post_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}post_attention_layernorm.weight", .{base})),
            .gate_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.gate_proj.weight", .{base})),
            .up_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.up_proj.weight", .{base})),
            .down_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.down_proj.weight", .{base})),
        };
    }
    return .{
        .cfg = cfg,
        .conv_w = conv_w,
        .conv_b = conv_b,
        .conv_in_channels = conv_in,
        .conv_out_channels = conv_out,
        .conv_out_w = try reqSuffix(table, "conv_out.weight"),
        .enc_layers = enc,
        .ln_post_w = try loadF32Suffix(table, alloc, "ln_post.weight"),
        .ln_post_b = try loadF32Suffix(table, alloc, "ln_post.bias"),
        .proj1_w = try reqSuffix(table, "proj1.weight"),
        .proj1_b = try loadF32SuffixOpt(table, alloc, "proj1.bias"),
        .proj2_w = try reqSuffix(table, "proj2.weight"),
        .proj2_b = try loadF32SuffixOpt(table, alloc, "proj2.bias"),
        .llm_layers = llm,
        .rope_cos = llm_rope.cos,
        .rope_sin = llm_rope.sin,
        .llm_final_w = blk: {
            if (table.get("thinker.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "language_model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            break :blk try loadF32Suffix(table, alloc, ".norm.weight");
        },
        .embed = try reqSuffix(table, "embed_tokens.weight"),
        .lm_head = optSuffix(table, "lm_head.weight"),
    };
}

/// Load only the Qwen3 text decoder (layers, final norm, embeddings) from a
/// checkpoint whose LLM tensors are named e.g. `llm.model.layers.{i}.…`,
/// `llm.model.embed_tokens.weight`, `llm.model.norm.weight` and
/// `llm.lm_head.weight`. The returned model has empty audio-tower fields;
/// it is valid input to `llmPrefill`/`llmStep`/`newState` only (models such
/// as Fun-ASR-Nano supply their own audio embeddings). Name resolution
/// mirrors `load`, with an `llm.`-prefixed spelling tried first.
pub fn loadLlmOnly(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!QwenModel {
    const llm = try alloc.alloc(LlmLayer, cfg.text_layers);
    const llm_rope = try buildNeoRopeTable(alloc, 8192, if (cfg.head_dim != 0) cfg.head_dim else 128, cfg.rope_theta);
    for (0..cfg.text_layers) |i| {
        const exact = try fmtAlloc(alloc, "thinker.model.layers.{d}.", .{i});
        const pfx1 = try fmtAlloc(alloc, ".model.layers.{d}.", .{i});
        const pfx2 = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const base = if (table.get(try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{exact})) != null) exact else if (optSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{pfx1})) != null) pfx1 else pfx2;
        llm[i] = .{
            .input_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}input_layernorm.weight", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.o_proj.weight", .{base})),
            .q_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.q_norm.weight", .{base})),
            .k_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.k_norm.weight", .{base})),
            .post_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}post_attention_layernorm.weight", .{base})),
            .gate_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.gate_proj.weight", .{base})),
            .up_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.up_proj.weight", .{base})),
            .down_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.down_proj.weight", .{base})),
        };
    }
    const dummy_view = dt.TensorView{ .bytes = &.{}, .dtype = .f32, .shape = .{ 0, 0, 0, 0 }, .ndim = 2 };
    return .{
        .cfg = cfg,
        .conv_w = .{ &.{}, &.{}, &.{} },
        .conv_b = .{ &.{}, &.{}, &.{} },
        .conv_in_channels = .{ 1, 0, 0 },
        .conv_out_channels = .{ 0, 0, 0 },
        .conv_out_w = dummy_view,
        .enc_layers = &.{},
        .ln_post_w = &.{},
        .ln_post_b = &.{},
        .proj1_w = dummy_view,
        .proj1_b = null,
        .proj2_w = dummy_view,
        .proj2_b = null,
        .llm_layers = llm,
        .rope_cos = llm_rope.cos,
        .rope_sin = llm_rope.sin,
        .llm_final_w = blk: {
            if (table.get("llm.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "llm.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (table.get("thinker.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "language_model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            break :blk try loadF32Suffix(table, alloc, ".norm.weight");
        },
        .embed = blk: {
            if (table.get("llm.model.embed_tokens.weight")) |v| break :blk v;
            break :blk try reqSuffix(table, "embed_tokens.weight");
        },
        .lm_head = table.get("llm.lm_head.weight") orelse optSuffix(table, "lm_head.weight"),
        .cpu_block_gemm = true,
    };
}

/// Parallel bf16 block GEMM over 2-column blocks: the same kernel and
/// partitioning `dispatch.matMulPar` uses for its non-packed bf16 path,
/// without per-call weight packing or a per-process GPU weight upload.
/// Measured faster than both dispatched paths for the Fun-ASR-Nano
/// prefill shapes (seq 64-256): every weight matrix is used exactly
/// once per utterance there, so packing/uploading it cannot amortize.
/// Per-element arithmetic is identical to the dispatched block kernel.
const MatMulBlockCtx = struct {
    a: []const f32,
    k: usize,
    n: usize,
    w: dt.TensorView,
    bias: ?[]const f32,
    out: []f32,
    rows: usize,
};

fn matMulBlockRowFn(ctx: *MatMulBlockCtx, block: usize) void {
    const c0 = block * 2;
    const c1 = @min(c0 + 2, ctx.n);
    dispatch.simd.matMulBlockBf16(ctx.a, ctx.k, ctx.n, ctx.w, ctx.bias, ctx.out, 0, ctx.rows, c0, c1);
}

/// Row-count window in which the CPU block path measured faster; larger
/// row counts keep the dispatched (GPU) path, where upload amortizes.
const cpu_block_max_rows: usize = 256;

fn matMulParQwen(self: *const QwenModel, a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, threads: u32) void {
    const rows = if (n == 0) 0 else @divTrunc(out.len, n);
    if (self.cpu_block_gemm and w.dtype == .bf16 and dispatch.useSimd() and rows >= 32 and rows <= cpu_block_max_rows) {
        const work = @as(u128, rows) * @as(u128, n) * @as(u128, k);
        if (work >= (1 << 24)) {
            var ctx = MatMulBlockCtx{ .a = a, .k = k, .n = n, .w = w, .bias = bias, .out = out, .rows = rows };
            pool.parRows(MatMulBlockCtx, &ctx, (n + 1) / 2, threads, matMulBlockRowFn);
            return;
        }
    }
    dispatch.matMulPar(a, k, n, w, bias, out, threads);
}

fn sinusoidAdd(dst: []f32, d: usize, pos_in_chunk: usize) void {
    const half = d / 2;
    for (0..half) |j| {
        const freq = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(@max(half - 1, 1))));
        const ang = @as(f64, @floatFromInt(pos_in_chunk)) * freq;
        dst[j] += @floatCast(@sin(ang));
        dst[j + half] += @floatCast(@cos(ang));
    }
}

fn optF32BytesQ(x: ?[]const f32) []const u8 {
    return if (x) |v| std.mem.sliceAsBytes(v) else &.{};
}

fn tryMetalAudioEncode(self: *const QwenModel, alloc: std.mem.Allocator, x: []const f32, ntok: usize, out: []f32) bool {
    if (!metal.supported or self.enc_layers.len == 0) { metal.logFallback("qwen.audio-encoder", "unsupported"); return false; }
    const d: usize = self.cfg.audio_d_model;
    const heads: usize = if (self.cfg.audio_heads != 0) self.cfg.audio_heads else 1;
    if (d == 0 or heads == 0 or d % heads != 0) return false;
    const wk = graphWeightKind(self.enc_layers[0].fc1_w) orelse {
        metal.logFallback("qwen.audio-encoder", "weight-dtype");
        return false;
    };
    const ff = self.enc_layers[0].fc1_w.dim(0);
    const pdim = self.proj1_w.dim(0);
    const out_d = self.cfg.hidden_size;
    const glayers = alloc.alloc(metal.QwenAudioEncoderGraphLayer, self.enc_layers.len) catch return false;
    for (self.enc_layers, 0..) |*layer, i| {
        if (layer.fc1_w.dim(0) != ff) return false;
        if (!validGraphWeight(layer.q_w, d, d, wk.want) or !validGraphWeight(layer.k_w, d, d, wk.want) or !validGraphWeight(layer.v_w, d, d, wk.want) or !validGraphWeight(layer.o_w, d, d, wk.want)) { metal.logFallback("qwen.audio-encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.fc1_w, ff, d, wk.want) or !validGraphWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("qwen.audio-encoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32BytesQ(layer.ln1_w),
            .ln1_b = f32BytesQ(layer.ln1_b),
            .q_w = layer.q_w.bytes,
            .q_b = optF32BytesQ(layer.q_b),
            .k_w = layer.k_w.bytes,
            .k_b = optF32BytesQ(layer.k_b),
            .v_w = layer.v_w.bytes,
            .v_b = optF32BytesQ(layer.v_b),
            .o_w = layer.o_w.bytes,
            .o_b = optF32BytesQ(layer.o_b),
            .ln2_w = f32BytesQ(layer.ln2_w),
            .ln2_b = f32BytesQ(layer.ln2_b),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = optF32BytesQ(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = optF32BytesQ(layer.fc2_b),
        };
    }
    if (!validGraphWeight(self.proj1_w, pdim, d, wk.want) or !validGraphWeight(self.proj2_w, out_d, pdim, wk.want)) { metal.logFallback("qwen.audio-encoder", "proj-weight"); return false; }
    const ok_ae = metal.qwenAudioEncoderGraph(
        alloc,
        x,
        glayers,
        f32BytesQ(self.ln_post_w),
        f32BytesQ(self.ln_post_b),
        self.proj1_w.bytes,
        optF32BytesQ(self.proj1_b),
        self.proj2_w.bytes,
        optF32BytesQ(self.proj2_b),
        ntok,
        d,
        heads,
        ff,
        pdim,
        out_d,
        self.cfg.window_tokens,
        out,
        wk.kind,
    );
    if (!ok_ae) metal.logFallback("qwen.audio-encoder", "graph-failed");
    return ok_ae;
}

pub fn encodeAudio(self: *const QwenModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32) LoadError!struct { data: []const f32, len: usize } {
    const n_mels = mel.n_mels;
    const chunk: usize = self.cfg.chunk_frames;
    const d_audio: usize = self.cfg.audio_d_model;
    var all_tokens: std.ArrayList(f32) = .empty;
    errdefer all_tokens.deinit(alloc);
    var chunk_start: usize = 0;
    while (chunk_start < mel.frames) {
        const chunk_len = @min(chunk, mel.frames - chunk_start);
        // Upstream zero-pads every chunk to the longest chunk in the batch
        // before the conv stack (nn.utils.rnn.pad_sequence) and keeps only
        // the valid post-CNN positions of a tail chunk. Because the conv
        // biases and GELU turn zero input into nonzero activations,
        // convolving a tail at its exact length instead produces different
        // values at the boundary positions (verified numerically against
        // the reference implementation). When at least one full chunk
        // exists the tail is therefore convolved at the full chunk width
        // here; a lone short chunk (audio shorter than chunk_frames) is
        // the longest in its batch and stays unpadded.
        const conv_width = if (mel.frames > chunk) chunk else chunk_len;
        var cur = try alloc.alloc(f32, n_mels * conv_width);
        @memset(cur, 0);
        for (0..chunk_len) |t| {
            for (0..n_mels) |m| cur[m * conv_width + t] = mel.data[(chunk_start + t) * n_mels + m];
        }
        var cur_cin: usize = 1;
        var cur_h: usize = n_mels;
        var cur_w: usize = conv_width;
        for (0..3) |stage| {
            const cout = self.conv_out_channels[stage];
            const h_out = (cur_h + 2 - 3) / 2 + 1;
            const w_out = (cur_w + 2 - 3) / 2 + 1;
            const nxt = try alloc.alloc(f32, cout * h_out * w_out);
            dispatch.conv2dS2P1Par(nxt, cur, self.conv_w[stage], cur_cin, cout, cur_h, cur_w, if (self.conv_b[stage].len > 0) self.conv_b[stage] else null, threads);
            dispatch.geluInPlace(nxt);
            cur = nxt;
            cur_cin = cout;
            cur_h = h_out;
            cur_w = w_out;
        }
        const flat_dim = cur_cin * cur_h;
        // Valid post-CNN token count for this chunk's true length; for a
        // zero-padded tail this is smaller than the conv output width.
        var ntok: usize = chunk_len;
        for (0..3) |_| ntok = (ntok - 1) / 2 + 1;
        for (0..ntok) |t| {
            const flat = try alloc.alloc(f32, flat_dim);
            for (0..cur_cin) |c| {
                for (0..cur_h) |hh| flat[c * cur_h + hh] = cur[(c * cur_h + hh) * cur_w + t];
            }
            const proj = try alloc.alloc(f32, d_audio);
            dispatch.matVec(self.conv_out_w, flat, null, proj, threads);
            sinusoidAdd(proj, d_audio, t);
            try all_tokens.appendSlice(alloc, proj);
        }
        chunk_start += chunk;
    }
    const ntok_total = @divTrunc(all_tokens.items.len, d_audio);
    const x = try all_tokens.toOwnedSlice(alloc);
    const heads: usize = if (self.cfg.audio_heads != 0) self.cfg.audio_heads else 1;
    const scores = try alloc.alloc(f32, ntok_total);
    const hbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const qbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const kbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const vbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const abuf = try alloc.alloc(f32, ntok_total * d_audio);
    const tmp_all = try alloc.alloc(f32, ntok_total * d_audio);
    const ff = if (self.enc_layers.len > 0) self.enc_layers[0].fc1_w.dim(0) else d_audio * 4;
    const fbuf = try alloc.alloc(f32, ntok_total * ff);
    const win: usize = self.cfg.window_tokens;
    const out_d: usize = self.cfg.hidden_size;
    const out = try alloc.alloc(f32, ntok_total * out_d);
    if (tryMetalAudioEncode(self, alloc, x, ntok_total, out)) {
        return .{ .data = out, .len = ntok_total };
    }
    for (self.enc_layers) |*layer| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, 1e-5, d_audio, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.q_w, layer.q_b, qbuf, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.k_w, layer.k_b, kbuf, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.v_w, layer.v_b, vbuf, threads);
        var ws: usize = 0;
        while (ws < ntok_total) {
            const we = @min(ws + win, ntok_total);
            const wlen = we - ws;
            common.attention(abuf[ws * d_audio ..], qbuf[ws * d_audio ..][0 .. wlen * d_audio], kbuf[ws * d_audio ..][0 .. wlen * d_audio], vbuf[ws * d_audio ..][0 .. wlen * d_audio], wlen, wlen, d_audio, heads, false, 0, scores);
            ws = we;
        }
        dispatch.matMulPar(abuf, d_audio, d_audio, layer.o_w, layer.o_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, layer.ln2_b, 1e-5, d_audio, threads);
        dispatch.matMulPar(hbuf, d_audio, ff, layer.fc1_w, layer.fc1_b, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d_audio, layer.fc2_w, layer.fc2_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
    }
    dispatch.layerNormRows(hbuf, x, self.ln_post_w, self.ln_post_b, 1e-5, d_audio, threads);
    const pdim = self.proj1_w.dim(0);
    const mid_all = try alloc.alloc(f32, ntok_total * pdim);
    dispatch.matMulPar(hbuf, d_audio, pdim, self.proj1_w, self.proj1_b, mid_all, threads);
    dispatch.geluInPlace(mid_all);
    dispatch.matMulPar(mid_all, pdim, out_d, self.proj2_w, self.proj2_b, out, threads);
    return .{ .data = out, .len = ntok_total };
}

pub fn audioPadId(tok: *tokenizer_mod.Tokenizer) LoadError!u32 {
    return tok.findSpecial("<|audio_pad|>");
}

const LlmState = struct {
    self_k: []f32,
    self_v: []f32,
    gpu: ?metal.KvBuffers = null,
    gpu_prefill_synced: bool = false,
    pos: usize = 0,
    max_pos: usize = 4096,
};

/// One CPU GEMV job for `matVecBatchCpu` (biases are always null in the
/// LLM step paths that use it).
pub const GemvJobCpu = struct {
    w: dt.TensorView,
    x: []const f32,
    out: []f32,
};

const GemvBatchCtx = struct {
    jobs: []const GemvJobCpu,
    starts: []const usize,
};

fn gemvBatchRowFn(ctx: *GemvBatchCtx, row: usize) void {
    var ji: usize = 0;
    while (ji + 1 < ctx.jobs.len and row >= ctx.starts[ji + 1]) ji += 1;
    const job = ctx.jobs[ji];
    const local = row - ctx.starts[ji];
    if (dispatch.useSimd()) {
        dispatch.simd.matVecRowVec(job.w, job.x, null, &job.out[local], local);
    } else {
        dispatch.simd.matVecRowScalar(job.w, job.x, null, &job.out[local], local);
    }
}

/// Parallel CPU GEMV over a batch of weight matrices sharing one pool
/// job: `dispatch.matVec` runs each matrix in its own pool job (and
/// runs the 1024x1024 K/V projections serially, below its pooling
/// threshold), so a decode step paid ~6 pool barriers per layer plus
/// serial K/V. One fused job over the concatenated rows has identical
/// per-row arithmetic (same row kernels dispatch uses) with one
/// barrier, and K/V rows participate in the parallel split. Falls back
/// to per-job `dispatch` calls for tiny total work.
fn matVecBatchCpu(jobs: []const GemvJobCpu, threads: u32) void {
    var work: u128 = 0;
    var total_rows: usize = 0;
    for (jobs) |job| {
        work += @as(u128, job.w.dim(0)) * @as(u128, job.w.dim(1));
        total_rows += job.w.dim(0);
    }
    if (threads <= 1 or work < (1 << 21) or total_rows == 0) {
        for (jobs) |job| {
            if (dispatch.useSimd()) {
                dispatch.simd.matVecVec(job.w, job.x, null, job.out);
            } else {
                dispatch.simd.matVecScalar(job.w, job.x, null, job.out);
            }
        }
        return;
    }
    var starts_buf: [8]usize = undefined;
    var starts: []usize = starts_buf[0..jobs.len];
    var acc: usize = 0;
    for (jobs, 0..) |job, i| {
        starts[i] = acc;
        acc += job.w.dim(0);
    }
    var ctx = GemvBatchCtx{ .jobs = jobs, .starts = starts };
    pool.parRows(GemvBatchCtx, &ctx, total_rows, threads, gemvBatchRowFn);
}

/// SwiGLU via the vectorized in-place silu (the dispatched `swiglu`
/// evaluates scalar `@exp` per element): silu(gate) in place, then a
/// plain multiply loop. Used only on the Fun (`cpu_block_gemm`) path;
/// the vector exp differs from libm exp by <1e-6 relative.
fn swigluFast(out: []f32, gate: []f32, up: []const f32) void {
    dispatch.siluInPlace(gate);
    for (out, gate, up) |*o, g, u| o.* = g * u;
}

/// Single-matrix CPU GEMV (no GPU upload path): used for the lm_head /
/// embedding logits projection on the Fun path, where uploading the
/// 151936x1024 bf16 matrix to a GPU buffer on first use costs far more
/// (~55ms incl. GPU init) than one pooled CPU GEMV (~8ms cold, ~4ms warm).
pub fn matVecParCpu(w: dt.TensorView, x: []const f32, out: []f32, threads: u32) void {
    matVecBatchCpu(&.{.{ .w = w, .x = x, .out = out }}, threads);
}

fn validBf16Weight(w: dt.TensorView, rows: usize, cols: usize) bool {
    return w.dtype == .bf16 and w.ndim >= 2 and w.dim(0) == rows and w.dim(1) == cols and w.bytes.len == rows * cols * 2;
}

fn validGraphWeight(w: dt.TensorView, rows: usize, cols: usize, want: dt.DType) bool {
    const esz: usize = switch (want) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return false,
    };
    return w.dtype == want and w.ndim >= 2 and w.dim(0) == rows and w.dim(1) == cols and w.bytes.len == rows * cols * esz;
}

/// Graph weight kind: 0 = f32, 1 = bf16, 2 = f16.
fn graphWeightKind(w: dt.TensorView) ?struct { kind: u32, want: dt.DType } {
    return switch (w.dtype) {
        .f32 => .{ .kind = 0, .want = .f32 },
        .bf16 => .{ .kind = 1, .want = .bf16 },
        .f16 => .{ .kind = 2, .want = .f16 },
        else => null,
    };
}

fn f32BytesQ(x: []const f32) []const u8 {
    return std.mem.sliceAsBytes(x);
}

fn tryMetalLlmStep(self: *const QwenModel, alloc: std.mem.Allocator, stt: *LlmState, x: []const f32, logits: []f32) bool {
    if (!metal.supported or self.llm_layers.len == 0) { metal.logFallback("qwen.llm-step", "unsupported"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    if (x.len != d or q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0) { metal.logFallback("qwen.llm-step", "shape"); return false; }
    const wk = graphWeightKind(self.llm_layers[0].gate_w) orelse {
        metal.logFallback("qwen.llm-step", "weight-dtype");
        return false;
    };
    const q_dim = q_heads * hd;
    const kv_dim = kv_heads * hd;
    const ff = self.llm_layers[0].gate_w.dim(0);
    const glayers = alloc.alloc(metal.QwenDecoderGraphLayer, self.llm_layers.len) catch return false;
    for (self.llm_layers, 0..) |*layer, i| {
        if (layer.gate_w.dim(0) != ff) return false;
        if (!validGraphWeight(layer.q_w, q_dim, d, wk.want) or !validGraphWeight(layer.k_w, kv_dim, d, wk.want) or !validGraphWeight(layer.v_w, kv_dim, d, wk.want)) { metal.logFallback("qwen.llm", "attn-weight"); return false; }
        if (!validGraphWeight(layer.o_w, d, q_dim, wk.want)) { metal.logFallback("qwen.llm", "o-weight"); return false; }
        if (!validGraphWeight(layer.gate_w, ff, d, wk.want) or !validGraphWeight(layer.up_w, ff, d, wk.want) or !validGraphWeight(layer.down_w, d, ff, wk.want)) { metal.logFallback("qwen.llm", "ffn-weight"); return false; }
        glayers[i] = .{
            .input_ln_w = f32BytesQ(layer.input_ln_w),
            .q_w = layer.q_w.bytes,
            .k_w = layer.k_w.bytes,
            .v_w = layer.v_w.bytes,
            .o_w = layer.o_w.bytes,
            .q_norm_w = f32BytesQ(layer.q_norm_w),
            .k_norm_w = f32BytesQ(layer.k_norm_w),
            .post_ln_w = f32BytesQ(layer.post_ln_w),
            .gate_w = layer.gate_w.bytes,
            .up_w = layer.up_w.bytes,
            .down_w = layer.down_w.bytes,
        };
    }
    const head = self.lm_head orelse self.embed;
    if (!validGraphWeight(head, logits.len, d, wk.want)) { metal.logFallback("qwen.llm-step", "head-weight"); return false; }
    const ok_step = metal.qwenDecoderStepGraph(
        alloc,
        x,
        glayers,
        f32BytesQ(self.llm_final_w),
        head.bytes,
        stt.gpu orelse return false,
        stt.self_k,
        stt.self_v,
        stt.max_pos,
        stt.pos,
        d,
        q_heads,
        kv_heads,
        hd,
        ff,
        std.mem.sliceAsBytes(self.rope_cos),
        std.mem.sliceAsBytes(self.rope_sin),
        @floatCast(cfg.rms_eps),
        logits,
        wk.kind,
    );
    if (!ok_step) metal.logFallback("qwen.llm-step", "graph-failed");
    return ok_step;
}

pub fn llmStep(
    self: *const QwenModel,
    alloc: std.mem.Allocator,
    stt: *LlmState,
    x_in: []const f32,
    out_logits: []f32,
    threads: u32,
) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    const eps: f32 = @floatCast(cfg.rms_eps);
    const pos = stt.pos;
    const x = try alloc.dupe(f32, x_in[0..d]);
    const metal_decoder_done = tryMetalLlmStep(self, alloc, stt, x, out_logits);
    const h = try alloc.alloc(f32, d);
    const q = try alloc.alloc(f32, q_heads * hd);
    const kk = try alloc.alloc(f32, kv_heads * hd);
    const vv = try alloc.alloc(f32, kv_heads * hd);
    const att = try alloc.alloc(f32, q_heads * hd);
    const tmp = try alloc.alloc(f32, d);
    const scores = try alloc.alloc(f32, @max(4096, pos + 1));
    const gate = try alloc.alloc(f32, self.llm_layers[0].gate_w.dim(0));
    const up = try alloc.alloc(f32, gate.len);
    const act = try alloc.alloc(f32, gate.len);
    const cos_sin = try alloc.alloc(f32, hd);
    const tbuf = try alloc.alloc(f32, hd);
    ropeTable(pos, hd, cfg.rope_theta, cos_sin[0 .. hd / 2], cos_sin[hd / 2 ..][0 .. hd / 2]);
    const cs = cos_sin[0 .. hd / 2];
    const sn = cos_sin[hd / 2 ..][0 .. hd / 2];
    for (self.llm_layers, 0..) |*layer, li| {
        if (metal_decoder_done) break;
        dispatch.rmsNorm(h, x, layer.input_ln_w, eps);
        if (self.cpu_block_gemm) {
            matVecBatchCpu(&.{
                .{ .w = layer.q_w, .x = h, .out = q },
                .{ .w = layer.k_w, .x = h, .out = kk },
                .{ .w = layer.v_w, .x = h, .out = vv },
            }, threads);
        } else {
            const qkv_done = dispatch.matVecBatchBf16(&.{
                .{ .x = h, .w = layer.q_w, .out = q },
                .{ .x = h, .w = layer.k_w, .out = kk },
                .{ .x = h, .w = layer.v_w, .out = vv },
            });
            if (!qkv_done) {
                dispatch.matVec(layer.q_w, h, null, q, threads);
                dispatch.matVec(layer.k_w, h, null, kk, threads);
                dispatch.matVec(layer.v_w, h, null, vv, threads);
            }
        }
        {
            for (0..q_heads) |hh| {
                const qh = q[hh * hd ..][0..hd];
                dispatch.rmsNorm(tbuf, qh, layer.q_norm_w, eps);
                @memcpy(qh, tbuf);
            }
            for (0..kv_heads) |hh| {
                const kh = kk[hh * hd ..][0..hd];
                dispatch.rmsNorm(tbuf, kh, layer.k_norm_w, eps);
                @memcpy(kh, tbuf);
            }
        }
        for (0..q_heads) |hh| ropeNeox(q[hh * hd ..][0..hd], cs, sn);
        for (0..kv_heads) |hh| ropeNeox(kk[hh * hd ..][0..hd], cs, sn);
        @memcpy(stt.self_k[(li * stt.max_pos + pos) * kv_heads * hd ..][0 .. kv_heads * hd], kk);
        @memcpy(stt.self_v[(li * stt.max_pos + pos) * kv_heads * hd ..][0 .. kv_heads * hd], vv);
        const sk = stt.self_k[li * stt.max_pos * kv_heads * hd ..][0 .. (pos + 1) * kv_heads * hd];
        const sv = stt.self_v[li * stt.max_pos * kv_heads * hd ..][0 .. (pos + 1) * kv_heads * hd];
        attentionGQA(att, q, sk, sv, 1, pos + 1, q_heads, kv_heads, hd, true, pos, scores, 1, null);
        dispatch.matVec(layer.o_w, att, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
        dispatch.rmsNorm(h, x, layer.post_ln_w, eps);
        if (self.cpu_block_gemm) {
            matVecBatchCpu(&.{
                .{ .w = layer.gate_w, .x = h, .out = gate },
                .{ .w = layer.up_w, .x = h, .out = up },
            }, threads);
        } else {
            const gu_done = dispatch.matVecBatchBf16(&.{
                .{ .x = h, .w = layer.gate_w, .out = gate },
                .{ .x = h, .w = layer.up_w, .out = up },
            });
            if (!gu_done) {
                dispatch.matVec(layer.gate_w, h, null, gate, threads);
                dispatch.matVec(layer.up_w, h, null, up, threads);
            }
        }
        if (self.cpu_block_gemm) {
            swigluFast(act, gate, up);
        } else {
            dispatch.swiglu(act, gate, up);
        }
        dispatch.matVec(layer.down_w, act, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    if (!metal_decoder_done) {
        dispatch.rmsNorm(h, x, self.llm_final_w, eps);
        if (self.cpu_block_gemm) {
            matVecParCpu(self.lm_head orelse self.embed, h, out_logits, threads);
        } else {
            dispatch.matVec(self.lm_head orelse self.embed, h, null, out_logits, threads);
        }
    }
    stt.pos = pos + 1;
}

fn tryMetalLlmPrefill(self: *const QwenModel, alloc: std.mem.Allocator, stt: *LlmState, x: []f32) bool {
    if (!metal.supported or self.llm_layers.len == 0) { metal.logFallback("qwen.llm-prefill", "unsupported"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    if (x.len % d != 0 or q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0) { metal.logFallback("qwen.llm-prefill", "shape"); return false; }
    const wk = graphWeightKind(self.llm_layers[0].gate_w) orelse {
        metal.logFallback("qwen.llm-prefill", "weight-dtype");
        return false;
    };
    const seq_len = x.len / d;
    const q_dim = q_heads * hd;
    const kv_dim = kv_heads * hd;
    const ff = self.llm_layers[0].gate_w.dim(0);
    const glayers = alloc.alloc(metal.QwenDecoderGraphLayer, self.llm_layers.len) catch return false;
    for (self.llm_layers, 0..) |*layer, i| {
        if (layer.gate_w.dim(0) != ff) return false;
        if (!validGraphWeight(layer.q_w, q_dim, d, wk.want) or !validGraphWeight(layer.k_w, kv_dim, d, wk.want) or !validGraphWeight(layer.v_w, kv_dim, d, wk.want)) { metal.logFallback("qwen.llm", "attn-weight"); return false; }
        if (!validGraphWeight(layer.o_w, d, q_dim, wk.want)) { metal.logFallback("qwen.llm", "o-weight"); return false; }
        if (!validGraphWeight(layer.gate_w, ff, d, wk.want) or !validGraphWeight(layer.up_w, ff, d, wk.want) or !validGraphWeight(layer.down_w, d, ff, wk.want)) { metal.logFallback("qwen.llm", "ffn-weight"); return false; }
        glayers[i] = .{
            .input_ln_w = f32BytesQ(layer.input_ln_w),
            .q_w = layer.q_w.bytes,
            .k_w = layer.k_w.bytes,
            .v_w = layer.v_w.bytes,
            .o_w = layer.o_w.bytes,
            .q_norm_w = f32BytesQ(layer.q_norm_w),
            .k_norm_w = f32BytesQ(layer.k_norm_w),
            .post_ln_w = f32BytesQ(layer.post_ln_w),
            .gate_w = layer.gate_w.bytes,
            .up_w = layer.up_w.bytes,
            .down_w = layer.down_w.bytes,
        };
    }
    if (!metal.qwenPrefillGraph(
        alloc,
        x,
        glayers,
        stt.gpu orelse return false,
        stt.self_k,
        stt.self_v,
        stt.max_pos,
        seq_len,
        d,
        q_heads,
        kv_heads,
        hd,
        ff,
        std.mem.sliceAsBytes(self.rope_cos),
        std.mem.sliceAsBytes(self.rope_sin),
        @floatCast(cfg.rms_eps),
        wk.kind,
    )) { metal.logFallback("qwen.llm-prefill", "graph-failed"); return false; }
    stt.gpu_prefill_synced = true;
    return true;
}

pub fn llmPrefill(
    self: *const QwenModel,
    alloc: std.mem.Allocator,
    stt: *LlmState,
    x: []f32,
    threads: u32,
) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    const eps: f32 = @floatCast(cfg.rms_eps);
    if (d == 0 or x.len % d != 0) return error.DimensionMismatch;
    const seq_len = x.len / d;
    if (seq_len == 0 or stt.pos != 0 or seq_len > stt.max_pos) return error.DimensionMismatch;
    if (tryMetalLlmPrefill(self, alloc, stt, x)) {
        stt.pos = seq_len;
        return;
    }
    const kv_dim = kv_heads * hd;
    const q_dim = q_heads * hd;
    const scores = try alloc.alloc(f32, seq_len);
    // Per-row score scratch for parallel attention; skip the O(seq^2)
    // allocation entirely when the parallel path cannot engage, and
    // cap it for very long prefills.
    const scores_all: ?[]f32 = if (hd == 128 and threads > 1 and seq_len >= 32 and seq_len <= 2048)
        try alloc.alloc(f32, seq_len * seq_len)
    else
        null;
    // Scratch buffers and the RoPE cos/sin table are allocated once and
    // reused across layers (previously re-allocated per layer from the
    // caller's arena, faulting in ~10MB of fresh pages per layer), and
    // the RoPE frequencies are computed once instead of per position
    // per layer. Every buffer is fully overwritten each layer before
    // it is read, so reuse does not change results.
    const hbuf = try alloc.alloc(f32, x.len);
    const qbuf = try alloc.alloc(f32, seq_len * q_dim);
    const kbuf = try alloc.alloc(f32, seq_len * kv_dim);
    const vbuf = try alloc.alloc(f32, seq_len * kv_dim);
    const att = try alloc.alloc(f32, seq_len * q_dim);
    const tmp = try alloc.alloc(f32, x.len);
    var ff_max: usize = 0;
    for (self.llm_layers) |*layer| ff_max = @max(ff_max, layer.gate_w.dim(0));
    const gate_all = try alloc.alloc(f32, seq_len * ff_max);
    const up_all = try alloc.alloc(f32, seq_len * ff_max);
    const act_all = try alloc.alloc(f32, seq_len * ff_max);
    const rope_table = try alloc.alloc(f32, seq_len * hd);
    {
        const half = hd / 2;
        var freqs_buf: [64]f64 = undefined;
        const freqs: []f64 = if (half <= freqs_buf.len) freqs_buf[0..half] else try alloc.alloc(f64, half);
        for (0..half) |i| {
            freqs[i] = std.math.pow(f64, cfg.rope_theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd)));
        }
        for (0..seq_len) |pos| {
            const row = rope_table[pos * hd ..][0..hd];
            for (0..half) |i| {
                const ang = @as(f64, @floatFromInt(pos)) * freqs[i];
                row[i] = @floatCast(@cos(ang));
                row[half + i] = @floatCast(@sin(ang));
            }
        }
    }
    for (self.llm_layers, 0..) |*layer, li| {
        dispatch.rmsNormRows(hbuf, x, layer.input_ln_w, eps, d, threads);
        matMulParQwen(self, hbuf, d, q_dim, layer.q_w, null, qbuf, threads);
        matMulParQwen(self, hbuf, d, kv_dim, layer.k_w, null, kbuf, threads);
        matMulParQwen(self, hbuf, d, kv_dim, layer.v_w, null, vbuf, threads);
        dispatch.rmsNormRows(qbuf, qbuf, layer.q_norm_w, eps, hd, threads);
        dispatch.rmsNormRows(kbuf, kbuf, layer.k_norm_w, eps, hd, threads);
        for (0..seq_len) |pos| {
            const cs = rope_table[pos * hd ..][0 .. hd / 2];
            const sn = rope_table[pos * hd + hd / 2 ..][0 .. hd / 2];
            for (0..q_heads) |hh| ropeNeox(qbuf[(pos * q_heads + hh) * hd ..][0..hd], cs, sn);
            for (0..kv_heads) |hh| ropeNeox(kbuf[(pos * kv_heads + hh) * hd ..][0..hd], cs, sn);
        }
        const cache_base = li * stt.max_pos * kv_dim;
        @memcpy(stt.self_k[cache_base..][0 .. seq_len * kv_dim], kbuf);
        @memcpy(stt.self_v[cache_base..][0 .. seq_len * kv_dim], vbuf);
        const sk = stt.self_k[cache_base..][0 .. seq_len * kv_dim];
        const sv = stt.self_v[cache_base..][0 .. seq_len * kv_dim];
        attentionGQA(att, qbuf, sk, sv, seq_len, seq_len, q_heads, kv_heads, hd, true, 0, scores, threads, scores_all);
        matMulParQwen(self, att, q_dim, d, layer.o_w, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
        dispatch.rmsNormRows(hbuf, x, layer.post_ln_w, eps, d, threads);
        const ff: usize = layer.gate_w.dim(0);
        const gate = gate_all[0 .. seq_len * ff];
        const up = up_all[0 .. seq_len * ff];
        const act = act_all[0 .. seq_len * ff];
        matMulParQwen(self, hbuf, d, ff, layer.gate_w, null, gate, threads);
        matMulParQwen(self, hbuf, d, ff, layer.up_w, null, up, threads);
        if (self.cpu_block_gemm) {
            swigluFast(act, gate, up);
        } else {
            dispatch.swiglu(act, gate, up);
        }
        matMulParQwen(self, act, ff, d, layer.down_w, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    stt.pos = seq_len;
}

fn ropeTable(pos: usize, head_dim: usize, theta: f64, cos_out: []f32, sin_out: []f32) void {
    const half = head_dim / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        cos_out[i] = @floatCast(@cos(ang));
        sin_out[i] = @floatCast(@sin(ang));
    }
}
fn ropeNeox(v: []f32, cos: []const f32, sin: []const f32) void {
    const half = v.len / 2;
    for (0..half) |i| {
        const a = v[i];
        const b = v[i + half];
        const c = cos[i];
        const s = sin[i];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// Vectorized GQA attention for the 128-wide heads used by Qwen3(-ASR):
/// Q is held in vector registers across all keys and the weighted-V sum
/// accumulates in vector registers (the scalar fallback below kept its
/// accumulators in memory and reloaded the output row per key). Results
/// differ from the scalar path only in last-ulp summation order.
fn attentionGQA128One(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, t: usize, h: usize, kvh: usize, q_heads: usize, kv_heads: usize, allowed: usize, sc: []f32) void {
    const DH: usize = 128;
    const NV: usize = DH / 8;
    const Vec = @Vector(8, f32);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(DH)));
    const qseg = q[t * q_heads * DH + h * DH ..][0..DH];
    var qv: [NV]Vec = undefined;
    inline for (0..NV) |b| qv[b] = qseg[b * 8 ..][0..8].*;
    for (0..allowed) |s| {
        const krow = kk[s * kv_heads * DH + kvh * DH ..][0..DH];
        var accv: [NV]Vec = undefined;
        inline for (&accv) |*a| a.* = @splat(0);
        inline for (0..NV) |b| accv[b] = @mulAdd(Vec, qv[b], krow[b * 8 ..][0..8].*, accv[b]);
        var tot: Vec = accv[0];
        inline for (1..NV) |b| tot += accv[b];
        sc[s] = @reduce(.Add, tot) * scale;
    }
    dispatch.softmaxInPlace(sc);
    var acc: [NV]Vec = undefined;
    inline for (&acc) |*a| a.* = @splat(0);
    for (0..allowed) |s| {
        const wv: Vec = @splat(sc[s]);
        const vs = vv[s * kv_heads * DH + kvh * DH ..][0..DH];
        inline for (0..NV) |b| acc[b] = @mulAdd(Vec, wv, vs[b * 8 ..][0..8].*, acc[b]);
    }
    const out_seg = out[t * q_heads * DH + h * DH ..][0..DH];
    inline for (0..NV) |b| out_seg[b * 8 ..][0..8].* = acc[b];
}

const AttnParCtx = struct {
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tk: usize,
    q_heads: usize,
    kv_heads: usize,
    causal: bool,
    q_offset: usize,
    scores_all: []f32,
};

fn attnParRowFn(ctx: *AttnParCtx, t: usize) void {
    const group = ctx.q_heads / @max(ctx.kv_heads, 1);
    const allowed = if (ctx.causal) @min(ctx.q_offset + t + 1, ctx.tk) else ctx.tk;
    const sc = ctx.scores_all[t * ctx.tk ..][0..allowed];
    for (0..ctx.q_heads) |h| {
        const kvh = @min(h / group, ctx.kv_heads - 1);
        attentionGQA128One(ctx.out, ctx.q, ctx.kk, ctx.vv, t, h, kvh, ctx.q_heads, ctx.kv_heads, allowed, sc);
    }
}

fn attentionGQA128(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tq: usize, tk: usize, q_heads: usize, kv_heads: usize, causal: bool, q_offset: usize, scores: []f32, threads: u32, scores_all: ?[]f32) void {
    // Prefill attention is independent per query row: parallelize over
    // rows when the caller supplies per-row score scratch. Per-row
    // arithmetic is identical serial or parallel.
    if (threads > 1 and tq >= 32) {
        if (scores_all) |sa| {
            var ctx = AttnParCtx{ .out = out, .q = q, .kk = kk, .vv = vv, .tk = tk, .q_heads = q_heads, .kv_heads = kv_heads, .causal = causal, .q_offset = q_offset, .scores_all = sa };
            pool.parRows(AttnParCtx, &ctx, tq, threads, attnParRowFn);
            return;
        }
    }
    const group = q_heads / @max(kv_heads, 1);
    for (0..tq) |t| {
        const allowed = if (causal) @min(q_offset + t + 1, tk) else tk;
        const sc = scores[0..allowed];
        for (0..q_heads) |h| {
            const kvh = @min(h / group, kv_heads - 1);
            attentionGQA128One(out, q, kk, vv, t, h, kvh, q_heads, kv_heads, allowed, sc);
        }
    }
}

fn attentionGQA(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tq: usize, tk: usize, q_heads: usize, kv_heads: usize, head_dim: usize, causal: bool, q_offset: usize, scores: []f32, threads: u32, scores_all: ?[]f32) void {
    if (head_dim == 128) {
        attentionGQA128(out, q, kk, vv, tq, tk, q_heads, kv_heads, causal, q_offset, scores, threads, scores_all);
        return;
    }
    const group = q_heads / @max(kv_heads, 1);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    for (0..tq) |t| {
        const allowed = if (causal) @min(q_offset + t + 1, tk) else tk;
        for (0..q_heads) |h| {
            const kvh = @min(h / group, kv_heads - 1);
            const sc = scores[0..allowed];
            const qseg = q[t * q_heads * head_dim + h * head_dim ..][0..head_dim];
            for (0..allowed) |s| {
                sc[s] = dispatch.dotF32(qseg, kk[s * kv_heads * head_dim + kvh * head_dim ..][0..head_dim]) * scale;
            }
            dispatch.softmaxInPlace(sc);
            const out_seg = out[t * q_heads * head_dim + h * head_dim ..][0..head_dim];
            @memset(out_seg, 0);
            for (0..allowed) |s| {
                const w = sc[s];
                const vs = vv[s * kv_heads * head_dim + kvh * head_dim ..][0..head_dim];
                for (0..head_dim) |j| out_seg[j] += w * vs[j];
            }
        }
    }
}

pub fn newState(alloc: std.mem.Allocator, cfg: Cfg, max_pos: usize) LoadError!LlmState {
    const kv_heads = @max(cfg.text_kv_heads, 1);
    const hd = if (cfg.head_dim != 0) cfg.head_dim else 128;
    var stt = LlmState{
        .self_k = try alloc.alloc(f32, @as(usize, cfg.text_layers) * max_pos * kv_heads * hd),
        .self_v = try alloc.alloc(f32, @as(usize, cfg.text_layers) * max_pos * kv_heads * hd),
        .max_pos = max_pos,
    };
    stt.gpu = metal.createKvBuffers(alloc, stt.self_k.len * 4);
    return stt;
}

pub fn releaseState(stt: *LlmState) void {
    if (stt.gpu) |bufs| metal.releaseKvBuffers(bufs);
    stt.gpu = null;
}

pub fn syncGpuCacheAfterPrefill(stt: *LlmState, cfg: Cfg) void {
    if (stt.gpu_prefill_synced) return;
    const bufs = stt.gpu orelse return;
    const kv_heads = @max(cfg.text_kv_heads, 1);
    const hd = if (cfg.head_dim != 0) cfg.head_dim else 128;
    const kv_dim = kv_heads * hd;
    const used = stt.pos * kv_dim;
    for (0..cfg.text_layers) |li| {
        const elem_off = li * stt.max_pos * kv_dim;
        const byte_off = elem_off * 4;
        _ = metal.writeBufferRegion(bufs.self_k, byte_off, std.mem.sliceAsBytes(stt.self_k[elem_off..][0..used]));
        _ = metal.writeBufferRegion(bufs.self_v, byte_off, std.mem.sliceAsBytes(stt.self_v[elem_off..][0..used]));
    }
}

test "attentionGQA128 parallel rows match serial" {
    const alloc = std.testing.allocator;
    const tq: usize = 40;
    const tk: usize = 40;
    const q_heads: usize = 4;
    const kv_heads: usize = 2;
    const hd: usize = 128;
    const q = try alloc.alloc(f32, tq * q_heads * hd);
    defer alloc.free(q);
    const kk = try alloc.alloc(f32, tk * kv_heads * hd);
    defer alloc.free(kk);
    const vv = try alloc.alloc(f32, tk * kv_heads * hd);
    defer alloc.free(vv);
    for (q, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.5;
    for (kk, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.53) * 0.5;
    for (vv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.71 + 1.0) * 0.5;
    const out_serial = try alloc.alloc(f32, tq * q_heads * hd);
    defer alloc.free(out_serial);
    const out_par = try alloc.alloc(f32, tq * q_heads * hd);
    defer alloc.free(out_par);
    const scores = try alloc.alloc(f32, tk);
    defer alloc.free(scores);
    const scores_all = try alloc.alloc(f32, tq * tk);
    defer alloc.free(scores_all);
    attentionGQA(out_serial, q, kk, vv, tq, tk, q_heads, kv_heads, hd, true, 0, scores, 1, null);
    attentionGQA(out_par, q, kk, vv, tq, tk, q_heads, kv_heads, hd, true, 0, scores, 4, scores_all);
    // Per-row arithmetic is identical either way: results must match
    // bit for bit.
    try std.testing.expectEqualSlices(f32, out_serial, out_par);
}

test "matVecBatchCpu matches scalar GEMV reference" {
    const alloc = std.testing.allocator;
    // Shapes above the fused-pool work threshold like real K/V projections.
    const rows1: usize = 1024;
    const rows2: usize = 2048;
    const cols: usize = 1024;
    const x = try alloc.alloc(f32, cols);
    defer alloc.free(x);
    for (x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.3;
    const mkW = struct {
        fn f(a: std.mem.Allocator, rows: usize, c: usize, seed: f32) !dt.TensorView {
            const bytes = try a.alloc(u8, rows * c * 2);
            for (0..rows * c) |i| {
                const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.013 + seed) * 0.05;
                const bits: u32 = @bitCast(v);
                const h: u16 = @truncate(bits >> 16);
                bytes[i * 2] = @truncate(h);
                bytes[i * 2 + 1] = @truncate(h >> 8);
            }
            return .{ .bytes = bytes, .dtype = .bf16, .shape = .{ rows, c, 0, 0 }, .ndim = 2 };
        }
    }.f;
    const w1 = try mkW(alloc, rows1, cols, 1.0);
    defer alloc.free(w1.bytes);
    const w2 = try mkW(alloc, rows2, cols, 2.0);
    defer alloc.free(w2.bytes);
    const out1 = try alloc.alloc(f32, rows1);
    defer alloc.free(out1);
    const out2 = try alloc.alloc(f32, rows2);
    defer alloc.free(out2);
    const exp1 = try alloc.alloc(f32, rows1);
    defer alloc.free(exp1);
    const exp2 = try alloc.alloc(f32, rows2);
    defer alloc.free(exp2);
    dispatch.simd.matVecScalar(w1, x, null, exp1);
    dispatch.simd.matVecScalar(w2, x, null, exp2);
    matVecBatchCpu(&.{
        .{ .w = w1, .x = x, .out = out1 },
        .{ .w = w2, .x = x, .out = out2 },
    }, 4);
    for (exp1, out1) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
    for (exp2, out2) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
}

test "encodeAudio convolves tail chunks at full batch chunk width" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const chunk_frames: usize = 16;
    const tail_frames: usize = 3;
    const n_mels: usize = 16;
    const d_audio: usize = 2;

    var cw1: [9]f32 = undefined;
    var cw2: [9]f32 = undefined;
    var cw3: [9]f32 = undefined;
    for (&cw1, 0..) |*v, i| v.* = 0.01 * (@as(f32, @floatFromInt(i)) - 4.0);
    for (&cw2, 0..) |*v, i| v.* = 0.02 * (@as(f32, @floatFromInt(8 - i)) - 4.0);
    for (&cw3, 0..) |*v, i| v.* = 0.015 * (@as(f32, @floatFromInt(i % 5)) - 2.0);
    const cb1 = [_]f32{0.17};
    const cb2 = [_]f32{-0.11};
    const cb3 = [_]f32{0.23};

    var identity = [_]f32{ 1, 0, 0, 1 };
    const matrix2 = dt.TensorView{
        .bytes = std.mem.sliceAsBytes(identity[0..]),
        .dtype = .f32,
        .shape = .{ 2, 2, 0, 0 },
        .ndim = 2,
    };
    const ln_w = [_]f32{ 1, 1 };
    const ln_b = [_]f32{ 0, 0 };
    const empty_layers = [_]AutLayer{};
    const empty_llm_layers = [_]LlmLayer{};
    const cfg = cfgmod.QwenCfg{
        .audio_d_model = d_audio,
        .audio_layers = 0,
        .audio_heads = 1,
        .conv_channels = 1,
        .chunk_frames = chunk_frames,
        .window_tokens = 2,
        .hidden_size = 2,
    };
    const model = QwenModel{
        .cfg = cfg,
        .conv_w = .{ cw1[0..], cw2[0..], cw3[0..] },
        .conv_b = .{ cb1[0..], cb2[0..], cb3[0..] },
        .conv_in_channels = .{ 1, 1, 1 },
        .conv_out_channels = .{ 1, 1, 1 },
        .conv_out_w = matrix2,
        .enc_layers = empty_layers[0..],
        .ln_post_w = ln_w[0..],
        .ln_post_b = ln_b[0..],
        .proj1_w = matrix2,
        .proj1_b = null,
        .proj2_w = matrix2,
        .proj2_b = null,
        .rope_cos = &.{},
        .rope_sin = &.{},
        .llm_layers = empty_llm_layers[0..],
        .llm_final_w = ln_w[0..],
        .embed = matrix2,
        .lm_head = null,
    };

    const total_frames = chunk_frames + tail_frames;
    const multi_data = try alloc.alloc(f32, total_frames * n_mels);
    defer alloc.free(multi_data);
    for (multi_data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.173) * 0.8 + 0.05 * @as(f32, @floatFromInt(i % 7));

    const ref_data = try alloc.alloc(f32, chunk_frames * n_mels);
    defer alloc.free(ref_data);
    @memset(ref_data, 0);
    // The reference chunk is the tail audio explicitly zero-padded to the
    // full chunk width, which is what upstream's pad_sequence produces when
    // a full chunk exists in the same batch.
    for (0..tail_frames) |t| {
        for (0..n_mels) |m| {
            ref_data[t * n_mels + m] = multi_data[(chunk_frames + t) * n_mels + m];
        }
    }

    const multi = try encodeAudio(&model, alloc, .{ .data = multi_data, .frames = total_frames, .n_mels = n_mels }, 1);
    defer alloc.free(multi.data);
    const reference = try encodeAudio(&model, alloc, .{ .data = ref_data, .frames = chunk_frames, .n_mels = n_mels }, 1);
    defer alloc.free(reference.data);

    // A 16-frame chunk becomes two post-CNN tokens; a three-frame tail
    // becomes one. The tail row in the multi-chunk input must match the
    // first row of the explicitly padded reference chunk.
    try std.testing.expectEqual(@as(usize, 3), multi.len);
    try std.testing.expectEqual(@as(usize, 2), reference.len);
    const tail_row = multi.data[2 * d_audio ..][0..d_audio];
    const ref_row = reference.data[0..d_audio];
    for (tail_row, ref_row) |got, want| {
        try std.testing.expectApproxEqAbs(want, got, 2e-5);
    }
}
