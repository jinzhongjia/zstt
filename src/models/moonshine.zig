const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.MoonshineCfg;

const SelfAttn = struct {
    qkv_w: dt.TensorView,
    o_w: dt.TensorView,
};

const CrossAttn = struct {
    q_w: dt.TensorView,
    kv_w: dt.TensorView,
    o_w: dt.TensorView,
};

const EncLayer = struct {
    self_attn: SelfAttn,
    ln1_w: []const f32,
    ln2_w: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

const DecLayer = struct {
    self_attn: SelfAttn,
    cross_attn: CrossAttn,
    ln1_w: []const f32,
    ln2_w: []const f32,
    ln3_w: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

pub const MoonshineModel = struct {
    cfg: Cfg,
    conv1_w: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    conv3_w: []const f32,
    conv3_b: []const f32,
    gn_w: []const f32,
    gn_b: []const f32,
    enc_layers: []const EncLayer,
    enc_ln_w: []const f32,
    dec_layers: []const DecLayer,
    dec_ln_w: []const f32,
    embed: dt.TensorView,
    /// Output projection: `proj_out.weight` when the checkpoint stores an
    /// untied head (moonshine-streaming sets tie_word_embeddings=false),
    /// otherwise the tied `embed_tokens.weight`.
    lm_head: dt.TensorView,
    enc_head_dim: usize,
    dec_head_dim: usize,
    enc_rot_dim: usize,
    dec_rot_dim: usize,
    enc_cos: []const f32,
    enc_sin: []const f32,
    dec_cos: []const f32,
    dec_sin: []const f32,
    /// Streaming variant only (`streaming` in cfg): waveform embedder
    /// (frame CMVN + asinh compression + linear + 2 causal convs) and the
    /// learned encoder pos_emb added to the encoder output before
    /// cross-attention. Empty/unused for the original Moonshine layout.
    s_lin_w: dt.TensorView = undefined,
    s_lin_f32: []const f32 = &.{},
    s_log_k: f32 = 0,
    s_conv1_w: []const f32 = &.{},
    s_conv1_b: []const f32 = &.{},
    s_conv2_w: []const f32 = &.{},
    s_conv2_b: []const f32 = &.{},
    pos_emb: []const f32 = &.{},
};

fn name(alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, fmt, args) catch return error.OutOfMemory;
}

/// Concatenate the rows of several tensors into one [sum(rows), cols] f32 view.
/// Used to fuse the q/k/v (and cross-attn k/v) projections into one GEMM.
fn packStack(alloc: std.mem.Allocator, table: st.TensorTable, names: []const []const u8) LoadError!dt.TensorView {
    var cols: usize = 0;
    var rows: usize = 0;
    for (names) |nm| {
        const v = try common.loadView(table, nm);
        if (v.ndim != 2) return error.DimensionMismatch;
        if (cols == 0) {
            cols = v.dim(1);
        } else if (v.dim(1) != cols) return error.DimensionMismatch;
        rows += v.dim(0);
    }
    if (rows == 0 or cols == 0) return error.DimensionMismatch;
    // Fast path: all inputs share one plain-float dtype -> pack raw bytes so
    // the Metal graphs can consume bf16/f16 weights in their native dtype.
    {
        const first = table.get(names[0]).?;
        const esz: usize = switch (first.dtype) {
            .f32 => 4,
            .f16, .bf16 => 2,
            else => 0,
        };
        if (esz != 0) {
            var total: usize = 0;
            var uniform = true;
            for (names) |nm| {
                const v = table.get(nm).?;
                if (v.dtype != first.dtype or v.bytes.len != v.dim(0) * cols * esz) {
                    uniform = false;
                    break;
                }
                total += v.bytes.len;
            }
            if (uniform) {
                const raw = alloc.alloc(u8, total) catch return error.OutOfMemory;
                var offb: usize = 0;
                for (names) |nm| {
                    const v = table.get(nm).?;
                    @memcpy(raw[offb..][0..v.bytes.len], v.bytes);
                    offb += v.bytes.len;
                }
                return .{ .bytes = raw, .dtype = first.dtype, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
            }
        }
    }
    const buf = alloc.alloc(f32, rows * cols) catch return error.OutOfMemory;
    var off: usize = 0;
    for (names) |nm| {
        const v = table.get(nm).?;
        const r = v.dim(0);
        for (0..r) |i| {
            for (0..cols) |j| buf[(off + i) * cols + j] = v.valueAtF32(i * cols + j);
        }
        off += r;
    }
    return .{ .bytes = std.mem.sliceAsBytes(buf), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
}

fn loadSelfAttn(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8) LoadError!SelfAttn {
    const q = try name(alloc, "{s}q_proj.weight", .{prefix});
    const k = try name(alloc, "{s}k_proj.weight", .{prefix});
    const v = try name(alloc, "{s}v_proj.weight", .{prefix});
    return .{
        .qkv_w = try packStack(alloc, table, &.{ q, k, v }),
        .o_w = try common.loadView(table, try name(alloc, "{s}o_proj.weight", .{prefix})),
    };
}

fn loadCrossAttn(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8) LoadError!CrossAttn {
    const k = try name(alloc, "{s}k_proj.weight", .{prefix});
    const v = try name(alloc, "{s}v_proj.weight", .{prefix});
    return .{
        .q_w = try common.loadView(table, try name(alloc, "{s}q_proj.weight", .{prefix})),
        .kv_w = try packStack(alloc, table, &.{ k, v }),
        .o_w = try common.loadView(table, try name(alloc, "{s}o_proj.weight", .{prefix})),
    };
}

fn loadEncLayer(alloc: std.mem.Allocator, table: st.TensorTable, base: []const u8) LoadError!EncLayer {
    return .{
        .self_attn = try loadSelfAttn(alloc, table, try name(alloc, "{s}self_attn.", .{base})),
        .ln1_w = try common.loadF32(table, alloc, try name(alloc, "{s}input_layernorm.weight", .{base})),
        .ln2_w = try common.loadF32(table, alloc, try name(alloc, "{s}post_attention_layernorm.weight", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}mlp.fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}mlp.fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc2.bias", .{base})),
    };
}

fn loadDecLayer(alloc: std.mem.Allocator, table: st.TensorTable, base: []const u8) LoadError!DecLayer {
    return .{
        .self_attn = try loadSelfAttn(alloc, table, try name(alloc, "{s}self_attn.", .{base})),
        .cross_attn = try loadCrossAttn(alloc, table, try name(alloc, "{s}encoder_attn.", .{base})),
        .ln1_w = try common.loadF32(table, alloc, try name(alloc, "{s}input_layernorm.weight", .{base})),
        .ln2_w = try common.loadF32(table, alloc, try name(alloc, "{s}post_attention_layernorm.weight", .{base})),
        .ln3_w = try common.loadF32(table, alloc, try name(alloc, "{s}final_layernorm.weight", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}mlp.fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}mlp.fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc2.bias", .{base})),
    };
}

const RopeTable = struct { cos: []const f32, sin: []const f32 };

fn buildRope(alloc: std.mem.Allocator, max_pos: usize, rot_dim: usize, theta: f64) LoadError!RopeTable {
    if (rot_dim == 0 or rot_dim % 2 != 0) return error.InvalidConfig;
    const half = rot_dim / 2;
    const cos = alloc.alloc(f32, max_pos * half) catch return error.OutOfMemory;
    const sin = alloc.alloc(f32, max_pos * half) catch return error.OutOfMemory;
    for (0..max_pos) |pos| {
        for (0..half) |i| {
            const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(rot_dim)));
            const ang = @as(f64, @floatFromInt(pos)) * freq;
            cos[pos * half + i] = @floatCast(@cos(ang));
            sin[pos * half + i] = @floatCast(@sin(ang));
        }
    }
    return .{ .cos = cos, .sin = sin };
}

/// Streaming LayerNorm scale: transformers stores `gamma` with an implicit
/// +1.0 unit offset (normed * (gamma + 1)); fold the offset in at load so
/// the shared layerNormRows path applies it directly.
fn loadGammaPlus1(alloc: std.mem.Allocator, table: st.TensorTable, nm: []const u8) LoadError![]const f32 {
    const g = try common.loadF32(table, alloc, nm);
    const out = alloc.alloc(f32, g.len) catch return error.OutOfMemory;
    for (g, 0..) |v, i| out[i] = v + 1.0;
    return out;
}

fn loadEncLayerStreaming(alloc: std.mem.Allocator, table: st.TensorTable, base: []const u8) LoadError!EncLayer {
    return .{
        .self_attn = try loadSelfAttn(alloc, table, try name(alloc, "{s}self_attn.", .{base})),
        .ln1_w = try loadGammaPlus1(alloc, table, try name(alloc, "{s}input_layernorm.gamma", .{base})),
        .ln2_w = try loadGammaPlus1(alloc, table, try name(alloc, "{s}post_attention_layernorm.gamma", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}mlp.fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}mlp.fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc2.bias", .{base})),
    };
}

fn loadStreaming(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!MoonshineModel {
    const d: usize = cfg.d_model;
    {
        const emb = try common.loadView(table, "model.decoder.embed_tokens.weight");
        if (emb.dim(0) != cfg.vocab_size or emb.dim(1) != d) return error.DimensionMismatch;
        if (cfg.encoder_kv_heads != cfg.encoder_heads or cfg.decoder_kv_heads != cfg.decoder_heads) return error.UnsupportedFormat;
        const lin = try common.loadView(table, "model.encoder.embedder.linear.weight");
        if (lin.ndim != 2 or lin.dim(0) != d or lin.dim(1) != cfg.frame_len) return error.DimensionMismatch;
        const pe = try common.loadF32(table, alloc, "model.decoder.pos_emb.weight");
        if (pe.len == 0 or pe.len % d != 0) return error.DimensionMismatch;
    }
    const enc_layers = alloc.alloc(EncLayer, cfg.encoder_layers) catch return error.OutOfMemory;
    for (0..cfg.encoder_layers) |i| {
        enc_layers[i] = try loadEncLayerStreaming(alloc, table, try name(alloc, "model.encoder.layers.{d}.", .{i}));
    }
    const dec_layers = alloc.alloc(DecLayer, cfg.decoder_layers) catch return error.OutOfMemory;
    for (0..cfg.decoder_layers) |i| {
        dec_layers[i] = try loadDecLayer(alloc, table, try name(alloc, "model.decoder.layers.{d}.", .{i}));
    }
    const enc_head_dim = d / cfg.encoder_heads;
    const dec_head_dim = d / cfg.decoder_heads;
    const dec_rot_dim: usize = @intFromFloat(@as(f64, @floatFromInt(dec_head_dim)) * cfg.partial_rotary_factor);
    const dec_rope = try buildRope(alloc, cfg.max_position_embeddings, dec_rot_dim, cfg.rope_theta);
    const log_k = try common.loadF32(table, alloc, "model.encoder.embedder.comp.log_k");
    if (log_k.len != 1) return error.DimensionMismatch;
    return .{
        .cfg = cfg,
        .conv1_w = &.{},
        .conv2_w = &.{},
        .conv2_b = &.{},
        .conv3_w = &.{},
        .conv3_b = &.{},
        .gn_w = &.{},
        .gn_b = &.{},
        .enc_layers = enc_layers,
        .enc_ln_w = try loadGammaPlus1(alloc, table, "model.encoder.final_norm.gamma"),
        .dec_layers = dec_layers,
        .dec_ln_w = try common.loadF32(table, alloc, "model.decoder.norm.weight"),
        .embed = try common.loadView(table, "model.decoder.embed_tokens.weight"),
        .lm_head = try loadLmHead(table, cfg),
        .enc_head_dim = enc_head_dim,
        .dec_head_dim = dec_head_dim,
        .enc_rot_dim = dec_rot_dim,
        .dec_rot_dim = dec_rot_dim,
        .enc_cos = dec_rope.cos,
        .enc_sin = dec_rope.sin,
        .dec_cos = dec_rope.cos,
        .dec_sin = dec_rope.sin,
        .s_lin_w = try common.loadView(table, "model.encoder.embedder.linear.weight"),
        .s_lin_f32 = try common.loadF32(table, alloc, "model.encoder.embedder.linear.weight"),
        .s_log_k = log_k[0],
        .s_conv1_w = try common.loadF32(table, alloc, "model.encoder.embedder.conv1.weight"),
        .s_conv1_b = try common.loadF32(table, alloc, "model.encoder.embedder.conv1.bias"),
        .s_conv2_w = try common.loadF32(table, alloc, "model.encoder.embedder.conv2.weight"),
        .s_conv2_b = try common.loadF32(table, alloc, "model.encoder.embedder.conv2.bias"),
        .pos_emb = try common.loadF32(table, alloc, "model.decoder.pos_emb.weight"),
    };
}

fn loadLmHead(table: st.TensorTable, cfg: Cfg) LoadError!dt.TensorView {
    const head = common.loadViewOpt(table, "proj_out.weight") orelse return common.loadView(table, "model.decoder.embed_tokens.weight");
    if (head.ndim != 2 or head.dim(0) != cfg.vocab_size or head.dim(1) != cfg.d_model) return error.DimensionMismatch;
    return head;
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!MoonshineModel {
    if (cfg.streaming) return loadStreaming(alloc, table, cfg);
    const d: usize = cfg.d_model;
    {
        const c1 = try common.loadView(table, "model.encoder.conv1.weight");
        if (c1.dim(0) != d or c1.dim(1) != 1 or c1.dim(2) != 127) return error.DimensionMismatch;
        const emb = try common.loadView(table, "model.decoder.embed_tokens.weight");
        if (emb.dim(0) != cfg.vocab_size or emb.dim(1) != d) return error.DimensionMismatch;
        if (cfg.encoder_kv_heads != cfg.encoder_heads or cfg.decoder_kv_heads != cfg.decoder_heads) return error.UnsupportedFormat;
    }
    const enc_layers = alloc.alloc(EncLayer, cfg.encoder_layers) catch return error.OutOfMemory;
    for (0..cfg.encoder_layers) |i| {
        enc_layers[i] = try loadEncLayer(alloc, table, try name(alloc, "model.encoder.layers.{d}.", .{i}));
    }
    const dec_layers = alloc.alloc(DecLayer, cfg.decoder_layers) catch return error.OutOfMemory;
    for (0..cfg.decoder_layers) |i| {
        dec_layers[i] = try loadDecLayer(alloc, table, try name(alloc, "model.decoder.layers.{d}.", .{i}));
    }
    const enc_head_dim = d / cfg.encoder_heads;
    const dec_head_dim = d / cfg.decoder_heads;
    const enc_rot_dim: usize = @intFromFloat(@as(f64, @floatFromInt(enc_head_dim)) * cfg.partial_rotary_factor);
    const dec_rot_dim: usize = @intFromFloat(@as(f64, @floatFromInt(dec_head_dim)) * cfg.partial_rotary_factor);
    const max_pos: usize = cfg.max_position_embeddings;
    // Encoder positions can exceed the decoder's max_position_embeddings
    // (long audio), so size the RoPE tables for any 30 s segment.
    const rope_pos: usize = @max(max_pos, 4096);
    const enc_rope = try buildRope(alloc, rope_pos, enc_rot_dim, cfg.rope_theta);
    const dec_rope = try buildRope(alloc, rope_pos, dec_rot_dim, cfg.rope_theta);
    return .{
        .cfg = cfg,
        .conv1_w = try common.loadF32(table, alloc, "model.encoder.conv1.weight"),
        .conv2_w = try common.loadF32(table, alloc, "model.encoder.conv2.weight"),
        .conv2_b = try common.loadF32(table, alloc, "model.encoder.conv2.bias"),
        .conv3_w = try common.loadF32(table, alloc, "model.encoder.conv3.weight"),
        .conv3_b = try common.loadF32(table, alloc, "model.encoder.conv3.bias"),
        .gn_w = try common.loadF32(table, alloc, "model.encoder.groupnorm.weight"),
        .gn_b = try common.loadF32(table, alloc, "model.encoder.groupnorm.bias"),
        .enc_layers = enc_layers,
        .enc_ln_w = try common.loadF32(table, alloc, "model.encoder.layer_norm.weight"),
        .dec_layers = dec_layers,
        .dec_ln_w = try common.loadF32(table, alloc, "model.decoder.norm.weight"),
        .embed = try common.loadView(table, "model.decoder.embed_tokens.weight"),
        .lm_head = try loadLmHead(table, cfg),
        .enc_head_dim = enc_head_dim,
        .dec_head_dim = dec_head_dim,
        .enc_rot_dim = enc_rot_dim,
        .dec_rot_dim = dec_rot_dim,
        .enc_cos = enc_rope.cos,
        .enc_sin = enc_rope.sin,
        .dec_cos = dec_rope.cos,
        .dec_sin = dec_rope.sin,
    };
}

/// Interleaved (GPT-J style) partial RoPE on one head-sized slice.
fn ropeHead(v: []f32, pos: usize, rot_dim: usize, cos: []const f32, sin: []const f32) void {
    const half = rot_dim / 2;
    const row = pos * half;
    for (0..half) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        const c = cos[row + i];
        const s = sin[row + i];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
}

fn ropeHeads(x: []f32, t: usize, heads: usize, head_dim: usize, rot_dim: usize, cos: []const f32, sin: []const f32, pos_offset: usize) void {
    for (0..t) |tt| {
        const pos = pos_offset + tt;
        for (0..heads) |h| {
            ropeHead(x[tt * heads * head_dim + h * head_dim ..][0..rot_dim], pos, rot_dim, cos, sin);
        }
    }
}

fn expVec8Moon(x: @Vector(8, f32)) @Vector(8, f32) {
    const V = @Vector(8, f32);
    const c87: V = @splat(87.0);
    const xc = @min(@max(x, -c87), c87);
    const log2e: V = @splat(1.4426950408889634);
    const kf = @floor(xc * log2e + @as(V, @splat(0.5)));
    const ln2: V = @splat(0.6931471805599453);
    const r = xc - kf * ln2;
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
    const scale: V = @bitCast(bits);
    return p * scale;
}

/// In-place tanh (vectorized via exp) fused with sum/sumsq accumulation
/// in f64, for the encoder GroupNorm statistics.
fn tanhInPlaceStats(x: []f32, sum: *f64, sumsq: *f64) void {
    const V = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const ax = @abs(v);
        const e = expVec8Moon(@as(V, @splat(-2.0)) * ax);
        const t = (@as(V, @splat(1.0)) - e) / (@as(V, @splat(1.0)) + e);
        const signv: V = @select(f32, v < @as(V, @splat(0)), @as(V, @splat(-1.0)), @as(V, @splat(1.0)));
        const outv = signv * t;
        x[i..][0..8].* = outv;
        inline for (0..8) |k| {
            const fv: f64 = outv[k];
            sum.* += fv;
            sumsq.* += fv * fv;
        }
    }
    while (i < x.len) : (i += 1) {
        const fv: f64 = std.math.tanh(x[i]);
        x[i] = @floatCast(fv);
        sum.* += fv;
        sumsq.* += fv * fv;
    }
}

pub const EncOut = struct { data: []const f32, len: usize };

fn f32Bytes(x: []const f32) []const u8 {
    return std.mem.sliceAsBytes(x);
}

fn validF32Weight(w: dt.TensorView, rows: usize, cols: usize) bool {
    return w.dtype == .f32 and w.ndim >= 2 and w.dim(0) == rows and w.dim(1) == cols and w.bytes.len == rows * cols * 4;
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

fn tryMetalEncoder(self: *const MoonshineModel, alloc: std.mem.Allocator, x: []f32, frames: usize, d: usize, ff: usize) bool {
    if (!metal.supported or self.enc_layers.len == 0) { metal.logFallback("moonshine.encoder", "unsupported"); return false; }
    const heads: usize = self.cfg.encoder_heads;
    if (heads == 0 or d % heads != 0) { metal.logFallback("moonshine.encoder", "shape"); return false; }
    const wk = graphWeightKind(self.enc_layers[0].fc1_w) orelse {
        metal.logFallback("moonshine.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.MoonshineEncoderGraphLayer, self.enc_layers.len) catch return false;
    for (self.enc_layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.self_attn.qkv_w, 3 * d, d, wk.want) or !validGraphWeight(layer.self_attn.o_w, d, d, wk.want)) { metal.logFallback("moonshine.encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.fc1_w, ff, d, wk.want) or !validGraphWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("moonshine.encoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32Bytes(layer.ln1_w),
            .qkv_w = layer.self_attn.qkv_w.bytes,
            .o_w = layer.self_attn.o_w.bytes,
            .ln2_w = f32Bytes(layer.ln2_w),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32Bytes(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32Bytes(layer.fc2_b),
        };
    }
    const ok_enc = metal.moonshineEncoderGraph(
        alloc,
        x,
        glayers,
        f32Bytes(self.enc_ln_w),
        frames,
        d,
        heads,
        ff,
        self.enc_rot_dim,
        std.mem.sliceAsBytes(self.enc_cos),
        std.mem.sliceAsBytes(self.enc_sin),
        @floatCast(self.cfg.enc_eps),
        wk.kind,
    );
    if (!ok_enc) metal.logFallback("moonshine.encoder", "graph-failed");
    return ok_enc;
}

fn tryMetalStreamingEncoder(self: *const MoonshineModel, alloc: std.mem.Allocator, samples: []const f32, frames: usize, fl: usize, t2: usize, out: []f32) bool {
    if (!metal.supported or self.enc_layers.len == 0) { metal.logFallback("moonshine.streaming-encoder", "unsupported"); return false; }
    const d: usize = self.cfg.d_model;
    const ff: usize = self.cfg.intermediate;
    if (self.s_lin_f32.len != d * self.cfg.frame_len) { metal.logFallback("moonshine.streaming-encoder", "embedder-shape"); return false; }
    if (self.pos_emb.len < t2 * d) { metal.logFallback("moonshine.streaming-encoder", "pos-emb"); return false; }
    const wk = graphWeightKind(self.enc_layers[0].self_attn.qkv_w) orelse {
        metal.logFallback("moonshine.streaming-encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.MoonshineEncoderGraphLayer, self.enc_layers.len) catch return false;
    for (self.enc_layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.self_attn.qkv_w, 3 * d, d, wk.want) or !validGraphWeight(layer.self_attn.o_w, d, d, wk.want)) { metal.logFallback("moonshine.streaming-encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.fc1_w, ff, d, wk.want) or !validGraphWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("moonshine.streaming-encoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32Bytes(layer.ln1_w),
            .qkv_w = layer.self_attn.qkv_w.bytes,
            .o_w = layer.self_attn.o_w.bytes,
            .ln2_w = f32Bytes(layer.ln2_w),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32Bytes(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32Bytes(layer.fc2_b),
        };
    }
    const ok = metal.moonshineStreamingEncoderGraph(
        alloc,
        samples,
        glayers,
        f32Bytes(self.enc_ln_w),
        f32Bytes(self.s_lin_f32),
        f32Bytes(self.s_conv1_w),
        f32Bytes(self.s_conv1_b),
        f32Bytes(self.s_conv2_w),
        f32Bytes(self.s_conv2_b),
        f32Bytes(self.pos_emb),
        @exp(self.s_log_k),
        frames,
        fl,
        d,
        self.cfg.encoder_heads,
        ff,
        @floatCast(self.cfg.enc_eps),
        self.cfg.enc_window_left[0..self.enc_layers.len],
        self.cfg.enc_window_right[0..self.enc_layers.len],
        wk.kind,
        out,
    );
    if (!ok) metal.logFallback("moonshine.streaming-encoder", "graph-failed");
    return ok;
}

/// Streaming encoder: raw waveform -> 80-sample frames -> per-frame CMVN
/// -> asinh(exp(log_k) * x) -> linear -> silu -> causal conv1 (s2) -> silu
/// -> causal conv2 (s2) -> transformer layers with per-layer sliding
/// window attention (no RoPE) -> final gamma LayerNorm -> + pos_emb.
/// Mirrors transformers MoonshineStreamingEncoderEmbedder/Encoder and the
/// pos_emb addition in MoonshineStreamingDecoder.forward.
/// Streaming-checkpoint encoder (pub so tests can check the tail frame mask).
pub fn encodeStreaming(self: *const MoonshineModel, alloc: std.mem.Allocator, samples: []const f32, threads: u32) LoadError!EncOut {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const H: usize = cfg.encoder_heads;
    const dh = self.enc_head_dim;
    const ff: usize = cfg.intermediate;
    const th: usize = threads;
    const fl: usize = cfg.frame_len;
    if (fl == 0 or samples.len == 0) return error.DimensionMismatch;
    if (self.s_conv1_w.len != 2 * d * d * 5 or self.s_conv2_w.len != d * 2 * d * 5) return error.DimensionMismatch;
    const frames = (samples.len + fl - 1) / fl;
    if (frames == 0) return error.DimensionMismatch;
    const t1 = (frames - 1) / 2 + 1;
    const t2 = (t1 - 1) / 2 + 1;
    {
        const metal_out = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
        if (tryMetalStreamingEncoder(self, alloc, samples, frames, fl, t2, metal_out)) {
            return .{ .data = metal_out, .len = t2 };
        }
    }
    // Frame CMVN + asinh compression, in place over a zero-padded copy.
    const fx = alloc.alloc(f32, frames * fl) catch return error.OutOfMemory;
    @memcpy(fx[0..samples.len], samples);
    if (frames * fl > samples.len) @memset(fx[samples.len..], 0);
    const comp_k: f32 = @exp(self.s_log_k);
    for (0..frames) |t| {
        const fr = fx[t * fl ..][0..fl];
        var mean: f32 = 0;
        for (fr) |v| mean += v;
        mean /= @floatFromInt(fl);
        var ss: f32 = 0;
        for (fr) |*v| {
            v.* -= mean;
            ss += v.* * v.*;
        }
        const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(fl)) + 1e-6);
        for (fr) |*v| v.* = std.math.asinh(comp_k * (v.* * inv));
    }
    // linear (no bias) -> silu, still frame-major [frames][d].
    const hbuf = alloc.alloc(f32, frames * d) catch return error.OutOfMemory;
    dispatch.matMulPar(fx, fl, d, self.s_lin_w, null, hbuf, th);
    dispatch.siluInPlace(hbuf);
    // The HF processor pads only the trailing partial frame, and its input
    // padding mask zeroes that frame's embedding before the convolutions.
    if (samples.len % fl != 0) @memset(hbuf[(frames - 1) * d ..][0..d], 0);
    // Transpose to channel-major for the causal convs.
    const ct = alloc.alloc(f32, d * frames) catch return error.OutOfMemory;
    for (0..frames) |t| {
        for (0..d) |c| ct[c * frames + t] = hbuf[t * d + c];
    }
    const c1 = alloc.alloc(f32, 2 * d * t1) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c1, ct, self.s_conv1_w, d, 2 * d, frames, 5, 2, 4, self.s_conv1_b, t1, th);
    dispatch.siluInPlace(c1);
    const c2 = alloc.alloc(f32, d * t2) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c2, c1, self.s_conv2_w, 2 * d, d, t1, 5, 2, 4, self.s_conv2_b, t2, th);
    const x = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
    for (0..t2) |t| {
        for (0..d) |j| x[t * d + j] = c2[j * t2 + t];
    }
    // Transformer layers: LN(gamma+1) -> sliding-window MHA (no RoPE,
    // no biases) -> residual -> LN -> GELU MLP -> residual.
    const hn = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
    const qkv = alloc.alloc(f32, t2 * 3 * d) catch return error.OutOfMemory;
    const abuf = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
    const tmp = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
    const fbuf = alloc.alloc(f32, t2 * ff) catch return error.OutOfMemory;
    const scores = alloc.alloc(f32, t2) catch return error.OutOfMemory;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const T = t2;
    for (self.enc_layers, 0..) |*layer, li| {
        const win_l: usize = cfg.enc_window_left[li];
        const win_r: usize = cfg.enc_window_right[li];
        dispatch.layerNormRows(hn, x, layer.ln1_w, null, @floatCast(cfg.enc_eps), d, th);
        dispatch.matMulPar(hn, d, 3 * d, layer.self_attn.qkv_w, null, qkv, th);
        @memset(abuf, 0);
        for (0..H) |h| {
            const boff = h * dh;
            for (0..T) |t| {
                const klo: usize = if (win_l == 0) t + 1 else if (t + 1 > win_l) t + 1 - win_l else 0;
                const khi: usize = if (win_r == 0) t else @min(t + win_r - 1, T - 1);
                const nk = khi - klo + 1;
                const sc = scores[0..nk];
                const qseg = qkv[t * 3 * d + boff ..][0..dh];
                for (0..nk) |ki| {
                    const kk = klo + ki;
                    const kseg = qkv[kk * 3 * d + d + boff ..][0..dh];
                    sc[ki] = dispatch.dotF32(qseg, kseg) * scale;
                }
                dispatch.softmaxInPlace(sc);
                const oseg = abuf[t * d + boff ..][0..dh];
                for (0..nk) |ki| {
                    const kk = klo + ki;
                    const vseg = qkv[kk * 3 * d + 2 * d + boff ..][0..dh];
                    const wgt = sc[ki];
                    for (0..dh) |j| oseg[j] += wgt * vseg[j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.self_attn.o_w, null, tmp, th);
        dispatch.addInPlace(x, tmp);
        dispatch.layerNormRows(hn, x, layer.ln2_w, null, @floatCast(cfg.enc_eps), d, th);
        dispatch.matMulPar(hn, d, ff, layer.fc1_w, layer.fc1_b, fbuf, th);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d, layer.fc2_w, layer.fc2_b, tmp, th);
        dispatch.addInPlace(x, tmp);
    }
    const ln_out = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    dispatch.layerNormRows(ln_out, x, self.enc_ln_w, null, @floatCast(cfg.enc_eps), d, th);
    // Decoder-side learned encoder position embedding (added by the
    // reference decoder before cross-attention; equivalent here).
    const pe_rows = self.pos_emb.len / d;
    if (T > pe_rows) return error.DimensionMismatch;
    for (0..T * d) |i| ln_out[i] += self.pos_emb[i];
    return .{ .data = ln_out, .len = T };
}

fn encode(self: *const MoonshineModel, alloc: std.mem.Allocator, samples: []const f32, threads: u32) LoadError!EncOut {
    if (self.cfg.streaming) return encodeStreaming(self, alloc, samples, threads);
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const H: usize = cfg.encoder_heads;
    const dh = self.enc_head_dim;
    const ff: usize = cfg.intermediate;
    const th: usize = threads;
    if (samples.len < 127) return error.DimensionMismatch;
    const t1 = (samples.len - 127) / 64 + 1;
    if (t1 < 7) return error.DimensionMismatch;
    const t2 = (t1 - 7) / 3 + 1;
    if (t2 < 3) return error.DimensionMismatch;
    const T = (t2 - 3) / 2 + 1;

    // conv1 (no bias) -> tanh -> GroupNorm(1 group, over channels and time)
    const c1 = alloc.alloc(f32, d * t1) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c1, samples, self.conv1_w, 1, d, samples.len, 127, 64, 0, null, t1, th);
    {
        var sum: f64 = 0;
        var sumsq: f64 = 0;
        tanhInPlaceStats(c1, &sum, &sumsq);
        const n: f64 = @floatFromInt(c1.len);
        const mean64 = sum / n;
        const mean: f32 = @floatCast(mean64);
        const varr = @max(sumsq / n - mean64 * mean64, 0);
        const inv: f32 = @floatCast(1.0 / @sqrt(varr + cfg.enc_eps));
        for (0..d) |c| {
            const scale = inv * self.gn_w[c];
            const shift = self.gn_b[c] - mean * scale;
            for (0..t1) |t| c1[c * t1 + t] = c1[c * t1 + t] * scale + shift;
        }
    }
    const c2 = alloc.alloc(f32, 2 * d * t2) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c2, c1, self.conv2_w, d, 2 * d, t1, 7, 3, 0, self.conv2_b, t2, th);
    dispatch.geluInPlace(c2);
    const c3 = alloc.alloc(f32, d * T) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c3, c2, self.conv3_w, 2 * d, d, t2, 3, 2, 0, self.conv3_b, T, th);
    dispatch.geluInPlace(c3);
    const x = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    for (0..T) |t| {
        for (0..d) |j| x[t * d + j] = c3[j * T + t];
    }
    if (tryMetalEncoder(self, alloc, x, T, d, ff)) return .{ .data = x, .len = T };

    const hbuf = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    const qkv = alloc.alloc(f32, T * 3 * d) catch return error.OutOfMemory;
    const abuf = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    const tmp = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    const fbuf = alloc.alloc(f32, T * ff) catch return error.OutOfMemory;
    const qpack = alloc.alloc(f32, H * T * dh) catch return error.OutOfMemory;
    const kpack = alloc.alloc(f32, H * T * dh) catch return error.OutOfMemory;
    const vpack = alloc.alloc(f32, H * T * dh) catch return error.OutOfMemory;
    const scores = alloc.alloc(f32, H * T * T) catch return error.OutOfMemory;
    const out_h = alloc.alloc(f32, H * T * dh) catch return error.OutOfMemory;
    const vt = alloc.alloc(f32, H * dh * T) catch return error.OutOfMemory;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const AttnCtx = struct {
        qkv: []f32,
        abuf: []f32,
        qpack: []f32,
        kpack: []f32,
        vpack: []f32,
        scores: []f32,
        out_h: []f32,
        vt: []f32,
        T: usize,
        d: usize,
        dh: usize,
        scale: f32,
        fn run(ctx: *@This(), h: usize) void {
            const Tn = ctx.T;
            const dn = ctx.d;
            const dhn = ctx.dh;
            const qp = ctx.qpack[h * Tn * dhn ..][0 .. Tn * dhn];
            const kp = ctx.kpack[h * Tn * dhn ..][0 .. Tn * dhn];
            const vp = ctx.vpack[h * Tn * dhn ..][0 .. Tn * dhn];
            const sc = ctx.scores[h * Tn * Tn ..][0 .. Tn * Tn];
            const oh = ctx.out_h[h * Tn * dhn ..][0 .. Tn * dhn];
            const vth = ctx.vt[h * dhn * Tn ..][0 .. dhn * Tn];
            for (0..Tn) |t| {
                for (0..dhn) |j| {
                    qp[t * dhn + j] = ctx.qkv[t * 3 * dn + h * dhn + j] * ctx.scale;
                    kp[t * dhn + j] = ctx.qkv[t * 3 * dn + dn + h * dhn + j];
                    vp[t * dhn + j] = ctx.qkv[t * 3 * dn + 2 * dn + h * dhn + j];
                }
            }
            const kview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(kp), .dtype = .f32, .shape = .{ Tn, dhn, 0, 0 }, .ndim = 2 };
            for (0..Tn) |t| {
                for (0..dhn) |j| vth[j * Tn + t] = vp[t * dhn + j];
            }
            const vview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vth), .dtype = .f32, .shape = .{ dhn, Tn, 0, 0 }, .ndim = 2 };
            // Tile over queries so the [QT,T] scores block stays in L1/L2
            // across softmax and the AV GEMM instead of round-tripping a
            // full [T,T] scores matrix through L3.
            const QT: usize = 32;
            var q0: usize = 0;
            while (q0 < Tn) : (q0 += QT) {
                const qt = @min(QT, Tn - q0);
                const sc_tile = sc[0 .. qt * Tn];
                dispatch.matMulParDynamic(qp[q0 * dhn ..][0 .. qt * dhn], dhn, Tn, kview, null, sc_tile, 1);
                dispatch.softmaxRowsPar(sc_tile, Tn, 1);
                dispatch.matMulParDynamic(sc_tile, Tn, dhn, vview, null, oh[q0 * dhn ..][0 .. qt * dhn], 1);
            }
            for (0..Tn) |t| {
                for (0..dhn) |j| ctx.abuf[t * dn + h * dhn + j] = oh[t * dhn + j];
            }
        }
    };
    var actx = AttnCtx{
        .qkv = qkv,
        .abuf = abuf,
        .qpack = qpack,
        .kpack = kpack,
        .vpack = vpack,
        .scores = scores,
        .out_h = out_h,
        .vt = vt,
        .T = T,
        .d = d,
        .dh = dh,
        .scale = scale,
    };

    for (self.enc_layers) |*layer| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, null, @floatCast(cfg.enc_eps), d, th);
        dispatch.matMulPar(hbuf, d, 3 * d, layer.self_attn.qkv_w, null, qkv, th);
        for (0..T) |t| {
            ropeHeads(qkv[t * 3 * d ..][0..d], 1, H, dh, self.enc_rot_dim, self.enc_cos, self.enc_sin, t);
            ropeHeads(qkv[t * 3 * d + d ..][0..d], 1, H, dh, self.enc_rot_dim, self.enc_cos, self.enc_sin, t);
        }
        actx.qkv = qkv;
        actx.abuf = abuf;
        pool.parRows(AttnCtx, &actx, H, th, AttnCtx.run);
        dispatch.matMulPar(abuf, d, d, layer.self_attn.o_w, null, tmp, th);
        dispatch.addInPlace(x, tmp);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, null, @floatCast(cfg.enc_eps), d, th);
        dispatch.matMulPar(hbuf, d, ff, layer.fc1_w, layer.fc1_b, fbuf, th);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d, layer.fc2_w, layer.fc2_b, tmp, th);
        dispatch.addInPlace(x, tmp);
    }
    const ln_out = alloc.alloc(f32, T * d) catch return error.OutOfMemory;
    dispatch.layerNormRows(ln_out, x, self.enc_ln_w, null, @floatCast(cfg.enc_eps), d, th);
    return .{ .data = ln_out, .len = T };
}

const AttnVec = @Vector(8, f32);

fn loadVec8Pad(row: []const f32, off: usize, dh: usize) AttnVec {
    if (off + 8 <= dh) return row[off..][0..8].*;
    var v: AttnVec = @splat(0);
    inline for (0..8) |i| {
        if (off + i < dh) v[i] = row[off + i];
    }
    return v;
}

fn loadVec8C(row: []const f32, comptime off: usize, comptime DH: usize) AttnVec {
    if (off + 8 <= DH) return row[off..][0..8].*;
    var v: AttnVec = @splat(0);
    inline for (0..8) |i| {
        if (off + i < DH) v[i] = row[off + i];
    }
    return v;
}

fn storeVec8C(seg: []f32, comptime off: usize, comptime DH: usize, v: AttnVec) void {
    if (off + 8 <= DH) {
        seg[off..][0..8].* = v;
        return;
    }
    inline for (0..8) |i| {
        if (off + i < DH) seg[off + i] = v[i];
    }
}

/// Comptime head-dim version (same unrolled register code as
/// common.attentionDH, but over per-head-packed KV rows).
fn attentionPackedDH(comptime DH: usize, out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tk: usize, hstride: usize, heads: usize, scores: []f32) void {
    const NV = (DH + 7) / 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(DH)));
    for (0..heads) |h| {
        const qseg = q[h * DH ..][0..DH];
        const kh = kk[h * hstride * DH ..][0 .. tk * DH];
        const vh = vv[h * hstride * DH ..][0 .. tk * DH];
        var qv: [NV]AttnVec = undefined;
        inline for (0..NV) |b| qv[b] = loadVec8C(qseg, b * 8, DH);
        for (0..tk) |s| {
            const krow = kh[s * DH ..][0..DH];
            var accv: [NV]AttnVec = undefined;
            inline for (&accv) |*a| a.* = @splat(0);
            inline for (0..NV) |b| accv[b] = @mulAdd(AttnVec, qv[b], loadVec8C(krow, b * 8, DH), accv[b]);
            var tot: AttnVec = accv[0];
            inline for (1..NV) |b| tot += accv[b];
            scores[s] = @reduce(.Add, tot) * scale;
        }
        dispatch.softmaxInPlace(scores[0..tk]);
        var acc: [NV]AttnVec = undefined;
        inline for (&acc) |*a| a.* = @splat(0);
        for (0..tk) |s| {
            const wv: AttnVec = @splat(scores[s]);
            const vs = vh[s * DH ..][0..DH];
            inline for (0..NV) |b| acc[b] = @mulAdd(AttnVec, wv, loadVec8C(vs, b * 8, DH), acc[b]);
        }
        const oseg = out[h * DH ..][0..DH];
        inline for (0..NV) |b| storeVec8C(oseg, b * 8, DH, acc[b]);
    }
}

/// Single-query attention over per-head-packed KV: kk/vv layout is
/// [head][time][dh] (contiguous per head) instead of common.attention's
/// [time][head*dh]. Same per-lane accumulation order as
/// common.attentionDH, so scores/values match it bit-for-bit on the
/// vector path; reads are sequential per head.
fn attentionPacked(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tk: usize, hstride: usize, heads: usize, dh: usize, scores: []f32) void {
    switch (dh) {
        16 => {
            attentionPackedDH(16, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        24 => {
            attentionPackedDH(24, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        32 => {
            attentionPackedDH(32, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        36 => {
            attentionPackedDH(36, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        40 => {
            attentionPackedDH(40, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        48 => {
            attentionPackedDH(48, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        52 => {
            attentionPackedDH(52, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        56 => {
            attentionPackedDH(56, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        64 => {
            attentionPackedDH(64, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        72 => {
            attentionPackedDH(72, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        80 => {
            attentionPackedDH(80, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        96 => {
            attentionPackedDH(96, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        128 => {
            attentionPackedDH(128, out, q, kk, vv, tk, hstride, heads, scores);
            return;
        },
        else => {},
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    if (dh > 128) {
        for (0..heads) |h| {
            const qseg = q[h * dh ..][0..dh];
            const kh = kk[h * hstride * dh ..][0 .. tk * dh];
            const vh = vv[h * hstride * dh ..][0 .. tk * dh];
            for (0..tk) |s| {
                var acc: f32 = 0;
                for (0..dh) |j| acc += qseg[j] * kh[s * dh + j];
                scores[s] = acc * scale;
            }
            dispatch.softmaxInPlace(scores[0..tk]);
            const oseg = out[h * dh ..][0..dh];
            @memset(oseg, 0);
            for (0..tk) |s| {
                const w = scores[s];
                for (0..dh) |j| oseg[j] += w * vh[s * dh + j];
            }
        }
        return;
    }
    const NV = (dh + 7) / 8;
    for (0..heads) |h| {
        const qseg = q[h * dh ..][0..dh];
        const kh = kk[h * hstride * dh ..][0 .. tk * dh];
        const vh = vv[h * hstride * dh ..][0 .. tk * dh];
        var qv: [16]AttnVec = undefined;
        for (0..NV) |b| qv[b] = loadVec8Pad(qseg, b * 8, dh);
        for (0..tk) |s| {
            const krow = kh[s * dh ..][0..dh];
            var accv: [16]AttnVec = undefined;
            for (0..NV) |b| accv[b] = @splat(0);
            for (0..NV) |b| accv[b] = @mulAdd(AttnVec, qv[b], loadVec8Pad(krow, b * 8, dh), accv[b]);
            var tot: AttnVec = accv[0];
            for (1..NV) |b| tot += accv[b];
            scores[s] = @reduce(.Add, tot) * scale;
        }
        dispatch.softmaxInPlace(scores[0..tk]);
        var acc: [16]AttnVec = undefined;
        for (0..NV) |b| acc[b] = @splat(0);
        for (0..tk) |s| {
            const wv: AttnVec = @splat(scores[s]);
            const vs = vh[s * dh ..][0..dh];
            for (0..NV) |b| acc[b] = @mulAdd(AttnVec, wv, loadVec8Pad(vs, b * 8, dh), acc[b]);
        }
        const oseg = out[h * dh ..][0..dh];
        for (0..NV) |b| {
            if (b * 8 + 8 <= dh) {
                oseg[b * 8 ..][0..8].* = acc[b];
            } else {
                inline for (0..8) |i| {
                    if (b * 8 + i < dh) oseg[b * 8 + i] = acc[b][i];
                }
            }
        }
    }
}

const MvCtx = struct {
    w: []const f32,
    cols: usize,
    x: []const f32,
    bias: ?[]const f32,
    out: []f32,
};

fn mvRow(ctx: *MvCtx, row: usize) void {
    var v = dispatch.dotF32(ctx.w[row * ctx.cols ..][0..ctx.cols], ctx.x);
    if (ctx.bias) |b| v += b[row];
    ctx.out[row] = v;
}

fn mvRange(w: []const f32, cols: usize, x: []const f32, bias: ?[]const f32, out: []f32, begin: usize, end: usize) void {
    var ctx = MvCtx{ .w = w, .cols = cols, .x = x, .bias = bias, .out = out };
    for (begin..end) |row| mvRow(&ctx, row);
}

/// Persistent single helper thread used to parallelize decoder GEMVs
/// for 2-3-thread segments (the inner thread count the engine gives
/// each parallel chunk of >30s audio). Inside a chunk worker,
/// pool.parRows falls back to spawn-per-call, whose overhead exceeds
/// the ~35us serial time of these small GEMVs (measured slower);
/// one long-lived helper synchronized by atomics costs ~1-2us per
/// call instead. Payload fields are written by the main thread
/// before the release-store of job_gen and read by the helper after
/// its acquire-load, so no locks are needed.
const GemvHelper = struct {
    // u32 counters: std.atomic.Value(u64) does not compile on wasm32,
    // and a single job is outstanding at a time, so equality-wait on a
    // wrapping u32 generation is safe.
    job_gen: std.atomic.Value(u32) = .init(0),
    job_done: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(bool) = .init(false),
    w: []const f32 = &.{},
    cols: usize = 0,
    x: []const f32 = &.{},
    bias: ?[]const f32 = null,
    out: []f32 = &.{},
    row_begin: usize = 0,
    row_end: usize = 0,

    fn run(self: *GemvHelper) void {
        var seen: u32 = 0;
        var spins: usize = 0;
        while (true) {
            const gen = self.job_gen.load(.acquire);
            if (gen == seen) {
                if (self.shutdown.load(.acquire)) return;
                std.atomic.spinLoopHint();
                spins += 1;
                if (spins >= 4096) {
                    spins = 0;
                    if (comptime pool.supports_threads) std.Thread.yield() catch {};
                }
                continue;
            }
            seen = gen;
            var ctx = MvCtx{ .w = self.w, .cols = self.cols, .x = self.x, .bias = self.bias, .out = self.out };
            for (self.row_begin..self.row_end) |row| mvRow(&ctx, row);
            self.job_done.store(gen, .release);
        }
    }

    fn begin(self: *GemvHelper, w: []const f32, cols: usize, x: []const f32, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize) u32 {
        self.w = w;
        self.cols = cols;
        self.x = x;
        self.bias = bias;
        self.out = out;
        self.row_begin = row_begin;
        self.row_end = row_end;
        const gen = self.job_gen.load(.monotonic) +% 1;
        self.job_gen.store(gen, .release);
        return gen;
    }

    fn wait(self: *GemvHelper, gen: u32) void {
        var spins: usize = 0;
        while (self.job_done.load(.acquire) != gen) {
            std.atomic.spinLoopHint();
            spins += 1;
            if (spins >= 4096) {
                spins = 0;
                if (comptime pool.supports_threads) std.Thread.yield() catch {};
            }
        }
    }

    fn stop(self: *GemvHelper, handle: std.Thread) void {
        self.shutdown.store(true, .release);
        if (comptime pool.supports_threads) handle.join();
    }
};

/// Decoder GEMV with explicit row parallelism. dispatch.matVec runs
/// serially below 2^21 work, which covers every per-step projection
/// except the logits; here rows split across threads whenever the
/// work is large enough to amortize synchronization.
/// Per-row dots use the same kernel/order as dispatch.matVecRowFn,
/// so results are identical regardless of thread count.
///
/// >=4 threads/segment: pool.parRows over rows (persistent pool on
/// the top-level thread). 2-3 threads: split rows between the
/// caller and the persistent GemvHelper.
fn matVecDec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32, threads: usize, helper: ?*GemvHelper) void {
    if (threads <= 1 or w.dtype != .f32) {
        dispatch.matVec(w, x, bias, out, threads);
        return;
    }
    const rows = w.dim(0);
    const cols = w.dim(1);
    const work = @as(u128, rows) * @as(u128, cols);
    if (work < (1 << 16) or rows < 2 or x.len < cols or @intFromPtr(w.bytes.ptr) % 4 != 0) {
        dispatch.matVec(w, x, bias, out, threads);
        return;
    }
    const wf: []const f32 = @ptrCast(@alignCast(w.bytes[0 .. rows * cols * 4]));
    if (threads >= 4) {
        var ctx = MvCtx{ .w = wf, .cols = cols, .x = x[0..cols], .bias = bias, .out = out };
        pool.parRows(MvCtx, &ctx, rows, threads, mvRow);
        return;
    }
    if (helper) |hp| {
        const split = rows / 2;
        const gen = hp.begin(wf, cols, x[0..cols], bias, out, split, rows);
        mvRange(wf, cols, x[0..cols], bias, out, 0, split);
        hp.wait(gen);
        return;
    }
    dispatch.matVec(w, x, bias, out, threads);
}

const DecState = struct {
    self_k: []f32,
    self_v: []f32,
    cross_k: []f32,
    cross_v: []f32,
    gpu: ?metal.DecoderBuffers = null,
    pos: usize = 0,
};

const DecWs = struct {
    x: []f32,
    h: []f32,
    qkv: []f32,
    att: []f32,
    q: []f32,
    tmp: []f32,
    fbuf: []f32,
    scores: []f32,
};

fn tryMetalDecoderStep(self: *const MoonshineModel, alloc: std.mem.Allocator, stt: *DecState, enc_len: usize, x: []const f32, logits: []f32) bool {
    if (!metal.supported or self.dec_layers.len == 0) { metal.logFallback("moonshine.decoder", "unsupported"); return false; }
    const d: usize = self.cfg.d_model;
    const ff: usize = self.cfg.intermediate;
    const heads: usize = self.cfg.decoder_heads;
    const max_pos: usize = self.cfg.max_position_embeddings;
    if (heads == 0 or d % heads != 0 or x.len != d) { metal.logFallback("moonshine.decoder", "shape"); return false; }
    const wk = graphWeightKind(self.dec_layers[0].fc1_w) orelse {
        metal.logFallback("moonshine.decoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.MoonshineDecoderGraphLayer, self.dec_layers.len) catch return false;
    for (self.dec_layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.self_attn.qkv_w, 3 * d, d, wk.want) or !validGraphWeight(layer.self_attn.o_w, d, d, wk.want)) { metal.logFallback("moonshine.decoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.cross_attn.q_w, d, d, wk.want) or !validGraphWeight(layer.cross_attn.o_w, d, d, wk.want)) { metal.logFallback("moonshine.decoder", "cross-weight"); return false; }
        if (!validGraphWeight(layer.fc1_w, 2 * ff, d, wk.want) or !validGraphWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("moonshine.decoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32Bytes(layer.ln1_w),
            .qkv_w = layer.self_attn.qkv_w.bytes,
            .o_w = layer.self_attn.o_w.bytes,
            .ln2_w = f32Bytes(layer.ln2_w),
            .cross_q_w = layer.cross_attn.q_w.bytes,
            .cross_o_w = layer.cross_attn.o_w.bytes,
            .ln3_w = f32Bytes(layer.ln3_w),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32Bytes(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32Bytes(layer.fc2_b),
        };
    }
    if (!validGraphWeight(self.lm_head, logits.len, d, wk.want)) { metal.logFallback("moonshine.decoder", "head-weight"); return false; }
    const ok_dec = metal.moonshineDecoderStepGraph(
        alloc,
        x,
        glayers,
        f32Bytes(self.dec_ln_w),
        self.lm_head.bytes,
        stt.gpu orelse return false,
        stt.self_k,
        stt.self_v,
        enc_len,
        max_pos,
        stt.pos,
        d,
        heads,
        ff,
        self.dec_rot_dim,
        std.mem.sliceAsBytes(self.dec_cos),
        std.mem.sliceAsBytes(self.dec_sin),
        @floatCast(self.cfg.dec_eps),
        logits,
        wk.kind,
    );
    if (!ok_dec) metal.logFallback("moonshine.decoder", "graph-failed");
    return ok_dec;
}

fn decStep(
    self: *const MoonshineModel,
    alloc: std.mem.Allocator,
    ws: DecWs,
    stt: *DecState,
    enc_len: usize,
    token: u32,
    logits: []f32,
    threads: u32,
    helper: ?*GemvHelper,
) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const H: usize = cfg.decoder_heads;
    const dh = self.dec_head_dim;
    const ff: usize = cfg.intermediate;
    const th: usize = threads;
    const pos = stt.pos;
    const max_pos: usize = cfg.max_position_embeddings;
    if (pos >= max_pos) return error.DimensionMismatch;
    const x = ws.x;
    const h = ws.h;
    const qkv = ws.qkv;
    const att = ws.att;
    const q = ws.q;
    const tmp = ws.tmp;
    const fbuf = ws.fbuf;
    const scores = ws.scores;
    dispatch.copyRow(x, self.embed, token);
    const metal_decoder_done = tryMetalDecoderStep(self, alloc, stt, enc_len, x, logits);
    for (self.dec_layers, 0..) |*layer, li| {
        if (metal_decoder_done) break;
        dispatch.layerNorm(h, x, layer.ln1_w, null, @floatCast(cfg.dec_eps));
        matVecDec(layer.self_attn.qkv_w, h, null, qkv, th, helper);
        @memcpy(q, qkv[0..d]);
        ropeHeads(q, 1, H, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        ropeHeads(qkv[d .. 2 * d], 1, H, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        for (0..H) |hh| {
            @memcpy(stt.self_k[((li * H + hh) * max_pos + pos) * dh ..][0..dh], qkv[d + hh * dh ..][0..dh]);
            @memcpy(stt.self_v[((li * H + hh) * max_pos + pos) * dh ..][0..dh], qkv[2 * d + hh * dh ..][0..dh]);
        }
        const tk = pos + 1;
        const sk = stt.self_k[li * max_pos * d ..][0 .. H * max_pos * dh];
        const sv = stt.self_v[li * max_pos * d ..][0 .. H * max_pos * dh];
        attentionPacked(att, q, sk, sv, tk, max_pos, H, dh, scores);
        matVecDec(layer.self_attn.o_w, att, null, tmp, th, helper);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln2_w, null, @floatCast(cfg.dec_eps));
        matVecDec(layer.cross_attn.q_w, h, null, q, th, helper);
        const ck = stt.cross_k[li * enc_len * d ..][0 .. enc_len * d];
        const cv = stt.cross_v[li * enc_len * d ..][0 .. enc_len * d];
        attentionPacked(att, q, ck, cv, enc_len, enc_len, H, dh, scores);
        matVecDec(layer.cross_attn.o_w, att, null, tmp, th, helper);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln3_w, null, @floatCast(cfg.dec_eps));
        matVecDec(layer.fc1_w, h, layer.fc1_b, fbuf, th, helper);
        for (0..ff) |j| {
            const gate = fbuf[ff + j];
            fbuf[j] = (fbuf[j]) * (gate / (1.0 + @exp(-gate)));
        }
        matVecDec(layer.fc2_w, fbuf[0..ff], layer.fc2_b, tmp, th, helper);
        dispatch.addInPlace(x, tmp);
    }
    if (!metal_decoder_done) {
        dispatch.layerNorm(x, x, self.dec_ln_w, null, @floatCast(cfg.dec_eps));
        matVecDec(self.lm_head, x, null, logits, th, helper);
    }
    stt.pos = pos + 1;
}

pub fn transcribe(
    self: *const MoonshineModel,
    alloc: std.mem.Allocator,
    samples: []const f32,
    params: common.DecodeParams,
) LoadError![]const u32 {
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    const t_prev: i128 = if (params.debug_dump and params.io != null) nowNs(params.io.?) else 0;
    const enc = try encode(self, alloc, samples, params.threads);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] moonshine encode {d:.2}ms ({d} frames)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, enc.len });
        return decodeEnc(self, alloc, enc, params, tn);
    }
    return decodeEnc(self, alloc, enc, params, t_prev);
}

/// Greedy-decode from encoder output (`enc.data` is [enc.len][d_model], after
/// the streaming variant's pos_emb). Shared by offline `transcribe` and the
/// incremental stream session so both run the identical decoder.
pub fn decodeEnc(
    self: *const MoonshineModel,
    alloc: std.mem.Allocator,
    enc: EncOut,
    params: common.DecodeParams,
    t_prev_in: i128,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const max_pos: usize = cfg.max_position_embeddings;
    const t_prev = t_prev_in;
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    if (enc.len == 0) return &.{};

    var stt = DecState{
        .self_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * d) catch return error.OutOfMemory,
        .self_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * d) catch return error.OutOfMemory,
        .cross_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * d) catch return error.OutOfMemory,
        .cross_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * d) catch return error.OutOfMemory,
    };
    stt.gpu = metal.createDecoderBuffers(alloc, stt.cross_k.len * 4, stt.self_k.len * 4);
    defer if (stt.gpu) |bufs| metal.releaseDecoderBuffers(bufs);
    for (self.dec_layers, 0..) |*layer, li| {
        const kv = alloc.alloc(f32, enc.len * 2 * d) catch return error.OutOfMemory;
        dispatch.matMulPar(enc.data, d, 2 * d, layer.cross_attn.kv_w, null, kv, params.threads);
        const ck = stt.cross_k[li * enc.len * d ..][0 .. enc.len * d];
        const cv = stt.cross_v[li * enc.len * d ..][0 .. enc.len * d];
        const dh2 = self.dec_head_dim;
        const H2: usize = cfg.decoder_heads;
        for (0..enc.len) |t| {
            for (0..H2) |hh| {
                @memcpy(ck[(hh * enc.len + t) * dh2 ..][0..dh2], kv[t * 2 * d + hh * dh2 ..][0..dh2]);
                @memcpy(cv[(hh * enc.len + t) * dh2 ..][0..dh2], kv[t * 2 * d + d + hh * dh2 ..][0..dh2]);
            }
        }
    }
    if (stt.gpu) |bufs| {
        const gk = alloc.alloc(f32, stt.cross_k.len) catch return error.OutOfMemory;
        const gv = alloc.alloc(f32, stt.cross_v.len) catch return error.OutOfMemory;
        const dh2 = self.dec_head_dim;
        const H2: usize = cfg.decoder_heads;
        for (0..cfg.decoder_layers) |li| {
            for (0..H2) |hh| {
                for (0..enc.len) |t| {
                    for (0..dh2) |j| {
                        const packed_off = li * enc.len * d + (hh * enc.len + t) * dh2 + j;
                        const row_off = li * enc.len * d + t * d + hh * dh2 + j;
                        gk[row_off] = stt.cross_k[packed_off];
                        gv[row_off] = stt.cross_v[packed_off];
                    }
                }
            }
        }
        _ = metal.writeDecoderBuffer(bufs.cross_k, std.mem.sliceAsBytes(gk));
        _ = metal.writeDecoderBuffer(bufs.cross_v, std.mem.sliceAsBytes(gv));
    }
    const ws = DecWs{
        .x = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .h = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .qkv = alloc.alloc(f32, 3 * d) catch return error.OutOfMemory,
        .att = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .q = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .tmp = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .fbuf = alloc.alloc(f32, 2 * @as(usize, cfg.intermediate)) catch return error.OutOfMemory,
        .scores = alloc.alloc(f32, @max(max_pos, enc.len)) catch return error.OutOfMemory,
    };
    const vocab: usize = cfg.vocab_size;
    const logits = alloc.alloc(f32, vocab) catch return error.OutOfMemory;
    var helper_ptr: ?*GemvHelper = null;
    var helper_thread: ?std.Thread = null;
    defer {
        if (helper_thread) |ht| helper_ptr.?.stop(ht);
    }
    if (comptime pool.supports_threads) {
        if (params.threads >= 2 and params.threads < 4) {
            if (alloc.create(GemvHelper)) |hp| {
                hp.* = .{};
                if (std.Thread.spawn(.{}, GemvHelper.run, .{hp})) |ht| {
                    helper_ptr = hp;
                    helper_thread = ht;
                } else |_| {}
            } else |_| {}
        }
    }
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);

    var next: u32 = cfg.bos_id;
    const limit: u32 = @min(params.max_new_tokens, @as(u32, @intCast(max_pos - 1)));
    var step: u32 = 0;
    while (step < limit) : (step += 1) {
        try decStep(self, alloc, ws, &stt, enc.len, next, logits, params.threads, helper_ptr);
        common.applySuppress(logits, params, step == 0);
        next = common.argmaxPenalty(logits, out_ids.items, params.repetition_penalty);
        if (common.isEos(params.eos_ids, next) or next == cfg.eos_id) break;
        out_ids.append(alloc, next) catch return error.OutOfMemory;
        if (common.isDegenerateLoop(out_ids.items)) break;
    }
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] moonshine decode {d} steps {d:.2}ms\n", .{ step, @as(f64, @floatFromInt(tn - t_prev)) / 1e6 });
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}
