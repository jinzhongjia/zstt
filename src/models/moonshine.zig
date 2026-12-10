const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const dispatch = @import("../kernels/dispatch.zig");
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
    enc_head_dim: usize,
    dec_head_dim: usize,
    enc_rot_dim: usize,
    dec_rot_dim: usize,
    enc_cos: []const f32,
    enc_sin: []const f32,
    dec_cos: []const f32,
    dec_sin: []const f32,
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

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!MoonshineModel {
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

const EncOut = struct { data: []const f32, len: usize };

fn encode(self: *const MoonshineModel, alloc: std.mem.Allocator, samples: []const f32, threads: u32) LoadError!EncOut {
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
    for (c1) |*v| v.* = std.math.tanh(v.*);
    {
        const n: f64 = @floatFromInt(c1.len);
        var sum: f64 = 0;
        for (c1) |v| sum += v;
        const mean: f32 = @floatCast(sum / n);
        var ss: f64 = 0;
        for (c1) |v| {
            const dv = v - mean;
            ss += dv * dv;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / n + cfg.enc_eps));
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
            dispatch.matMulPar(qp, dhn, Tn, kview, null, sc, 1);
            dispatch.softmaxRowsPar(sc, Tn, 1);
            for (0..Tn) |t| {
                for (0..dhn) |j| vth[j * Tn + t] = vp[t * dhn + j];
            }
            const vview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vth), .dtype = .f32, .shape = .{ dhn, Tn, 0, 0 }, .ndim = 2 };
            dispatch.matMulPar(sc, Tn, dhn, vview, null, oh, 1);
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

const DecState = struct {
    self_k: []f32,
    self_v: []f32,
    cross_k: []f32,
    cross_v: []f32,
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

fn decStep(
    self: *const MoonshineModel,
    ws: DecWs,
    stt: *DecState,
    enc_len: usize,
    token: u32,
    logits: []f32,
    threads: u32,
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
    for (self.dec_layers, 0..) |*layer, li| {
        dispatch.layerNorm(h, x, layer.ln1_w, null, @floatCast(cfg.dec_eps));
        dispatch.matVec(layer.self_attn.qkv_w, h, null, qkv, th);
        @memcpy(q, qkv[0..d]);
        ropeHeads(q, 1, H, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        ropeHeads(qkv[d .. 2 * d], 1, H, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        @memcpy(stt.self_k[(li * max_pos + pos) * d ..][0..d], qkv[d .. 2 * d]);
        @memcpy(stt.self_v[(li * max_pos + pos) * d ..][0..d], qkv[2 * d .. 3 * d]);
        const tk = pos + 1;
        const sk = stt.self_k[li * max_pos * d ..][0 .. tk * d];
        const sv = stt.self_v[li * max_pos * d ..][0 .. tk * d];
        common.attention(att, q, sk, sv, 1, tk, d, H, true, pos, scores);
        dispatch.matVec(layer.self_attn.o_w, att, null, tmp, th);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln2_w, null, @floatCast(cfg.dec_eps));
        dispatch.matVec(layer.cross_attn.q_w, h, null, q, th);
        const ck = stt.cross_k[li * enc_len * d ..][0 .. enc_len * d];
        const cv = stt.cross_v[li * enc_len * d ..][0 .. enc_len * d];
        common.attention(att, q, ck, cv, 1, enc_len, d, H, false, 0, scores);
        dispatch.matVec(layer.cross_attn.o_w, att, null, tmp, th);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln3_w, null, @floatCast(cfg.dec_eps));
        dispatch.matVec(layer.fc1_w, h, layer.fc1_b, fbuf, th);
        for (0..ff) |j| {
            const gate = fbuf[ff + j];
            fbuf[j] = (fbuf[j]) * (gate / (1.0 + @exp(-gate)));
        }
        dispatch.matVec(layer.fc2_w, fbuf[0..ff], layer.fc2_b, tmp, th);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.layerNorm(x, x, self.dec_ln_w, null, @floatCast(cfg.dec_eps));
    dispatch.matVec(self.embed, x, null, logits, th);
    stt.pos = pos + 1;
}

pub fn transcribe(
    self: *const MoonshineModel,
    alloc: std.mem.Allocator,
    samples: []const f32,
    params: common.DecodeParams,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const max_pos: usize = cfg.max_position_embeddings;
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    var t_prev: i128 = if (params.debug_dump and params.io != null) nowNs(params.io.?) else 0;
    const enc = try encode(self, alloc, samples, params.threads);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] moonshine encode {d:.2}ms ({d} frames)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, enc.len });
        t_prev = tn;
    }

    var stt = DecState{
        .self_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * d) catch return error.OutOfMemory,
        .self_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * d) catch return error.OutOfMemory,
        .cross_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * d) catch return error.OutOfMemory,
        .cross_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * d) catch return error.OutOfMemory,
    };
    for (self.dec_layers, 0..) |*layer, li| {
        const kv = alloc.alloc(f32, enc.len * 2 * d) catch return error.OutOfMemory;
        dispatch.matMulPar(enc.data, d, 2 * d, layer.cross_attn.kv_w, null, kv, params.threads);
        const ck = stt.cross_k[li * enc.len * d ..][0 .. enc.len * d];
        const cv = stt.cross_v[li * enc.len * d ..][0 .. enc.len * d];
        for (0..enc.len) |t| {
            @memcpy(ck[t * d ..][0..d], kv[t * 2 * d ..][0..d]);
            @memcpy(cv[t * d ..][0..d], kv[t * 2 * d + d ..][0..d]);
        }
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
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);

    var next: u32 = cfg.bos_id;
    const limit: u32 = @min(params.max_new_tokens, @as(u32, @intCast(max_pos - 1)));
    var step: u32 = 0;
    while (step < limit) : (step += 1) {
        try decStep(self, ws, &stt, enc.len, next, logits, params.threads);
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
