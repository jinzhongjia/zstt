const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const dispatch = @import("../kernels/dispatch.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.MoonshineStreamingCfg;

fn name(alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, fmt, args) catch return error.OutOfMemory;
}

const Attn = struct {
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
};

const EncLayer = struct {
    self_attn: Attn,
    ln1_w: []const f32,
    ln2_w: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

const DecLayer = struct {
    self_attn: Attn,
    cross_attn: Attn,
    ln1_w: []const f32,
    ln2_w: []const f32,
    ln3_w: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

pub const MoonshineStreamingModel = struct {
    cfg: Cfg,
    log_k: f32,
    linear_w: dt.TensorView,
    conv1_w: []const f32,
    conv1_b: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    conv1_wt: []const f32,
    conv2_wt: []const f32,
    enc_layers: []const EncLayer,
    enc_ln_w: []const f32,
    dec_layers: []const DecLayer,
    dec_ln_w: []const f32,
    embed: dt.TensorView,
    lm_head: dt.TensorView,
    pos_emb: dt.TensorView,
    adapter_proj: ?dt.TensorView,
    dec_cos: []const f32,
    dec_sin: []const f32,
    dec_rot_dim: usize,
};

fn loadAttn(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8) LoadError!Attn {
    return .{
        .q_w = try common.loadView(table, try name(alloc, "{s}q_proj.weight", .{prefix})),
        .k_w = try common.loadView(table, try name(alloc, "{s}k_proj.weight", .{prefix})),
        .v_w = try common.loadView(table, try name(alloc, "{s}v_proj.weight", .{prefix})),
        .o_w = try common.loadView(table, try name(alloc, "{s}o_proj.weight", .{prefix})),
    };
}

fn loadUnitGamma(table: st.TensorTable, alloc: std.mem.Allocator, nm: []const u8) LoadError![]const f32 {
    const g = try common.loadF32(table, alloc, nm);
    for (g) |*v| v.* += 1.0;
    return g;
}

fn loadEncLayer(table: st.TensorTable, alloc: std.mem.Allocator, base: []const u8) LoadError!EncLayer {
    return .{
        .self_attn = try loadAttn(table, alloc, try name(alloc, "{s}self_attn.", .{base})),
        .ln1_w = try loadUnitGamma(table, alloc, try name(alloc, "{s}input_layernorm.gamma", .{base})),
        .ln2_w = try loadUnitGamma(table, alloc, try name(alloc, "{s}post_attention_layernorm.gamma", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}mlp.fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}mlp.fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc2.bias", .{base})),
    };
}

fn loadDecLayer(table: st.TensorTable, alloc: std.mem.Allocator, base: []const u8) LoadError!DecLayer {
    return .{
        .self_attn = try loadAttn(table, alloc, try name(alloc, "{s}self_attn.", .{base})),
        .cross_attn = try loadAttn(table, alloc, try name(alloc, "{s}encoder_attn.", .{base})),
        .ln1_w = try common.loadF32(table, alloc, try name(alloc, "{s}input_layernorm.weight", .{base})),
        .ln2_w = try common.loadF32(table, alloc, try name(alloc, "{s}post_attention_layernorm.weight", .{base})),
        .ln3_w = try common.loadF32(table, alloc, try name(alloc, "{s}final_layernorm.weight", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}mlp.fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}mlp.fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}mlp.fc2.bias", .{base})),
    };
}

fn buildRope(alloc: std.mem.Allocator, max_pos: usize, rot_dim: usize, theta: f64) LoadError!struct { cos: []const f32, sin: []const f32 } {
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

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!MoonshineStreamingModel {
    const ed: usize = cfg.enc_d_model;
    const dd: usize = cfg.dec_d_model;
    const eh: usize = cfg.encoder_heads;
    const dh: usize = cfg.decoder_heads;
    const edh: usize = cfg.enc_head_dim;
    const ddh: usize = cfg.dec_head_dim;
    if (cfg.encoder_kv_heads == 0 or cfg.decoder_kv_heads == 0 or eh % cfg.encoder_kv_heads != 0 or dh % cfg.decoder_kv_heads != 0) return error.InvalidConfig;
    if (edh == 0 or ddh == 0 or edh > 256 or ddh > 256) return error.InvalidConfig;

    const lin = try common.loadView(table, "model.encoder.embedder.linear.weight");
    if (lin.ndim != 2 or lin.dim(0) != ed or lin.dim(1) != cfg.frame_len) return error.DimensionMismatch;
    const c1 = try common.loadView(table, "model.encoder.embedder.conv1.weight");
    if (c1.ndim != 3 or c1.dim(0) != 2 * ed or c1.dim(1) != ed or c1.dim(2) != 5) return error.DimensionMismatch;
    const c2 = try common.loadView(table, "model.encoder.embedder.conv2.weight");
    if (c2.ndim != 3 or c2.dim(0) != ed or c2.dim(1) != 2 * ed or c2.dim(2) != 5) return error.DimensionMismatch;
    const lkv = try common.loadView(table, "model.encoder.embedder.comp.log_k");
    if ((try lkv.numel()) != 1) return error.DimensionMismatch;
    const lkva = try lkv.materializeF32(alloc);

    const enc_layers = alloc.alloc(EncLayer, cfg.encoder_layers) catch return error.OutOfMemory;
    for (0..cfg.encoder_layers) |i| enc_layers[i] = try loadEncLayer(table, alloc, try name(alloc, "model.encoder.layers.{d}.", .{i}));
    const dec_layers = alloc.alloc(DecLayer, cfg.decoder_layers) catch return error.OutOfMemory;
    for (0..cfg.decoder_layers) |i| dec_layers[i] = try loadDecLayer(table, alloc, try name(alloc, "model.decoder.layers.{d}.", .{i}));

    const embed = try common.loadView(table, "model.decoder.embed_tokens.weight");
    if (embed.ndim != 2 or embed.dim(0) != cfg.vocab_size or embed.dim(1) != dd) return error.DimensionMismatch;
    const lm = if (cfg.tie_word_embeddings) embed else try common.loadView(table, "proj_out.weight");
    if (lm.ndim != 2 or lm.dim(0) != cfg.vocab_size or lm.dim(1) != dd) return error.DimensionMismatch;
    const pos = try common.loadView(table, "model.decoder.pos_emb.weight");
    if (pos.ndim != 2 or pos.dim(0) != cfg.max_position_embeddings or pos.dim(1) != ed) return error.DimensionMismatch;
    var proj: ?dt.TensorView = null;
    if (ed != dd) {
        proj = try common.loadView(table, "model.decoder.proj.weight");
        if (proj.?.ndim != 2 or proj.?.dim(0) != dd or proj.?.dim(1) != ed) return error.DimensionMismatch;
    }
    const rot_dim: usize = @intFromFloat(@as(f64, @floatFromInt(ddh)) * cfg.partial_rotary_factor);
    const rope = try buildRope(alloc, cfg.max_position_embeddings, rot_dim, cfg.rope_theta);
    const c1w = try common.loadF32(table, alloc, "model.encoder.embedder.conv1.weight");
    const c2w = try common.loadF32(table, alloc, "model.encoder.embedder.conv2.weight");
    const c1t = alloc.alloc(f32, 2 * ed * ed * 5) catch return error.OutOfMemory;
    const c2t = alloc.alloc(f32, ed * 2 * ed * 5) catch return error.OutOfMemory;
    for (0..2 * ed) |oc| {
        for (0..ed) |ic| {
            for (0..5) |kk| c1t[oc * ed * 5 + kk * ed + ic] = c1w[(oc * ed + ic) * 5 + kk];
        }
    }
    for (0..ed) |oc| {
        for (0..2 * ed) |ic| {
            for (0..5) |kk| c2t[oc * 2 * ed * 5 + kk * 2 * ed + ic] = c2w[(oc * 2 * ed + ic) * 5 + kk];
        }
    }
    return .{
        .cfg = cfg,
        .log_k = lkva[0],
        .linear_w = lin,
        .conv1_w = c1w,
        .conv1_b = try common.loadF32(table, alloc, "model.encoder.embedder.conv1.bias"),
        .conv2_w = c2w,
        .conv2_b = try common.loadF32(table, alloc, "model.encoder.embedder.conv2.bias"),
        .conv1_wt = c1t,
        .conv2_wt = c2t,
        .enc_layers = enc_layers,
        .enc_ln_w = try loadUnitGamma(table, alloc, "model.encoder.final_norm.gamma"),
        .dec_layers = dec_layers,
        .dec_ln_w = try common.loadF32(table, alloc, "model.decoder.norm.weight"),
        .embed = embed,
        .lm_head = lm,
        .pos_emb = pos,
        .adapter_proj = proj,
        .dec_cos = rope.cos,
        .dec_sin = rope.sin,
        .dec_rot_dim = rot_dim,
    };
}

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

fn ropeHeads(x: []f32, heads: usize, head_dim: usize, rot_dim: usize, cos: []const f32, sin: []const f32, pos: usize) void {
    for (0..heads) |h| ropeHead(x[h * head_dim ..][0..rot_dim], pos, rot_dim, cos, sin);
}

pub const Encoded = struct {
    data: []const f32, // [T, dec_d], adapter output
    len: usize,
    enc_len: usize,
};

fn transposeIn(chan_out: []f32, rows_in: []const f32, rows: usize, cols: usize) void {
    for (0..rows) |t| {
        for (0..cols) |c| chan_out[c * rows + t] = rows_in[t * cols + c];
    }
}
fn transposeOut(rows_out: []f32, chan_in: []const f32, rows: usize, cols: usize) void {
    for (0..rows) |t| {
        for (0..cols) |c| rows_out[t * cols + c] = chan_in[c * rows + t];
    }
}

fn frontendBatch(self: *const MoonshineStreamingModel, alloc: std.mem.Allocator, samples: []const f32, threads: usize) LoadError!struct { x: []f32, t0: usize, t: usize } {
    const cfg = self.cfg;
    const d: usize = cfg.enc_d_model;
    const fl: usize = cfg.frame_len;
    if (samples.len < fl) return error.DimensionMismatch;
    const t0 = (samples.len + fl - 1) / fl;
    const padded_len = t0 * fl;
    const raw = alloc.alloc(f32, t0 * fl) catch return error.OutOfMemory;
    @memcpy(raw[0..samples.len], samples);
    @memset(raw[samples.len..], 0);
    const frames = alloc.alloc(f32, t0 * fl) catch return error.OutOfMemory;
    const k = @exp(self.log_k);
    for (0..t0) |t| {
        const fr = raw[t * fl ..][0..fl];
        var sum: f64 = 0;
        for (fr) |v| sum += v;
        const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(fl)));
        var ss: f64 = 0;
        for (fr) |v| {
            const c = v - mean;
            ss += @as(f64, c) * c;
        }
        const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(fl)) + 1e-6));
        for (0..fl) |i| frames[t * fl + i] = std.math.asinh(k * ((fr[i] - mean) / rms));
    }
    const emb = alloc.alloc(f32, t0 * d) catch return error.OutOfMemory;
    dispatch.matMulPar(frames, fl, d, self.linear_w, null, emb, threads);
    dispatch.siluInPlace(emb);
    // The HF processor pads only the trailing partial frame and its input
    // padding mask zeroes that frame after the linear embedding. Convolutions
    // may still mark overlapping tail outputs valid, but this input row itself
    // is masked before them.
    if (samples.len % fl != 0) @memset(emb[(t0 - 1) * d ..][0..d], 0);
    const chan0 = alloc.alloc(f32, t0 * d) catch return error.OutOfMemory;
    transposeIn(chan0, emb, t0, d);
    const t1 = (t0 - 1) / 2 + 1;
    const c1 = alloc.alloc(f32, 2 * d * t1) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c1, chan0, self.conv1_w, d, 2 * d, t0, 5, 2, 4, self.conv1_b, t1, threads);
    dispatch.siluInPlace(c1);
    const t2 = (t1 - 1) / 2 + 1;
    const c2 = alloc.alloc(f32, d * t2) catch return error.OutOfMemory;
    try dispatch.conv1dGEMM(alloc, c2, c1, self.conv2_w, 2 * d, d, t1, 5, 2, 4, self.conv2_b, t2, threads);
    const x = alloc.alloc(f32, t2 * d) catch return error.OutOfMemory;
    transposeOut(x, c2, t2, d);
    _ = padded_len;
    return .{ .x = x, .t0 = t0, .t = t2 };
}

fn slidingAttention(
    qkv: []const f32,
    row_width: usize,
    qdim: usize,
    kvdim: usize,
    heads: usize,
    kv_heads: usize,
    dh: usize,
    tlen: usize,
    left_w: usize,
    right_w: usize,
    out: []f32,
    scores: []f32,
    threads: usize,
) void {
    const Ctx = struct {
        qkv: []const f32,
        row_width: usize,
        qdim: usize,
        kvdim: usize,
        heads: usize,
        kv_heads: usize,
        dh: usize,
        tlen: usize,
        left: usize,
        right: usize,
        out: []f32,
        scores: []f32,
        fn run(ctx: *@This(), h: usize) void {
            const group = ctx.heads / ctx.kv_heads;
            const kvh = h / group;
            const left = ctx.left;
            const right = ctx.right;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ctx.dh)));
            const span = left + right + 1;
            const sc = ctx.scores[h * span ..][0..span];
            for (0..ctx.tlen) |qpos| {
                const qrow = ctx.qkv[qpos * ctx.row_width ..];
                const q = qrow[h * ctx.dh ..][0..ctx.dh];
                const kstart = qpos -| left;
                const kend = @min(ctx.tlen - 1, qpos + right);
                const nk = kend - kstart + 1;
                for (0..nk) |ii| {
                    const kp = kstart + ii;
                    const krow = ctx.qkv[kp * ctx.row_width ..];
                    const kk = krow[ctx.qdim + kvh * ctx.dh ..][0..ctx.dh];
                    sc[ii] = dispatch.dotF32(q, kk) * scale;
                }
                dispatch.softmaxInPlace(sc[0..nk]);
                const oo = ctx.out[qpos * ctx.qdim + h * ctx.dh ..][0..ctx.dh];
                @memset(oo, 0);
                for (0..nk) |ii| {
                    const kp = kstart + ii;
                    const vrow = ctx.qkv[kp * ctx.row_width ..];
                    const vv = vrow[ctx.qdim + ctx.kvdim + kvh * ctx.dh ..][0..ctx.dh];
                    const w = sc[ii];
                    for (0..ctx.dh) |j| oo[j] += w * vv[j];
                }
            }
        }
    };
    const left = left_w -| 1;
    const right = right_w -| 1;
    var ctx = Ctx{ .qkv = qkv, .row_width = row_width, .qdim = qdim, .kvdim = kvdim, .heads = heads, .kv_heads = kv_heads, .dh = dh, .tlen = tlen, .left = left, .right = right, .out = out, .scores = scores };
    pool.parRows(Ctx, &ctx, heads, threads, Ctx.run);
}

fn encodeOffline(self: *const MoonshineStreamingModel, alloc: std.mem.Allocator, samples: []const f32, threads: u32) LoadError!Encoded {
    const cfg = self.cfg;
    const ed: usize = cfg.enc_d_model;
    const dd: usize = cfg.dec_d_model;
    const H: usize = cfg.encoder_heads;
    const KVH: usize = cfg.encoder_kv_heads;
    const dh: usize = cfg.enc_head_dim;
    const qdim = H * dh;
    const kvdim = KVH * dh;
    const row_width = qdim + 2 * kvdim;
    const ff: usize = cfg.enc_intermediate;
    const th: usize = threads;
    const fe = try frontendBatch(self, alloc, samples, th);
    const T = fe.t;
    const x = fe.x;
    const hbuf = alloc.alloc(f32, T * ed) catch return error.OutOfMemory;
    const qkv = alloc.alloc(f32, T * row_width) catch return error.OutOfMemory;
    const att = alloc.alloc(f32, T * qdim) catch return error.OutOfMemory;
    const tmp = alloc.alloc(f32, T * ed) catch return error.OutOfMemory;
    const fbuf = alloc.alloc(f32, T * ff) catch return error.OutOfMemory;
    var maxspan: usize = 1;
    for (0..cfg.encoder_layers) |li| maxspan = @max(maxspan, cfg.sliding_windows[li][0] + cfg.sliding_windows[li][1] -| 1);
    const scores = alloc.alloc(f32, H * maxspan) catch return error.OutOfMemory;

    for (self.enc_layers, 0..) |*layer, li| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, null, 1e-5, ed, th);
        // Project Q/K/V independently, then pack each time row once. The fused
        // row layout keeps the sliding-window inner loop branch-free.
        const qtmp = alloc.alloc(f32, T * qdim) catch return error.OutOfMemory;
        const ktmp = alloc.alloc(f32, T * kvdim) catch return error.OutOfMemory;
        const vtmp = alloc.alloc(f32, T * kvdim) catch return error.OutOfMemory;
        dispatch.matMulPar(hbuf, ed, qdim, layer.self_attn.q_w, null, qtmp, th);
        dispatch.matMulPar(hbuf, ed, kvdim, layer.self_attn.k_w, null, ktmp, th);
        dispatch.matMulPar(hbuf, ed, kvdim, layer.self_attn.v_w, null, vtmp, th);
        for (0..T) |t| {
            const dst = qkv[t * row_width ..];
            @memcpy(dst[0..qdim], qtmp[t * qdim ..][0..qdim]);
            @memcpy(dst[qdim .. qdim + kvdim], ktmp[t * kvdim ..][0..kvdim]);
            @memcpy(dst[qdim + kvdim .. qdim + 2 * kvdim], vtmp[t * kvdim ..][0..kvdim]);
        }
        slidingAttention(qkv, row_width, qdim, kvdim, H, KVH, dh, T, cfg.sliding_windows[li][0], cfg.sliding_windows[li][1], att, scores, th);
        dispatch.matMulPar(att, qdim, ed, layer.self_attn.o_w, null, tmp, th);
        dispatch.addInPlace(x, tmp);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, null, 1e-5, ed, th);
        dispatch.matMulPar(hbuf, ed, ff, layer.fc1_w, layer.fc1_b, fbuf, th);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, ed, layer.fc2_w, layer.fc2_b, tmp, th);
        dispatch.addInPlace(x, tmp);
    }
    const encnorm = alloc.alloc(f32, T * ed) catch return error.OutOfMemory;
    dispatch.layerNormRows(encnorm, x, self.enc_ln_w, null, 1e-5, ed, th);

    // Adapter: learned absolute encoder-frame positions are added in encoder
    // width, then an optional projection aligns to decoder width.
    var adapted = alloc.alloc(f32, T * dd) catch return error.OutOfMemory;
    if (self.adapter_proj) |pw| {
        const plus = alloc.alloc(f32, T * ed) catch return error.OutOfMemory;
        for (0..T) |t| {
            for (0..ed) |j| plus[t * ed + j] = encnorm[t * ed + j] + self.pos_emb.valueAtF32(t * ed + j);
        }
        dispatch.matMulPar(plus, ed, dd, pw, null, adapted, th);
    } else {
        for (0..T) |t| {
            for (0..ed) |j| adapted[t * ed + j] = encnorm[t * ed + j] + self.pos_emb.valueAtF32(t * ed + j);
        }
    }
    return .{ .data = adapted, .len = T, .enc_len = T };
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
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    tmp: []f32,
    fbuf: []f32,
    scores: []f32,
};

fn matVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32, threads: usize) void {
    dispatch.matVec(w, x, bias, out, threads);
}

fn attentionPacked(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tk: usize, hstride: usize, heads: usize, kv_heads: usize, dh: usize, scores: []f32) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const group = heads / kv_heads;
    for (0..heads) |h| {
        const kvh = h / group;
        const qseg = q[h * dh ..][0..dh];
        const kbase = kk[kvh * hstride * dh ..];
        const vbase = vv[kvh * hstride * dh ..];
        for (0..tk) |s| scores[s] = dispatch.dotF32(qseg, kbase[s * dh ..][0..dh]) * scale;
        dispatch.softmaxInPlace(scores[0..tk]);
        const o = out[h * dh ..][0..dh];
        @memset(o, 0);
        for (0..tk) |s| {
            const w = scores[s];
            for (0..dh) |j| o[j] += w * vbase[s * dh + j];
        }
    }
}

fn decStep(
    self: *const MoonshineStreamingModel,
    ws: DecWs,
    stt: *DecState,
    enc_len: usize,
    token: u32,
    logits: []f32,
    threads: u32,
) LoadError!void {
    const cfg = self.cfg;
    const H: usize = cfg.decoder_heads;
    const KVH: usize = cfg.decoder_kv_heads;
    const dh: usize = cfg.dec_head_dim;
    const ff: usize = cfg.dec_intermediate;
    const pos = stt.pos;
    const max_pos: usize = cfg.max_position_embeddings;
    if (pos >= max_pos) return error.DimensionMismatch;
    const x = ws.x;
    const h = ws.h;
    const q = ws.q;
    const k = ws.k;
    const v = ws.v;
    const att = ws.att;
    const tmp = ws.tmp;
    const fbuf = ws.fbuf;
    const scores = ws.scores;
    dispatch.copyRow(x, self.embed, token);
    for (self.dec_layers, 0..) |*layer, li| {
        dispatch.layerNorm(h, x, layer.ln1_w, null, 1e-5);
        matVec(layer.self_attn.q_w, h, null, q, threads);
        matVec(layer.self_attn.k_w, h, null, k, threads);
        matVec(layer.self_attn.v_w, h, null, v, threads);
        ropeHeads(q, H, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        ropeHeads(k, KVH, dh, self.dec_rot_dim, self.dec_cos, self.dec_sin, pos);
        for (0..KVH) |hh| {
            @memcpy(stt.self_k[((li * KVH + hh) * max_pos + pos) * dh ..][0..dh], k[hh * dh ..][0..dh]);
            @memcpy(stt.self_v[((li * KVH + hh) * max_pos + pos) * dh ..][0..dh], v[hh * dh ..][0..dh]);
        }
        const sk = stt.self_k[li * KVH * max_pos * dh ..][0 .. KVH * max_pos * dh];
        const sv = stt.self_v[li * KVH * max_pos * dh ..][0 .. KVH * max_pos * dh];
        attentionPacked(att, q, sk, sv, pos + 1, max_pos, H, KVH, dh, scores);
        matVec(layer.self_attn.o_w, att, null, tmp, threads);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln2_w, null, 1e-5);
        matVec(layer.cross_attn.q_w, h, null, q, threads);
        const ck = stt.cross_k[li * KVH * enc_len * dh ..][0 .. KVH * enc_len * dh];
        const cv = stt.cross_v[li * KVH * enc_len * dh ..][0 .. KVH * enc_len * dh];
        attentionPacked(att, q, ck, cv, enc_len, enc_len, H, KVH, dh, scores);
        matVec(layer.cross_attn.o_w, att, null, tmp, threads);
        dispatch.addInPlace(x, tmp);

        dispatch.layerNorm(h, x, layer.ln3_w, null, 1e-5);
        matVec(layer.fc1_w, h, layer.fc1_b, fbuf, threads);
        for (0..ff) |j| {
            const gate = fbuf[ff + j];
            fbuf[j] = fbuf[j] * (gate / (1.0 + @exp(-gate)));
        }
        matVec(layer.fc2_w, fbuf[0..ff], layer.fc2_b, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.layerNorm(x, x, self.dec_ln_w, null, 1e-5);
    matVec(self.lm_head, x, null, logits, threads);
    stt.pos = pos + 1;
}

fn buildCrossKv(self: *const MoonshineStreamingModel, alloc: std.mem.Allocator, enc: Encoded, threads: u32) LoadError!struct { k: []f32, v: []f32 } {
    const cfg = self.cfg;
    const dd: usize = cfg.dec_d_model;
    const KVH: usize = cfg.decoder_kv_heads;
    const dh: usize = cfg.dec_head_dim;
    const kvdim = KVH * dh;
    const layers: usize = cfg.decoder_layers;
    const T = enc.len;
    const ck = alloc.alloc(f32, layers * KVH * T * dh) catch return error.OutOfMemory;
    const cv = alloc.alloc(f32, layers * KVH * T * dh) catch return error.OutOfMemory;
    const ktmp = alloc.alloc(f32, T * kvdim) catch return error.OutOfMemory;
    const vtmp = alloc.alloc(f32, T * kvdim) catch return error.OutOfMemory;
    for (self.dec_layers, 0..) |*layer, li| {
        dispatch.matMulPar(enc.data, dd, kvdim, layer.cross_attn.k_w, null, ktmp, threads);
        dispatch.matMulPar(enc.data, dd, kvdim, layer.cross_attn.v_w, null, vtmp, threads);
        for (0..KVH) |h| {
            for (0..T) |t| {
                @memcpy(ck[((li * KVH + h) * T + t) * dh ..][0..dh], ktmp[t * kvdim + h * dh ..][0..dh]);
                @memcpy(cv[((li * KVH + h) * T + t) * dh ..][0..dh], vtmp[t * kvdim + h * dh ..][0..dh]);
            }
        }
    }
    return .{ .k = ck, .v = cv };
}

pub fn transcribe(
    self: *const MoonshineStreamingModel,
    alloc: std.mem.Allocator,
    samples: []const f32,
    params: common.DecodeParams,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const d: usize = cfg.dec_d_model;
    const H: usize = cfg.decoder_heads;
    const KVH: usize = cfg.decoder_kv_heads;
    const dh: usize = cfg.dec_head_dim;
    const qdim = H * dh;
    const kvdim = KVH * dh;
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    var t_prev: i128 = if (params.debug_dump and params.io != null) nowNs(params.io.?) else 0;
    const enc = try encodeOffline(self, alloc, samples, params.threads);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] moonshine_streaming encode {d:.2}ms ({d} frames)\n", .{ @as(f64, @floatFromInt(tn - t_prev)) / 1e6, enc.len });
        t_prev = tn;
    }
    const max_pos: usize = cfg.max_position_embeddings;
    const cross = try buildCrossKv(self, alloc, enc, params.threads);
    var stt = DecState{
        .self_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * KVH * max_pos * dh) catch return error.OutOfMemory,
        .self_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * KVH * max_pos * dh) catch return error.OutOfMemory,
        .cross_k = cross.k,
        .cross_v = cross.v,
    };
    const ws = DecWs{
        .x = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .h = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .q = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
        .k = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
        .v = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
        .att = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
        .tmp = alloc.alloc(f32, d) catch return error.OutOfMemory,
        .fbuf = alloc.alloc(f32, 2 * @as(usize, cfg.dec_intermediate)) catch return error.OutOfMemory,
        .scores = alloc.alloc(f32, @max(max_pos, enc.len)) catch return error.OutOfMemory,
    };
    const logits = alloc.alloc(f32, cfg.vocab_size) catch return error.OutOfMemory;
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
        common.dbgPrint("[timing] moonshine_streaming decode {d} steps {d:.2}ms\n", .{ step, @as(f64, @floatFromInt(tn - t_prev)) / 1e6 });
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

// -----------------------------------------------------------------------------
// Incremental streaming implementation. The encoder is ergodic and each layer
// has a finite asymmetric window, so frames can be finalized as soon as their
// right context has arrived. The pipeline below computes every projection once
// and keeps only the live left/right window for each layer in ring storage.

const RowBlocks = struct {
    row_width: usize,
    block_rows: usize,
    len: usize = 0,
    blocks: std.ArrayList([]f32) = .empty,

    fn init(row_width: usize, block_rows: usize) RowBlocks {
        return .{ .row_width = row_width, .block_rows = block_rows };
    }
    fn append(self: *RowBlocks, alloc: std.mem.Allocator, values: []const f32) LoadError!void {
        if (values.len != self.row_width) return error.DimensionMismatch;
        if (self.len % self.block_rows == 0) {
            const b = alloc.alloc(f32, self.row_width * self.block_rows) catch return error.OutOfMemory;
            self.blocks.append(alloc, b) catch return error.OutOfMemory;
        }
        const dst = self.blocks.items[self.blocks.items.len - 1][(self.len % self.block_rows) * self.row_width ..][0..self.row_width];
        @memcpy(dst, values);
        self.len += 1;
    }
    fn row(self: *const RowBlocks, idx: usize) []const f32 {
        return self.blocks.items[idx / self.block_rows][(idx % self.block_rows) * self.row_width ..][0..self.row_width];
    }
};

const StreamLayer = struct {
    layer: *const EncLayer,
    left: usize,
    right: usize,
    cap: usize,
    input_count: usize = 0,
    output_count: usize = 0,
    x: []f32,
    qr: []f32,
    kr: []f32,
    vr: []f32,
    h: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    att: []f32,
    tmp: []f32,
    fbuf: []f32,
    outrow: []f32,
    scores: []f32,
    threads: usize,

    fn init(alloc: std.mem.Allocator, layer: *const EncLayer, cfg: Cfg, li: usize, threads: usize) LoadError!StreamLayer {
        const ed: usize = cfg.enc_d_model;
        const H: usize = cfg.encoder_heads;
        const KVH: usize = cfg.encoder_kv_heads;
        const dh: usize = cfg.enc_head_dim;
        const qdim = H * dh;
        const kvdim = KVH * dh;
        const left = cfg.sliding_windows[li][0] -| 1;
        const right = cfg.sliding_windows[li][1] -| 1;
        const cap = left + right + 1;
        return .{
            .layer = layer,
            .left = left,
            .right = right,
            .cap = cap,
            .x = alloc.alloc(f32, cap * ed) catch return error.OutOfMemory,
            .qr = alloc.alloc(f32, cap * qdim) catch return error.OutOfMemory,
            .kr = alloc.alloc(f32, cap * kvdim) catch return error.OutOfMemory,
            .vr = alloc.alloc(f32, cap * kvdim) catch return error.OutOfMemory,
            .h = alloc.alloc(f32, ed) catch return error.OutOfMemory,
            .q = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
            .k = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
            .v = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
            .att = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
            .tmp = alloc.alloc(f32, ed) catch return error.OutOfMemory,
            .fbuf = alloc.alloc(f32, cfg.enc_intermediate) catch return error.OutOfMemory,
            .outrow = alloc.alloc(f32, ed) catch return error.OutOfMemory,
            .scores = alloc.alloc(f32, cap) catch return error.OutOfMemory,
            .threads = threads,
        };
    }

    fn appendInput(self: *StreamLayer, cfg: Cfg, row: []const f32) LoadError!void {
        const ed: usize = cfg.enc_d_model;
        const H: usize = cfg.encoder_heads;
        const KVH: usize = cfg.encoder_kv_heads;
        const dh: usize = cfg.enc_head_dim;
        const qdim = H * dh;
        const kvdim = KVH * dh;
        const pos = self.input_count;
        const slot = pos % self.cap;
        @memcpy(self.x[slot * ed ..][0..ed], row);
        dispatch.layerNorm(self.h, row, self.layer.ln1_w, null, 1e-5);
        matVec(self.layer.self_attn.q_w, self.h, null, self.q, self.threads);
        matVec(self.layer.self_attn.k_w, self.h, null, self.k, self.threads);
        matVec(self.layer.self_attn.v_w, self.h, null, self.v, self.threads);
        @memcpy(self.qr[slot * qdim ..][0..qdim], self.q);
        @memcpy(self.kr[slot * kvdim ..][0..kvdim], self.k);
        @memcpy(self.vr[slot * kvdim ..][0..kvdim], self.v);
        self.input_count += 1;
    }

    fn computeNext(self: *StreamLayer, cfg: Cfg, final: bool) LoadError!bool {
        const ed: usize = cfg.enc_d_model;
        const H: usize = cfg.encoder_heads;
        const KVH: usize = cfg.encoder_kv_heads;
        const dh: usize = cfg.enc_head_dim;
        const qdim = H * dh;
        const kvdim = KVH * dh;
        const qpos = self.output_count;
        if (qpos >= self.input_count) return false;
        var end = qpos + self.right;
        if (!final and end >= self.input_count) return false;
        end = @min(end, self.input_count - 1);
        const start = qpos -| self.left;
        const nk = end - start + 1;
        const qslot = qpos % self.cap;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        const group = H / KVH;
        @memset(self.att, 0);
        for (0..H) |h| {
            const kvh = h / group;
            const qq = self.qr[qslot * qdim + h * dh ..][0..dh];
            for (0..nk) |ii| {
                const kp = start + ii;
                const ks = kp % self.cap;
                const kk = self.kr[ks * kvdim + kvh * dh ..][0..dh];
                self.scores[ii] = dispatch.dotF32(qq, kk) * scale;
            }
            dispatch.softmaxInPlace(self.scores[0..nk]);
            const oo = self.att[h * dh ..][0..dh];
            for (0..nk) |ii| {
                const kp = start + ii;
                const ks = kp % self.cap;
                const vv = self.vr[ks * kvdim + kvh * dh ..][0..dh];
                const w = self.scores[ii];
                for (0..dh) |j| oo[j] += w * vv[j];
            }
        }
        matVec(self.layer.self_attn.o_w, self.att, null, self.tmp, self.threads);
        const xr = self.x[qslot * ed ..][0..ed];
        for (0..ed) |j| self.outrow[j] = xr[j] + self.tmp[j];
        dispatch.layerNorm(self.h, self.outrow, self.layer.ln2_w, null, 1e-5);
        matVec(self.layer.fc1_w, self.h, self.layer.fc1_b, self.fbuf, self.threads);
        dispatch.geluInPlace(self.fbuf);
        matVec(self.layer.fc2_w, self.fbuf, self.layer.fc2_b, self.tmp, self.threads);
        for (0..ed) |j| self.outrow[j] += self.tmp[j];
        self.output_count += 1;
        return true;
    }
};

pub const StreamSession = struct {
    model: *const MoonshineStreamingModel,
    alloc: std.mem.Allocator,
    layers: []StreamLayer,
    sample_buf: []f32,
    sample_len: usize = 0,
    frame_index: usize = 0,
    conv1_ring: []f32,
    conv1_count: usize = 0,
    conv2_ring: []f32,
    conv2_count: usize = 0,
    frame: []f32,
    emb: []f32,
    win1: []f32,
    win2: []f32,
    conv1_out: []f32,
    conv2_out: []f32,
    enc_row: []f32,
    adapt_row: []f32,
    proj_k: []f32,
    proj_v: []f32,
    cross_k: []RowBlocks,
    cross_v: []RowBlocks,
    memory_len: usize = 0,
    finalized: bool = false,
    threads: usize,
    dec_self_k: []f32,
    dec_self_v: []f32,
    dec_pos: usize = 0,
    dws: DecWs,
    logits: []f32,
    max_decode_pos: usize,
};

pub fn streamCreate(self: *const MoonshineStreamingModel, alloc: std.mem.Allocator, max_new_tokens: u32, threads: usize) LoadError!*StreamSession {
    const cfg = self.cfg;
    const ed: usize = cfg.enc_d_model;
    const dd: usize = cfg.dec_d_model;
    const fl: usize = cfg.frame_len;
    const H: usize = cfg.decoder_heads;
    const KVH: usize = cfg.decoder_kv_heads;
    const dh: usize = cfg.dec_head_dim;
    const qdim = H * dh;
    const kvdim = KVH * dh;
    const sess = alloc.create(StreamSession) catch return error.OutOfMemory;
    const layers = alloc.alloc(StreamLayer, cfg.encoder_layers) catch return error.OutOfMemory;
    for (0..cfg.encoder_layers) |i| layers[i] = try StreamLayer.init(alloc, &self.enc_layers[i], cfg, i, threads);
    const ck = alloc.alloc(RowBlocks, cfg.decoder_layers) catch return error.OutOfMemory;
    const cv = alloc.alloc(RowBlocks, cfg.decoder_layers) catch return error.OutOfMemory;
    for (0..cfg.decoder_layers) |i| {
        ck[i] = RowBlocks.init(kvdim, 64);
        cv[i] = RowBlocks.init(kvdim, 64);
    }
    const max_decode_pos: usize = @min(@as(usize, cfg.max_position_embeddings), @as(usize, max_new_tokens) + 1);
    sess.* = .{
        .model = self,
        .alloc = alloc,
        .layers = layers,
        .sample_buf = alloc.alloc(f32, fl) catch return error.OutOfMemory,
        .conv1_ring = alloc.alloc(f32, 5 * ed) catch return error.OutOfMemory,
        .conv2_ring = alloc.alloc(f32, 5 * 2 * ed) catch return error.OutOfMemory,
        .frame = alloc.alloc(f32, fl) catch return error.OutOfMemory,
        .emb = alloc.alloc(f32, ed) catch return error.OutOfMemory,
        .win1 = alloc.alloc(f32, 5 * ed) catch return error.OutOfMemory,
        .win2 = alloc.alloc(f32, 5 * 2 * ed) catch return error.OutOfMemory,
        .conv1_out = alloc.alloc(f32, 2 * ed) catch return error.OutOfMemory,
        .conv2_out = alloc.alloc(f32, ed) catch return error.OutOfMemory,
        .enc_row = alloc.alloc(f32, ed) catch return error.OutOfMemory,
        .adapt_row = alloc.alloc(f32, dd) catch return error.OutOfMemory,
        .proj_k = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
        .proj_v = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
        .cross_k = ck,
        .cross_v = cv,
        .threads = threads,
        .dec_self_k = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * KVH * max_decode_pos * dh) catch return error.OutOfMemory,
        .dec_self_v = alloc.alloc(f32, @as(usize, cfg.decoder_layers) * KVH * max_decode_pos * dh) catch return error.OutOfMemory,
        .dws = .{
            .x = alloc.alloc(f32, dd) catch return error.OutOfMemory,
            .h = alloc.alloc(f32, dd) catch return error.OutOfMemory,
            .q = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
            .k = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
            .v = alloc.alloc(f32, kvdim) catch return error.OutOfMemory,
            .att = alloc.alloc(f32, qdim) catch return error.OutOfMemory,
            .tmp = alloc.alloc(f32, dd) catch return error.OutOfMemory,
            .fbuf = alloc.alloc(f32, 2 * @as(usize, cfg.dec_intermediate)) catch return error.OutOfMemory,
            .scores = alloc.alloc(f32, @max(max_decode_pos, @as(usize, cfg.max_position_embeddings))) catch return error.OutOfMemory,
        },
        .logits = alloc.alloc(f32, cfg.vocab_size) catch return error.OutOfMemory,
        .max_decode_pos = max_decode_pos,
    };
    @memset(sess.conv1_ring, 0);
    @memset(sess.conv2_ring, 0);
    return sess;
}

fn streamConvAt(ring: []const f32, count: usize, channels: usize, idx_back: usize) []const f32 {
    const idx = (count - 1) -| idx_back;
    return ring[(idx % 5) * channels ..][0..channels];
}

fn streamProcessFrame(sess: *StreamSession, input_frame: []const f32, valid: bool) LoadError!void {
    const m = sess.model;
    const cfg = m.cfg;
    const ed: usize = cfg.enc_d_model;
    const fl: usize = cfg.frame_len;
    var sum: f64 = 0;
    for (input_frame) |v| sum += v;
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(fl)));
    var ss: f64 = 0;
    for (input_frame) |v| {
        const c = v - mean;
        ss += @as(f64, c) * c;
    }
    const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(fl)) + 1e-6));
    const compk = @exp(m.log_k);
    for (0..fl) |i| sess.frame[i] = std.math.asinh(compk * ((input_frame[i] - mean) / rms));
    matVec(m.linear_w, sess.frame, null, sess.emb, 1);
    dispatch.siluInPlace(sess.emb);
    if (!valid) @memset(sess.emb, 0);

    const fi = sess.frame_index;
    @memcpy(sess.conv1_ring[(fi % 5) * ed ..][0..ed], sess.emb);
    if (fi % 2 == 0) {
        @memset(sess.win1, 0);
        for (0..5) |kk| {
            const src = @as(i64, @intCast(fi)) - 4 + @as(i64, @intCast(kk));
            if (src >= 0) {
                const row = streamConvAt(sess.conv1_ring, fi + 1, ed, fi - @as(usize, @intCast(src)));
                @memcpy(sess.win1[kk * ed ..][0..ed], row);
            }
        }
        const w1 = dt.TensorView{ .bytes = std.mem.sliceAsBytes(m.conv1_wt), .shape = .{ 2 * ed, 5 * ed, 0, 0 }, .ndim = 2 };
        matVec(w1, sess.win1, m.conv1_b, sess.conv1_out, sess.threads);
        dispatch.siluInPlace(sess.conv1_out);
        const ci = sess.conv1_count;
        @memcpy(sess.conv2_ring[(ci % 5) * 2 * ed ..][0 .. 2 * ed], sess.conv1_out);
        if (ci % 2 == 0) {
            @memset(sess.win2, 0);
            for (0..5) |kk| {
                const src = @as(i64, @intCast(ci)) - 4 + @as(i64, @intCast(kk));
                if (src >= 0) {
                    const row = streamConvAt(sess.conv2_ring, ci + 1, 2 * ed, ci - @as(usize, @intCast(src)));
                    @memcpy(sess.win2[kk * 2 * ed ..][0 .. 2 * ed], row);
                }
            }
            const w2 = dt.TensorView{ .bytes = std.mem.sliceAsBytes(m.conv2_wt), .shape = .{ ed, 5 * 2 * ed, 0, 0 }, .ndim = 2 };
            matVec(w2, sess.win2, m.conv2_b, sess.conv2_out, sess.threads);
            try streamPushEncoderFrame(sess, sess.conv2_out, false);
        }
        sess.conv1_count += 1;
    }
    sess.frame_index += 1;
}

fn streamEmitEncoderRow(sess: *StreamSession, pos: usize, row: []const f32) LoadError!void {
    const m = sess.model;
    const cfg = m.cfg;
    const ed: usize = cfg.enc_d_model;
    if (pos >= cfg.max_position_embeddings) return error.DimensionMismatch;
    dispatch.layerNorm(sess.enc_row, row, m.enc_ln_w, null, 1e-5);
    if (m.adapter_proj) |pw| {
        for (0..ed) |j| sess.enc_row[j] += m.pos_emb.valueAtF32(pos * ed + j);
        matVec(pw, sess.enc_row, null, sess.adapt_row, 1);
    } else {
        for (0..ed) |j| sess.adapt_row[j] = sess.enc_row[j] + m.pos_emb.valueAtF32(pos * ed + j);
    }
    for (m.dec_layers, 0..) |*layer, li| {
        matVec(layer.cross_attn.k_w, sess.adapt_row, null, sess.proj_k, sess.threads);
        matVec(layer.cross_attn.v_w, sess.adapt_row, null, sess.proj_v, sess.threads);
        try sess.cross_k[li].append(sess.alloc, sess.proj_k);
        try sess.cross_v[li].append(sess.alloc, sess.proj_v);
    }
    sess.memory_len += 1;
}

fn streamDrainLayer(sess: *StreamSession, li: usize, final: bool) LoadError!void {
    const layer = &sess.layers[li];
    while (try layer.computeNext(sess.model.cfg, final)) {
        if (li + 1 == sess.layers.len) {
            try streamEmitEncoderRow(sess, layer.output_count - 1, layer.outrow);
        } else {
            try streamAppendLayerInput(sess, li + 1, layer.outrow, final);
        }
    }
}

fn streamDrainLayerFinal(sess: *StreamSession, li: usize) LoadError!void {
    const layer = &sess.layers[li];
    while (try layer.computeNext(sess.model.cfg, true)) {
        if (li + 1 == sess.layers.len) {
            try streamEmitEncoderRow(sess, layer.output_count - 1, layer.outrow);
        } else {
            try sess.layers[li + 1].appendInput(sess.model.cfg, layer.outrow);
        }
    }
}

fn streamAppendLayerInput(sess: *StreamSession, li: usize, row: []const f32, final: bool) LoadError!void {
    try sess.layers[li].appendInput(sess.model.cfg, row);
    try streamDrainLayer(sess, li, final);
}

fn streamPushEncoderFrame(sess: *StreamSession, row: []const f32, final: bool) LoadError!void {
    try streamAppendLayerInput(sess, 0, row, final);
}

pub fn streamFeed(sess: *StreamSession, samples: []const f32) LoadError!void {
    if (sess.finalized) return error.InvalidConfig;
    const fl: usize = sess.model.cfg.frame_len;
    var off: usize = 0;
    while (off < samples.len) {
        const need = fl - sess.sample_len;
        const n = @min(need, samples.len - off);
        @memcpy(sess.sample_buf[sess.sample_len..][0..n], samples[off .. off + n]);
        sess.sample_len += n;
        off += n;
        if (sess.sample_len == fl) {
            try streamProcessFrame(sess, sess.sample_buf, true);
            sess.sample_len = 0;
        }
    }
}

pub fn streamFinalizeEncoder(sess: *StreamSession) LoadError!void {
    if (sess.finalized) return;
    if (sess.sample_len != 0) {
        @memset(sess.sample_buf[sess.sample_len..], 0);
        // HF input padding masks the trailing partial frame after embedding.
        try streamProcessFrame(sess, sess.sample_buf, false);
        sess.sample_len = 0;
    }
    for (0..sess.layers.len) |li| {
        try streamDrainLayerFinal(sess, li);
    }
    sess.finalized = true;
}

fn attentionBlocks(out: []f32, q: []const f32, kb: *const RowBlocks, vb: *const RowBlocks, tk: usize, heads: usize, kv_heads: usize, dh: usize, scores: []f32) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const group = heads / kv_heads;
    const kvdim = kv_heads * dh;
    for (0..heads) |h| {
        const kvh = h / group;
        const qq = q[h * dh ..][0..dh];
        for (0..tk) |t| {
            const row = kb.row(t);
            scores[t] = dispatch.dotF32(qq, row[kvh * dh ..][0..dh]) * scale;
        }
        dispatch.softmaxInPlace(scores[0..tk]);
        const oo = out[h * dh ..][0..dh];
        @memset(oo, 0);
        for (0..tk) |t| {
            const row = vb.row(t);
            const w = scores[t];
            for (0..dh) |j| oo[j] += w * row[kvh * dh + j];
        }
        _ = kvdim;
    }
}

fn streamDecStep(sess: *StreamSession, token: u32, logits: []f32) LoadError!void {
    const m = sess.model;
    const cfg = m.cfg;
    const H: usize = cfg.decoder_heads;
    const KVH: usize = cfg.decoder_kv_heads;
    const dh: usize = cfg.dec_head_dim;
    const ff: usize = cfg.dec_intermediate;
    const pos = sess.dec_pos;
    if (pos >= sess.max_decode_pos) return error.DimensionMismatch;
    const ws = sess.dws;
    dispatch.copyRow(ws.x, m.embed, token);
    for (m.dec_layers, 0..) |*layer, li| {
        dispatch.layerNorm(ws.h, ws.x, layer.ln1_w, null, 1e-5);
        matVec(layer.self_attn.q_w, ws.h, null, ws.q, sess.threads);
        matVec(layer.self_attn.k_w, ws.h, null, ws.k, sess.threads);
        matVec(layer.self_attn.v_w, ws.h, null, ws.v, sess.threads);
        ropeHeads(ws.q, H, dh, m.dec_rot_dim, m.dec_cos, m.dec_sin, pos);
        ropeHeads(ws.k, KVH, dh, m.dec_rot_dim, m.dec_cos, m.dec_sin, pos);
        for (0..KVH) |hh| {
            @memcpy(sess.dec_self_k[((li * KVH + hh) * sess.max_decode_pos + pos) * dh ..][0..dh], ws.k[hh * dh ..][0..dh]);
            @memcpy(sess.dec_self_v[((li * KVH + hh) * sess.max_decode_pos + pos) * dh ..][0..dh], ws.v[hh * dh ..][0..dh]);
        }
        attentionPacked(ws.att, ws.q, sess.dec_self_k[li * KVH * sess.max_decode_pos * dh ..], sess.dec_self_v[li * KVH * sess.max_decode_pos * dh ..], pos + 1, sess.max_decode_pos, H, KVH, dh, ws.scores);
        matVec(layer.self_attn.o_w, ws.att, null, ws.tmp, sess.threads);
        dispatch.addInPlace(ws.x, ws.tmp);
        dispatch.layerNorm(ws.h, ws.x, layer.ln2_w, null, 1e-5);
        matVec(layer.cross_attn.q_w, ws.h, null, ws.q, sess.threads);
        attentionBlocks(ws.att, ws.q, &sess.cross_k[li], &sess.cross_v[li], sess.memory_len, H, KVH, dh, ws.scores);
        matVec(layer.cross_attn.o_w, ws.att, null, ws.tmp, sess.threads);
        dispatch.addInPlace(ws.x, ws.tmp);
        dispatch.layerNorm(ws.h, ws.x, layer.ln3_w, null, 1e-5);
        matVec(layer.fc1_w, ws.h, layer.fc1_b, ws.fbuf, sess.threads);
        for (0..ff) |j| {
            const gate = ws.fbuf[ff + j];
            ws.fbuf[j] = ws.fbuf[j] * (gate / (1.0 + @exp(-gate)));
        }
        matVec(layer.fc2_w, ws.fbuf[0..ff], layer.fc2_b, ws.tmp, sess.threads);
        dispatch.addInPlace(ws.x, ws.tmp);
    }
    dispatch.layerNorm(ws.x, ws.x, m.dec_ln_w, null, 1e-5);
    matVec(m.lm_head, ws.x, null, logits, sess.threads);
    sess.dec_pos = pos + 1;
}

/// Greedy-decode the current committed encoder memory into `out_ids` and
/// return the token count. This intentionally starts from BOS on every call:
/// appending cross-attention memory can revise earlier predictions, so decoder
/// self-KV from a previous partial hypothesis is not a valid committed state.
pub fn streamDecode(sess: *StreamSession, out_ids: []u32, params: common.DecodeParams) LoadError!usize {
    if (sess.memory_len == 0) return 0;
    sess.dec_pos = 0;
    const cfg = sess.model.cfg;
    const logits = sess.logits;
    var produced: usize = 0;
    var next: u32 = cfg.bos_id;
    const limit = @min(out_ids.len, sess.max_decode_pos - 1);
    var step: usize = 0;
    while (step < limit) : (step += 1) {
        try streamDecStep(sess, next, logits);
        common.applySuppress(logits, params, step == 0);
        next = common.argmaxPenalty(logits, out_ids[0..produced], params.repetition_penalty);
        if (common.isEos(params.eos_ids, next) or next == cfg.eos_id) break;
        out_ids[produced] = next;
        produced += 1;
        if (common.isDegenerateLoop(out_ids[0..produced])) break;
    }
    return produced;
}
