const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.CohereCfg;

fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}
fn req(table: st.TensorTable, name: []const u8) LoadError!dt.TensorView {
    return table.get(name) orelse return error.MissingTensor;
}
fn loadF32(table: st.TensorTable, alloc: std.mem.Allocator, name: []const u8) LoadError![]f32 {
    const v = try req(table, name);
    return v.materializeF32(alloc) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}
fn loadF32Field(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8, field: []const u8) LoadError![]f32 {
    return loadF32(table, alloc, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}
fn loadViewField(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8, field: []const u8) LoadError!dt.TensorView {
    return req(table, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}

const EncLayer = struct {
    ln_ff1_w: []const f32,
    ff1_gate_w: dt.TensorView,
    ff1_gate_b: []const f32,
    ff1_up_w: dt.TensorView,
    ff1_up_b: []const f32,
    ff1_down_w: dt.TensorView,
    ff1_down_b: []const f32,
    ln_att_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    o_b: []const f32,
    q_norm_w: []const f32,
    k_norm_w: []const f32,
    ln_conv_w: []const f32,
    pw1_w: dt.TensorView,
    pw1_b: []const f32,
    dw_w: []const f32,
    dw_b: []const f32,
    pw2_w: dt.TensorView,
    pw2_b: []const f32,
    ln_ff2_w: []const f32,
    ff2_gate_w: dt.TensorView,
    ff2_gate_b: []const f32,
    ff2_up_w: dt.TensorView,
    ff2_up_b: []const f32,
    ff2_down_w: dt.TensorView,
    ff2_down_b: []const f32,
};

const DecLayer = struct {
    self_norm_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    q_norm_w: []const f32,
    k_norm_w: []const f32,
    cross_norm_w: []const f32,
    cq_w: dt.TensorView,
    ck_w: dt.TensorView,
    cv_w: dt.TensorView,
    co_w: dt.TensorView,
    cq_norm_w: []const f32,
    ck_norm_w: []const f32,
    ffn_norm_w: []const f32,
    gate_w: dt.TensorView,
    up_w: dt.TensorView,
    down_w: dt.TensorView,
};

pub const CohereModel = struct {
    cfg: Cfg,
    sub_c0_w: []const f32,
    sub_c0_b: []const f32,
    sub_dw1_w: []const f32,
    sub_dw1_b: []const f32,
    sub_pw1_w: []const f32,
    sub_pw1_b: []const f32,
    sub_dw2_w: []const f32,
    sub_dw2_b: []const f32,
    sub_pw2_w: []const f32,
    sub_pw2_b: []const f32,
    sub_out_w: dt.TensorView,
    sub_out_b: []const f32,
    enc_layers: []const EncLayer,
    enc_final_w: []const f32,
    dec_layers: []const DecLayer,
    dec_final_w: []const f32,
    embed: dt.TensorView,
    bridge_w: dt.TensorView,
};

fn foldBatchNorm(
    alloc: std.mem.Allocator,
    table: st.TensorTable,
    prefix: []const u8,
    channels: usize,
    kernel: usize,
) LoadError!struct { w: []const f32, b: []const f32 } {
    const dw_w = try loadF32Field(alloc, table, prefix, "conv.depthwise_conv.weight");
    const dw_b = try loadF32Field(alloc, table, prefix, "conv.depthwise_conv.bias");
    const gamma = try loadF32Field(alloc, table, prefix, "conv.batch_norm.weight");
    const beta = try loadF32Field(alloc, table, prefix, "conv.batch_norm.bias");
    const mean = try loadF32Field(alloc, table, prefix, "conv.batch_norm.running_mean");
    const varr = try loadF32Field(alloc, table, prefix, "conv.batch_norm.running_var");
    if (dw_w.len != channels * kernel or dw_b.len != channels or gamma.len != channels or beta.len != channels or mean.len != channels or varr.len != channels) return error.DimensionMismatch;
    const eps_bn: f32 = 1e-5;
    const w = try alloc.alloc(f32, dw_w.len);
    const b = try alloc.alloc(f32, channels);
    for (0..channels) |c| {
        const s = gamma[c] / @sqrt(varr[c] + eps_bn);
        for (0..kernel) |k| w[c * kernel + k] = dw_w[c * kernel + k] * s;
        b[c] = (dw_b[c] - mean[c]) * s + beta[c];
    }
    return .{ .w = w, .b = b };
}

fn expectMat(v: dt.TensorView, rows: usize, cols: usize) LoadError!void {
    if (v.ndim != 2 or v.dim(0) != rows or v.dim(1) != cols) return error.DimensionMismatch;
}

fn expectLen(v: []const f32, n: usize) LoadError!void {
    if (v.len != n) return error.DimensionMismatch;
}

fn validateModelShapes(m: *const CohereModel) LoadError!void {
    const cfg = m.cfg;
    const d: usize = cfg.d_model;
    const td: usize = cfg.dec_d_model;
    const heads: usize = cfg.encoder_heads;
    const dh: usize = if (cfg.enc_head_dim != 0) cfg.enc_head_dim else d / @max(heads, 1);
    const qd: usize = cfg.decoder_heads * cfg.head_dim;
    const kvd: usize = cfg.decoder_kv_heads * cfg.head_dim;
    const ch: usize = cfg.subsample_channels;
    const sk: usize = cfg.subsample_kernel;
    if (d == 0 or td == 0 or heads == 0 or dh == 0 or d != heads * dh or cfg.decoder_heads == 0 or cfg.decoder_kv_heads == 0 or cfg.head_dim == 0) return error.InvalidConfig;
    try expectLen(m.sub_c0_w, ch * sk * sk);
    try expectLen(m.sub_c0_b, ch);
    try expectLen(m.sub_dw1_w, ch * sk * sk);
    try expectLen(m.sub_dw1_b, ch);
    try expectLen(m.sub_pw1_w, ch * ch);
    try expectLen(m.sub_pw1_b, ch);
    try expectLen(m.sub_dw2_w, ch * sk * sk);
    try expectLen(m.sub_dw2_b, ch);
    try expectLen(m.sub_pw2_w, ch * ch);
    try expectLen(m.sub_pw2_b, ch);
    var freq: usize = cfg.n_mels;
    for (0..3) |_| {
        const pad = (sk - 1) / 2;
        if (freq + 2 * pad < sk) return error.InvalidConfig;
        freq = (freq + 2 * pad - sk) / cfg.subsample_stride + 1;
    }
    try expectMat(m.sub_out_w, d, ch * freq);
    try expectLen(m.sub_out_b, d);
    try expectLen(m.enc_final_w, d);
    try expectMat(m.embed, cfg.vocab_size, td);
    try expectMat(m.bridge_w, td, d);
    try expectLen(m.dec_final_w, td);
    for (m.enc_layers) |layer| {
        const ff = layer.ff1_gate_w.dim(0);
        if (cfg.enc_intermediate != 0 and ff != cfg.enc_intermediate) return error.DimensionMismatch;
        try expectMat(layer.ff1_gate_w, ff, d);
        try expectMat(layer.ff1_up_w, ff, d);
        try expectMat(layer.ff1_down_w, d, ff);
        try expectMat(layer.ff2_gate_w, ff, d);
        try expectMat(layer.ff2_up_w, ff, d);
        try expectMat(layer.ff2_down_w, d, ff);
        try expectLen(layer.ff1_gate_b, ff);
        try expectLen(layer.ff1_up_b, ff);
        try expectLen(layer.ff1_down_b, d);
        try expectLen(layer.ff2_gate_b, ff);
        try expectLen(layer.ff2_up_b, ff);
        try expectLen(layer.ff2_down_b, d);
        try expectMat(layer.q_w, d, d);
        try expectMat(layer.k_w, d, d);
        try expectMat(layer.v_w, d, d);
        try expectMat(layer.o_w, d, d);
        try expectLen(layer.o_b, d);
        try expectLen(layer.q_norm_w, dh);
        try expectLen(layer.k_norm_w, dh);
        if (layer.pw1_w.ndim != 3 or layer.pw1_w.dim(0) != 2 * d or layer.pw1_w.dim(1) != d or layer.pw1_w.dim(2) != 1) return error.DimensionMismatch;
        if (layer.pw2_w.ndim != 3 or layer.pw2_w.dim(0) != d or layer.pw2_w.dim(1) != d or layer.pw2_w.dim(2) != 1) return error.DimensionMismatch;
        try expectLen(layer.pw1_b, 2 * d);
        try expectLen(layer.pw2_b, d);
        try expectLen(layer.dw_w, d * cfg.conv_kernel);
        try expectLen(layer.dw_b, d);
        try expectLen(layer.ln_ff1_w, d);
        try expectLen(layer.ln_att_w, d);
        try expectLen(layer.ln_conv_w, d);
        try expectLen(layer.ln_ff2_w, d);
    }
    for (m.dec_layers) |layer| {
        const ff = layer.gate_w.dim(0);
        if (cfg.dec_intermediate != 0 and ff != cfg.dec_intermediate) return error.DimensionMismatch;
        try expectMat(layer.q_w, qd, td);
        try expectMat(layer.k_w, kvd, td);
        try expectMat(layer.v_w, kvd, td);
        try expectMat(layer.o_w, td, qd);
        try expectMat(layer.cq_w, qd, td);
        try expectMat(layer.ck_w, qd, td);
        try expectMat(layer.cv_w, qd, td);
        try expectMat(layer.co_w, td, qd);
        try expectMat(layer.gate_w, ff, td);
        try expectMat(layer.up_w, ff, td);
        try expectMat(layer.down_w, td, ff);
        try expectLen(layer.q_norm_w, cfg.head_dim);
        try expectLen(layer.k_norm_w, cfg.head_dim);
        try expectLen(layer.cq_norm_w, cfg.head_dim);
        try expectLen(layer.ck_norm_w, cfg.head_dim);
        try expectLen(layer.self_norm_w, td);
        try expectLen(layer.cross_norm_w, td);
        try expectLen(layer.ffn_norm_w, td);
    }
}

fn loadEncLayer(alloc: std.mem.Allocator, table: st.TensorTable, i: usize, channels: usize, kernel: usize) LoadError!EncLayer {
    const p = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
    const folded = try foldBatchNorm(alloc, table, p, channels, kernel);
    return .{
        .ln_ff1_w = try loadF32Field(alloc, table, p, "norm_feed_forward1.weight"),
        .ff1_gate_w = try loadViewField(alloc, table, p, "feed_forward1.gate_proj.weight"),
        .ff1_gate_b = try loadF32Field(alloc, table, p, "feed_forward1.gate_proj.bias"),
        .ff1_up_w = try loadViewField(alloc, table, p, "feed_forward1.up_proj.weight"),
        .ff1_up_b = try loadF32Field(alloc, table, p, "feed_forward1.up_proj.bias"),
        .ff1_down_w = try loadViewField(alloc, table, p, "feed_forward1.down_proj.weight"),
        .ff1_down_b = try loadF32Field(alloc, table, p, "feed_forward1.down_proj.bias"),
        .ln_att_w = try loadF32Field(alloc, table, p, "norm_self_att.weight"),
        .q_w = try loadViewField(alloc, table, p, "self_attn.linear_q.weight"),
        .k_w = try loadViewField(alloc, table, p, "self_attn.linear_k.weight"),
        .v_w = try loadViewField(alloc, table, p, "self_attn.linear_v.weight"),
        .o_w = try loadViewField(alloc, table, p, "self_attn.linear_out.weight"),
        .o_b = try loadF32Field(alloc, table, p, "self_attn.linear_out.bias"),
        .q_norm_w = try loadF32Field(alloc, table, p, "self_attn.q_norm.weight"),
        .k_norm_w = try loadF32Field(alloc, table, p, "self_attn.k_norm.weight"),
        .ln_conv_w = try loadF32Field(alloc, table, p, "norm_conv.weight"),
        .pw1_w = try loadViewField(alloc, table, p, "conv.pointwise_conv1.weight"),
        .pw1_b = try loadF32Field(alloc, table, p, "conv.pointwise_conv1.bias"),
        .dw_w = folded.w,
        .dw_b = folded.b,
        .pw2_w = try loadViewField(alloc, table, p, "conv.pointwise_conv2.weight"),
        .pw2_b = try loadF32Field(alloc, table, p, "conv.pointwise_conv2.bias"),
        .ln_ff2_w = try loadF32Field(alloc, table, p, "norm_feed_forward2.weight"),
        .ff2_gate_w = try loadViewField(alloc, table, p, "feed_forward2.gate_proj.weight"),
        .ff2_gate_b = try loadF32Field(alloc, table, p, "feed_forward2.gate_proj.bias"),
        .ff2_up_w = try loadViewField(alloc, table, p, "feed_forward2.up_proj.weight"),
        .ff2_up_b = try loadF32Field(alloc, table, p, "feed_forward2.up_proj.bias"),
        .ff2_down_w = try loadViewField(alloc, table, p, "feed_forward2.down_proj.weight"),
        .ff2_down_b = try loadF32Field(alloc, table, p, "feed_forward2.down_proj.bias"),
    };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!CohereModel {
    const enc = try alloc.alloc(EncLayer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| {
        enc[i] = try loadEncLayer(alloc, table, i, cfg.d_model, cfg.conv_kernel);
    }
    const dec = try alloc.alloc(DecLayer, cfg.decoder_layers);
    for (0..cfg.decoder_layers) |i| {
        const p = try fmtAlloc(alloc, "transf_decoder._decoder.layers.{d}.", .{i});
        dec[i] = .{
            .self_norm_w = try loadF32Field(alloc, table, p, "self_norm.weight"),
            .q_w = try loadViewField(alloc, table, p, "self_attention.q_proj.weight"),
            .k_w = try loadViewField(alloc, table, p, "self_attention.k_proj.weight"),
            .v_w = try loadViewField(alloc, table, p, "self_attention.v_proj.weight"),
            .o_w = try loadViewField(alloc, table, p, "self_attention.o_proj.weight"),
            .q_norm_w = try loadF32Field(alloc, table, p, "self_attention.q_norm.weight"),
            .k_norm_w = try loadF32Field(alloc, table, p, "self_attention.k_norm.weight"),
            .cross_norm_w = try loadF32Field(alloc, table, p, "cross_norm.weight"),
            .cq_w = try loadViewField(alloc, table, p, "cross_attention.q_proj.weight"),
            .ck_w = try loadViewField(alloc, table, p, "cross_attention.k_proj.weight"),
            .cv_w = try loadViewField(alloc, table, p, "cross_attention.v_proj.weight"),
            .co_w = try loadViewField(alloc, table, p, "cross_attention.o_proj.weight"),
            .cq_norm_w = try loadF32Field(alloc, table, p, "cross_attention.q_norm.weight"),
            .ck_norm_w = try loadF32Field(alloc, table, p, "cross_attention.k_norm.weight"),
            .ffn_norm_w = try loadF32Field(alloc, table, p, "ffn_norm.weight"),
            .gate_w = try loadViewField(alloc, table, p, "ffn.gate_proj.weight"),
            .up_w = try loadViewField(alloc, table, p, "ffn.up_proj.weight"),
            .down_w = try loadViewField(alloc, table, p, "ffn.down_proj.weight"),
        };
    }
    const model = CohereModel{
        .cfg = cfg,
        .sub_c0_w = try loadF32(table, alloc, "encoder.pre_encode.conv.0.weight"),
        .sub_c0_b = try loadF32(table, alloc, "encoder.pre_encode.conv.0.bias"),
        .sub_dw1_w = try loadF32(table, alloc, "encoder.pre_encode.conv.2.weight"),
        .sub_dw1_b = try loadF32(table, alloc, "encoder.pre_encode.conv.2.bias"),
        .sub_pw1_w = try loadF32(table, alloc, "encoder.pre_encode.conv.3.weight"),
        .sub_pw1_b = try loadF32(table, alloc, "encoder.pre_encode.conv.3.bias"),
        .sub_dw2_w = try loadF32(table, alloc, "encoder.pre_encode.conv.5.weight"),
        .sub_dw2_b = try loadF32(table, alloc, "encoder.pre_encode.conv.5.bias"),
        .sub_pw2_w = try loadF32(table, alloc, "encoder.pre_encode.conv.6.weight"),
        .sub_pw2_b = try loadF32(table, alloc, "encoder.pre_encode.conv.6.bias"),
        .sub_out_w = try req(table, "encoder.pre_encode.out.weight"),
        .sub_out_b = try loadF32(table, alloc, "encoder.pre_encode.out.bias"),
        .enc_layers = enc,
        .enc_final_w = try loadF32(table, alloc, "encoder.final_norm.weight"),
        .dec_layers = dec,
        .dec_final_w = try loadF32(table, alloc, "transf_decoder._decoder.final_norm.weight"),
        .embed = try req(table, "transf_decoder._decoder.embedding.token_embedding.weight"),
        .bridge_w = try req(table, "transf_decoder._decoder.encoder_bridge.weight"),
    };
    try validateModelShapes(&model);
    return model;
}

fn swigluFFN(
    alloc: std.mem.Allocator,
    gate_w: dt.TensorView,
    gate_b: ?[]const f32,
    up_w: dt.TensorView,
    up_b: ?[]const f32,
    down_w: dt.TensorView,
    down_b: ?[]const f32,
    x: []const f32,
    out: []f32,
    threads: u32,
) LoadError!void {
    const ff = gate_w.dim(0);
    const g = try alloc.alloc(f32, ff);
    const u = try alloc.alloc(f32, ff);
    dispatch.matVec(gate_w, x, gate_b, g, threads);
    dispatch.matVec(up_w, x, up_b, u, threads);
    const act = try alloc.alloc(f32, ff);
    dispatch.swiglu(act, g, u);
    dispatch.matVec(down_w, act, down_b, out, threads);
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

fn ropeNeoX(v: []f32, cos: []const f32, sin: []const f32) void {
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

fn perHeadNorm(alloc: std.mem.Allocator, buf: []f32, tokens: usize, heads: usize, head_dim: usize, w: []const f32, eps: f32) LoadError!void {
    if (w.len != head_dim) return;
    const tmp = try alloc.alloc(f32, head_dim);
    for (0..tokens) |t| {
        for (0..heads) |h| {
            const seg = buf[(t * heads + h) * head_dim ..][0..head_dim];
            dispatch.rmsNorm(tmp, seg, w, eps);
            @memcpy(seg, tmp);
        }
    }
}

const EncOut = struct { data: []const f32, len: usize };

fn dumpStats(tag: []const u8, x: []const f32) void {
    if (x.len == 0) return;
    var sum: f32 = 0;
    var mx: f32 = 0;
    for (x) |v| {
        sum += v;
        mx = @max(mx, v);
    }
    common.dbgPrint("[cohere] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

fn swigluFFNBatch(
    alloc: std.mem.Allocator,
    gate_w: dt.TensorView,
    gate_b: ?[]const f32,
    up_w: dt.TensorView,
    up_b: ?[]const f32,
    down_w: dt.TensorView,
    down_b: ?[]const f32,
    x: []const f32,
    out: []f32,
    tokens: usize,
    d: usize,
    threads: u32,
) LoadError!void {
    const ff = gate_w.dim(0);
    const g = try alloc.alloc(f32, tokens * ff);
    const u = try alloc.alloc(f32, tokens * ff);
    const act = try alloc.alloc(f32, tokens * ff);
    dispatch.matMulPar(x, d, ff, gate_w, gate_b, g, threads);
    dispatch.matMulPar(x, d, ff, up_w, up_b, u, threads);
    dispatch.swiglu(act, g, u);
    dispatch.matMulPar(act, ff, d, down_w, down_b, out, threads);
}

fn encode(self: *const CohereModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32, debug_dump: bool) LoadError!EncOut {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const eps: f32 = @floatCast(cfg.enc_eps);
    const ch: usize = cfg.subsample_channels;
    var cur_h: usize = mel.frames;
    var cur_w: usize = mel.n_mels;
    var cur = try alloc.alloc(f32, cur_h * cur_w);
    for (0..cur_h) |t| {
        for (0..cur_w) |m| cur[t * cur_w + m] = mel.data[t * mel.n_mels + m];
    }
    var cur_c: usize = 1;
    {
        const nxt = try alloc.alloc(f32, ch * ((cur_h + 2 - 3) / 2 + 1) * ((cur_w + 2 - 3) / 2 + 1));
        dispatch.conv2dS2P1(nxt, cur, self.sub_c0_w, 1, ch, cur_h, cur_w, self.sub_c0_b);
        dispatch.siluInPlace(nxt);
        if (debug_dump) dumpStats("sub.conv0", nxt);
        cur = nxt;
        cur_c = ch;
        cur_h = (cur_h + 2 - 3) / 2 + 1;
        cur_w = (cur_w + 2 - 3) / 2 + 1;
    }
    const dw_ws = [_][]const f32{ self.sub_dw1_w, self.sub_dw2_w };
    const dw_bs = [_][]const f32{ self.sub_dw1_b, self.sub_dw2_b };
    const pw_ws = [_][]const f32{ self.sub_pw1_w, self.sub_pw2_w };
    const pw_bs = [_][]const f32{ self.sub_pw1_b, self.sub_pw2_b };
    for (0..2) |stage| {
        const ho = (cur_h + 2 - 3) / 2 + 1;
        const wo = (cur_w + 2 - 3) / 2 + 1;
        const dw_out = try alloc.alloc(f32, cur_c * ho * wo);
        dispatch.depthwiseConv2dS2P1(dw_out, cur, dw_ws[stage], dw_bs[stage], cur_c, cur_h, cur_w);
        const nxt = try alloc.alloc(f32, cur_c * ho * wo);
        dispatch.pointwiseConv2d(nxt, dw_out, pw_ws[stage], pw_bs[stage], cur_c, cur_c, ho, wo);
        dispatch.siluInPlace(nxt);
        if (debug_dump) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "sub.stage{d}", .{stage + 1}) catch "sub.stage?";
            dumpStats(tag, nxt);
        }
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    const flat_dim = cur_c * cur_w;
    const t_len = cur_h;
    const x = try alloc.alloc(f32, t_len * d);
    const flat_all = try alloc.alloc(f32, t_len * flat_dim);
    for (0..t_len) |t| {
        for (0..cur_c) |c| {
            for (0..cur_w) |f| flat_all[t * flat_dim + c * cur_w + f] = cur[(c * cur_h + t) * cur_w + f];
        }
    }
    dispatch.matMulPar(flat_all, flat_dim, d, self.sub_out_w, self.sub_out_b, x, threads);
    if (debug_dump) dumpStats("enc.subsample", x);
    const t = t_len;
    const heads: usize = cfg.encoder_heads;
    const dh: usize = if (cfg.enc_head_dim != 0) cfg.enc_head_dim else d / heads;
    const hbuf = try alloc.alloc(f32, t * d);
    const qbuf = try alloc.alloc(f32, t * d);
    const kbuf = try alloc.alloc(f32, t * d);
    const vbuf = try alloc.alloc(f32, t * d);
    const abuf = try alloc.alloc(f32, t * d);
    const tmp = try alloc.alloc(f32, t * d);
    const scores = try alloc.alloc(f32, t);
    const cos_sin = try alloc.alloc(f32, dh);
    // Encoder-layer temporaries are large (especially the two SwiGLU
    // workspaces, which scale with width x frames x layers). They are dead
    // before the next layer, so recycle one retained-capacity scratch arena
    // rather than accumulating hundreds of MiB in the caller's arena.
    var layer_scratch_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer layer_scratch_arena.deinit();
    for (self.enc_layers, 0..) |*layer, li| {
        const scratch_alloc = layer_scratch_arena.allocator();
        dispatch.rmsNormRows(hbuf, x, layer.ln_ff1_w, eps, d, threads);
        try swigluFFNBatch(scratch_alloc, layer.ff1_gate_w, layer.ff1_gate_b, layer.ff1_up_w, layer.ff1_up_b, layer.ff1_down_w, layer.ff1_down_b, hbuf, tmp, t, d, threads);
        dispatch.addScaled(x, tmp[0 .. t * d], 0.5);
        dispatch.rmsNormRows(hbuf, x, layer.ln_att_w, eps, d, threads);
        dispatch.matMulPar(hbuf, d, d, layer.q_w, null, qbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.k_w, null, kbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.v_w, null, vbuf, threads);
        try perHeadNorm(scratch_alloc, qbuf, t, heads, dh, layer.q_norm_w, eps);
        try perHeadNorm(scratch_alloc, kbuf, t, heads, dh, layer.k_norm_w, eps);
        for (0..t) |i| {
            ropeTable(i, dh, cfg.rope_theta, cos_sin[0 .. dh / 2], cos_sin[dh / 2 ..][0 .. dh / 2]);
            for (0..heads) |hd| {
                ropeNeoX(qbuf[(i * heads + hd) * dh ..][0..dh], cos_sin[0 .. dh / 2], cos_sin[dh / 2 ..][0 .. dh / 2]);
                ropeNeoX(kbuf[(i * heads + hd) * dh ..][0..dh], cos_sin[0 .. dh / 2], cos_sin[dh / 2 ..][0 .. dh / 2]);
            }
        }
        common.attention(abuf, qbuf, kbuf, vbuf, t, t, d, heads, false, 0, scores);
        dispatch.matMulPar(abuf, d, d, layer.o_w, layer.o_b, tmp, threads);
        dispatch.addInPlace(x, tmp[0 .. t * d]);
        dispatch.rmsNormRows(hbuf, x, layer.ln_conv_w, eps, d, threads);
        const pw1_out = try scratch_alloc.alloc(f32, t * 2 * d);
        dispatch.matMulPar(hbuf, d, 2 * d, layer.pw1_w, layer.pw1_b, pw1_out, threads);
        const dw_in = try scratch_alloc.alloc(f32, d * t);
        for (0..t) |i| {
            for (0..d) |c| {
                const a = pw1_out[i * 2 * d + c];
                const g = pw1_out[i * 2 * d + d + c];
                dw_in[c * t + i] = a / (1.0 + @exp(-g));
            }
        }
        const dw_out = try scratch_alloc.alloc(f32, d * t);
        dispatch.depthwiseConv1d(dw_out, dw_in, layer.dw_w, d, t, cfg.conv_kernel, 1, cfg.conv_kernel / 2, layer.dw_b, t);
        dispatch.siluInPlace(dw_out);
        for (0..t) |i| {
            for (0..d) |c| hbuf[i * d + c] = dw_out[c * t + i];
        }
        dispatch.matMulPar(hbuf, d, d, layer.pw2_w, layer.pw2_b, tmp, threads);
        dispatch.addInPlace(x, tmp[0 .. t * d]);
        dispatch.rmsNormRows(hbuf, x, layer.ln_ff2_w, eps, d, threads);
        try swigluFFNBatch(scratch_alloc, layer.ff2_gate_w, layer.ff2_gate_b, layer.ff2_up_w, layer.ff2_up_b, layer.ff2_down_w, layer.ff2_down_b, hbuf, tmp, t, d, threads);
        dispatch.addScaled(x, tmp[0 .. t * d], 0.5);
        if (debug_dump and (li == 0 or li == 1 or li == self.enc_layers.len - 1)) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "enc.layer{d}", .{li}) catch "enc.layer?";
            dumpStats(tag, x);
        }
        _ = layer_scratch_arena.reset(.retain_capacity);
    }
    if (self.enc_final_w.len == d) {
        dispatch.rmsNormRows(tmp, x, self.enc_final_w, eps, d, threads);
        @memcpy(x, tmp[0 .. t * d]);
    }
    if (debug_dump) dumpStats("enc.final", x);
    return .{ .data = x, .len = t };
}

fn attentionGQA(
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tq: usize,
    tk: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    causal: bool,
    q_offset: usize,
    scores: []f32,
) void {
    const group = q_heads / @max(kv_heads, 1);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    for (0..tq) |t| {
        const allowed = if (causal) @min(q_offset + t + 1, tk) else tk;
        for (0..q_heads) |h| {
            const kvh = @min(h / group, kv_heads - 1);
            const sc = scores[0..allowed];
            for (0..allowed) |s| {
                var acc: f32 = 0;
                for (0..head_dim) |j| acc += q[t * q_heads * head_dim + h * head_dim + j] * kk[s * kv_heads * head_dim + kvh * head_dim + j];
                sc[s] = acc * scale;
            }
            dispatch.softmaxInPlace(sc);
            for (0..head_dim) |j| {
                var acc: f32 = 0;
                for (0..allowed) |s| acc += sc[s] * vv[s * kv_heads * head_dim + kvh * head_dim + j];
                out[t * q_heads * head_dim + h * head_dim + j] = acc;
            }
        }
    }
}

pub fn buildPrompt(tok: *tokenizer_mod.Tokenizer, lang: []const u8, mode: []const u8) LoadError![]const u32 {
    const alloc = tok.alloc;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    try ids.append(alloc, try tok.findSpecial("▁"));
    try ids.append(alloc, try tok.findSpecial("<|startofcontext|>"));
    try ids.append(alloc, try tok.findSpecial("<|startoftranscript|>"));
    try ids.append(alloc, try tok.findSpecial("<|pnc|>"));
    {
        var buf: [64]u8 = undefined;
        const nm = std.fmt.bufPrint(&buf, "<|{s}|>", .{mode}) catch return error.MissingSpecialToken;
        try ids.append(alloc, try tok.findSpecial(nm));
    }
    if (std.mem.eql(u8, lang, "auto") or lang.len == 0) {
        try ids.append(alloc, try tok.findSpecial("<|unklang|>"));
    } else {
        var buf: [64]u8 = undefined;
        const nm = std.fmt.bufPrint(&buf, "<|{s}|>", .{lang}) catch return error.MissingSpecialToken;
        try ids.append(alloc, try tok.findSpecial(nm));
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

pub fn transcribe(
    self: *const CohereModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    tok: *tokenizer_mod.Tokenizer,
    lang: []const u8,
    params: common.DecodeParams,
) LoadError![]const u32 {
    const enc = try encode(self, alloc, mel, params.threads, params.debug_dump);
    const cfg = self.cfg;
    const text_d: usize = cfg.dec_d_model;
    const eps: f32 = @floatCast(cfg.dec_eps);
    const q_heads: usize = cfg.decoder_heads;
    const kv_heads: usize = cfg.decoder_kv_heads;
    const head_dim: usize = cfg.head_dim;
    const vocab: usize = if (cfg.vocab_size != 0) cfg.vocab_size else self.embed.dim(0);
    if (!std.mem.eql(u8, params.cohere_mode, "verbatim") and !std.mem.eql(u8, params.cohere_mode, "clean")) return error.InvalidConfig;
    const prompt = try buildPrompt(tok, lang, params.cohere_mode);
    // KV storage only needs the positions this invocation can actually
    // visit. In particular, do not allocate the checkpoint's full 4096-pos
    // cache for a typical bounded greedy decode (the full model's cache is
    // otherwise 128 MiB per transcription).
    const max_new = common.generationNewTokenCap(params, prompt.len);
    const needed_pos = prompt.len + max_new;
    const max_pos: usize = @min(@as(usize, cfg.max_position_embeddings), needed_pos);
    if (max_pos < prompt.len) return error.InvalidConfig;
    const bridged = try alloc.alloc(f32, enc.len * text_d);
    for (0..enc.len) |t| {
        dispatch.matVec(self.bridge_w, enc.data[t * cfg.d_model ..][0..cfg.d_model], null, bridged[t * text_d ..][0..text_d], params.threads);
    }
    const self_k = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const self_v = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const cross_k = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * q_heads * head_dim);
    const cross_v = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * q_heads * head_dim);
    for (self.dec_layers, 0..) |*layer, li| {
        const ck_all = try alloc.alloc(f32, enc.len * q_heads * head_dim);
        for (0..enc.len) |t| {
            dispatch.matVec(layer.ck_w, bridged[t * text_d ..][0..text_d], null, ck_all[t * q_heads * head_dim ..][0..q_heads * head_dim], params.threads);
        }
        try perHeadNorm(alloc, ck_all, enc.len, q_heads, head_dim, layer.ck_norm_w, eps);
        @memcpy(cross_k[li * enc.len * q_heads * head_dim ..][0..enc.len * q_heads * head_dim], ck_all);
        for (0..enc.len) |t| {
            dispatch.matVec(layer.cv_w, bridged[t * text_d ..][0..text_d], null, cross_v[(li * enc.len + t) * q_heads * head_dim ..][0..q_heads * head_dim], params.threads);
        }
    }
    const logits = try alloc.alloc(f32, vocab);
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, prompt);
    var pos: usize = 0;
    const stepOne = struct {
        self_m: *const CohereModel,
        alloc: std.mem.Allocator,
        scratch_arena: *std.heap.ArenaAllocator,
        enc_len: usize,
        cross_k: []const f32,
        cross_v: []const f32,
        self_k: []f32,
        self_v: []f32,
        pos: *usize,
        max_pos: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        text_d: usize,
        eps: f32,
        threads: u32,
        fn run(s: *@This(), token: u32, lg: []f32) LoadError!void {
            defer _ = s.scratch_arena.reset(.retain_capacity);
            const scratch_alloc = s.scratch_arena.allocator();
            const p = s.pos.*;
            if (p >= s.max_pos) return error.DimensionMismatch;
            const d = s.text_d;
            const x = try scratch_alloc.alloc(f32, d);
            dispatch.copyRow(x, s.self_m.embed, token);
            const h = try scratch_alloc.alloc(f32, d);
            const q = try scratch_alloc.alloc(f32, s.q_heads * s.head_dim);
            const kk = try scratch_alloc.alloc(f32, s.kv_heads * s.head_dim);
            const vv = try scratch_alloc.alloc(f32, s.kv_heads * s.head_dim);
            const att = try scratch_alloc.alloc(f32, s.q_heads * s.head_dim);
            const tmp = try scratch_alloc.alloc(f32, d);
            const scores = try scratch_alloc.alloc(f32, @max(s.max_pos, s.enc_len));
            const cos_sin = try scratch_alloc.alloc(f32, s.head_dim);
            ropeTable(p, s.head_dim, s.self_m.cfg.rope_theta, cos_sin[0 .. s.head_dim / 2], cos_sin[s.head_dim / 2 ..][0 .. s.head_dim / 2]);
            const cs = cos_sin[0 .. s.head_dim / 2];
            const sn = cos_sin[s.head_dim / 2 ..][0 .. s.head_dim / 2];
            for (s.self_m.dec_layers, 0..) |*layer, li| {
                dispatch.rmsNorm(h, x, layer.self_norm_w, s.eps);
                dispatch.matVec(layer.q_w, h, null, q, s.threads);
                dispatch.matVec(layer.k_w, h, null, kk, s.threads);
                dispatch.matVec(layer.v_w, h, null, vv, s.threads);
                try perHeadNorm(scratch_alloc, q, 1, s.q_heads, s.head_dim, layer.q_norm_w, s.eps);
                try perHeadNorm(scratch_alloc, kk, 1, s.kv_heads, s.head_dim, layer.k_norm_w, s.eps);
                for (0..s.q_heads) |hd| ropeNeoX(q[hd * s.head_dim ..][0..s.head_dim], cs, sn);
                for (0..s.kv_heads) |hd| ropeNeoX(kk[hd * s.head_dim ..][0..s.head_dim], cs, sn);
                @memcpy(s.self_k[(li * s.max_pos + p) * s.kv_heads * s.head_dim ..][0..s.kv_heads * s.head_dim], kk);
                @memcpy(s.self_v[(li * s.max_pos + p) * s.kv_heads * s.head_dim ..][0..s.kv_heads * s.head_dim], vv);
                const sk = s.self_k[li * s.max_pos * s.kv_heads * s.head_dim ..][0..(p + 1) * s.kv_heads * s.head_dim];
                const sv = s.self_v[li * s.max_pos * s.kv_heads * s.head_dim ..][0..(p + 1) * s.kv_heads * s.head_dim];
                attentionGQA(att, q, sk, sv, 1, p + 1, s.q_heads, s.kv_heads, s.head_dim, true, p, scores);
                dispatch.matVec(layer.o_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.cross_norm_w, s.eps);
                dispatch.matVec(layer.cq_w, h, null, q, s.threads);
                try perHeadNorm(scratch_alloc, q, 1, s.q_heads, s.head_dim, layer.cq_norm_w, s.eps);
                const ck = s.cross_k[li * s.enc_len * s.q_heads * s.head_dim ..][0..s.enc_len * s.q_heads * s.head_dim];
                const cv = s.cross_v[li * s.enc_len * s.q_heads * s.head_dim ..][0..s.enc_len * s.q_heads * s.head_dim];
                attentionGQA(att, q, ck, cv, 1, s.enc_len, s.q_heads, s.q_heads, s.head_dim, false, 0, scores);
                dispatch.matVec(layer.co_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.ffn_norm_w, s.eps);
                try swigluFFN(scratch_alloc, layer.gate_w, null, layer.up_w, null, layer.down_w, null, h, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
            }
            dispatch.rmsNorm(h, x, s.self_m.dec_final_w, s.eps);
            dispatch.matVec(s.self_m.embed, h, null, lg, s.threads);
            s.pos.* = p + 1;
        }
    };
    var step_scratch_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer step_scratch_arena.deinit();
    var ctx = stepOne{
        .self_m = self,
        .alloc = alloc,
        .scratch_arena = &step_scratch_arena,
        .enc_len = enc.len,
        .cross_k = cross_k,
        .cross_v = cross_v,
        .self_k = self_k,
        .self_v = self_v,
        .pos = &pos,
        .max_pos = max_pos,
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .text_d = text_d,
        .eps = eps,
        .threads = params.threads,
    };
    for (prompt) |pid| try ctx.run(pid, logits);
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    var step: usize = 0;
    while (step < max_new and pos < max_pos) : (step += 1) {
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (params.debug_dump and step < 6) {
            common.dbgPrint("[cohere] step={d} next={d} logit={d:.3}\n", .{ step, next, logits[next] });
        }
        if (common.isEos(params.eos_ids, next)) break;
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        if (common.isDegenerateLoop(history.items)) break;
        try ctx.run(next, logits);
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}
