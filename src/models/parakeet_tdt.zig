//! Parakeet TDT (Token-and-Duration Transducer) inference.
//!
//! Architecture: non-streaming FastConformer encoder (symmetric-padding
//! subsampling/convs, full-context Transformer-XL relative-position
//! attention, BatchNorm convolution module) with an LSTM prediction
//! network and a joint head of width vocab+durations. Greedy decoding
//! advances the encoder frame pointer by the predicted duration, forcing
//! at least one frame on blank emissions (mirrors the HF transformers
//! `ParakeetForTDT` / NeMo TDT greedy decoding).
//!
//! Shares the relative-position table construction and the dispatch
//! kernels with the Nemotron implementation; the encoder semantics
//! (padding, norm type, attention masking) genuinely differ, so the
//! layer pipeline is implemented separately here.

const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.ParakeetTdtCfg;

fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}
fn reqView(table: st.TensorTable, name: []const u8) LoadError!dt.TensorView {
    if (table.get(name)) |v| return v;
    return table.getBySuffix(name) orelse return error.MissingTensor;
}
fn reqF32(table: st.TensorTable, alloc: std.mem.Allocator, name: []const u8) LoadError![]const f32 {
    const v = try reqView(table, name);
    return v.materializeF32(alloc);
}
fn optF32(table: st.TensorTable, alloc: std.mem.Allocator, name: []const u8) LoadError!?[]const f32 {
    const v = table.get(name) orelse table.getBySuffix(name) orelse return null;
    return try v.materializeF32(alloc);
}
fn reqF32P(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError![]const f32 {
    return reqF32(table, alloc, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}
fn optF32P(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!?[]const f32 {
    return optF32(table, alloc, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}
fn reqViewP(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!dt.TensorView {
    return reqView(table, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}

const EncLayer = struct {
    norm_ff1_w: []const f32,
    norm_ff1_b: []const f32,
    ff1_w1: dt.TensorView,
    ff1_b1: ?[]const f32,
    ff1_w2: dt.TensorView,
    ff1_b2: ?[]const f32,
    norm_att_w: []const f32,
    norm_att_b: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    q_b: ?[]const f32,
    k_b: ?[]const f32,
    v_b: ?[]const f32,
    o_b: ?[]const f32,
    relk_w: dt.TensorView,
    bias_u: []const f32,
    bias_v: []const f32,
    norm_conv_w: []const f32,
    norm_conv_b: []const f32,
    conv_pw1_w: dt.TensorView,
    conv_pw1_b: ?[]const f32,
    conv_dw_w: []const f32,
    conv_dw_b: ?[]const f32,
    /// BatchNorm folded at load: y = x * bn_scale + bn_shift per channel.
    bn_scale: []const f32,
    bn_shift: []const f32,
    conv_pw2_w: dt.TensorView,
    conv_pw2_b: ?[]const f32,
    norm_ff2_w: []const f32,
    norm_ff2_b: []const f32,
    ff2_w1: dt.TensorView,
    ff2_b1: ?[]const f32,
    ff2_w2: dt.TensorView,
    ff2_b2: ?[]const f32,
    norm_out_w: []const f32,
    norm_out_b: []const f32,
};

const LstmLayer = struct {
    w_ih: dt.TensorView,
    w_hh: dt.TensorView,
    b_ih: []const f32,
    b_hh: []const f32,
};

pub const ParakeetModel = struct {
    cfg: Cfg,
    sub_conv_w: []const f32,
    sub_conv_b: []const f32,
    sub_dw_w: [2][]const f32,
    sub_dw_b: [2][]const f32,
    sub_pw_w: [2][]const f32,
    sub_pw_b: [2][]const f32,
    sub_linear_w: dt.TensorView,
    sub_linear_b: []const f32,
    input_scale: f32,
    layers: []const EncLayer,
    enc_proj_w: dt.TensorView,
    enc_proj_b: []const f32,
    embed: dt.TensorView,
    lstm_layers: []const LstmLayer,
    dec_proj_w: dt.TensorView,
    dec_proj_b: []const f32,
    joint_w: dt.TensorView,
    joint_b: []const f32,
};

fn expectMat(v: dt.TensorView, rows: usize, cols: usize) LoadError!void {
    if (v.ndim != 2 or v.dim(0) != rows or v.dim(1) != cols) return error.DimensionMismatch;
}

fn expectConv1x1(v: dt.TensorView, rows: usize, cols: usize) LoadError!void {
    if (v.ndim != 3 or v.dim(0) != rows or v.dim(1) != cols or v.dim(2) != 1) return error.DimensionMismatch;
}

fn expectLen(x: []const f32, n: usize) LoadError!void {
    if (x.len != n) return error.DimensionMismatch;
}

fn expectOptLen(x: ?[]const f32, n: usize) LoadError!void {
    if (x) |v| try expectLen(v, n);
}

fn validateModelShapes(m: *const ParakeetModel) LoadError!void {
    const cfg = m.cfg;
    const d: usize = cfg.d_model;
    const ff: usize = cfg.intermediate;
    const dh: usize = cfg.decoder_hidden;
    const vocab: usize = cfg.vocab_size;
    const ndur: usize = cfg.num_durations;
    if (ff == 0 or dh == 0 or vocab == 0 or ndur == 0) return error.InvalidConfig;
    for (m.layers) |layer| {
        try expectLen(layer.norm_ff1_w, d);
        try expectLen(layer.norm_ff1_b, d);
        try expectMat(layer.ff1_w1, ff, d);
        try expectMat(layer.ff1_w2, d, ff);
        try expectOptLen(layer.ff1_b1, ff);
        try expectOptLen(layer.ff1_b2, d);
        try expectLen(layer.norm_att_w, d);
        try expectLen(layer.norm_att_b, d);
        try expectMat(layer.q_w, d, d);
        try expectMat(layer.k_w, d, d);
        try expectMat(layer.v_w, d, d);
        try expectMat(layer.o_w, d, d);
        try expectMat(layer.relk_w, d, d);
        try expectOptLen(layer.q_b, d);
        try expectOptLen(layer.k_b, d);
        try expectOptLen(layer.v_b, d);
        try expectOptLen(layer.o_b, d);
        try expectLen(layer.bias_u, d);
        try expectLen(layer.bias_v, d);
        try expectLen(layer.norm_conv_w, d);
        try expectLen(layer.norm_conv_b, d);
        try expectConv1x1(layer.conv_pw1_w, 2 * d, d);
        try expectConv1x1(layer.conv_pw2_w, d, d);
        try expectOptLen(layer.conv_pw1_b, 2 * d);
        try expectOptLen(layer.conv_pw2_b, d);
        try expectLen(layer.conv_dw_w, d * cfg.conv_kernel);
        try expectOptLen(layer.conv_dw_b, d);
        try expectLen(layer.bn_scale, d);
        try expectLen(layer.bn_shift, d);
        try expectLen(layer.norm_ff2_w, d);
        try expectLen(layer.norm_ff2_b, d);
        try expectMat(layer.ff2_w1, ff, d);
        try expectMat(layer.ff2_w2, d, ff);
        try expectOptLen(layer.ff2_b1, ff);
        try expectOptLen(layer.ff2_b2, d);
        try expectLen(layer.norm_out_w, d);
        try expectLen(layer.norm_out_b, d);
    }
    try expectMat(m.enc_proj_w, dh, d);
    try expectLen(m.enc_proj_b, dh);
    try expectMat(m.embed, vocab, dh);
    try expectMat(m.dec_proj_w, dh, dh);
    try expectLen(m.dec_proj_b, dh);
    try expectMat(m.joint_w, vocab + ndur, dh);
    try expectLen(m.joint_b, vocab + ndur);
    for (m.lstm_layers) |layer| {
        try expectMat(layer.w_ih, 4 * dh, dh);
        try expectMat(layer.w_hh, 4 * dh, dh);
        try expectLen(layer.b_ih, 4 * dh);
        try expectLen(layer.b_hh, 4 * dh);
    }
}

fn foldBatchNorm(alloc: std.mem.Allocator, weight: []const f32, bias: []const f32, mean: []const f32, varr: []const f32, eps: f32) LoadError!struct { scale: []const f32, shift: []const f32 } {
    const n = weight.len;
    const scale = try alloc.alloc(f32, n);
    const shift = try alloc.alloc(f32, n);
    for (0..n) |i| {
        const s = weight[i] / @sqrt(varr[i] + eps);
        scale[i] = s;
        shift[i] = bias[i] - mean[i] * s;
    }
    return .{ .scale = scale, .shift = shift };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!ParakeetModel {
    if (cfg.d_model == 0 or cfg.encoder_heads == 0 or cfg.d_model % cfg.encoder_heads != 0) return error.InvalidConfig;
    if (cfg.decoder_layers == 0 or cfg.vocab_size == 0 or cfg.num_durations == 0) return error.InvalidConfig;
    const bn_eps: f32 = 1e-5;
    const layers = try alloc.alloc(EncLayer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| {
        const p = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
        const ap = try fmtAlloc(alloc, "{s}self_attn.", .{p});
        const cp = try fmtAlloc(alloc, "{s}conv.", .{p});
        const f1 = try fmtAlloc(alloc, "{s}feed_forward1.", .{p});
        const f2 = try fmtAlloc(alloc, "{s}feed_forward2.", .{p});
        const bnw = try reqF32P(table, alloc, cp, "norm.weight");
        const bnb = try reqF32P(table, alloc, cp, "norm.bias");
        const bnm = try reqF32P(table, alloc, cp, "norm.running_mean");
        const bnrv = try reqF32P(table, alloc, cp, "norm.running_var");
        if (bnw.len != cfg.d_model or bnb.len != cfg.d_model or bnm.len != cfg.d_model or bnrv.len != cfg.d_model) return error.DimensionMismatch;
        const folded = try foldBatchNorm(alloc, bnw, bnb, bnm, bnrv, bn_eps);
        layers[i] = .{
            .norm_ff1_w = try reqF32P(table, alloc, p, "norm_feed_forward1.weight"),
            .norm_ff1_b = try reqF32P(table, alloc, p, "norm_feed_forward1.bias"),
            .ff1_w1 = try reqViewP(table, alloc, f1, "linear1.weight"),
            .ff1_b1 = try optF32P(table, alloc, f1, "linear1.bias"),
            .ff1_w2 = try reqViewP(table, alloc, f1, "linear2.weight"),
            .ff1_b2 = try optF32P(table, alloc, f1, "linear2.bias"),
            .norm_att_w = try reqF32P(table, alloc, p, "norm_self_att.weight"),
            .norm_att_b = try reqF32P(table, alloc, p, "norm_self_att.bias"),
            .q_w = try reqViewP(table, alloc, ap, "q_proj.weight"),
            .k_w = try reqViewP(table, alloc, ap, "k_proj.weight"),
            .v_w = try reqViewP(table, alloc, ap, "v_proj.weight"),
            .o_w = try reqViewP(table, alloc, ap, "o_proj.weight"),
            .q_b = try optF32P(table, alloc, ap, "q_proj.bias"),
            .k_b = try optF32P(table, alloc, ap, "k_proj.bias"),
            .v_b = try optF32P(table, alloc, ap, "v_proj.bias"),
            .o_b = try optF32P(table, alloc, ap, "o_proj.bias"),
            .relk_w = try reqViewP(table, alloc, ap, "relative_k_proj.weight"),
            .bias_u = try reqF32P(table, alloc, ap, "bias_u"),
            .bias_v = try reqF32P(table, alloc, ap, "bias_v"),
            .norm_conv_w = try reqF32P(table, alloc, p, "norm_conv.weight"),
            .norm_conv_b = try reqF32P(table, alloc, p, "norm_conv.bias"),
            .conv_pw1_w = try reqViewP(table, alloc, cp, "pointwise_conv1.weight"),
            .conv_pw1_b = try optF32P(table, alloc, cp, "pointwise_conv1.bias"),
            .conv_dw_w = try reqF32P(table, alloc, cp, "depthwise_conv.weight"),
            .conv_dw_b = try optF32P(table, alloc, cp, "depthwise_conv.bias"),
            .bn_scale = folded.scale,
            .bn_shift = folded.shift,
            .conv_pw2_w = try reqViewP(table, alloc, cp, "pointwise_conv2.weight"),
            .conv_pw2_b = try optF32P(table, alloc, cp, "pointwise_conv2.bias"),
            .norm_ff2_w = try reqF32P(table, alloc, p, "norm_feed_forward2.weight"),
            .norm_ff2_b = try reqF32P(table, alloc, p, "norm_feed_forward2.bias"),
            .ff2_w1 = try reqViewP(table, alloc, f2, "linear1.weight"),
            .ff2_b1 = try optF32P(table, alloc, f2, "linear1.bias"),
            .ff2_w2 = try reqViewP(table, alloc, f2, "linear2.weight"),
            .ff2_b2 = try optF32P(table, alloc, f2, "linear2.bias"),
            .norm_out_w = try reqF32P(table, alloc, p, "norm_out.weight"),
            .norm_out_b = try reqF32P(table, alloc, p, "norm_out.bias"),
        };
        if (layers[i].bias_u.len != cfg.d_model or layers[i].bias_v.len != cfg.d_model) return error.DimensionMismatch;
        if (layers[i].conv_dw_w.len != @as(usize, cfg.d_model) * cfg.conv_kernel) return error.DimensionMismatch;
        if (layers[i].bn_scale.len != cfg.d_model) return error.DimensionMismatch;
    }
    const lstm_layers = try alloc.alloc(LstmLayer, cfg.decoder_layers);
    for (0..cfg.decoder_layers) |li| {
        lstm_layers[li] = .{
            .w_ih = try reqView(table, try fmtAlloc(alloc, "decoder.lstm.weight_ih_l{d}", .{li})),
            .w_hh = try reqView(table, try fmtAlloc(alloc, "decoder.lstm.weight_hh_l{d}", .{li})),
            .b_ih = try reqF32(table, alloc, try fmtAlloc(alloc, "decoder.lstm.bias_ih_l{d}", .{li})),
            .b_hh = try reqF32(table, alloc, try fmtAlloc(alloc, "decoder.lstm.bias_hh_l{d}", .{li})),
        };
    }
    var sub_dw_w: [2][]const f32 = .{ &.{}, &.{} };
    var sub_dw_b: [2][]const f32 = .{ &.{}, &.{} };
    var sub_pw_w: [2][]const f32 = .{ &.{}, &.{} };
    var sub_pw_b: [2][]const f32 = .{ &.{}, &.{} };
    // HF ModuleList: [conv, act, dw, pw, act, dw, pw, act] — weight-bearing
    // entries sit at indices 0, 2/3 and 5/6.
    const dw_idx = [2]u32{ 2, 5 };
    const pw_idx = [2]u32{ 3, 6 };
    for (0..2) |si| {
        sub_dw_w[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.weight", .{dw_idx[si]}));
        sub_dw_b[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.bias", .{dw_idx[si]}));
        sub_pw_w[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.weight", .{pw_idx[si]}));
        sub_pw_b[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.bias", .{pw_idx[si]}));
    }
    const model = ParakeetModel{
        .cfg = cfg,
        .sub_conv_w = try reqF32(table, alloc, "encoder.subsampling.layers.0.weight"),
        .sub_conv_b = try reqF32(table, alloc, "encoder.subsampling.layers.0.bias"),
        .sub_dw_w = sub_dw_w,
        .sub_dw_b = sub_dw_b,
        .sub_pw_w = sub_pw_w,
        .sub_pw_b = sub_pw_b,
        .sub_linear_w = try reqView(table, "encoder.subsampling.linear.weight"),
        .sub_linear_b = try reqF32(table, alloc, "encoder.subsampling.linear.bias"),
        .input_scale = if (cfg.scale_input) @sqrt(@as(f32, @floatFromInt(cfg.d_model))) else 1.0,
        .layers = layers,
        .enc_proj_w = try reqView(table, "encoder_projector.weight"),
        .enc_proj_b = try reqF32(table, alloc, "encoder_projector.bias"),
        .embed = try reqView(table, "decoder.embedding.weight"),
        .lstm_layers = lstm_layers,
        .dec_proj_w = try reqView(table, "decoder.decoder_projector.weight"),
        .dec_proj_b = try reqF32(table, alloc, "decoder.decoder_projector.bias"),
        .joint_w = try reqView(table, "joint.head.weight"),
        .joint_b = try reqF32(table, alloc, "joint.head.bias"),
    };
    try validateModelShapes(&model);
    return model;
}

fn dumpStats(tag: []const u8, x: []const f32) void {
    if (x.len == 0) return;
    var sum: f32 = 0;
    var mx: f32 = 0;
    for (x) |v| {
        sum += v;
        mx = @max(mx, @abs(v));
    }
    common.dbgPrint("[parakeet] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

/// Encoder scratch, allocated once per utterance and reused across all
/// 24 layers. Every buffer is indexed by token count T (fixed within a
/// forward pass), so reuse across layers is exact.
const EncScratch = struct {
    x: []f32, // running hidden state, T x d
    hbuf: []f32, // post-norm input to the current sub-layer, T x d
    ff_mid: []f32, // T x intermediate (also hosts conv pw1 output, T x 2d)
    ff_out: []f32, // T x d
    qbuf: []f32,
    kbuf: []f32,
    vbuf: []f32,
    abuf: []f32,
    obuf: []f32,
    relk: []f32, // (2T-1) x d
    glu_ct: []f32, // channel-major d x T
    dw_out: []f32, // channel-major d x T
    conv_rows: []f32, // T x d
    attn_qscratch: []f32, // heads x 2 x dh biased-query scratch
    attn_scores: []f32, // heads x T per-head score rows
};

fn subsampleLength(l: usize) usize {
    return (l + 2 - 3) / 2 + 1;
}

fn encode(
    self: *const ParakeetModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    threads: u32,
    debug_dump: bool,
) LoadError!struct { data: []const f32, len: usize } {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const ch: usize = cfg.subsample_channels;
    // Conv2d subsampling with symmetric pad 1, stride 2, kernel 3:
    // H = time, W = mel. Lengths follow floor((in - 1) / 2) + 1 per stage.
    var cur_h: usize = mel.frames;
    var cur_w: usize = mel.n_mels;
    var cur = try alloc.alloc(f32, cur_h * cur_w);
    @memcpy(cur, mel.data[0 .. cur_h * cur_w]);
    {
        const ho = subsampleLength(cur_h);
        const wo = subsampleLength(cur_w);
        const nxt = try alloc.alloc(f32, ch * ho * wo);
        dispatch.conv2dS2P1Par(nxt, cur, self.sub_conv_w, 1, ch, cur_h, cur_w, self.sub_conv_b, threads);
        dispatch.reluInPlace(nxt);
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    for (0..2) |stage| {
        const ho = subsampleLength(cur_h);
        const wo = subsampleLength(cur_w);
        const dw_out = try alloc.alloc(f32, ch * ho * wo);
        dispatch.depthwiseConv2dS2P1(dw_out, cur, self.sub_dw_w[stage], self.sub_dw_b[stage], ch, cur_h, cur_w);
        const nxt = try alloc.alloc(f32, ch * ho * wo);
        dispatch.pointwiseConv2d(nxt, dw_out, self.sub_pw_w[stage], self.sub_pw_b[stage], ch, ch, ho, wo);
        dispatch.reluInPlace(nxt);
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    const t_len = cur_h;
    const flat_dim = ch * cur_w;
    const flat = try alloc.alloc(f32, t_len * flat_dim);
    for (0..t_len) |t| {
        for (0..ch) |c| {
            for (0..cur_w) |f| flat[t * flat_dim + c * cur_w + f] = cur[(c * cur_h + t) * cur_w + f];
        }
    }
    const ff: usize = cfg.intermediate;
    const pe_len = 2 * t_len - 1;
    var scr = EncScratch{
        .x = try alloc.alloc(f32, t_len * d),
        .hbuf = try alloc.alloc(f32, t_len * d),
        .ff_mid = try alloc.alloc(f32, t_len * @max(ff, 2 * d)),
        .ff_out = try alloc.alloc(f32, t_len * d),
        .qbuf = try alloc.alloc(f32, t_len * d),
        .kbuf = try alloc.alloc(f32, t_len * d),
        .vbuf = try alloc.alloc(f32, t_len * d),
        .abuf = try alloc.alloc(f32, t_len * d),
        .obuf = try alloc.alloc(f32, t_len * d),
        .relk = try alloc.alloc(f32, pe_len * d),
        .glu_ct = try alloc.alloc(f32, d * t_len),
        .dw_out = try alloc.alloc(f32, d * t_len),
        .conv_rows = try alloc.alloc(f32, t_len * d),
        .attn_qscratch = try alloc.alloc(f32, cfg.encoder_heads * 2 * (d / cfg.encoder_heads)),
        .attn_scores = try alloc.alloc(f32, cfg.encoder_heads * t_len),
    };
    dispatch.matMulPar(flat, flat_dim, d, self.sub_linear_w, self.sub_linear_b, scr.x, threads);
    if (self.input_scale != 1.0) {
        for (scr.x) |*v| v.* *= self.input_scale;
    }
    if (debug_dump) dumpStats("enc.subsample", scr.x);
    const pe = try common.relativePositions(alloc, t_len, d);
    const heads: usize = cfg.encoder_heads;
    const dh: usize = d / heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const pad: usize = (cfg.conv_kernel - 1) / 2;
    for (self.layers, 0..) |*layer, li| {
        // Feed-forward 1 (half-step residual).
        dispatch.layerNormRows(scr.hbuf, scr.x, layer.norm_ff1_w, layer.norm_ff1_b, 1e-5, d, threads);
        dispatch.matMulPar(scr.hbuf, d, ff, layer.ff1_w1, layer.ff1_b1, scr.ff_mid, threads);
        dispatch.siluInPlace(scr.ff_mid);
        dispatch.matMulPar(scr.ff_mid, ff, d, layer.ff1_w2, layer.ff1_b2, scr.ff_out, threads);
        dispatch.addScaled(scr.x, scr.ff_out, 0.5);
        // Full-context relative-position multi-head attention.
        dispatch.layerNormRows(scr.hbuf, scr.x, layer.norm_att_w, layer.norm_att_b, 1e-5, d, threads);
        dispatch.matMulPar(scr.hbuf, d, d, layer.q_w, layer.q_b, scr.qbuf, threads);
        dispatch.matMulPar(scr.hbuf, d, d, layer.k_w, layer.k_b, scr.kbuf, threads);
        dispatch.matMulPar(scr.hbuf, d, d, layer.v_w, layer.v_b, scr.vbuf, threads);
        dispatch.matMulPar(pe, d, d, layer.relk_w, null, scr.relk, threads);
        relPosAttention(layer, &scr, t_len, d, heads, dh, scale, threads);
        dispatch.matMulPar(scr.abuf, d, d, layer.o_w, layer.o_b, scr.obuf, threads);
        dispatch.addInPlace(scr.x, scr.obuf);
        // Convolution module: pw1 -> GLU -> depthwise k=9 pad 4 -> BatchNorm -> silu -> pw2.
        dispatch.layerNormRows(scr.hbuf, scr.x, layer.norm_conv_w, layer.norm_conv_b, 1e-5, d, threads);
        const pw1_out = scr.ff_mid[0 .. t_len * 2 * d];
        dispatch.matMulPar(scr.hbuf, d, 2 * d, layer.conv_pw1_w, layer.conv_pw1_b, pw1_out, threads);
        for (0..t_len) |t| {
            for (0..d) |c| {
                const a = pw1_out[t * 2 * d + c];
                const g = pw1_out[t * 2 * d + d + c];
                scr.glu_ct[c * t_len + t] = a / (1.0 + @exp(-g));
            }
        }
        dispatch.depthwiseConv1d(scr.dw_out, scr.glu_ct, layer.conv_dw_w, d, t_len, cfg.conv_kernel, 1, pad, layer.conv_dw_b, t_len);
        for (0..d) |c| {
            const bs = layer.bn_scale[c];
            const bsh = layer.bn_shift[c];
            const row = scr.dw_out[c * t_len ..][0..t_len];
            for (row) |*v| v.* = v.* * bs + bsh;
        }
        dispatch.siluInPlace(scr.dw_out);
        for (0..t_len) |t| {
            for (0..d) |c| scr.conv_rows[t * d + c] = scr.dw_out[c * t_len + t];
        }
        dispatch.matMulPar(scr.conv_rows, d, d, layer.conv_pw2_w, layer.conv_pw2_b, scr.obuf, threads);
        dispatch.addInPlace(scr.x, scr.obuf);
        // Feed-forward 2 (half-step residual), then the layer output norm.
        dispatch.layerNormRows(scr.hbuf, scr.x, layer.norm_ff2_w, layer.norm_ff2_b, 1e-5, d, threads);
        dispatch.matMulPar(scr.hbuf, d, ff, layer.ff2_w1, layer.ff2_b1, scr.ff_mid, threads);
        dispatch.siluInPlace(scr.ff_mid);
        dispatch.matMulPar(scr.ff_mid, ff, d, layer.ff2_w2, layer.ff2_b2, scr.ff_out, threads);
        dispatch.addScaled(scr.x, scr.ff_out, 0.5);
        dispatch.layerNormRows(scr.obuf, scr.x, layer.norm_out_w, layer.norm_out_b, 1e-5, d, threads);
        @memcpy(scr.x, scr.obuf);
        if (debug_dump and (li == 0 or li == 1 or li == self.layers.len - 1)) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "enc.layer{d}", .{li}) catch "enc.layer?";
            dumpStats(tag, scr.x);
        }
    }
    if (debug_dump) dumpStats("enc.final", scr.x);
    return .{ .data = scr.x, .len = t_len };
}

const AttnCtx = struct {
    layer: *const EncLayer,
    scr: *EncScratch,
    t_len: usize,
    d: usize,
    dh: usize,
    scale: f32,
};

fn attnHeadFn(ctx: *AttnCtx, h: usize) void {
    const t_len = ctx.t_len;
    const d = ctx.d;
    const dh = ctx.dh;
    const layer = ctx.layer;
    const scr = ctx.scr;
    const bu = layer.bias_u[h * dh ..][0..dh];
    const bv = layer.bias_v[h * dh ..][0..dh];
    const qb = scr.attn_qscratch[h * 2 * dh ..][0..dh];
    const qv = scr.attn_qscratch[h * 2 * dh + dh ..][0..dh];
    const scores = scr.attn_scores[h * t_len ..][0..t_len];
    for (0..t_len) |t| {
        const qrow = scr.qbuf[t * d + h * dh ..][0..dh];
        for (0..dh) |j| {
            qb[j] = qrow[j] + bu[j];
            qv[j] = qrow[j] + bv[j];
        }
        for (0..t_len) |k| {
            const krow = scr.kbuf[k * d + h * dh ..][0..dh];
            const rel_idx = k + t_len - 1 - t;
            const rrow = scr.relk[rel_idx * d + h * dh ..][0..dh];
            const ac = dispatch.dotF32(qb, krow);
            const bd = dispatch.dotF32(qv, rrow);
            scores[k] = (ac + bd) * ctx.scale;
        }
        dispatch.softmaxInPlace(scores);
        const out_seg = scr.abuf[t * d + h * dh ..][0..dh];
        @memset(out_seg, 0);
        var j: usize = 0;
        const V = 8;
        while (j + V <= dh) : (j += V) {
            var acc: @Vector(V, f32) = @splat(0);
            for (0..t_len) |k| {
                const wgt: @Vector(V, f32) = @splat(scores[k]);
                const vv: @Vector(V, f32) = scr.vbuf[k * d + h * dh + j ..][0..V].*;
                acc = @mulAdd(@Vector(V, f32), wgt, vv, acc);
            }
            out_seg[j..][0..V].* = acc;
        }
        while (j < dh) : (j += 1) {
            var acc: f32 = 0;
            for (0..t_len) |k| acc += scores[k] * scr.vbuf[k * d + h * dh + j];
            out_seg[j] = acc;
        }
    }
}

fn relPosAttention(layer: *const EncLayer, scr: *EncScratch, t_len: usize, d: usize, heads: usize, dh: usize, scale: f32, threads: u32) void {
    var ctx = AttnCtx{ .layer = layer, .scr = scr, .t_len = t_len, .d = d, .dh = dh, .scale = scale };
    pool.parRows(AttnCtx, &ctx, heads, threads, attnHeadFn);
}

fn sigmoid(v: f32) f32 {
    return 1.0 / (1.0 + @exp(-v));
}

/// Decoder scratch: every buffer the prediction network and joint head
/// need, allocated once per utterance. No allocation happens inside the
/// decode loop.
const DecScratch = struct {
    h: []f32, // layers x hidden, persistent state
    c: []f32, // layers x hidden, persistent state
    embed_in: []f32,
    gates: []f32,
    gates_hh: []f32,
    layer_in: []f32,
    dec_out: []f32, // current projected decoder output, persistent
    joint_in: []f32,
    logits: []f32,
};

fn lstmStepInto(self: *const ParakeetModel, scr: *DecScratch, token: u32, layers: usize, hd: usize, threads: u32) void {
    dispatch.copyRow(scr.embed_in, self.embed, token);
    var in = scr.embed_in;
    for (0..layers) |li| {
        const layer = &self.lstm_layers[li];
        const h_prev = scr.h[li * hd ..][0..hd];
        const c_prev = scr.c[li * hd ..][0..hd];
        dispatch.matVec(layer.w_ih, in, layer.b_ih, scr.gates, threads);
        dispatch.matVec(layer.w_hh, h_prev, layer.b_hh, scr.gates_hh, threads);
        const layer_out = scr.layer_in;
        for (0..hd) |j| {
            const g = scr.gates[j] + scr.gates_hh[j];
            const i_gate = sigmoid(g);
            const f_gate = sigmoid(scr.gates[hd + j] + scr.gates_hh[hd + j]);
            const g_gate = std.math.tanh(scr.gates[2 * hd + j] + scr.gates_hh[2 * hd + j]);
            const o_gate = sigmoid(scr.gates[3 * hd + j] + scr.gates_hh[3 * hd + j]);
            c_prev[j] = f_gate * c_prev[j] + i_gate * g_gate;
            h_prev[j] = o_gate * std.math.tanh(c_prev[j]);
            layer_out[j] = h_prev[j];
        }
        in = scr.layer_in;
    }
    dispatch.matVec(self.dec_proj_w, in, self.dec_proj_b, scr.dec_out, threads);
}

pub fn transcribe(
    self: *const ParakeetModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    threads: u32,
    debug_dump: bool,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const enc = try encode(self, alloc, mel, threads, debug_dump);
    const t_len = enc.len;
    const d: usize = cfg.d_model;
    const dh: usize = cfg.decoder_hidden;
    const vocab: usize = cfg.vocab_size;
    const ndur: usize = cfg.num_durations;
    // Project all encoder frames to joint space once (T x 640 GEMM).
    const enc_proj = try alloc.alloc(f32, t_len * dh);
    dispatch.matMulPar(enc.data, d, dh, self.enc_proj_w, self.enc_proj_b, enc_proj, threads);
    if (debug_dump) dumpStats("enc.proj", enc_proj);

    var scr = DecScratch{
        .h = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * dh),
        .c = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * dh),
        .embed_in = try alloc.alloc(f32, dh),
        .gates = try alloc.alloc(f32, 4 * dh),
        .gates_hh = try alloc.alloc(f32, 4 * dh),
        .layer_in = try alloc.alloc(f32, dh),
        .dec_out = try alloc.alloc(f32, dh),
        .joint_in = try alloc.alloc(f32, dh),
        .logits = try alloc.alloc(f32, vocab + ndur),
    };
    @memset(scr.h, 0);
    @memset(scr.c, 0);
    // The decoder start token is the blank id; this first step is the only
    // blank ever fed to the prediction network (later blanks skip it,
    // matching the HF blank-fast-path cache semantics).
    lstmStepInto(self, &scr, cfg.blank_id, cfg.decoder_layers, dh, threads);

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    const max_steps: usize = (@as(usize, cfg.max_symbols_per_step) * t_len) -| 1;
    var frame: usize = 0;
    var steps: usize = 0;
    while (frame < t_len and steps < max_steps) {
        steps += 1;
        const enc_row = enc_proj[frame * dh ..][0..dh];
        if (cfg.joint_act_relu) {
            for (0..dh) |j| {
                const s = enc_row[j] + scr.dec_out[j];
                scr.joint_in[j] = if (s > 0) s else 0;
            }
        } else {
            for (0..dh) |j| {
                const s = enc_row[j] + scr.dec_out[j];
                scr.joint_in[j] = s / (1.0 + @exp(-s));
            }
        }
        dispatch.matVec(self.joint_w, scr.joint_in, self.joint_b, scr.logits, threads);
        var best: u32 = 0;
        var best_v: f32 = scr.logits[0];
        for (scr.logits[1..vocab], 1..) |v, vi| {
            if (v > best_v) {
                best_v = v;
                best = @intCast(vi);
            }
        }
        var dur_idx: usize = 0;
        var best_d: f32 = scr.logits[vocab];
        for (scr.logits[vocab + 1 .. vocab + ndur], 1..) |v, vi| {
            if (v > best_d) {
                best_d = v;
                dur_idx = vi;
            }
        }
        var dur: usize = cfg.durations[dur_idx];
        const is_blank = best == cfg.blank_id;
        if (is_blank and dur == 0) dur = 1;
        if (debug_dump and steps < 6) {
            common.dbgPrint("[parakeet] step={d} frame={d} tok={d} dur={d} logit={d:.3}\n", .{ steps, frame, best, dur, best_v });
        }
        if (!is_blank) {
            try ids.append(alloc, best);
            lstmStepInto(self, &scr, best, cfg.decoder_layers, dh, threads);
        }
        frame += dur;
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

test "subsample length progression matches HF conv formula" {
    // torch Conv2d k=3 s=2 p=1: floor((in + 2 - 3) / 2) + 1
    try std.testing.expectEqual(@as(usize, 359), subsampleLength(718));
    try std.testing.expectEqual(@as(usize, 180), subsampleLength(359));
    try std.testing.expectEqual(@as(usize, 90), subsampleLength(180));
    try std.testing.expectEqual(@as(usize, 50), subsampleLength(100));
    try std.testing.expectEqual(@as(usize, 25), subsampleLength(50));
    try std.testing.expectEqual(@as(usize, 13), subsampleLength(25));
}

test "tdt duration table defaults" {
    const cfg = cfgmod.ParakeetTdtCfg{};
    try std.testing.expectEqual(@as(u32, 5), cfg.num_durations);
    try std.testing.expectEqual(@as(u32, 0), cfg.durations[0]);
    try std.testing.expectEqual(@as(u32, 4), cfg.durations[4]);
}
