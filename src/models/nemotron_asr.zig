const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.NemotronCfg;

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
fn reqViewP(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!dt.TensorView {
    return reqView(table, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}
fn optF32P(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!?[]const f32 {
    return optF32(table, alloc, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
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
    conv_dw_w: []const f32,
    conv_norm_w: []const f32,
    conv_norm_b: []const f32,
    conv_pw2_w: dt.TensorView,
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

pub const NemotronModel = struct {
    cfg: Cfg,
    sub_conv_w: []const f32,
    sub_conv_b: []const f32,
    sub_dw_w: [2][]const f32,
    sub_dw_b: [2][]const f32,
    sub_pw_w: [2][]const f32,
    sub_pw_b: [2][]const f32,
    sub_linear_w: dt.TensorView,
    sub_linear_b: []const f32,
    layers: []const EncLayer,
    prompt_w1: dt.TensorView,
    prompt_b1: []const f32,
    prompt_w2: dt.TensorView,
    prompt_b2: []const f32,
    enc_proj_w: dt.TensorView,
    enc_proj_b: []const f32,
    embed: dt.TensorView,
    lstm_layers: []const LstmLayer,
    dec_proj_w: dt.TensorView,
    dec_proj_b: []const f32,
    joint_w: dt.TensorView,
    joint_b: []const f32,
};

fn aliasView(alloc: std.mem.Allocator, table: *st.TensorTable, hf_name: []const u8, ext_name: []const u8) LoadError!void {
    if (table.get(hf_name) != null) return;
    if (table.get(ext_name)) |v| {
        const name_copy = alloc.dupe(u8, hf_name) catch return error.OutOfMemory;
        table.put(name_copy, v) catch return error.OutOfMemory;
    }
}

fn aliasPair(alloc: std.mem.Allocator, table: *st.TensorTable, hf_prefix: []const u8, ext_prefix: []const u8) LoadError!void {
    const hw = try fmtAlloc(alloc, "{s}weight", .{hf_prefix});
    const ew = try fmtAlloc(alloc, "{s}weight", .{ext_prefix});
    try aliasView(alloc, table, hw, ew);
    const hb = try fmtAlloc(alloc, "{s}bias", .{hf_prefix});
    const eb = try fmtAlloc(alloc, "{s}bias", .{ext_prefix});
    try aliasView(alloc, table, hb, eb);
}

/// NeMo-Speech.cpp GGUF exports use pre_encode/prediction/joint.* names for
/// the same tensors. Register HF-name aliases so one loader serves both.
fn aliasExternalNames(alloc: std.mem.Allocator, table: *st.TensorTable, cfg: Cfg) LoadError!void {
    try aliasPair(alloc, table, "encoder.subsampling.conv_in.", "encoder.pre_encode.conv.0.");
    try aliasPair(alloc, table, "encoder.subsampling.layers.0.depthwise_conv.", "encoder.pre_encode.conv.2.");
    try aliasPair(alloc, table, "encoder.subsampling.layers.0.pointwise_conv.", "encoder.pre_encode.conv.3.");
    try aliasPair(alloc, table, "encoder.subsampling.layers.1.depthwise_conv.", "encoder.pre_encode.conv.5.");
    try aliasPair(alloc, table, "encoder.subsampling.layers.1.pointwise_conv.", "encoder.pre_encode.conv.6.");
    try aliasPair(alloc, table, "encoder.subsampling.linear.", "encoder.pre_encode.out.");
    for (0..cfg.encoder_layers) |i| {
        const hp = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
        const ep = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}self_attn.q_proj.", .{hp}), try fmtAlloc(alloc, "{s}self_attn.linear_q.", .{ep}));
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}self_attn.k_proj.", .{hp}), try fmtAlloc(alloc, "{s}self_attn.linear_k.", .{ep}));
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}self_attn.v_proj.", .{hp}), try fmtAlloc(alloc, "{s}self_attn.linear_v.", .{ep}));
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}self_attn.o_proj.", .{hp}), try fmtAlloc(alloc, "{s}self_attn.linear_out.", .{ep}));
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}self_attn.relative_k_proj.", .{hp}), try fmtAlloc(alloc, "{s}self_attn.linear_pos.", .{ep}));
        try aliasView(alloc, table, try fmtAlloc(alloc, "{s}self_attn.bias_u", .{hp}), try fmtAlloc(alloc, "{s}self_attn.pos_bias_u", .{ep}));
        try aliasView(alloc, table, try fmtAlloc(alloc, "{s}self_attn.bias_v", .{hp}), try fmtAlloc(alloc, "{s}self_attn.pos_bias_v", .{ep}));
        try aliasPair(alloc, table, try fmtAlloc(alloc, "{s}conv.norm.", .{hp}), try fmtAlloc(alloc, "{s}conv.batch_norm.", .{ep}));
    }
    try aliasView(alloc, table, "decoder.embedding.weight", "decoder.prediction.embed.weight");
    for (0..cfg.decoder_layers) |li| {
        try aliasView(alloc, table, try fmtAlloc(alloc, "decoder.lstm.weight_ih_l{d}", .{li}), try fmtAlloc(alloc, "decoder.prediction.dec_rnn.lstm.ih_l{d}.weight", .{li}));
        try aliasView(alloc, table, try fmtAlloc(alloc, "decoder.lstm.weight_hh_l{d}", .{li}), try fmtAlloc(alloc, "decoder.prediction.dec_rnn.lstm.hh_l{d}.weight", .{li}));
        try aliasView(alloc, table, try fmtAlloc(alloc, "decoder.lstm.bias_ih_l{d}", .{li}), try fmtAlloc(alloc, "decoder.prediction.dec_rnn.lstm.ih_l{d}.bias", .{li}));
        try aliasView(alloc, table, try fmtAlloc(alloc, "decoder.lstm.bias_hh_l{d}", .{li}), try fmtAlloc(alloc, "decoder.prediction.dec_rnn.lstm.hh_l{d}.bias", .{li}));
    }
    try aliasPair(alloc, table, "decoder.decoder_projector.", "joint.pred.");
    try aliasPair(alloc, table, "encoder_projector.", "joint.enc.");
    try aliasPair(alloc, table, "joint.head.", "joint.joint_net.2.");
    try aliasPair(alloc, table, "prompt_projector.linear_1.", "prompt_kernel.0.");
    try aliasPair(alloc, table, "prompt_projector.linear_2.", "prompt_kernel.2.");
}

pub fn load(alloc: std.mem.Allocator, table_in: st.TensorTable, cfg: Cfg) LoadError!NemotronModel {
    var table = table_in;
    try aliasExternalNames(alloc, &table, cfg);
    if (cfg.d_model == 0 or cfg.encoder_heads == 0 or cfg.d_model % cfg.encoder_heads != 0) return error.InvalidConfig;
    if (cfg.decoder_layers == 0 or cfg.vocab_size == 0) return error.InvalidConfig;
    const layers = try alloc.alloc(EncLayer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| {
        const p = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
        const ap = try fmtAlloc(alloc, "{s}self_attn.", .{p});
        const cp = try fmtAlloc(alloc, "{s}conv.", .{p});
        const f1 = try fmtAlloc(alloc, "{s}feed_forward1.", .{p});
        const f2 = try fmtAlloc(alloc, "{s}feed_forward2.", .{p});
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
            .conv_dw_w = try reqF32P(table, alloc, cp, "depthwise_conv.weight"),
            .conv_norm_w = try reqF32P(table, alloc, cp, "norm.weight"),
            .conv_norm_b = try reqF32P(table, alloc, cp, "norm.bias"),
            .conv_pw2_w = try reqViewP(table, alloc, cp, "pointwise_conv2.weight"),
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
    for (0..2) |si| {
        sub_dw_w[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.depthwise_conv.weight", .{si}));
        sub_dw_b[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.depthwise_conv.bias", .{si}));
        sub_pw_w[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.pointwise_conv.weight", .{si}));
        sub_pw_b[si] = try reqF32(table, alloc, try fmtAlloc(alloc, "encoder.subsampling.layers.{d}.pointwise_conv.bias", .{si}));
    }
    return .{
        .cfg = cfg,
        .sub_conv_w = try reqF32(table, alloc, "encoder.subsampling.conv_in.weight"),
        .sub_conv_b = try reqF32(table, alloc, "encoder.subsampling.conv_in.bias"),
        .sub_dw_w = sub_dw_w,
        .sub_dw_b = sub_dw_b,
        .sub_pw_w = sub_pw_w,
        .sub_pw_b = sub_pw_b,
        .sub_linear_w = try reqView(table, "encoder.subsampling.linear.weight"),
        .sub_linear_b = try reqF32(table, alloc, "encoder.subsampling.linear.bias"),
        .layers = layers,
        .prompt_w1 = try reqView(table, "prompt_projector.linear_1.weight"),
        .prompt_b1 = try reqF32(table, alloc, "prompt_projector.linear_1.bias"),
        .prompt_w2 = try reqView(table, "prompt_projector.linear_2.weight"),
        .prompt_b2 = try reqF32(table, alloc, "prompt_projector.linear_2.bias"),
        .enc_proj_w = try reqView(table, "encoder_projector.weight"),
        .enc_proj_b = try reqF32(table, alloc, "encoder_projector.bias"),
        .embed = try reqView(table, "decoder.embedding.weight"),
        .lstm_layers = lstm_layers,
        .dec_proj_w = try reqView(table, "decoder.decoder_projector.weight"),
        .dec_proj_b = try reqF32(table, alloc, "decoder.decoder_projector.bias"),
        .joint_w = try reqView(table, "joint.head.weight"),
        .joint_b = try reqF32(table, alloc, "joint.head.bias"),
    };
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

fn f32BytesN(x: []const f32) []const u8 {
    return std.mem.sliceAsBytes(x);
}

fn optF32BytesN(x: ?[]const f32) []const u8 {
    return if (x) |v| std.mem.sliceAsBytes(v) else &.{};
}

fn tryMetalNemotronEncode(self: *const NemotronModel, alloc: std.mem.Allocator, x: []const f32, pe: []const f32, tokens: usize, out: []f32) bool {
    if (!metal.supported or self.layers.len == 0 or tokens == 0) { metal.logFallback("nemotron.encoder", "unsupported"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const heads: usize = cfg.encoder_heads;
    if (d == 0 or heads == 0 or d % heads != 0) { metal.logFallback("nemotron.encoder", "shape"); return false; }
    const ff = self.layers[0].ff1_w1.dim(0);
    if (ff == 0) { metal.logFallback("nemotron.encoder", "ff"); return false; }
    const chunk: usize = @as(usize, cfg.default_lookahead) + 1;
    if (chunk == 0) { metal.logFallback("nemotron.encoder", "chunk"); return false; }
    const left_chunks: usize = if (cfg.sliding_window > 0) (cfg.sliding_window - 1) / chunk else 0;
    const wk = graphWeightKind(self.layers[0].ff1_w1) orelse {
        metal.logFallback("nemotron.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.NemotronEncoderGraphLayer, self.layers.len) catch return false;
    for (self.layers, 0..) |*layer, i| {
        if (layer.ff1_w1.dim(0) != ff or layer.ff2_w1.dim(0) != ff) { metal.logFallback("nemotron.encoder", "ff-shape"); return false; }
        if (!validGraphWeight(layer.ff1_w1, ff, d, wk.want) or !validGraphWeight(layer.ff1_w2, d, ff, wk.want)) { metal.logFallback("nemotron.encoder", "ff1-weight"); return false; }
        if (!validGraphWeight(layer.ff2_w1, ff, d, wk.want) or !validGraphWeight(layer.ff2_w2, d, ff, wk.want)) { metal.logFallback("nemotron.encoder", "ff2-weight"); return false; }
        if (!validGraphWeight(layer.q_w, d, d, wk.want) or !validGraphWeight(layer.k_w, d, d, wk.want) or !validGraphWeight(layer.v_w, d, d, wk.want) or !validGraphWeight(layer.o_w, d, d, wk.want) or !validGraphWeight(layer.relk_w, d, d, wk.want)) { metal.logFallback("nemotron.encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.conv_pw1_w, 2 * d, d, wk.want) or !validGraphWeight(layer.conv_pw2_w, d, d, wk.want)) { metal.logFallback("nemotron.encoder", "conv-weight"); return false; }
        if (layer.bias_u.len != d or layer.bias_v.len != d or layer.conv_dw_w.len != d * cfg.conv_kernel) { metal.logFallback("nemotron.encoder", "bias-shape"); return false; }
        glayers[i] = .{
            .norm_ff1_w = f32BytesN(layer.norm_ff1_w),
            .norm_ff1_b = f32BytesN(layer.norm_ff1_b),
            .ff1_w1 = layer.ff1_w1.bytes,
            .ff1_b1 = optF32BytesN(layer.ff1_b1),
            .ff1_w2 = layer.ff1_w2.bytes,
            .ff1_b2 = optF32BytesN(layer.ff1_b2),
            .norm_att_w = f32BytesN(layer.norm_att_w),
            .norm_att_b = f32BytesN(layer.norm_att_b),
            .q_w = layer.q_w.bytes,
            .q_b = optF32BytesN(layer.q_b),
            .k_w = layer.k_w.bytes,
            .k_b = optF32BytesN(layer.k_b),
            .v_w = layer.v_w.bytes,
            .v_b = optF32BytesN(layer.v_b),
            .o_w = layer.o_w.bytes,
            .o_b = optF32BytesN(layer.o_b),
            .relk_w = layer.relk_w.bytes,
            .bias_u = f32BytesN(layer.bias_u),
            .bias_v = f32BytesN(layer.bias_v),
            .norm_conv_w = f32BytesN(layer.norm_conv_w),
            .norm_conv_b = f32BytesN(layer.norm_conv_b),
            .conv_pw1_w = layer.conv_pw1_w.bytes,
            .conv_dw_w = f32BytesN(layer.conv_dw_w),
            .conv_dw_b = &.{},
            .conv_norm_w = f32BytesN(layer.conv_norm_w),
            .conv_norm_b = f32BytesN(layer.conv_norm_b),
            .conv_pw2_w = layer.conv_pw2_w.bytes,
            .norm_ff2_w = f32BytesN(layer.norm_ff2_w),
            .norm_ff2_b = f32BytesN(layer.norm_ff2_b),
            .ff2_w1 = layer.ff2_w1.bytes,
            .ff2_b1 = optF32BytesN(layer.ff2_b1),
            .ff2_w2 = layer.ff2_w2.bytes,
            .ff2_b2 = optF32BytesN(layer.ff2_b2),
            .norm_out_w = f32BytesN(layer.norm_out_w),
            .norm_out_b = f32BytesN(layer.norm_out_b),
        };
    }
    const ok_ne = metal.nemotronEncoderGraph(
        alloc,
        x,
        pe,
        glayers,
        tokens,
        d,
        heads,
        ff,
        cfg.conv_kernel,
        chunk,
        left_chunks,
        wk.kind,
        true,
        cfg.conv_kernel - 1,
        out,
    );
    if (!ok_ne) metal.logFallback("nemotron.encoder", "graph-failed");
    return ok_ne;
}

fn ffBlock(alloc: std.mem.Allocator, w1: dt.TensorView, b1: ?[]const f32, w2: dt.TensorView, b2: ?[]const f32, h: []const f32, tokens: usize, d: usize, threads: u32) LoadError![]const f32 {
    const ff: usize = w1.dim(0);
    const mid = try alloc.alloc(f32, tokens * ff);
    dispatch.matMulPar(h, d, ff, w1, b1, mid, threads);
    dispatch.siluInPlace(mid);
    const out = try alloc.alloc(f32, tokens * d);
    dispatch.matMulPar(mid, ff, d, w2, b2, out, threads);
    return out;
}

fn relativePositions(alloc: std.mem.Allocator, tokens: usize, d: usize) LoadError![]const f32 {
    const pe_len = 2 * tokens - 1;
    const pe = try alloc.alloc(f32, pe_len * d);
    const half = d / 2;
    for (0..pe_len) |p| {
        const pos_signed: i64 = @as(i64, @intCast(tokens - 1)) - @as(i64, @intCast(p));
        const pos: f64 = @floatFromInt(pos_signed);
        for (0..half) |i| {
            const freq = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(d)));
            const ang = pos * freq;
            pe[p * d + 2 * i] = @floatCast(@sin(ang));
            pe[p * d + 2 * i + 1] = @floatCast(@cos(ang));
        }
    }
    return pe;
}

fn dumpStats(tag: []const u8, x: []const f32) void {
    if (x.len == 0) return;
    var sum: f32 = 0;
    var mx: f32 = 0;
    for (x) |v| {
        sum += v;
        mx = @max(mx, @abs(v));
    }
    common.dbgPrint("[nemotron] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

fn encode(self: *const NemotronModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32, debug_dump: bool) LoadError!struct { data: []const f32, len: usize } {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const ch: usize = cfg.subsample_channels;
    // Subsampling layout matches the reference Conv2d: H = time, W = freq.
    var cur_h: usize = mel.frames;
    var cur_w: usize = mel.n_mels;
    var cur = try alloc.alloc(f32, cur_h * cur_w);
    @memcpy(cur, mel.data[0 .. cur_h * cur_w]);
    {
        const ho = (cur_h + 3 - 3) / 2 + 1;
        const wo = (cur_w + 3 - 3) / 2 + 1;
        const nxt = try alloc.alloc(f32, ch * ho * wo);
        dispatch.conv2dCausalS2(nxt, cur, self.sub_conv_w, 1, ch, cur_h, cur_w, self.sub_conv_b);
        dispatch.reluInPlace(nxt);
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    for (0..2) |stage| {
        const ho = (cur_h + 3 - 3) / 2 + 1;
        const wo = (cur_w + 3 - 3) / 2 + 1;
        const dw_out = try alloc.alloc(f32, ch * ho * wo);
        dispatch.depthwiseConv2dCausalS2(dw_out, cur, self.sub_dw_w[stage], self.sub_dw_b[stage], ch, cur_h, cur_w);
        const nxt = try alloc.alloc(f32, ch * ho * wo);
        dispatch.pointwiseConv2d(nxt, dw_out, self.sub_pw_w[stage], self.sub_pw_b[stage], ch, ch, ho, wo);
        dispatch.reluInPlace(nxt);
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    const tokens = cur_h;
    const flat_dim = ch * cur_w;
    const flat = try alloc.alloc(f32, tokens * flat_dim);
    for (0..tokens) |t| {
        for (0..ch) |c| {
            for (0..cur_w) |f| flat[t * flat_dim + c * cur_w + f] = cur[(c * cur_h + t) * cur_w + f];
        }
    }
    const x = try alloc.alloc(f32, tokens * d);
    dispatch.matMulPar(flat, flat_dim, d, self.sub_linear_w, self.sub_linear_b, x, threads);
    if (debug_dump) dumpStats("enc.subsample", x);
    const t_len = tokens;
    const heads: usize = cfg.encoder_heads;
    const dh: usize = d / heads;
    const pe = try relativePositions(alloc, t_len, d);
    const metal_out = try alloc.alloc(f32, t_len * d);
    const used_metal = tryMetalNemotronEncode(self, alloc, x, pe, t_len, metal_out);
    if (used_metal) @memcpy(x, metal_out);
    const chunk: usize = @as(usize, cfg.default_lookahead) + 1;
    const left_chunks: usize = if (cfg.sliding_window > 0) (cfg.sliding_window - 1) / @max(chunk, 1) else 0;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const hbuf = try alloc.alloc(f32, t_len * d);
    const qbuf = try alloc.alloc(f32, t_len * d);
    const kbuf = try alloc.alloc(f32, t_len * d);
    const vbuf = try alloc.alloc(f32, t_len * d);
    const abuf = try alloc.alloc(f32, t_len * d);
    const tmp = try alloc.alloc(f32, t_len * d);
    const scores = try alloc.alloc(f32, t_len);
    if (!used_metal) for (self.layers, 0..) |*layer, li| {
        dispatch.layerNormRows(hbuf, x, layer.norm_ff1_w, layer.norm_ff1_b, 1e-5, d, threads);
        const ff1 = try ffBlock(alloc, layer.ff1_w1, layer.ff1_b1, layer.ff1_w2, layer.ff1_b2, hbuf, t_len, d, threads);
        dispatch.addScaled(x, ff1[0 .. t_len * d], 0.5);
        dispatch.layerNormRows(hbuf, x, layer.norm_att_w, layer.norm_att_b, 1e-5, d, threads);
        dispatch.matMulPar(hbuf, d, d, layer.q_w, layer.q_b, qbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.k_w, layer.k_b, kbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.v_w, layer.v_b, vbuf, threads);
        const relk = try alloc.alloc(f32, (2 * t_len - 1) * d);
        dispatch.matMulPar(pe, d, d, layer.relk_w, null, relk, threads);
        // Relative-position attention with chunked-limited mask.
        for (0..heads) |hh| {
            const boff = hh * dh;
            for (0..t_len) |t| {
                const chunk_q = t / chunk;
                const klo = if (chunk_q >= left_chunks) (chunk_q - left_chunks) * chunk else 0;
                const khi = @min(chunk_q * chunk + chunk - 1, t_len - 1);
                const n_k = khi - klo + 1;
                const sc = scores[0..n_k];
                const qseg = qbuf[t * d + boff ..][0..dh];
                for (0..n_k) |ki| {
                    const kk_pos = klo + ki;
                    const kseg = kbuf[kk_pos * d + boff ..][0..dh];
                    const bias_u = layer.bias_u[boff..][0..dh];
                    const bias_v = layer.bias_v[boff..][0..dh];
                    var acc_ac: f32 = 0;
                    var acc_bd: f32 = 0;
                    const rel_signed: i64 = @as(i64, @intCast(kk_pos)) - @as(i64, @intCast(t)) + @as(i64, @intCast(t_len - 1));
                    const rel_idx: usize = @intCast(rel_signed);
                    const rseg = relk[rel_idx * d + boff ..][0..dh];
                    for (0..dh) |j| {
                        acc_ac += (qseg[j] + bias_u[j]) * kseg[j];
                        acc_bd += (qseg[j] + bias_v[j]) * rseg[j];
                    }
                    sc[ki] = (acc_ac + acc_bd) * scale;
                }
                dispatch.softmaxInPlace(sc);
                const out_seg = abuf[t * d + boff ..][0..dh];
                @memset(out_seg, 0);
                for (0..n_k) |ki| {
                    const wgt = sc[ki];
                    const vs = vbuf[(klo + ki) * d + boff ..][0..dh];
                    for (0..dh) |j| out_seg[j] += wgt * vs[j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.o_w, layer.o_b, tmp, threads);
        dispatch.addInPlace(x, tmp);
        // Convolution module.
        dispatch.layerNormRows(hbuf, x, layer.norm_conv_w, layer.norm_conv_b, 1e-5, d, threads);
        const pw1_out = try alloc.alloc(f32, t_len * 2 * d);
        dispatch.matMulPar(hbuf, d, 2 * d, layer.conv_pw1_w, null, pw1_out, threads);
        const glu_ct = try alloc.alloc(f32, d * t_len);
        for (0..t_len) |t| {
            for (0..d) |c| {
                const a = pw1_out[t * 2 * d + c];
                const g = pw1_out[t * 2 * d + d + c];
                glu_ct[c * t_len + t] = a / (1.0 + @exp(-g));
            }
        }
        const dw_out = try alloc.alloc(f32, d * t_len);
        dispatch.depthwiseConv1d(dw_out, glu_ct, layer.conv_dw_w, d, t_len, cfg.conv_kernel, 1, cfg.conv_kernel - 1, null, t_len);
        const act_rows = try alloc.alloc(f32, t_len * d);
        for (0..t_len) |t| {
            for (0..d) |c| act_rows[t * d + c] = dw_out[c * t_len + t];
        }
        dispatch.layerNormRows(tmp, act_rows, layer.conv_norm_w, layer.conv_norm_b, 1e-5, d, threads);
        dispatch.siluInPlace(tmp[0 .. t_len * d]);
        const conv_out = try alloc.alloc(f32, t_len * d);
        dispatch.matMulPar(tmp, d, d, layer.conv_pw2_w, null, conv_out, threads);
        dispatch.addInPlace(x, conv_out);
        dispatch.layerNormRows(hbuf, x, layer.norm_ff2_w, layer.norm_ff2_b, 1e-5, d, threads);
        const ff2 = try ffBlock(alloc, layer.ff2_w1, layer.ff2_b1, layer.ff2_w2, layer.ff2_b2, hbuf, t_len, d, threads);
        dispatch.addScaled(x, ff2[0 .. t_len * d], 0.5);
        dispatch.layerNormRows(tmp, x, layer.norm_out_w, layer.norm_out_b, 1e-5, d, threads);
        @memcpy(x, tmp[0 .. t_len * d]);
        if (debug_dump and (li == 0 or li == 1 or li == self.layers.len - 1)) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "enc.layer{d}", .{li}) catch "enc.layer?";
            dumpStats(tag, x);
        }
    };
    if (debug_dump) dumpStats("enc.final", x);
    return .{ .data = x, .len = t_len };
}

const RnntState = struct {
    h: []f32,
    c: []f32,
    layers: usize,
    hidden: usize,
    lstm_metal_ok: bool = true,
};

fn sigmoid(v: f32) f32 {
    return 1.0 / (1.0 + @exp(-v));
}

fn tryMetalLstmStep(self: *const NemotronModel, alloc: std.mem.Allocator, stt: *RnntState, input: []const f32, out: []f32) bool {
    if (!metal.supported or self.lstm_layers.len == 0) { metal.logFallback("nemotron.lstm", "unsupported"); return false; }
    const hd: usize = self.cfg.decoder_hidden;
    const wk = graphWeightKind(self.dec_proj_w) orelse {
        metal.logFallback("nemotron.lstm", "weight-dtype");
        return false;
    };
    if (!validGraphWeight(self.dec_proj_w, hd, hd, wk.want)) { metal.logFallback("nemotron.lstm", "proj-weight"); return false; }
    const glayers = alloc.alloc(metal.NemotronLstmGraphLayer, self.lstm_layers.len) catch return false;
    for (self.lstm_layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.w_ih, 4 * hd, hd, wk.want) or !validGraphWeight(layer.w_hh, 4 * hd, hd, wk.want)) { metal.logFallback("nemotron.lstm", "lstm-weight"); return false; }
        glayers[i] = .{
            .w_ih = layer.w_ih.bytes,
            .b_ih = f32BytesN(layer.b_ih),
            .w_hh = layer.w_hh.bytes,
            .b_hh = f32BytesN(layer.b_hh),
        };
    }
    const ok = metal.nemotronLstmStepGraph(alloc, input, glayers, self.dec_proj_w.bytes, f32BytesN(self.dec_proj_b), stt.h, stt.c, hd, wk.kind, out);
    if (!ok) metal.logFallback("nemotron.lstm", "graph-failed");
    return ok;
}

fn lstmStep(
    self: *const NemotronModel,
    alloc: std.mem.Allocator,
    stt: *RnntState,
    token: u32,
    threads: u32,
) LoadError![]const f32 {
    const hd: usize = self.cfg.decoder_hidden;
    const input = try alloc.alloc(f32, hd);
    dispatch.copyRow(input, self.embed, token);
    if (stt.lstm_metal_ok) {
        const projected = try alloc.alloc(f32, hd);
        if (tryMetalLstmStep(self, alloc, stt, input, projected)) return projected;
        stt.lstm_metal_ok = false;
    }
    var out_h: []const f32 = input;
    const gates = try alloc.alloc(f32, 4 * hd);
    const tmp_in = try alloc.alloc(f32, hd);
    var li: usize = 0;
    while (li < stt.layers) : (li += 1) {
        const layer = &self.lstm_layers[li];
        const h_prev = stt.h[li * hd ..][0..hd];
        const c_prev = stt.c[li * hd ..][0..hd];
        dispatch.matVec(layer.w_ih, out_h, layer.b_ih, gates, threads);
        const hh = try alloc.alloc(f32, 4 * hd);
        dispatch.matVec(layer.w_hh, h_prev, layer.b_hh, hh, threads);
        for (0..4 * hd) |j| gates[j] += hh[j];
        const h_new = stt.h[li * hd ..][0..hd];
        const c_new = stt.c[li * hd ..][0..hd];
        for (0..hd) |j| {
            const i_gate = sigmoid(gates[j]);
            const f_gate = sigmoid(gates[hd + j]);
            const g_gate = std.math.tanh(gates[2 * hd + j]);
            const o_gate = sigmoid(gates[3 * hd + j]);
            c_new[j] = f_gate * c_prev[j] + i_gate * g_gate;
            h_new[j] = o_gate * std.math.tanh(c_new[j]);
        }
        @memcpy(tmp_in, h_new);
        out_h = tmp_in;
    }
    const projected = try alloc.alloc(f32, hd);
    dispatch.matVec(self.dec_proj_w, out_h, self.dec_proj_b, projected, threads);
    return projected;
}

pub fn transcribe(
    self: *const NemotronModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    lang: []const u8,
    threads: u32,
    debug_dump: bool,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const enc = try encode(self, alloc, mel, threads, debug_dump);
    const d: usize = cfg.d_model;
    const dh: usize = cfg.decoder_hidden;
    const prompt_id = cfgmod.promptIdFor(cfg, lang);
    const fused_dim: usize = d + cfg.num_prompts;
    const fused = try alloc.alloc(f32, enc.len * fused_dim);
    for (0..enc.len) |t| {
        @memcpy(fused[t * fused_dim ..][0..d], enc.data[t * d ..][0..d]);
        @memset(fused[t * fused_dim + d ..][0..cfg.num_prompts], 0);
        if (prompt_id < cfg.num_prompts) fused[t * fused_dim + d + prompt_id] = 1;
    }
    const p_mid: usize = cfg.prompt_intermediate;
    if (p_mid == 0) return error.InvalidConfig;
    const p1 = try alloc.alloc(f32, enc.len * p_mid);
    dispatch.matMulPar(fused, fused_dim, p_mid, self.prompt_w1, self.prompt_b1, p1, threads);
    for (p1) |*v| v.* = @max(v.*, 0);
    const p2 = try alloc.alloc(f32, enc.len * d);
    dispatch.matMulPar(p1, p_mid, d, self.prompt_w2, self.prompt_b2, p2, threads);
    const enc640 = try alloc.alloc(f32, enc.len * dh);
    dispatch.matMulPar(p2, d, dh, self.enc_proj_w, self.enc_proj_b, enc640, threads);
    if (debug_dump) dumpStats("enc640", enc640);
    var stt = RnntState{
        .h = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * dh),
        .c = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * dh),
        .layers = cfg.decoder_layers,
        .hidden = dh,
    };
    @memset(stt.h, 0);
    @memset(stt.c, 0);
    var dec = try lstmStep(self, alloc, &stt, cfg.blank_id, threads);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    const vocab: usize = cfg.vocab_size;
    var use_joint_metal = false;
    var joint_wkind: u32 = 0;
    if (metal.supported) {
        if (graphWeightKind(self.joint_w)) |wk| {
            if (validGraphWeight(self.joint_w, vocab, dh, wk.want)) {
                use_joint_metal = true;
                joint_wkind = wk.kind;
            } else {
                metal.logFallback("nemotron.joint", "weight-shape");
            }
        } else {
            metal.logFallback("nemotron.joint", "weight-dtype");
        }
    }
    const logits = try alloc.alloc(f32, vocab);
    const joint_in = try alloc.alloc(f32, dh);
    for (0..enc.len) |t| {
        var symbols: u32 = 0;
        while (true) {
            for (0..dh) |j| {
                const s = enc640[t * dh + j] + dec[j];
                joint_in[j] = if (s > 0) s else 0;
            }
            if (use_joint_metal) {
                if (!metal.nemotronJointGraph(alloc, enc640[t * dh ..][0..dh], dec, self.joint_w.bytes, f32BytesN(self.joint_b), dh, joint_wkind, logits)) {
                    use_joint_metal = false;
                    metal.logFallback("nemotron.joint", "graph-failed");
                    dispatch.matVec(self.joint_w, joint_in, self.joint_b, logits, threads);
                }
            } else {
                dispatch.matVec(self.joint_w, joint_in, self.joint_b, logits, threads);
            }
            var best: u32 = 0;
            var best_v: f32 = logits[0];
            for (logits[1..], 1..) |v, vi| {
                if (v > best_v) {
                    best_v = v;
                    best = @intCast(vi);
                }
            }
            if (debug_dump and t < 4 and symbols < 3) {
                common.dbgPrint("[nemotron] t={d} sym={d} argmax={d} logit={d:.3} blank_logit={d:.3} dec0={d:.4},{d:.4} enc0={d:.4}\n", .{ t, symbols, best, best_v, logits[cfg.blank_id], dec[0], dec[1], enc640[t * dh] });
            }
            if (best == cfg.blank_id) break;
            try ids.append(alloc, best);
            symbols += 1;
            if (symbols >= cfg.max_symbols_per_step) break;
            dec = try lstmStep(self, alloc, &stt, best, threads);
        }
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

test "nemotron relative positions and prompt ids" {
    const a = std.testing.allocator;
    const pe = try relativePositions(a, 3, 4);
    defer a.free(pe);
    // tokens=3, pe_len=5 rows; row0 pos=+2: freqs i=0:1, i=1:10000^(-2/4)=0.01
    // row0 = [sin(2), cos(2), sin(0.02), cos(0.02)]
    try std.testing.expectApproxEqAbs(@as(f32, @sin(@as(f32, 2.0))), pe[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @cos(@as(f32, 2.0))), pe[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @sin(@as(f32, 0.02))), pe[2], 1e-5);
    // middle row pos=0 -> sin=0 cos=1
    try std.testing.expectApproxEqAbs(@as(f32, 0), pe[2 * 4], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1), pe[2 * 4 + 1], 1e-6);
    var cfg = cfgmod.NemotronCfg{ .default_prompt_id = 101 };
    cfg.prompt_dict = &.{ .{ .code = "en-US", .id = 0 }, .{ .code = "auto", .id = 101 } };
    try std.testing.expectEqual(@as(u32, 101), cfgmod.promptIdFor(cfg, "auto"));
    try std.testing.expectEqual(@as(u32, 0), cfgmod.promptIdFor(cfg, "en-US"));
}
