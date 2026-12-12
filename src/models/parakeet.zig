const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.ParakeetCfg;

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
    conv_dw_b: []const f32,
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

pub const ParakeetModel = struct {
    cfg: Cfg,
    sub_conv_w: []const f32,
    sub_conv_b: []const f32,
    sub_dw1_w: []const f32,
    sub_dw1_b: []const f32,
    sub_pw1_w: []const f32,
    sub_pw1_b: []const f32,
    sub_dw2_w: []const f32,
    sub_dw2_b: []const f32,
    sub_pw2_w: []const f32,
    sub_pw2_b: []const f32,
    sub_linear_w: dt.TensorView,
    sub_linear_b: []const f32,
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

pub fn load(alloc: std.mem.Allocator, table_in: st.TensorTable, cfg: Cfg) LoadError!ParakeetModel {
    const table = table_in;
    if (cfg.d_model == 0 or cfg.encoder_heads == 0 or cfg.d_model % cfg.encoder_heads != 0) return error.InvalidConfig;
    if (cfg.decoder_layers == 0 or cfg.vocab_size == 0) return error.InvalidConfig;
    const d: usize = cfg.d_model;
    const layers = try alloc.alloc(EncLayer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| {
        const p = try fmtAlloc(alloc, "encoder.layers.{d}.", .{i});
        const ap = try fmtAlloc(alloc, "{s}self_attn.", .{p});
        const cp = try fmtAlloc(alloc, "{s}conv.", .{p});
        const f1 = try fmtAlloc(alloc, "{s}feed_forward1.", .{p});
        const f2 = try fmtAlloc(alloc, "{s}feed_forward2.", .{p});
        // BatchNorm after depthwise conv, folded into the dw weights/bias:
        // y_c = s_c * (dw_c - mean_c) + b_c, s_c = w_c / sqrt(var_c + eps).
        const bn_w = try reqF32P(table, alloc, cp, "norm.weight");
        const bn_b = try reqF32P(table, alloc, cp, "norm.bias");
        const bn_mean = try reqF32P(table, alloc, cp, "norm.running_mean");
        const bn_var = try reqF32P(table, alloc, cp, "norm.running_var");
        const dw_raw = try reqF32P(table, alloc, cp, "depthwise_conv.weight");
        const kk: usize = cfg.conv_kernel;
        if (dw_raw.len != d * kk or bn_w.len != d) return error.DimensionMismatch;
        const dw_w = try alloc.alloc(f32, d * kk);
        const dw_b = try alloc.alloc(f32, d);
        for (0..d) |c| {
            const s = bn_w[c] / @sqrt(bn_var[c] + 1e-5);
            dw_b[c] = bn_b[c] - bn_mean[c] * s;
            for (0..kk) |j| dw_w[c * kk + j] = dw_raw[c * kk + j] * s;
        }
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
            .conv_dw_w = dw_w,
            .conv_dw_b = dw_b,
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
        if (layers[i].bias_u.len != d or layers[i].bias_v.len != d) return error.DimensionMismatch;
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
    return .{
        .cfg = cfg,
        .sub_conv_w = try reqF32(table, alloc, "encoder.subsampling.layers.0.weight"),
        .sub_conv_b = try reqF32(table, alloc, "encoder.subsampling.layers.0.bias"),
        .sub_dw1_w = try reqF32(table, alloc, "encoder.subsampling.layers.2.weight"),
        .sub_dw1_b = try reqF32(table, alloc, "encoder.subsampling.layers.2.bias"),
        .sub_pw1_w = try reqF32(table, alloc, "encoder.subsampling.layers.3.weight"),
        .sub_pw1_b = try reqF32(table, alloc, "encoder.subsampling.layers.3.bias"),
        .sub_dw2_w = try reqF32(table, alloc, "encoder.subsampling.layers.5.weight"),
        .sub_dw2_b = try reqF32(table, alloc, "encoder.subsampling.layers.5.bias"),
        .sub_pw2_w = try reqF32(table, alloc, "encoder.subsampling.layers.6.weight"),
        .sub_pw2_b = try reqF32(table, alloc, "encoder.subsampling.layers.6.bias"),
        .sub_linear_w = try reqView(table, "encoder.subsampling.linear.weight"),
        .sub_linear_b = try reqF32(table, alloc, "encoder.subsampling.linear.bias"),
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

fn tryMetalParakeetEncode(self: *const ParakeetModel, alloc: std.mem.Allocator, x: []const f32, pe: []const f32, tokens: usize, out: []f32) bool {
    if (!metal.supported or self.layers.len == 0 or tokens == 0) { metal.logFallback("parakeet.encoder", "unsupported"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const heads: usize = cfg.encoder_heads;
    if (d == 0 or heads == 0 or d % heads != 0) { metal.logFallback("parakeet.encoder", "shape"); return false; }
    const ff = self.layers[0].ff1_w1.dim(0);
    if (ff == 0) { metal.logFallback("parakeet.encoder", "ff"); return false; }
    const wk = graphWeightKind(self.layers[0].ff1_w1) orelse {
        metal.logFallback("parakeet.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.NemotronEncoderGraphLayer, self.layers.len) catch return false;
    for (self.layers, 0..) |*layer, i| {
        if (layer.ff1_w1.dim(0) != ff or layer.ff2_w1.dim(0) != ff) { metal.logFallback("parakeet.encoder", "ff-shape"); return false; }
        if (!validGraphWeight(layer.ff1_w1, ff, d, wk.want) or !validGraphWeight(layer.ff1_w2, d, ff, wk.want)) { metal.logFallback("parakeet.encoder", "ff1-weight"); return false; }
        if (!validGraphWeight(layer.ff2_w1, ff, d, wk.want) or !validGraphWeight(layer.ff2_w2, d, ff, wk.want)) { metal.logFallback("parakeet.encoder", "ff2-weight"); return false; }
        if (!validGraphWeight(layer.q_w, d, d, wk.want) or !validGraphWeight(layer.k_w, d, d, wk.want) or !validGraphWeight(layer.v_w, d, d, wk.want) or !validGraphWeight(layer.o_w, d, d, wk.want) or !validGraphWeight(layer.relk_w, d, d, wk.want)) { metal.logFallback("parakeet.encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.conv_pw1_w, 2 * d, d, wk.want) or !validGraphWeight(layer.conv_pw2_w, d, d, wk.want)) { metal.logFallback("parakeet.encoder", "conv-weight"); return false; }
        if (layer.bias_u.len != d or layer.bias_v.len != d or layer.conv_dw_w.len != d * cfg.conv_kernel or layer.conv_dw_b.len != d) { metal.logFallback("parakeet.encoder", "bias-shape"); return false; }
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
            .conv_dw_b = f32BytesN(layer.conv_dw_b),
            .conv_norm_w = f32BytesN(layer.norm_conv_w),
            .conv_norm_b = f32BytesN(layer.norm_conv_b),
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
    // Full attention: chunk = tokens selects the whole sequence in the
    // relative-chunk kernel; conv module has BatchNorm (folded) instead of
    // the post-depthwise LayerNorm, with symmetric padding.
    const ok = metal.nemotronEncoderGraph(
        alloc,
        x,
        pe,
        glayers,
        tokens,
        d,
        heads,
        ff,
        cfg.conv_kernel,
        tokens,
        0,
        wk.kind,
        false,
        (cfg.conv_kernel - 1) / 2,
        out,
    );
    if (!ok) metal.logFallback("parakeet.encoder", "graph-failed");
    return ok;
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
    common.dbgPrint("[parakeet] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

fn convOut(in: usize) usize {
    return (in - 1) / 2 + 1;
}

fn encode(self: *const ParakeetModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32, debug_dump: bool) LoadError!struct { data: []const f32, len: usize } {
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const ch: usize = cfg.subsample_channels;
    // dw_striding subsampling: [conv2d s2, relu, (dwconv s2, pw1x1, relu) x2],
    // layouts are channel-major [C][T][F] with H=time, W=freq.
    var cur_h: usize = mel.frames;
    var cur_w: usize = mel.n_mels;
    var cur = try alloc.alloc(f32, cur_h * cur_w);
    @memcpy(cur, mel.data[0 .. cur_h * cur_w]);
    {
        const ho = convOut(cur_h);
        const wo = convOut(cur_w);
        const nxt = try alloc.alloc(f32, ch * ho * wo);
        dispatch.conv2dS2P1Par(nxt, cur, self.sub_conv_w, 1, ch, cur_h, cur_w, self.sub_conv_b, threads);
        dispatch.reluInPlace(nxt);
        if (debug_dump) dumpStats("sub.conv0", nxt);
        cur = nxt;
        cur_h = ho;
        cur_w = wo;
    }
    const sub_dw = [2][]const f32{ self.sub_dw1_w, self.sub_dw2_w };
    const sub_dw_b = [2][]const f32{ self.sub_dw1_b, self.sub_dw2_b };
    const sub_pw = [2][]const f32{ self.sub_pw1_w, self.sub_pw2_w };
    const sub_pw_b = [2][]const f32{ self.sub_pw1_b, self.sub_pw2_b };
    for (0..2) |stage| {
        {
            const ho = convOut(cur_h);
            const wo = convOut(cur_w);
            const nxt = try alloc.alloc(f32, ch * ho * wo);
            dispatch.depthwiseConv2dS2P1(nxt, cur, sub_dw[stage], sub_dw_b[stage], ch, cur_h, cur_w);
            if (debug_dump) dumpStats(if (stage == 0) "sub.dw1" else "sub.dw2", nxt);
            cur = nxt;
            cur_h = ho;
            cur_w = wo;
        }
        {
            const nxt = try alloc.alloc(f32, ch * cur_h * cur_w);
            dispatch.pointwiseConv2d(nxt, cur, sub_pw[stage], sub_pw_b[stage], ch, ch, cur_h, cur_w);
            if (debug_dump) dumpStats(if (stage == 0) "sub.pw1" else "sub.pw2", nxt);
            dispatch.reluInPlace(nxt);
            cur = nxt;
        }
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
    const used_metal = tryMetalParakeetEncode(self, alloc, x, pe, t_len, metal_out);
    if (used_metal) @memcpy(x, metal_out);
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
        // Relative-position attention, full context (offline model).
        for (0..heads) |hh| {
            const boff = hh * dh;
            for (0..t_len) |t| {
                const sc = scores;
                const qseg = qbuf[t * d + boff ..][0..dh];
                for (0..t_len) |kk_pos| {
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
                    sc[kk_pos] = (acc_ac + acc_bd) * scale;
                }
                dispatch.softmaxInPlace(sc);
                const out_seg = abuf[t * d + boff ..][0..dh];
                @memset(out_seg, 0);
                for (0..t_len) |kk_pos| {
                    const wgt = sc[kk_pos];
                    const vs = vbuf[kk_pos * d + boff ..][0..dh];
                    for (0..dh) |j| out_seg[j] += wgt * vs[j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.o_w, layer.o_b, tmp, threads);
        dispatch.addInPlace(x, tmp);
        // Convolution module: LN -> pw1 -> GLU -> dwconv (BatchNorm folded
        // into dw weights/bias at load) -> silu -> pw2.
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
        dispatch.depthwiseConv1d(dw_out, glu_ct, layer.conv_dw_w, d, t_len, cfg.conv_kernel, 1, (cfg.conv_kernel - 1) / 2, layer.conv_dw_b, t_len);
        const act_rows = try alloc.alloc(f32, t_len * d);
        for (0..t_len) |t| {
            for (0..d) |c| act_rows[t * d + c] = dw_out[c * t_len + t];
        }
        dispatch.siluInPlace(act_rows);
        const conv_out = try alloc.alloc(f32, t_len * d);
        dispatch.matMulPar(act_rows, d, d, layer.conv_pw2_w, null, conv_out, threads);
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

fn tryMetalLstmStep(self: *const ParakeetModel, alloc: std.mem.Allocator, stt: *RnntState, input: []const f32, out: []f32) bool {
    if (!metal.supported or self.lstm_layers.len == 0) { metal.logFallback("parakeet.lstm", "unsupported"); return false; }
    const hd: usize = self.cfg.decoder_hidden;
    const wk = graphWeightKind(self.dec_proj_w) orelse {
        metal.logFallback("parakeet.lstm", "weight-dtype");
        return false;
    };
    if (!validGraphWeight(self.dec_proj_w, hd, hd, wk.want)) { metal.logFallback("parakeet.lstm", "proj-weight"); return false; }
    const glayers = alloc.alloc(metal.NemotronLstmGraphLayer, self.lstm_layers.len) catch return false;
    for (self.lstm_layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.w_ih, 4 * hd, hd, wk.want) or !validGraphWeight(layer.w_hh, 4 * hd, hd, wk.want)) { metal.logFallback("parakeet.lstm", "lstm-weight"); return false; }
        glayers[i] = .{
            .w_ih = layer.w_ih.bytes,
            .b_ih = f32BytesN(layer.b_ih),
            .w_hh = layer.w_hh.bytes,
            .b_hh = f32BytesN(layer.b_hh),
        };
    }
    const ok = metal.nemotronLstmStepGraph(alloc, input, glayers, self.dec_proj_w.bytes, f32BytesN(self.dec_proj_b), stt.h, stt.c, hd, wk.kind, out);
    if (!ok) metal.logFallback("parakeet.lstm", "graph-failed");
    return ok;
}

fn lstmStep(
    self: *const ParakeetModel,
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
    self: *const ParakeetModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    threads: u32,
    debug_dump: bool,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const enc = try encode(self, alloc, mel, threads, debug_dump);
    const d: usize = cfg.d_model;
    const dh: usize = cfg.decoder_hidden;
    const enc640 = try alloc.alloc(f32, enc.len * dh);
    dispatch.matMulPar(enc.data, d, dh, self.enc_proj_w, self.enc_proj_b, enc640, threads);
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
    const n_dur: usize = cfg.durations_len;
    const joint_rows: usize = vocab + n_dur;
    const logits = try alloc.alloc(f32, joint_rows);
    const joint_in = try alloc.alloc(f32, dh);
    var use_joint_metal = false;
    var joint_wkind: u32 = 0;
    if (metal.supported) {
        if (graphWeightKind(self.joint_w)) |wk| {
            if (validGraphWeight(self.joint_w, joint_rows, dh, wk.want)) {
                use_joint_metal = true;
                joint_wkind = wk.kind;
            } else {
                metal.logFallback("parakeet.joint", "weight-shape");
            }
        } else {
            metal.logFallback("parakeet.joint", "weight-dtype");
        }
    }
    var t: usize = 0;
    var symbols: u32 = 0;
    while (t < enc.len) {
        for (0..dh) |j| {
            const s = enc640[t * dh + j] + dec[j];
            joint_in[j] = if (s > 0) s else 0;
        }
        if (use_joint_metal) {
            if (!metal.nemotronJointGraph(alloc, enc640[t * dh ..][0..dh], dec, self.joint_w.bytes, f32BytesN(self.joint_b), dh, joint_wkind, logits)) {
                use_joint_metal = false;
                metal.logFallback("parakeet.joint", "graph-failed");
                dispatch.matVec(self.joint_w, joint_in, self.joint_b, logits, threads);
            }
        } else {
            dispatch.matVec(self.joint_w, joint_in, self.joint_b, logits, threads);
        }
        var best: u32 = 0;
        var best_v: f32 = logits[0];
        for (logits[1..vocab], 1..) |v, vi| {
            if (v > best_v) {
                best_v = v;
                best = @intCast(vi);
            }
        }
        var best_dur: usize = 0;
        var best_dv: f32 = logits[vocab];
        for (logits[vocab + 1 .. joint_rows], 0..) |v, di| {
            if (v > best_dv) {
                best_dv = v;
                best_dur = di + 1;
            }
        }
        const dur = cfg.durations[best_dur];
        if (best == cfg.blank_id) {
            t += @max(dur, 1);
            symbols = 0;
            continue;
        }
        try ids.append(alloc, best);
        symbols += 1;
        dec = try lstmStep(self, alloc, &stt, best, threads);
        if (dur == 0) {
            if (symbols >= 10) {
                t += 1;
                symbols = 0;
            }
            continue;
        }
        t += dur;
        symbols = 0;
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}
