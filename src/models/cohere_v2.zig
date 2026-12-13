const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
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
    rope_cos: []const f32,
    rope_sin: []const f32,
    enc_rope_cos: []const f32,
    enc_rope_sin: []const f32,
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

fn buildNeoRopeTable(alloc: std.mem.Allocator, positions: usize, head_dim: usize, theta: f64) LoadError!struct { cos: []const f32, sin: []const f32 } {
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

fn f32BytesC(x: []const f32) []const u8 {
    return std.mem.sliceAsBytes(x);
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!CohereModel {
    const rope = try buildNeoRopeTable(alloc, 16384, cfg.head_dim, cfg.rope_theta);
    const enc_hd: usize = if (cfg.enc_head_dim != 0) cfg.enc_head_dim else cfg.d_model / @max(cfg.encoder_heads, 1);
    const enc_rope = try buildNeoRopeTable(alloc, 16384, enc_hd, cfg.rope_theta);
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
    return .{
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
        .rope_cos = rope.cos,
        .rope_sin = rope.sin,
        .enc_rope_cos = enc_rope.cos,
        .enc_rope_sin = enc_rope.sin,
    };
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

fn tryMetalCohereEncode(self: *const CohereModel, alloc: std.mem.Allocator, x: []const f32, tokens: usize, out: []f32) bool {
    if (!metal.supported or self.enc_layers.len == 0 or tokens == 0 or tokens > 16384) { metal.logFallback("cohere.encoder", "unsupported-or-tokens"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.d_model;
    const heads: usize = cfg.encoder_heads;
    if (d == 0 or heads == 0 or d % heads != 0) { metal.logFallback("cohere.encoder", "shape"); return false; }
    const dh: usize = if (cfg.enc_head_dim != 0) cfg.enc_head_dim else d / heads;
    if (dh == 0 or dh % 2 != 0 or heads * dh != d) { metal.logFallback("cohere.encoder", "head-dim"); return false; }
    const ff = self.enc_layers[0].ff1_gate_w.dim(0);
    if (ff == 0 or self.enc_final_w.len != d) { metal.logFallback("cohere.encoder", "final-norm"); return false; }
    const wk = graphWeightKind(self.enc_layers[0].ff1_gate_w) orelse {
        metal.logFallback("cohere.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.CohereEncoderGraphLayer, self.enc_layers.len) catch return false;
    for (self.enc_layers, 0..) |*layer, i| {
        if (layer.ff1_gate_w.dim(0) != ff or layer.ff2_gate_w.dim(0) != ff) return false;
        if (!validGraphWeight(layer.ff1_gate_w, ff, d, wk.want) or !validGraphWeight(layer.ff1_up_w, ff, d, wk.want) or !validGraphWeight(layer.ff1_down_w, d, ff, wk.want)) { metal.logFallback("cohere.encoder", "ff1-weight"); return false; }
        if (!validGraphWeight(layer.ff2_gate_w, ff, d, wk.want) or !validGraphWeight(layer.ff2_up_w, ff, d, wk.want) or !validGraphWeight(layer.ff2_down_w, d, ff, wk.want)) { metal.logFallback("cohere.encoder", "ff2-weight"); return false; }
        if (!validGraphWeight(layer.q_w, d, d, wk.want) or !validGraphWeight(layer.k_w, d, d, wk.want) or !validGraphWeight(layer.v_w, d, d, wk.want) or !validGraphWeight(layer.o_w, d, d, wk.want)) { metal.logFallback("cohere.encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.pw1_w, 2 * d, d, wk.want) or !validGraphWeight(layer.pw2_w, d, d, wk.want)) { metal.logFallback("cohere.encoder", "conv-weight"); return false; }
        if (layer.q_norm_w.len != dh or layer.k_norm_w.len != dh or layer.dw_w.len != d * cfg.conv_kernel or layer.dw_b.len != d) { metal.logFallback("cohere.encoder", "norm-conv-shape"); return false; }
        glayers[i] = .{
            .ln_ff1_w = f32BytesC(layer.ln_ff1_w),
            .ff1_gate_w = layer.ff1_gate_w.bytes,
            .ff1_gate_b = f32BytesC(layer.ff1_gate_b),
            .ff1_up_w = layer.ff1_up_w.bytes,
            .ff1_up_b = f32BytesC(layer.ff1_up_b),
            .ff1_down_w = layer.ff1_down_w.bytes,
            .ff1_down_b = f32BytesC(layer.ff1_down_b),
            .ln_att_w = f32BytesC(layer.ln_att_w),
            .q_w = layer.q_w.bytes,
            .k_w = layer.k_w.bytes,
            .v_w = layer.v_w.bytes,
            .o_w = layer.o_w.bytes,
            .o_b = f32BytesC(layer.o_b),
            .q_norm_w = f32BytesC(layer.q_norm_w),
            .k_norm_w = f32BytesC(layer.k_norm_w),
            .ln_conv_w = f32BytesC(layer.ln_conv_w),
            .pw1_w = layer.pw1_w.bytes,
            .pw1_b = f32BytesC(layer.pw1_b),
            .dw_w = f32BytesC(layer.dw_w),
            .dw_b = f32BytesC(layer.dw_b),
            .pw2_w = layer.pw2_w.bytes,
            .pw2_b = f32BytesC(layer.pw2_b),
            .ln_ff2_w = f32BytesC(layer.ln_ff2_w),
            .ff2_gate_w = layer.ff2_gate_w.bytes,
            .ff2_gate_b = f32BytesC(layer.ff2_gate_b),
            .ff2_up_w = layer.ff2_up_w.bytes,
            .ff2_up_b = f32BytesC(layer.ff2_up_b),
            .ff2_down_w = layer.ff2_down_w.bytes,
            .ff2_down_b = f32BytesC(layer.ff2_down_b),
        };
    }
    const ok_ce = metal.cohereEncoderGraph(
        alloc,
        x,
        glayers,
        f32BytesC(self.enc_final_w),
        std.mem.sliceAsBytes(self.enc_rope_cos),
        std.mem.sliceAsBytes(self.enc_rope_sin),
        tokens,
        d,
        heads,
        ff,
        cfg.conv_kernel,
        @floatCast(cfg.enc_eps),
        out,
        wk.kind,
    );
    if (!ok_ce) metal.logFallback("cohere.encoder", "graph-failed");
    return ok_ce;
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
    const metal_out = try alloc.alloc(f32, t * d);
    const used_metal = tryMetalCohereEncode(self, alloc, x, t, metal_out);
    if (used_metal) @memcpy(x, metal_out);
    if (!used_metal) {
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
        for (self.enc_layers, 0..) |*layer, li| {
            dispatch.rmsNormRows(hbuf, x, layer.ln_ff1_w, eps, d, threads);
            try swigluFFNBatch(alloc, layer.ff1_gate_w, layer.ff1_gate_b, layer.ff1_up_w, layer.ff1_up_b, layer.ff1_down_w, layer.ff1_down_b, hbuf, tmp, t, d, threads);
            dispatch.addScaled(x, tmp[0 .. t * d], 0.5);
            dispatch.rmsNormRows(hbuf, x, layer.ln_att_w, eps, d, threads);
            dispatch.matMulPar(hbuf, d, d, layer.q_w, null, qbuf, threads);
            dispatch.matMulPar(hbuf, d, d, layer.k_w, null, kbuf, threads);
            dispatch.matMulPar(hbuf, d, d, layer.v_w, null, vbuf, threads);
            try perHeadNorm(alloc, qbuf, t, heads, dh, layer.q_norm_w, eps);
            try perHeadNorm(alloc, kbuf, t, heads, dh, layer.k_norm_w, eps);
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
            const pw1_out = try alloc.alloc(f32, t * 2 * d);
            dispatch.matMulPar(hbuf, d, 2 * d, layer.pw1_w, layer.pw1_b, pw1_out, threads);
            const dw_in = try alloc.alloc(f32, d * t);
            for (0..t) |i| {
                for (0..d) |c| {
                    const a = pw1_out[i * 2 * d + c];
                    const g = pw1_out[i * 2 * d + d + c];
                    dw_in[c * t + i] = a / (1.0 + @exp(-g));
                }
            }
            const dw_out = try alloc.alloc(f32, d * t);
            dispatch.depthwiseConv1d(dw_out, dw_in, layer.dw_w, d, t, cfg.conv_kernel, 1, cfg.conv_kernel / 2, layer.dw_b, t);
            dispatch.siluInPlace(dw_out);
            for (0..t) |i| {
                for (0..d) |c| hbuf[i * d + c] = dw_out[c * t + i];
            }
            dispatch.matMulPar(hbuf, d, d, layer.pw2_w, layer.pw2_b, tmp, threads);
            dispatch.addInPlace(x, tmp[0 .. t * d]);
            dispatch.rmsNormRows(hbuf, x, layer.ln_ff2_w, eps, d, threads);
            try swigluFFNBatch(alloc, layer.ff2_gate_w, layer.ff2_gate_b, layer.ff2_up_w, layer.ff2_up_b, layer.ff2_down_w, layer.ff2_down_b, hbuf, tmp, t, d, threads);
            dispatch.addScaled(x, tmp[0 .. t * d], 0.5);
            if (debug_dump and (li == 0 or li == 1 or li == self.enc_layers.len - 1)) {
                var tag_buf: [32]u8 = undefined;
                const tag = std.fmt.bufPrint(&tag_buf, "enc.layer{d}", .{li}) catch "enc.layer?";
                dumpStats(tag, x);
            }
        }
        if (self.enc_final_w.len == d) {
            dispatch.rmsNormRows(tmp, x, self.enc_final_w, eps, d, threads);
            @memcpy(x, tmp[0 .. t * d]);
        }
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
    const max_pos: usize = if (cfg.max_position_embeddings != 0) cfg.max_position_embeddings else 4096;
    const bridged = try alloc.alloc(f32, enc.len * text_d);
    dispatch.matMulPar(enc.data, cfg.d_model, text_d, self.bridge_w, null, bridged, params.threads);
    const self_k = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const self_v = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const cross_k = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * q_heads * head_dim);
    const cross_v = try alloc.alloc(f32, @as(usize, cfg.decoder_layers) * enc.len * q_heads * head_dim);
    for (self.dec_layers, 0..) |*layer, li| {
        const ck_all = try alloc.alloc(f32, enc.len * q_heads * head_dim);
        dispatch.matMulPar(bridged, text_d, q_heads * head_dim, layer.ck_w, null, ck_all, params.threads);
        try perHeadNorm(alloc, ck_all, enc.len, q_heads, head_dim, layer.ck_norm_w, eps);
        @memcpy(cross_k[li * enc.len * q_heads * head_dim ..][0 .. enc.len * q_heads * head_dim], ck_all);
        const cv_layer = cross_v[li * enc.len * q_heads * head_dim ..][0 .. enc.len * q_heads * head_dim];
        dispatch.matMulPar(bridged, text_d, q_heads * head_dim, layer.cv_w, null, cv_layer, params.threads);
    }
    var use_metal = false;
    var gpu_buffers: ?metal.DecoderBuffers = null;
    defer if (gpu_buffers) |bufs| metal.releaseDecoderBuffers(bufs);
    var glayers: []const metal.CohereDecoderGraphLayer = &.{};
    var dec_wkind: u32 = 1;
    metal_decoder: {
        if (!metal.supported or self.dec_layers.len == 0 or q_heads == 0 or kv_heads == 0 or q_heads % kv_heads != 0) break :metal_decoder;
        if (head_dim == 0 or head_dim % 2 != 0 or q_heads * head_dim == 0) break :metal_decoder;
        const q_dim = q_heads * head_dim;
        const kv_dim = kv_heads * head_dim;
        const ff = self.dec_layers[0].gate_w.dim(0);
        const wk = graphWeightKind(self.dec_layers[0].gate_w) orelse break :metal_decoder;
        dec_wkind = wk.kind;
        if (!validGraphWeight(self.embed, vocab, text_d, wk.want)) break :metal_decoder;
        const arr = alloc.alloc(metal.CohereDecoderGraphLayer, self.dec_layers.len) catch break :metal_decoder;
        for (self.dec_layers, 0..) |*layer, i| {
            if (layer.gate_w.dim(0) != ff) break :metal_decoder;
            if (!validGraphWeight(layer.q_w, q_dim, text_d, wk.want) or !validGraphWeight(layer.k_w, kv_dim, text_d, wk.want) or !validGraphWeight(layer.v_w, kv_dim, text_d, wk.want)) break :metal_decoder;
            if (!validGraphWeight(layer.o_w, text_d, q_dim, wk.want)) break :metal_decoder;
            if (!validGraphWeight(layer.cq_w, q_dim, text_d, wk.want) or !validGraphWeight(layer.co_w, text_d, q_dim, wk.want)) break :metal_decoder;
            if (!validGraphWeight(layer.gate_w, ff, text_d, wk.want) or !validGraphWeight(layer.up_w, ff, text_d, wk.want) or !validGraphWeight(layer.down_w, text_d, ff, wk.want)) break :metal_decoder;
            arr[i] = .{
                .self_norm_w = f32BytesC(layer.self_norm_w),
                .q_w = layer.q_w.bytes,
                .k_w = layer.k_w.bytes,
                .v_w = layer.v_w.bytes,
                .o_w = layer.o_w.bytes,
                .q_norm_w = f32BytesC(layer.q_norm_w),
                .k_norm_w = f32BytesC(layer.k_norm_w),
                .cross_norm_w = f32BytesC(layer.cross_norm_w),
                .cq_w = layer.cq_w.bytes,
                .co_w = layer.co_w.bytes,
                .cq_norm_w = f32BytesC(layer.cq_norm_w),
                .ffn_norm_w = f32BytesC(layer.ffn_norm_w),
                .gate_w = layer.gate_w.bytes,
                .up_w = layer.up_w.bytes,
                .down_w = layer.down_w.bytes,
            };
        }
        const cross_bytes = self.dec_layers.len * enc.len * q_heads * head_dim * 4;
        const self_bytes = self.dec_layers.len * max_pos * kv_heads * head_dim * 4;
        const bufs = metal.createDecoderBuffers(alloc, cross_bytes, self_bytes) orelse break :metal_decoder;
        if (!metal.writeDecoderBuffer(bufs.cross_k, std.mem.sliceAsBytes(cross_k)) or !metal.writeDecoderBuffer(bufs.cross_v, std.mem.sliceAsBytes(cross_v))) {
            metal.releaseDecoderBuffers(bufs);
            break :metal_decoder;
        }
        gpu_buffers = bufs;
        glayers = arr;
        use_metal = true;
    }
    if (!use_metal and metal.supported and self.dec_layers.len > 0) metal.logFallback("cohere.decoder", "setup-validation");
    const logits = try alloc.alloc(f32, vocab);
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, prompt);
    var pos: usize = 0;
    const stepOne = struct {
        self_m: *const CohereModel,
        alloc: std.mem.Allocator,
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
        use_metal: *bool,
        dec_wkind: u32,
        gpu_buffers: ?metal.DecoderBuffers,
        glayers: []const metal.CohereDecoderGraphLayer,
        fn run(s: *@This(), token: u32, lg: []f32) LoadError!void {
            const p = s.pos.*;
            if (p >= s.max_pos) return error.DimensionMismatch;
            const d = s.text_d;
            const x = try s.alloc.alloc(f32, d);
            dispatch.copyRow(x, s.self_m.embed, token);
            if (s.use_metal.*) {
                if (metal.cohereDecoderStepGraph(
                    s.alloc,
                    x,
                    s.glayers,
                    f32BytesC(s.self_m.dec_final_w),
                    s.self_m.embed.bytes,
                    s.gpu_buffers orelse unreachable,
                    s.self_k,
                    s.self_v,
                    s.enc_len,
                    s.max_pos,
                    p,
                    d,
                    s.q_heads,
                    s.kv_heads,
                    s.head_dim,
                    s.self_m.dec_layers[0].gate_w.dim(0),
                    std.mem.sliceAsBytes(s.self_m.rope_cos),
                    std.mem.sliceAsBytes(s.self_m.rope_sin),
                    s.eps,
                    lg,
                    s.dec_wkind,
                )) {
                    s.pos.* = p + 1;
                    return;
                }
                metal.logFallback("cohere.decoder", "graph-failed");
                s.use_metal.* = false;
            }
            const h = try s.alloc.alloc(f32, d);
            const q = try s.alloc.alloc(f32, s.q_heads * s.head_dim);
            const kk = try s.alloc.alloc(f32, s.kv_heads * s.head_dim);
            const vv = try s.alloc.alloc(f32, s.kv_heads * s.head_dim);
            const att = try s.alloc.alloc(f32, s.q_heads * s.head_dim);
            const tmp = try s.alloc.alloc(f32, d);
            const scores = try s.alloc.alloc(f32, @max(s.max_pos, s.enc_len));
            const cos_sin = try s.alloc.alloc(f32, s.head_dim);
            ropeTable(p, s.head_dim, s.self_m.cfg.rope_theta, cos_sin[0 .. s.head_dim / 2], cos_sin[s.head_dim / 2 ..][0 .. s.head_dim / 2]);
            const cs = cos_sin[0 .. s.head_dim / 2];
            const sn = cos_sin[s.head_dim / 2 ..][0 .. s.head_dim / 2];
            for (s.self_m.dec_layers, 0..) |*layer, li| {
                dispatch.rmsNorm(h, x, layer.self_norm_w, s.eps);
                dispatch.matVec(layer.q_w, h, null, q, s.threads);
                dispatch.matVec(layer.k_w, h, null, kk, s.threads);
                dispatch.matVec(layer.v_w, h, null, vv, s.threads);
                try perHeadNorm(s.alloc, q, 1, s.q_heads, s.head_dim, layer.q_norm_w, s.eps);
                try perHeadNorm(s.alloc, kk, 1, s.kv_heads, s.head_dim, layer.k_norm_w, s.eps);
                for (0..s.q_heads) |hd| ropeNeoX(q[hd * s.head_dim ..][0..s.head_dim], cs, sn);
                for (0..s.kv_heads) |hd| ropeNeoX(kk[hd * s.head_dim ..][0..s.head_dim], cs, sn);
                @memcpy(s.self_k[(li * s.max_pos + p) * s.kv_heads * s.head_dim ..][0 .. s.kv_heads * s.head_dim], kk);
                @memcpy(s.self_v[(li * s.max_pos + p) * s.kv_heads * s.head_dim ..][0 .. s.kv_heads * s.head_dim], vv);
                const sk = s.self_k[li * s.max_pos * s.kv_heads * s.head_dim ..][0 .. (p + 1) * s.kv_heads * s.head_dim];
                const sv = s.self_v[li * s.max_pos * s.kv_heads * s.head_dim ..][0 .. (p + 1) * s.kv_heads * s.head_dim];
                attentionGQA(att, q, sk, sv, 1, p + 1, s.q_heads, s.kv_heads, s.head_dim, true, p, scores);
                dispatch.matVec(layer.o_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.cross_norm_w, s.eps);
                dispatch.matVec(layer.cq_w, h, null, q, s.threads);
                try perHeadNorm(s.alloc, q, 1, s.q_heads, s.head_dim, layer.cq_norm_w, s.eps);
                const ck = s.cross_k[li * s.enc_len * s.q_heads * s.head_dim ..][0 .. s.enc_len * s.q_heads * s.head_dim];
                const cv = s.cross_v[li * s.enc_len * s.q_heads * s.head_dim ..][0 .. s.enc_len * s.q_heads * s.head_dim];
                attentionGQA(att, q, ck, cv, 1, s.enc_len, s.q_heads, s.q_heads, s.head_dim, false, 0, scores);
                dispatch.matVec(layer.co_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.ffn_norm_w, s.eps);
                try swigluFFN(s.alloc, layer.gate_w, null, layer.up_w, null, layer.down_w, null, h, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
            }
            dispatch.rmsNorm(h, x, s.self_m.dec_final_w, s.eps);
            dispatch.matVec(s.self_m.embed, h, null, lg, s.threads);
            s.pos.* = p + 1;
        }
    };
    var ctx = stepOne{
        .self_m = self,
        .alloc = alloc,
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
        .use_metal = &use_metal,
        .dec_wkind = dec_wkind,
        .gpu_buffers = gpu_buffers,
        .glayers = glayers,
    };
    for (prompt) |pid| try ctx.run(pid, logits);
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    const max_new = common.generationNewTokenCap(params, prompt.len);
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
