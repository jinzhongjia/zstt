const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const dispatch = @import("../kernels/dispatch.zig");
const metal = @import("../platform/metal.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.OmniasrCfg;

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
fn reqF32P(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError![]const f32 {
    return reqF32(table, alloc, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}
fn reqViewP(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!dt.TensorView {
    return reqView(table, try fmtAlloc(alloc, "{s}{s}", .{ prefix, field }));
}

const EncLayer = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    q_w: dt.TensorView,
    q_b: []const f32,
    k_w: dt.TensorView,
    k_b: []const f32,
    v_w: dt.TensorView,
    v_b: []const f32,
    o_w: dt.TensorView,
    o_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

const ConvStage = struct {
    w: []const f32,
    b: []const f32,
    ln_w: []const f32,
    ln_b: []const f32,
    kernel: usize,
    stride: usize,
};

pub const OmniasrModel = struct {
    cfg: Cfg,
    convs: []const ConvStage,
    sub_ln_w: []const f32,
    sub_ln_b: []const f32,
    proj_w: dt.TensorView,
    proj_b: []const f32,
    pos_w: []const f32,
    pos_b: []const f32,
    layers: []const EncLayer,
    final_ln_w: []const f32,
    final_ln_b: []const f32,
    ctc_w: dt.TensorView,
    ctc_b: []const f32,
};

fn viewFirst(table: st.TensorTable, a: []const u8, b: []const u8) LoadError!dt.TensorView {
    if (reqView(table, a)) |v| return v else |_| {}
    if (table.get(b)) |v| return v;
    return error.MissingTensor;
}

fn f32First(table: st.TensorTable, alloc: std.mem.Allocator, a: []const u8, b: []const u8) LoadError![]const f32 {
    const v = try viewFirst(table, a, b);
    return v.materializeF32(alloc);
}

fn f32FirstP(table: st.TensorTable, alloc: std.mem.Allocator, pa: []const u8, fa: []const u8, pb: []const u8, fb: []const u8) LoadError![]const f32 {
    const a = try fmtAlloc(alloc, "{s}{s}", .{ pa, fa });
    const b = try fmtAlloc(alloc, "{s}{s}", .{ pb, fb });
    return f32First(table, alloc, a, b);
}

fn viewFirstP(table: st.TensorTable, alloc: std.mem.Allocator, pa: []const u8, fa: []const u8, pb: []const u8, fb: []const u8) LoadError!dt.TensorView {
    const a = try fmtAlloc(alloc, "{s}{s}", .{ pa, fa });
    const b = try fmtAlloc(alloc, "{s}{s}", .{ pb, fb });
    return viewFirst(table, a, b);
}

fn foldPositionalWeight(alloc: std.mem.Allocator, direct: ?dt.TensorView, wg: ?dt.TensorView, wv: ?dt.TensorView, d: usize, cin: usize, kernel: usize) LoadError![]const f32 {
    if (direct) |v| {
        if (v.ndim != 3 or v.dim(0) != d or v.dim(1) != cin or v.dim(2) != kernel) return error.DimensionMismatch;
        return v.materializeF32(alloc);
    }
    const g = wg orelse return error.MissingTensor;
    const vv = wv orelse return error.MissingTensor;
    if (vv.ndim != 3 or vv.dim(0) != d or vv.dim(1) != cin or vv.dim(2) != kernel) return error.DimensionMismatch;
    const out = try alloc.alloc(f32, d * cin * kernel);
    const gn = g.numel() catch return error.DimensionMismatch;
    if (gn == kernel) {
        // fairseq2 applies weight_norm(..., dim=2): normalize each kernel
        // slice over output/input channels, then scale by one g per tap.
        for (0..kernel) |ki| {
            var ss: f64 = 0;
            for (0..d * cin) |i| {
                const x = vv.valueAtF32(i * kernel + ki);
                ss += @as(f64, x) * x;
            }
            const scale = g.valueAtF32(ki) / @as(f32, @floatCast(@sqrt(ss)));
            for (0..d * cin) |i| out[i * kernel + ki] = vv.valueAtF32(i * kernel + ki) * scale;
        }
    } else if (gn == d) {
        const rown = cin * kernel;
        for (0..d) |oc| {
            var ss: f64 = 0;
            for (0..rown) |i| {
                const x = vv.valueAtF32(oc * rown + i);
                ss += @as(f64, x) * x;
            }
            const scale = g.valueAtF32(oc) / @as(f32, @floatCast(@sqrt(ss)));
            for (0..rown) |i| out[oc * rown + i] = vv.valueAtF32(oc * rown + i) * scale;
        }
    } else return error.DimensionMismatch;
    return out;
}

pub fn load(alloc: std.mem.Allocator, table_in: st.TensorTable, cfg: Cfg) LoadError!OmniasrModel {
    const table = table_in;
    if (cfg.hidden == 0 or cfg.heads == 0 or cfg.hidden % cfg.heads != 0) return error.InvalidConfig;
    if (cfg.layers == 0 or cfg.vocab_size == 0 or cfg.conv_stages == 0) return error.InvalidConfig;
    // Dual layout: HF safetensors (`model.audio_tower.*`, `ctc_head.*`) and
    // official fairseq2 `.pt` (`{model.}encoder_frontend.*`,
    // `{model.}encoder.layers.*`, `{model.}final_proj.*`).
    const hf = table.get("ctc_head.weight") != null;
    const fair_prefix: []const u8 = if (table.get("model.final_proj.weight") != null) "model." else "";
    const convs = try alloc.alloc(ConvStage, cfg.conv_stages);
    for (0..cfg.conv_stages) |i| {
        const p = try fmtAlloc(alloc, "model.audio_tower.subsampling.conv_layers.{d}.", .{i});
        const fp = try fmtAlloc(alloc, "{s}encoder_frontend.feature_extractor.layers.{d}.", .{ fair_prefix, i });
        convs[i] = .{
            .w = try f32FirstP(table, alloc, p, "conv.weight", fp, "conv.weight"),
            .b = try f32FirstP(table, alloc, p, "conv.bias", fp, "conv.bias"),
            .ln_w = try f32FirstP(table, alloc, p, "layer_norm.weight", fp, "layer_norm.weight"),
            .ln_b = try f32FirstP(table, alloc, p, "layer_norm.bias", fp, "layer_norm.bias"),
            .kernel = cfg.conv_kernel[i],
            .stride = cfg.conv_stride[i],
        };
    }
    const layers = try alloc.alloc(EncLayer, cfg.layers);
    for (0..cfg.layers) |i| {
        const p = try fmtAlloc(alloc, "model.audio_tower.layers.{d}.", .{i});
        const ap = try fmtAlloc(alloc, "{s}attention.", .{p});
        const fp = try fmtAlloc(alloc, "{s}feed_forward.", .{p});
        const fl = try fmtAlloc(alloc, "{s}encoder.layers.{d}.", .{ fair_prefix, i });
        const sa = try fmtAlloc(alloc, "{s}self_attn.", .{fl});
        const ff = try fmtAlloc(alloc, "{s}ffn.", .{fl});
        layers[i] = .{
            .ln1_w = try f32FirstP(table, alloc, p, "layer_norm.weight", fl, "self_attn_layer_norm.weight"),
            .ln1_b = try f32FirstP(table, alloc, p, "layer_norm.bias", fl, "self_attn_layer_norm.bias"),
            .q_w = try viewFirstP(table, alloc, ap, "q_proj.weight", sa, "q_proj.weight"),
            .q_b = try f32FirstP(table, alloc, ap, "q_proj.bias", sa, "q_proj.bias"),
            .k_w = try viewFirstP(table, alloc, ap, "k_proj.weight", sa, "k_proj.weight"),
            .k_b = try f32FirstP(table, alloc, ap, "k_proj.bias", sa, "k_proj.bias"),
            .v_w = try viewFirstP(table, alloc, ap, "v_proj.weight", sa, "v_proj.weight"),
            .v_b = try f32FirstP(table, alloc, ap, "v_proj.bias", sa, "v_proj.bias"),
            .o_w = try viewFirstP(table, alloc, ap, "out_proj.weight", sa, "output_proj.weight"),
            .o_b = try f32FirstP(table, alloc, ap, "out_proj.bias", sa, "output_proj.bias"),
            .ln2_w = try f32FirstP(table, alloc, p, "final_layer_norm.weight", fl, "ffn_layer_norm.weight"),
            .ln2_b = try f32FirstP(table, alloc, p, "final_layer_norm.bias", fl, "ffn_layer_norm.bias"),
            .fc1_w = try viewFirstP(table, alloc, fp, "intermediate_dense.weight", ff, "inner_proj.weight"),
            .fc1_b = try f32FirstP(table, alloc, fp, "intermediate_dense.bias", ff, "inner_proj.bias"),
            .fc2_w = try viewFirstP(table, alloc, fp, "output_dense.weight", ff, "output_proj.weight"),
            .fc2_b = try f32FirstP(table, alloc, fp, "output_dense.bias", ff, "output_proj.bias"),
        };
    }
    const d: usize = cfg.hidden;
    const pos_groups: usize = cfg.pos_groups;
    const pos_kernel: usize = cfg.pos_kernel;
    if (d % pos_groups != 0) return error.InvalidConfig;
    const pos_in = d / pos_groups;
    const pos_direct = table.get("model.audio_tower.encode_positions.conv.weight");
    const pos_g = if (hf) null else table.get(try fmtAlloc(alloc, "{s}encoder_frontend.pos_encoder.conv.weight_g", .{fair_prefix}));
    const pos_v = if (hf) null else table.get(try fmtAlloc(alloc, "{s}encoder_frontend.pos_encoder.conv.weight_v", .{fair_prefix}));
    const fair = struct {
        fn pre(a: std.mem.Allocator, pfx: []const u8, suffix: []const u8) LoadError![]const u8 {
            return fmtAlloc(a, "{s}{s}", .{ pfx, suffix });
        }
    }.pre;
    return .{
        .cfg = cfg,
        .convs = convs,
        .sub_ln_w = try f32First(table, alloc, "model.audio_tower.subsampling.layer_norm.weight", try fair(alloc, fair_prefix, "encoder_frontend.post_extract_layer_norm.weight")),
        .sub_ln_b = try f32First(table, alloc, "model.audio_tower.subsampling.layer_norm.bias", try fair(alloc, fair_prefix, "encoder_frontend.post_extract_layer_norm.bias")),
        .proj_w = try viewFirst(table, "model.audio_tower.subsampling.projection.weight", try fair(alloc, fair_prefix, "encoder_frontend.model_dim_proj.weight")),
        .proj_b = try f32First(table, alloc, "model.audio_tower.subsampling.projection.bias", try fair(alloc, fair_prefix, "encoder_frontend.model_dim_proj.bias")),
        .pos_w = try foldPositionalWeight(alloc, pos_direct, pos_g, pos_v, d, pos_in, pos_kernel),
        .pos_b = try f32First(table, alloc, "model.audio_tower.encode_positions.conv.bias", try fair(alloc, fair_prefix, "encoder_frontend.pos_encoder.conv.bias")),
        .layers = layers,
        .final_ln_w = try f32First(table, alloc, "model.audio_tower.layer_norm.weight", try fair(alloc, fair_prefix, "encoder.layer_norm.weight")),
        .final_ln_b = try f32First(table, alloc, "model.audio_tower.layer_norm.bias", try fair(alloc, fair_prefix, "encoder.layer_norm.bias")),
        .ctc_w = try viewFirst(table, "ctc_head.weight", try fair(alloc, fair_prefix, "final_proj.weight")),
        .ctc_b = try f32First(table, alloc, "ctc_head.bias", try fair(alloc, fair_prefix, "final_proj.bias")),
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

fn tryMetalEncoder(self: *const OmniasrModel, alloc: std.mem.Allocator, x: []const f32, tokens: usize, out: []f32) bool {
    if (!metal.supported or self.layers.len == 0 or tokens == 0) { metal.logFallback("omniasr.encoder", "unsupported"); return false; }
    const cfg = self.cfg;
    const d: usize = cfg.hidden;
    const heads: usize = cfg.heads;
    const ff: usize = cfg.intermediate;
    if (d == 0 or heads == 0 or d % heads != 0) { metal.logFallback("omniasr.encoder", "shape"); return false; }
    const wk = graphWeightKind(self.layers[0].q_w) orelse {
        metal.logFallback("omniasr.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.OmniasrGraphLayer, self.layers.len) catch return false;
    for (self.layers, 0..) |*layer, i| {
        if (!validGraphWeight(layer.q_w, d, d, wk.want) or !validGraphWeight(layer.k_w, d, d, wk.want) or !validGraphWeight(layer.v_w, d, d, wk.want) or !validGraphWeight(layer.o_w, d, d, wk.want)) { metal.logFallback("omniasr.encoder", "attn-weight"); return false; }
        if (!validGraphWeight(layer.fc1_w, ff, d, wk.want) or !validGraphWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("omniasr.encoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32BytesN(layer.ln1_w),
            .ln1_b = f32BytesN(layer.ln1_b),
            .q_w = layer.q_w.bytes,
            .q_b = f32BytesN(layer.q_b),
            .k_w = layer.k_w.bytes,
            .k_b = f32BytesN(layer.k_b),
            .v_w = layer.v_w.bytes,
            .v_b = f32BytesN(layer.v_b),
            .o_w = layer.o_w.bytes,
            .o_b = f32BytesN(layer.o_b),
            .ln2_w = f32BytesN(layer.ln2_w),
            .ln2_b = f32BytesN(layer.ln2_b),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32BytesN(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32BytesN(layer.fc2_b),
        };
    }
    const ok = metal.omniasrEncoderGraph(
        alloc,
        x,
        glayers,
        f32BytesN(self.final_ln_w),
        f32BytesN(self.final_ln_b),
        tokens,
        d,
        heads,
        ff,
        1e-5,
        wk.kind,
        out,
    );
    if (!ok) metal.logFallback("omniasr.encoder", "graph-failed");
    return ok;
}

fn transposeCT(alloc: std.mem.Allocator, inp: []const f32, channels: usize, t: usize) LoadError![]f32 {
    const out = try alloc.alloc(f32, channels * t);
    for (0..t) |tt| {
        for (0..channels) |c| out[tt * channels + c] = inp[c * t + tt];
    }
    return out;
}

fn transposeTC(alloc: std.mem.Allocator, inp: []const f32, t: usize, channels: usize) LoadError![]f32 {
    const out = try alloc.alloc(f32, channels * t);
    for (0..t) |tt| {
        for (0..channels) |c| out[c * t + tt] = inp[tt * channels + c];
    }
    return out;
}

const EncOut = struct { data: []const f32, len: usize };

fn encode(self: *const OmniasrModel, alloc: std.mem.Allocator, samples_in: []const f32, threads: u32) LoadError!EncOut {
    const cfg = self.cfg;
    const d: usize = cfg.hidden;
    const heads: usize = cfg.heads;
    const dh = d / heads;
    const ff: usize = cfg.intermediate;
    const th: usize = threads;
    if (samples_in.len == 0) return error.DimensionMismatch;
    // Feature-extractor normalization (do_normalize): zero mean, unit var.
    var mean: f64 = 0;
    for (samples_in) |v| mean += v;
    mean /= @floatFromInt(samples_in.len);
    var varr: f64 = 0;
    for (samples_in) |v| {
        const dv = @as(f64, v) - mean;
        varr += dv * dv;
    }
    varr /= @floatFromInt(samples_in.len);
    const inv_std: f32 = @floatCast(1.0 / @sqrt(varr + 1e-5));
    const mean32: f32 = @floatCast(mean);
    const samples = try alloc.alloc(f32, samples_in.len);
    for (samples_in, 0..) |v, i| samples[i] = (v - mean32) * inv_std;

    // Conv frontend: per stage conv1d (padding 0) -> LN over channels -> GELU.
    var cur = samples;
    var cin: usize = 1;
    var t_cur: usize = samples.len;
    for (self.convs, 0..) |*stage, si| {
        const cout: usize = cfg.conv_dim[si];
        if (t_cur < stage.kernel) return error.DimensionMismatch;
        const t_out = (t_cur - stage.kernel) / stage.stride + 1;
        const nxt = try alloc.alloc(f32, cout * t_out);
        try dispatch.conv1dGEMM(alloc, nxt, cur, stage.w, cin, cout, t_cur, stage.kernel, stage.stride, 0, stage.b, t_out, th);
        const rows = try transposeCT(alloc, nxt, cout, t_out);
        dispatch.layerNormRows(rows, rows, stage.ln_w, stage.ln_b, 1e-5, cout, @intCast(th));
        dispatch.geluInPlace(rows);
        cur = try transposeTC(alloc, rows, t_out, cout);
        cin = cout;
        t_cur = t_out;
    }
    const T = t_cur;
    const rows = try transposeCT(alloc, cur, cin, T);
    dispatch.layerNormRows(rows, rows, self.sub_ln_w, self.sub_ln_b, 1e-5, cin, @intCast(th));
    const x = try alloc.alloc(f32, T * d);
    dispatch.matMulPar(rows, cin, d, self.proj_w, self.proj_b, x, th);

    // Convolutional positional embedding: grouped conv (kernel = pos_kernel,
    // padding = pos_kernel/2), trimmed to T frames, GELU, added to hidden.
    {
        const groups: usize = cfg.pos_groups;
        const per_g_in = d / groups;
        const kern: usize = cfg.pos_kernel;
        const pad: usize = kern / 2;
        const chan = try transposeTC(alloc, x, T, d);
        const pos_out = try alloc.alloc(f32, d * (T + 1));
        for (0..groups) |g| {
            const w_slice = self.pos_w[g * per_g_in * per_g_in * kern ..][0 .. per_g_in * per_g_in * kern];
            try dispatch.conv1dGEMM(alloc, pos_out[g * per_g_in * (T + 1) ..][0..per_g_in * (T + 1)], chan[g * per_g_in * T ..][0..per_g_in * T], w_slice, per_g_in, per_g_in, T, kern, 1, pad, self.pos_b[g * per_g_in ..][0..per_g_in], T + 1, th);
        }
        const pos_rows = try transposeCT(alloc, pos_out, d, T + 1);
        dispatch.geluInPlace(pos_rows[0 .. T * d]);
        for (0..T * d) |i| x[i] += pos_rows[i];
    }

    const metal_out = try alloc.alloc(f32, T * d);
    if (tryMetalEncoder(self, alloc, x, T, metal_out)) return .{ .data = metal_out, .len = T };

    const hbuf = try alloc.alloc(f32, T * d);
    const qbuf = try alloc.alloc(f32, T * d);
    const kbuf = try alloc.alloc(f32, T * d);
    const vbuf = try alloc.alloc(f32, T * d);
    const abuf = try alloc.alloc(f32, T * d);
    const tmp = try alloc.alloc(f32, T * d);
    const fbuf = try alloc.alloc(f32, T * ff);
    const scores = try alloc.alloc(f32, T);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    for (self.layers) |*layer| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, 1e-5, d, th);
        dispatch.matMulPar(hbuf, d, d, layer.q_w, layer.q_b, qbuf, th);
        dispatch.matMulPar(hbuf, d, d, layer.k_w, layer.k_b, kbuf, th);
        dispatch.matMulPar(hbuf, d, d, layer.v_w, layer.v_b, vbuf, th);
        for (0..heads) |h| {
            const boff = h * dh;
            for (0..T) |t| {
                const qseg = qbuf[t * d + boff ..][0..dh];
                for (0..T) |kk| {
                    const kseg = kbuf[kk * d + boff ..][0..dh];
                    scores[kk] = dispatch.dotF32(qseg, kseg) * scale;
                }
                dispatch.softmaxInPlace(scores);
                const oseg = abuf[t * d + boff ..][0..dh];
                @memset(oseg, 0);
                for (0..T) |kk| {
                    const wgt = scores[kk];
                    const vs = vbuf[kk * d + boff ..][0..dh];
                    for (0..dh) |j| oseg[j] += wgt * vs[j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.o_w, layer.o_b, tmp, th);
        dispatch.addInPlace(x, tmp);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, layer.ln2_b, 1e-5, d, th);
        dispatch.matMulPar(hbuf, d, ff, layer.fc1_w, layer.fc1_b, fbuf, th);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d, layer.fc2_w, layer.fc2_b, tmp, th);
        dispatch.addInPlace(x, tmp);
    }
    const ln_out = try alloc.alloc(f32, T * d);
    dispatch.layerNormRows(ln_out, x, self.final_ln_w, self.final_ln_b, 1e-5, d, th);
    return .{ .data = ln_out, .len = T };
}

pub fn transcribe(
    self: *const OmniasrModel,
    alloc: std.mem.Allocator,
    samples: []const f32,
    threads: u32,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const enc = try encode(self, alloc, samples, threads);
    const d: usize = cfg.hidden;
    const vocab: usize = cfg.vocab_size;
    const logits = try alloc.alloc(f32, enc.len * vocab);
    dispatch.matMulPar(enc.data, d, vocab, self.ctc_w, self.ctc_b, logits, threads);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    var prev: u32 = cfg.blank_id;
    for (0..enc.len) |t| {
        const row = logits[t * vocab ..][0..vocab];
        var best: u32 = 0;
        var best_v: f32 = row[0];
        for (row[1..], 1..) |v, vi| {
            if (v > best_v) {
                best_v = v;
                best = @intCast(vi);
            }
        }
        if (best != prev and best != cfg.blank_id) {
            try ids.append(alloc, best);
        }
        prev = best;
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}
