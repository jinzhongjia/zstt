const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const dispatch = @import("../kernels/dispatch.zig");
const pool = @import("../kernels/pool.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.OmniAsrCtcCfg;

fn name(alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, fmt, args) catch return error.OutOfMemory;
}

fn viewFirst(table: st.TensorTable, a: []const u8, b: []const u8) LoadError!dt.TensorView {
    return table.get(a) orelse table.get(b) orelse error.MissingTensor;
}

fn f32First(table: st.TensorTable, alloc: std.mem.Allocator, a: []const u8, b: []const u8) LoadError![]f32 {
    const v = try viewFirst(table, a, b);
    return v.materializeF32(alloc);
}

fn optF32First(table: st.TensorTable, alloc: std.mem.Allocator, a: []const u8, b: []const u8) LoadError!?[]const f32 {
    const v = table.get(a) orelse table.get(b) orelse return null;
    return try v.materializeF32(alloc);
}

fn expectMat(v: dt.TensorView, rows: usize, cols: usize) LoadError!void {
    if (v.ndim != 2 or v.dim(0) != rows or v.dim(1) != cols) return error.DimensionMismatch;
}

fn expectLen(x: []const f32, n: usize) LoadError!void {
    if (x.len != n) return error.DimensionMismatch;
}

fn validateModelShapes(m: *const OmniAsrCtcModel) LoadError!void {
    const cfg = m.cfg;
    const d: usize = cfg.hidden_size;
    const ff: usize = cfg.intermediate;
    const vocab: usize = cfg.vocab_size;
    if (d == 0 or ff == 0 or vocab == 0 or cfg.conv_layers == 0) return error.InvalidConfig;
    const feat_dim: usize = cfg.conv_dim[cfg.conv_layers - 1];
    for (m.convs) |layer| {
        if (layer.w.len != layer.cout * layer.kernel * layer.cin) return error.DimensionMismatch;
        if (layer.bias) |bias| try expectLen(bias, layer.cout);
        try expectLen(layer.ln_w, layer.cout);
        try expectLen(layer.ln_b, layer.cout);
    }
    try expectLen(m.sub_ln_w, feat_dim);
    try expectLen(m.sub_ln_b, feat_dim);
    try expectMat(m.proj_w, d, feat_dim);
    try expectLen(m.proj_b, d);
    const pos_in = d / cfg.pos_groups;
    try expectLen(m.pos_w, d * pos_in * cfg.pos_kernel);
    if (m.pos_b) |pos_b| try expectLen(pos_b, d);
    for (m.layers) |layer| {
        try expectLen(layer.ln1_w, d);
        try expectLen(layer.ln1_b, d);
        try expectMat(layer.q_w, d, d);
        try expectMat(layer.k_w, d, d);
        try expectMat(layer.v_w, d, d);
        try expectMat(layer.out_w, d, d);
        try expectLen(layer.q_b, d);
        try expectLen(layer.k_b, d);
        try expectLen(layer.v_b, d);
        try expectLen(layer.out_b, d);
        try expectLen(layer.ln2_w, d);
        try expectLen(layer.ln2_b, d);
        try expectMat(layer.fc1_w, ff, d);
        try expectMat(layer.fc2_w, d, ff);
        try expectLen(layer.fc1_b, ff);
        try expectLen(layer.fc2_b, d);
    }
    try expectLen(m.final_ln_w, d);
    try expectLen(m.final_ln_b, d);
    try expectMat(m.ctc_w, vocab, d);
    try expectLen(m.ctc_b, vocab);
}

const ConvLayer = struct {
    w: []const f32, // repacked to [cout][kernel * cin]
    bias: ?[]const f32,
    ln_w: []const f32,
    ln_b: []const f32,
    cin: usize,
    cout: usize,
    kernel: usize,
    stride: usize,
};

const EncLayer = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    q_w: dt.TensorView,
    q_b: []const f32,
    k_w: dt.TensorView,
    k_b: []const f32,
    v_w: dt.TensorView,
    v_b: []const f32,
    out_w: dt.TensorView,
    out_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
};

pub const OmniAsrCtcModel = struct {
    cfg: Cfg,
    convs: []const ConvLayer,
    sub_ln_w: []const f32,
    sub_ln_b: []const f32,
    proj_w: dt.TensorView,
    proj_b: []const f32,
    pos_w: []const f32,
    pos_b: ?[]const f32,
    layers: []const EncLayer,
    final_ln_w: []const f32,
    final_ln_b: []const f32,
    ctc_w: dt.TensorView,
    ctc_b: []const f32,
};

fn packConvWeight(alloc: std.mem.Allocator, v: dt.TensorView, cin: usize, cout: usize, kernel: usize) LoadError![]f32 {
    if (v.ndim != 3 or v.dim(0) != cout or v.dim(1) != cin or v.dim(2) != kernel) return error.DimensionMismatch;
    const out = alloc.alloc(f32, cout * kernel * cin) catch return error.OutOfMemory;
    const kk = cin * kernel;
    for (0..cout) |oc| {
        for (0..cin) |ic| {
            for (0..kernel) |ki| {
                out[oc * kernel * cin + ki * cin + ic] = v.valueAtF32(oc * kk + ic * kernel + ki);
            }
        }
    }
    return out;
}

fn foldPositionalWeight(alloc: std.mem.Allocator, direct: ?dt.TensorView, wg: ?dt.TensorView, wv: ?dt.TensorView, d: usize, cin: usize, kernel: usize) LoadError![]f32 {
    if (direct) |v| {
        if (v.ndim != 3 or v.dim(0) != d or v.dim(1) != cin or v.dim(2) != kernel) return error.DimensionMismatch;
        return v.materializeF32(alloc);
    }
    const g = wg orelse return error.MissingTensor;
    const vv = wv orelse return error.MissingTensor;
    if (vv.ndim != 3 or vv.dim(0) != d or vv.dim(1) != cin or vv.dim(2) != kernel) return error.DimensionMismatch;
    const out = alloc.alloc(f32, d * cin * kernel) catch return error.OutOfMemory;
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
        // Defensive support for the more common dim=0 parametrization.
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

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!OmniAsrCtcModel {
    const hf = table.get("ctc_head.weight") != null;
    const fair_prefix: []const u8 = if (table.get("model.final_proj.weight") != null) "model." else "";
    const convs = alloc.alloc(ConvLayer, cfg.conv_layers) catch return error.OutOfMemory;
    var cin: usize = 1;
    for (0..cfg.conv_layers) |i| {
        const cout: usize = cfg.conv_dim[i];
        const kernel: usize = cfg.conv_kernel[i];
        const stride: usize = cfg.conv_stride[i];
        const hfp = try name(alloc, "model.audio_tower.subsampling.conv_layers.{d}.", .{i});
        const fsp = try name(alloc, "{s}encoder_frontend.feature_extractor.layers.{d}.", .{ fair_prefix, i });
        const cw_name_a = try name(alloc, "{s}conv.weight", .{hfp});
        const cw_name_b = try name(alloc, "{s}conv.weight", .{fsp});
        const cw = try viewFirst(table, cw_name_a, cw_name_b);
        convs[i] = .{
            .w = try packConvWeight(alloc, cw, cin, cout, kernel),
            .bias = if (cfg.conv_bias) try f32First(table, alloc, try name(alloc, "{s}conv.bias", .{hfp}), try name(alloc, "{s}conv.bias", .{fsp})) else try optF32First(table, alloc, try name(alloc, "{s}conv.bias", .{hfp}), try name(alloc, "{s}conv.bias", .{fsp})),
            .ln_w = try f32First(table, alloc, try name(alloc, "{s}layer_norm.weight", .{hfp}), try name(alloc, "{s}layer_norm.weight", .{fsp})),
            .ln_b = try f32First(table, alloc, try name(alloc, "{s}layer_norm.bias", .{hfp}), try name(alloc, "{s}layer_norm.bias", .{fsp})),
            .cin = cin,
            .cout = cout,
            .kernel = kernel,
            .stride = stride,
        };
        cin = cout;
    }

    const layers = alloc.alloc(EncLayer, cfg.encoder_layers) catch return error.OutOfMemory;
    for (0..cfg.encoder_layers) |i| {
        const hp = try name(alloc, "model.audio_tower.layers.{d}.", .{i});
        const fp = try name(alloc, "{s}encoder.layers.{d}.", .{ fair_prefix, i });
        const qn_hf = try name(alloc, "{s}attention.q_proj.weight", .{hp});
        const qn_fs = try name(alloc, "{s}self_attn.q_proj.weight", .{fp});
        const kn_hf = try name(alloc, "{s}attention.k_proj.weight", .{hp});
        const kn_fs = try name(alloc, "{s}self_attn.k_proj.weight", .{fp});
        const vn_hf = try name(alloc, "{s}attention.v_proj.weight", .{hp});
        const vn_fs = try name(alloc, "{s}self_attn.v_proj.weight", .{fp});
        const qb = try f32First(table, alloc, try name(alloc, "{s}attention.q_proj.bias", .{hp}), try name(alloc, "{s}self_attn.q_proj.bias", .{fp}));
        const kb = try f32First(table, alloc, try name(alloc, "{s}attention.k_proj.bias", .{hp}), try name(alloc, "{s}self_attn.k_proj.bias", .{fp}));
        const vb = try f32First(table, alloc, try name(alloc, "{s}attention.v_proj.bias", .{hp}), try name(alloc, "{s}self_attn.v_proj.bias", .{fp}));
        layers[i] = .{
            .ln1_w = try f32First(table, alloc, try name(alloc, "{s}layer_norm.weight", .{hp}), try name(alloc, "{s}self_attn_layer_norm.weight", .{fp})),
            .ln1_b = try f32First(table, alloc, try name(alloc, "{s}layer_norm.bias", .{hp}), try name(alloc, "{s}self_attn_layer_norm.bias", .{fp})),
            .q_w = try viewFirst(table, qn_hf, qn_fs),
            .q_b = qb,
            .k_w = try viewFirst(table, kn_hf, kn_fs),
            .k_b = kb,
            .v_w = try viewFirst(table, vn_hf, vn_fs),
            .v_b = vb,
            .out_w = try viewFirst(table, try name(alloc, "{s}attention.out_proj.weight", .{hp}), try name(alloc, "{s}self_attn.output_proj.weight", .{fp})),
            .out_b = try f32First(table, alloc, try name(alloc, "{s}attention.out_proj.bias", .{hp}), try name(alloc, "{s}self_attn.output_proj.bias", .{fp})),
            .ln2_w = try f32First(table, alloc, try name(alloc, "{s}final_layer_norm.weight", .{hp}), try name(alloc, "{s}ffn_layer_norm.weight", .{fp})),
            .ln2_b = try f32First(table, alloc, try name(alloc, "{s}final_layer_norm.bias", .{hp}), try name(alloc, "{s}ffn_layer_norm.bias", .{fp})),
            .fc1_w = try viewFirst(table, try name(alloc, "{s}feed_forward.intermediate_dense.weight", .{hp}), try name(alloc, "{s}ffn.inner_proj.weight", .{fp})),
            .fc1_b = try f32First(table, alloc, try name(alloc, "{s}feed_forward.intermediate_dense.bias", .{hp}), try name(alloc, "{s}ffn.inner_proj.bias", .{fp})),
            .fc2_w = try viewFirst(table, try name(alloc, "{s}feed_forward.output_dense.weight", .{hp}), try name(alloc, "{s}ffn.output_proj.weight", .{fp})),
            .fc2_b = try f32First(table, alloc, try name(alloc, "{s}feed_forward.output_dense.bias", .{hp}), try name(alloc, "{s}ffn.output_proj.bias", .{fp})),
        };
    }

    const pos_direct = table.get("model.audio_tower.encode_positions.conv.weight");
    const pos_g = if (hf) null else table.get(try name(alloc, "{s}encoder_frontend.pos_encoder.conv.weight_g", .{fair_prefix}));
    const pos_v = if (hf) null else table.get(try name(alloc, "{s}encoder_frontend.pos_encoder.conv.weight_v", .{fair_prefix}));
    const d: usize = cfg.hidden_size;
    const groups: usize = cfg.pos_groups;
    const pos_kernel: usize = cfg.pos_kernel;
    if (d % groups != 0) return error.InvalidConfig;
    const pos_in = d / groups;

    const model = OmniAsrCtcModel{
        .cfg = cfg,
        .convs = convs,
        .sub_ln_w = try f32First(table, alloc, "model.audio_tower.subsampling.layer_norm.weight", try name(alloc, "{s}encoder_frontend.post_extract_layer_norm.weight", .{fair_prefix})),
        .sub_ln_b = try f32First(table, alloc, "model.audio_tower.subsampling.layer_norm.bias", try name(alloc, "{s}encoder_frontend.post_extract_layer_norm.bias", .{fair_prefix})),
        .proj_w = try viewFirst(table, "model.audio_tower.subsampling.projection.weight", try name(alloc, "{s}encoder_frontend.model_dim_proj.weight", .{fair_prefix})),
        .proj_b = try f32First(table, alloc, "model.audio_tower.subsampling.projection.bias", try name(alloc, "{s}encoder_frontend.model_dim_proj.bias", .{fair_prefix})),
        .pos_w = try foldPositionalWeight(alloc, pos_direct, pos_g, pos_v, d, pos_in, pos_kernel),
        .pos_b = if (cfg.conv_bias) try f32First(table, alloc, "model.audio_tower.encode_positions.conv.bias", try name(alloc, "{s}encoder_frontend.pos_encoder.conv.bias", .{fair_prefix})) else try optF32First(table, alloc, "model.audio_tower.encode_positions.conv.bias", try name(alloc, "{s}encoder_frontend.pos_encoder.conv.bias", .{fair_prefix})),
        .layers = layers,
        .final_ln_w = try f32First(table, alloc, "model.audio_tower.layer_norm.weight", try name(alloc, "{s}encoder.layer_norm.weight", .{fair_prefix})),
        .final_ln_b = try f32First(table, alloc, "model.audio_tower.layer_norm.bias", try name(alloc, "{s}encoder.layer_norm.bias", .{fair_prefix})),
        .ctc_w = try viewFirst(table, "ctc_head.weight", try name(alloc, "{s}final_proj.weight", .{fair_prefix})),
        .ctc_b = try f32First(table, alloc, "ctc_head.bias", try name(alloc, "{s}final_proj.bias", .{fair_prefix})),
    };
    try validateModelShapes(&model);
    return model;
}

pub fn outputFrames(n_samples: usize, cfg: Cfg) usize {
    var n = n_samples;
    for (0..cfg.conv_layers) |i| {
        const k: usize = cfg.conv_kernel[i];
        const s: usize = cfg.conv_stride[i];
        if (n < k) return 0;
        n = (n - k) / s + 1;
    }
    return n;
}

fn inputLenForFrames(frames: usize, cfg: Cfg) usize {
    if (frames == 0) return 0;
    var need = frames;
    var i = cfg.conv_layers;
    while (i > 0) {
        i -= 1;
        need = (need - 1) * cfg.conv_stride[i] + cfg.conv_kernel[i];
    }
    return need;
}

fn totalStride(cfg: Cfg) usize {
    var p: usize = 1;
    for (0..cfg.conv_layers) |i| p *= cfg.conv_stride[i];
    return p;
}

fn normalizeWave(alloc: std.mem.Allocator, samples: []const f32) LoadError![]f32 {
    const out = alloc.alloc(f32, samples.len) catch return error.OutOfMemory;
    if (samples.len == 0) return out;
    var sum: f64 = 0;
    for (samples) |v| sum += v;
    const mean64 = sum / @as(f64, @floatFromInt(samples.len));
    const mean: f32 = @floatCast(mean64);
    var ss: f32 = 0;
    for (samples) |v| {
        const d = v - mean;
        ss += d * d;
    }
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(samples.len)) + 1e-5);
    for (samples, 0..) |v, i| out[i] = (v - mean) * inv;
    return out;
}

fn convLayerGEMM(col: []f32, out: []f32, inp: []const f32, layer: ConvLayer, t_out: usize, threads: u32) void {
    const cin = layer.cin;
    const kernel = layer.kernel;
    const stride = layer.stride;
    for (0..t_out) |t| {
        const base = t * stride;
        for (0..kernel) |ki| {
            const src = (base + ki) * cin;
            const dst = t * kernel * cin + ki * cin;
            @memcpy(col[dst .. dst + cin], inp[src .. src + cin]);
        }
    }
    const wv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(layer.w), .dtype = .f32, .shape = .{ layer.cout, kernel * cin, 0, 0 }, .ndim = 2 };
    dispatch.matMulPar(col, kernel * cin, layer.cout, wv, layer.bias, out[0 .. t_out * layer.cout], threads);
    dispatch.layerNormRows(out[0 .. t_out * layer.cout], out[0 .. t_out * layer.cout], layer.ln_w, layer.ln_b, 1e-5, layer.cout, threads);
    dispatch.geluInPlace(out[0 .. t_out * layer.cout]);
}

fn convFeatures(self: *const OmniAsrCtcModel, alloc: std.mem.Allocator, samples_norm: []const f32, frames_total: usize, threads: u32) LoadError![]f32 {
    const cfg = self.cfg;
    const feat_dim: usize = cfg.conv_dim[cfg.conv_layers - 1];
    const d: usize = cfg.hidden_size;
    const features = alloc.alloc(f32, frames_total * d) catch return error.OutOfMemory;
    if (frames_total == 0) return features;

    // 256 final frames is about five seconds and bounds the largest im2col
    // scratch to a few tens of MiB even though the waveform frontend has a
    // large receptive field and seven strided stages.
    const chunk_frames: usize = 256;
    const max_raw = inputLenForFrames(chunk_frames, cfg);
    var max_vals: usize = 1;
    var max_col: usize = 1;
    var ntmp = max_raw;
    var ctmp: usize = 1;
    for (0..cfg.conv_layers) |i| {
        const k: usize = cfg.conv_kernel[i];
        const s: usize = cfg.conv_stride[i];
        const tout = (ntmp - k) / s + 1;
        const cout: usize = cfg.conv_dim[i];
        max_vals = @max(max_vals, tout * cout);
        max_col = @max(max_col, tout * ctmp * k);
        ntmp = tout;
        ctmp = cout;
    }
    const buf_a = alloc.alloc(f32, max_vals) catch return error.OutOfMemory;
    const buf_b = alloc.alloc(f32, max_vals) catch return error.OutOfMemory;
    const col = alloc.alloc(f32, max_col) catch return error.OutOfMemory;
    const stride_total = totalStride(cfg);

    var f0: usize = 0;
    while (f0 < frames_total) {
        const m = @min(chunk_frames, frames_total - f0);
        const raw_start = f0 * stride_total;
        const need = inputLenForFrames(m, cfg);
        const raw_end = @min(samples_norm.len, raw_start + need);
        if (raw_end <= raw_start) return error.DimensionMismatch;
        var cur: []const f32 = samples_norm[raw_start..raw_end];
        var cur_t = raw_end - raw_start;
        var use_a = true;
        for (self.convs) |layer| {
            if (cur_t < layer.kernel) return error.DimensionMismatch;
            const tout = (cur_t - layer.kernel) / layer.stride + 1;
            const dst = if (use_a) buf_a else buf_b;
            convLayerGEMM(col, dst, cur, layer, tout, threads);
            cur = dst[0 .. tout * layer.cout];
            cur_t = tout;
            use_a = !use_a;
        }
        if (cur_t != m) return error.DimensionMismatch;
        const final_rows = cur[0 .. m * feat_dim];
        dispatch.layerNormRows(@constCast(final_rows), final_rows, self.sub_ln_w, self.sub_ln_b, @floatCast(cfg.layer_norm_eps), feat_dim, threads);
        dispatch.matMulPar(final_rows, feat_dim, d, self.proj_w, self.proj_b, features[f0 * d ..][0 .. m * d], threads);
        f0 += m;
    }
    return features;
}

fn positionalConv(self: *const OmniAsrCtcModel, alloc: std.mem.Allocator, x: []f32, t_len: usize, threads: u32) LoadError!void {
    const d: usize = self.cfg.hidden_size;
    const groups: usize = self.cfg.pos_groups;
    const kernel: usize = self.cfg.pos_kernel;
    const width = d / groups;
    const kk = width * kernel;
    const pad = kernel / 2;
    const pos_out = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    @memset(pos_out, 0);
    const bt: usize = 128;
    const col = alloc.alloc(f32, bt * kk) catch return error.OutOfMemory;
    const yblock = alloc.alloc(f32, bt * width) catch return error.OutOfMemory;
    var t0: usize = 0;
    while (t0 < t_len) : (t0 += bt) {
        const rows = @min(bt, t_len - t0);
        for (0..groups) |g| {
            @memset(col[0 .. rows * kk], 0);
            for (0..rows) |r| {
                const tg = t0 + r;
                for (0..width) |ic| {
                    for (0..kernel) |ki| {
                        const sp = @as(i64, @intCast(tg + ki)) - @as(i64, @intCast(pad));
                        if (sp >= 0 and sp < @as(i64, @intCast(t_len))) {
                            col[r * kk + ic * kernel + ki] = x[@as(usize, @intCast(sp)) * d + g * width + ic];
                        }
                    }
                }
            }
            const wrow = g * width;
            const wslice = self.pos_w[wrow * kk .. (wrow + width) * kk];
            const wv = dt.TensorView{ .bytes = std.mem.sliceAsBytes(wslice), .dtype = .f32, .shape = .{ width, kk, 0, 0 }, .ndim = 2 };
            const pos_bias: ?[]const f32 = if (self.pos_b) |pb| pb[wrow .. wrow + width] else null;
            dispatch.matMulPar(col[0 .. rows * kk], kk, width, wv, pos_bias, yblock[0 .. rows * width], threads);
            for (0..rows) |r| {
                @memcpy(pos_out[(t0 + r) * d + g * width ..][0..width], yblock[r * width ..][0..width]);
            }
        }
    }
    dispatch.geluInPlace(pos_out);
    dispatch.addInPlace(x, pos_out);
}

const AttnScratch = struct {
    qpack: []f32,
    kpack: []f32,
    vpack: []f32,
    scores: []f32,
    out_h: []f32,
    vt: []f32,
};

const AttnCtx = struct {
    qmat: []const f32,
    kmat: []const f32,
    vmat: []const f32,
    abuf: []f32,
    scratch: AttnScratch,
    T: usize,
    d: usize,
    dh: usize,
    scale: f32,
    qt: usize,

    fn run(ctx: *@This(), h: usize) void {
        const Tn = ctx.T;
        const dn = ctx.d;
        const dh = ctx.dh;
        const q_rows = Tn * dh;
        const qp = ctx.scratch.qpack[h * q_rows ..][0..q_rows];
        const kp = ctx.scratch.kpack[h * q_rows ..][0..q_rows];
        const vp = ctx.scratch.vpack[h * q_rows ..][0..q_rows];
        const oh = ctx.scratch.out_h[h * q_rows ..][0..q_rows];
        const vth = ctx.scratch.vt[h * q_rows ..][0..q_rows];
        const sc_all = ctx.scratch.scores[h * Tn * ctx.qt ..][0 .. Tn * ctx.qt];
        for (0..Tn) |t| {
            for (0..dh) |j| {
                qp[t * dh + j] = ctx.qmat[t * dn + h * dh + j] * ctx.scale;
                kp[t * dh + j] = ctx.kmat[t * dn + h * dh + j];
                vp[t * dh + j] = ctx.vmat[t * dn + h * dh + j];
            }
        }
        for (0..Tn) |t| {
            for (0..dh) |j| vth[j * Tn + t] = vp[t * dh + j];
        }
        const kview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(kp), .dtype = .f32, .shape = .{ Tn, dh, 0, 0 }, .ndim = 2 };
        const vview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vth), .dtype = .f32, .shape = .{ dh, Tn, 0, 0 }, .ndim = 2 };
        var q0: usize = 0;
        while (q0 < Tn) : (q0 += ctx.qt) {
            const rows = @min(ctx.qt, Tn - q0);
            const sc = sc_all[0 .. rows * Tn];
            dispatch.matMulPar(qp[q0 * dh ..][0 .. rows * dh], dh, Tn, kview, null, sc, 1);
            dispatch.softmaxRowsPar(sc, Tn, 1);
            dispatch.matMulPar(sc, Tn, dh, vview, null, oh[q0 * dh ..][0 .. rows * dh], 1);
        }
        for (0..Tn) |t| {
            for (0..dh) |j| ctx.abuf[t * dn + h * dh + j] = oh[t * dh + j];
        }
    }
};

fn encoder(self: *const OmniAsrCtcModel, alloc: std.mem.Allocator, x: []f32, t_len: usize, threads: u32) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const heads: usize = cfg.encoder_heads;
    if (d % heads != 0) return error.InvalidConfig;
    const dh = d / heads;
    const ff: usize = cfg.intermediate;
    const hbuf = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const qmat = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const kmat = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const vmat = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const abuf = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const tmp = alloc.alloc(f32, t_len * d) catch return error.OutOfMemory;
    const fbuf = alloc.alloc(f32, t_len * ff) catch return error.OutOfMemory;
    const qt: usize = 32;
    const scratch = AttnScratch{
        .qpack = alloc.alloc(f32, heads * t_len * dh) catch return error.OutOfMemory,
        .kpack = alloc.alloc(f32, heads * t_len * dh) catch return error.OutOfMemory,
        .vpack = alloc.alloc(f32, heads * t_len * dh) catch return error.OutOfMemory,
        .scores = alloc.alloc(f32, heads * t_len * qt) catch return error.OutOfMemory,
        .out_h = alloc.alloc(f32, heads * t_len * dh) catch return error.OutOfMemory,
        .vt = alloc.alloc(f32, heads * t_len * dh) catch return error.OutOfMemory,
    };
    var actx = AttnCtx{
        .qmat = qmat,
        .kmat = kmat,
        .vmat = vmat,
        .abuf = abuf,
        .scratch = scratch,
        .T = t_len,
        .d = d,
        .dh = dh,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dh))),
        .qt = qt,
    };
    const eps: f32 = @floatCast(cfg.layer_norm_eps);
    for (self.layers) |layer| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, eps, d, threads);
        dispatch.matMulPar(hbuf, d, d, layer.q_w, layer.q_b, qmat, threads);
        dispatch.matMulPar(hbuf, d, d, layer.k_w, layer.k_b, kmat, threads);
        dispatch.matMulPar(hbuf, d, d, layer.v_w, layer.v_b, vmat, threads);
        pool.parRows(AttnCtx, &actx, heads, threads, AttnCtx.run);
        dispatch.matMulPar(abuf, d, d, layer.out_w, layer.out_b, tmp, threads);
        dispatch.addInPlace(x, tmp);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, layer.ln2_b, eps, d, threads);
        dispatch.matMulPar(hbuf, d, ff, layer.fc1_w, layer.fc1_b, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d, layer.fc2_w, layer.fc2_b, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.layerNormRows(hbuf, x, self.final_ln_w, self.final_ln_b, eps, d, threads);
    @memcpy(x, hbuf);
}

fn argmaxRow(row: []const f32) u32 {
    var best: usize = 0;
    var bv: f32 = -std.math.inf(f32);
    for (row, 0..) |v, i| {
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    return @intCast(best);
}

pub fn transcribe(self: *const OmniAsrCtcModel, alloc: std.mem.Allocator, samples: []const f32, threads: u32) LoadError![]u32 {
    const cfg = self.cfg;
    const frames = outputFrames(samples.len, cfg);
    if (frames == 0) return error.DimensionMismatch;
    var scratch_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    const norm = try normalizeWave(scratch, samples);
    const x = try convFeatures(self, scratch, norm, frames, threads);
    try positionalConv(self, scratch, x, frames, threads);
    try encoder(self, scratch, x, frames, threads);

    const d: usize = cfg.hidden_size;
    const vocab: usize = cfg.vocab_size;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    const block_frames: usize = 64;
    const logits = scratch.alloc(f32, block_frames * vocab) catch return error.OutOfMemory;
    var prev: u32 = cfg.blank_id;
    var have_prev = false;
    var f0: usize = 0;
    while (f0 < frames) : (f0 += block_frames) {
        const rows = @min(block_frames, frames - f0);
        const out = logits[0 .. rows * vocab];
        dispatch.matMulPar(x[f0 * d ..][0 .. rows * d], d, vocab, self.ctc_w, self.ctc_b, out, threads);
        for (0..rows) |r| {
            const id = argmaxRow(out[r * vocab ..][0..vocab]);
            if (!have_prev or id != prev) {
                if (id != cfg.blank_id) ids.append(alloc, id) catch return error.OutOfMemory;
                prev = id;
                have_prev = true;
            }
        }
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

test "conv length inverse matches direct contraction" {
    var cfgv = Cfg{ .conv_layers = 7 };
    const ks = [_]u32{ 10, 3, 3, 3, 3, 2, 2 };
    const ss = [_]u32{ 5, 2, 2, 2, 2, 2, 2 };
    for (0..7) |i| {
        cfgv.conv_kernel[i] = ks[i];
        cfgv.conv_stride[i] = ss[i];
    }
    for ([_]usize{ 400, 16000, 63337 }) |n| {
        const frames = outputFrames(n, cfgv);
        if (frames > 0) try std.testing.expect(inputLenForFrames(frames, cfgv) <= n);
        if (frames > 1) try std.testing.expect(inputLenForFrames(frames + 1, cfgv) > n);
    }
}

test "ctc greedy collapse keeps blank-separated duplicates" {
    const rows = [_]u32{ 0, 7, 7, 0, 0, 7, 8, 0 };
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.testing.allocator);
    var prev: u32 = 0;
    var have = false;
    for (rows) |id| {
        if (!have or id != prev) {
            if (id != 0) out.append(std.testing.allocator, id) catch unreachable;
            prev = id;
            have = true;
        }
    }
    try std.testing.expectEqualSlices(u32, &.{ 7, 7, 8 }, out.items);
}
