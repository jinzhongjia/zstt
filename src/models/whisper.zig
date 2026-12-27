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
const Cfg = cfgmod.WhisperCfg;

const Attn = struct {
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    q_b: ?[]const f32,
    k_b: ?[]const f32,
    v_b: ?[]const f32,
    o_b: ?[]const f32,
};

const Layer = struct {
    self_attn: Attn,
    ln1_w: []const f32,
    ln1_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
    cross_attn: ?Attn = null,
    ln_cross_w: []const f32 = &.{},
    ln_cross_b: []const f32 = &.{},
};

pub const WhisperModel = struct {
    cfg: Cfg,
    conv1_w: []const f32,
    conv1_b: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    enc_pos: ?dt.TensorView,
    enc_layers: []const Layer,
    enc_ln_w: []const f32,
    enc_ln_b: []const f32,
    dec_pos: ?dt.TensorView,
    dec_layers: []const Layer,
    dec_ln_w: []const f32,
    dec_ln_b: []const f32,
    embed: dt.TensorView,
    lm_head: ?dt.TensorView,

    pub fn encoderFF(self: WhisperModel) usize {
        return if (self.cfg.d_ff != 0) self.cfg.d_ff else @as(usize, self.cfg.d_model) * 4;
    }
    pub fn decoderFF(self: WhisperModel) usize {
        return if (self.cfg.decoder_d_ff != 0) self.cfg.decoder_d_ff else self.encoderFF();
    }
};

fn name(alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, fmt, args) catch return error.OutOfMemory;
}

fn loadAttn(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8) LoadError!Attn {
    return .{
        .q_w = try common.loadView(table, try name(alloc, "{s}q_proj.weight", .{prefix})),
        .k_w = try common.loadView(table, try name(alloc, "{s}k_proj.weight", .{prefix})),
        .v_w = try common.loadView(table, try name(alloc, "{s}v_proj.weight", .{prefix})),
        .o_w = try common.loadView(table, try name(alloc, "{s}out_proj.weight", .{prefix})),
        .q_b = try common.loadF32Opt(table, alloc, try name(alloc, "{s}q_proj.bias", .{prefix})),
        .k_b = try common.loadF32Opt(table, alloc, try name(alloc, "{s}k_proj.bias", .{prefix})),
        .v_b = try common.loadF32Opt(table, alloc, try name(alloc, "{s}v_proj.bias", .{prefix})),
        .o_b = try common.loadF32Opt(table, alloc, try name(alloc, "{s}out_proj.bias", .{prefix})),
    };
}

fn loadLayer(alloc: std.mem.Allocator, table: st.TensorTable, base: []const u8, decoder: bool) LoadError!Layer {
    var l = Layer{
        .self_attn = try loadAttn(alloc, table, try name(alloc, "{s}self_attn.", .{base})),
        .ln1_w = try common.loadF32(table, alloc, try name(alloc, "{s}self_attn_layer_norm.weight", .{base})),
        .ln1_b = try common.loadF32(table, alloc, try name(alloc, "{s}self_attn_layer_norm.bias", .{base})),
        .ln2_w = try common.loadF32(table, alloc, try name(alloc, "{s}final_layer_norm.weight", .{base})),
        .ln2_b = try common.loadF32(table, alloc, try name(alloc, "{s}final_layer_norm.bias", .{base})),
        .fc1_w = try common.loadView(table, try name(alloc, "{s}fc1.weight", .{base})),
        .fc1_b = try common.loadF32(table, alloc, try name(alloc, "{s}fc1.bias", .{base})),
        .fc2_w = try common.loadView(table, try name(alloc, "{s}fc2.weight", .{base})),
        .fc2_b = try common.loadF32(table, alloc, try name(alloc, "{s}fc2.bias", .{base})),
    };
    if (decoder) {
        l.cross_attn = try loadAttn(alloc, table, try name(alloc, "{s}encoder_attn.", .{base}));
        l.ln_cross_w = try common.loadF32(table, alloc, try name(alloc, "{s}encoder_attn_layer_norm.weight", .{base}));
        l.ln_cross_b = try common.loadF32(table, alloc, try name(alloc, "{s}encoder_attn_layer_norm.bias", .{base}));
    }
    return l;
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!WhisperModel {
    {
        const c1 = try common.loadF32(table, alloc, "model.encoder.conv1.weight");
        if (c1.len != @as(usize, cfg.d_model) * cfg.n_mels * 3) return error.DimensionMismatch;
        const c2 = try common.loadF32(table, alloc, "model.encoder.conv2.weight");
        if (c2.len != @as(usize, cfg.d_model) * cfg.d_model * 3) return error.DimensionMismatch;
        const emb = try common.loadView(table, "model.decoder.embed_tokens.weight");
        if (emb.dim(0) != cfg.vocab_size or emb.dim(1) != cfg.d_model) return error.DimensionMismatch;
    }
    const enc_layers = try alloc.alloc(Layer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| {
        enc_layers[i] = try loadLayer(alloc, table, try name(alloc, "model.encoder.layers.{d}.", .{i}), false);
    }
    const dec_layers = try alloc.alloc(Layer, cfg.decoder_layers);
    for (0..cfg.decoder_layers) |i| {
        dec_layers[i] = try loadLayer(alloc, table, try name(alloc, "model.decoder.layers.{d}.", .{i}), true);
    }
    return .{
        .cfg = cfg,
        .conv1_w = try common.loadF32(table, alloc, "model.encoder.conv1.weight"),
        .conv1_b = try common.loadF32(table, alloc, "model.encoder.conv1.bias"),
        .conv2_w = try common.loadF32(table, alloc, "model.encoder.conv2.weight"),
        .conv2_b = try common.loadF32(table, alloc, "model.encoder.conv2.bias"),
        .enc_pos = table.get("model.encoder.embed_positions.weight"),
        .enc_layers = enc_layers,
        .enc_ln_w = try common.loadF32(table, alloc, "model.encoder.layer_norm.weight"),
        .enc_ln_b = try common.loadF32(table, alloc, "model.encoder.layer_norm.bias"),
        .dec_pos = table.get("model.decoder.embed_positions.weight"),
        .dec_layers = dec_layers,
        .dec_ln_w = try common.loadF32(table, alloc, "model.decoder.layer_norm.weight"),
        .dec_ln_b = try common.loadF32(table, alloc, "model.decoder.layer_norm.bias"),
        .embed = try common.loadView(table, "model.decoder.embed_tokens.weight"),
        .lm_head = table.get("lm_head.weight"),
    };
}

fn sinusoid(dst: []f32, pos: usize, d: usize) void {
    for (0..d) |j| {
        const i: usize = j / 2;
        const freq = std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(d)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        dst[j] = if (j % 2 == 0) @floatCast(@sin(ang)) else @floatCast(@cos(ang));
    }
}

const EncOut = struct { data: []const f32, len: usize };

fn dumpStats(tag: []const u8, x: []const f32) void {
    if (x.len == 0) return;
    var sum: f32 = 0;
    var mx: f32 = 0;
    for (x) |v| {
        sum += v;
        mx = @max(mx, @abs(v));
    }
    common.dbgPrint("[dump] {s} n={d} mean={d:.6} absmax={d:.6} first4={d:.4},{d:.4},{d:.4},{d:.4}\n", .{ tag, x.len, sum / @as(f32, @floatFromInt(x.len)), mx, x[0], x[@min(1, x.len - 1)], x[@min(2, x.len - 1)], x[@min(3, x.len - 1)] });
}

fn f32Bytes(x: []const f32) []const u8 {
    return std.mem.sliceAsBytes(x);
}

fn validAttnWeight(w: dt.TensorView, rows: usize, cols: usize, want: dt.DType) bool {
    const esz: usize = switch (want) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return false,
    };
    return w.dtype == want and w.ndim >= 2 and w.dim(0) == rows and w.dim(1) == cols and w.bytes.len == rows * cols * esz;
}

/// Graph weight kind: 0 = f32, 1 = bf16, 2 = f16 (all weights in a graph
/// call must share one kind).
fn graphWeightKind(w: dt.TensorView) ?struct { kind: u32, want: dt.DType } {
    return switch (w.dtype) {
        .f32 => .{ .kind = 0, .want = .f32 },
        .bf16 => .{ .kind = 1, .want = .bf16 },
        .f16 => .{ .kind = 2, .want = .f16 },
        else => null,
    };
}

fn tryMetalEncoder(self: *const WhisperModel, alloc: std.mem.Allocator, x: []f32, frames: usize, d: usize, ff: usize) bool {
    if (!metal.supported or self.enc_layers.len == 0) { metal.logFallback("whisper.encoder", "unsupported"); return false; }
    const heads: usize = self.cfg.encoder_heads;
    if (heads == 0 or d % heads != 0) { metal.logFallback("whisper.encoder", "shape"); return false; }
    const wk = graphWeightKind(self.enc_layers[0].self_attn.q_w) orelse {
        metal.logFallback("whisper.encoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.WhisperGraphLayer, self.enc_layers.len) catch return false;
    for (self.enc_layers, 0..) |*layer, i| {
        const a = layer.self_attn;
        if (!validAttnWeight(a.q_w, d, d, wk.want) or !validAttnWeight(a.k_w, d, d, wk.want) or !validAttnWeight(a.v_w, d, d, wk.want) or !validAttnWeight(a.o_w, d, d, wk.want)) { metal.logFallback("whisper.encoder", "attn-weight"); return false; }
        if (!validAttnWeight(layer.fc1_w, ff, d, wk.want) or !validAttnWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("whisper.encoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32Bytes(layer.ln1_w),
            .ln1_b = f32Bytes(layer.ln1_b),
            .q_w = a.q_w.bytes,
            .q_b = if (a.q_b) |v| f32Bytes(v) else &.{},
            .k_w = a.k_w.bytes,
            .k_b = if (a.k_b) |v| f32Bytes(v) else &.{},
            .v_w = a.v_w.bytes,
            .v_b = if (a.v_b) |v| f32Bytes(v) else &.{},
            .o_w = a.o_w.bytes,
            .o_b = if (a.o_b) |v| f32Bytes(v) else &.{},
            .ln2_w = f32Bytes(layer.ln2_w),
            .ln2_b = f32Bytes(layer.ln2_b),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32Bytes(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32Bytes(layer.fc2_b),
        };
    }
    const ok_enc = metal.whisperEncoderGraph(alloc, x, glayers, f32Bytes(self.enc_ln_w), f32Bytes(self.enc_ln_b), frames, d, heads, ff, wk.kind);
    if (!ok_enc) metal.logFallback("whisper.encoder", "graph-failed");
    return ok_enc;
}

fn encode(self: *const WhisperModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32, debug_dump: bool) LoadError!EncOut {
    const d: usize = self.cfg.d_model;
    const t_in = mel.frames;
    const in_ch = try alloc.alloc(f32, @as(usize, self.cfg.n_mels) * t_in);
    for (0..t_in) |t| {
        for (0..self.cfg.n_mels) |m| in_ch[m * t_in + t] = mel.data[t * mel.n_mels + m];
    }
    const c1 = try alloc.alloc(f32, d * t_in);
    try dispatch.conv1dGEMM(alloc, c1, in_ch, self.conv1_w, self.cfg.n_mels, d, t_in, 3, 1, 1, self.conv1_b, t_in, threads);
    dispatch.geluInPlace(c1);
    const t2 = (t_in + 2 - 3) / 2 + 1;
    const c2 = try alloc.alloc(f32, d * t2);
    try dispatch.conv1dGEMM(alloc, c2, c1, self.conv2_w, d, d, t_in, 3, 2, 1, self.conv2_b, t2, threads);
    dispatch.geluInPlace(c2);
    var x = try alloc.alloc(f32, t2 * d);
    for (0..t2) |t| {
        for (0..d) |j| x[t * d + j] = c2[j * t2 + t];
    }
    if (self.enc_pos) |pos_w| {
        for (0..t2) |t| {
            if (t >= pos_w.dim(0)) break;
            for (0..d) |j| x[t * d + j] += pos_w.valueAtF32(t * pos_w.dim(1) + j);
        }
    } else {
        const tmp = try alloc.alloc(f32, d);
        for (0..t2) |t| {
            sinusoid(tmp, t, d);
            dispatch.addInPlace(x[t * d ..][0..d], tmp);
        }
    }

    const hbuf = try alloc.alloc(f32, t2 * d);
    const qbuf = try alloc.alloc(f32, t2 * d);
    const kbuf = try alloc.alloc(f32, t2 * d);
    const vbuf = try alloc.alloc(f32, t2 * d);
    const abuf = try alloc.alloc(f32, t2 * d);
    const tmp_all = try alloc.alloc(f32, t2 * d);
    const qpack = try alloc.alloc(f32, t2 * d);
    const kpack = try alloc.alloc(f32, t2 * d);
    const vpack = try alloc.alloc(f32, t2 * d);
    const scores_h = try alloc.alloc(f32, t2 * t2);
    const out_h = try alloc.alloc(f32, t2 * (d / @max(self.cfg.encoder_heads, 1)));
    const vt = try alloc.alloc(f32, t2 * (d / @max(self.cfg.encoder_heads, 1)));
    const ff = self.encoderFF();
    const fbuf = try alloc.alloc(f32, t2 * ff);
    if (debug_dump) dumpStats("enc.conv+pos", x);
    const metal_encoder_done = tryMetalEncoder(self, alloc, x, t2, d, ff);
    for (self.enc_layers, 0..) |*layer, li| {
        if (metal_encoder_done) break;
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, 1e-5, d, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.q_w, layer.self_attn.q_b, qbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.k_w, layer.self_attn.k_b, kbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.v_w, layer.self_attn.v_b, vbuf, threads);
        {
            const dh2: usize = d / self.cfg.encoder_heads;
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh2)));
            for (0..self.cfg.encoder_heads) |h| {
                for (0..t2) |t| {
                    for (0..dh2) |j| {
                        qpack[(h * t2 + t) * dh2 + j] = qbuf[t * d + h * dh2 + j] * scale;
                        kpack[(h * t2 + t) * dh2 + j] = kbuf[t * d + h * dh2 + j];
                        vpack[(h * t2 + t) * dh2 + j] = vbuf[t * d + h * dh2 + j];
                    }
                }
                const kh = kpack[h * t2 * dh2 ..][0 .. t2 * dh2];
                const kview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(kh), .dtype = .f32, .shape = .{ t2, dh2, 0, 0 }, .ndim = 2 };
                dispatch.matMulParDynamic(qpack[h * t2 * dh2 ..][0 .. t2 * dh2], dh2, t2, kview, null, scores_h, threads);
                dispatch.softmaxRowsPar(scores_h, t2, threads);
                for (0..t2) |t| {
                    for (0..dh2) |j| vt[j * t2 + t] = vpack[(h * t2 + t) * dh2 + j];
                }
                const vview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vt), .dtype = .f32, .shape = .{ dh2, t2, 0, 0 }, .ndim = 2 };
                dispatch.matMulParDynamic(scores_h, t2, dh2, vview, null, out_h, threads);
                for (0..t2) |t| {
                    for (0..dh2) |j| abuf[t * d + h * dh2 + j] = out_h[t * dh2 + j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.self_attn.o_w, layer.self_attn.o_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, layer.ln2_b, 1e-5, d, threads);
        dispatch.matMulPar(hbuf, d, ff, layer.fc1_w, layer.fc1_b, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d, layer.fc2_w, layer.fc2_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
        if (debug_dump) {
            var tag_buf: [32]u8 = undefined;
            const tag = std.fmt.bufPrint(&tag_buf, "enc.layer{d}", .{li}) catch "enc.layer?";
            dumpStats(tag, x);
        }
    }
    if (!metal_encoder_done) {
        const ln_out = try alloc.alloc(f32, t2 * d);
        dispatch.layerNormRows(ln_out, x, self.enc_ln_w, self.enc_ln_b, 1e-5, d, threads);
        @memcpy(x, ln_out);
    }
    if (debug_dump) dumpStats("enc.final", x);
    return .{ .data = x, .len = t2 };
}

const DecState = struct {
    self_k: []f32,
    self_v: []f32,
    cross_k: []f32,
    cross_v: []f32,
    gpu: ?metal.DecoderBuffers = null,
    pos: usize = 0,
    capture: ?*Capture = null,
};

/// Records cross-attention weights of the alignment heads for each decoder
/// step at or after `first_pos` (used for word timestamps).
const Capture = struct {
    heads: []const [2]u32,
    cols: usize,
    first_pos: usize = std.math.maxInt(usize),
    buf: std.ArrayList(f32) = .empty,

    fn record(self: *Capture, alloc: std.mem.Allocator, pos: usize, layer: usize, q: []const f32, ck: []const f32, enc_len: usize, d: usize, n_heads: usize, scores: []f32) void {
        if (pos < self.first_pos) return;
        const row = pos - self.first_pos;
        const need = (row + 1) * self.heads.len * self.cols;
        if (self.buf.items.len < need) self.buf.resize(alloc, need) catch return;
        const dh = d / n_heads;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        for (self.heads, 0..) |lh, hi| {
            if (lh[0] != layer or lh[1] >= n_heads) continue;
            const h: usize = lh[1];
            const sc = scores[0..enc_len];
            const qh = q[h * dh ..][0..dh];
            for (0..enc_len) |t| sc[t] = dispatch.dotF32(qh, ck[t * d + h * dh ..][0..dh]) * scale;
            dispatch.softmaxInPlace(sc);
            const n = @min(self.cols, enc_len);
            const dst = self.buf.items[(row * self.heads.len + hi) * self.cols ..][0..self.cols];
            @memcpy(dst[0..n], sc[0..n]);
            if (n < self.cols) @memset(dst[n..], 0);
        }
    }
};

/// Heads used when generation_config has no `alignment_heads`: all heads of
/// the last half of the decoder layers (openai/whisper default), capped at
/// 16 heads (taken from the last layers) to bound memory.
fn defaultAlignmentHeads(alloc: std.mem.Allocator, cfg: Cfg) LoadError![]const [2]u32 {
    var list: std.ArrayList([2]u32) = .empty;
    errdefer list.deinit(alloc);
    const first_layer = cfg.decoder_layers / 2;
    var l: u32 = cfg.decoder_layers;
    while (l > first_layer and list.items.len < 16) {
        l -= 1;
        var h: u32 = 0;
        while (h < cfg.decoder_heads and list.items.len < 16) : (h += 1) {
            list.append(alloc, .{ l, h }) catch return error.OutOfMemory;
        }
    }
    return list.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// Decoded tokens plus the cross-attention of the alignment heads laid out as
/// [heads][rows][cols]. rows = text tokens + 1 (row r predicts token r; the
/// last row predicts EOT); cols = valid encoder frames (20 ms each).
pub const Aligned = struct {
    ids: []const u32,
    att: []f32,
    heads: usize,
    rows: usize,
    cols: usize,
};

fn tryMetalDecoderStep(self: *const WhisperModel, alloc: std.mem.Allocator, stt: *DecState, enc: EncOut, x: []const f32, kk: []f32, vv: []f32, logits: []f32) bool {
    if (!metal.supported or self.dec_layers.len == 0) { metal.logFallback("whisper.decoder", "unsupported"); return false; }
    const d: usize = self.cfg.d_model;
    const ff = self.decoderFF();
    const heads: usize = self.cfg.decoder_heads;
    const max_pos: usize = self.cfg.max_target_positions;
    if (heads == 0 or d % heads != 0 or x.len != d or kk.len != d or vv.len != d) { metal.logFallback("whisper.decoder", "shape"); return false; }
    const wk = graphWeightKind(self.dec_layers[0].self_attn.q_w) orelse {
        metal.logFallback("whisper.decoder", "weight-dtype");
        return false;
    };
    const glayers = alloc.alloc(metal.WhisperDecoderGraphLayer, self.dec_layers.len) catch return false;
    for (self.dec_layers, 0..) |*layer, i| {
        const a = layer.self_attn;
        const ca = layer.cross_attn orelse { metal.logFallback("whisper.decoder", "no-cross-attn"); return false; };
        if (!validAttnWeight(a.q_w, d, d, wk.want) or !validAttnWeight(a.k_w, d, d, wk.want) or !validAttnWeight(a.v_w, d, d, wk.want) or !validAttnWeight(a.o_w, d, d, wk.want)) { metal.logFallback("whisper.decoder", "attn-weight"); return false; }
        if (!validAttnWeight(ca.q_w, d, d, wk.want) or !validAttnWeight(ca.o_w, d, d, wk.want)) { metal.logFallback("whisper.decoder", "cross-weight"); return false; }
        if (!validAttnWeight(layer.fc1_w, ff, d, wk.want) or !validAttnWeight(layer.fc2_w, d, ff, wk.want)) { metal.logFallback("whisper.decoder", "ffn-weight"); return false; }
        glayers[i] = .{
            .ln1_w = f32Bytes(layer.ln1_w),
            .ln1_b = f32Bytes(layer.ln1_b),
            .q_w = a.q_w.bytes,
            .q_b = if (a.q_b) |v| f32Bytes(v) else &.{},
            .k_w = a.k_w.bytes,
            .k_b = if (a.k_b) |v| f32Bytes(v) else &.{},
            .v_w = a.v_w.bytes,
            .v_b = if (a.v_b) |v| f32Bytes(v) else &.{},
            .o_w = a.o_w.bytes,
            .o_b = if (a.o_b) |v| f32Bytes(v) else &.{},
            .ln_cross_w = f32Bytes(layer.ln_cross_w),
            .ln_cross_b = f32Bytes(layer.ln_cross_b),
            .cross_q_w = ca.q_w.bytes,
            .cross_q_b = if (ca.q_b) |v| f32Bytes(v) else &.{},
            .cross_o_w = ca.o_w.bytes,
            .cross_o_b = if (ca.o_b) |v| f32Bytes(v) else &.{},
            .ln2_w = f32Bytes(layer.ln2_w),
            .ln2_b = f32Bytes(layer.ln2_b),
            .fc1_w = layer.fc1_w.bytes,
            .fc1_b = f32Bytes(layer.fc1_b),
            .fc2_w = layer.fc2_w.bytes,
            .fc2_b = f32Bytes(layer.fc2_b),
        };
    }
    const head = self.lm_head orelse self.embed;
    if (!validAttnWeight(head, logits.len, d, wk.want)) { metal.logFallback("whisper.decoder", "head-weight"); return false; }
    const ok_dec = metal.whisperDecoderStepGraph(
        alloc,
        x,
        glayers,
        f32Bytes(self.dec_ln_w),
        f32Bytes(self.dec_ln_b),
        head.bytes,
        stt.gpu orelse return false,
        stt.self_k,
        stt.self_v,
        enc.len,
        max_pos,
        stt.pos,
        d,
        heads,
        ff,
        kk,
        vv,
        logits,
        wk.kind,
    );
    if (!ok_dec) metal.logFallback("whisper.decoder", "graph-failed");
    return ok_dec;
}

fn decStep(
    self: *const WhisperModel,
    alloc: std.mem.Allocator,
    stt: *DecState,
    enc: EncOut,
    token: u32,
    logits: []f32,
    threads: u32,
) LoadError!void {
    const d: usize = self.cfg.d_model;
    const pos = stt.pos;
    if (pos >= self.cfg.max_target_positions) return error.DimensionMismatch;
    const x = try alloc.alloc(f32, d);
    dispatch.copyRow(x, self.embed, token);
    if (self.dec_pos) |pw| {
        if (pos < pw.dim(0)) {
            for (0..d) |j| x[j] += pw.valueAtF32(pos * pw.dim(1) + j);
        }
    } else {
        const tmp = try alloc.alloc(f32, d);
        sinusoid(tmp, pos, d);
        dispatch.addInPlace(x, tmp);
    }
    const h = try alloc.alloc(f32, d);
    const q = try alloc.alloc(f32, d);
    const kk = try alloc.alloc(f32, d);
    const vv = try alloc.alloc(f32, d);
    const att = try alloc.alloc(f32, d);
    const tmp = try alloc.alloc(f32, d);
    const scores = try alloc.alloc(f32, @max(@as(usize, self.cfg.max_target_positions), enc.len));
    const ff = self.decoderFF();
    const fbuf = try alloc.alloc(f32, ff);
    const layer_d = d;
    _ = layer_d;
    const metal_decoder_done = stt.capture == null and tryMetalDecoderStep(self, alloc, stt, enc, x, kk, vv, logits);
    for (self.dec_layers, 0..) |*layer, li| {
        if (metal_decoder_done) break;
        dispatch.layerNorm(h, x, layer.ln1_w, layer.ln1_b, 1e-5);
        common.linearCached(layer.self_attn.q_w, layer.self_attn.q_b, h, q, threads);
        common.linearCached(layer.self_attn.k_w, layer.self_attn.k_b, h, kk, threads);
        common.linearCached(layer.self_attn.v_w, layer.self_attn.v_b, h, vv, threads);
        @memcpy(stt.self_k[(li * self.cfg.max_target_positions + pos) * d ..][0..d], kk);
        @memcpy(stt.self_v[(li * self.cfg.max_target_positions + pos) * d ..][0..d], vv);
        const tk = pos + 1;
        const sk = stt.self_k[li * self.cfg.max_target_positions * d ..][0 .. tk * d];
        const sv = stt.self_v[li * self.cfg.max_target_positions * d ..][0 .. tk * d];
        common.attention(att, q, sk, sv, 1, tk, d, self.cfg.decoder_heads, true, pos, scores);
        common.linearCached(layer.self_attn.o_w, layer.self_attn.o_b, att, tmp, threads);
        dispatch.addInPlace(x, tmp);
        if (layer.cross_attn) |*ca| {
            dispatch.layerNorm(h, x, layer.ln_cross_w, layer.ln_cross_b, 1e-5);
            common.linearCached(ca.q_w, ca.q_b, h, q, threads);
            const ck = stt.cross_k[li * enc.len * d ..][0 .. enc.len * d];
            const cv = stt.cross_v[li * enc.len * d ..][0 .. enc.len * d];
            common.attention(att, q, ck, cv, 1, enc.len, d, self.cfg.decoder_heads, false, 0, scores);
            if (stt.capture) |cap| cap.record(alloc, pos, li, q, ck, enc.len, d, self.cfg.decoder_heads, scores);
            common.linearCached(ca.o_w, ca.o_b, att, tmp, threads);
            dispatch.addInPlace(x, tmp);
        }
        dispatch.layerNorm(h, x, layer.ln2_w, layer.ln2_b, 1e-5);
        common.linearCached(layer.fc1_w, layer.fc1_b, h, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        common.linearCached(layer.fc2_w, layer.fc2_b, fbuf, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    if (!metal_decoder_done) {
        dispatch.layerNorm(x, x, self.dec_ln_w, self.dec_ln_b, 1e-5);
        const head = self.lm_head orelse self.embed;
        dispatch.matVec(head, x, null, logits, threads);
    }
    stt.pos = pos + 1;
}

fn promptToken(tok: *tokenizer_mod.Tokenizer, configured: ?u32, fallback_name: []const u8) LoadError!u32 {
    if (configured) |id| return id;
    return tok.findSpecial(fallback_name);
}

pub fn buildPrompt(tok: *tokenizer_mod.Tokenizer, lang: []const u8, cfg: Cfg) LoadError![]const u32 {
    var lang_id: ?u32 = null;
    if (!std.mem.eql(u8, lang, "auto") and lang.len > 0) {
        var buf: [64]u8 = undefined;
        const name_str = std.fmt.bufPrint(&buf, "<|{s}|>", .{lang}) catch return error.MissingSpecialToken;
        // HF raises for a language tag the checkpoint does not support;
        // silently dropping the tag would change the decoder prompt instead.
        lang_id = try tok.findSpecial(name_str);
    }
    return buildPromptWithLang(tok, lang_id, cfg);
}

fn buildPromptWithLang(tok: *tokenizer_mod.Tokenizer, lang_id: ?u32, cfg: Cfg) LoadError![]const u32 {
    const alloc = tok.alloc;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    try ids.append(alloc, try promptToken(tok, cfg.decoder_start_token_id, "<|startoftranscript|>"));
    if (lang_id) |lid| try ids.append(alloc, lid);
    try ids.append(alloc, try promptToken(tok, cfg.task_token_id, "<|transcribe|>"));
    if (!cfg.return_timestamps) {
        if (cfg.no_timestamps_token_id orelse tok.findSpecialOpt("<|notimestamps|>")) |nt| try ids.append(alloc, nt);
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

fn isLanguageTokenName(tok_name: []const u8) bool {
    // Whisper uses two-letter tags for most languages but three-letter
    // tags for a few (notably <|yue|> and <|haw|>). Control/task tokens
    // are longer, so they are naturally excluded.
    if (tok_name.len < 6 or tok_name.len > 7) return false;
    if (tok_name[0] != '<' or tok_name[1] != '|' or tok_name[tok_name.len - 2] != '|' or tok_name[tok_name.len - 1] != '>') return false;
    for (tok_name[2 .. tok_name.len - 2]) |c| {
        if (!std.ascii.isAlphabetic(c) or !std.ascii.isLower(c)) return false;
    }
    return true;
}

fn detectLanguage(tok: *tokenizer_mod.Tokenizer, logits: []const f32) ?u32 {
    var best: ?u32 = null;
    var best_v: f32 = -std.math.inf(f32);
    var it = tok.specials.iterator();
    while (it.next()) |e| {
        const tok_name = e.key_ptr.*;
        if (!isLanguageTokenName(tok_name)) continue;
        const id = e.value_ptr.*;
        if (id >= logits.len) continue;
        if (logits[id] > best_v) {
            best_v = logits[id];
            best = id;
        }
    }
    return best;
}

pub fn transcribe(
    self: *const WhisperModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    tok: *tokenizer_mod.Tokenizer,
    lang: []const u8,
    params: common.DecodeParams,
) LoadError![]const u32 {
    return transcribeImpl(self, alloc, mel, tok, lang, params, null);
}

/// Like `transcribe`, but also captures the alignment heads' cross-attention.
/// `valid_frames` is the number of real (unpadded) mel frames of this chunk.
pub fn transcribeAligned(
    self: *const WhisperModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    valid_frames: usize,
    tok: *tokenizer_mod.Tokenizer,
    lang: []const u8,
    params: common.DecodeParams,
) LoadError!Aligned {
    var heads: []const [2]u32 = if (self.cfg.alignment_heads.len > 0) self.cfg.alignment_heads else try defaultAlignmentHeads(alloc, self.cfg);
    // Ignore heads that do not exist in this decoder (a stale or foreign
    // generation_config); unrecorded rows would otherwise stay uninitialised.
    var valid: std.ArrayList([2]u32) = .empty;
    for (heads) |h| {
        if (h[0] < self.cfg.decoder_layers and h[1] < self.cfg.decoder_heads) valid.append(alloc, h) catch return error.OutOfMemory;
    }
    heads = valid.items;
    const cols = @max(@as(usize, 1), @min(valid_frames / 2, mel.frames / 2));
    var cap = Capture{ .heads = heads, .cols = cols };
    const ids = try transcribeImpl(self, alloc, mel, tok, lang, params, &cap);
    const rows = if (heads.len == 0 or cap.buf.items.len == 0) 0 else cap.buf.items.len / (heads.len * cols);
    const att = try alloc.alloc(f32, heads.len * rows * cols);
    for (0..heads.len) |h| {
        for (0..rows) |r| {
            @memcpy(att[(h * rows + r) * cols ..][0..cols], cap.buf.items[(r * heads.len + h) * cols ..][0..cols]);
        }
    }
    cap.buf.deinit(alloc);
    return .{ .ids = ids, .att = att, .heads = heads.len, .rows = rows, .cols = cols };
}

fn transcribeImpl(
    self: *const WhisperModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    tok: *tokenizer_mod.Tokenizer,
    lang: []const u8,
    params: common.DecodeParams,
    capture: ?*Capture,
) LoadError![]const u32 {
    const enc = try encode(self, alloc, mel, params.threads, params.debug_dump);
    const d: usize = self.cfg.d_model;
    const max_pos: usize = self.cfg.max_target_positions;
    var stt = DecState{
        .self_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * d),
        .self_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * d),
        .cross_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * d),
        .cross_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * d),
    };
    stt.capture = capture;
    stt.gpu = if (capture != null) null else metal.createDecoderBuffers(alloc, stt.cross_k.len * 4, stt.self_k.len * 4);
    defer if (stt.gpu) |bufs| metal.releaseDecoderBuffers(bufs);
    for (self.dec_layers, 0..) |*layer, li| {
        const ca = layer.cross_attn orelse continue;
        const ck_slice = stt.cross_k[li * enc.len * d ..][0 .. enc.len * d];
        const cv_slice = stt.cross_v[li * enc.len * d ..][0 .. enc.len * d];
        dispatch.matMulPar(enc.data, d, d, ca.k_w, ca.k_b, ck_slice, params.threads);
        dispatch.matMulPar(enc.data, d, d, ca.v_w, ca.v_b, cv_slice, params.threads);
    }
    if (stt.gpu) |bufs| {
        if (!metal.writeDecoderBuffer(bufs.cross_k, std.mem.sliceAsBytes(stt.cross_k)) or !metal.writeDecoderBuffer(bufs.cross_v, std.mem.sliceAsBytes(stt.cross_v))) stt.gpu = null;
    }
    const vocab: usize = self.cfg.vocab_size;
    const logits = try alloc.alloc(f32, vocab);
    var prompt: []const u32 = undefined;
    if (std.mem.eql(u8, lang, "auto") or lang.len == 0) {
        if (self.cfg.default_language_token_id) |fixed_lang| {
            // Monolingual language-pack checkpoints bake their language
            // into generation_config; HF does not run detection for them.
            prompt = try buildPromptWithLang(tok, fixed_lang, self.cfg);
        } else {
            const start_id = try promptToken(tok, self.cfg.decoder_start_token_id, "<|startoftranscript|>");
            try decStep(self, alloc, &stt, enc, start_id, logits, params.threads);
            const detected = detectLanguage(tok, logits);
            if (params.debug_dump) common.dbgPrint("[dump] detected lang id={?d}\n", .{detected});
            stt.pos = 0;
            prompt = try buildPromptWithLang(tok, detected, self.cfg);
        }
    } else {
        prompt = try buildPrompt(tok, lang, self.cfg);
    }
    if (capture) |c| c.first_pos = prompt.len - 1;
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, prompt);
    const nowNs = struct {
        fn f(io: std.Io) i128 {
            return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
        }
    }.f;
    var t_prev: i128 = 0;
    if (params.debug_dump and params.io != null) t_prev = nowNs(params.io.?);
    for (prompt) |pid| try decStep(self, alloc, &stt, enc, pid, logits, params.threads);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] prefill {d:.2}ms\n", .{@as(f64, @floatFromInt(tn - t_prev)) / 1e6});
        t_prev = tn;
    }
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    const max_new = common.generationNewTokenCap(params, prompt.len);
    var step: usize = 0;
    while (step < max_new) : (step += 1) {
        if (stt.pos >= max_pos) break;
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (params.debug_dump and step < 10) {
            var top_ids: [5]u32 = .{ 0, 0, 0, 0, 0 };
            var top_vals: [5]f32 = .{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
            for (logits, 0..) |lv, i| {
                if (lv > top_vals[4]) {
                    top_ids[4] = @intCast(i);
                    top_vals[4] = lv;
                    var j: usize = 4;
                    while (j > 0 and top_vals[j] > top_vals[j - 1]) : (j -= 1) {
                        std.mem.swap(f32, &top_vals[j], &top_vals[j - 1]);
                        std.mem.swap(u32, &top_ids[j], &top_ids[j - 1]);
                    }
                }
            }
            common.dbgPrint("[dump] step={d} next={d} top5={d}:{d:.3} {d}:{d:.3} {d}:{d:.3} {d}:{d:.3} {d}:{d:.3}\n", .{ step, next, top_ids[0], top_vals[0], top_ids[1], top_vals[1], top_ids[2], top_vals[2], top_ids[3], top_vals[3], top_ids[4], top_vals[4] });
        }
        if (common.isEos(params.eos_ids, next)) break;
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        if (common.isDegenerateLoop(history.items)) break;
        try decStep(self, alloc, &stt, enc, next, logits, params.threads);
        if (params.debug_dump and params.io != null and step < 6) {
            const tn = nowNs(params.io.?);
            common.dbgPrint("[timing] step{d} {d:.2}ms\n", .{ step, @as(f64, @floatFromInt(tn - t_prev)) / 1e6 });
            t_prev = tn;
        }
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

fn testCfg() Cfg {
    return .{
        .d_model = 1280,
        .encoder_layers = 32,
        .decoder_layers = 32,
        .encoder_heads = 20,
        .decoder_heads = 20,
        .n_mels = 128,
        .vocab_size = 53474,
    };
}

fn testTokenizer(alloc: std.mem.Allocator) !tokenizer_mod.Tokenizer {
    return tokenizer_mod.loadTokenizerJson(alloc,
        \\{"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[
        \\{"content":"<|en|>","id":50259,"special":true},
        \\{"content":"<|yue|>","id":50358,"special":true},
        \\{"content":"<|startoftranscript|>","id":50258,"special":true},
        \\{"content":"<|transcribe|>","id":50360,"special":true},
        \\{"content":"<|notimestamps|>","id":50364,"special":true}
        \\]}
    );
}

test "whisper prompt uses exact generation ids" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try testTokenizer(alloc);
    var cfg = testCfg();
    cfg.decoder_start_token_id = 51866;
    cfg.task_token_id = 51968;
    cfg.no_timestamps_token_id = 51972;
    const ids = try buildPromptWithLang(&tok, 51885, cfg);
    try std.testing.expectEqualSlices(u32,&.{ 51866, 51885, 51968, 51972 },ids);
    cfg.return_timestamps = true;
    const ts_ids = try buildPromptWithLang(&tok, 51885, cfg);
    try std.testing.expectEqualSlices(u32,&.{ 51866, 51885, 51968 },ts_ids);
}

test "whisper language detection accepts three letter tags" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var tok = try testTokenizer(alloc);
    const logits = try alloc.alloc(f32,50365);
    @memset(logits,-100);
    logits[50259]=1;
    logits[50358]=2;
    try std.testing.expectEqual(@as(?u32,50358),detectLanguage(&tok,logits));
    try std.testing.expect(isLanguageTokenName("<|fi|>"));
    try std.testing.expect(isLanguageTokenName("<|haw|>"));
    try std.testing.expect(!isLanguageTokenName("<|transcribe|>"));
}
