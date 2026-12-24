//! Incremental encoder session for the Moonshine Streaming variant.
//!
//! Reuses `moonshine.MoonshineModel` weights; only the encoder runs
//! incrementally (causal conv state in small rings, sliding-window attention
//! in per-layer ring buffers). Decoding re-runs `moonshine.decodeEnc` over the
//! accumulated encoder rows, so the decoder is identical to the offline path.
//!
//! Layout notes: the streaming variant in moonshine.zig has one model width
//! `d_model` for encoder and decoder and no GQA. Layouts it cannot describe
//! (other encoder/decoder widths) never load as a streaming MoonshineModel, so
//! `supported` is false for them and the C API reports unsupported format.
const std = @import("std");
const dt = @import("../loader/dtype.zig");
const dispatch = @import("../kernels/dispatch.zig");
const moonshine = @import("moonshine.zig");

const LoadError = dt.LoadError;
const Model = moonshine.MoonshineModel;

pub fn supported(m: *const Model) bool {
    const c = m.cfg;
    return c.streaming and c.frame_len != 0 and c.d_model != 0 and c.encoder_heads != 0 and
        m.s_conv1_w.len == 2 * @as(usize, c.d_model) * c.d_model * 5 and
        m.s_conv2_w.len == @as(usize, c.d_model) * 2 * c.d_model * 5 and
        m.pos_emb.len != 0 and m.enc_layers.len == c.encoder_layers;
}

const Layer = struct {
    left: usize,
    right: usize,
    cap: usize,
    input_count: usize = 0,
    output_count: usize = 0,
    x: []f32, // [cap][d] layer inputs (residual)
    qkv: []f32, // [cap][3d]
    h: []f32,
    att: []f32,
    tmp: []f32,
    fbuf: []f32,
    outrow: []f32,
    scores: []f32,
};

pub const Session = struct {
    model: *const Model,
    alloc: std.mem.Allocator,
    threads: usize,
    layers: []Layer,
    sample_buf: []f32,
    sample_len: usize = 0,
    frame_index: usize = 0,
    conv1_count: usize = 0,
    ring1: []f32, // 5 x d (embedder outputs)
    ring2: []f32, // 5 x 2d (conv1 outputs)
    frame: []f32,
    emb: []f32,
    win1: []f32,
    win2: []f32,
    c1: []f32,
    c2: []f32,
    ln_row: []f32,
    /// Encoder rows (post final norm + pos_emb), [memory_len][d_model].
    rows: std.ArrayList(f32) = .empty,
    memory_len: usize = 0,
    finalized: bool = false,

    /// Encoder output so far, in the form `moonshine.decodeEnc` takes.
    pub fn encOut(self: *const Session) moonshine.EncOut {
        return .{ .data = self.rows.items, .len = self.memory_len };
    }
};

/// All session buffers come from `alloc` (callers pass an arena they reset
/// per segment).
pub fn create(model: *const Model, alloc: std.mem.Allocator, threads: usize) LoadError!*Session {
    if (!supported(model)) return error.UnsupportedFormat;
    const cfg = model.cfg;
    const d: usize = cfg.d_model;
    const ff: usize = cfg.intermediate;
    const fl: usize = cfg.frame_len;
    const nl: usize = cfg.encoder_layers;
    const oom = error.OutOfMemory;
    const layers = alloc.alloc(Layer, nl) catch return oom;
    var prev_right: usize = 0;
    for (0..nl) |li| {
        const left = @as(usize, cfg.enc_window_left[li]) -| 1;
        const right = @as(usize, cfg.enc_window_right[li]) -| 1;
        // At finalize a layer may hand its last `right` rows to the next one
        // before that one computes anything, so the ring must also hold the
        // previous layers' pending rows.
        const cap = left + right + 1 + prev_right;
        prev_right += right;
        layers[li] = .{
            .left = left,
            .right = right,
            .cap = cap,
            .x = alloc.alloc(f32, cap * d) catch return oom,
            .qkv = alloc.alloc(f32, cap * 3 * d) catch return oom,
            .h = alloc.alloc(f32, d) catch return oom,
            .att = alloc.alloc(f32, d) catch return oom,
            .tmp = alloc.alloc(f32, d) catch return oom,
            .fbuf = alloc.alloc(f32, ff) catch return oom,
            .outrow = alloc.alloc(f32, d) catch return oom,
            .scores = alloc.alloc(f32, cap) catch return oom,
        };
    }
    const s = alloc.create(Session) catch return oom;
    s.* = .{
        .model = model,
        .alloc = alloc,
        .threads = threads,
        .layers = layers,
        .sample_buf = alloc.alloc(f32, fl) catch return oom,
        .ring1 = alloc.alloc(f32, 5 * d) catch return oom,
        .ring2 = alloc.alloc(f32, 5 * 2 * d) catch return oom,
        .frame = alloc.alloc(f32, fl) catch return oom,
        .emb = alloc.alloc(f32, d) catch return oom,
        .win1 = alloc.alloc(f32, 5 * d) catch return oom,
        .win2 = alloc.alloc(f32, 5 * 2 * d) catch return oom,
        .c1 = alloc.alloc(f32, 2 * d) catch return oom,
        .c2 = alloc.alloc(f32, d) catch return oom,
        .ln_row = alloc.alloc(f32, d) catch return oom,
    };
    return s;
}

fn weightView(w: []const f32, rows: usize, cols: usize) dt.TensorView {
    return .{ .bytes = std.mem.sliceAsBytes(w), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
}

fn layerAppend(s: *Session, li: usize, row: []const f32) void {
    const m = s.model;
    const d: usize = m.cfg.d_model;
    const l = &s.layers[li];
    const slot = l.input_count % l.cap;
    @memcpy(l.x[slot * d ..][0..d], row);
    dispatch.layerNorm(l.h, row, m.enc_layers[li].ln1_w, null, @floatCast(m.cfg.enc_eps));
    dispatch.matVec(m.enc_layers[li].self_attn.qkv_w, l.h, null, l.qkv[slot * 3 * d ..][0 .. 3 * d], s.threads);
    l.input_count += 1;
}

/// Compute the next output row of layer `li` if its window is available (or
/// `final`, when the window is clipped at the last input row).
fn layerCompute(s: *Session, li: usize, final: bool) bool {
    const m = s.model;
    const cfg = m.cfg;
    const d: usize = cfg.d_model;
    const dh = m.enc_head_dim;
    const H: usize = cfg.encoder_heads;
    const l = &s.layers[li];
    const layer = &m.enc_layers[li];
    const qpos = l.output_count;
    if (qpos >= l.input_count) return false;
    var end = qpos + l.right;
    if (!final and end >= l.input_count) return false;
    end = @min(end, l.input_count - 1);
    const start = qpos -| l.left;
    const nk = end - start + 1;
    const qslot = qpos % l.cap;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    @memset(l.att, 0);
    for (0..H) |h| {
        const boff = h * dh;
        const qseg = l.qkv[qslot * 3 * d + boff ..][0..dh];
        const sc = l.scores[0..nk];
        for (0..nk) |ki| {
            const ks = (start + ki) % l.cap;
            sc[ki] = dispatch.dotF32(qseg, l.qkv[ks * 3 * d + d + boff ..][0..dh]) * scale;
        }
        dispatch.softmaxInPlace(sc);
        const oseg = l.att[boff..][0..dh];
        for (0..nk) |ki| {
            const ks = (start + ki) % l.cap;
            const vseg = l.qkv[ks * 3 * d + 2 * d + boff ..][0..dh];
            const wgt = sc[ki];
            for (0..dh) |j| oseg[j] += wgt * vseg[j];
        }
    }
    dispatch.matVec(layer.self_attn.o_w, l.att, null, l.tmp, s.threads);
    const xr = l.x[qslot * d ..][0..d];
    for (0..d) |j| l.outrow[j] = xr[j] + l.tmp[j];
    dispatch.layerNorm(l.h, l.outrow, layer.ln2_w, null, @floatCast(cfg.enc_eps));
    dispatch.matVec(layer.fc1_w, l.h, layer.fc1_b, l.fbuf, s.threads);
    dispatch.geluInPlace(l.fbuf);
    dispatch.matVec(layer.fc2_w, l.fbuf, layer.fc2_b, l.tmp, s.threads);
    for (0..d) |j| l.outrow[j] += l.tmp[j];
    l.output_count += 1;
    return true;
}

fn emitRow(s: *Session, pos: usize, row: []const f32) LoadError!void {
    const m = s.model;
    const d: usize = m.cfg.d_model;
    if ((pos + 1) * d > m.pos_emb.len) return error.DimensionMismatch;
    dispatch.layerNorm(s.ln_row, row, m.enc_ln_w, null, @floatCast(m.cfg.enc_eps));
    for (0..d) |j| s.ln_row[j] += m.pos_emb[pos * d + j];
    s.rows.appendSlice(s.alloc, s.ln_row) catch return error.OutOfMemory;
    s.memory_len += 1;
}

/// Run layer `li` as far as its window allows, pushing rows downstream. With
/// `final`, downstream layers are drained by the caller in order.
fn drain(s: *Session, li: usize, final: bool) LoadError!void {
    while (layerCompute(s, li, final)) {
        const l = &s.layers[li];
        if (li + 1 == s.layers.len) {
            try emitRow(s, l.output_count - 1, l.outrow);
        } else {
            layerAppend(s, li + 1, l.outrow);
            if (!final) try drain(s, li + 1, false);
        }
    }
}

fn processFrame(s: *Session, input: []const f32, valid: bool) LoadError!void {
    const m = s.model;
    const d: usize = m.cfg.d_model;
    const fl: usize = m.cfg.frame_len;
    // Same f32 arithmetic as `encodeStreaming`'s frame CMVN + asinh.
    var mean: f32 = 0;
    for (input) |v| mean += v;
    mean /= @floatFromInt(fl);
    var ss: f32 = 0;
    for (s.frame, input) |*o, v| {
        o.* = v - mean;
        ss += o.* * o.*;
    }
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(fl)) + 1e-6);
    const comp_k: f32 = @exp(m.s_log_k);
    for (s.frame) |*v| v.* = std.math.asinh(comp_k * (v.* * inv));
    dispatch.matVec(m.s_lin_w, s.frame, null, s.emb, 1);
    dispatch.siluInPlace(s.emb);
    if (!valid) @memset(s.emb, 0);

    const fi = s.frame_index;
    s.frame_index += 1;
    @memcpy(s.ring1[(fi % 5) * d ..][0..d], s.emb);
    if (fi % 2 != 0) return;
    // conv1 (k=5, stride 2, causal left pad 4): output fi/2 sees frames fi-4..fi.
    for (0..5) |ki| {
        const src = @as(i64, @intCast(fi)) - 4 + @as(i64, @intCast(ki));
        for (0..d) |ic| s.win1[ic * 5 + ki] = if (src >= 0) s.ring1[(@as(usize, @intCast(src)) % 5) * d + ic] else 0;
    }
    dispatch.matVec(weightView(m.s_conv1_w, 2 * d, 5 * d), s.win1, m.s_conv1_b, s.c1, s.threads);
    dispatch.siluInPlace(s.c1);
    const ci = s.conv1_count;
    s.conv1_count += 1;
    @memcpy(s.ring2[(ci % 5) * 2 * d ..][0 .. 2 * d], s.c1);
    if (ci % 2 != 0) return;
    for (0..5) |ki| {
        const src = @as(i64, @intCast(ci)) - 4 + @as(i64, @intCast(ki));
        for (0..2 * d) |ic| s.win2[ic * 5 + ki] = if (src >= 0) s.ring2[(@as(usize, @intCast(src)) % 5) * 2 * d + ic] else 0;
    }
    dispatch.matVec(weightView(m.s_conv2_w, d, 5 * 2 * d), s.win2, m.s_conv2_b, s.c2, s.threads);
    layerAppend(s, 0, s.c2);
    try drain(s, 0, false);
}

pub fn feed(s: *Session, samples: []const f32) LoadError!void {
    if (s.finalized) return error.InvalidConfig;
    const fl: usize = s.model.cfg.frame_len;
    var off: usize = 0;
    while (off < samples.len) {
        const n = @min(fl - s.sample_len, samples.len - off);
        @memcpy(s.sample_buf[s.sample_len..][0..n], samples[off..][0..n]);
        s.sample_len += n;
        off += n;
        if (s.sample_len == fl) {
            try processFrame(s, s.sample_buf, true);
            s.sample_len = 0;
        }
    }
}

/// Flush the trailing partial frame (zero padded, embedding masked like the
/// offline path) and drain every layer with clipped windows.
pub fn finalize(s: *Session) LoadError!void {
    if (s.finalized) return;
    if (s.sample_len != 0) {
        @memset(s.sample_buf[s.sample_len..], 0);
        try processFrame(s, s.sample_buf, false);
        s.sample_len = 0;
    }
    for (0..s.layers.len) |li| try drain(s, li, true);
    s.finalized = true;
}
