const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.SenseCfg;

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
fn reqF32Prefixed(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError![]const f32 {
    const name = try fmtAlloc(alloc, "{s}{s}", .{ prefix, field });
    return reqF32(table, alloc, name);
}
fn reqViewPrefixed(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8, field: []const u8) LoadError!dt.TensorView {
    const name = try fmtAlloc(alloc, "{s}{s}", .{ prefix, field });
    return reqView(table, name);
}

const SanmLayer = struct {
    norm1_w: []const f32,
    norm1_b: []const f32,
    qkv_w: dt.TensorView,
    qkv_b: []const f32,
    out_w: dt.TensorView,
    out_b: []const f32,
    fsmn_w: []const f32,
    norm2_w: []const f32,
    norm2_b: []const f32,
    ff1_w: dt.TensorView,
    ff1_b: []const f32,
    ff2_w: dt.TensorView,
    ff2_b: []const f32,
};

pub const SenseVoiceModel = struct {
    cfg: Cfg,
    embed: dt.TensorView,
    first_layer: SanmLayer,
    layers: []const SanmLayer,
    after_norm_w: []const f32,
    after_norm_b: []const f32,
    tp_layers: []const SanmLayer,
    tp_norm_w: []const f32,
    tp_norm_b: []const f32,
    ctc_w: dt.TensorView,
    ctc_b: []const f32,
};

fn loadFsmn(table: st.TensorTable, alloc: std.mem.Allocator, prefix: []const u8) LoadError![]const f32 {
    const name = try fmtAlloc(alloc, "{s}self_attn.fsmn_block.weight", .{prefix});
    const v = try reqView(table, name);
    const flat = try v.materializeF32(alloc);
    if (v.ndim == 3) return flat; // PyTorch/Safetensors layout [D,1,K]
    if (v.ndim == 2) {
        // External GGUF (llama.cpp export) layout [K,D]: transpose to [D,K].
        const kk = v.dim(0);
        const dd = v.dim(1);
        if (flat.len != kk * dd) return error.DimensionMismatch;
        const out = try alloc.alloc(f32, flat.len);
        for (0..kk) |k| {
            for (0..dd) |d| out[d * kk + k] = flat[k * dd + d];
        }
        return out;
    }
    return error.DimensionMismatch;
}

fn loadSanmLayer(alloc: std.mem.Allocator, table: st.TensorTable, prefix: []const u8) LoadError!SanmLayer {
    return .{
        .norm1_w = try reqF32Prefixed(table, alloc, prefix, "norm1.weight"),
        .norm1_b = try reqF32Prefixed(table, alloc, prefix, "norm1.bias"),
        .qkv_w = try reqViewPrefixed(table, alloc, prefix, "self_attn.linear_q_k_v.weight"),
        .qkv_b = try reqF32Prefixed(table, alloc, prefix, "self_attn.linear_q_k_v.bias"),
        .out_w = try reqViewPrefixed(table, alloc, prefix, "self_attn.linear_out.weight"),
        .out_b = try reqF32Prefixed(table, alloc, prefix, "self_attn.linear_out.bias"),
        .fsmn_w = try loadFsmn(table, alloc, prefix),
        .norm2_w = try reqF32Prefixed(table, alloc, prefix, "norm2.weight"),
        .norm2_b = try reqF32Prefixed(table, alloc, prefix, "norm2.bias"),
        .ff1_w = try reqViewPrefixed(table, alloc, prefix, "feed_forward.w_1.weight"),
        .ff1_b = try reqF32Prefixed(table, alloc, prefix, "feed_forward.w_1.bias"),
        .ff2_w = try reqViewPrefixed(table, alloc, prefix, "feed_forward.w_2.weight"),
        .ff2_b = try reqF32Prefixed(table, alloc, prefix, "feed_forward.w_2.bias"),
    };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!SenseVoiceModel {
    if (cfg.num_blocks == 0) return error.InvalidConfig;
    const first = try loadSanmLayer(alloc, table, "encoder.encoders0.0.");
    const layers = try alloc.alloc(SanmLayer, cfg.num_blocks - 1);
    for (0..cfg.num_blocks - 1) |i| {
        const p = try fmtAlloc(alloc, "encoder.encoders.{d}.", .{i});
        layers[i] = try loadSanmLayer(alloc, table, p);
    }
    const tp = try alloc.alloc(SanmLayer, cfg.tp_blocks);
    for (0..cfg.tp_blocks) |i| {
        const p = try fmtAlloc(alloc, "encoder.tp_encoders.{d}.", .{i});
        tp[i] = try loadSanmLayer(alloc, table, p);
    }
    const embed = try reqView(table, "embed.weight");
    if (embed.ndim != 2 or embed.dim(1) != cfg.input_size) return error.DimensionMismatch;
    const ctc_w = try reqView(table, "ctc.ctc_lo.weight");
    if (ctc_w.ndim != 2 or ctc_w.dim(1) != cfg.output_size) return error.DimensionMismatch;
    return .{
        .cfg = cfg,
        .embed = embed,
        .first_layer = first,
        .layers = layers,
        .after_norm_w = try reqF32(table, alloc, "encoder.after_norm.weight"),
        .after_norm_b = try reqF32(table, alloc, "encoder.after_norm.bias"),
        .tp_layers = tp,
        .tp_norm_w = try reqF32(table, alloc, "encoder.tp_norm.weight"),
        .tp_norm_b = try reqF32(table, alloc, "encoder.tp_norm.bias"),
        .ctc_w = ctc_w,
        .ctc_b = try reqF32(table, alloc, "ctc.ctc_lo.bias"),
    };
}

/// Encoder-only view of a SenseVoice checkpoint (no query embeddings, no CTC
/// head). Used by models that embed `SenseVoiceEncoderSmall` under a
/// different prefix (e.g. Fun-ASR-Nano's `audio_encoder.`), where the encoder
/// is fed raw LFR-speech frames with no prepended query tokens.
pub const EncoderModel = struct {
    cfg: Cfg,
    first_layer: SanmLayer,
    layers: []const SanmLayer,
    after_norm_w: []const f32,
    after_norm_b: []const f32,
    tp_layers: []const SanmLayer,
    tp_norm_w: []const f32,
    tp_norm_b: []const f32,
};

/// Load an encoder-only model from tensors named `{prefix}encoders0.0.…`,
/// `{prefix}encoders.{i}.…`, `{prefix}tp_encoders.{i}.…`,
/// `{prefix}after_norm.…` and `{prefix}tp_norm.…`. `prefix` should end with
/// a dot (e.g. `"audio_encoder."` or `"encoder."`); a leading checkpoint
/// prefix such as `state_dict.` is tolerated via suffix lookup.
pub fn loadEncoder(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg, prefix: []const u8) LoadError!EncoderModel {
    if (cfg.num_blocks == 0) return error.InvalidConfig;
    const first_prefix = try fmtAlloc(alloc, "{s}encoders0.0.", .{prefix});
    const first = try loadSanmLayer(alloc, table, first_prefix);
    const layers = try alloc.alloc(SanmLayer, cfg.num_blocks - 1);
    for (0..cfg.num_blocks - 1) |i| {
        const p = try fmtAlloc(alloc, "{s}encoders.{d}.", .{ prefix, i });
        layers[i] = try loadSanmLayer(alloc, table, p);
    }
    const tp = try alloc.alloc(SanmLayer, cfg.tp_blocks);
    for (0..cfg.tp_blocks) |i| {
        const p = try fmtAlloc(alloc, "{s}tp_encoders.{d}.", .{ prefix, i });
        tp[i] = try loadSanmLayer(alloc, table, p);
    }
    return .{
        .cfg = cfg,
        .first_layer = first,
        .layers = layers,
        .after_norm_w = try reqF32Prefixed(table, alloc, prefix, "after_norm.weight"),
        .after_norm_b = try reqF32Prefixed(table, alloc, prefix, "after_norm.bias"),
        .tp_layers = tp,
        .tp_norm_w = try reqF32Prefixed(table, alloc, prefix, "tp_norm.weight"),
        .tp_norm_b = try reqF32Prefixed(table, alloc, prefix, "tp_norm.bias"),
    };
}

/// Run the SANM encoder on `mel` with no query tokens prepended: LFR
/// stacking, `sqrt(output_size)` scaling and sinusoidal positions (matching
/// `SenseVoiceEncoderSmall.forward`), the main blocks, `after_norm`, the
/// tp blocks and the final `tp_norm`. Returns `frames × output_size`, where
/// `frames` is the LFR frame count.
pub fn encode(self: *const EncoderModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32) LoadError!struct { data: []const f32, frames: usize } {
    const cfg = self.cfg;
    const lfr = try lfrFrames(alloc, mel, cfg.lfr_m, cfg.lfr_n);
    const in_dim: usize = cfg.input_size;
    if (lfr.frames * in_dim != lfr.data.len) return error.DimensionMismatch;
    var x = try alloc.alloc(f32, lfr.data.len);
    @memcpy(x, lfr.data);
    const scale: f32 = @floatCast(@sqrt(@as(f64, @floatFromInt(cfg.output_size))));
    for (x) |*v| v.* *= scale;
    addSinusoidal(x, lfr.frames, in_dim);
    x = try sanmLayer(cfg, alloc, &self.first_layer, x, lfr.frames, in_dim, threads);
    for (self.layers) |*layer| {
        x = try sanmLayer(cfg, alloc, layer, x, lfr.frames, cfg.output_size, threads);
    }
    const h = try alloc.alloc(f32, lfr.frames * cfg.output_size);
    dispatch.layerNormRows(h, x, self.after_norm_w, self.after_norm_b, 1e-5, cfg.output_size, threads);
    @memcpy(x, h);
    for (self.tp_layers) |*layer| {
        x = try sanmLayer(cfg, alloc, layer, x, lfr.frames, cfg.output_size, threads);
    }
    const out = try alloc.alloc(f32, lfr.frames * cfg.output_size);
    dispatch.layerNormRows(out, x, self.tp_norm_w, self.tp_norm_b, 1e-5, cfg.output_size, threads);
    return .{ .data = out, .frames = lfr.frames };
}

pub fn langQueryIndex(lang: []const u8) u32 {
    if (std.mem.eql(u8, lang, "zh")) return 3;
    if (std.mem.eql(u8, lang, "en")) return 4;
    if (std.mem.eql(u8, lang, "yue")) return 7;
    if (std.mem.eql(u8, lang, "ja")) return 11;
    if (std.mem.eql(u8, lang, "ko")) return 12;
    if (std.mem.eql(u8, lang, "nospeech")) return 13;
    return 0; // auto
}

/// FunASR LFR stacking: left-pad `(lfr_m-1)/2` copies of frame 0, right-pad
/// copies of the last frame; output frame i stacks lfr_m frames at stride lfr_n.
pub fn lfrFrames(alloc: std.mem.Allocator, mel: melmod.Mel, lfr_m: u32, lfr_n: u32) LoadError!struct { data: []const f32, frames: usize } {
    const m: usize = lfr_m;
    const n: usize = lfr_n;
    if (m == 0 or n == 0 or mel.frames == 0) return error.DimensionMismatch;
    const t_lfr = (mel.frames + n - 1) / n;
    const dim = mel.n_mels * m;
    const out = alloc.alloc(f32, t_lfr * dim) catch return error.OutOfMemory;
    const left_pad: i64 = @intCast((m - 1) / 2);
    for (0..t_lfr) |i| {
        for (0..m) |j| {
            const src_signed: i64 = @as(i64, @intCast(i * n + j)) - left_pad;
            const src: usize = blk: {
                if (src_signed < 0) break :blk 0;
                if (src_signed >= @as(i64, @intCast(mel.frames))) break :blk mel.frames - 1;
                break :blk @intCast(src_signed);
            };
            @memcpy(out[(i * m + j) * mel.n_mels ..][0..mel.n_mels], mel.data[src * mel.n_mels ..][0..mel.n_mels]);
        }
    }
    return .{ .data = out, .frames = t_lfr };
}

fn addSinusoidal(x: []f32, tokens: usize, depth: usize) void {
    const half = depth / 2;
    if (half < 2) return;
    const inc = @log(@as(f64, 10000.0)) / @as(f64, @floatFromInt(half - 1));
    for (0..tokens) |t| {
        const pos: f64 = @floatFromInt(t + 1);
        for (0..half) |i| {
            const freq = @exp(-@as(f64, @floatFromInt(i)) * inc);
            const ang = pos * freq;
            x[t * depth + i] += @floatCast(@sin(ang));
            if (depth % 2 == 0 or i + half < depth) x[t * depth + half + i] += @floatCast(@cos(ang));
        }
    }
}

fn sanmLayer(
    cfg_in: Cfg,
    alloc: std.mem.Allocator,
    layer: *const SanmLayer,
    x_in: []const f32,
    tokens: usize,
    in_dim: usize,
    threads: u32,
) LoadError![]f32 {
    const cfg = cfg_in;
    const out_dim: usize = cfg.output_size;
    const eps: f32 = 1e-5;
    const h = try alloc.alloc(f32, tokens * in_dim);
    dispatch.layerNormRows(h, x_in, layer.norm1_w, layer.norm1_b, eps, in_dim, threads);
    const qkv = try alloc.alloc(f32, tokens * 3 * out_dim);
    dispatch.matMulPar(h, in_dim, 3 * out_dim, layer.qkv_w, layer.qkv_b, qkv, threads);
    const qbuf = try alloc.alloc(f32, tokens * out_dim);
    const kbuf = try alloc.alloc(f32, tokens * out_dim);
    const vbuf = try alloc.alloc(f32, tokens * out_dim);
    for (0..tokens) |t| {
        @memcpy(qbuf[t * out_dim ..][0..out_dim], qkv[t * 3 * out_dim ..][0..out_dim]);
        @memcpy(kbuf[t * out_dim ..][0..out_dim], qkv[t * 3 * out_dim + out_dim ..][0..out_dim]);
        @memcpy(vbuf[t * out_dim ..][0..out_dim], qkv[t * 3 * out_dim + 2 * out_dim ..][0..out_dim]);
    }
    // FSMN memory branch over v (depthwise conv over time, kernel cfg.kernel_size).
    const vt = try alloc.alloc(f32, out_dim * tokens);
    for (0..tokens) |t| {
        for (0..out_dim) |c| vt[c * tokens + t] = vbuf[t * out_dim + c];
    }
    const fsmn_conv = try alloc.alloc(f32, out_dim * tokens);
    dispatch.depthwiseConv1d(fsmn_conv, vt, layer.fsmn_w, out_dim, tokens, cfg.kernel_size, 1, cfg.kernel_size / 2, null, tokens);
    const fsmn = try alloc.alloc(f32, tokens * out_dim);
    for (0..tokens) |t| {
        for (0..out_dim) |c| fsmn[t * out_dim + c] = fsmn_conv[c * tokens + t] + vbuf[t * out_dim + c];
    }
    const att = try alloc.alloc(f32, tokens * out_dim);
    const scores = try alloc.alloc(f32, tokens);
    common.attention(att, qbuf, kbuf, vbuf, tokens, tokens, out_dim, cfg.attention_heads, false, 0, scores);
    const attn_out = try alloc.alloc(f32, tokens * out_dim);
    dispatch.matMulPar(att, out_dim, out_dim, layer.out_w, layer.out_b, attn_out, threads);
    dispatch.addInPlace(attn_out, fsmn);
    const x = try alloc.alloc(f32, tokens * out_dim);
    if (in_dim == out_dim) {
        @memcpy(x, x_in);
        dispatch.addInPlace(x, attn_out);
    } else {
        @memcpy(x, attn_out);
    }
    const h2 = try alloc.alloc(f32, tokens * out_dim);
    dispatch.layerNormRows(h2, x, layer.norm2_w, layer.norm2_b, eps, out_dim, threads);
    const ff = try alloc.alloc(f32, tokens * cfg.linear_units);
    dispatch.matMulPar(h2, out_dim, cfg.linear_units, layer.ff1_w, layer.ff1_b, ff, threads);
    dispatch.reluInPlace(ff);
    const tmp = try alloc.alloc(f32, tokens * out_dim);
    dispatch.matMulPar(ff, cfg.linear_units, out_dim, layer.ff2_w, layer.ff2_b, tmp, threads);
    dispatch.addInPlace(x, tmp);
    return x;
}

pub fn transcribe(
    self: *const SenseVoiceModel,
    alloc: std.mem.Allocator,
    mel: melmod.Mel,
    lang: []const u8,
    threads: u32,
) LoadError![]const u32 {
    const cfg = self.cfg;
    const lfr = try lfrFrames(alloc, mel, cfg.lfr_m, cfg.lfr_n);
    const in_dim: usize = cfg.input_size;
    if (lfr.frames * in_dim != lfr.data.len) return error.DimensionMismatch;
    const queries = [_]u32{ langQueryIndex(lang), 1, 2, cfg.textnorm_query };
    const tokens = queries.len + lfr.frames;
    var x = try alloc.alloc(f32, tokens * in_dim);
    const embed_rows = self.embed.dim(0);
    for (queries, 0..) |qi, qi_idx| {
        const row: u32 = if (qi < embed_rows) qi else 0;
        dispatch.copyRow(x[qi_idx * in_dim ..][0..in_dim], self.embed, row);
    }
    @memcpy(x[queries.len * in_dim ..], lfr.data);
    const scale: f32 = @floatCast(@sqrt(@as(f64, @floatFromInt(cfg.output_size))));
    for (x) |*v| v.* *= scale;
    addSinusoidal(x, tokens, in_dim);
    x = try sanmLayer(cfg, alloc, &self.first_layer, x, tokens, in_dim, threads);
    for (self.layers) |*layer| {
        x = try sanmLayer(cfg, alloc, layer, x, tokens, cfg.output_size, threads);
    }
    const h = try alloc.alloc(f32, tokens * cfg.output_size);
    dispatch.layerNormRows(h, x, self.after_norm_w, self.after_norm_b, 1e-5, cfg.output_size, threads);
    @memcpy(x, h);
    for (self.tp_layers) |*layer| {
        x = try sanmLayer(cfg, alloc, layer, x, tokens, cfg.output_size, threads);
    }
    dispatch.layerNormRows(h, x, self.tp_norm_w, self.tp_norm_b, 1e-5, cfg.output_size, threads);
    const vocab: usize = self.ctc_w.dim(0);
    const logits = try alloc.alloc(f32, tokens * vocab);
    dispatch.matMulPar(h, cfg.output_size, vocab, self.ctc_w, self.ctc_b, logits, threads);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    var prev: u32 = cfg.blank_id;
    var have_prev = false;
    for (0..tokens) |t| {
        const row = logits[t * vocab ..][0..vocab];
        var best: u32 = 0;
        var best_v: f32 = row[0];
        for (row[1..], 1..) |v, vi| {
            if (v > best_v) {
                best_v = v;
                best = @intCast(vi);
            }
        }
        if (!have_prev or best != prev) {
            if (best != cfg.blank_id) try ids.append(alloc, best);
        }
        prev = best;
        have_prev = true;
    }
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

test "sensevoice lang query and lfr" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 0), langQueryIndex("auto"));
    try std.testing.expectEqual(@as(u32, 3), langQueryIndex("zh"));
    try std.testing.expectEqual(@as(u32, 4), langQueryIndex("en"));
    try std.testing.expectEqual(@as(u32, 7), langQueryIndex("yue"));
    try std.testing.expectEqual(@as(u32, 11), langQueryIndex("ja"));
    try std.testing.expectEqual(@as(u32, 12), langQueryIndex("ko"));
    // LFR: 6 frames of dim2, lfr 3/2 -> 3 frames stacking (0,0,1),(2,3,4),(5,5,5) with left pad 1.
    const mel_data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    const mel = melmod.Mel{ .data = mel_data[0..], .frames = 6, .n_mels = 2 };
    const out = try lfrFrames(a, mel, 3, 2);
    defer a.free(out.data);
    try std.testing.expectEqual(@as(usize, 3), out.frames);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0, 1, 0, 1, 2, 3 }, out.data[0..6]);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 2, 3, 4, 5, 6, 7 }, out.data[6..12]);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 6, 7, 8, 9, 10, 11 }, out.data[12..18]);
}
