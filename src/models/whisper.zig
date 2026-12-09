//! Whisper 前向（配置驱动，tiny/base/large-v3/large-v3-turbo 同一路径）。
//! 与 HF transformers 参考实现的对齐点见 docs/DESIGN.md §6。
const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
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
    // encoder
    self_attn: Attn,
    ln1_w: []const f32,
    ln1_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: []const f32,
    fc2_w: dt.TensorView,
    fc2_b: []const f32,
    // decoder 追加
    cross_attn: ?Attn = null,
    ln_cross_w: []const f32 = &.{},
    ln_cross_b: []const f32 = &.{},
};

pub const WhisperModel = struct {
    cfg: Cfg,
    // conv（已展开 f32）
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
    embed: dt.TensorView, // [vocab][d]
    lm_head: ?dt.TensorView,

    pub fn dFF(self: WhisperModel) usize {
        return if (self.cfg.d_ff != 0) self.cfg.d_ff else @as(usize, self.cfg.d_model) * 4;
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
    // 形状与 config 一致性校验：畸形（但 safetensors 结构合法）权重不得让前向越界。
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

fn encode(self: *const WhisperModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32, debug_dump: bool) LoadError!EncOut {
    const d: usize = self.cfg.d_model;
    const t_in = mel.frames;
    // mel [T][n_mels] → [n_mels][T]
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
    // [d][T] → [T][d]
    var x = try alloc.alloc(f32, t2 * d);
    for (0..t2) |t| {
        for (0..d) |j| x[t * d + j] = c2[j * t2 + t];
    }
    // 位置编码：有权重用之（HF 为可学习嵌入），否则正弦回退
    if (self.enc_pos) |pos_w| {
        if (pos_w.dtype == .q8_0 or pos_w.dtype == .q4_0 or pos_w.dtype == .q4_k) return error.UnsupportedDtype;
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

    const dh = d / self.cfg.encoder_heads;
    _ = dh;
    const scores = try alloc.alloc(f32, t2);
    _ = scores;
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
    const ff = self.dFF();
    const fbuf = try alloc.alloc(f32, t2 * ff);
    if (debug_dump) dumpStats("enc.conv+pos", x);
    for (self.enc_layers, 0..) |*layer, li| {
        // self-attn（Pre-LN），投影批处理为整体 matmul
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, 1e-5, d, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.q_w, layer.self_attn.q_b, qbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.k_w, layer.self_attn.k_b, kbuf, threads);
        dispatch.matMulPar(hbuf, d, d, layer.self_attn.v_w, layer.self_attn.v_b, vbuf, threads);
        // 注意力经逐头 GEMM：scores = Qh·Kh^T（Q 预缩放），out = scores·Vh^T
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
                const kh = kpack[h * t2 * dh2 ..][0..t2 * dh2];
                const kview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(kh), .dtype = .f32, .shape = .{ t2, dh2, 0, 0 }, .ndim = 2 };
                dispatch.matMulPar(qpack[h * t2 * dh2 ..][0..t2 * dh2], dh2, t2, kview, null, scores_h, threads);
                dispatch.softmaxRowsPar(scores_h, t2, threads);
                // V 转置为 [dh][t2] 供 GEMM（out = scores · V^T）
                for (0..t2) |t| {
                    for (0..dh2) |j| vt[j * t2 + t] = vpack[(h * t2 + t) * dh2 + j];
                }
                const vview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(vt), .dtype = .f32, .shape = .{ dh2, t2, 0, 0 }, .ndim = 2 };
                dispatch.matMulPar(scores_h, t2, dh2, vview, null, out_h, threads);
                for (0..t2) |t| {
                    for (0..dh2) |j| abuf[t * d + h * dh2 + j] = out_h[t * dh2 + j];
                }
            }
        }
        dispatch.matMulPar(abuf, d, d, layer.self_attn.o_w, layer.self_attn.o_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
        // MLP（Pre-LN：final_layer_norm 在 MLP 前，HF 命名）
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
    {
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
    pos: usize = 0,
};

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
    const ff = self.dFF();
    const fbuf = try alloc.alloc(f32, ff);
    const layer_d = d;
    _ = layer_d;
    for (self.dec_layers, 0..) |*layer, li| {
        // --- self attn ---
        dispatch.layerNorm(h, x, layer.ln1_w, layer.ln1_b, 1e-5);
        common.linearCached(layer.self_attn.q_w, layer.self_attn.q_b, h, q, threads);
        common.linearCached(layer.self_attn.k_w, layer.self_attn.k_b, h, kk, threads);
        common.linearCached(layer.self_attn.v_w, layer.self_attn.v_b, h, vv, threads);
        @memcpy(stt.self_k[(li * self.cfg.max_target_positions + pos) * d ..][0..d], kk);
        @memcpy(stt.self_v[(li * self.cfg.max_target_positions + pos) * d ..][0..d], vv);
        const tk = pos + 1;
        const sk = stt.self_k[li * self.cfg.max_target_positions * d ..][0..tk * d];
        const sv = stt.self_v[li * self.cfg.max_target_positions * d ..][0..tk * d];
        // 单 query 多头：tq=1
        common.attention(att, q, sk, sv, 1, tk, d, self.cfg.decoder_heads, true, pos, scores);
        common.linearCached(layer.self_attn.o_w, layer.self_attn.o_b, att, tmp, threads);
        dispatch.addInPlace(x, tmp);
        // --- cross attn ---
        if (layer.cross_attn) |*ca| {
            dispatch.layerNorm(h, x, layer.ln_cross_w, layer.ln_cross_b, 1e-5);
            common.linearCached(ca.q_w, ca.q_b, h, q, threads);
            const ck = stt.cross_k[li * enc.len * d ..][0..enc.len * d];
            const cv = stt.cross_v[li * enc.len * d ..][0..enc.len * d];
            common.attention(att, q, ck, cv, 1, enc.len, d, self.cfg.decoder_heads, false, 0, scores);
            common.linearCached(ca.o_w, ca.o_b, att, tmp, threads);
            dispatch.addInPlace(x, tmp);
        }
        // --- mlp ---
        dispatch.layerNorm(h, x, layer.ln2_w, layer.ln2_b, 1e-5);
        common.linearCached(layer.fc1_w, layer.fc1_b, h, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        common.linearCached(layer.fc2_w, layer.fc2_b, fbuf, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.layerNorm(x, x, self.dec_ln_w, self.dec_ln_b, 1e-5);
    const head = self.lm_head orelse self.embed;
    dispatch.matVec(head, x, null, logits, threads);
    stt.pos = pos + 1;
}

/// 构造 prompt（特殊 token 全部按名查表）。lang_id_override 用于 auto 检测结果。
pub fn buildPrompt(tok: *tokenizer_mod.Tokenizer, lang: []const u8) LoadError![]const u32 {
    var lang_id: ?u32 = null;
    if (!std.mem.eql(u8, lang, "auto") and lang.len > 0) {
        var buf: [64]u8 = undefined;
        const name_str = std.fmt.bufPrint(&buf, "<|{s}|>", .{lang}) catch return error.MissingSpecialToken;
        lang_id = tok.findSpecialOpt(name_str);
    }
    return buildPromptWithLang(tok, lang_id);
}

fn buildPromptWithLang(tok: *tokenizer_mod.Tokenizer, lang_id: ?u32) LoadError![]const u32 {
    const alloc = tok.alloc;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    try ids.append(alloc, try tok.findSpecial("<|startoftranscript|>"));
    if (lang_id) |lid| try ids.append(alloc, lid);
    try ids.append(alloc, try tok.findSpecial("<|transcribe|>"));
    if (tok.findSpecialOpt("<|notimestamps|>")) |nt| try ids.append(alloc, nt);
    return ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// 从 sot 步的 logits 中选语言 token（形如 <|xx|> 的特殊 token 中 logit 最高者）。
fn detectLanguage(tok: *tokenizer_mod.Tokenizer, logits: []const f32) ?u32 {
    var best: ?u32 = null;
    var best_v: f32 = -std.math.inf(f32);
    var it = tok.specials.iterator();
    while (it.next()) |e| {
        const tok_name = e.key_ptr.*;
        if (tok_name.len != 6) continue;
        if (tok_name[0] != '<' or tok_name[1] != '|' or tok_name[4] != '|' or tok_name[5] != '>') continue;
        if (!std.ascii.isAlphabetic(tok_name[2]) or !std.ascii.isAlphabetic(tok_name[3])) continue;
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
    const enc = try encode(self, alloc, mel, params.threads, params.debug_dump);
    const d: usize = self.cfg.d_model;
    const max_pos: usize = self.cfg.max_target_positions;
    var stt = DecState{
        .self_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * d),
        .self_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * d),
        .cross_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * d),
        .cross_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * d),
    };
    // 预计算 cross KV：K/V 直接由 encoder 输出投影（encoder_attn_layer_norm 只作用于 decoder 状态的 Q 路径）。
    for (self.dec_layers, 0..) |*layer, li| {
        const ca = layer.cross_attn orelse continue;
        const ck_slice = stt.cross_k[li * enc.len * d ..][0..enc.len * d];
        const cv_slice = stt.cross_v[li * enc.len * d ..][0..enc.len * d];
        dispatch.matMulPar(enc.data, d, d, ca.k_w, ca.k_b, ck_slice, params.threads);
        dispatch.matMulPar(enc.data, d, d, ca.v_w, ca.v_b, cv_slice, params.threads);
    }
    const vocab: usize = self.cfg.vocab_size;
    const logits = try alloc.alloc(f32, vocab);
    var prompt: []const u32 = undefined;
    if (std.mem.eql(u8, lang, "auto") or lang.len == 0) {
        // 自检测：仅 sot 步进，取语言 token 最高 logit，再重置状态正式解码
        // （与 HF forced_decoder_ids 的位置约定一致）。
        try decStep(self, alloc, &stt, enc, try tok.findSpecial("<|startoftranscript|>"), logits, params.threads);
        const detected = detectLanguage(tok, logits);
        if (params.debug_dump) common.dbgPrint("[dump] detected lang id={?d}\n", .{detected});
        stt.pos = 0;
        prompt = try buildPromptWithLang(tok, detected);
    } else {
        prompt = try buildPrompt(tok, lang);
    }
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
    // prefill prompt（最后一次前向的 logits 已对应下一 token）
    for (prompt) |pid| try decStep(self, alloc, &stt, enc, pid, logits, params.threads);
    if (params.debug_dump and params.io != null) {
        const tn = nowNs(params.io.?);
        common.dbgPrint("[timing] prefill {d:.2}ms\n", .{@as(f64, @floatFromInt(tn - t_prev)) / 1e6});
        t_prev = tn;
    }
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    var step: u32 = 0;
    while (step < params.max_new_tokens) : (step += 1) {
        if (stt.pos >= max_pos) break;
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (params.debug_dump and step < 10) {
            // top-5（抑制后）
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
        // EOS 也可能仅靠 50257（endoftext）表达：由 engine 传入 generation_config 的 eos 集合决定。
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        try decStep(self, alloc, &stt, enc, next, logits, params.threads);
        if (params.debug_dump and params.io != null and step < 6) {
            const tn = nowNs(params.io.?);
            common.dbgPrint("[timing] step{d} {d:.2}ms\n", .{ step, @as(f64, @floatFromInt(tn - t_prev)) / 1e6 });
            t_prev = tn;
        }
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}
