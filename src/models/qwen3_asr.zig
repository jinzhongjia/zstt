//! Qwen3-ASR（0.6B/1.7B 同路径）：AuT 音频编码器 + Qwen3 LLM 解码器。
//! 三个易错点严格实现：逐 100 帧块 Conv2D(3×3,s2,p1,480,GELU)×3 → flatten 7680 → 无 bias conv_out；
//! 正弦位置编码每块从 0 重置；104-token 窗口注意力。LLM 侧 Q/K 逐头 RMSNorm 后 NeoX split-half RoPE。
//! 权重名后缀探测解析；缺失返回 MissingTensor（见 DESIGN §6 未验证标注）。
const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.QwenCfg;

fn reqSuffix(table: st.TensorTable, suffix: []const u8) LoadError!dt.TensorView {
    return table.getBySuffix(suffix) orelse return error.MissingTensor;
}
fn optSuffix(table: st.TensorTable, suffix: []const u8) ?dt.TensorView {
    return table.getBySuffix(suffix);
}
fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}
fn loadF32Suffix(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError![]f32 {
    const v = try reqSuffix(table, suffix);
    return v.materializeF32(alloc) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}
fn loadF32SuffixOpt(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError!?[]f32 {
    if (optSuffix(table, suffix)) |v| return try v.materializeF32(alloc);
    return null;
}

const AutLayer = struct {
    ln1_w: []const f32,
    ln1_b: []const f32,
    q_w: dt.TensorView,
    q_b: ?[]const f32,
    k_w: dt.TensorView,
    k_b: ?[]const f32,
    v_w: dt.TensorView,
    v_b: ?[]const f32,
    o_w: dt.TensorView,
    o_b: ?[]const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    fc1_w: dt.TensorView,
    fc1_b: ?[]const f32,
    fc2_w: dt.TensorView,
    fc2_b: ?[]const f32,
};

const LlmLayer = struct {
    input_ln_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    q_norm_w: []const f32,
    k_norm_w: []const f32,
    post_ln_w: []const f32,
    gate_w: dt.TensorView,
    up_w: dt.TensorView,
    down_w: dt.TensorView,
};

pub const QwenModel = struct {
    cfg: Cfg,
    // AuT conv（3 层，展开 f32 权重 + bias）
    conv_w: [3][]const f32,
    conv_b: [3][]const f32,
    conv_in_channels: [3]usize,
    conv_out_channels: [3]usize,
    conv_out_w: dt.TensorView, // 无 bias，[d_model][7680]
    enc_layers: []const AutLayer,
    ln_post_w: []const f32,
    ln_post_b: []const f32,
    proj1_w: dt.TensorView,
    proj1_b: ?[]const f32,
    proj2_w: dt.TensorView,
    proj2_b: ?[]const f32,
    llm_layers: []const LlmLayer,
    llm_final_w: []const f32,
    embed: dt.TensorView,
    lm_head: ?dt.TensorView,
};

fn tryConvNames(table: st.TensorTable, alloc: std.mem.Allocator, stage: usize) LoadError!struct { w: []const f32, b: []const f32 } {
    const cand_w = [_][]const u8{
        try fmtAlloc(alloc, ".conv2d{d}.weight", .{stage + 1}),
        try fmtAlloc(alloc, ".convs.{d}.weight", .{stage}),
        try fmtAlloc(alloc, ".conv.{d}.weight", .{stage}),
        try fmtAlloc(alloc, ".conv{d}.weight", .{stage + 1}),
    };
    const cand_b = [_][]const u8{
        try fmtAlloc(alloc, ".conv2d{d}.bias", .{stage + 1}),
        try fmtAlloc(alloc, ".convs.{d}.bias", .{stage}),
        try fmtAlloc(alloc, ".conv.{d}.bias", .{stage}),
        try fmtAlloc(alloc, ".conv{d}.bias", .{stage + 1}),
    };
    for (cand_w, 0..) |cw, idx| {
        if (optSuffix(table, cw)) |v| {
            const w = try v.materializeF32(alloc);
            const b = try loadF32SuffixOpt(table, alloc, cand_b[idx]);
            return .{ .w = w, .b = b orelse &.{} };
        }
    }
    return error.MissingTensor;
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!QwenModel {
    var conv_w: [3][]const f32 = .{ &.{}, &.{}, &.{} };
    var conv_b: [3][]const f32 = .{ &.{}, &.{}, &.{} };
    var conv_in: [3]usize = .{ 1, @intCast(cfg.conv_channels), @intCast(cfg.conv_channels) };
    var conv_out: [3]usize = .{ @intCast(cfg.conv_channels), @intCast(cfg.conv_channels), @intCast(cfg.conv_channels) };
    for (0..3) |s| {
        const cb = try tryConvNames(table, alloc, s);
        conv_w[s] = cb.w;
        conv_b[s] = cb.b;
        // 由权重形状回推通道（权重 [cout][cin][3][3]）
        if (optSuffix(table, try fmtAlloc(alloc, ".conv2d{d}.weight", .{s + 1}))) |v| {
            if (v.ndim == 4) {
                conv_out[s] = v.dim(0);
                conv_in[s] = v.dim(1);
            }
        }
    }
    const enc = try alloc.alloc(AutLayer, cfg.audio_layers);
    for (0..cfg.audio_layers) |i| {
        // 精确前缀优先（thinker.audio_tower.layers.*），避免与 LLM 层同后缀歧义。
        const exact = try fmtAlloc(alloc, "thinker.audio_tower.layers.{d}.", .{i});
        const sfx = try fmtAlloc(alloc, ".audio_tower.layers.{d}.", .{i});
        const alt = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const base = if (table.get(try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{exact})) != null) exact else if (optSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{sfx})) != null) sfx else alt;
        enc[i] = .{
            .ln1_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn_layer_norm.weight", .{base})),
            .ln1_b = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn_layer_norm.bias", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .q_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.q_proj.bias", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .k_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.k_proj.bias", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .v_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.v_proj.bias", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.out_proj.weight", .{base})),
            .o_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}self_attn.out_proj.bias", .{base})),
            .ln2_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}final_layer_norm.weight", .{base})),
            .ln2_b = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}final_layer_norm.bias", .{base})),
            .fc1_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}fc1.weight", .{base})),
            .fc1_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}fc1.bias", .{base})),
            .fc2_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}fc2.weight", .{base})),
            .fc2_b = try loadF32SuffixOpt(table, alloc, try fmtAlloc(alloc, "{s}fc2.bias", .{base})),
        };
    }
    const llm = try alloc.alloc(LlmLayer, cfg.text_layers);
    for (0..cfg.text_layers) |i| {
        const exact = try fmtAlloc(alloc, "thinker.model.layers.{d}.", .{i});
        const pfx1 = try fmtAlloc(alloc, ".model.layers.{d}.", .{i});
        const pfx2 = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const base = if (table.get(try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{exact})) != null) exact else if (optSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{pfx1})) != null) pfx1 else pfx2;
        llm[i] = .{
            .input_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}input_layernorm.weight", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.o_proj.weight", .{base})),
            .q_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.q_norm.weight", .{base})),
            .k_norm_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}self_attn.k_norm.weight", .{base})),
            .post_ln_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}post_attention_layernorm.weight", .{base})),
            .gate_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.gate_proj.weight", .{base})),
            .up_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.up_proj.weight", .{base})),
            .down_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.down_proj.weight", .{base})),
        };
    }
    return .{
        .cfg = cfg,
        .conv_w = conv_w,
        .conv_b = conv_b,
        .conv_in_channels = conv_in,
        .conv_out_channels = conv_out,
        .conv_out_w = try reqSuffix(table, "conv_out.weight"),
        .enc_layers = enc,
        .ln_post_w = try loadF32Suffix(table, alloc, "ln_post.weight"),
        .ln_post_b = try loadF32Suffix(table, alloc, "ln_post.bias"),
        .proj1_w = try reqSuffix(table, "proj1.weight"),
        .proj1_b = try loadF32SuffixOpt(table, alloc, "proj1.bias"),
        .proj2_w = try reqSuffix(table, "proj2.weight"),
        .proj2_b = try loadF32SuffixOpt(table, alloc, "proj2.bias"),
        .llm_layers = llm,
        .llm_final_w = blk: {
            if (table.get("thinker.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "language_model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            break :blk try loadF32Suffix(table, alloc, ".norm.weight");
        },
        .embed = try reqSuffix(table, "embed_tokens.weight"),
        .lm_head = optSuffix(table, "lm_head.weight"),
    };
}

fn sinusoidAdd(dst: []f32, d: usize, pos_in_chunk: usize) void {
    // HF SinusoidsPositionEmbedding：前半 sin、后半 cos，freq_j = 10000^(-j/(half-1))。
    const half = d / 2;
    for (0..half) |j| {
        const freq = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(@max(half - 1, 1))));
        const ang = @as(f64, @floatFromInt(pos_in_chunk)) * freq;
        dst[j] += @floatCast(@sin(ang));
        dst[j + half] += @floatCast(@cos(ang));
    }
}

/// AuT：逐块（chunk_frames=100）Conv2D → flatten → conv_out → 逐块正弦位置 → 窗口注意力编码器 → proj。
pub fn encodeAudio(self: *const QwenModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32) LoadError!struct { data: []const f32, len: usize } {
    const n_mels = mel.n_mels;
    const chunk: usize = self.cfg.chunk_frames;
    const d_audio: usize = self.cfg.audio_d_model;
    var all_tokens: std.ArrayList(f32) = .empty;
    errdefer all_tokens.deinit(alloc);
    var chunk_start: usize = 0;
    while (chunk_start < mel.frames) {
        const chunk_len = @min(chunk, mel.frames - chunk_start);
        // 输入 [1][n_mels][chunk_len]
        var cur = try alloc.alloc(f32, n_mels * chunk_len);
        for (0..chunk_len) |t| {
            for (0..n_mels) |m| cur[m * chunk_len + t] = mel.data[(chunk_start + t) * n_mels + m];
        }
        var cur_cin: usize = 1;
        var cur_h: usize = n_mels;
        var cur_w: usize = chunk_len;
        for (0..3) |stage| {
            const cout = self.conv_out_channels[stage];
            const h_out = (cur_h + 2 - 3) / 2 + 1;
            const w_out = (cur_w + 2 - 3) / 2 + 1;
            const nxt = try alloc.alloc(f32, cout * h_out * w_out);
            dispatch.conv2dS2P1(nxt, cur, self.conv_w[stage], cur_cin, cout, cur_h, cur_w, if (self.conv_b[stage].len > 0) self.conv_b[stage] else null);
            dispatch.geluInPlace(nxt);
            cur = nxt;
            cur_cin = cout;
            cur_h = h_out;
            cur_w = w_out;
        }
        // flatten [C][H][W] → per-token [W][C*H]，再 conv_out 投影到 d_audio
        const flat_dim = cur_cin * cur_h;
        const ntok = cur_w;
        for (0..ntok) |t| {
            const flat = try alloc.alloc(f32, flat_dim);
            for (0..cur_cin) |c| {
                for (0..cur_h) |hh| flat[c * cur_h + hh] = cur[(c * cur_h + hh) * cur_w + t];
            }
            const proj = try alloc.alloc(f32, d_audio);
            dispatch.matVec(self.conv_out_w, flat, null, proj, threads);
            // 逐块位置编码（从 0 重置）——易错点 2
            sinusoidAdd(proj, d_audio, t);
            try all_tokens.appendSlice(alloc, proj);
        }
        chunk_start += chunk;
    }
    const ntok_total = @divTrunc(all_tokens.items.len, d_audio);
    var x = try all_tokens.toOwnedSlice(alloc);
    // 窗口注意力 Transformer（window=104，窗口间不可见 —— 易错点 3）
    const heads: usize = if (self.cfg.audio_heads != 0) self.cfg.audio_heads else 1;
    const dh = d_audio / heads;
    _ = dh;
    const scores = try alloc.alloc(f32, ntok_total);
    const hbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const qbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const kbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const vbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const abuf = try alloc.alloc(f32, ntok_total * d_audio);
    const tmp = try alloc.alloc(f32, d_audio);
    const ff = if (self.enc_layers.len > 0) self.enc_layers[0].fc1_w.dim(0) else d_audio * 4;
    const fbuf = try alloc.alloc(f32, ff);
    const win: usize = self.cfg.window_tokens;
    for (self.enc_layers) |*layer| {
        for (0..ntok_total) |t| {
            dispatch.layerNorm(hbuf[t * d_audio ..][0..d_audio], x[t * d_audio ..][0..d_audio], layer.ln1_w, layer.ln1_b, 1e-5);
            common.linearCached(layer.q_w, layer.q_b, hbuf[t * d_audio ..][0..d_audio], qbuf[t * d_audio ..][0..d_audio], threads);
            common.linearCached(layer.k_w, layer.k_b, hbuf[t * d_audio ..][0..d_audio], kbuf[t * d_audio ..][0..d_audio], threads);
            common.linearCached(layer.v_w, layer.v_b, hbuf[t * d_audio ..][0..d_audio], vbuf[t * d_audio ..][0..d_audio], threads);
        }
        // 窗口注意力：逐窗口调用非因果注意力
        var ws: usize = 0;
        while (ws < ntok_total) {
            const we = @min(ws + win, ntok_total);
            const wlen = we - ws;
            common.attention(abuf[ws * d_audio ..], qbuf[ws * d_audio ..][0..wlen * d_audio], kbuf[ws * d_audio ..][0..wlen * d_audio], vbuf[ws * d_audio ..][0..wlen * d_audio], wlen, wlen, d_audio, heads, false, 0, scores);
            ws = we;
        }
        for (0..ntok_total) |t| {
            common.linearCached(layer.o_w, layer.o_b, abuf[t * d_audio ..][0..d_audio], tmp, threads);
            dispatch.addInPlace(x[t * d_audio ..][0..d_audio], tmp);
        }
        for (0..ntok_total) |t| {
            dispatch.layerNorm(hbuf[t * d_audio ..][0..d_audio], x[t * d_audio ..][0..d_audio], layer.ln2_w, layer.ln2_b, 1e-5);
            common.linearCached(layer.fc1_w, layer.fc1_b, hbuf[t * d_audio ..][0..d_audio], fbuf, threads);
            dispatch.geluInPlace(fbuf);
            common.linearCached(layer.fc2_w, layer.fc2_b, fbuf, tmp, threads);
            dispatch.addInPlace(x[t * d_audio ..][0..d_audio], tmp);
        }
    }
    // ln_post → proj1(GELU) → proj2
    const out_d: usize = self.cfg.hidden_size;
    const out = try alloc.alloc(f32, ntok_total * out_d);
    const mid = try alloc.alloc(f32, self.proj1_w.dim(0));
    for (0..ntok_total) |t| {
        const row = try alloc.alloc(f32, d_audio);
        dispatch.layerNorm(row, x[t * d_audio ..][0..d_audio], self.ln_post_w, self.ln_post_b, 1e-5);
        common.linearCached(self.proj1_w, self.proj1_b, row, mid, threads);
        dispatch.geluInPlace(mid);
        common.linearCached(self.proj2_w, self.proj2_b, mid, out[t * out_d ..][0..out_d], threads);
    }
    return .{ .data = out, .len = ntok_total };
}

/// 构造 prompt token 序列的一部分（文本部分由 engine 编码；此处仅负责特殊 token 查找）。
pub fn audioPadId(tok: *tokenizer_mod.Tokenizer) LoadError!u32 {
    return tok.findSpecial("<|audio_pad|>");
}

const LlmState = struct {
    self_k: []f32,
    self_v: []f32,
    pos: usize = 0,
    max_pos: usize = 4096,
};

/// 单步 LLM 前向：x 为已嵌入的向量（engine 在 audio_pad 位置替换为 AuT 输出）。
/// Q/K 逐头 RMSNorm 后 NeoX RoPE。返回 logits 存入 out_logits。
pub fn llmStep(
    self: *const QwenModel,
    alloc: std.mem.Allocator,
    stt: *LlmState,
    x_in: []const f32,
    out_logits: []f32,
    threads: u32,
) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    const eps: f32 = @floatCast(cfg.rms_eps);
    const pos = stt.pos;
    const x = try alloc.dupe(f32, x_in[0..d]);
    const h = try alloc.alloc(f32, d);
    const q = try alloc.alloc(f32, q_heads * hd);
    const kk = try alloc.alloc(f32, kv_heads * hd);
    const vv = try alloc.alloc(f32, kv_heads * hd);
    const att = try alloc.alloc(f32, q_heads * hd);
    const tmp = try alloc.alloc(f32, d);
    const scores = try alloc.alloc(f32, @max(4096, pos + 1));
    const gate = try alloc.alloc(f32, self.llm_layers[0].gate_w.dim(0));
    const up = try alloc.alloc(f32, gate.len);
    const act = try alloc.alloc(f32, gate.len);
    const cos_sin = try alloc.alloc(f32, hd);
    ropeTable(pos, hd, cfg.rope_theta, cos_sin[0 .. hd / 2], cos_sin[hd / 2 ..][0 .. hd / 2]);
    const cs = cos_sin[0 .. hd / 2];
    const sn = cos_sin[hd / 2 ..][0 .. hd / 2];
    for (self.llm_layers, 0..) |*layer, li| {
        dispatch.rmsNorm(h, x, layer.input_ln_w, eps);
        dispatch.matVec(layer.q_w, h, null, q, threads);
        dispatch.matVec(layer.k_w, h, null, kk, threads);
        dispatch.matVec(layer.v_w, h, null, vv, threads);
        // Q/K 逐头 RMSNorm（在 RoPE 之前 —— 易错点）
        {
            const tbuf = try alloc.alloc(f32, hd);
            for (0..q_heads) |hh| {
                const qh = q[hh * hd ..][0..hd];
                dispatch.rmsNorm(tbuf, qh, layer.q_norm_w, eps);
                @memcpy(qh, tbuf);
            }
            for (0..kv_heads) |hh| {
                const kh = kk[hh * hd ..][0..hd];
                dispatch.rmsNorm(tbuf, kh, layer.k_norm_w, eps);
                @memcpy(kh, tbuf);
            }
        }
        // NeoX split-half RoPE
        for (0..q_heads) |hh| ropeNeox(q[hh * hd ..][0..hd], cs, sn);
        for (0..kv_heads) |hh| ropeNeox(kk[hh * hd ..][0..hd], cs, sn);
        @memcpy(stt.self_k[(li * stt.max_pos + pos) * kv_heads * hd ..][0..kv_heads * hd], kk);
        @memcpy(stt.self_v[(li * stt.max_pos + pos) * kv_heads * hd ..][0..kv_heads * hd], vv);
        const sk = stt.self_k[li * stt.max_pos * kv_heads * hd ..][0..(pos + 1) * kv_heads * hd];
        const sv = stt.self_v[li * stt.max_pos * kv_heads * hd ..][0..(pos + 1) * kv_heads * hd];
        attentionGQA(att, q, sk, sv, 1, pos + 1, q_heads, kv_heads, hd, true, pos, scores);
        dispatch.matVec(layer.o_w, att, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
        dispatch.rmsNorm(h, x, layer.post_ln_w, eps);
        dispatch.matVec(layer.gate_w, h, null, gate, threads);
        dispatch.matVec(layer.up_w, h, null, up, threads);
        dispatch.swiglu(act, gate, up);
        dispatch.matVec(layer.down_w, act, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.rmsNorm(h, x, self.llm_final_w, eps);
    dispatch.matVec(self.lm_head orelse self.embed, h, null, out_logits, threads);
    stt.pos = pos + 1;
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
fn ropeNeox(v: []f32, cos: []const f32, sin: []const f32) void {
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

fn attentionGQA(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tq: usize, tk: usize, q_heads: usize, kv_heads: usize, head_dim: usize, causal: bool, q_offset: usize, scores: []f32) void {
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

pub fn newState(alloc: std.mem.Allocator, cfg: Cfg, max_pos: usize) LoadError!LlmState {
    const kv_heads = @max(cfg.text_kv_heads, 1);
    const hd = if (cfg.head_dim != 0) cfg.head_dim else 128;
    return .{
        .self_k = try alloc.alloc(f32, @as(usize, cfg.text_layers) * max_pos * kv_heads * hd),
        .self_v = try alloc.alloc(f32, @as(usize, cfg.text_layers) * max_pos * kv_heads * hd),
        .max_pos = max_pos,
    };
}
