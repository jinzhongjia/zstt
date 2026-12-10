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
    conv_w: [3][]const f32,
    conv_b: [3][]const f32,
    conv_in_channels: [3]usize,
    conv_out_channels: [3]usize,
    conv_out_w: dt.TensorView,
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
        if (optSuffix(table, try fmtAlloc(alloc, ".conv2d{d}.weight", .{s + 1}))) |v| {
            if (v.ndim == 4) {
                conv_out[s] = v.dim(0);
                conv_in[s] = v.dim(1);
            }
        }
    }
    const enc = try alloc.alloc(AutLayer, cfg.audio_layers);
    for (0..cfg.audio_layers) |i| {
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

/// Load only the Qwen3 text decoder (layers, final norm, embeddings) from a
/// checkpoint whose LLM tensors are named e.g. `llm.model.layers.{i}.…`,
/// `llm.model.embed_tokens.weight`, `llm.model.norm.weight` and
/// `llm.lm_head.weight`. The returned model has empty audio-tower fields;
/// it is valid input to `llmPrefill`/`llmStep`/`newState` only (models such
/// as Fun-ASR-Nano supply their own audio embeddings). Name resolution
/// mirrors `load`, with an `llm.`-prefixed spelling tried first.
pub fn loadLlmOnly(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!QwenModel {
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
    const dummy_view = dt.TensorView{ .bytes = &.{}, .dtype = .f32, .shape = .{ 0, 0, 0, 0 }, .ndim = 2 };
    return .{
        .cfg = cfg,
        .conv_w = .{ &.{}, &.{}, &.{} },
        .conv_b = .{ &.{}, &.{}, &.{} },
        .conv_in_channels = .{ 1, 0, 0 },
        .conv_out_channels = .{ 0, 0, 0 },
        .conv_out_w = dummy_view,
        .enc_layers = &.{},
        .ln_post_w = &.{},
        .ln_post_b = &.{},
        .proj1_w = dummy_view,
        .proj1_b = null,
        .proj2_w = dummy_view,
        .proj2_b = null,
        .llm_layers = llm,
        .llm_final_w = blk: {
            if (table.get("llm.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "llm.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (table.get("thinker.model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (optSuffix(table, "language_model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            break :blk try loadF32Suffix(table, alloc, ".norm.weight");
        },
        .embed = blk: {
            if (table.get("llm.model.embed_tokens.weight")) |v| break :blk v;
            break :blk try reqSuffix(table, "embed_tokens.weight");
        },
        .lm_head = table.get("llm.lm_head.weight") orelse optSuffix(table, "lm_head.weight"),
    };
}

fn sinusoidAdd(dst: []f32, d: usize, pos_in_chunk: usize) void {
    const half = d / 2;
    for (0..half) |j| {
        const freq = std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(@max(half - 1, 1))));
        const ang = @as(f64, @floatFromInt(pos_in_chunk)) * freq;
        dst[j] += @floatCast(@sin(ang));
        dst[j + half] += @floatCast(@cos(ang));
    }
}

pub fn encodeAudio(self: *const QwenModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32) LoadError!struct { data: []const f32, len: usize } {
    const n_mels = mel.n_mels;
    const chunk: usize = self.cfg.chunk_frames;
    const d_audio: usize = self.cfg.audio_d_model;
    var all_tokens: std.ArrayList(f32) = .empty;
    errdefer all_tokens.deinit(alloc);
    var chunk_start: usize = 0;
    while (chunk_start < mel.frames) {
        const chunk_len = @min(chunk, mel.frames - chunk_start);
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
            dispatch.conv2dS2P1Par(nxt, cur, self.conv_w[stage], cur_cin, cout, cur_h, cur_w, if (self.conv_b[stage].len > 0) self.conv_b[stage] else null, threads);
            dispatch.geluInPlace(nxt);
            cur = nxt;
            cur_cin = cout;
            cur_h = h_out;
            cur_w = w_out;
        }
        const flat_dim = cur_cin * cur_h;
        const ntok = cur_w;
        for (0..ntok) |t| {
            const flat = try alloc.alloc(f32, flat_dim);
            for (0..cur_cin) |c| {
                for (0..cur_h) |hh| flat[c * cur_h + hh] = cur[(c * cur_h + hh) * cur_w + t];
            }
            const proj = try alloc.alloc(f32, d_audio);
            dispatch.matVec(self.conv_out_w, flat, null, proj, threads);
            sinusoidAdd(proj, d_audio, t);
            try all_tokens.appendSlice(alloc, proj);
        }
        chunk_start += chunk;
    }
    const ntok_total = @divTrunc(all_tokens.items.len, d_audio);
    const x = try all_tokens.toOwnedSlice(alloc);
    const heads: usize = if (self.cfg.audio_heads != 0) self.cfg.audio_heads else 1;
    const scores = try alloc.alloc(f32, ntok_total);
    const hbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const qbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const kbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const vbuf = try alloc.alloc(f32, ntok_total * d_audio);
    const abuf = try alloc.alloc(f32, ntok_total * d_audio);
    const tmp_all = try alloc.alloc(f32, ntok_total * d_audio);
    const ff = if (self.enc_layers.len > 0) self.enc_layers[0].fc1_w.dim(0) else d_audio * 4;
    const fbuf = try alloc.alloc(f32, ntok_total * ff);
    const win: usize = self.cfg.window_tokens;
    for (self.enc_layers) |*layer| {
        dispatch.layerNormRows(hbuf, x, layer.ln1_w, layer.ln1_b, 1e-5, d_audio, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.q_w, layer.q_b, qbuf, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.k_w, layer.k_b, kbuf, threads);
        dispatch.matMulPar(hbuf, d_audio, d_audio, layer.v_w, layer.v_b, vbuf, threads);
        var ws: usize = 0;
        while (ws < ntok_total) {
            const we = @min(ws + win, ntok_total);
            const wlen = we - ws;
            common.attention(abuf[ws * d_audio ..], qbuf[ws * d_audio ..][0..wlen * d_audio], kbuf[ws * d_audio ..][0..wlen * d_audio], vbuf[ws * d_audio ..][0..wlen * d_audio], wlen, wlen, d_audio, heads, false, 0, scores);
            ws = we;
        }
        dispatch.matMulPar(abuf, d_audio, d_audio, layer.o_w, layer.o_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
        dispatch.layerNormRows(hbuf, x, layer.ln2_w, layer.ln2_b, 1e-5, d_audio, threads);
        dispatch.matMulPar(hbuf, d_audio, ff, layer.fc1_w, layer.fc1_b, fbuf, threads);
        dispatch.geluInPlace(fbuf);
        dispatch.matMulPar(fbuf, ff, d_audio, layer.fc2_w, layer.fc2_b, tmp_all, threads);
        dispatch.addInPlace(x, tmp_all);
    }
    const out_d: usize = self.cfg.hidden_size;
    const out = try alloc.alloc(f32, ntok_total * out_d);
    dispatch.layerNormRows(hbuf, x, self.ln_post_w, self.ln_post_b, 1e-5, d_audio, threads);
    const pdim = self.proj1_w.dim(0);
    const mid_all = try alloc.alloc(f32, ntok_total * pdim);
    dispatch.matMulPar(hbuf, d_audio, pdim, self.proj1_w, self.proj1_b, mid_all, threads);
    dispatch.geluInPlace(mid_all);
    dispatch.matMulPar(mid_all, pdim, out_d, self.proj2_w, self.proj2_b, out, threads);
    return .{ .data = out, .len = ntok_total };
}

pub fn audioPadId(tok: *tokenizer_mod.Tokenizer) LoadError!u32 {
    return tok.findSpecial("<|audio_pad|>");
}

const LlmState = struct {
    self_k: []f32,
    self_v: []f32,
    pos: usize = 0,
    max_pos: usize = 4096,
};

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
        const qkv_done = dispatch.matVecBatchBf16(&.{
            .{ .x = h, .w = layer.q_w, .out = q },
            .{ .x = h, .w = layer.k_w, .out = kk },
            .{ .x = h, .w = layer.v_w, .out = vv },
        });
        if (!qkv_done) {
            dispatch.matVec(layer.q_w, h, null, q, threads);
            dispatch.matVec(layer.k_w, h, null, kk, threads);
            dispatch.matVec(layer.v_w, h, null, vv, threads);
        }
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
        const gu_done = dispatch.matVecBatchBf16(&.{
            .{ .x = h, .w = layer.gate_w, .out = gate },
            .{ .x = h, .w = layer.up_w, .out = up },
        });
        if (!gu_done) {
            dispatch.matVec(layer.gate_w, h, null, gate, threads);
            dispatch.matVec(layer.up_w, h, null, up, threads);
        }
        dispatch.swiglu(act, gate, up);
        dispatch.matVec(layer.down_w, act, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    dispatch.rmsNorm(h, x, self.llm_final_w, eps);
    dispatch.matVec(self.lm_head orelse self.embed, h, null, out_logits, threads);
    stt.pos = pos + 1;
}

pub fn llmPrefill(
    self: *const QwenModel,
    alloc: std.mem.Allocator,
    stt: *LlmState,
    x: []f32,
    threads: u32,
) LoadError!void {
    const cfg = self.cfg;
    const d: usize = cfg.hidden_size;
    const q_heads: usize = cfg.text_heads;
    const kv_heads: usize = cfg.text_kv_heads;
    const hd: usize = if (cfg.head_dim != 0) cfg.head_dim else d / q_heads;
    const eps: f32 = @floatCast(cfg.rms_eps);
    if (d == 0 or x.len % d != 0) return error.DimensionMismatch;
    const seq_len = x.len / d;
    if (seq_len == 0 or stt.pos != 0 or seq_len > stt.max_pos) return error.DimensionMismatch;
    const kv_dim = kv_heads * hd;
    const q_dim = q_heads * hd;
    const scores = try alloc.alloc(f32, seq_len);
    const cos_sin = try alloc.alloc(f32, hd);
    for (self.llm_layers, 0..) |*layer, li| {
        const hbuf = try alloc.alloc(f32, x.len);
        dispatch.rmsNormRows(hbuf, x, layer.input_ln_w, eps, d, threads);
        const qbuf = try alloc.alloc(f32, seq_len * q_dim);
        const kbuf = try alloc.alloc(f32, seq_len * kv_dim);
        const vbuf = try alloc.alloc(f32, seq_len * kv_dim);
        dispatch.matMulPar(hbuf, d, q_dim, layer.q_w, null, qbuf, threads);
        dispatch.matMulPar(hbuf, d, kv_dim, layer.k_w, null, kbuf, threads);
        dispatch.matMulPar(hbuf, d, kv_dim, layer.v_w, null, vbuf, threads);
        dispatch.rmsNormRows(qbuf, qbuf, layer.q_norm_w, eps, hd, threads);
        dispatch.rmsNormRows(kbuf, kbuf, layer.k_norm_w, eps, hd, threads);
        for (0..seq_len) |pos| {
            ropeTable(pos, hd, cfg.rope_theta, cos_sin[0 .. hd / 2], cos_sin[hd / 2 ..][0 .. hd / 2]);
            const cs = cos_sin[0 .. hd / 2];
            const sn = cos_sin[hd / 2 ..][0 .. hd / 2];
            for (0..q_heads) |hh| ropeNeox(qbuf[(pos * q_heads + hh) * hd ..][0..hd], cs, sn);
            for (0..kv_heads) |hh| ropeNeox(kbuf[(pos * kv_heads + hh) * hd ..][0..hd], cs, sn);
        }
        const cache_base = li * stt.max_pos * kv_dim;
        @memcpy(stt.self_k[cache_base..][0..seq_len * kv_dim], kbuf);
        @memcpy(stt.self_v[cache_base..][0..seq_len * kv_dim], vbuf);
        const sk = stt.self_k[cache_base..][0..seq_len * kv_dim];
        const sv = stt.self_v[cache_base..][0..seq_len * kv_dim];
        const att = try alloc.alloc(f32, seq_len * q_dim);
        attentionGQA(att, qbuf, sk, sv, seq_len, seq_len, q_heads, kv_heads, hd, true, 0, scores);
        const tmp = try alloc.alloc(f32, x.len);
        dispatch.matMulPar(att, q_dim, d, layer.o_w, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
        dispatch.rmsNormRows(hbuf, x, layer.post_ln_w, eps, d, threads);
        const ff: usize = layer.gate_w.dim(0);
        const gate = try alloc.alloc(f32, seq_len * ff);
        const up = try alloc.alloc(f32, seq_len * ff);
        const act = try alloc.alloc(f32, seq_len * ff);
        dispatch.matMulPar(hbuf, d, ff, layer.gate_w, null, gate, threads);
        dispatch.matMulPar(hbuf, d, ff, layer.up_w, null, up, threads);
        dispatch.swiglu(act, gate, up);
        dispatch.matMulPar(act, ff, d, layer.down_w, null, tmp, threads);
        dispatch.addInPlace(x, tmp);
    }
    stt.pos = seq_len;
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
            const qseg = q[t * q_heads * head_dim + h * head_dim ..][0..head_dim];
            for (0..allowed) |s| {
                sc[s] = dispatch.dotF32(qseg, kk[s * kv_heads * head_dim + kvh * head_dim ..][0..head_dim]) * scale;
            }
            dispatch.softmaxInPlace(sc);
            const out_seg = out[t * q_heads * head_dim + h * head_dim ..][0..head_dim];
            @memset(out_seg, 0);
            for (0..allowed) |s| {
                const w = sc[s];
                const vs = vv[s * kv_heads * head_dim + kvh * head_dim ..][0..head_dim];
                for (0..head_dim) |j| out_seg[j] += w * vs[j];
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
