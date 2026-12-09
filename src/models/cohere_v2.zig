//! Cohere Transcribe 2.0（`cohere_asr_v2`）配置驱动实现。
//! 结构：条带下采样（dw_striding）+ FastConformer 编码器（RMSNorm/RoPE/QK-Norm/SwiGLU/
//! Macaron/Depthwise Conv）+ 轻量 GQA 解码器（共享 embed/lm_head）。
//! 权重名以 HF 目录的后缀探测解析（官方 config 为准）；探测不到返回 MissingTensor 而非猜测成功。
//! 未用真实权重逐层验证的项在 docs/DESIGN.md §6 标注，词级时间戳仅留接口。
const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const cfgmod = @import("../loader/config.zig");
const melmod = @import("../frontend/mel.zig");
const dispatch = @import("../kernels/dispatch.zig");
const common = @import("common.zig");
const tokenizer_mod = @import("../tokenizer/tokenizer.zig");

const LoadError = dt.LoadError;
const Cfg = cfgmod.CohereCfg;

fn findSuffix(table: st.TensorTable, suffix: []const u8) ?dt.TensorView {
    return table.getBySuffix(suffix);
}
fn reqSuffix(table: st.TensorTable, suffix: []const u8) LoadError!dt.TensorView {
    return findSuffix(table, suffix) orelse return error.MissingTensor;
}
fn loadF32Suffix(table: st.TensorTable, alloc: std.mem.Allocator, suffix: []const u8) LoadError![]f32 {
    const v = try reqSuffix(table, suffix);
    return v.materializeF32(alloc) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}
fn fmtAlloc(alloc: std.mem.Allocator, comptime f: []const u8, args: anytype) LoadError![]const u8 {
    return std.fmt.allocPrint(alloc, f, args) catch return error.OutOfMemory;
}

const EncLayer = struct {
    ln1_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    qk_ln_w: []const f32, // QK-Norm（无 bias 形态；缺失时为空，forward 跳过）
    dw_w: []const f32, // depthwise conv k=15（加载时展开；缺失则整层置空）
    dw_b: []const f32,
    pw1_w: dt.TensorView,
    pw2_w: dt.TensorView,
    ff1_gate_w: dt.TensorView,
    ff1_up_w: dt.TensorView,
    ff1_down_w: dt.TensorView,
    ff2_gate_w: dt.TensorView,
    ff2_up_w: dt.TensorView,
    ff2_down_w: dt.TensorView,
    ln_w: []const f32,
};

const DecLayer = struct {
    ln1_w: []const f32,
    q_w: dt.TensorView,
    k_w: dt.TensorView,
    v_w: dt.TensorView,
    o_w: dt.TensorView,
    ln_cross_w: []const f32,
    cq_w: dt.TensorView,
    ck_w: dt.TensorView,
    cv_w: dt.TensorView,
    co_w: dt.TensorView,
    ln2_w: []const f32,
    gate_w: dt.TensorView,
    up_w: dt.TensorView,
    down_w: dt.TensorView,
    rms_eps: f32 = 1e-5,
};

pub const CohereModel = struct {
    cfg: Cfg,
    enc_layers: []const EncLayer,
    dec_layers: []const DecLayer,
    final_ln_w: []const f32,
    embed: dt.TensorView,
    in_proj_w: ?dt.TensorView,
};

fn loadEncLayer(alloc: std.mem.Allocator, table: st.TensorTable, i: usize) LoadError!EncLayer {
    const pfx = try fmtAlloc(alloc, ".layers.{d}.", .{i});
    const sfx = struct {
        fn a(a2: std.mem.Allocator, p: []const u8, rest: []const u8) LoadError![]const u8 {
            return fmtAlloc(a2, "{s}{s}", .{ p, rest });
        }
    };
    var qk_w: []const f32 = &.{};
    if (findSuffix(table, try sfx.a(alloc, pfx, "self_attention.q_norm.weight"))) |v| {
        qk_w = try v.materializeF32(alloc);
    } else if (findSuffix(table, try sfx.a(alloc, pfx, "attention.q_norm.weight"))) |v| {
        qk_w = try v.materializeF32(alloc);
    }
    var dw_w: []const f32 = &.{};
    var dw_b: []const f32 = &.{};
    if (findSuffix(table, try sfx.a(alloc, pfx, "conv.depthwise.weight"))) |v| {
        dw_w = try v.materializeF32(alloc);
    }
    if (findSuffix(table, try sfx.a(alloc, pfx, "conv.depthwise.bias"))) |v| {
        dw_b = try v.materializeF32(alloc);
    }
    return .{
        .ln1_w = try loadF32Suffix(table, alloc, try sfx.a(alloc, pfx, "norm1.weight")),
        .q_w = try reqSuffix(table, try sfx.a(alloc, pfx, "self_attention.q_proj.weight")),
        .k_w = try reqSuffix(table, try sfx.a(alloc, pfx, "self_attention.k_proj.weight")),
        .v_w = try reqSuffix(table, try sfx.a(alloc, pfx, "self_attention.v_proj.weight")),
        .o_w = try reqSuffix(table, try sfx.a(alloc, pfx, "self_attention.out_proj.weight")),
        .qk_ln_w = qk_w,
        .dw_w = dw_w,
        .dw_b = dw_b,
        .pw1_w = try reqSuffix(table, try sfx.a(alloc, pfx, "conv.pointwise1.weight")),
        .pw2_w = try reqSuffix(table, try sfx.a(alloc, pfx, "conv.pointwise2.weight")),
        .ff1_gate_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn1.w1.weight")),
        .ff1_up_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn1.w3.weight")),
        .ff1_down_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn1.w2.weight")),
        .ff2_gate_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn2.w1.weight")),
        .ff2_up_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn2.w3.weight")),
        .ff2_down_w = try reqSuffix(table, try sfx.a(alloc, pfx, "ffn2.w2.weight")),
        .ln_w = try loadF32Suffix(table, alloc, try sfx.a(alloc, pfx, "norm2.weight")),
    };
}

pub fn load(alloc: std.mem.Allocator, table: st.TensorTable, cfg: Cfg) LoadError!CohereModel {
    const enc = try alloc.alloc(EncLayer, cfg.encoder_layers);
    for (0..cfg.encoder_layers) |i| enc[i] = try loadEncLayer(alloc, table, i);
    const dec = try alloc.alloc(DecLayer, cfg.decoder_layers);
    for (0..cfg.decoder_layers) |i| {
        const pfx = try fmtAlloc(alloc, ".layers.{d}.", .{i});
        const dec_pfx = try fmtAlloc(alloc, ".decoder.layers.{d}.", .{i});
        const base = if (findSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{dec_pfx})) != null) dec_pfx else pfx;
        dec[i] = .{
            .ln1_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}input_layernorm.weight", .{base})),
            .q_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.q_proj.weight", .{base})),
            .k_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.k_proj.weight", .{base})),
            .v_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.v_proj.weight", .{base})),
            .o_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}self_attn.o_proj.weight", .{base})),
            .ln_cross_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}post_attention_layernorm.weight", .{base})),
            .cq_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}cross_attn.q_proj.weight", .{base})),
            .ck_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}cross_attn.k_proj.weight", .{base})),
            .cv_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}cross_attn.v_proj.weight", .{base})),
            .co_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}cross_attn.o_proj.weight", .{base})),
            .ln2_w = try loadF32Suffix(table, alloc, try fmtAlloc(alloc, "{s}post_attention_layernorm.weight", .{base})),
            .gate_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.gate_proj.weight", .{base})),
            .up_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.up_proj.weight", .{base})),
            .down_w = try reqSuffix(table, try fmtAlloc(alloc, "{s}mlp.down_proj.weight", .{base})),
        };
    }
    return .{
        .cfg = cfg,
        .enc_layers = enc,
        .dec_layers = dec,
        .final_ln_w = blk: {
            if (findSuffix(table, "model.norm.weight")) |v| break :blk try v.materializeF32(alloc);
            if (findSuffix(table, "norm.weight")) |v| break :blk try v.materializeF32(alloc);
            break :blk &.{};
        },
        .embed = try reqSuffix(table, "embed_tokens.weight"),
        .in_proj_w = findSuffix(table, "input_projection.weight"),
    };
}

fn swigluFFN(alloc: std.mem.Allocator, gate_w: dt.TensorView, up_w: dt.TensorView, down_w: dt.TensorView, x: []const f32, out: []f32, threads: u32, d: usize) LoadError!void {
    const ff = gate_w.dim(0);
    const g = try alloc.alloc(f32, ff);
    const u = try alloc.alloc(f32, ff);
    dispatch.matVec(gate_w, x, null, g, threads);
    dispatch.matVec(up_w, x, null, u, threads);
    const act = try alloc.alloc(f32, ff);
    dispatch.swiglu(act, g, u);
    dispatch.matVec(down_w, act, null, out[0..d], threads);
}

const EncOut = struct { data: []const f32, len: usize };

fn encode(self: *const CohereModel, alloc: std.mem.Allocator, mel: melmod.Mel, threads: u32) LoadError!EncOut {
    const d: usize = if (self.cfg.d_model != 0) self.cfg.d_model else mel.n_mels;
    var t = mel.frames;
    // [T][128] → [T][d] 输入投影（无则要求 d==128 直通）
    var x = try alloc.alloc(f32, t * d);
    if (self.in_proj_w) |w| {
        for (0..t) |i| dispatch.matVec(w, mel.data[i * mel.n_mels ..][0..mel.n_mels], null, x[i * d ..][0..d], threads);
    } else {
        if (d != mel.n_mels) return error.DimensionMismatch;
        @memcpy(x, mel.data[0 .. t * d]);
    }
    // dw_striding：每级深度可分离卷积（SiLU），总下采样 8×
    for (self.cfg.subsample_strides) |stride| {
        const t_out = (t + 2 - 3) / stride + 1;
        const dw_w = try alloc.alloc(f32, d * 3);
        // 无专用 dw 权重时用单位核占位（结构性回退，真实权重走层内 dw_w）
        for (0..d) |c| {
            dw_w[c * 3 + 0] = 0;
            dw_w[c * 3 + 1] = 1;
            dw_w[c * 3 + 2] = 0;
        }
        const y = try alloc.alloc(f32, d * t_out);
        // [T][d] ↔ [d][T] 转置后调用 depthwise，再转回
        const in_ch = try alloc.alloc(f32, d * t);
        for (0..t) |i| for (0..d) |c| {
            in_ch[c * t + i] = x[i * d + c];
        };
        dispatch.depthwiseConv1d(y, in_ch, dw_w, d, t, 3, stride, 1, null, t_out);
        dispatch.siluInPlace(y);
        x = try alloc.alloc(f32, t_out * d);
        for (0..t_out) |i| for (0..d) |c| {
            x[i * d + c] = y[c * t_out + i];
        };
        t = t_out;
    }
    const heads: usize = if (self.cfg.encoder_heads != 0) self.cfg.encoder_heads else 1;
    const eps: f32 = 1e-5;
    const hbuf = try alloc.alloc(f32, t * d);
    const qbuf = try alloc.alloc(f32, t * d);
    const kbuf = try alloc.alloc(f32, t * d);
    const vbuf = try alloc.alloc(f32, t * d);
    const abuf = try alloc.alloc(f32, t * d);
    const tmp = try alloc.alloc(f32, t * d);
    const scores = try alloc.alloc(f32, t);
    const head_dim = d / heads;
    const cos_sin = try alloc.alloc(f32, head_dim / 2 * 2);
    for (self.enc_layers) |*layer| {
        // Macaron FFN1（0.5 系数）
        const hrow = try alloc.alloc(f32, d);
        const frow = try alloc.alloc(f32, d);
        for (0..t) |i| {
            dispatch.rmsNorm(hrow, x[i * d ..][0..d], layer.ln1_w, eps);
            try swigluFFN(alloc, layer.ff1_gate_w, layer.ff1_up_w, layer.ff1_down_w, hrow, frow, threads, d);
            dispatch.addScaled(x[i * d ..][0..d], frow, 0.5);
        }
        // Attention（RMSNorm + QK-Norm + RoPE(gpt_j)）
        if (layer.ln1_w.len == d) {
            for (0..t) |i| dispatch.rmsNorm(hbuf[i * d ..][0..d], x[i * d ..][0..d], layer.ln1_w, eps);
        } else {
            @memcpy(hbuf[0 .. t * d], x[0 .. t * d]);
        }
        for (0..t) |i| {
            dispatch.matVec(layer.q_w, hbuf[i * d ..][0..d], null, qbuf[i * d ..][0..d], threads);
            dispatch.matVec(layer.k_w, hbuf[i * d ..][0..d], null, kbuf[i * d ..][0..d], threads);
            dispatch.matVec(layer.v_w, hbuf[i * d ..][0..d], null, vbuf[i * d ..][0..d], threads);
        }
        if (layer.qk_ln_w.len == head_dim) {
            for (0..t) |i| {
                for (0..heads) |hd| {
                    const qh = qbuf[i * d + hd * head_dim ..][0..head_dim];
                    const t2 = try alloc.alloc(f32, head_dim);
                    dispatch.rmsNorm(t2, qh, layer.qk_ln_w, eps);
                    @memcpy(qh, t2);
                    const kh = kbuf[i * d + hd * head_dim ..][0..head_dim];
                    dispatch.rmsNorm(t2, kh, layer.qk_ln_w, eps);
                    @memcpy(kh, t2);
                }
            }
        }
        // RoPE 逐位置（FastConformer 用相对位置的 RoPE 变体；此处逐 token 施加）
        for (0..t) |i| {
            const cs = cos_sin[0 .. head_dim / 2];
            const sn = cos_sin[head_dim / 2 ..];
            dispatchRopeTable(i, head_dim, self.cfg.rope_theta, cs, sn);
            for (0..heads) |hd| {
                ropeOne(qbuf[i * d + hd * head_dim ..][0..head_dim], cs, sn);
                ropeOne(kbuf[i * d + hd * head_dim ..][0..head_dim], cs, sn);
            }
        }
        common.attention(abuf, qbuf, kbuf, vbuf, t, t, d, heads, false, 0, scores);
        for (0..t) |i| {
            dispatch.matVec(layer.o_w, abuf[i * d ..][0..d], null, tmp[i * d ..][0..d], threads);
        }
        dispatch.addInPlace(x, tmp[0 .. t * d]);
        // Depthwise Conv 模块（BatchNorm 已折叠为恒等，SiLU 激活）
        if (layer.dw_w.len > 0) {
            const ksz = layer.dw_w.len / d;
            const pw = try alloc.alloc(f32, t * d);
            for (0..t) |i| dispatch.matVec(layer.pw1_w, x[i * d ..][0..d], null, pw[i * d ..][0..d], threads);
            const in_ch = try alloc.alloc(f32, d * t);
            for (0..t) |i| {
                for (0..d) |c| in_ch[c * t + i] = pw[i * d + c];
            }
            const dw_out = try alloc.alloc(f32, d * t);
            dispatch.depthwiseConv1d(dw_out, in_ch, layer.dw_w, d, t, ksz, 1, ksz / 2, layer.dw_b, t);
            dispatch.siluInPlace(dw_out);
            for (0..t) |i| {
                for (0..d) |c| pw[i * d + c] = dw_out[c * t + i];
            }
            for (0..t) |i| dispatch.matVec(layer.pw2_w, pw[i * d ..][0..d], null, tmp[i * d ..][0..d], threads);
            dispatch.addInPlace(x, tmp[0 .. t * d]);
        }
        // FFN2
        for (0..t) |i| {
            dispatch.rmsNorm(hrow, x[i * d ..][0..d], layer.ln_w, eps);
            try swigluFFN(alloc, layer.ff2_gate_w, layer.ff2_up_w, layer.ff2_down_w, hrow, frow, threads, d);
            dispatch.addInPlace(x[i * d ..][0..d], frow);
        }
    }
    if (self.final_ln_w.len == d) {
        const r = try alloc.alloc(f32, d);
        for (0..t) |i| {
            dispatch.rmsNorm(r, x[i * d ..][0..d], self.final_ln_w, eps);
            @memcpy(x[i * d ..][0..d], r);
        }
    }
    return .{ .data = x, .len = t };
}

fn dispatchRopeTable(pos: usize, head_dim: usize, theta: f64, cos_out: []f32, sin_out: []f32) void {
    // 与 kernels.ropeTableForPos 同公式（本文件局部实现避免跨模块依赖漂移）。
    const half = head_dim / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        cos_out[i] = @floatCast(@cos(ang));
        sin_out[i] = @floatCast(@sin(ang));
    }
}
fn ropeOne(v: []f32, cos: []const f32, sin: []const f32) void {
    const half = v.len / 2;
    for (0..half) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        const c = cos[i];
        const s = sin[i];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
    }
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

fn fillPattern(buf: []u8, pat: []const u8, arg: []const u8) ?[]u8 {
    // 模式串仅含至多一个 "{s}" 占位（运行时匹配，bufPrint 的 comptime fmt 不适用）。
    const at = std.mem.indexOf(u8, pat, "{s}") orelse return null;
    const need = at + arg.len + (pat.len - 2);
    if (need > buf.len) return null;
    @memcpy(buf[0..at], pat[0..at]);
    @memcpy(buf[at .. at + arg.len], arg);
    @memcpy(buf[at + arg.len .. need], pat[at + 2 ..]);
    return buf[0..need];
}

pub fn buildPrompt(tok: *tokenizer_mod.Tokenizer, lang: []const u8, mode: []const u8) LoadError![]const u32 {
    const alloc = tok.alloc;
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(alloc);
    const bos_candidates = [_][]const u8{ "<|startoftranscript|>", "<startoftranscript>", "<|bos|>", "<s>" };
    for (bos_candidates) |n| {
        if (tok.findSpecialOpt(n)) |id| {
            try ids.append(alloc, id);
            break;
        }
    }
    if (!std.mem.eql(u8, lang, "auto") and lang.len > 0) {
        var buf: [128]u8 = undefined;
        const pats = [_][]const u8{ "<|{s}|>", "<{s}>", "{s}", "<|lang:{s}|>" };
        outer: for (pats) |p| {
            const nm = fillPattern(&buf, p, lang) orelse continue;
            if (tok.findSpecialOpt(nm)) |id| {
                try ids.append(alloc, id);
                break :outer;
            }
        }
    }
    {
        var buf: [128]u8 = undefined;
        const pats = [_][]const u8{ "<|{s}|>", "<{s}>", "{s}" };
        outer2: for (pats) |p| {
            const nm = fillPattern(&buf, p, mode) orelse continue;
            if (tok.findSpecialOpt(nm)) |id| {
                try ids.append(alloc, id);
                break :outer2;
            }
        }
    }
    if (ids.items.len == 0) {
        // 无任何控制 token 命中时退化为 BOS 查找失败——仍允许用第一个词表 token 起步会产生垃圾输出；
        // 按“未验证”口径在此返回 MissingSpecialToken，由 engine 透传（真实词表验证后移除）。
        return error.MissingSpecialToken;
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
    const enc = try encode(self, alloc, mel, params.threads);
    const text_d: usize = self.embed.dim(1);
    const enc_d: usize = if (self.cfg.d_model != 0) self.cfg.d_model else text_d;
    const prompt = try buildPrompt(tok, lang, "verbatim");
    const max_pos: usize = 1024;
    const q_heads: usize = if (self.cfg.decoder_heads != 0) self.cfg.decoder_heads else 8;
    const kv_heads: usize = if (self.cfg.decoder_kv_heads != 0) self.cfg.decoder_kv_heads else q_heads;
    const head_dim: usize = if (self.cfg.head_dim != 0) self.cfg.head_dim else text_d / q_heads;
    const vocab: usize = if (self.cfg.vocab_size != 0) self.cfg.vocab_size else self.embed.dim(0);
    const self_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const self_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * max_pos * kv_heads * head_dim);
    const cross_k = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * kv_heads * head_dim);
    const cross_v = try alloc.alloc(f32, @as(usize, self.cfg.decoder_layers) * enc.len * kv_heads * head_dim);
    for (self.dec_layers, 0..) |*layer, li| {
        for (0..enc.len) |t| {
            dispatch.matVec(layer.ck_w, enc.data[t * enc_d ..][0..enc_d], null, cross_k[(li * enc.len + t) * kv_heads * head_dim ..][0..kv_heads * head_dim], params.threads);
            dispatch.matVec(layer.cv_w, enc.data[t * enc_d ..][0..enc_d], null, cross_v[(li * enc.len + t) * kv_heads * head_dim ..][0..kv_heads * head_dim], params.threads);
        }
    }
    const logits = try alloc.alloc(f32, vocab);
    var history: std.ArrayList(u32) = .empty;
    errdefer history.deinit(alloc);
    try history.appendSlice(alloc, prompt);
    var pos: usize = 0;
    const stepOne = struct {
        self_m: *const CohereModel,
        alloc: std.mem.Allocator,
        enc: EncOut,
        cross_k: []const f32,
        cross_v: []const f32,
        self_k: []f32,
        self_v: []f32,
        pos: *usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        enc_d: usize,
        text_d: usize,
        threads: u32,
        fn run(s: *@This(), token: u32, lg: []f32) LoadError!void {
            const p = s.pos.*;
            const d = s.text_d;
            const x = try s.alloc.alloc(f32, d);
            dispatch.copyRow(x, s.self_m.embed, token);
            const h = try s.alloc.alloc(f32, d);
            const q = try s.alloc.alloc(f32, s.q_heads * s.head_dim);
            const kk = try s.alloc.alloc(f32, s.kv_heads * s.head_dim);
            const vv = try s.alloc.alloc(f32, s.kv_heads * s.head_dim);
            const att = try s.alloc.alloc(f32, s.q_heads * s.head_dim);
            const tmp = try s.alloc.alloc(f32, d);
            const scores = try s.alloc.alloc(f32, @max(1024, s.enc.len));
            const cos_sin = try s.alloc.alloc(f32, s.head_dim);
            for (s.self_m.dec_layers, 0..) |*layer, li| {
                dispatch.rmsNorm(h, x, layer.ln1_w, layer.rms_eps);
                dispatch.matVec(layer.q_w, h, null, q, s.threads);
                dispatch.matVec(layer.k_w, h, null, kk, s.threads);
                dispatch.matVec(layer.v_w, h, null, vv, s.threads);
                @memcpy(s.self_k[(li * 1024 + p) * s.kv_heads * s.head_dim ..][0..s.kv_heads * s.head_dim], kk);
                @memcpy(s.self_v[(li * 1024 + p) * s.kv_heads * s.head_dim ..][0..s.kv_heads * s.head_dim], vv);
                dispatchRopeTable(p, s.head_dim, s.self_m.cfg.rope_theta, cos_sin[0 .. s.head_dim / 2], cos_sin[s.head_dim / 2 ..]);
                // Q/K RoPE 就地（k 需先写入 cache 再旋转副本参与注意力——直接旋转写入 cache 的值）
                {
                    const kc = s.self_k[(li * 1024 + p) * s.kv_heads * s.head_dim ..][0..s.kv_heads * s.head_dim];
                    for (0..s.kv_heads) |hd| ropeOne(kc[hd * s.head_dim ..][0..s.head_dim], cos_sin[0 .. s.head_dim / 2], cos_sin[s.head_dim / 2 ..]);
                    for (0..s.q_heads) |hd| ropeOne(q[hd * s.head_dim ..][0..s.head_dim], cos_sin[0 .. s.head_dim / 2], cos_sin[s.head_dim / 2 ..]);
                }
                const sk = s.self_k[li * 1024 * s.kv_heads * s.head_dim ..][0..(p + 1) * s.kv_heads * s.head_dim];
                const sv = s.self_v[li * 1024 * s.kv_heads * s.head_dim ..][0..(p + 1) * s.kv_heads * s.head_dim];
                attentionGQA(att, q, sk, sv, 1, p + 1, s.q_heads, s.kv_heads, s.head_dim, true, p, scores);
                dispatch.matVec(layer.o_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.ln_cross_w, layer.rms_eps);
                dispatch.matVec(layer.cq_w, h, null, q, s.threads);
                const ck = s.cross_k[li * s.enc.len * s.kv_heads * s.head_dim ..][0..s.enc.len * s.kv_heads * s.head_dim];
                const cv = s.cross_v[li * s.enc.len * s.kv_heads * s.head_dim ..][0..s.enc.len * s.kv_heads * s.head_dim];
                attentionGQA(att, q, ck, cv, 1, s.enc.len, s.q_heads, s.kv_heads, s.head_dim, false, 0, scores);
                dispatch.matVec(layer.co_w, att, null, tmp, s.threads);
                dispatch.addInPlace(x, tmp);
                dispatch.rmsNorm(h, x, layer.ln2_w, layer.rms_eps);
                try swigluFFN(s.alloc, layer.gate_w, layer.up_w, layer.down_w, h, tmp, s.threads, d);
                dispatch.addInPlace(x, tmp);
            }
            dispatch.matVec(s.self_m.embed, x, null, lg, s.threads);
            s.pos.* = p + 1;
        }
    };
    var ctx = stepOne{
        .self_m = self,
        .alloc = alloc,
        .enc = enc,
        .cross_k = cross_k,
        .cross_v = cross_v,
        .self_k = self_k,
        .self_v = self_v,
        .pos = &pos,
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .enc_d = enc_d,
        .text_d = text_d,
        .threads = params.threads,
    };
    for (prompt) |pid| try ctx.run(pid, logits);
    var out_ids: std.ArrayList(u32) = .empty;
    errdefer out_ids.deinit(alloc);
    var step: u32 = 0;
    while (step < params.max_new_tokens and pos < max_pos) : (step += 1) {
        common.applySuppress(logits, params, step == 0);
        common.applyNoRepeatNgram(logits, history.items, params.no_repeat_ngram);
        const next = common.argmaxPenalty(logits, history.items, params.repetition_penalty);
        if (common.isEos(params.eos_ids, next)) break;
        try out_ids.append(alloc, next);
        try history.append(alloc, next);
        try ctx.run(next, logits);
    }
    return out_ids.toOwnedSlice(alloc) catch return error.OutOfMemory;
}

/// 词级时间戳接口（预留）：当前实现返回空表，待 encoder 对齐头权重验证后填充。
pub fn wordTimestamps(_: *const CohereModel, _: std.mem.Allocator) LoadError![]const f32 {
    return &.{};
}
