//! 模型层公共基元：权重解析、线性层、注意力、解码参数。
const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const dispatch = @import("../kernels/dispatch.zig");

pub const LoadError = dt.LoadError;

pub const DecodeParams = struct {
    max_new_tokens: u32 = 224,
    eos_ids: []const u32 = &.{},
    repetition_penalty: f32 = 1.0,
    no_repeat_ngram: u32 = 3,
    threads: u32 = 0,
};

pub fn getOpt(table: st.TensorTable, name: []const u8) ?dt.TensorView {
    return table.get(name);
}

/// 按名取张量并展开为 f32（小张量：norm/bias/conv 权重）。
pub fn loadF32(table: st.TensorTable, alloc: std.mem.Allocator, name: []const u8) LoadError![]f32 {
    const v = table.get(name) orelse return error.MissingTensor;
    return v.materializeF32(alloc) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return e,
    };
}
pub fn loadF32Opt(table: st.TensorTable, alloc: std.mem.Allocator, name: []const u8) LoadError!?[]f32 {
    if (table.get(name) == null) return null;
    return try loadF32(table, alloc, name);
}
pub fn loadView(table: st.TensorTable, name: []const u8) LoadError!dt.TensorView {
    return table.get(name) orelse return error.MissingTensor;
}
pub fn loadViewOpt(table: st.TensorTable, name: []const u8) ?dt.TensorView {
    return table.get(name);
}

/// 线性层：out = W·x + bias（W 以视图直读源 dtype；bias 非 f32 时用 alloc 展开，调用方以 Arena 托管）。
pub fn linear(alloc: std.mem.Allocator, table: st.TensorTable, w_name: []const u8, b_name: ?[]const u8, x: []const f32, out: []f32, threads: u32) LoadError!void {
    const w = try loadView(table, w_name);
    var bias: ?[]const f32 = null;
    if (b_name) |bn| {
        if (table.get(bn)) |bv| bias = try bv.materializeF32(alloc);
    }
    dispatch.matVec(w, x, bias, out, threads);
}

/// 带预展开 bias 的线性层（模型层热路径使用）。
pub fn linearCached(w: dt.TensorView, bias: ?[]const f32, x: []const f32, out: []f32, threads: u32) void {
    dispatch.matVec(w, x, bias, out, threads);
}

/// 多头注意力（连续布局 [T][d]）。causal 时 query t 看 key ≤ t+kv_offset。
/// q_off 为当前 query 在绝对位置序列中的起始偏移（解码单步时 = pos，tk = pos+1）。
pub fn attention(
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tq: usize,
    tk: usize,
    d: usize,
    heads: usize,
    causal: bool,
    scores: []f32,
) void {
    const dh = d / heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    for (0..heads) |h| {
        for (0..tq) |t| {
            const allowed = if (causal) @min(t + 1, tk) else tk;
            const sc = scores[0..allowed];
            for (0..allowed) |s| {
                var acc: f32 = 0;
                for (0..dh) |j| acc += q[t * d + h * dh + j] * kk[s * d + h * dh + j];
                sc[s] = acc * scale;
            }
            dispatch.softmaxInPlace(sc);
            for (0..dh) |j| {
                var acc: f32 = 0;
                for (0..allowed) |s| acc += sc[s] * vv[s * d + h * dh + j];
                out[t * d + h * dh + j] = acc;
            }
        }
    }
}

/// 贪心 argmax（含 repetition penalty，logit>0 除以罚、≤0 乘以罚，与 HF 语义一致）。
pub fn argmaxPenalty(logits: []const f32, history: []const u32, penalty: f32) u32 {
    var best: u32 = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (logits, 0..) |lv0, i| {
        var lv = lv0;
        if (penalty != 1.0) {
            for (history) |h| {
                if (h == i) {
                    lv = if (lv >= 0) lv / penalty else lv * penalty;
                    break;
                }
            }
        }
        if (lv > best_v) {
            best_v = lv;
            best = @intCast(i);
        }
    }
    return best;
}

/// no-repeat-ngram：若选 next 会拼出已出现过的 ngram 前缀+next，则压为 -inf。
pub fn applyNoRepeatNgram(logits: []f32, history: []const u32, ngram: u32) void {
    if (ngram == 0 or history.len < ngram) return;
    const n: usize = @intCast(ngram);
    const prefix = history[history.len - n + 1 ..];
    var i: usize = 0;
    while (i + n <= history.len) : (i += 1) {
        if (std.mem.eql(u32, history[i..][0..n - 1], prefix)) {
            const banned = history[i + n - 1];
            if (banned < logits.len) logits[banned] = -std.math.inf(f32);
        }
    }
}

pub fn isEos(eos_ids: []const u32, id: u32) bool {
    for (eos_ids) |e| if (e == id) return true;
    return false;
}
