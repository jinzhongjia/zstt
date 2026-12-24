const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const dispatch = @import("../kernels/dispatch.zig");

pub const LoadError = dt.LoadError;

pub const DecodeParams = struct {
    max_new_tokens: u32 = 224,
    max_length: u32 = 0,
    max_new_tokens_explicit: bool = false,
    hotword_seqs: []const []const u32 = &.{},
    hotword_boost: f32 = 0,
    eos_ids: []const u32 = &.{},
    suppress_ids: []const u32 = &.{},
    begin_suppress_ids: []const u32 = &.{},
    repetition_penalty: f32 = 1.0,
    no_repeat_ngram: u32 = 0,
    threads: u32 = 0,
    cohere_mode: []const u8 = "verbatim",
    debug_dump: bool = false,
    io: ?std.Io = null,
};

/// Number of new tokens a decoder may generate after a prompt of `prompt_len`.
/// An explicit max_new_tokens wins; otherwise generation_config `max_length`
/// (prompt + new tokens) further caps the configured max_new_tokens.
pub fn generationNewTokenCap(params: DecodeParams, prompt_len: usize) usize {
    const configured_new: usize = params.max_new_tokens;
    if (params.max_new_tokens_explicit or params.max_length == 0) return configured_new;
    const total: usize = params.max_length;
    if (total <= prompt_len) return 0;
    return @min(configured_new, total - prompt_len);
}

pub fn applySuppress(logits: []f32, params: DecodeParams, first_step: bool) void {
    for (params.suppress_ids) |s| {
        if (s < logits.len) logits[s] = -std.math.inf(f32);
    }
    if (first_step) {
        for (params.begin_suppress_ids) |s| {
            if (s < logits.len) logits[s] = -std.math.inf(f32);
        }
    }
}

pub fn getOpt(table: st.TensorTable, name: []const u8) ?dt.TensorView {
    return table.get(name);
}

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

pub fn linear(alloc: std.mem.Allocator, table: st.TensorTable, w_name: []const u8, b_name: ?[]const u8, x: []const f32, out: []f32, threads: u32) LoadError!void {
    const w = try loadView(table, w_name);
    var bias: ?[]const f32 = null;
    if (b_name) |bn| {
        if (table.get(bn)) |bv| bias = try bv.materializeF32(alloc);
    }
    dispatch.matVec(w, x, bias, out, threads);
}

pub fn linearCached(w: dt.TensorView, bias: ?[]const f32, x: []const f32, out: []f32, threads: u32) void {
    dispatch.matVec(w, x, bias, out, threads);
}

const AttnVec = @Vector(8, f32);

/// Load the 8 lanes starting at `off` from a head-row of length DH (comptime),
/// zero-padding the final partial block.
fn loadVec8(row: []const f32, comptime off: usize, comptime DH: usize) AttnVec {
    if (off + 8 <= DH) return row[off..][0..8].*;
    var v: AttnVec = @splat(0);
    inline for (0..8) |i| {
        if (off + i < DH) v[i] = row[off + i];
    }
    return v;
}

fn storeVec8(seg: []f32, comptime off: usize, comptime DH: usize, v: AttnVec) void {
    if (off + 8 <= DH) {
        seg[off..][0..8].* = v;
        return;
    }
    inline for (0..8) |i| {
        if (off + i < DH) seg[off + i] = v[i];
    }
}

/// Attention with a compile-time head dim: Q is loaded into vector registers
/// once per query and reused for every key (instead of a dispatch dot call
/// per key), and the weighted V sum keeps its accumulators in vector
/// registers across all keys instead of doing a memory read-modify-write of
/// `out` for every key. Softmax still goes through dispatch. Accumulation
/// over keys stays in key order per lane in the weighted sum; the score dot
/// sums per-lane partials, so scores can differ from the scalar dot in the
/// last ulps.
fn attentionDH(
    comptime DH: usize,
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tq: usize,
    tk: usize,
    d: usize,
    heads: usize,
    causal: bool,
    q_offset: usize,
    scores: []f32,
) void {
    const NV = (DH + 7) / 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(DH)));
    for (0..heads) |h| {
        for (0..tq) |t| {
            const allowed = if (causal) @min(q_offset + t + 1, tk) else tk;
            const sc = scores[0..allowed];
            const qseg = q[t * d + h * DH ..][0..DH];
            // Pre-load Q once; scores accumulate per-lane over the K row.
            var qv: [NV]AttnVec = undefined;
            inline for (0..NV) |b| qv[b] = loadVec8(qseg, b * 8, DH);
            for (0..allowed) |s| {
                const krow = kk[s * d + h * DH ..][0..DH];
                var accv: [NV]AttnVec = undefined;
                inline for (&accv) |*a| a.* = @splat(0);
                inline for (0..NV) |b| accv[b] = @mulAdd(AttnVec, qv[b], loadVec8(krow, b * 8, DH), accv[b]);
                var tot: AttnVec = accv[0];
                inline for (1..NV) |b| tot += accv[b];
                sc[s] = @reduce(.Add, tot) * scale;
            }
            dispatch.softmaxInPlace(sc);
            var acc: [NV]AttnVec = undefined;
            inline for (&acc) |*a| a.* = @splat(0);
            for (0..allowed) |s| {
                const wv: AttnVec = @splat(sc[s]);
                const vs = vv[s * d + h * DH ..][0..DH];
                inline for (0..NV) |b| acc[b] = @mulAdd(AttnVec, wv, loadVec8(vs, b * 8, DH), acc[b]);
            }
            const out_seg = out[t * d + h * DH ..][0..DH];
            inline for (0..NV) |b| storeVec8(out_seg, b * 8, DH, acc[b]);
        }
    }
}

/// Runtime-head-dim fallback (head dims outside the specialized set):
/// the original scalar implementation, unchanged.
fn attentionGeneric(
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tq: usize,
    tk: usize,
    d: usize,
    heads: usize,
    dh: usize,
    causal: bool,
    q_offset: usize,
    scores: []f32,
) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    for (0..heads) |h| {
        for (0..tq) |t| {
            const allowed = if (causal) @min(q_offset + t + 1, tk) else tk;
            const sc = scores[0..allowed];
            const qseg = q[t * d + h * dh ..][0..dh];
            for (0..allowed) |s| {
                sc[s] = dispatch.dotF32(qseg, kk[s * d + h * dh ..][0..dh]) * scale;
            }
            dispatch.softmaxInPlace(sc);
            const out_seg = out[t * d + h * dh ..][0..dh];
            @memset(out_seg, 0);
            for (0..allowed) |s| {
                const w = sc[s];
                const vs = vv[s * d + h * dh ..][0..dh];
                for (0..dh) |j| out_seg[j] += w * vs[j];
            }
        }
    }
}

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
    q_offset: usize,
    scores: []f32,
) void {
    const dh = d / heads;
    switch (dh) {
        16 => attentionDH(16, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        24 => attentionDH(24, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        32 => attentionDH(32, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        36 => attentionDH(36, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        40 => attentionDH(40, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        48 => attentionDH(48, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        52 => attentionDH(52, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        56 => attentionDH(56, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        64 => attentionDH(64, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        72 => attentionDH(72, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        80 => attentionDH(80, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        96 => attentionDH(96, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        128 => attentionDH(128, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        160 => attentionDH(160, out, q, kk, vv, tq, tk, d, heads, causal, q_offset, scores),
        else => attentionGeneric(out, q, kk, vv, tq, tk, d, heads, dh, causal, q_offset, scores),
    }
}

pub fn dbgPrint(comptime fmt: []const u8, args: anytype) void {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    std.debug.print(fmt, args);
}

pub fn argmaxPenalty(logits: []const f32, history: []const u32, penalty: f32) u32 {
    // With a penalty, the naive scan is O(vocab * history). For bounded
    // histories the penalized argmax is the better of (a) the best penalized
    // history token and (b) the best unpenalized non-history token, and (b)
    // is always among the top (history.len + 1) unpenalized logits. That
    // turns the scan into O(vocab + history^2) worst-case, same result.
    if (penalty != 1.0 and history.len != 0 and history.len <= 255) {
        return argmaxPenaltyTopK(logits, history, penalty);
    }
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

fn argmaxPenaltyTopK(logits: []const f32, history: []const u32, penalty: f32) u32 {
    const K = history.len + 1; // <= 256, entries held on the stack
    var top_idx: [256]u32 = undefined;
    var top_val: [256]f32 = undefined;
    var count: usize = 0;
    for (logits, 0..) |val, i| {
        if (val != val) continue; // NaN can never win the strict-> scan
        if (count == K and !(val > top_val[count - 1])) continue;
        var pos: usize = 0;
        while (pos < count and top_val[pos] >= val) pos += 1;
        if (pos >= K) continue;
        const new_count = @min(count + 1, K);
        var j = new_count - 1;
        while (j > pos) : (j -= 1) {
            top_val[j] = top_val[j - 1];
            top_idx[j] = top_idx[j - 1];
        }
        top_val[pos] = val;
        top_idx[pos] = @intCast(i);
        count = new_count;
    }

    // (a) Best penalized history token (penalty applied once per token).
    var a_idx: u32 = 0;
    var a_val: f32 = -std.math.inf(f32);
    var a_found = false;
    for (history) |tok| {
        if (tok >= logits.len) continue;
        const lv = logits[tok];
        const pv = if (lv >= 0) lv / penalty else lv * penalty;
        if (pv > a_val or (pv == a_val and a_found and tok < a_idx)) {
            a_val = pv;
            a_idx = tok;
            a_found = true;
        }
    }

    // (b) Best unpenalized non-history token: first top-K entry (descending
    // value, ascending index on ties) that is not in history.
    var b_idx: u32 = 0;
    var b_val: f32 = -std.math.inf(f32);
    var b_found = false;
    for (top_idx[0..count], 0..) |idx, e| {
        var in_hist = false;
        for (history) |h| {
            if (h == idx) {
                in_hist = true;
                break;
            }
        }
        if (!in_hist) {
            b_idx = idx;
            b_val = top_val[e];
            b_found = true;
            break;
        }
    }

    // Merge with the original scan's semantics: strictly-greater wins, ties
    // go to the smaller index, and nothing beats the -inf initial best
    // (so an all-(-inf/NaN) logit row still returns 0).
    if (a_found and b_found) {
        if (a_val > b_val or (a_val == b_val and a_idx < b_idx)) return a_idx;
        return b_idx;
    }
    if (a_found) return a_idx;
    if (b_found and b_val > -std.math.inf(f32)) return b_idx;
    return 0;
}

pub fn applyNoRepeatNgram(logits: []f32, history: []const u32, ngram: u32) void {
    if (ngram == 0 or history.len < ngram) return;
    const n: usize = @intCast(ngram);
    const prefix = history[history.len - n + 1 ..];
    var i: usize = 0;
    while (i + n <= history.len) : (i += 1) {
        if (std.mem.eql(u32, history[i..][0 .. n - 1], prefix)) {
            const banned = history[i + n - 1];
            if (banned < logits.len) logits[banned] = -std.math.inf(f32);
        }
    }
}

pub fn isDegenerateLoop(history: []const u32) bool {
    if (history.len < 12) return false;
    const tail = history[history.len - 12 ..];
    for (1..5) |p| {
        var ok = true;
        for (p..12) |i| {
            if (tail[i] != tail[i - p]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

/// Token trie for hotword (contextual biasing) decoding.
pub const HotwordTrie = struct {
    edges: []const Edge,
    starts: []const u32,
    depths: []const u32,

    pub const Edge = struct { tok: u32, child: u32 };

    pub fn build(alloc: std.mem.Allocator, seqs: []const []const u32) LoadError!HotwordTrie {
        var nodes: std.ArrayList(std.ArrayList(Edge)) = .empty;
        defer nodes.deinit(alloc);
        nodes.append(alloc, .empty) catch return error.OutOfMemory;
        for (seqs) |seq| {
            var cur: usize = 0;
            for (seq) |tok| {
                var found: ?u32 = null;
                for (nodes.items[cur].items) |e| {
                    if (e.tok == tok) {
                        found = e.child;
                        break;
                    }
                }
                if (found) |ch| {
                    cur = ch;
                    continue;
                }
                nodes.append(alloc, .empty) catch return error.OutOfMemory;
                const nid: u32 = @intCast(nodes.items.len - 1);
                nodes.items[cur].append(alloc, .{ .tok = tok, .child = nid }) catch return error.OutOfMemory;
                cur = nid;
            }
        }
        const depths = alloc.alloc(u32, nodes.items.len) catch return error.OutOfMemory;
        depths[0] = 0;
        {
            var qi: usize = 0;
            while (qi < nodes.items.len) : (qi += 1) {
                for (nodes.items[qi].items) |e| depths[e.child] = depths[qi] + 1;
            }
        }
        const starts = alloc.alloc(u32, nodes.items.len + 1) catch return error.OutOfMemory;
        var total: u32 = 0;
        for (nodes.items, 0..) |n, i| {
            starts[i] = total;
            total += @intCast(n.items.len);
        }
        starts[nodes.items.len] = total;
        const edges = alloc.alloc(Edge, total) catch return error.OutOfMemory;
        var k: usize = 0;
        for (nodes.items) |n| {
            for (n.items) |e| {
                edges[k] = e;
                k += 1;
            }
        }
        return .{ .edges = edges, .starts = starts, .depths = depths };
    }

    pub fn edgesOf(self: HotwordTrie, node: u32) []const Edge {
        if (node + 1 >= self.starts.len) return &.{};
        return self.edges[self.starts[node]..self.starts[node + 1]];
    }

    /// Add `amount` to the logits of every token that continues the longest
    /// matched prefix (boosting shorter suffixes too would repeat the first
    /// token of a hotword forever in greedy decoding).
    pub fn boost(self: HotwordTrie, active: []const u32, logits: []f32, amount: f32) void {
        if (amount == 0) return;
        var deepest: u32 = 0;
        for (active) |n| {
            if (n < self.depths.len) deepest = @max(deepest, self.depths[n]);
        }
        for (active) |n| {
            if (n >= self.depths.len or self.depths[n] != deepest) continue;
            for (self.edgesOf(n)) |e| {
                if (e.tok < logits.len) logits[e.tok] += amount;
            }
        }
    }

    /// Update the active node set after emitting `tok`. `out` must hold at
    /// least active.len + 1 entries; returns the new length.
    pub fn advance(self: HotwordTrie, active: []const u32, tok: u32, out: []u32) usize {
        out[0] = 0;
        var n: usize = 1;
        for (active) |nd| {
            for (self.edgesOf(nd)) |e| {
                if (e.tok == tok and n < out.len) {
                    out[n] = e.child;
                    n += 1;
                }
            }
        }
        return n;
    }
};

pub fn isEos(eos_ids: []const u32, id: u32) bool {
    for (eos_ids) |e| if (e == id) return true;
    return false;
}

test "attention matches scalar reference for specialized and generic head dims" {
    const alloc = std.testing.allocator;
    const Case = struct { tq: usize, tk: usize, d: usize, heads: usize, causal: bool, q_offset: usize };
    const cases = [_]Case{
        .{ .tq = 3, .tk = 6, .d = 72, .heads = 2, .causal = true, .q_offset = 2 }, // dh 36
        .{ .tq = 3, .tk = 6, .d = 72, .heads = 2, .causal = false, .q_offset = 0 }, // dh 36
        .{ .tq = 2, .tk = 5, .d = 104, .heads = 2, .causal = false, .q_offset = 0 }, // dh 52
        .{ .tq = 2, .tk = 5, .d = 128, .heads = 2, .causal = true, .q_offset = 1 }, // dh 64
        .{ .tq = 2, .tk = 5, .d = 100, .heads = 4, .causal = true, .q_offset = 1 }, // dh 25, generic path
    };
    for (cases) |c| {
        const dh = c.d / c.heads;
        const q = try alloc.alloc(f32, c.tq * c.d);
        defer alloc.free(q);
        const kk = try alloc.alloc(f32, c.tk * c.d);
        defer alloc.free(kk);
        const vv = try alloc.alloc(f32, c.tk * c.d);
        defer alloc.free(vv);
        const out = try alloc.alloc(f32, c.tq * c.d);
        defer alloc.free(out);
        const scores = try alloc.alloc(f32, c.tk);
        defer alloc.free(scores);
        for (q, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
        for (kk, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.53);
        for (vv, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.71 + 1.0);
        attention(out, q, kk, vv, c.tq, c.tk, c.d, c.heads, c.causal, c.q_offset, scores);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        for (0..c.heads) |h| {
            for (0..c.tq) |t| {
                const allowed = if (c.causal) @min(c.q_offset + t + 1, c.tk) else c.tk;
                var sc: [16]f32 = undefined;
                var mx: f32 = -std.math.inf(f32);
                for (0..allowed) |s| {
                    var acc: f32 = 0;
                    for (0..dh) |j| acc += q[t * c.d + h * dh + j] * kk[s * c.d + h * dh + j];
                    sc[s] = acc * scale;
                    mx = @max(mx, sc[s]);
                }
                var sum: f32 = 0;
                for (0..allowed) |s| {
                    sc[s] = @exp(sc[s] - mx);
                    sum += sc[s];
                }
                for (0..dh) |j| {
                    var acc: f32 = 0;
                    for (0..allowed) |s| acc += (sc[s] / sum) * vv[s * c.d + h * dh + j];
                    try std.testing.expectApproxEqAbs(acc, out[t * c.d + h * dh + j], 1e-4);
                }
            }
        }
    }
}

test "generationNewTokenCap honours max_length unless max_new_tokens is explicit" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 224), generationNewTokenCap(.{}, 4));
    try t.expectEqual(@as(usize, 444), generationNewTokenCap(.{ .max_new_tokens = 500, .max_length = 448 }, 4));
    try t.expectEqual(@as(usize, 100), generationNewTokenCap(.{ .max_new_tokens = 100, .max_length = 448 }, 4));
    try t.expectEqual(@as(usize, 500), generationNewTokenCap(.{ .max_new_tokens = 500, .max_length = 448, .max_new_tokens_explicit = true }, 4));
    try t.expectEqual(@as(usize, 0), generationNewTokenCap(.{ .max_length = 4 }, 4));
    try t.expectEqual(@as(usize, 0), generationNewTokenCap(.{ .max_length = 3 }, 4));
}

test "argmaxPenalty with penalty" {
    // Penalized leader ties a later token: smaller index wins.
    try std.testing.expectEqual(@as(u32, 1), argmaxPenalty(&.{ 1, 10, 5, -2, 3 }, &.{1}, 2.0));
    // Both leaders penalized below an unpenalized token.
    try std.testing.expectEqual(@as(u32, 4), argmaxPenalty(&.{ 1, 10, 5, -2, 3 }, &.{ 1, 2 }, 4.0));
    // Tie where the penalized token has the larger index.
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalty(&.{ 5, 10 }, &.{1}, 2.0));
    // Negative logits are multiplied by the penalty.
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalty(&.{ -1, -10, -3 }, &.{0}, 2.0));
    try std.testing.expectEqual(@as(u32, 2), argmaxPenalty(&.{ -5, -1, -3 }, &.{1}, 4.0));
    // Duplicates in history penalize once; out-of-range tokens are ignored.
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalty(&.{ 1, 2 }, &.{ 9, 9, 1, 1 }, 4.0));
    // All -inf and empty logits return 0, as the naive scan does.
    const ninf = -std.math.inf(f32);
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalty(&.{ ninf, ninf }, &.{1}, 2.0));
    try std.testing.expectEqual(@as(u32, 0), argmaxPenalty(&.{}, &.{1}, 2.0));
    // Long-history fallback (>255) still penalizes correctly.
    var hist: [300]u32 = @splat(7);
    try std.testing.expectEqual(@as(u32, 6), argmaxPenalty(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, hist[0..], 2.0));
    _ = &hist;
}

test "isDegenerateLoop" {
    try std.testing.expect(!isDegenerateLoop(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }));
    try std.testing.expect(isDegenerateLoop(&.{ 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2 }));
    try std.testing.expect(!isDegenerateLoop(&.{ 9, 9, 9, 9, 1, 2, 1, 2, 1, 2, 1, 2 }));
    try std.testing.expect(isDegenerateLoop(&.{ 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5 }));
    try std.testing.expect(isDegenerateLoop(&.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3 }));
    try std.testing.expect(!isDegenerateLoop(&.{ 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5 }));
    try std.testing.expect(!isDegenerateLoop(&.{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2 }));
    try std.testing.expect(!isDegenerateLoop(&.{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1 }));
    try std.testing.expect(!isDegenerateLoop(&.{ 9, 8, 7, 6, 5, 4, 3, 2, 1, 2, 2 }));
}

test "hotword trie biases the longest matched prefix" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const seqs = [_][]const u32{ &.{ 5, 6 }, &.{ 7, 6 } };
    const trie = try HotwordTrie.build(a, &seqs);
    var logits: [8]f32 = @splat(0);
    var active: [8]u32 = undefined;
    var next: [8]u32 = undefined;
    active[0] = 0;
    var len: usize = 1;
    trie.boost(active[0..len], &logits, 3.0);
    try std.testing.expectEqual(@as(f32, 3), logits[5]);
    try std.testing.expectEqual(@as(f32, 3), logits[7]);
    try std.testing.expectEqual(@as(f32, 0), logits[6]);
    len = trie.advance(active[0..len], 5, next[0..]);
    @memcpy(active[0..len], next[0..len]);
    @memset(logits[0..], 0);
    trie.boost(active[0..len], &logits, 3.0);
    try std.testing.expectEqual(@as(f32, 0), logits[5]);
    try std.testing.expectEqual(@as(f32, 0), logits[7]);
    try std.testing.expectEqual(@as(f32, 3), logits[6]);
}
