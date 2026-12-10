const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const dispatch = @import("../kernels/dispatch.zig");

pub const LoadError = dt.LoadError;

pub const DecodeParams = struct {
    max_new_tokens: u32 = 224,
    hotword_seqs: []const []const u32 = &.{},
    hotword_boost: f32 = 0,
    eos_ids: []const u32 = &.{},
    suppress_ids: []const u32 = &.{},
    begin_suppress_ids: []const u32 = &.{},
    repetition_penalty: f32 = 1.0,
    no_repeat_ngram: u32 = 0,
    threads: u32 = 0,
    debug_dump: bool = false,
    io: ?std.Io = null,
};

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

pub fn dbgPrint(comptime fmt: []const u8, args: anytype) void {
    if (comptime @import("builtin").os.tag == .freestanding) return;
    std.debug.print(fmt, args);
}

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
