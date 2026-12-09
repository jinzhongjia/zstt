const std = @import("std");
const dt = @import("../loader/dtype.zig");
const st = @import("../loader/safetensors.zig");
const dispatch = @import("../kernels/dispatch.zig");

pub const LoadError = dt.LoadError;

pub const DecodeParams = struct {
    max_new_tokens: u32 = 224,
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

const AttnParCtx = struct {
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
    scores_all: []f32,
    chunk: usize,
};

fn attnParRow(ctx: *AttnParCtx, t: usize) void {
    const dh = ctx.d / ctx.heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
    const slot = if (ctx.chunk == 0) 0 else t / ctx.chunk;
    const allowed = if (ctx.causal) @min(ctx.q_offset + t + 1, ctx.tk) else ctx.tk;
    const sc = ctx.scores_all[slot * ctx.tk ..][0..allowed];
    for (0..ctx.heads) |h| {
        for (0..allowed) |s| {
            sc[s] = dispatch.dotF32(ctx.q[t * ctx.d + h * dh ..][0..dh], ctx.kk[s * ctx.d + h * dh ..][0..dh]) * scale;
        }
        dispatch.softmaxInPlace(sc);
        const out_seg = ctx.out[(t * ctx.d + h * dh) ..][0..dh];
        @memset(out_seg, 0);
        for (0..allowed) |s| {
            const w = sc[s];
            const vs = ctx.vv[s * ctx.d + h * dh ..][0..dh];
            for (0..dh) |j| out_seg[j] += w * vs[j];
        }
    }
}

pub fn attentionPar(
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
    threads: u32,
    scores_all: []f32,
) void {
    var want: usize = threads;
    if (want == 0) want = @import("../kernels/pool.zig").defaultThreads();
    if (want > tq) want = @max(tq, 1);
    const chunk = (tq + want - 1) / @max(want, 1);
    var ctx = AttnParCtx{
        .out = out, .q = q, .kk = kk, .vv = vv, .tq = tq, .tk = tk, .d = d,
        .heads = heads, .causal = causal, .q_offset = q_offset,
        .scores_all = scores_all, .chunk = chunk,
    };
    @import("../kernels/pool.zig").parRows(AttnParCtx, &ctx, tq, threads, attnParRow);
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
        if (std.mem.eql(u32, history[i..][0..n - 1], prefix)) {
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
