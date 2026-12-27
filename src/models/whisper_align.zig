//! Word-level timestamps for Whisper via cross-attention alignment
//! (the openai/whisper `find_alignment` recipe): normalise the cross-attention
//! weights of the checkpoint's alignment heads, median-filter along time,
//! average over heads, run DTW, and read token start times off the path.
//!
//! Everything here is pure (no model state) so it can be unit tested with
//! synthetic attention matrices.
const std = @import("std");

/// Seconds per encoder frame (30 s audio -> 1500 frames).
pub const frame_seconds: f32 = 0.02;
pub const median_width: usize = 7;

pub const Word = struct {
    text: []const u8,
    start: f32,
    end: f32,
};

pub const Segment = struct {
    text: []const u8,
    start: f32,
    end: f32,
};

/// One decoded text unit: the tokens that together form valid UTF-8.
pub const Unit = struct {
    text: []const u8,
    n_tokens: u32,
};

pub const WordSpan = struct {
    text: []const u8,
    /// Index range [tok_start, tok_end) into the text tokens.
    tok_start: u32,
    tok_end: u32,
};

fn isCjk(cp: u21) bool {
    return (cp >= 0x3040 and cp <= 0x30FF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0x0E00 and cp <= 0x0E7F) or
        (cp >= 0x20000 and cp <= 0x2FFFF);
}

fn firstCodepoint(s: []const u8) ?u21 {
    if (s.len == 0) return null;
    const l = std.unicode.utf8ByteSequenceLength(s[0]) catch return null;
    if (l > s.len) return null;
    return std.unicode.utf8Decode(s[0..l]) catch null;
}

fn startsNewWord(text: []const u8) bool {
    if (text.len == 0) return false;
    if (text[0] == ' ') return true;
    if (firstCodepoint(text)) |cp| return isCjk(cp);
    return false;
}

/// Group decoded units into words. A word starts at a unit with a leading
/// space, or at any CJK/Thai character (those scripts have no spaces, so
/// each character is its own word); punctuation and empty (special) units
/// attach to the previous word.
pub fn groupWords(alloc: std.mem.Allocator, units: []const Unit) ![]WordSpan {
    var out: std.ArrayList(WordSpan) = .empty;
    errdefer out.deinit(alloc);
    var tok: u32 = 0;
    var cur_start: u32 = 0;
    var cur_text: std.ArrayList(u8) = .empty;
    defer cur_text.deinit(alloc);
    var have = false;
    for (units) |u| {
        if (have and startsNewWord(u.text)) {
            try out.append(alloc, .{ .text = try alloc.dupe(u8, std.mem.trim(u8, cur_text.items, " ")), .tok_start = cur_start, .tok_end = tok });
            cur_text.clearRetainingCapacity();
            cur_start = tok;
        }
        have = true;
        try cur_text.appendSlice(alloc, u.text);
        tok += u.n_tokens;
    }
    if (have) try out.append(alloc, .{ .text = try alloc.dupe(u8, std.mem.trim(u8, cur_text.items, " ")), .tok_start = cur_start, .tok_end = tok });
    return out.toOwnedSlice(alloc);
}

/// Median filter of odd `width` along each row of a [rows x cols] matrix,
/// reflecting at the edges (matches torch `F.pad(mode="reflect")`).
pub fn medianFilterRows(alloc: std.mem.Allocator, data: []f32, rows: usize, cols: usize, width: usize) !void {
    if (cols < 2 or width < 2) return;
    const pad = width / 2;
    const tmp = try alloc.alloc(f32, cols);
    defer alloc.free(tmp);
    const win = try alloc.alloc(f32, width);
    defer alloc.free(win);
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        @memcpy(tmp, row);
        for (0..cols) |c| {
            for (0..width) |k| {
                var idx: isize = @as(isize, @intCast(c)) + @as(isize, @intCast(k)) - @as(isize, @intCast(pad));
                const n: isize = @intCast(cols);
                // Reflect (without repeating the edge sample); fall back to
                // clamping when the row is shorter than the window.
                if (idx < 0) idx = -idx;
                if (idx >= n) idx = 2 * (n - 1) - idx;
                idx = std.math.clamp(idx, 0, n - 1);
                win[k] = tmp[@intCast(idx)];
            }
            std.mem.sort(f32, win, {}, std.sort.asc(f32));
            row[c] = win[pad];
        }
    }
}

pub const Path = struct {
    text_idx: []usize,
    time_idx: []usize,
};

/// Dynamic time warping over a [n x m] cost matrix (row-major). Returns the
/// monotonic path from (0,0) to (n-1,m-1) as parallel index arrays.
pub fn dtw(alloc: std.mem.Allocator, cost: []const f32, n: usize, m: usize) !Path {
    std.debug.assert(cost.len == n * m);
    const w = m + 1;
    const acc = try alloc.alloc(f32, (n + 1) * w);
    defer alloc.free(acc);
    const trace = try alloc.alloc(u8, (n + 1) * w);
    defer alloc.free(trace);
    @memset(acc, std.math.inf(f32));
    @memset(trace, 0);
    acc[0] = 0;
    for (1..n + 1) |i| {
        for (1..m + 1) |j| {
            const c0 = acc[(i - 1) * w + (j - 1)];
            const c1 = acc[(i - 1) * w + j];
            const c2 = acc[i * w + (j - 1)];
            var best = c0;
            var t: u8 = 0;
            if (c1 < best) {
                best = c1;
                t = 1;
            }
            if (c2 < best) {
                best = c2;
                t = 2;
            }
            acc[i * w + j] = cost[(i - 1) * m + (j - 1)] + best;
            trace[i * w + j] = t;
        }
    }
    var ti: std.ArrayList(usize) = .empty;
    errdefer ti.deinit(alloc);
    var tj: std.ArrayList(usize) = .empty;
    errdefer tj.deinit(alloc);
    var i = n;
    var j = m;
    while (i > 0 or j > 0) {
        try ti.append(alloc, if (i > 0) i - 1 else 0);
        try tj.append(alloc, if (j > 0) j - 1 else 0);
        if (i == 0) {
            j -= 1;
            continue;
        }
        if (j == 0) {
            i -= 1;
            continue;
        }
        switch (trace[i * w + j]) {
            0 => {
                i -= 1;
                j -= 1;
            },
            1 => i -= 1,
            else => j -= 1,
        }
    }
    std.mem.reverse(usize, ti.items);
    std.mem.reverse(usize, tj.items);
    return .{ .text_idx = try ti.toOwnedSlice(alloc), .time_idx = try tj.toOwnedSlice(alloc) };
}

/// Per-row start time (seconds) from attention `weights` laid out as
/// [heads][rows][cols] (modified in place). Row r is the decoder query that
/// predicts text token r, so the result[r] is the start of token r. Callers
/// pass rows = n_tokens + 1 (the extra row predicts EOT); result[n_tokens]
/// is therefore the end of the last token (openai/whisper semantics).
pub fn rowStartTimes(alloc: std.mem.Allocator, weights: []f32, heads: usize, rows: usize, cols: usize) ![]f32 {
    std.debug.assert(weights.len == heads * rows * cols);
    // Normalise each head over the token axis, per column.
    for (0..heads) |h| {
        const hw = weights[h * rows * cols ..][0 .. rows * cols];
        for (0..cols) |c| {
            var mean: f32 = 0;
            for (0..rows) |r| mean += hw[r * cols + c];
            mean /= @floatFromInt(rows);
            var v: f32 = 0;
            for (0..rows) |r| {
                const dlt = hw[r * cols + c] - mean;
                v += dlt * dlt;
            }
            var sd = @sqrt(v / @as(f32, @floatFromInt(rows)));
            if (sd < 1e-6) sd = 1;
            for (0..rows) |r| hw[r * cols + c] = (hw[r * cols + c] - mean) / sd;
        }
        try medianFilterRows(alloc, hw, rows, cols, median_width);
    }
    const avg = try alloc.alloc(f32, rows * cols);
    defer alloc.free(avg);
    @memset(avg, 0);
    for (0..heads) |h| {
        const hw = weights[h * rows * cols ..][0 .. rows * cols];
        for (avg, hw) |*a, x| a.* += -x / @as(f32, @floatFromInt(heads));
    }
    const path = try dtw(alloc, avg, rows, cols);
    defer alloc.free(path.text_idx);
    defer alloc.free(path.time_idx);
    const out = try alloc.alloc(f32, rows);
    @memset(out, 0);
    var seen: usize = 0; // rows already entered
    for (path.text_idx, path.time_idx) |ti, tj| {
        if (ti == seen) {
            out[ti] = @as(f32, @floatFromInt(tj)) * frame_seconds;
            seen += 1;
        }
    }
    return out;
}

/// Combine word spans with per-row start times into timed words. `starts`
/// has n_tokens + 1 entries (see rowStartTimes). `offset` is added to every
/// time (chunk start in the full recording).
pub fn timedWords(alloc: std.mem.Allocator, spans: []const WordSpan, starts: []const f32, offset: f32) ![]Word {
    const out = try alloc.alloc(Word, spans.len);
    for (spans, 0..) |s, i| {
        const a = starts[@min(s.tok_start, starts.len - 1)];
        var b = starts[@min(s.tok_end, starts.len - 1)];
        if (b < a) b = a;
        out[i] = .{ .text = s.text, .start = offset + a, .end = offset + b };
    }
    return out;
}

/// Join per-chunk results into one timeline. Words are already offset.
pub fn concatWords(alloc: std.mem.Allocator, chunks: []const []const Word) ![]Word {
    var out: std.ArrayList(Word) = .empty;
    errdefer out.deinit(alloc);
    var last_end: f32 = 0;
    for (chunks) |c| {
        for (c) |w| {
            // Keep the timeline monotonic across chunk seams.
            var x = w;
            if (x.start < last_end) x.start = last_end;
            if (x.end < x.start) x.end = x.start;
            last_end = x.end;
            try out.append(alloc, x);
        }
    }
    return out.toOwnedSlice(alloc);
}

fn seconds(n: usize, rate: usize) f32 {
    return @as(f32, @floatFromInt(n)) / @as(f32, @floatFromInt(rate));
}

/// Seconds for a sample index at 16 kHz.
pub fn samplesToSeconds(n: usize) f32 {
    return seconds(n, 16000);
}

test "dtw follows a diagonal ramp" {
    const a = std.testing.allocator;
    // 3 tokens over 6 frames; cost is low where token i attends frames 2i,2i+1.
    var cost: [18]f32 = @splat(1);
    for (0..3) |i| {
        cost[i * 6 + 2 * i] = -1;
        cost[i * 6 + 2 * i + 1] = -1;
    }
    const p = try dtw(a, &cost, 3, 6);
    defer a.free(p.text_idx);
    defer a.free(p.time_idx);
    try std.testing.expectEqual(@as(usize, 0), p.text_idx[0]);
    try std.testing.expectEqual(@as(usize, 2), p.text_idx[p.text_idx.len - 1]);
    try std.testing.expectEqual(@as(usize, 5), p.time_idx[p.time_idx.len - 1]);
    for (1..p.text_idx.len) |k| {
        try std.testing.expect(p.text_idx[k] >= p.text_idx[k - 1]);
        try std.testing.expect(p.time_idx[k] >= p.time_idx[k - 1]);
    }
}

test "median filter removes a spike and reflects edges" {
    const a = std.testing.allocator;
    var row = [_]f32{ 0, 0, 9, 0, 0, 0, 0, 5 };
    try medianFilterRows(a, &row, 1, row.len, 3);
    try std.testing.expectEqual(@as(f32, 0), row[2]);
    try std.testing.expectEqual(@as(f32, 0), row[7]);
}

test "rowStartTimes recovers token boundaries from synthetic attention" {
    const a = std.testing.allocator;
    // 4 tokens + 1 extra row = 5 rows over 40 frames; token r owns frames [8r, 8r+8).
    const rows = 5;
    const cols = 40;
    const heads = 2;
    var w = try a.alloc(f32, heads * rows * cols);
    defer a.free(w);
    @memset(w, 0.001);
    for (0..heads) |h| {
        for (0..rows) |r| {
            for (0..8) |k| {
                const c = r * 8 + k;
                if (c < cols) w[h * rows * cols + r * cols + c] = 0.9;
            }
        }
    }
    const t = try rowStartTimes(a, w, heads, rows, cols);
    defer a.free(t);
    for (0..rows) |r| {
        const want = @as(f32, @floatFromInt(r * 8)) * frame_seconds;
        try std.testing.expectApproxEqAbs(want, t[r], 3 * frame_seconds);
    }
}

test "groupWords splits on spaces, keeps punctuation, splits CJK per character" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const units = [_]Unit{
        .{ .text = " Hello", .n_tokens = 1 },
        .{ .text = ",", .n_tokens = 1 },
        .{ .text = " wor", .n_tokens = 1 },
        .{ .text = "ld", .n_tokens = 1 },
        .{ .text = ".", .n_tokens = 1 },
    };
    const w = try groupWords(aa, &units);
    try std.testing.expectEqual(@as(usize, 2), w.len);
    try std.testing.expectEqualStrings("Hello,", w[0].text);
    try std.testing.expectEqual(@as(u32, 0), w[0].tok_start);
    try std.testing.expectEqual(@as(u32, 2), w[0].tok_end);
    try std.testing.expectEqualStrings("world.", w[1].text);
    try std.testing.expectEqual(@as(u32, 5), w[1].tok_end);

    const zh = [_]Unit{
        .{ .text = "你", .n_tokens = 2 },
        .{ .text = "好", .n_tokens = 1 },
        .{ .text = "，", .n_tokens = 1 },
    };
    const wz = try groupWords(aa, &zh);
    try std.testing.expectEqual(@as(usize, 2), wz.len);
    try std.testing.expectEqualStrings("好，", wz[1].text);
    try std.testing.expectEqual(@as(u32, 2), wz[1].tok_start);
}

test "timedWords applies chunk offset and concatWords keeps the timeline monotonic" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const spans = [_]WordSpan{
        .{ .text = "a", .tok_start = 0, .tok_end = 1 },
        .{ .text = "b", .tok_start = 1, .tok_end = 2 },
    };
    const starts = [_]f32{ 0.0, 0.5, 1.0 };
    const c0 = try timedWords(aa, &spans, &starts, 0);
    const c1 = try timedWords(aa, &spans, &starts, 29.9);
    try std.testing.expectApproxEqAbs(@as(f32, 30.4), c1[1].start, 1e-4);
    const all = try concatWords(aa, &.{ c0, c1 });
    try std.testing.expectEqual(@as(usize, 4), all.len);
    for (1..all.len) |i| try std.testing.expect(all[i].start >= all[i - 1].end);
    // a second chunk that starts before the previous one ended is clamped
    const c2 = try timedWords(aa, &spans, &starts, 0.5);
    const all2 = try concatWords(aa, &.{ c0, c2 });
    try std.testing.expect(all2[2].start >= all2[1].end);
}
