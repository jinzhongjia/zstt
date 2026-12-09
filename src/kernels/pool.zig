const std = @import("std");
const builtin = @import("builtin");

pub const supports_threads: bool = blk: {
    if (builtin.single_threaded) break :blk false;
    break :blk switch (builtin.os.tag) {
        .freestanding, .wasi => false,
        else => true,
    };
};

pub fn cpuCount() usize {
    if (!supports_threads) return 1;
    return std.Thread.getCpuCount() catch 1;
}

pub fn pcoreCountForFreqs(freqs: []const u32, logical: usize) usize {
    if (logical == 0 or freqs.len != logical) return logical;
    var max_f: u32 = 0;
    for (freqs) |f| max_f = @max(max_f, f);
    if (max_f == 0) return logical;
    var top: usize = 0;
    var second: u32 = 0;
    var distinct: usize = 0;
    for (freqs) |f| {
        if (f == max_f) {
            top += 1;
        } else if (f > second) {
            second = f;
        }
    }
    var seen: [64]u32 = undefined;
    var n_seen: usize = 0;
    for (freqs) |f| {
        var found = false;
        for (seen[0..n_seen]) |s| if (s == f) {
            found = true;
            break;
        };
        if (!found and n_seen < seen.len) {
            seen[n_seen] = f;
            n_seen += 1;
        }
    }
    distinct = n_seen;
    if (top < 4 or top >= logical) return logical;
    if (distinct >= 3) return top;
    if (second > 0 and @as(u64, second) * 10 <= @as(u64, max_f) * 9) return top;
    return logical;
}

var dt_state = std.atomic.Value(u8).init(0);
var dt_value = std.atomic.Value(usize).init(0);

pub fn defaultThreads() usize {
    if (dt_state.load(.acquire) == 1) return dt_value.load(.monotonic);
    const v = computeDefaultThreads();
    dt_value.store(v, .monotonic);
    dt_state.store(1, .release);
    return v;
}

fn computeDefaultThreads() usize {
    const logical = cpuCount();
    if (comptime builtin.os.tag != .linux) return logical;
    if (logical < 4 or logical > 1024) return logical;
    var threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    var freqs_buf: [1024]u32 = undefined;
    var n: usize = 0;
    while (n < logical) : (n += 1) {
        var path_buf: [80]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "/sys/devices/system/cpu/cpu{d}/cpufreq/cpuinfo_max_freq", .{n}) catch return logical;
        const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return logical;
        var buf: [32]u8 = undefined;
        const nr = file.readPositionalAll(io, &buf, 0) catch {
            file.close(io);
            return logical;
        };
        file.close(io);
        if (nr == 0) return logical;
        freqs_buf[n] = std.fmt.parseInt(u32, std.mem.trim(u8, buf[0..nr], " \t\r\n"), 10) catch return logical;
    }
    return pcoreCountForFreqs(freqs_buf[0..logical], logical);
}

fn Worker(comptime Ctx: type) type {
    return struct {
        ctx: *Ctx,
        n: usize,
        block: usize,
        next: *std.atomic.Value(usize),
        row_fn: *const fn (*Ctx, usize) void,
        fn run(self: *@This()) void {
            while (true) {
                const start = self.next.fetchAdd(self.block, .monotonic);
                if (start >= self.n) break;
                const end = @min(start + self.block, self.n);
                var i = start;
                while (i < end) : (i += 1) self.row_fn(self.ctx, i);
            }
        }
    };
}

pub fn parRows(comptime Ctx: type, ctx: *Ctx, n: usize, threads: usize, comptime row_fn: anytype) void {
    var want = threads;
    if (want == 0) want = defaultThreads();
    if (!supports_threads or want <= 1 or n == 0) {
        for (0..n) |i| row_fn(ctx, i);
        return;
    }
    if (want > n) want = n;
    const block = @max(1, (n + want * 4 - 1) / (want * 4));
    var next = std.atomic.Value(usize).init(0);
    const W = Worker(Ctx);
    const row_ptr: *const fn (*Ctx, usize) void = row_fn;
    var workers: std.ArrayList(W) = .empty;
    defer workers.deinit(std.heap.page_allocator);
    var handles: std.ArrayList(std.Thread) = .empty;
    defer handles.deinit(std.heap.page_allocator);
    workers.ensureTotalCapacity(std.heap.page_allocator, want - 1) catch {
        for (0..n) |i| row_fn(ctx, i);
        return;
    };
    handles.ensureTotalCapacity(std.heap.page_allocator, want - 1) catch {
        for (0..n) |i| row_fn(ctx, i);
        return;
    };
    var w = W{ .ctx = ctx, .n = n, .block = block, .next = &next, .row_fn = row_ptr };
    var t: usize = 1;
    while (t < want) : (t += 1) {
        workers.append(std.heap.page_allocator, .{ .ctx = ctx, .n = n, .block = block, .next = &next, .row_fn = row_ptr }) catch break;
        const ti = workers.items.len - 1;
        const h = std.Thread.spawn(.{}, W.run, .{&workers.items[ti]}) catch break;
        handles.append(std.heap.page_allocator, h) catch {
            h.join();
            break;
        };
    }
    w.run();
    for (handles.items) |h| h.join();
}

test "pcoreCountForFreqs" {
    try std.testing.expectEqual(@as(usize, 8), pcoreCountForFreqs(&.{ 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000 }, 8));
    try std.testing.expectEqual(@as(usize, 8), pcoreCountForFreqs(&.{ 5800, 5800, 5600, 5600, 5600, 5600, 5600, 5600 }, 8));
    try std.testing.expectEqual(@as(usize, 6), pcoreCountForFreqs(&.{ 6500, 6500, 6500, 6500, 6500, 6500, 6200, 6200, 6200, 6200, 6200, 6200, 6200, 6200, 2500, 2500 }, 16));
    try std.testing.expectEqual(@as(usize, 6), pcoreCountForFreqs(&.{ 5100, 5100, 5100, 5100, 5100, 5100, 3900, 3900, 3900, 3900, 3900, 3900, 3900, 3900, 3900, 3900 }, 16));
    try std.testing.expectEqual(@as(usize, 16), pcoreCountForFreqs(&.{ 6500, 6500, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000, 5000 }, 16));
    try std.testing.expectEqual(@as(usize, 3), pcoreCountForFreqs(&.{ 6500, 6500 }, 3));
    try std.testing.expectEqual(@as(usize, 4), pcoreCountForFreqs(&.{ 6500, 6500, 6500 }, 4));
}

test "parRows determinism" {
    const C = struct {
        out: []f32,
        fn row(ctx: *@This(), i: usize) void {
            ctx.out[i] = @as(f32, @floatFromInt(i * i));
        }
    };
    var out1: [100]f32 = undefined;
    var out4: [100]f32 = undefined;
    var c1 = C{ .out = out1[0..] };
    parRows(C, &c1, 100, 1, C.row);
    var c4 = C{ .out = out4[0..] };
    parRows(C, &c4, 100, 4, C.row);
    try std.testing.expectEqualSlices(f32, out1[0..], out4[0..]);
}
