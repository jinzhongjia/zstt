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
    if (want == 0) want = cpuCount();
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
