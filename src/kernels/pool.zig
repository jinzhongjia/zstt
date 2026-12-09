//! 行级并行助手：按行区间切分，每行内部顺序固定 → 与线程数无关的确定性。
//! 不支持线程的目标（freestanding / wasi 单线程 / spawn 失败）自动退化顺序执行。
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
        start: usize,
        end: usize,
        row_fn: *const fn (*Ctx, usize) void,
        fn run(self: *@This()) void {
            var i = self.start;
            while (i < self.end) : (i += 1) self.row_fn(self.ctx, i);
        }
    };
}

/// 对 0..n 行并行调用 row_fn(ctx, row)。线程数由调用方传入（0 = 自动）。
pub fn parRows(comptime Ctx: type, ctx: *Ctx, n: usize, threads: usize, comptime row_fn: anytype) void {
    var want = threads;
    if (want == 0) want = cpuCount();
    if (!supports_threads or want <= 1 or n < 8) {
        for (0..n) |i| row_fn(ctx, i);
        return;
    }
    if (want > n) want = n;
    const W = Worker(Ctx);
    const row_ptr: *const fn (*Ctx, usize) void = row_fn;
    var workers: std.ArrayList(W) = .empty;
    defer workers.deinit(std.heap.page_allocator);
    var handles: std.ArrayList(std.Thread) = .empty;
    defer handles.deinit(std.heap.page_allocator);
    const chunk = (n + want - 1) / want;
    // 预留容量：防止 append 重分配使已启动线程持有的 Worker 指针失效。
    workers.ensureTotalCapacity(std.heap.page_allocator, want) catch {
        for (0..n) |i| row_fn(ctx, i);
        return;
    };
    handles.ensureTotalCapacity(std.heap.page_allocator, want) catch {
        for (0..n) |i| row_fn(ctx, i);
        return;
    };
    var done_up_to: usize = 0;
    var spawned_all = true;
    {
        var t: usize = 0;
        while (t < want) : (t += 1) {
            const start = t * chunk;
            if (start >= n) break;
            const end = @min(start + chunk, n);
            workers.append(std.heap.page_allocator, .{ .ctx = ctx, .start = start, .end = end, .row_fn = row_ptr }) catch {
                spawned_all = false;
                break;
            };
            const ti = workers.items.len - 1;
            const h = std.Thread.spawn(.{}, W.run, .{&workers.items[ti]}) catch {
                spawned_all = false;
                break;
            };
            handles.append(std.heap.page_allocator, h) catch {
                spawned_all = false;
                break;
            };
            done_up_to = end;
        }
    }
    for (handles.items) |h| h.join();
    if (!spawned_all) {
        // spawn 中途失败：未覆盖行顺序补算（已启动行不重算）。
        var i = done_up_to;
        while (i < n) : (i += 1) row_fn(ctx, i);
    }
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
