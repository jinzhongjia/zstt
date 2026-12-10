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

// ---------------------------------------------------------------------------
// Worker pool and reentrant fallback.
//
// Top-level parRows calls reuse a persistent worker pool. Worker threads are
// spawned once and reused. A parRows call posts a stack-allocated job, runs
// rows itself, and returns only after every participant has finished touching
// the job, so the caller's ctx can go away safely.
//
// Reentrant calls (from a pool participant or from a fallback thread) cannot
// use the pool: the top-level submitter holds `call_lock` while it waits. They
// use the legacy spawn-per-call path instead, which never touches pool state.
//
// Invariants:
//  * Only the thread holding `call_lock` posts a job, so jobs never overlap.
//  * `ready` counts parked workers under `state_lock`; a job reserves at most
//    that many workers, so a worker that starts late can never join a job it
//    was not counted in.
//  * `pending` is pre-charged with the main thread plus every reserved worker.
//    It reaches zero only when all of them are done.
//  * A thread already participating in a job (`in_job`) never submits to the
//    pool, so reentrant parRows can never deadlock.
//
// Zig 0.17 has no std.Thread.Mutex and std.Io.Mutex needs an Io instance, so
// synchronization uses std.atomic.Mutex plus spin hints and sched_yield.
// ---------------------------------------------------------------------------

const PoolTls = struct {
    /// True while this thread participates in a pool job (worker or the
    /// submitting thread). Nested parRows calls must run inline.
    threadlocal var in_job: bool = false;
};

const Job = struct {
    /// Next row block to claim (shared by all participants).
    next: std.atomic.Value(usize),
    n: usize,
    block: usize,
    ctx: *anyopaque,
    row_fn: *const fn (*anyopaque, usize) void,
    /// Parked workers reserved for this job, fixed when the job is posted.
    want_workers: usize,
    /// Workers that actually joined; guarded by `state_lock`.
    joined: usize,
    /// Main participant plus reserved workers that have not finished yet.
    pending: std.atomic.Value(usize),
};

/// Upper bound on spawned workers; a larger request just runs with fewer
/// participants.
const max_pool_workers = 64;

const Executor = struct {
    /// Serializes top-level parRows calls; held for a whole job.
    call_lock: std.atomic.Mutex = .unlocked,
    /// Guards `current`, `gen` publication, `ready` and `joined`.
    state_lock: std.atomic.Mutex = .unlocked,
    current: ?*Job = null,
    /// Incremented under `state_lock` for every posted job; also read
    /// lock-free by parked workers to detect a wakeup.
    gen: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Workers parked in the wait loop (counted under `state_lock`).
    ready: usize = 0,
    /// Live workers; workers retire after a long idle and parRows respawns.
    spawned: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

var executor: Executor = .{};

fn lock(m: *std.atomic.Mutex) void {
    var spins: usize = 0;
    while (!m.tryLock()) {
        std.atomic.spinLoopHint();
        spins += 1;
        if (spins == 64) {
            // call_lock is held for a whole job. Pure spinning here can starve
            // the job's own helper threads on small machines.
            std.Thread.yield() catch {};
            spins = 0;
        }
    }
}

fn runRows(job: *Job) void {
    while (true) {
        const start = job.next.fetchAdd(job.block, .monotonic);
        if (start >= job.n) return;
        const end = @min(start + job.block, job.n);
        var i = start;
        while (i < end) : (i += 1) job.row_fn(job.ctx, i);
    }
}

/// Spin/yield iterations after which an idle worker retires. Keeping detached
/// threads parked forever would burn CPU between calls; parRows respawns on
/// demand and a spawn only costs the first job after a long idle.
const exit_after_idle = 20_000;

fn workerMain() void {
    var seen: u64 = 0;
    var idle: usize = 0;
    while (true) {
        // Park until a new generation appears. `ready` is advertised only
        // while the worker is spinning, and every advertised worker is
        // guaranteed to attempt the next posted job.
        while (true) {
            lock(&executor.state_lock);
            if (executor.gen.load(.acquire) != seen) {
                executor.state_lock.unlock();
                break;
            }
            executor.ready += 1;
            executor.state_lock.unlock();

            var wake = false;
            var i: usize = 0;
            while (i < 256) : (i += 1) {
                if (executor.gen.load(.acquire) != seen) {
                    wake = true;
                    break;
                }
                std.atomic.spinLoopHint();
            }
            if (!wake) std.Thread.yield() catch {};
            idle += 1;

            lock(&executor.state_lock);
            const changed = executor.gen.load(.acquire) != seen;
            executor.ready -= 1;
            if (changed) {
                // A job was posted while we were advertised: we must join it.
                executor.state_lock.unlock();
                break;
            }
            if (idle >= exit_after_idle) {
                // Long idle: retire; parRows spawns again when needed.
                _ = executor.spawned.fetchSub(1, .monotonic);
                executor.state_lock.unlock();
                return;
            }
            executor.state_lock.unlock();
        }
        idle = 0;

        lock(&executor.state_lock);
        const gen = executor.gen.load(.acquire);
        if (gen == seen) {
            executor.state_lock.unlock();
            continue;
        }
        seen = gen;
        const job = executor.current orelse {
            // The job already finished and was cleared; remember the
            // generation so this worker waits for the next one.
            executor.state_lock.unlock();
            continue;
        };
        if (job.joined >= job.want_workers) {
            // Every slot is taken; sit this job out.
            executor.state_lock.unlock();
            continue;
        }
        job.joined += 1;
        executor.state_lock.unlock();

        PoolTls.in_job = true;
        runRows(job);
        PoolTls.in_job = false;
        _ = job.pending.fetchSub(1, .acq_rel);
    }
}

fn ensureWorkers(target: usize) void {
    const capped = @min(target, max_pool_workers);
    while (executor.spawned.load(.monotonic) < capped) {
        // Count the worker before it can possibly retire itself.
        _ = executor.spawned.fetchAdd(1, .monotonic);
        const handle = std.Thread.spawn(.{}, workerMain, .{}) catch {
            _ = executor.spawned.fetchSub(1, .monotonic);
            return;
        };
        handle.detach();
    }
}

/// Give freshly spawned workers a brief chance to park, so the first job
/// already sees them. Bounded, so a slow scheduler cannot stall the caller.
fn waitReady(target: usize) void {
    var spins: usize = 0;
    while (spins < 100_000) : (spins += 1) {
        const live = executor.spawned.load(.monotonic);
        lock(&executor.state_lock);
        const ready = executor.ready;
        executor.state_lock.unlock();
        if (ready >= @min(target, live)) return;
        std.atomic.spinLoopHint();
        if (spins & 63 == 63) std.Thread.yield() catch {};
    }
}

fn runPool(comptime Ctx: type, ctx: *Ctx, n: usize, want: usize, comptime row_fn: anytype) void {
    const Trampoline = struct {
        fn call(p: *anyopaque, i: usize) void {
            row_fn(@ptrCast(@alignCast(p)), i);
        }
    };

    lock(&executor.call_lock);
    defer executor.call_lock.unlock();

    ensureWorkers(want - 1);
    waitReady(@min(want - 1, executor.spawned.load(.monotonic)));

    const block = @max(1, (n + want * 4 - 1) / (want * 4));
    var job = Job{
        .next = std.atomic.Value(usize).init(0),
        .n = n,
        .block = block,
        .ctx = ctx,
        .row_fn = Trampoline.call,
        .want_workers = 0,
        .joined = 0,
        .pending = std.atomic.Value(usize).init(0),
    };

    // Publish the job. Only workers parked right now are reserved for it, so
    // a worker that starts late can never join a job it was not counted in.
    lock(&executor.state_lock);
    job.want_workers = @min(executor.ready, want - 1);
    job.pending.store(1 + job.want_workers, .release);
    executor.current = &job;
    executor.gen.store(executor.gen.load(.monotonic) +% 1, .release);
    executor.state_lock.unlock();

    PoolTls.in_job = true;
    runRows(&job);
    PoolTls.in_job = false;
    _ = job.pending.fetchSub(1, .acq_rel);

    // Wait for every participant: no worker may touch `job` (or `ctx`) after
    // this function returns.
    var spins: usize = 0;
    while (job.pending.load(.acquire) != 0) {
        spins += 1;
        if (spins < 256) {
            std.atomic.spinLoopHint();
        } else {
            std.Thread.yield() catch {};
            spins = 0;
        }
    }

    // Clear the job before the next caller can post one.
    lock(&executor.state_lock);
    executor.current = null;
    executor.state_lock.unlock();
}

// ---------------------------------------------------------------------------
// Reentrant fallback: the original spawn-per-call implementation.
//
// Used whenever the caller already participates in a job (`in_job`): the
// pool's submitter holds `call_lock` while waiting, so a nested call must not
// touch pool state. Every spawned thread marks itself in_job so deeper
// nesting keeps using this path too.
// ---------------------------------------------------------------------------

fn LegacyWorker(comptime Ctx: type) type {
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
        fn runEntry(self: *@This()) void {
            PoolTls.in_job = true;
            self.run();
            PoolTls.in_job = false;
        }
    };
}

fn parRowsFallback(comptime Ctx: type, ctx: *Ctx, n: usize, want: usize, comptime row_fn: anytype) void {
    const block = @max(1, (n + want * 4 - 1) / (want * 4));
    var next = std.atomic.Value(usize).init(0);
    const W = LegacyWorker(Ctx);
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
        const h = std.Thread.spawn(.{}, W.runEntry, .{&workers.items[ti]}) catch break;
        handles.append(std.heap.page_allocator, h) catch {
            h.join();
            break;
        };
    }
    w.run();
    for (handles.items) |h| h.join();
}

pub fn parRows(comptime Ctx: type, ctx: *Ctx, n: usize, threads: usize, comptime row_fn: anytype) void {
    var want = threads;
    if (want == 0) want = defaultThreads();
    if (supports_threads) {
        if (want > 1 and n > 0) {
            if (want > n) want = n;
            if (want > 1) {
                if (PoolTls.in_job) {
                    parRowsFallback(Ctx, ctx, n, want, row_fn);
                } else {
                    runPool(Ctx, ctx, n, want, row_fn);
                }
                return;
            }
        }
    }
    for (0..n) |i| row_fn(ctx, i);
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

test "parRows reentrancy from participants" {
    const Inner = struct {
        out: []usize,
        base: usize,
        fn row(ctx: *@This(), j: usize) void {
            ctx.out[ctx.base + j] = ctx.base + j;
        }
    };
    const Outer = struct {
        out: []usize,
        fn row(ctx: *@This(), i: usize) void {
            var inner = Inner{ .out = ctx.out, .base = i * 4 };
            // Called from a worker (or from main while it participates):
            // must complete without deadlock and fill every row exactly once,
            // whichever path (pool or spawned fallback) executes it.
            parRows(Inner, &inner, 4, 4, Inner.row);
        }
    };
    var out: [40]usize = undefined;
    var c = Outer{ .out = out[0..] };
    parRows(Outer, &c, 10, 4, Outer.row);
    for (out, 0..) |v, i| try std.testing.expectEqual(i, v);
}

test "parRows deep reentrancy" {
    const L3 = struct {
        out: []usize,
        base: usize,
        fn row(ctx: *@This(), i: usize) void {
            ctx.out[ctx.base + i] = ctx.base + i;
        }
    };
    const L2 = struct {
        out: []usize,
        base: usize,
        fn row(ctx: *@This(), i: usize) void {
            var c = L3{ .out = ctx.out, .base = (ctx.base + i) * 4 };
            parRows(L3, &c, 4, 4, L3.row);
        }
    };
    const L1 = struct {
        out: []usize,
        fn row(ctx: *@This(), i: usize) void {
            var c = L2{ .out = ctx.out, .base = i * 4 };
            parRows(L2, &c, 4, 4, L2.row);
        }
    };
    var out: [64]usize = undefined;
    var c = L1{ .out = out[0..] };
    parRows(L1, &c, 4, 4, L1.row);
    for (out, 0..) |v, i| try std.testing.expectEqual(i, v);
}

test "parRows concurrent external callers" {
    const C = struct {
        out: []u64,
        fn row(ctx: *@This(), i: usize) void {
            ctx.out[i] = @as(u64, i) * 3 + 1;
        }
    };
    const Caller = struct {
        fn run() void {
            var out: [64]u64 = undefined;
            var c = C{ .out = out[0..] };
            var round: usize = 0;
            while (round < 50) : (round += 1) {
                parRows(C, &c, out.len, 2 + round % 4, C.row);
                for (out, 0..) |v, i| {
                    std.debug.assert(v == @as(u64, i) * 3 + 1);
                }
            }
        }
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Caller.run, .{});
    for (threads) |t| t.join();
}

test "parRows nested stress from eight callers" {
    const Inner = struct {
        out: []u64,
        fn row(ctx: *@This(), i: usize) void {
            ctx.out[i] = @as(u64, i) + 1;
        }
    };
    const Outer = struct {
        out: []u64,
        fn row(ctx: *@This(), i: usize) void {
            var tmp: [16]u64 = undefined;
            var inner = Inner{ .out = tmp[0..] };
            parRows(Inner, &inner, tmp.len, 4, Inner.row);
            var sum: u64 = 0;
            for (tmp) |v| sum += v;
            ctx.out[i] = sum;
        }
    };
    const expected: u64 = 16 * 17 / 2;
    const Caller = struct {
        fn run() void {
            var out: [32]u64 = undefined;
            var c = Outer{ .out = out[0..] };
            var round: usize = 0;
            while (round < 20) : (round += 1) {
                parRows(Outer, &c, out.len, 2 + round % 4, Outer.row);
                for (out) |v| std.debug.assert(v == expected);
            }
        }
    };
    var threads: [8]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Caller.run, .{});
    for (threads) |t| t.join();
}

test "parRows stress varying thread counts" {
    const C = struct {
        out: []usize,
        fn row(ctx: *@This(), i: usize) void {
            ctx.out[i] = i * 7;
        }
    };
    var out: [257]usize = undefined;
    var c = C{ .out = out[0..] };
    var round: usize = 0;
    while (round < 20) : (round += 1) {
        @memset(out[0..], 0);
        parRows(C, &c, out.len, 2 + round % 7, C.row);
        for (out, 0..) |v, i| try std.testing.expectEqual(i * 7, v);
    }
    // Edge cases: empty and single-row work.
    parRows(C, &c, 0, 4, C.row);
    parRows(C, &c, 1, 4, C.row);
    try std.testing.expectEqual(@as(usize, 0), out[0]);
}
