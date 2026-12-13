//! Kernel microbenchmark: GEMM/GEMV per weight dtype with synthetic weights.
//! `zig build bench -Doptimize=ReleaseFast [-Dtarget=...] -- [threads]`
const std = @import("std");
const zstt = @import("zstt");
const dt = zstt.dtype;
const dispatch = zstt.dispatch;

fn f32ToBf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

fn makeWeight(alloc: std.mem.Allocator, rng: std.Random, dtype: dt.DType, n: usize, k: usize) !dt.TensorView {
    const bytes: []u8 = switch (dtype) {
        .f32 => blk: {
            const v = try alloc.alloc(f32, n * k);
            for (v) |*e| e.* = rng.float(f32) * 2 - 1;
            break :blk std.mem.sliceAsBytes(v);
        },
        .bf16 => blk: {
            const v = try alloc.alloc(u16, n * k);
            for (v) |*e| e.* = f32ToBf16(rng.float(f32) * 2 - 1);
            break :blk std.mem.sliceAsBytes(v);
        },
        .q8_0, .q4_0 => blk: {
            const bi = dtype.blockInfo().?;
            const v = try alloc.alloc(u8, n * (k / bi.elems) * bi.bytes);
            rng.bytes(v);
            var off: usize = 0;
            while (off < v.len) : (off += bi.bytes) {
                const scale: f16 = 0.01;
                std.mem.writeInt(u16, v[off..][0..2], @bitCast(scale), .little);
            }
            break :blk v;
        },
        else => unreachable,
    };
    return .{ .bytes = bytes, .dtype = dtype, .shape = .{ n, k, 0, 0 }, .ndim = 2 };
}

fn nowNs() u64 {
    var ts: std.posix.timespec = undefined;
    _ = std.posix.system.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    var args = try init.minimal.args.iterateAllocator(alloc);
    _ = args.next();
    const threads: usize = if (args.next()) |a| try std.fmt.parseInt(usize, a, 10) else 4;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    std.debug.print("kernels={s} threads={d}\n", .{ dispatch.selectedName(), threads });
    const Case = struct { name: []const u8, dtype: dt.DType, m: usize, k: usize, n: usize, iters: usize };
    const cases = [_]Case{
        .{ .name = "gemm f32  1500x384x1536", .dtype = .f32, .m = 1500, .k = 384, .n = 1536, .iters = 15 },
        .{ .name = "gemm bf16  200x1024x3072", .dtype = .bf16, .m = 200, .k = 1024, .n = 3072, .iters = 15 },
        .{ .name = "gemm q8_0  200x1024x3072", .dtype = .q8_0, .m = 200, .k = 1024, .n = 3072, .iters = 15 },
        .{ .name = "gemm q4_0  200x1024x3072", .dtype = .q4_0, .m = 200, .k = 1024, .n = 3072, .iters = 15 },
        .{ .name = "gemv f32  1x1024x4096", .dtype = .f32, .m = 1, .k = 1024, .n = 4096, .iters = 301 },
        .{ .name = "gemv bf16 1x1024x4096", .dtype = .bf16, .m = 1, .k = 1024, .n = 4096, .iters = 301 },
        .{ .name = "gemv q8_0 1x1024x4096", .dtype = .q8_0, .m = 1, .k = 1024, .n = 4096, .iters = 301 },
        .{ .name = "gemv q4_0 1x1024x4096", .dtype = .q4_0, .m = 1, .k = 1024, .n = 4096, .iters = 301 },
    };
    for (cases) |c| {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a_alloc = arena.allocator();
        const w = try makeWeight(a_alloc, rng, c.dtype, c.n, c.k);
        const x = try a_alloc.alloc(f32, c.m * c.k);
        for (x) |*e| e.* = rng.float(f32) * 2 - 1;
        const out = try a_alloc.alloc(f32, c.m * c.n);
        const times = try a_alloc.alloc(u64, c.iters);
        for (0..2) |_| run(c.m, x, c.k, c.n, w, out, threads);
        for (times) |*t| {
            const t0 = nowNs();
            run(c.m, x, c.k, c.n, w, out, threads);
            t.* = nowNs() - t0;
        }
        var sum: f64 = 0;
        for (out) |v| sum += v;
        // Minimum over runs: the least noisy estimate on shared machines.
        std.mem.sort(u64, times, {}, std.sort.asc(u64));
        const med = times[0];
        const gflops = 2.0 * @as(f64, @floatFromInt(c.m * c.k * c.n)) / @as(f64, @floatFromInt(med));
        std.debug.print("{s:<26} {d:>9.3} ms  {d:>7.1} GFLOP/s  checksum {d:.4}\n", .{ c.name, @as(f64, @floatFromInt(med)) / 1e6, gflops, sum });
    }
}

fn run(m: usize, x: []const f32, k: usize, n: usize, w: dt.TensorView, out: []f32, threads: usize) void {
    if (m == 1) dispatch.matVec(w, x, null, out, threads) else dispatch.matMulPar(x, k, n, w, null, out, threads);
}
