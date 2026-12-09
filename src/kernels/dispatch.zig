//! 运行时分派：同一 kernels 模块内含标量与向量双实现，
//! dispatch 按平台 CPU 特性（CPUID+XGETBV / builtin 特性 / wasm simd128）选实现。
//! Zig 不允许同一文件属于两个 module（0.17 实测），故按架构分别编译的
//! scalar/simd 对象文件由 build.zig 产出供检查，运行时热路径走本模块双实现。
const std = @import("std");
const builtin = @import("builtin");
const kern = @import("kernels.zig");
const dt = @import("../loader/dtype.zig");
const pool = @import("pool.zig");
const cpu = @import("../platform/cpu.zig");

pub const scalar = kern;
pub const simd = kern;

pub fn runtimeFeatures() cpu.Features {
    return cpu.detect();
}

pub fn selectedName() []const u8 {
    return if (useSimd()) "simd" else "scalar";
}

pub fn useSimd() bool {
    if (!kern.use_vector) return false;
    const f = cpu.detect();
    return switch (builtin.cpu.arch) {
        .x86_64 => f.avx2_fma,
        .aarch64 => true, // neon 为 aarch64 基线；dotprod 仅在编译特性含 dotprod 时由编译器决定
        .wasm32 => f.simd128,
        else => false,
    };
}

pub fn hasAvxVnni() bool {
    return kern.has_avxvnni and cpu.detect().avxvnni;
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    return if (useSimd()) kern.dotF32Vec(a, b) else kern.dotF32Scalar(a, b);
}
pub fn dotI8(a: []const i8, b: []const i8) i32 {
    return if (useSimd()) kern.dotI8Vec(a, b) else kern.dotI8Scalar(a, b);
}

pub const MatVecCtx = struct {
    w: dt.TensorView,
    x: []const f32,
    bias: ?[]const f32,
    out: []f32,
};

fn matVecRowFn(ctx: *MatVecCtx, row: usize) void {
    if (useSimd()) {
        kern.matVecRowVec(ctx.w, ctx.x, ctx.bias, &ctx.out[row], row);
    } else {
        kern.matVecRowScalar(ctx.w, ctx.x, ctx.bias, &ctx.out[row], row);
    }
}

/// out = W·x + bias，行级并行（threads=0 自动）。结果与 threads 无关。
/// 工作量较小时顺序执行：逐 token 的小 matVec 反复 spawn 线程的开销远超计算本身。
pub fn matVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32, threads: usize) void {
    var ctx = MatVecCtx{ .w = w, .x = x, .bias = bias, .out = out };
    const work = @as(u128, w.dim(0)) * @as(u128, w.dim(1));
    if (work < (1 << 21)) {
        for (0..w.dim(0)) |r| matVecRowFn(&ctx, r);
        return;
    }
    pool.parRows(MatVecCtx, &ctx, w.dim(0), threads, matVecRowFn);
}

pub const MatMulCtx = struct {
    a: []const f32,
    k: usize,
    n: usize,
    w: dt.TensorView,
    bias: ?[]const f32,
    out: []f32,
    rows: usize,
};

fn matMulColFn(ctx: *MatMulCtx, j: usize) void {
    const bj: f32 = if (ctx.bias) |b| b[j] else 0;
    for (0..ctx.rows) |i| {
        const v = if (useSimd()) kern.matVecRowVec(ctx.w, ctx.a[i * ctx.k ..][0..ctx.k], null, &ctx.out[i * ctx.n + j], j) else kern.matVecRowScalar(ctx.w, ctx.a[i * ctx.k ..][0..ctx.k], null, &ctx.out[i * ctx.n + j], j);
        _ = v;
        ctx.out[i * ctx.n + j] += bj;
    }
}

/// Batched matmul out[M×N] = A[M×K]·W^T + bias，输出列并行（线程数不改变结果）。
pub fn matMulPar(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, threads: usize) void {
    const rows = @divTrunc(out.len, n);
    var ctx = MatMulCtx{ .a = a, .k = k, .n = n, .w = w, .bias = bias, .out = out, .rows = rows };
    const work = @as(u128, rows) * @as(u128, n) * @as(u128, k);
    if (work < (1 << 21)) {
        for (0..n) |j| matMulColFn(&ctx, j);
        return;
    }
    pool.parRows(MatMulCtx, &ctx, n, threads, matMulColFn);
}

pub fn matMul(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    const rows = @divTrunc(out.len, n);
    for (0..rows) |i| {
        const row_out = out[i * n ..][0..n];
        if (useSimd()) {
            kern.matMulVec(a[i * k ..][0..k], k, n, w, bias, row_out);
        } else {
            kern.matMulScalar(a[i * k ..][0..k], k, n, w, bias, row_out);
        }
    }
}

pub fn layerNorm(out: []f32, in: []const f32, weight: []const f32, bias: ?[]const f32, eps: f32) void {
    kern.layerNorm(out, in, weight, bias, eps);
}
pub fn rmsNorm(out: []f32, in: []const f32, weight: []const f32, eps: f32) void {
    kern.rmsNorm(out, in, weight, eps);
}
pub fn geluInPlace(x: []f32) void {
    kern.geluInPlace(x);
}
pub fn siluInPlace(x: []f32) void {
    kern.siluInPlace(x);
}
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    kern.swiglu(out, gate, up);
}
pub fn softmaxInPlace(x: []f32) void {
    kern.softmaxInPlace(x);
}
pub fn addInPlace(a: []f32, b: []const f32) void {
    kern.addInPlace(a, b);
}
pub fn addScaled(a: []f32, b: []const f32, s: f32) void {
    kern.addScaled(a, b, s);
}
pub fn copyRow(dst: []f32, w: dt.TensorView, row: usize) void {
    kern.copyRow(dst, w, row);
}
pub fn ropeQK(q: []f32, k: []f32, heads: usize, head_dim: usize, cos: []const f32, sin: []const f32, mode: anytype) void {
    kern.ropeQK(q, k, heads, head_dim, cos, sin, mode);
}
pub fn attentionSingleHead(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tq: usize, tk: usize, d: usize, causal: bool, scores_buf: []f32) void {
    kern.attentionSingleHead(out, q, kk, vv, tq, tk, d, causal, scores_buf);
}
pub fn conv1d(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, bias: ?[]const f32, t_out: usize) void {
    kern.conv1d(out, inp, w, cin, cout, t_in, kernel, stride, pad, bias, t_out);
}
pub fn depthwiseConv1d(out: []f32, inp: []const f32, w: []const f32, channels: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, bias: ?[]const f32, t_out: usize) void {
    kern.depthwiseConv1d(out, inp, w, channels, t_in, kernel, stride, pad, bias, t_out);
}
pub fn conv2dS2P1(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, h_in: usize, w_in: usize, bias: ?[]const f32) void {
    kern.conv2dS2P1(out, inp, w, cin, cout, h_in, w_in, bias);
}
pub fn depthwiseConv2dS2P1(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, channels: usize, h_in: usize, w_in: usize) void {
    kern.depthwiseConv2dS2P1(out, inp, w, bias, channels, h_in, w_in);
}
pub fn pointwiseConv2d(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, cin: usize, cout: usize, h: usize, wdt: usize) void {
    kern.pointwiseConv2d(out, inp, w, bias, cin, cout, h, wdt);
}

test "scalar vs vec matvec equal" {
    const wdata = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const w = dt.TensorView{ .bytes = std.mem.sliceAsBytes(wdata[0..]), .dtype = .f32, .shape = .{ 3, 4, 0, 0 }, .ndim = 2 };
    const x = [_]f32{ 0.5, -1, 2, 0.25 };
    var o1: [3]f32 = undefined;
    var o2: [3]f32 = undefined;
    kern.matVecScalar(w, x[0..], null, o1[0..]);
    kern.matVecVec(w, x[0..], null, o2[0..]);
    try std.testing.expectEqualSlices(f32, o1[0..], o2[0..]);
    var o4: [3]f32 = undefined;
    matVec(w, x[0..], null, o4[0..], 4);
    try std.testing.expectEqualSlices(f32, o1[0..], o4[0..]);
    try std.testing.expectEqual(kern.dotI8Scalar(&[_]i8{ 1, -2, 3 }, &[_]i8{ 4, 5, -6 }), kern.dotI8Vec(&[_]i8{ 1, -2, 3 }, &[_]i8{ 4, 5, -6 }));
}
