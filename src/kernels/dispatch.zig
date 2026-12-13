const std = @import("std");
const builtin = @import("builtin");
const kern = @import("kernels.zig");
const dt = @import("../loader/dtype.zig");
const pool = @import("pool.zig");
const cpu = @import("../platform/cpu.zig");
const vulkan = @import("../platform/vulkan.zig");
const metal = @import("../platform/metal.zig");
const kernel_variants = @import("zstt_kernel_variants").list;

pub const scalar = kern;
pub const simd = kern;

pub fn runtimeFeatures() cpu.Features {
    return cpu.detect();
}

/// Kernels compiled for the build target are index 0; index i > 0 selects
/// `kernel_variants[i - 1]`, a copy of kernels.zig compiled for a higher CPU
/// level (see `kernelVariants` in build.zig).
var kernel_index = std.atomic.Value(u8).init(0xff);

fn variantSupported(name: []const u8, f: cpu.Features) bool {
    if (std.mem.eql(u8, name, "x86_64_v3")) return f.avx2_fma;
    if (std.mem.eql(u8, name, "x86_64_v3_vnni")) return f.avx2_fma and f.avxvnni;
    if (std.mem.eql(u8, name, "x86_64_v4")) return f.avx512 and f.avx512vnni;
    if (std.mem.eql(u8, name, "aarch64_dotprod")) return f.neon_dotprod;
    return false;
}

fn baseKernelsUsable(f: cpu.Features) bool {
    if (!kern.use_vector) return false;
    return switch (builtin.cpu.arch) {
        .x86_64 => f.avx2_fma,
        .aarch64 => true,
        .wasm32 => f.simd128,
        else => false,
    };
}

fn kernelIndex() u8 {
    const cached = kernel_index.load(.monotonic);
    if (cached != 0xff) return cached;
    const f = cpu.detect();
    var idx: u8 = 0;
    // Prefer the highest supported level; a ZSTT_KERNELS=<name>|base
    // environment override exists for benchmarking and bisecting.
    const forced: ?[]const u8 = forcedKernels();
    inline for (kernel_variants, 0..) |V, i| {
        if (forced) |name| {
            if (std.mem.eql(u8, name, V.name) and variantSupported(V.name, f)) idx = i + 1;
        } else if (variantSupported(V.name, f)) {
            idx = i + 1;
        }
    }
    kernel_index.store(idx, .monotonic);
    return idx;
}

fn forcedKernels() ?[]const u8 {
    if (comptime !builtin.link_libc or builtin.os.tag == .windows) return null;
    const v = std.c.getenv("ZSTT_KERNELS") orelse return null;
    return std.mem.span(v);
}

pub fn selectedName() []const u8 {
    const idx = kernelIndex();
    inline for (kernel_variants, 0..) |V, i| {
        if (idx == i + 1) return V.name;
    }
    return if (useSimd()) "simd" else "scalar";
}

var simd_state = std.atomic.Value(u8).init(0);

pub fn useSimd() bool {
    const s = simd_state.load(.acquire);
    if (s != 0) return s == 2;
    var r = false;
    const idx = kernelIndex();
    inline for (kernel_variants, 0..) |V, i| {
        if (idx == i + 1) r = V.k.use_vector;
    }
    if (idx == 0) r = baseKernelsUsable(cpu.detect());
    _ = simd_state.cmpxchgStrong(0, if (r) 2 else 1, .acq_rel, .monotonic);
    return simd_state.load(.acquire) == 2;
}

/// Convert an argument from the build-target kernel types to the identically
/// declared types of a variant's own copy of kernels.zig/dtype.zig.
inline fn convertArg(comptime To: type, v: anytype) To {
    const From = @TypeOf(v);
    if (From == To) return v;
    if (From == dt.TensorView) {
        return .{
            .bytes = v.bytes,
            .dtype = @enumFromInt(@intFromEnum(v.dtype)),
            .shape = v.shape,
            .ndim = v.ndim,
        };
    }
    if (From == @TypeOf(.enum_literal)) return v;
    switch (@typeInfo(To)) {
        .@"enum" => return @enumFromInt(@intFromEnum(v)),
        else => return v,
    }
}

fn KernRet(comptime name: []const u8) type {
    return @typeInfo(@TypeOf(@field(kern, name))).@"fn".return_type.?;
}

/// Call kernel `name` from the best kernel set for this CPU.
inline fn kc(comptime name: []const u8, args: anytype) KernRet(name) {
    const idx = kernelIndex();
    inline for (kernel_variants, 0..) |V, i| {
        if (idx == i + 1) {
            const F = @TypeOf(@field(V.k, name));
            var vargs: std.meta.ArgsTuple(F) = undefined;
            inline for (@typeInfo(@TypeOf(vargs)).@"struct".field_types, 0..) |FT, j| {
                vargs[j] = convertArg(FT, args[j]);
            }
            return @call(.auto, @field(V.k, name), vargs);
        }
    }
    return @call(.auto, @field(kern, name), args);
}

/// Vector kernel `vec_name` when the selected kernel set is vectorized,
/// otherwise its scalar twin.
inline fn kcv(comptime vec_name: []const u8, comptime scalar_name: []const u8, args: anytype) KernRet(vec_name) {
    if (useSimd()) return kc(vec_name, args);
    return kc(scalar_name, args);
}

pub fn hasAvxVnni() bool {
    return kern.has_avxvnni and cpu.detect().avxvnni;
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    return kcv("dotF32Vec", "dotF32Scalar", .{ a, b });
}
pub fn dotI8(a: []const i8, b: []const i8) i32 {
    return kcv("dotI8Vec", "dotI8Scalar", .{ a, b });
}

/// One output row of a GEMV with the best kernels for this CPU.
pub fn matVecRow(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    kcv("matVecRowVec", "matVecRowScalar", .{ w, x, bias, out_row, row });
}

/// Single-threaded GEMV with the best kernels for this CPU.
pub fn matVecSerial(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32) void {
    kcv("matVecVec", "matVecScalar", .{ w, x, bias, out });
}

/// BF16 GEMM over a block of rows/columns with the best kernels for this CPU.
pub fn matMulBlockBf16(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    kc("matMulBlockBf16", .{ a, k, n, w, bias, out, row_begin, row_end, col_begin, col_end });
}

pub const MatVecCtx = struct {
    w: dt.TensorView,
    x: []const f32,
    bias: ?[]const f32,
    out: []f32,
};

fn matVecRowFn(ctx: *MatVecCtx, row: usize) void {
    kcv("matVecRowVec", "matVecRowScalar", .{ ctx.w, ctx.x, ctx.bias, &ctx.out[row], row });
}

pub const GemvJob = struct {
    x: []const f32,
    w: dt.TensorView,
    out: []f32,
};

/// Batch of BF16 GEMVs sharing one activation (e.g. QKV or gate/up): one GPU submission.
pub fn matVecBatchBf16(jobs: []const GemvJob) bool {
    if (jobs.len == 0 or jobs.len > 8) return false;
    var mjobs: [8]metal.GemvJob = undefined;
    var vjobs: [8]vulkan.GemvJob = undefined;
    for (jobs, 0..) |job, i| {
        if (job.w.dtype != .bf16) return false;
        if (@as(u128, job.w.dim(0)) * @as(u128, job.w.dim(1)) < (1 << 22)) return false;
        if (job.x.ptr != jobs[0].x.ptr or job.x.len != jobs[0].x.len) return false;
        mjobs[i] = .{ .x = job.x, .w_bf16 = job.w.bytes, .out = job.out };
        vjobs[i] = .{ .x = job.x, .w_bf16 = job.w.bytes, .out = job.out };
    }
    if (metal.gemvBf16Batch(std.heap.page_allocator, mjobs[0..jobs.len])) return true;
    return vulkan.gemvBf16Batch(std.heap.page_allocator, vjobs[0..jobs.len]);
}

pub fn matVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32, threads: usize) void {
    if (((w.dtype == .q8_0 or w.dtype == .q4_0) and w.dim(1) % 32 == 0 or w.dtype == .q4_k and w.dim(1) % 256 == 0) and metal.shouldUseGemv(w.dim(0), w.dim(1))) {
        const done = if (w.dtype == .q8_0) metal.gemvQ8_0(std.heap.page_allocator, x, w.bytes, out) else if (w.dtype == .q4_0) metal.gemvQ4_0(std.heap.page_allocator, x, w.bytes, out) else metal.gemvQ4K(std.heap.page_allocator, x, w.bytes, out);
        if (done) {
            if (bias) |b| {
                for (0..out.len) |i| out[i] += b[i];
            }
            return;
        }
    }
    if (w.dtype == .bf16 and metal.shouldUseGemv(w.dim(0), w.dim(1))) {
        if (metal.gemvBf16(std.heap.page_allocator, x, w.bytes, out)) {
            if (bias) |b| {
                for (0..out.len) |i| out[i] += b[i];
            }
            return;
        }
    }
    if (w.dtype == .bf16 and vulkan.shouldUseGemv(w.dim(0), w.dim(1))) {
        if (vulkan.gemvBf16(std.heap.page_allocator, x, w.bytes, out)) {
            if (bias) |b| {
                for (0..out.len) |i| out[i] += b[i];
            }
            return;
        }
    }
    // Only Q4_0: there the int8 path beats the vectorized nibble-to-f32 dot
    // (about 1.25x on one thread, more with several). For Q8_0 it measured about even, so Q8_0 keeps the exact f32 path
    // instead of paying for activation quantization.
    if (w.dtype == .q4_0 and w.dim(1) % 32 == 0 and w.dim(1) <= q8_act_max and int8DotAvailable()) {
        matVecInt8(w, x, bias, out, threads);
        return;
    }
    var ctx = MatVecCtx{ .w = w, .x = x, .bias = bias, .out = out };
    const work = @as(u128, w.dim(0)) * @as(u128, w.dim(1));
    if (work < (1 << 21)) {
        for (0..w.dim(0)) |r| matVecRowFn(&ctx, r);
        return;
    }
    pool.parRows(MatVecCtx, &ctx, w.dim(0), threads, matVecRowFn);
}

/// Largest K whose quantized activations fit the on-stack buffers below.
const q8_act_max = 32768;

/// Whether the selected kernel set multiplies int8 natively (see
/// kernels.zig `has_int8_dot`). Set ZSTT_INT8=0 to compare against the f32
/// dequantizing path.
fn int8DotAvailable() bool {
    const S = struct {
        var state = std.atomic.Value(u8).init(0);
    };
    const st = S.state.load(.monotonic);
    if (st != 0) return st == 2;
    var r = kern.has_int8_dot and kernelIndex() == 0 and useSimd();
    const idx = kernelIndex();
    inline for (kernel_variants, 0..) |V, i| {
        if (idx == i + 1) r = V.k.has_int8_dot;
    }
    if (comptime builtin.link_libc and builtin.os.tag != .windows) {
        if (std.c.getenv("ZSTT_INT8")) |v| {
            if (v[0] == '0') r = false;
        }
    }
    S.state.store(if (r) 2 else 1, .monotonic);
    return r;
}

const MatVecInt8Ctx = struct {
    w: dt.TensorView,
    xq: []const i8,
    xs: []const f32,
    bias: ?[]const f32,
    out: []f32,
};

fn matVecInt8RowFn(ctx: *MatVecInt8Ctx, row: usize) void {
    kc("matVecRowQ8Act", .{ ctx.w, ctx.xq, ctx.xs, ctx.bias, &ctx.out[row], row });
}

/// q8_0/q4_0 GEMV through int8 dot products: the activations are quantized
/// once, then every weight row is consumed without dequantizing to f32.
fn matVecInt8(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32, threads: usize) void {
    const k = w.dim(1);
    var xq_buf: [q8_act_max]i8 = undefined;
    var xs_buf: [q8_act_max / 32]f32 = undefined;
    const xq = xq_buf[0..k];
    const xs = xs_buf[0 .. k / 32];
    kc("quantizeRowQ8", .{ x[0..k], xq, xs });
    var ctx = MatVecInt8Ctx{ .w = w, .xq = xq, .xs = xs, .bias = bias, .out = out };
    const work = @as(u128, w.dim(0)) * @as(u128, k);
    if (work < (1 << 21)) {
        for (0..w.dim(0)) |r| matVecInt8RowFn(&ctx, r);
        return;
    }
    pool.parRows(MatVecInt8Ctx, &ctx, w.dim(0), threads, matVecInt8RowFn);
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
        kcv("matVecRowVec", "matVecRowScalar", .{ ctx.w, ctx.a[i * ctx.k ..][0..ctx.k], null, &ctx.out[i * ctx.n + j], j });
        ctx.out[i * ctx.n + j] += bj;
    }
}

const MatMulBlockCtx = struct {
    a: []const f32,
    k: usize,
    n: usize,
    w: dt.TensorView,
    bias: ?[]const f32,
    out: []f32,
    rows: usize,
    block_cols: usize = 4,
};

/// f32 blocks are 4 columns wide (5x4 register tile), bf16 stays 2 wide.
const f32_block_cols: usize = 4;

fn matMulBlockFn(ctx: *MatMulBlockCtx, block: usize) void {
    if (ctx.w.dtype == .bf16) {
        const c0 = block * 2;
        const c1 = @min(c0 + 2, ctx.n);
        kc("matMulBlockBf16", .{ ctx.a, ctx.k, ctx.n, ctx.w, ctx.bias, ctx.out, 0, ctx.rows, c0, c1 });
    } else if (ctx.w.dtype == .q8_0) {
        const c0 = block * ctx.block_cols;
        const c1 = @min(c0 + ctx.block_cols, ctx.n);
        kc("matMulBlockQ8_0", .{ ctx.a, ctx.k, ctx.n, ctx.w, ctx.bias, ctx.out, 0, ctx.rows, c0, c1 });
    } else if (ctx.w.dtype == .q4_0) {
        const c0 = block * ctx.block_cols;
        const c1 = @min(c0 + ctx.block_cols, ctx.n);
        kc("matMulBlockQ4_0", .{ ctx.a, ctx.k, ctx.n, ctx.w, ctx.bias, ctx.out, 0, ctx.rows, c0, c1 });
    } else {
        const c0 = block * f32_block_cols;
        const c1 = @min(c0 + f32_block_cols, ctx.n);
        kc("matMulBlockF32", .{ ctx.a, ctx.k, ctx.n, ctx.w, ctx.bias, ctx.out, 0, ctx.rows, c0, c1 });
    }
}

fn packWeight(w: dt.TensorView, k: usize, n: usize) ?[]f32 {
    const kb_count = (k + 7) / 8;
    const cb_count = (n + 1) / 2;
    const total = @as(u128, cb_count) * @as(u128, kb_count) * 16;
    if (total > (1 << 31)) return null;
    const pkd = std.heap.page_allocator.alloc(f32, @intCast(total)) catch return null;
    @memset(pkd, 0);
    if (w.dtype == .bf16 and comptime @import("builtin").cpu.arch.endian() == .little) {
        // Every full eight-element K group is contiguous in the packed
        // panel too. Convert BF16 eight lanes at a time rather than running
        // the dtype switch in valueAtF32 once per element; packing happens
        // for every large encoder GEMM, so the scalar conversion loop is a
        // measurable fraction of Cohere full-model transcription.
        const wu: []const align(1) u16 = @ptrCast(w.bytes[0 .. n * k * 2]);
        for (0..n) |j| {
            const cb = j / 2;
            const jj = j % 2;
            var kk: usize = 0;
            while (kk + 8 <= k) : (kk += 8) {
                const raw: @Vector(8, u16) = wu[j * k + kk ..][0..8].*;
                const widened: @Vector(8, u32) = @intCast(raw);
                const shifted: @Vector(8, u32) = widened *% @as(@Vector(8, u32), @splat(65536));
                const vals: @Vector(8, f32) = @bitCast(shifted);
                const out_off = ((cb * kb_count) + kk / 8) * 16 + jj * 8;
                pkd[out_off..][0..8].* = vals;
            }
            while (kk < k) : (kk += 1) {
                pkd[((cb * kb_count) + kk / 8) * 16 + jj * 8 + (kk % 8)] = dt.bf16ToF32(std.mem.readInt(u16, w.bytes[(j * k + kk) * 2 ..][0..2], .little));
            }
        }
    } else {
        for (0..n) |j| {
            const cb = j / 2;
            const jj = j % 2;
            for (0..k) |kk| {
                pkd[((cb * kb_count) + kk / 8) * 16 + jj * 8 + (kk % 8)] = w.valueAtF32(j * k + kk);
            }
        }
    }
    return pkd;
}

pub fn matMulPar(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, threads: usize) void {
    matMulParImpl(a, k, n, w, bias, out, threads, false);
}

/// Same as matMulPar, but the right-hand operand is ephemeral activation data
/// rather than a persistent model weight. Dynamic BF16 operands use the CPU
/// path because both GPU backends cache BF16 operands as persistent weights.
pub fn matMulParDynamic(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, threads: usize) void {
    matMulParImpl(a, k, n, w, bias, out, threads, true);
}

fn matMulParImpl(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, threads: usize, dynamic_b: bool) void {
    const rows0 = @divTrunc(out.len, n);
    const quant_metal = !dynamic_b and ((w.dtype == .q8_0 or w.dtype == .q4_0) and k % 32 == 0 or w.dtype == .q4_k and k % 256 == 0);
    if (((!dynamic_b or w.dtype == .f32) or quant_metal) and metal.shouldUse(rows0, k, n)) {
        var done = false;
        if (w.dtype == .f32) {
            const wf: []align(1) const f32 = @ptrCast(w.bytes[0 .. n * k * 4]);
            done = if (dynamic_b) metal.gemmDynamic(std.heap.page_allocator, a[0 .. rows0 * k], wf, out[0 .. rows0 * n], rows0, k, n) else metal.gemm(std.heap.page_allocator, a[0 .. rows0 * k], wf, out[0 .. rows0 * n], rows0, k, n);
        } else if (w.dtype == .bf16) {
            done = metal.gemmBf16(std.heap.page_allocator, a[0 .. rows0 * k], w.bytes, out[0 .. rows0 * n], rows0, k, n);
        } else if (w.dtype == .q8_0) {
            done = metal.gemmQ8_0(std.heap.page_allocator, a[0 .. rows0 * k], w.bytes, out[0 .. rows0 * n], rows0, k, n);
        } else if (w.dtype == .q4_0) {
            done = metal.gemmQ4_0(std.heap.page_allocator, a[0 .. rows0 * k], w.bytes, out[0 .. rows0 * n], rows0, k, n);
        } else if (w.dtype == .q4_k) {
            done = metal.gemmQ4K(std.heap.page_allocator, a[0 .. rows0 * k], w.bytes, out[0 .. rows0 * n], rows0, k, n);
        }
        if (done) {
            if (bias) |b| {
                for (0..rows0) |i| {
                    for (0..n) |j| out[i * n + j] += b[j];
                }
            }
            return;
        }
    }
    if ((!dynamic_b or w.dtype == .f32) and vulkan.shouldUse(rows0, k, n)) {
        var done = false;
        if (w.dtype == .f32) {
            const wf: []align(1) const f32 = @ptrCast(w.bytes[0 .. n * k * 4]);
            done = vulkan.gemm(std.heap.page_allocator, a[0 .. rows0 * k], wf, out[0 .. rows0 * n], rows0, k, n);
        } else if (w.dtype == .bf16) {
            done = vulkan.gemmBf16(std.heap.page_allocator, a[0 .. rows0 * k], w.bytes, out[0 .. rows0 * n], rows0, k, n);
        }
        if (done) {
            if (bias) |b| {
                for (0..rows0) |i| {
                    for (0..n) |j| out[i * n + j] += b[j];
                }
            }
            return;
        }
    }
    const rows = @divTrunc(out.len, n);
    const work = @as(u128, rows) * @as(u128, n) * @as(u128, k);
    if ((w.dtype == .bf16 or w.dtype == .f16) and useSimd() and work >= (1 << 24) and rows >= 32) {
        if (packWeight(w, k, n)) |pkd| {
            defer std.heap.page_allocator.free(pkd);
            const Pctx = struct {
                pkd: []const f32,
                a: []const f32,
                k: usize,
                n: usize,
                bias: ?[]const f32,
                out: []f32,
            };
            const pfn = struct {
                fn f(ctx: *Pctx, block: usize) void {
                    const c0 = block * 2;
                    const c1 = @min(c0 + 2, ctx.n);
                    kc("matMulPackedF32Range", .{ ctx.pkd, ctx.a, ctx.k, ctx.n, ctx.bias, ctx.out, c0, c1 });
                }
            }.f;
            var pctx = Pctx{ .pkd = pkd, .a = a, .k = k, .n = n, .bias = bias, .out = out };
            pool.parRows(Pctx, &pctx, (n + 1) / 2, threads, pfn);
            return;
        }
    }
    if ((w.dtype == .f32 or w.dtype == .bf16) and useSimd()) {
        if (work < (1 << 21)) {
            if (w.dtype == .bf16) {
                kc("matMulBlockBf16", .{ a, k, n, w, bias, out, 0, rows, 0, n });
            } else {
                kc("matMulBlockF32", .{ a, k, n, w, bias, out, 0, rows, 0, n });
            }
            return;
        }
        var bctx = MatMulBlockCtx{ .a = a, .k = k, .n = n, .w = w, .bias = bias, .out = out, .rows = rows };
        const blocks = if (w.dtype == .f32) (n + f32_block_cols - 1) / f32_block_cols else (n + 1) / 2;
        pool.parRows(MatMulBlockCtx, &bctx, blocks, threads, matMulBlockFn);
        return;
    }
    if ((w.dtype == .q8_0 or w.dtype == .q4_0) and useSimd()) {
        // Panel path: each weight dequantized once per column block, then
        // the f32 tile cascade runs over all activation rows.
        const block_cols = kern.q8PanelCols(k);
        if (work < (1 << 21)) {
            if (w.dtype == .q8_0) {
                kc("matMulBlockQ8_0", .{ a, k, n, w, bias, out, 0, rows, 0, n });
            } else {
                kc("matMulBlockQ4_0", .{ a, k, n, w, bias, out, 0, rows, 0, n });
            }
            return;
        }
        var bctx = MatMulBlockCtx{ .a = a, .k = k, .n = n, .w = w, .bias = bias, .out = out, .rows = rows, .block_cols = block_cols };
        const blocks = (n + block_cols - 1) / block_cols;
        pool.parRows(MatMulBlockCtx, &bctx, blocks, threads, matMulBlockFn);
        return;
    }
    var ctx = MatMulCtx{ .a = a, .k = k, .n = n, .w = w, .bias = bias, .out = out, .rows = rows };
    if (work < (1 << 21)) {
        for (0..n) |j| matMulColFn(&ctx, j);
        return;
    }
    pool.parRows(MatMulCtx, &ctx, n, threads, matMulColFn);
}

pub fn matMul(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    const rows = @divTrunc(out.len, n);
    if (w.dtype == .f32 and useSimd()) {
        kc("matMulBlockF32", .{ a, k, n, w, bias, out, 0, rows, 0, n });
        return;
    }
    if (w.dtype == .bf16 and useSimd()) {
        kc("matMulBlockBf16", .{ a, k, n, w, bias, out, 0, rows, 0, n });
        return;
    }
    if (w.dtype == .q8_0 and useSimd()) {
        kc("matMulBlockQ8_0", .{ a, k, n, w, bias, out, 0, rows, 0, n });
        return;
    }
    if (w.dtype == .q4_0 and useSimd()) {
        kc("matMulBlockQ4_0", .{ a, k, n, w, bias, out, 0, rows, 0, n });
        return;
    }
    for (0..rows) |i| {
        const row_out = out[i * n ..][0..n];
        kcv("matMulVec", "matMulScalar", .{ a[i * k ..][0..k], k, n, w, bias, row_out });
    }
}

pub fn layerNorm(out: []f32, in: []const f32, weight: []const f32, bias: ?[]const f32, eps: f32) void {
    kc("layerNorm", .{ out, in, weight, bias, eps });
}
pub fn rmsNorm(out: []f32, in: []const f32, weight: []const f32, eps: f32) void {
    kc("rmsNorm", .{ out, in, weight, eps });
}
pub fn geluInPlace(x: []f32) void {
    kc("geluInPlace", .{ x });
}
pub fn reluInPlace(x: []f32) void {
    kc("reluInPlace", .{ x });
}
pub fn siluInPlace(x: []f32) void {
    kc("siluInPlace", .{ x });
}
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    kc("swiglu", .{ out, gate, up });
}
pub fn softmaxInPlace(x: []f32) void {
    kc("softmaxInPlace", .{ x });
}
pub fn addInPlace(a: []f32, b: []const f32) void {
    kc("addInPlace", .{ a, b });
}
pub fn addScaled(a: []f32, b: []const f32, s: f32) void {
    kc("addScaled", .{ a, b, s });
}
pub fn copyRow(dst: []f32, w: dt.TensorView, row: usize) void {
    kc("copyRow", .{ dst, w, row });
}
pub fn ropeQK(q: []f32, k: []f32, heads: usize, head_dim: usize, cos: []const f32, sin: []const f32, mode: anytype) void {
    kc("ropeQK", .{ q, k, heads, head_dim, cos, sin, mode });
}
pub fn attentionSingleHead(out: []f32, q: []const f32, kk: []const f32, vv: []const f32, tq: usize, tk: usize, d: usize, causal: bool, scores_buf: []f32) void {
    kc("attentionSingleHead", .{ out, q, kk, vv, tq, tk, d, causal, scores_buf });
}
const SoftmaxRowsCtx = struct {
    data: []f32,
    cols: usize,
};

fn softmaxRowFn(ctx: *SoftmaxRowsCtx, r: usize) void {
    kc("softmaxInPlace", .{ ctx.data[r * ctx.cols ..][0..ctx.cols] });
}

pub fn softmaxRowsPar(data: []f32, cols: usize, threads: usize) void {
    const rows = @divTrunc(data.len, cols);
    var ctx = SoftmaxRowsCtx{ .data = data, .cols = cols };
    if (rows * cols < (1 << 17)) {
        for (0..rows) |r| softmaxRowFn(&ctx, r);
        return;
    }
    pool.parRows(SoftmaxRowsCtx, &ctx, rows, threads, softmaxRowFn);
}

pub fn conv1dGEMM(alloc: std.mem.Allocator, out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, bias: ?[]const f32, t_out: usize, threads: usize) !void {
    const kk = cin * kernel;
    const col = try alloc.alloc(f32, t_out * kk);
    for (0..t_out) |t| {
        const base = @as(i64, @intCast(t * stride)) - @as(i64, @intCast(pad));
        for (0..cin) |ic| {
            for (0..kernel) |ki| {
                const src = base + @as(i64, @intCast(ki));
                var v: f32 = 0;
                if (src >= 0 and src < @as(i64, @intCast(t_in))) v = inp[ic * t_in + @as(usize, @intCast(src))];
                col[t * kk + ic * kernel + ki] = v;
            }
        }
    }
    const wview = dt.TensorView{ .bytes = std.mem.sliceAsBytes(w), .dtype = .f32, .shape = .{ cout, kk, 0, 0 }, .ndim = 2 };
    const gemm_out = try alloc.alloc(f32, t_out * cout);
    matMulPar(col, kk, cout, wview, bias, gemm_out, threads);
    for (0..cout) |oc| {
        for (0..t_out) |t| out[oc * t_out + t] = gemm_out[t * cout + oc];
    }
}

const RmsRowsCtx = struct {
    out: []f32,
    inp: []const f32,
    weight: []const f32,
    eps: f32,
    dim: usize,
};

fn rmsRowFn(ctx: *RmsRowsCtx, r: usize) void {
    kc("rmsNorm", .{ ctx.out[r * ctx.dim ..][0..ctx.dim], ctx.inp[r * ctx.dim ..][0..ctx.dim], ctx.weight, ctx.eps });
}

pub fn rmsNormRows(out: []f32, inp: []const f32, weight: []const f32, eps: f32, dim: usize, threads: usize) void {
    const rows = @divTrunc(inp.len, dim);
    var ctx = RmsRowsCtx{ .out = out, .inp = inp, .weight = weight, .eps = eps, .dim = dim };
    if (rows * dim < (1 << 17)) {
        for (0..rows) |r| rmsRowFn(&ctx, r);
        return;
    }
    pool.parRows(RmsRowsCtx, &ctx, rows, threads, rmsRowFn);
}

const Conv2dCtx = struct {
    out: []f32,
    inp: []const f32,
    w: []const f32,
    cin: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    bias: ?[]const f32,
};

fn conv2dOcFn(ctx: *Conv2dCtx, oc: usize) void {
    kc("conv2dOcS2P1", .{ ctx.out[oc * ctx.h_out * ctx.w_out ..][0 .. ctx.h_out * ctx.w_out],
        ctx.inp,
        ctx.w[oc * ctx.cin * 9 ..][0 .. ctx.cin * 9],
        if (ctx.bias) |b| b[oc] else 0,
        ctx.cin,
        ctx.h_in,
        ctx.w_in, });
}

pub fn conv2dS2P1Par(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, h_in: usize, w_in: usize, bias: ?[]const f32, threads: usize) void {
    const h_out = (h_in + 2 - 3) / 2 + 1;
    const w_out = (w_in + 2 - 3) / 2 + 1;
    const work = @as(u128, cout) * @as(u128, h_out * w_out) * @as(u128, cin) * 9;
    if (work >= (1 << 24) and metal.conv2dS2P1(std.heap.page_allocator, inp, w, bias, out, cin, cout, h_in, w_in)) return;
    if (work < (1 << 21)) {
        kc("conv2dS2P1", .{ out, inp, w, cin, cout, h_in, w_in, bias });
        return;
    }
    var ctx = Conv2dCtx{ .out = out, .inp = inp, .w = w, .cin = cin, .h_in = h_in, .w_in = w_in, .h_out = h_out, .w_out = w_out, .bias = bias };
    pool.parRows(Conv2dCtx, &ctx, cout, threads, conv2dOcFn);
}

const LnRowsCtx = struct {
    out: []f32,
    inp: []const f32,
    weight: []const f32,
    bias: ?[]const f32,
    eps: f32,
    dim: usize,
};

fn lnRowFn(ctx: *LnRowsCtx, r: usize) void {
    kc("layerNorm", .{ ctx.out[r * ctx.dim ..][0..ctx.dim], ctx.inp[r * ctx.dim ..][0..ctx.dim], ctx.weight, ctx.bias, ctx.eps });
}

pub fn layerNormRows(out: []f32, inp: []const f32, weight: []const f32, bias: ?[]const f32, eps: f32, dim: usize, threads: usize) void {
    const rows = @divTrunc(inp.len, dim);
    var ctx = LnRowsCtx{ .out = out, .inp = inp, .weight = weight, .bias = bias, .eps = eps, .dim = dim };
    if (rows * dim < (1 << 17)) {
        for (0..rows) |r| lnRowFn(&ctx, r);
        return;
    }
    pool.parRows(LnRowsCtx, &ctx, rows, threads, lnRowFn);
}
pub fn depthwiseConv1d(out: []f32, inp: []const f32, w: []const f32, channels: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, bias: ?[]const f32, t_out: usize) void {
    const work = @as(u128, channels) * @as(u128, t_out) * @as(u128, kernel);
    if (work >= (1 << 20) and metal.depthwiseConv1d(std.heap.page_allocator, inp, w, bias, out, channels, t_in, kernel, stride, pad, t_out)) return;
    kc("depthwiseConv1d", .{ out, inp, w, channels, t_in, kernel, stride, pad, bias, t_out });
}
pub fn conv2dS2P1(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, h_in: usize, w_in: usize, bias: ?[]const f32) void {
    kc("conv2dS2P1", .{ out, inp, w, cin, cout, h_in, w_in, bias });
}
pub fn depthwiseConv2dS2P1(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, channels: usize, h_in: usize, w_in: usize) void {
    kc("depthwiseConv2dS2P1", .{ out, inp, w, bias, channels, h_in, w_in });
}
pub fn conv2dCausalS2(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, h_in: usize, w_in: usize, bias: ?[]const f32) void {
    kc("conv2dCausalS2", .{ out, inp, w, cin, cout, h_in, w_in, bias });
}
pub fn depthwiseConv2dCausalS2(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, channels: usize, h_in: usize, w_in: usize) void {
    kc("depthwiseConv2dCausalS2", .{ out, inp, w, bias, channels, h_in, w_in });
}
pub fn pointwiseConv2d(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, cin: usize, cout: usize, h: usize, wdt: usize) void {
    kc("pointwiseConv2d", .{ out, inp, w, bias, cin, cout, h, wdt });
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

test "blocked f32 matmul matches scalar" {
    const a = [_]f32{ 1, 2, 3, 0.5, -1, 2, 4, 4, 0, 1, -2, 3, 2, 2, 2, 2, -3, 1, 0, 5 };
    const wdata = [_]f32{ 1, 0, -1, 2, 3, 0.5, 2, -2 };
    const w = dt.TensorView{ .bytes = std.mem.sliceAsBytes(wdata[0..]), .dtype = .f32, .shape = .{ 2, 4, 0, 0 }, .ndim = 2 };
    const bias = [_]f32{ 0.25, -0.5 };
    var expect: [10]f32 = undefined;
    kern.matMulScalar(a[0..], 4, 2, w, bias[0..], expect[0..]);
    var got: [10]f32 = undefined;
    kern.matMulBlockF32(a[0..], 4, 2, w, bias[0..], got[0..], 0, 5, 0, 2);
    for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-5);
    var sub: [10]f32 = @splat(9e9);
    kern.matMulBlockF32(a[0..], 4, 2, w, bias[0..], sub[0..], 2, 5, 0, 2);
    for (0..6) |idx| try std.testing.expectApproxEqAbs(expect[4 + idx], sub[4 + idx], 1e-5);
    var got2: [10]f32 = undefined;
    matMul(a[0..], 4, 2, w, bias[0..], got2[0..]);
    for (expect, got2) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-5);
    var got3: [10]f32 = undefined;
    matMulPar(a[0..], 4, 2, w, bias[0..], got3[0..], 2);
    for (expect, got3) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-5);

    const alloc = std.testing.allocator;
    const m2: usize = 9;
    const k2: usize = 37;
    const n2: usize = 5;
    const a2 = try alloc.alloc(f32, m2 * k2);
    defer alloc.free(a2);
    const w2data = try alloc.alloc(f32, n2 * k2);
    defer alloc.free(w2data);
    for (a2, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.7);
    for (w2data, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 1.3);
    const w2 = dt.TensorView{ .bytes = std.mem.sliceAsBytes(w2data), .dtype = .f32, .shape = .{ n2, k2, 0, 0 }, .ndim = 2 };
    const bias2 = [_]f32{ 0.1, -0.2, 0.3, 0, 1 };
    const exp2 = try alloc.alloc(f32, m2 * n2);
    defer alloc.free(exp2);
    kern.matMulScalar(a2, k2, n2, w2, bias2[0..], exp2);
    const got4 = try alloc.alloc(f32, m2 * n2);
    defer alloc.free(got4);
    matMulPar(a2, k2, n2, w2, bias2[0..], got4, 3);
    for (exp2, got4) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);

    const w2bf16 = try alloc.alloc(u8, n2 * k2 * 2);
    defer alloc.free(w2bf16);
    for (w2data, 0..) |v, idx| {
        const bits: u32 = @bitCast(v);
        const h: u16 = @truncate(bits >> 16);
        w2bf16[idx * 2] = @truncate(h);
        w2bf16[idx * 2 + 1] = @truncate(h >> 8);
    }
    const w2b = dt.TensorView{ .bytes = w2bf16, .dtype = .bf16, .shape = .{ n2, k2, 0, 0 }, .ndim = 2 };
    const exp3 = try alloc.alloc(f32, m2 * n2);
    defer alloc.free(exp3);
    kern.matMulScalar(a2, k2, n2, w2b, bias2[0..], exp3);
    const got5 = try alloc.alloc(f32, m2 * n2);
    defer alloc.free(got5);
    matMulPar(a2, k2, n2, w2b, bias2[0..], got5, 3);
    for (exp3, got5) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
}

test "q4_0 matvec matches the dequantized reference" {
    const a = std.testing.allocator;
    const rows: usize = 300;
    const cols: usize = 1024;
    const blocks = cols / 32;
    const bytes = try a.alloc(u8, rows * blocks * 18);
    defer a.free(bytes);
    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    for (0..rows * blocks) |bi| {
        const blk = bytes[bi * 18 ..][0..18];
        const scale: f16 = @floatCast(0.005 + rnd.float(f32) * 0.02);
        std.mem.writeInt(u16, blk[0..2], @bitCast(scale), .little);
        rnd.bytes(blk[2..18]);
    }
    const w = dt.TensorView{ .bytes = bytes, .dtype = .q4_0, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    for (x) |*v| v.* = rnd.float(f32) * 2 - 1;
    const bias = try a.alloc(f32, rows);
    defer a.free(bias);
    for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.1;
    const got = try a.alloc(f32, rows);
    defer a.free(got);
    const exp = try a.alloc(f32, rows);
    defer a.free(exp);
    matVec(w, x, bias, got, 4);
    kern.matVecScalar(wref, x, bias, exp);
    // The int8 path quantizes x to 8 bits per block of 32, as llama.cpp does,
    // so allow a small error relative to the row's magnitude.
    for (0..rows) |r| {
        var mag: f32 = 0;
        for (0..cols) |c| mag += @abs(ref[r * cols + c] * x[c]);
        try std.testing.expectApproxEqAbs(exp[r], got[r], mag * 1e-2 + 1e-4);
    }
}

test "q8 matvec and matmul match dequantized reference" {
    const gguf = @import("../loader/gguf.zig");
    const a = std.testing.allocator;
    const rows: usize = 65;
    const cols: usize = 256;
    const data = try a.alloc(f32, rows * cols);
    defer a.free(data);
    for (data, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.37) * 0.8;
    const entries = [_]gguf.WriteEntry{
        .{ .name = "w", .shape = &[_]usize{ rows, cols }, .data = data, .quantize_q8_0 = true },
    };
    const bytes = try gguf.writeGguf(a, "whisper", &.{}, entries[0..]);
    defer a.free(bytes);
    var table = @import("../loader/safetensors.zig").TensorTable.init(a);
    defer table.deinit();
    var parsed: gguf.Parsed = undefined;
    try gguf.loadGguf(a, bytes, &table, &parsed);
    defer parsed.meta.deinit();
    const w = table.get("w") orelse unreachable;
    try std.testing.expectEqual(dt.DType.q8_0, w.dtype);
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };

    const x = try a.alloc(f32, cols);
    defer a.free(x);
    for (x, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.19);
    const got_mv = try a.alloc(f32, rows);
    defer a.free(got_mv);
    const exp_mv = try a.alloc(f32, rows);
    defer a.free(exp_mv);
    matVec(w, x, null, got_mv, 4);
    kern.matVecScalar(wref, x, null, exp_mv);
    for (exp_mv, got_mv) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);

    const mrows: usize = 37;
    const amat = try a.alloc(f32, mrows * cols);
    defer a.free(amat);
    for (amat, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.11) * 0.5;
    const got_mm = try a.alloc(f32, mrows * rows);
    defer a.free(got_mm);
    const exp_mm = try a.alloc(f32, mrows * rows);
    defer a.free(exp_mm);
    matMulPar(amat, cols, rows, w, null, got_mm, 4);
    kern.matMulScalar(amat, cols, rows, wref, null, exp_mm);
    for (exp_mm, got_mm) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
}

test "q8 large shapes with bias match reference" {
    const gguf = @import("../loader/gguf.zig");
    const a = std.testing.allocator;
    const rows: usize = 3072;
    const cols: usize = 1024;
    const data = try a.alloc(f32, rows * cols);
    defer a.free(data);
    for (data, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx % 10007)) * 0.01) * 0.1;
    const entries = [_]gguf.WriteEntry{
        .{ .name = "w", .shape = &[_]usize{ rows, cols }, .data = data, .quantize_q8_0 = true },
    };
    const bytes = try gguf.writeGguf(a, "whisper", &.{}, entries[0..]);
    defer a.free(bytes);
    var table = @import("../loader/safetensors.zig").TensorTable.init(a);
    defer table.deinit();
    var parsed: gguf.Parsed = undefined;
    try gguf.loadGguf(a, bytes, &table, &parsed);
    defer parsed.meta.deinit();
    const w = table.get("w") orelse unreachable;
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const bias = try a.alloc(f32, rows);
    defer a.free(bias);
    for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 97)) * 0.01;
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    for (x, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx % 89)) * 0.05);
    const got = try a.alloc(f32, rows);
    defer a.free(got);
    const exp = try a.alloc(f32, rows);
    defer a.free(exp);
    matVec(w, x, bias, got, 6);
    kern.matVecScalar(wref, x, bias, exp);
    for (exp, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);

    const mrows: usize = 126;
    const amat = try a.alloc(f32, mrows * cols);
    defer a.free(amat);
    for (amat, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx % 503)) * 0.02) * 0.3;
    const got2 = try a.alloc(f32, mrows * rows);
    defer a.free(got2);
    const exp2 = try a.alloc(f32, mrows * rows);
    defer a.free(exp2);
    matMulPar(amat, cols, rows, w, bias, got2, 6);
    kern.matMulScalar(amat, cols, rows, wref, bias, exp2);
    for (exp2, got2) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
}

test "q8 matmulpar k4096 matches reference" {
    const gguf = @import("../loader/gguf.zig");
    const a = std.testing.allocator;
    const rows: usize = 768;
    const cols: usize = 4096;
    const data = try a.alloc(f32, rows * cols);
    defer a.free(data);
    for (data, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx % 4099)) * 0.013) * 0.05;
    const entries = [_]gguf.WriteEntry{
        .{ .name = "w", .shape = &[_]usize{ rows, cols }, .data = data, .quantize_q8_0 = true },
    };
    const bytes = try gguf.writeGguf(a, "whisper", &.{}, entries[0..]);
    defer a.free(bytes);
    var table = @import("../loader/safetensors.zig").TensorTable.init(a);
    defer table.deinit();
    var parsed: gguf.Parsed = undefined;
    try gguf.loadGguf(a, bytes, &table, &parsed);
    defer parsed.meta.deinit();
    const w = table.get("w") orelse unreachable;
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const mrows: usize = 126;
    const amat = try a.alloc(f32, mrows * cols);
    defer a.free(amat);
    for (amat, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx % 601)) * 0.021) * 0.4;
    const bias = try a.alloc(f32, rows);
    defer a.free(bias);
    for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 31)) * 0.02;
    const got = try a.alloc(f32, mrows * rows);
    defer a.free(got);
    const exp = try a.alloc(f32, mrows * rows);
    defer a.free(exp);
    matMulPar(amat, cols, rows, w, bias, got, 6);
    kern.matMulScalar(amat, cols, rows, wref, bias, exp);
    for (exp, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
}

test "q8 single-row matmulpar and nonpar matmul match reference" {
    const gguf = @import("../loader/gguf.zig");
    const a = std.testing.allocator;
    const rows: usize = 65;
    const cols: usize = 256;
    const data = try a.alloc(f32, rows * cols);
    defer a.free(data);
    for (data, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.29) * 0.6;
    const entries = [_]gguf.WriteEntry{
        .{ .name = "w", .shape = &[_]usize{ rows, cols }, .data = data, .quantize_q8_0 = true },
    };
    const bytes = try gguf.writeGguf(a, "whisper", &.{}, entries[0..]);
    defer a.free(bytes);
    var table = @import("../loader/safetensors.zig").TensorTable.init(a);
    defer table.deinit();
    var parsed: gguf.Parsed = undefined;
    try gguf.loadGguf(a, bytes, &table, &parsed);
    defer parsed.meta.deinit();
    const w = table.get("w") orelse unreachable;
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const bias = try a.alloc(f32, rows);
    defer a.free(bias);
    for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx % 13)) * 0.02;
    // M=1 (fused-dot path) and small M through matMulPar, plus nonpar matMul.
    for ([_]usize{ 1, 2, 7 }) |mrows| {
        const amat = try a.alloc(f32, mrows * cols);
        defer a.free(amat);
        for (amat, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.17) * 0.4;
        const got = try a.alloc(f32, mrows * rows);
        defer a.free(got);
        const exp = try a.alloc(f32, mrows * rows);
        defer a.free(exp);
        matMulPar(amat, cols, rows, w, bias, got, 4);
        kern.matMulScalar(amat, cols, rows, wref, bias, exp);
        for (exp, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
        matMul(amat, cols, rows, w, bias, got);
        for (exp, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);
    }
}

test "q4_k matvec and matmul match dequantized reference" {
    const a = std.testing.allocator;
    // Hand-built Q4_K: d = 1/16, dmin = 0, scale bits 16 (sc = 1.0), min bits 0
    // (mn = 0), so dequantized values are exactly the nibbles 0..15.
    const rows: usize = 16384;
    const cols: usize = 1024;
    const sbs = cols / 256;
    const bytes = try a.alloc(u8, rows * sbs * 144);
    defer a.free(bytes);
    var rng: u32 = 0x9e3779b9;
    const nextU = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.* >> 8;
        }
    }.f;
    for (0..rows * sbs) |sb| {
        const base = sb * 144;
        std.mem.writeInt(u16, bytes[base..][0..2], 0x3400, .little); // f16 0.0625
        std.mem.writeInt(u16, bytes[base + 2 ..][0..2], 0, .little); // dmin = 0
        var pk: u96 = 0;
        for (0..8) |g| pk |= @as(u96, 16) << @intCast(g * 6);
        std.mem.writeInt(u96, bytes[base + 4 ..][0..12], pk, .little);
        for (0..128) |i| {
            const lo = nextU(&rng) & 15;
            const hi = nextU(&rng) & 15;
            bytes[base + 16 + i] = @intCast(lo | (hi << 4));
        }
    }
    const w = dt.TensorView{ .bytes = bytes, .dtype = .q4_k, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };
    const ref = try w.materializeF32(a);
    defer a.free(ref);
    const wref = dt.TensorView{ .bytes = std.mem.sliceAsBytes(ref), .dtype = .f32, .shape = .{ rows, cols, 0, 0 }, .ndim = 2 };

    const x = try a.alloc(f32, cols);
    defer a.free(x);
    for (x, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.19);
    const got_mv = try a.alloc(f32, rows);
    defer a.free(got_mv);
    const exp_mv = try a.alloc(f32, rows);
    defer a.free(exp_mv);
    matVec(w, x, null, got_mv, 4);
    kern.matVecScalar(wref, x, null, exp_mv);
    for (exp_mv, got_mv) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-3);

    const mrows: usize = 512;
    const amat = try a.alloc(f32, mrows * cols);
    defer a.free(amat);
    for (amat, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.11) * 0.5;
    const got_mm = try a.alloc(f32, mrows * rows);
    defer a.free(got_mm);
    const exp_mm = try a.alloc(f32, mrows * rows);
    defer a.free(exp_mm);
    matMulPar(amat, cols, rows, w, null, got_mm, 4);
    kern.matMulScalar(amat, cols, rows, wref, null, exp_mm);
    for (exp_mm, got_mm) |e, g| try std.testing.expectApproxEqAbs(e, g, 2e-3);
}
