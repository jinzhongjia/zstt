const std = @import("std");
const builtin = @import("builtin");
const dt = @import("../loader/dtype.zig");

pub fn hasFeature(name: []const u8) bool {
    const ArchTable = @field(std.Target, @tagName(builtin.cpu.arch.family()));
    const F = ArchTable.Feature;
    inline for (std.enums.values(F)) |feat| {
        if (std.mem.eql(u8, @tagName(feat), name)) {
            return builtin.cpu.features.isEnabled(@backingInt(feat));
        }
    }
    return false;
}

pub const use_vector: bool = blk: {
    const arch = builtin.cpu.arch;
    break :blk switch (arch) {
        .x86_64 => hasFeature("avx2") and hasFeature("fma"),
        .aarch64 => hasFeature("neon"),
        .wasm32 => hasFeature("simd128"),
        else => false,
    };
};
pub const has_avxvnni: bool = hasFeature("avxvnni");
pub const has_dotprod: bool = hasFeature("dotprod");

pub fn dotF32Scalar(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0;
    for (a, 0..) |x, i| acc += x * b[i];
    return acc;
}

pub fn dotF32Vec(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    var acc2: V = @splat(0);
    var acc3: V = @splat(0);
    var i: usize = 0;
    while (i + 32 <= a.len) : (i += 32) {
        const a0: V = a[i..][0..8].*;
        const a1: V = a[i + 8 ..][0..8].*;
        const a2: V = a[i + 16 ..][0..8].*;
        const a3: V = a[i + 24 ..][0..8].*;
        const b0: V = b[i..][0..8].*;
        const b1: V = b[i + 8 ..][0..8].*;
        const b2: V = b[i + 16 ..][0..8].*;
        const b3: V = b[i + 24 ..][0..8].*;
        acc0 = @mulAdd(V, a0, b0, acc0);
        acc1 = @mulAdd(V, a1, b1, acc1);
        acc2 = @mulAdd(V, a2, b2, acc2);
        acc3 = @mulAdd(V, a3, b3, acc3);
    }
    while (i + 8 <= a.len) : (i += 8) {
        const va: V = a[i..][0..8].*;
        const vb: V = b[i..][0..8].*;
        acc0 = @mulAdd(V, va, vb, acc0);
    }
    var s: f32 = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

pub fn dotF32(a: []const f32, b: []const f32) f32 {
    if (!use_vector) return dotF32Scalar(a, b);
    return dotF32Vec(a, b);
}

fn dotF32Impl(comptime vec: bool, a: []const f32, b: []const f32) f32 {
    return if (vec) dotF32Vec(a, b) else dotF32Scalar(a, b);
}

pub fn dotI8Scalar(a: []const i8, b: []const i8) i32 {
    var acc: i32 = 0;
    for (a, 0..) |x, i| acc += @as(i32, x) * b[i];
    return acc;
}

pub fn dotI8Vec(a: []const i8, b: []const i8) i32 {
    const VA = @Vector(16, i8);
    const VB = @Vector(16, i32);
    var acc: VB = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) {
        const va: VA = a[i..][0..16].*;
        const vb: VA = b[i..][0..16].*;
        const wa: VB = @intCast(va);
        const wb: VB = @intCast(vb);
        acc += wa * wb;
    }
    var s: i32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += @as(i32, a[i]) * b[i];
    return s;
}

pub fn dotI8(a: []const i8, b: []const i8) i32 {
    if (!use_vector) return dotI8Scalar(a, b);
    return dotI8Vec(a, b);
}

// ---------------------------------------------------------------------------
// int8 GEMV for q8_0/q4_0 weights.
//
// The activation vector is quantized once per GEMV into q8 blocks of 32
// (scale = absmax / 127, values in [-127, 127]), then every weight block is
// multiplied in int8 and only the per-block sum is scaled in f32. On x86 this
// uses PMADDUBSW+PMADDWD (AVX2) or VPDPBUSD (AVX-VNNI / AVX512-VNNI); on Arm
// it uses SDOT when the target has dotprod. Results differ from the f32 path
// only by the activation rounding (relative error ~1e-3), as in llama.cpp.
// ---------------------------------------------------------------------------

const V32i8 = @Vector(32, i8);
const V32u8 = @Vector(32, u8);
const V8i32 = @Vector(8, i32);
const V8f32 = @Vector(8, f32);

// Zig's self-hosted x86 backend (the Debug default) has its own assembler,
// which does not know the VNNI mnemonics; LLVM-only intrinsics need LLVM too.
const use_llvm = builtin.zig_backend == .stage2_llvm;
const x86_int8 = builtin.cpu.arch == .x86_64 and hasFeature("avx2");
const x86_vnni256 = use_llvm and x86_int8 and (hasFeature("avxvnni") or (hasFeature("avx512vnni") and hasFeature("avx512vl")));
const x86_vnni_evex = x86_vnni256 and hasFeature("avx512vnni") and hasFeature("avx512vl");
const arm_sdot = use_llvm and builtin.cpu.arch == .aarch64 and hasFeature("dotprod");
const native_f16_cvt = (builtin.cpu.arch == .x86_64 and hasFeature("f16c")) or builtin.cpu.arch == .aarch64;

/// Whether this kernel build has a fast int8 dot product. Without one the
/// f32 dequantizing GEMV is as fast or faster, so callers keep using it.
pub const has_int8_dot: bool = x86_int8 or arm_sdot;

// x86 int8 instructions go through inline asm rather than LLVM intrinsics:
// these kernels are also compiled into higher-level variants of a baseline
// build, and a 256-bit intrinsic call would be lowered with the baseline C
// ABI (vectors passed in memory), which LLVM rejects.
inline fn x86Psignb(a: V32i8, s: V32i8) V32i8 {
    return asm ("vpsignb %[s], %[a], %[r]"
        : [r] "=x" (-> V32i8),
        : [a] "x" (a),
          [s] "x" (s),
    );
}
inline fn x86Maddubs(u: V32u8, s: V32i8) @Vector(16, i16) {
    return asm ("vpmaddubsw %[s], %[u], %[r]"
        : [r] "=x" (-> @Vector(16, i16)),
        : [u] "x" (u),
          [s] "x" (s),
    );
}
inline fn x86Maddwd(a: @Vector(16, i16), b: @Vector(16, i16)) V8i32 {
    return asm ("vpmaddwd %[b], %[a], %[r]"
        : [r] "=x" (-> V8i32),
        : [a] "x" (a),
          [b] "x" (b),
    );
}
inline fn x86Dpbusd(u: V32u8, s: V32i8) V8i32 {
    return asm ((if (x86_vnni_evex) "" else "{vex} ") ++ "vpdpbusd %[s], %[u], %[r]"
        : [r] "=x" (-> V8i32),
        : [u] "x" (u),
          [s] "x" (s),
          [z] "0" (@as(V8i32, @splat(0))),
    );
}
extern fn @"llvm.aarch64.neon.sdot.v4i32.v16i8"(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(4, i32);

/// Partial sums of the 32 products w[i] * x[i], spread over 8 lanes.
/// `x` must stay in [-127, 127]; `w` may use the full i8 range.
inline fn dotBlock32(w: V32i8, x: V32i8) V8i32 {
    if (comptime x86_int8) {
        // |w| as u8 times x carrying w's sign: exact, no i16 saturation
        // because |w| <= 128 and |x| <= 127.
        const aw: V32u8 = @bitCast(x86Psignb(w, w));
        const sx = x86Psignb(x, w);
        if (comptime x86_vnni256) return x86Dpbusd(aw, sx);
        return x86Maddwd(x86Maddubs(aw, sx), @splat(1));
    }
    if (comptime arm_sdot) {
        const w_lo: @Vector(16, i8) = @shuffle(i8, w, undefined, std.simd.iota(i32, 16));
        const w_hi: @Vector(16, i8) = @shuffle(i8, w, undefined, std.simd.iota(i32, 16) + @as(@Vector(16, i32), @splat(16)));
        const x_lo: @Vector(16, i8) = @shuffle(i8, x, undefined, std.simd.iota(i32, 16));
        const x_hi: @Vector(16, i8) = @shuffle(i8, x, undefined, std.simd.iota(i32, 16) + @as(@Vector(16, i32), @splat(16)));
        const lo = @"llvm.aarch64.neon.sdot.v4i32.v16i8"(@splat(0), w_lo, x_lo);
        const hi = @"llvm.aarch64.neon.sdot.v4i32.v16i8"(@splat(0), w_hi, x_hi);
        return std.simd.join(lo, hi);
    }
    const w32: @Vector(32, i32) = w;
    const x32: @Vector(32, i32) = x;
    const p = w32 * x32;
    const a: @Vector(16, i32) = @shuffle(i32, p, undefined, std.simd.iota(i32, 16)) + @shuffle(i32, p, undefined, std.simd.iota(i32, 16) + @as(@Vector(16, i32), @splat(16)));
    return @shuffle(i32, a, undefined, std.simd.iota(i32, 8)) + @shuffle(i32, a, undefined, std.simd.iota(i32, 8) + @as(@Vector(8, i32), @splat(8)));
}

/// Quantize `x` (length a multiple of 32) to q8 blocks: `q` gets the int8
/// values and `scales` one f32 scale per 32 values.
pub fn quantizeRowQ8(x: []const f32, q: []i8, scales: []f32) void {
    const nb = x.len / 32;
    const V = @Vector(32, f32);
    for (0..nb) |b| {
        const v: V = x[b * 32 ..][0..32].*;
        const amax = @reduce(.Max, @abs(v));
        const d = amax / 127.0;
        scales[b] = d;
        const inv: V = @splat(if (d == 0) 0 else 1.0 / d);
        const r = @round(v * inv);
        const qi: @Vector(32, i32) = @intFromFloat(r);
        const qv: @Vector(32, i8) = @intCast(qi);
        q[b * 32 ..][0..32].* = qv;
    }
}

fn dotRowQ8_0Q8(row_bytes: []const u8, xq: []const i8, xs: []const f32) f32 {
    const nb = xs.len;
    var acc0: V8f32 = @splat(0);
    var acc1: V8f32 = @splat(0);
    var b: usize = 0;
    while (b + 2 <= nb) : (b += 2) {
        inline for (0..2) |u| {
            const blk = row_bytes[(b + u) * 34 ..][0..34];
            const d = blockScale(blk[0..2]) * xs[b + u];
            const s = dotBlock32(@bitCast(blk[2..34].*), xq[(b + u) * 32 ..][0..32].*);
            if (u == 0) {
                acc0 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc0);
            } else {
                acc1 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc1);
            }
        }
    }
    if (b < nb) {
        const blk = row_bytes[b * 34 ..][0..34];
        const d = blockScale(blk[0..2]) * xs[b];
        const s = dotBlock32(@bitCast(blk[2..34].*), xq[b * 32 ..][0..32].*);
        acc0 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc0);
    }
    return @reduce(.Add, acc0 + acc1);
}

/// f16 block scale; a single conversion instruction where the CPU has one
/// (F16C on x86, always on aarch64).
inline fn blockScale(p: *const [2]u8) f32 {
    const bits = std.mem.readInt(u16, p, .little);
    if (comptime native_f16_cvt) {
        return @floatCast(@as(f16, @bitCast(bits)));
    }
    return f16ToF32Fast(bits);
}

inline fn unpackQ4_0(qs: *const [16]u8) V32i8 {
    const raw: @Vector(16, u8) = qs.*;
    const lo = raw & @as(@Vector(16, u8), @splat(0x0F));
    const hi = raw >> @as(@Vector(16, u3), @splat(4));
    const both: V32u8 = std.simd.join(lo, hi);
    return @as(V32i8, @bitCast(both)) - @as(V32i8, @splat(8));
}

fn dotRowQ4_0Q8(row_bytes: []const u8, xq: []const i8, xs: []const f32) f32 {
    const nb = xs.len;
    var acc0: V8f32 = @splat(0);
    var acc1: V8f32 = @splat(0);
    var b: usize = 0;
    while (b + 2 <= nb) : (b += 2) {
        inline for (0..2) |u| {
            const blk = row_bytes[(b + u) * 18 ..][0..18];
            const d = blockScale(blk[0..2]) * xs[b + u];
            const s = dotBlock32(unpackQ4_0(blk[2..18]), xq[(b + u) * 32 ..][0..32].*);
            if (u == 0) {
                acc0 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc0);
            } else {
                acc1 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc1);
            }
        }
    }
    if (b < nb) {
        const blk = row_bytes[b * 18 ..][0..18];
        const d = blockScale(blk[0..2]) * xs[b];
        const s = dotBlock32(unpackQ4_0(blk[2..18]), xq[b * 32 ..][0..32].*);
        acc0 = @mulAdd(V8f32, @floatFromInt(s), @splat(d), acc0);
    }
    return @reduce(.Add, acc0 + acc1);
}

/// One GEMV output row for a q8_0 or q4_0 weight against activations that
/// `quantizeRowQ8` already quantized (`xs.len` = K / 32 blocks).
pub fn matVecRowQ8Act(w: dt.TensorView, xq: []const i8, xs: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    const nb = xs.len;
    const v = switch (w.dtype) {
        .q8_0 => dotRowQ8_0Q8(w.bytes[row * nb * 34 ..][0 .. nb * 34], xq, xs),
        .q4_0 => dotRowQ4_0Q8(w.bytes[row * nb * 18 ..][0 .. nb * 18], xq, xs),
        else => unreachable,
    };
    out_row.* = v + if (bias) |bb| bb[row] else 0;
}

test "int8 q8_0/q4_0 GEMV rows match the f32 dequantized dot" {
    var prng = std.Random.DefaultPrng.init(7);
    const rnd = prng.random();
    const k = 96;
    var x: [k]f32 = undefined;
    for (&x) |*e| e.* = rnd.float(f32) * 4 - 2;
    var xq: [k]i8 = undefined;
    var xs: [k / 32]f32 = undefined;
    quantizeRowQ8(&x, &xq, &xs);
    inline for (.{ dt.DType.q8_0, dt.DType.q4_0 }) |dtype| {
        const bi = dtype.blockInfo().?;
        var bytes: [(k / 32) * 34]u8 = undefined;
        const wb = bytes[0 .. (k / 32) * bi.bytes];
        rnd.bytes(wb);
        for (0..k / 32) |b| std.mem.writeInt(u16, wb[b * bi.bytes ..][0..2], dt.f32ToF16(0.05), .little);
        if (dtype == .q8_0) wb[2] = 0x80; // -128 must stay exact
        var deq: [k]f32 = undefined;
        for (0..k / 32) |b| {
            if (dtype == .q8_0) dt.dequantQ8_0(wb[b * bi.bytes ..][0..bi.bytes], deq[b * 32 ..][0..32]) else dt.dequantQ4_0(wb[b * bi.bytes ..][0..bi.bytes], deq[b * 32 ..][0..32]);
        }
        var want: f32 = 0;
        var mag: f32 = 0;
        for (deq, x) |a, b| {
            want += a * b;
            mag += @abs(a * b);
        }
        const w = dt.TensorView{ .bytes = wb, .dtype = dtype, .shape = .{ 1, k, 0, 0 }, .ndim = 2 };
        var got: f32 = undefined;
        matVecRowQ8Act(w, &xq, &xs, null, &got, 0);
        try std.testing.expectApproxEqAbs(want, got, mag * 5e-3);
    }
}

/// Branch-light f16->f32 for q8 scales: identical results to dt.f16ToF32
/// (normal/subnormal/inf/nan all covered; the rare exp==0/31 cases delegate).
fn f16ToF32Fast(h: u16) f32 {
    const exp = (h >> 10) & 0x1f;
    if (exp == 0 or exp == 31) return dt.f16ToF32(h);
    const bits: u32 = (@as(u32, h & 0x8000) << 16) | (@as(u32, @intCast(@as(i32, exp) - 15 + 127)) << 23) | (@as(u32, h & 0x3ff) << 13);
    return @bitCast(bits);
}

/// Vectorized dequantize of one q8_0 block (34 bytes -> 32 f32 values).
/// Values are bit-identical to the scalar dt.dequantQ8_0: scale * float(i8).
fn dequantQ8Vec(block: []const u8, out: []f32) void {
    const scale: f32 = f16ToF32Fast(std.mem.readInt(u16, block[0..2], .little));
    const sv: @Vector(16, f32) = @splat(scale);
    inline for (0..2) |ch| {
        const raw: @Vector(16, i8) = @bitCast(block[2 + ch * 16 ..][0..16].*);
        const wi: @Vector(16, i32) = @intCast(@as(@Vector(16, i16), @intCast(raw)));
        const wf: @Vector(16, f32) = @as(@Vector(16, f32), @floatFromInt(wi));
        out[ch * 16 ..][0..16].* = wf * sv;
    }
}

/// Fused dequant+FMA dot for one q8_0 weight row: each 32-wide block is
/// converted in registers (no f32 scratch store/load) and folded straight
/// into two vector accumulators.
fn dotRowQ8Vec(w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
    const V = @Vector(16, f32);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    const blocks_per_row = k / 32;
    const row_bytes = blocks_per_row * 34;
    const base = row * row_bytes;
    for (0..blocks_per_row) |bidx| {
        const blk = w.bytes[base + bidx * 34 ..][0..34];
        const scale: f32 = f16ToF32Fast(std.mem.readInt(u16, blk[0..2], .little));
        const sv: @Vector(16, f32) = @splat(scale);
        const xb = bidx * 32;
        inline for (0..2) |ch| {
            const raw: @Vector(16, i8) = @bitCast(blk[2 + ch * 16 ..][0..16].*);
            const wi: @Vector(16, i32) = @intCast(@as(@Vector(16, i16), @intCast(raw)));
            const wf: @Vector(16, f32) = @as(@Vector(16, f32), @floatFromInt(wi)) * sv;
            const xv: @Vector(16, f32) = x[xb + ch * 16 ..][0..16].*;
            if (ch == 0) {
                acc0 = @mulAdd(@Vector(16, f32), xv, wf, acc0);
            } else {
                acc1 = @mulAdd(@Vector(16, f32), xv, wf, acc1);
            }
        }
    }
    return @reduce(.Add, acc0 + acc1);
}

/// Vectorized dequantize of one q4_0 block (18 bytes -> 32 f32 values).
/// Values are bit-identical to the scalar dt.dequantQ4_0 layout: low nibbles
/// cover elements 0..15 and high nibbles cover elements 16..31.
fn dequantQ4Vec(block: []const u8, out: []f32) void {
    const V = @Vector(16, f32);
    const VI = @Vector(16, i32);
    const VU8 = @Vector(16, u8);
    const scale: f32 = f16ToF32Fast(std.mem.readInt(u16, block[0..2], .little));
    const sv: V = @splat(scale);
    const raw: VU8 = @bitCast(block[2..][0..16].*);
    const lo_u = raw & @as(VU8, @splat(0x0F));
    const hi_u = raw >> @as(VU8, @splat(4));
    const eight: VI = @splat(8);
    const lo_i: VI = @as(VI, @intCast(lo_u)) - eight;
    const hi_i: VI = @as(VI, @intCast(hi_u)) - eight;
    out[0..16].* = @as(V, @floatFromInt(lo_i)) * sv;
    out[16..32].* = @as(V, @floatFromInt(hi_i)) * sv;
}

/// Fused dequant+FMA dot for one q4_0 weight row. q4_0 stores the low
/// nibbles for elements 0..15 and the high nibbles for elements 16..31 in
/// each 16-byte payload, so the two halves are accumulated independently.
fn dotRowQ4Vec(w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
    const V = @Vector(16, f32);
    const VI = @Vector(16, i32);
    const VU8 = @Vector(16, u8);
    var acc0: V = @splat(0);
    var acc1: V = @splat(0);
    const blocks_per_row = k / 32;
    const row_bytes = blocks_per_row * 18;
    const base = row * row_bytes;
    const nib_mask: VU8 = @splat(0x0F);
    const shift4: VU8 = @splat(4);
    const eight: VI = @splat(8);
    for (0..blocks_per_row) |bidx| {
        const blk = w.bytes[base + bidx * 18 ..][0..18];
        const scale: f32 = f16ToF32Fast(std.mem.readInt(u16, blk[0..2], .little));
        const sv: V = @splat(scale);
        const raw: VU8 = @bitCast(blk[2..][0..16].*);
        const lo_u = raw & nib_mask;
        const hi_u = raw >> shift4;
        const lo_i: VI = @as(VI, @intCast(lo_u)) - eight;
        const hi_i: VI = @as(VI, @intCast(hi_u)) - eight;
        const lo_f = @as(V, @floatFromInt(lo_i)) * sv;
        const hi_f = @as(V, @floatFromInt(hi_i)) * sv;
        const xb = bidx * 32;
        const xlo: V = x[xb..][0..16].*;
        const xhi: V = x[xb + 16 ..][0..16].*;
        acc0 = @mulAdd(V, xlo, lo_f, acc0);
        acc1 = @mulAdd(V, xhi, hi_f, acc1);
    }
    return @reduce(.Add, acc0 + acc1);
}

fn dotRowQuantImpl(comptime vec: bool, w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
    if (vec and w.dtype == .q8_0) return dotRowQ8Vec(w, row, x, k);
    if (vec and w.dtype == .q4_0) return dotRowQ4Vec(w, row, x, k);
    var acc: f32 = 0;
    var buf: [256]f32 = undefined;
    const bi = w.dtype.blockInfo() orelse unreachable;
    const row_elems = k;
    const blocks_per_row = row_elems / bi.elems;
    const row_bytes = blocks_per_row * bi.bytes;
    const base = row * row_bytes;
    for (0..blocks_per_row) |bidx| {
        const blk = w.bytes[base + bidx * bi.bytes ..][0..bi.bytes];
        const n = @min(bi.elems, buf.len);
        switch (w.dtype) {
            .q8_0 => dt.dequantQ8_0(blk, buf[0..n]),
            .q4_0 => dt.dequantQ4_0(blk, buf[0..n]),
            .q4_k => {
                const full = blk;
                if (full.len < 144) unreachable;
                dt.dequantQ4K(full, buf[0..256]);
            },
            else => unreachable,
        }
        acc += dotF32Impl(vec, x[bidx * bi.elems ..][0..n], buf[0..n]);
    }
    return acc;
}

fn dotRowPlainImpl(comptime vec: bool, w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
    return switch (w.dtype) {
        .f32 => blk: {
            const off = row * k * 4;
            const row_slice = w.bytes[off..][0 .. k * 4];
            if (@intFromPtr(row_slice.ptr) % 4 == 0) {
                const f32s: []align(1) const f32 = @ptrCast(row_slice);
                const aligned: []const f32 = @alignCast(f32s);
                break :blk dotF32Impl(vec, x[0..k], aligned);
            }
            var acc: f32 = 0;
            for (0..k) |j| {
                const wv: f32 = @bitCast(std.mem.readInt(u32, row_slice[j * 4 ..][0..4], .little));
                acc += x[j] * wv;
            }
            break :blk acc;
        },
        .f16, .bf16 => blk: {
            const off = row * k * 2;
            if (!vec) {
                var acc: f32 = 0;
                for (0..k) |j| {
                    const u = std.mem.readInt(u16, w.bytes[off + j * 2 ..][0..2], .little);
                    const wv = if (w.dtype == .f16) dt.f16ToF32(u) else dt.bf16ToF32(u);
                    acc += x[j] * wv;
                }
                break :blk acc;
            }
            const V8 = @Vector(8, f32);
            const u16s: []align(1) const u16 = @ptrCast(w.bytes[off..][0 .. k * 2]);
            const conv8 = struct {
                fn f(wdtype: dt.DType, raw_vec: @Vector(8, u16)) V8 {
                    if (wdtype == .bf16) {
                        const widened: @Vector(8, u32) = @intCast(raw_vec);
                        const shifted: @Vector(8, u32) = widened *% @as(@Vector(8, u32), @splat(65536));
                        return @bitCast(shifted);
                    }
                    const f16vec: @Vector(8, f16) = @bitCast(raw_vec);
                    return @floatCast(f16vec);
                }
            }.f;
            var acc0: V8 = @splat(0);
            var acc1: V8 = @splat(0);
            var acc2: V8 = @splat(0);
            var acc3: V8 = @splat(0);
            var j: usize = 0;
            while (j + 32 <= k) : (j += 32) {
                acc0 += conv8(w.dtype, u16s[j..][0..8].*) * @as(V8, x[j..][0..8].*);
                acc1 += conv8(w.dtype, u16s[j + 8 ..][0..8].*) * @as(V8, x[j + 8 ..][0..8].*);
                acc2 += conv8(w.dtype, u16s[j + 16 ..][0..8].*) * @as(V8, x[j + 16 ..][0..8].*);
                acc3 += conv8(w.dtype, u16s[j + 24 ..][0..8].*) * @as(V8, x[j + 24 ..][0..8].*);
            }
            while (j + 8 <= k) : (j += 8) {
                acc0 += conv8(w.dtype, u16s[j..][0..8].*) * @as(V8, x[j..][0..8].*);
            }
            var acc: f32 = @reduce(.Add, acc0 + acc1 + acc2 + acc3);
            while (j < k) : (j += 1) {
                const u = std.mem.readInt(u16, w.bytes[off + j * 2 ..][0..2], .little);
                const wv = if (w.dtype == .f16) dt.f16ToF32(u) else dt.bf16ToF32(u);
                acc += x[j] * wv;
            }
            break :blk acc;
        },
        else => dotRowQuantImpl(vec, w, row, x, k),
    };
}

fn dotRowPlain(w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
    return dotRowPlainImpl(use_vector, w, row, x, k);
}

pub fn matVecRowImpl(comptime vec: bool, w: dt.TensorView, x: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    const k = w.dim(1);
    var v = dotRowPlainImpl(vec, w, row, x, k);
    if (bias) |b| v += b[row];
    out_row.* = v;
}
pub fn matVecRow(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    matVecRowImpl(use_vector, w, x, bias, out_row, row);
}
pub fn matVecRowVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    matVecRowImpl(true, w, x, bias, out_row, row);
}
pub fn matVecRowScalar(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out_row: *f32, row: usize) void {
    matVecRowImpl(false, w, x, bias, out_row, row);
}

pub fn matVecImpl(comptime vec: bool, w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32) void {
    const m = w.dim(0);
    for (0..m) |r| matVecRowImpl(vec, w, x, bias, &out[r], r);
}
pub fn matVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32) void {
    matVecImpl(use_vector, w, x, bias, out);
}
pub fn matVecVec(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32) void {
    matVecImpl(true, w, x, bias, out);
}
pub fn matVecScalar(w: dt.TensorView, x: []const f32, bias: ?[]const f32, out: []f32) void {
    matVecImpl(false, w, x, bias, out);
}

pub fn matMulImpl(comptime vec: bool, a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    if (vec and w.dtype == .q8_0 and n > 0) {
        const rows = @divTrunc(out.len, n);
        matMulBlockQ8_0(a, k, n, w, bias, out, 0, rows, 0, n);
        return;
    }
    const rows = @divTrunc(out.len, n);
    for (0..n) |j| {
        const bj: f32 = if (bias) |b| b[j] else 0;
        for (0..rows) |i| {
            out[i * n + j] = dotRowPlainImpl(vec, w, j, a[i * k ..][0..k], k) + bj;
        }
    }
}
fn loadWVecBf16(wu: []align(1) const u16, idx: usize) @Vector(8, f32) {
    const raw: @Vector(8, u16) = wu[idx..][0..8].*;
    const widened: @Vector(8, u32) = @intCast(raw);
    const shifted: @Vector(8, u32) = widened *% @as(@Vector(8, u32), @splat(65536));
    return @bitCast(shifted);
}

fn matMulBlockBf16Impl(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    const V = @Vector(8, f32);
    const wu: []align(1) const u16 = @ptrCast(w.bytes[0 .. n * k * 2]);
    var r = row_begin;
    while (r < row_end) : (r += 4) {
        const rows_here = @min(4, row_end - r);
        var c = col_begin;
        while (c < col_end) : (c += 2) {
            const cols_here = @min(2, col_end - c);
            if (rows_here == 4 and cols_here == 2) {
                var acc00: V = @splat(0);
                var acc01: V = @splat(0);
                var acc10: V = @splat(0);
                var acc11: V = @splat(0);
                var acc20: V = @splat(0);
                var acc21: V = @splat(0);
                var acc30: V = @splat(0);
                var acc31: V = @splat(0);
                var i: usize = 0;
                while (i + 8 <= k) : (i += 8) {
                    const a0: V = a[r * k + i ..][0..8].*;
                    const a1: V = a[(r + 1) * k + i ..][0..8].*;
                    const a2: V = a[(r + 2) * k + i ..][0..8].*;
                    const a3: V = a[(r + 3) * k + i ..][0..8].*;
                    const w0 = loadWVecBf16(wu, c * k + i);
                    const w1 = loadWVecBf16(wu, (c + 1) * k + i);
                    acc00 = @mulAdd(V, a0, w0, acc00);
                    acc01 = @mulAdd(V, a0, w1, acc01);
                    acc10 = @mulAdd(V, a1, w0, acc10);
                    acc11 = @mulAdd(V, a1, w1, acc11);
                    acc20 = @mulAdd(V, a2, w0, acc20);
                    acc21 = @mulAdd(V, a2, w1, acc21);
                    acc30 = @mulAdd(V, a3, w0, acc30);
                    acc31 = @mulAdd(V, a3, w1, acc31);
                }
                var t00: f32 = @reduce(.Add, acc00);
                var t01: f32 = @reduce(.Add, acc01);
                var t10: f32 = @reduce(.Add, acc10);
                var t11: f32 = @reduce(.Add, acc11);
                var t20: f32 = @reduce(.Add, acc20);
                var t21: f32 = @reduce(.Add, acc21);
                var t30: f32 = @reduce(.Add, acc30);
                var t31: f32 = @reduce(.Add, acc31);
                while (i < k) : (i += 1) {
                    const w0 = dt.bf16ToF32(wu[c * k + i]);
                    const w1 = dt.bf16ToF32(wu[(c + 1) * k + i]);
                    t00 += a[r * k + i] * w0;
                    t01 += a[r * k + i] * w1;
                    t10 += a[(r + 1) * k + i] * w0;
                    t11 += a[(r + 1) * k + i] * w1;
                    t20 += a[(r + 2) * k + i] * w0;
                    t21 += a[(r + 2) * k + i] * w1;
                    t30 += a[(r + 3) * k + i] * w0;
                    t31 += a[(r + 3) * k + i] * w1;
                }
                const b0: f32 = if (bias) |b| b[c] else 0;
                const b1: f32 = if (bias) |b| b[c + 1] else 0;
                out[r * n + c] = t00 + b0;
                out[r * n + c + 1] = t01 + b1;
                out[(r + 1) * n + c] = t10 + b0;
                out[(r + 1) * n + c + 1] = t11 + b1;
                out[(r + 2) * n + c] = t20 + b0;
                out[(r + 2) * n + c + 1] = t21 + b1;
                out[(r + 3) * n + c] = t30 + b0;
                out[(r + 3) * n + c + 1] = t31 + b1;
            } else {
                for (0..rows_here) |ri| {
                    for (0..cols_here) |ci| {
                        const bj: f32 = if (bias) |b| b[c + ci] else 0;
                        out[(r + ri) * n + c + ci] = dotRowPlainImpl(true, w, c + ci, a[(r + ri) * k ..][0..k], k) + bj;
                    }
                }
            }
        }
    }
}

/// f32 register tile: RT rows x CT columns of VL-wide vectors accumulated
/// with fused multiply-add. The (RT, CT, VL) triples in use are chosen so
/// accumulators plus loaded operands fit in the 32 NEON registers.
fn matMulTileF32(comptime RT: usize, comptime CT: usize, comptime VL: usize, a: []const f32, k: usize, n: usize, wf: []align(1) const f32, bias: ?[]const f32, out: []f32, r: usize, c: usize, wcol: usize) void {
    const V = @Vector(VL, f32);
    var acc: [RT][CT]V = undefined;
    inline for (0..RT) |ri| {
        inline for (0..CT) |ci| acc[ri][ci] = @splat(0);
    }
    var i: usize = 0;
    while (i + VL <= k) : (i += VL) {
        var av: [RT]V = undefined;
        inline for (0..RT) |ri| av[ri] = a[(r + ri) * k + i ..][0..VL].*;
        var wv: [CT]V = undefined;
        inline for (0..CT) |ci| wv[ci] = wf[(wcol + ci) * k + i ..][0..VL].*;
        inline for (0..RT) |ri| {
            inline for (0..CT) |ci| acc[ri][ci] = @mulAdd(V, av[ri], wv[ci], acc[ri][ci]);
        }
    }
    inline for (0..RT) |ri| {
        inline for (0..CT) |ci| {
            var t: f32 = @reduce(.Add, acc[ri][ci]);
            var it = i;
            while (it < k) : (it += 1) t += a[(r + ri) * k + it] * wf[(wcol + ci) * k + it];
            const bj: f32 = if (bias) |b| b[c + ci] else 0;
            out[(r + ri) * n + c + ci] = t + bj;
        }
    }
}

fn matMulColDotF32(comptime RT: usize, a: []const f32, k: usize, n: usize, wf: []align(1) const f32, bias: ?[]const f32, out: []f32, r: usize, c: usize, wcol: usize) void {
    const V = @Vector(8, f32);
    const bj: f32 = if (bias) |b| b[c] else 0;
    inline for (0..RT) |ri| {
        var acc0: V = @splat(0);
        var acc1: V = @splat(0);
        var i: usize = 0;
        while (i + 16 <= k) : (i += 16) {
            const av0: V = a[(r + ri) * k + i ..][0..8].*;
            const av1: V = a[(r + ri) * k + i + 8 ..][0..8].*;
            const wv0: V = wf[wcol * k + i ..][0..8].*;
            const wv1: V = wf[wcol * k + i + 8 ..][0..8].*;
            acc0 = @mulAdd(V, av0, wv0, acc0);
            acc1 = @mulAdd(V, av1, wv1, acc1);
        }
        var t: f32 = @reduce(.Add, acc0 + acc1);
        while (i < k) : (i += 1) t += a[(r + ri) * k + i] * wf[wcol * k + i];
        out[(r + ri) * n + c] = t + bj;
    }
}

/// Tile cascade over f32 weights whose row `wcol0` holds absolute column
/// `col_begin` (wcol0 == col_begin for a full f32 matrix; wcol0 == 0 for a
/// dequantized q8 panel covering col_begin..col_end).
fn matMulBlockF32Weights(a: []const f32, k: usize, n: usize, wf: []align(1) const f32, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize, wcol0: usize) void {
    var r = row_begin;
    // 5x4 tile measured fastest on M5; leftover rows fall back to 4x2/1-row.
    while (r + 5 <= row_end) : (r += 5) {
        var c = col_begin;
        var wc = wcol0;
        while (c + 4 <= col_end) : (c += 4) {
            matMulTileF32(5, 4, 4, a, k, n, wf, bias, out, r, c, wc);
            wc += 4;
        }
        while (c + 2 <= col_end) : (c += 2) {
            matMulTileF32(5, 2, 4, a, k, n, wf, bias, out, r, c, wc);
            wc += 2;
        }
        while (c < col_end) : (c += 1) {
            matMulColDotF32(5, a, k, n, wf, bias, out, r, c, wc);
            wc += 1;
        }
    }
    while (r + 4 <= row_end) : (r += 4) {
        var c = col_begin;
        var wc = wcol0;
        while (c + 2 <= col_end) : (c += 2) {
            matMulTileF32(4, 2, 8, a, k, n, wf, bias, out, r, c, wc);
            wc += 2;
        }
        while (c < col_end) : (c += 1) {
            matMulColDotF32(4, a, k, n, wf, bias, out, r, c, wc);
            wc += 1;
        }
    }
    while (r < row_end) : (r += 1) {
        var c = col_begin;
        var wc = wcol0;
        while (c < col_end) : (c += 1) {
            matMulColDotF32(1, a, k, n, wf, bias, out, r, c, wc);
            wc += 1;
        }
    }
}

pub fn matMulBlockF32(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    const wf: []align(1) const f32 = @ptrCast(w.bytes[0 .. n * k * 4]);
    matMulBlockF32Weights(a, k, n, wf, bias, out, row_begin, row_end, col_begin, col_end, col_begin);
}

pub fn matMulBlockBf16(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    matMulBlockBf16Impl(a, k, n, w, bias, out, row_begin, row_end, col_begin, col_end);
}

/// Columns per dequantized q8 panel: keeps the f32 panel at most ~16K
/// elements (64 KiB, L1/L2 resident) and at most the 4-wide tile width.
pub fn q8PanelCols(k: usize) usize {
    if (k == 0) return 4;
    return @max(1, @min(4, q8PanelMaxElems / k));
}

/// Upper bound on one panel in elements; q8PanelCols caps columns so a
/// panel never exceeds this. The panel lives on the caller's stack: a
/// thread-local heap buffer would outlive short-lived pool workers and
/// leak every time a worker retired.
const q8PanelMaxElems = 16384;

/// Fused-dot fallback over a (row, col) range: dequantizes in registers, so
/// it never needs scratch. Used for single-row ranges and when the panel
/// buffer cannot be allocated.
fn matMulQ8FusedRange(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    var c = col_begin;
    while (c < col_end) : (c += 1) {
        const bj: f32 = if (bias) |b| b[c] else 0;
        var r = row_begin;
        while (r < row_end) : (r += 1) {
            out[r * n + c] = dotRowQ8Vec(w, c, a[r * k ..][0..k], k) + bj;
        }
    }
}

/// q8_0 GEMM over a row/col range. Each weight is dequantized exactly once
/// into a thread-local f32 panel (panel_cols x K) and the existing f32 tile
/// cascade runs over every activation row in the range against that panel.
/// (The generic path dequantized the same weight row once per activation
/// row.) A range with a single activation row skips the panel entirely and
/// uses the fused dequant+FMA dot, where each weight is read only once.
pub fn matMulBlockQ8_0(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    if (row_end <= row_begin or col_end <= col_begin) return;
    if (w.dtype != .q8_0) {
        var c = col_begin;
        while (c < col_end) : (c += 1) {
            const bj: f32 = if (bias) |b| b[c] else 0;
            var r = row_begin;
            while (r < row_end) : (r += 1) {
                out[r * n + c] = dotRowPlainImpl(true, w, c, a[r * k ..][0..k], k) + bj;
            }
        }
        return;
    }
    if (row_end - row_begin == 1) {
        matMulQ8FusedRange(a, k, n, w, bias, out, row_begin, row_end, col_begin, col_end);
        return;
    }
    if (k > q8PanelMaxElems) {
        // Even one column would exceed the fixed-size panel; use the fused
        // dequant+dot path rather than indexing past the stack buffer.
        matMulQ8FusedRange(a, k, n, w, bias, out, row_begin, row_end, col_begin, col_end);
        return;
    }
    const blocks_per_row = k / 32;
    const panel_cols_max = q8PanelCols(k);
    var panel_buf: [q8PanelMaxElems]f32 = undefined;
    var c = col_begin;
    while (c < col_end) {
        const cols_here = @min(panel_cols_max, col_end - c);
        const need = cols_here * k;
        const scratch = panel_buf[0..need];
        for (0..cols_here) |jc| {
            const dst = scratch[jc * k ..][0..k];
            const base = (c + jc) * blocks_per_row * 34;
            for (0..blocks_per_row) |bidx| {
                dequantQ8Vec(w.bytes[base + bidx * 34 ..][0..34], dst[bidx * 32 ..][0..32]);
            }
            if (blocks_per_row * 32 < k) @memset(dst[blocks_per_row * 32 ..], 0);
        }
        const wf: []align(1) const f32 = @ptrCast(scratch);
        matMulBlockF32Weights(a, k, n, wf, bias, out, row_begin, row_end, c, c + cols_here, 0);
        c += cols_here;
    }
}

fn matMulQ4FusedRange(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    var c = col_begin;
    while (c < col_end) : (c += 1) {
        const bj: f32 = if (bias) |b| b[c] else 0;
        var r = row_begin;
        while (r < row_end) : (r += 1) {
            out[r * n + c] = dotRowQuantImpl(true, w, c, a[r * k ..][0..k], k) + bj;
        }
    }
}

/// q4_0 GEMM over a row/col range.  As with q8_0, each compressed weight is
/// dequantized once into a small stack-resident f32 panel, then the tuned f32
/// tile cascade is reused for all activation rows.  This keeps the runtime
/// memory cost tiny while avoiding repeated nibble unpacking for every row.
pub fn matMulBlockQ4_0(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32, row_begin: usize, row_end: usize, col_begin: usize, col_end: usize) void {
    if (row_end <= row_begin or col_end <= col_begin) return;
    if (w.dtype != .q4_0) {
        var c = col_begin;
        while (c < col_end) : (c += 1) {
            const bj: f32 = if (bias) |b| b[c] else 0;
            var r = row_begin;
            while (r < row_end) : (r += 1) {
                out[r * n + c] = dotRowPlainImpl(true, w, c, a[r * k ..][0..k], k) + bj;
            }
        }
        return;
    }
    if (row_end - row_begin == 1 or k > q8PanelMaxElems) {
        matMulQ4FusedRange(a, k, n, w, bias, out, row_begin, row_end, col_begin, col_end);
        return;
    }
    const blocks_per_row = k / 32;
    const panel_cols_max = q8PanelCols(k);
    var panel_buf: [q8PanelMaxElems]f32 = undefined;
    var c = col_begin;
    while (c < col_end) {
        const cols_here = @min(panel_cols_max, col_end - c);
        const need = cols_here * k;
        const scratch = panel_buf[0..need];
        for (0..cols_here) |jc| {
            const dst = scratch[jc * k ..][0..k];
            const base = (c + jc) * blocks_per_row * 18;
            for (0..blocks_per_row) |bidx| {
                dequantQ4Vec(w.bytes[base + bidx * 18 ..][0..18], dst[bidx * 32 ..][0..32]);
            }
        }
        const wf: []align(1) const f32 = @ptrCast(scratch);
        matMulBlockF32Weights(a, k, n, wf, bias, out, row_begin, row_end, c, c + cols_here, 0);
        c += cols_here;
    }
}

/// Packed-B GEMM: pkd layout is panels of (2 cols × 8 K) f32 values,
/// panel index = cb * num_kb + kb, element = panel*16 + j*8 + t (zero padded).
pub fn matMulPackedF32Range(pkd: []const f32, a: []const f32, k: usize, n: usize, bias: ?[]const f32, out: []f32, col_begin: usize, col_end: usize) void {
    const rows = @divTrunc(out.len, n);
    const kb_count = (k + 7) / 8;
    const V = @Vector(8, f32);
    var r: usize = 0;
    while (r < rows) : (r += 4) {
        const rows_here = @min(4, rows - r);
        var c: usize = col_begin;
        while (c < col_end) : (c += 2) {
            const cb = c / 2;
            if (rows_here == 4) {
                var acc00: V = @splat(0);
                var acc01: V = @splat(0);
                var acc10: V = @splat(0);
                var acc11: V = @splat(0);
                var acc20: V = @splat(0);
                var acc21: V = @splat(0);
                var acc30: V = @splat(0);
                var acc31: V = @splat(0);
                for (0..kb_count) |kb| {
                    const base = (cb * kb_count + kb) * 16;
                    const a0: V = blk: {
                        const off = (r * k + kb * 8);
                        if (kb * 8 + 8 <= k) break :blk a[off..][0..8].*;
                        var arr: [8]f32 = @splat(0);
                        for (0..8) |t| {
                            if (kb * 8 + t < k) arr[t] = a[off + t];
                        }
                        break :blk arr;
                    };
                    const a1: V = blk: {
                        const off = ((r + 1) * k + kb * 8);
                        if (kb * 8 + 8 <= k) break :blk a[off..][0..8].*;
                        var arr: [8]f32 = @splat(0);
                        for (0..8) |t| {
                            if (kb * 8 + t < k) arr[t] = a[off + t];
                        }
                        break :blk arr;
                    };
                    const a2: V = blk: {
                        const off = ((r + 2) * k + kb * 8);
                        if (kb * 8 + 8 <= k) break :blk a[off..][0..8].*;
                        var arr: [8]f32 = @splat(0);
                        for (0..8) |t| {
                            if (kb * 8 + t < k) arr[t] = a[off + t];
                        }
                        break :blk arr;
                    };
                    const a3: V = blk: {
                        const off = ((r + 3) * k + kb * 8);
                        if (kb * 8 + 8 <= k) break :blk a[off..][0..8].*;
                        var arr: [8]f32 = @splat(0);
                        for (0..8) |t| {
                            if (kb * 8 + t < k) arr[t] = a[off + t];
                        }
                        break :blk arr;
                    };
                    const w0: V = pkd[base..][0..8].*;
                    const w1: V = pkd[base + 8 ..][0..8].*;
                    acc00 = @mulAdd(V, a0, w0, acc00);
                    acc01 = @mulAdd(V, a0, w1, acc01);
                    acc10 = @mulAdd(V, a1, w0, acc10);
                    acc11 = @mulAdd(V, a1, w1, acc11);
                    acc20 = @mulAdd(V, a2, w0, acc20);
                    acc21 = @mulAdd(V, a2, w1, acc21);
                    acc30 = @mulAdd(V, a3, w0, acc30);
                    acc31 = @mulAdd(V, a3, w1, acc31);
                }
                const b0: f32 = if (bias) |b| b[c] else 0;
                const b1: f32 = if (bias) |b| b[c + 1] else 0;
                out[r * n + c] = @reduce(.Add, acc00) + b0;
                if (c + 1 < n) out[r * n + c + 1] = @reduce(.Add, acc01) + b1;
                out[(r + 1) * n + c] = @reduce(.Add, acc10) + b0;
                if (c + 1 < n) out[(r + 1) * n + c + 1] = @reduce(.Add, acc11) + b1;
                out[(r + 2) * n + c] = @reduce(.Add, acc20) + b0;
                if (c + 1 < n) out[(r + 2) * n + c + 1] = @reduce(.Add, acc21) + b1;
                out[(r + 3) * n + c] = @reduce(.Add, acc30) + b0;
                if (c + 1 < n) out[(r + 3) * n + c + 1] = @reduce(.Add, acc31) + b1;
            } else {
                for (0..rows_here) |ri| {
                    var acc0: f32 = if (bias) |b| b[c] else 0;
                    var acc1: f32 = if (bias) |b| b[c + 1] else 0;
                    for (0..kb_count) |kb| {
                        const base = (cb * kb_count + kb) * 16;
                        for (0..8) |t| {
                            const kk = kb * 8 + t;
                            if (kk >= k) break;
                            const av = a[(r + ri) * k + kk];
                            acc0 += av * pkd[base + t];
                            if (c + 1 < n) acc1 += av * pkd[base + 8 + t];
                        }
                    }
                    out[(r + ri) * n + c] = acc0;
                    if (c + 1 < n) out[(r + ri) * n + c + 1] = acc1;
                }
            }
        }
    }
}

pub fn matMulPackedF32(pkd: []const f32, a: []const f32, k: usize, n: usize, bias: ?[]const f32, out: []f32) void {
    matMulPackedF32Range(pkd, a, k, n, bias, out, 0, n);
}

pub fn matMul(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    matMulImpl(use_vector, a, k, n, w, bias, out);
}
pub fn matMulVec(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    matMulImpl(true, a, k, n, w, bias, out);
}
pub fn matMulScalar(a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    matMulImpl(false, a, k, n, w, bias, out);
}

pub fn layerNorm(out: []f32, in: []const f32, weight: []const f32, bias: ?[]const f32, eps: f32) void {
    const d = in.len;
    var mean: f32 = 0;
    for (in) |v| mean += v;
    mean /= @as(f32, @floatFromInt(d));
    var varr: f32 = 0;
    for (in) |v| varr += (v - mean) * (v - mean);
    varr /= @as(f32, @floatFromInt(d));
    const inv: f32 = 1.0 / @sqrt(varr + eps);
    for (0..d) |i| {
        var v = (in[i] - mean) * inv * weight[i];
        if (bias) |b| v += b[i];
        out[i] = v;
    }
}

pub fn rmsNorm(out: []f32, in: []const f32, weight: []const f32, eps: f32) void {
    var ss: f32 = 0;
    for (in) |v| ss += v * v;
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(in.len)) + eps);
    for (0..in.len) |i| out[i] = in[i] * inv * weight[i];
}

pub fn erfApprox(x: f32) f32 {
    const a1: f32 = 0.254829592;
    const a2: f32 = -0.284496736;
    const a3: f32 = 1.421413741;
    const a4: f32 = -1.453152027;
    const a5: f32 = 1.061405429;
    const p: f32 = 0.3275911;
    const sign: f32 = if (x < 0) -1 else 1;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + p * ax);
    const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * @exp(-ax * ax);
    return sign * y;
}

pub fn gelu(x: f32) f32 {
    return 0.5 * x * (1.0 + erfApprox(x * 0.7071067811865476));
}
pub fn geluInPlace(x: []f32) void {
    const V = @Vector(8, f32);
    var i: usize = 0;
    const c0: f32 = 0.7071067811865476;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const z = v * @as(V, @splat(c0));
        const ax = @abs(z);
        const t = @as(V, @splat(1.0)) / (@as(V, @splat(1.0)) + @as(V, @splat(0.3275911)) * ax);
        var y: V = @as(V, @splat(1.061405429)) * t + @as(V, @splat(-1.453152027));
        y = y * t + @as(V, @splat(1.421413741));
        y = y * t + @as(V, @splat(-0.284496736));
        y = y * t + @as(V, @splat(0.254829592));
        y = y * t;
        const e = expVec8(-ax * ax);
        const signv: V = @select(f32, z < @as(V, @splat(0)), @as(V, @splat(-1.0)), @as(V, @splat(1.0)));
        const erf = signv * (@as(V, @splat(1.0)) - y * e);
        const outv = @as(V, @splat(0.5)) * v * (@as(V, @splat(1.0)) + erf);
        x[i..][0..8].* = outv;
    }
    while (i < x.len) : (i += 1) x[i] = gelu(x[i]);
}
pub fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}
pub fn siluInPlace(x: []f32) void {
    const V = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const outv = v / (@as(V, @splat(1.0)) + expVec8(-v));
        x[i..][0..8].* = outv;
    }
    while (i < x.len) : (i += 1) x[i] = silu(x[i]);
}

fn expVec8(x: @Vector(8, f32)) @Vector(8, f32) {
    const V = @Vector(8, f32);
    const c87: V = @splat(87.0);
    const xc = @min(@max(x, -c87), c87);
    const log2e: V = @splat(1.4426950408889634);
    const kf = @floor(xc * log2e + @as(V, @splat(0.5)));
    const ln2: V = @splat(0.6931471805599453);
    const r = xc - kf * ln2;
    var p: V = @splat(1.0 / 720.0);
    p = p * r + @as(V, @splat(1.0 / 120.0));
    p = p * r + @as(V, @splat(1.0 / 24.0));
    p = p * r + @as(V, @splat(1.0 / 6.0));
    p = p * r + @as(V, @splat(0.5));
    p = p * r + @as(V, @splat(1.0));
    p = p * r + @as(V, @splat(1.0));
    const Vi = @Vector(8, i32);
    const ki: Vi = @intFromFloat(kf);
    const bits: Vi = (ki + @as(Vi, @splat(127))) << @as(Vi, @splat(23));
    const scale: V = @bitCast(bits);
    return p * scale;
}
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    for (0..out.len) |i| out[i] = silu(gate[i]) * up[i];
}
pub fn reluInPlace(x: []f32) void {
    for (x) |*v| v.* = @max(v.*, 0);
}
pub fn softmaxInPlace(x: []f32) void {
    if (x.len == 0) return;
    const V = @Vector(8, f32);
    var i: usize = 0;
    var vacc: V = @splat(-std.math.inf(f32));
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        vacc = @max(vacc, v);
    }
    var mx: f32 = @reduce(.Max, vacc);
    while (i < x.len) : (i += 1) mx = @max(mx, x[i]);
    const mxv: V = @splat(mx);
    var acc: V = @splat(0);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        const e = expVec8(v - mxv);
        x[i..][0..8].* = e;
        acc += e;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) {
        x[i] = @exp(x[i] - mx);
        sum += x[i];
    }
    const inv: V = @splat(1.0 / sum);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V = x[i..][0..8].*;
        x[i..][0..8].* = v * inv;
    }
    const invs = 1.0 / sum;
    while (i < x.len) : (i += 1) x[i] *= invs;
}
pub fn addInPlace(a: []f32, b: []const f32) void {
    for (0..a.len) |i| a[i] += b[i];
}
pub fn addScaled(a: []f32, b: []const f32, s: f32) void {
    for (0..a.len) |i| a[i] += s * b[i];
}
pub fn scaleInPlace(a: []f32, s: f32) void {
    for (a) |*v| v.* *= s;
}
pub fn copyRow(dst: []f32, w: dt.TensorView, row: usize) void {
    const d = w.dim(1);
    for (0..d) |j| dst[j] = w.valueAtF32(row * d + j);
}

pub const RopeMode = enum { neo_x, gpt_j };

pub fn ropeQK(q: []f32, k: []f32, heads: usize, head_dim: usize, cos: []const f32, sin: []const f32, mode: RopeMode) void {
    for (0..heads) |h| {
        ropeHead(q[h * head_dim ..][0..head_dim], cos, sin, mode);
        ropeHead(k[h * head_dim ..][0..head_dim], cos, sin, mode);
    }
}

fn ropeHead(v: []f32, cos: []const f32, sin: []const f32, mode: RopeMode) void {
    const half = v.len / 2;
    switch (mode) {
        .neo_x => {
            for (0..half) |i| {
                const a = v[i];
                const b = v[i + half];
                const c = cos[i];
                const s = sin[i];
                v[i] = a * c - b * s;
                v[i + half] = a * s + b * c;
            }
        },
        .gpt_j => {
            for (0..half) |i| {
                const a = v[2 * i];
                const b = v[2 * i + 1];
                const c = cos[i];
                const s = sin[i];
                v[2 * i] = a * c - b * s;
                v[2 * i + 1] = a * s + b * c;
            }
        },
    }
}

pub fn ropeTableForPos(pos: usize, head_dim: usize, theta: f64, cos_out: []f32, sin_out: []f32) void {
    const half = head_dim / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        cos_out[i] = @floatCast(@cos(ang));
        sin_out[i] = @floatCast(@sin(ang));
    }
}

pub fn attentionSingleHead(
    out: []f32,
    q: []const f32,
    kk: []const f32,
    vv: []const f32,
    tq: usize,
    tk: usize,
    d: usize,
    causal: bool,
    scores_buf: []f32,
) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    for (0..tq) |t| {
        const allowed = if (causal) @min(t + 1, tk) else tk;
        const scores = scores_buf[0..allowed];
        for (0..allowed) |s| {
            scores[s] = dotF32(q[t * d ..][0..d], kk[s * d ..][0..d]) * scale;
        }
        softmaxInPlace(scores);
        for (0..d) |j| {
            var acc: f32 = 0;
            for (0..allowed) |s| acc += scores[s] * vv[s * d + j];
            out[t * d + j] = acc;
        }
    }
}

pub fn depthwiseConv1d(
    out: []f32,
    inp: []const f32,
    w: []const f32,
    channels: usize,
    t_in: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    bias: ?[]const f32,
    t_out: usize,
) void {
    for (0..channels) |c| {
        for (0..t_out) |t| {
            var acc: f32 = if (bias) |b| b[c] else 0;
            const base = @as(i64, @intCast(t * stride)) - @as(i64, @intCast(pad));
            for (0..kernel) |ki| {
                const src = base + @as(i64, @intCast(ki));
                if (src < 0 or src >= @as(i64, @intCast(t_in))) continue;
                acc += inp[c * t_in + @as(usize, @intCast(src))] * w[c * kernel + ki];
            }
            out[c * t_out + t] = acc;
        }
    }
}

pub fn conv2dS2P1(
    out: []f32,
    inp: []const f32,
    w: []const f32,
    cin: usize,
    cout: usize,
    h_in: usize,
    w_in: usize,
    bias: ?[]const f32,
) void {
    const h_out = (h_in + 2 - 3) / 2 + 1;
    const w_out = (w_in + 2 - 3) / 2 + 1;
    for (0..cout) |oc| {
        for (0..h_out) |oy| {
            for (0..w_out) |ox| {
                var acc: f32 = if (bias) |b| b[oc] else 0;
                for (0..cin) |ic| {
                    for (0..3) |ky| {
                        const iy_signed: i64 = @as(i64, @intCast(oy * 2 + ky)) - 1;
                        if (iy_signed < 0 or iy_signed >= @as(i64, @intCast(h_in))) continue;
                        const iy: usize = @intCast(iy_signed);
                        for (0..3) |kx| {
                            const ix_signed: i64 = @as(i64, @intCast(ox * 2 + kx)) - 1;
                            if (ix_signed < 0 or ix_signed >= @as(i64, @intCast(w_in))) continue;
                            const ix: usize = @intCast(ix_signed);
                            const widx = (((oc * cin + ic) * 3) + ky) * 3 + kx;
                            acc += inp[(ic * h_in + iy) * w_in + ix] * w[widx];
                        }
                    }
                }
                out[(oc * h_out + oy) * w_out + ox] = acc;
            }
        }
    }
}

pub fn depthwiseConv2dS2P1(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, channels: usize, h_in: usize, w_in: usize) void {
    const h_out = (h_in + 2 - 3) / 2 + 1;
    const w_out = (w_in + 2 - 3) / 2 + 1;
    for (0..channels) |c| {
        const bc: f32 = if (bias) |b| b[c] else 0;
        for (0..h_out) |oy| {
            for (0..w_out) |ox| {
                var acc: f32 = bc;
                for (0..3) |ky| {
                    const iy_signed: i64 = @as(i64, @intCast(oy * 2 + ky)) - 1;
                    if (iy_signed < 0 or iy_signed >= @as(i64, @intCast(h_in))) continue;
                    const iy: usize = @intCast(iy_signed);
                    for (0..3) |kx| {
                        const ix_signed: i64 = @as(i64, @intCast(ox * 2 + kx)) - 1;
                        if (ix_signed < 0 or ix_signed >= @as(i64, @intCast(w_in))) continue;
                        const ix: usize = @intCast(ix_signed);
                        acc += inp[(c * h_in + iy) * w_in + ix] * w[c * 9 + ky * 3 + kx];
                    }
                }
                out[(c * h_out + oy) * w_out + ox] = acc;
            }
        }
    }
}

pub fn pointwiseConv2d(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, cin: usize, cout: usize, h: usize, wdt: usize) void {
    const hw = h * wdt;
    for (0..cout) |oc| {
        const bc: f32 = if (bias) |b| b[oc] else 0;
        for (0..hw) |p| {
            var acc: f32 = bc;
            for (0..cin) |ic| acc += inp[ic * hw + p] * w[oc * cin + ic];
            out[oc * hw + p] = acc;
        }
    }
}

/// Causal Conv2D 3x3 stride2 with asymmetric padding (top/left 2, bottom/right 1),
/// as in NeMo CausalConv2D (Nemotron ASR subsampling). Layouts are (C,H,W) channel-major.
pub fn conv2dCausalS2(out: []f32, inp: []const f32, w: []const f32, cin: usize, cout: usize, h_in: usize, w_in: usize, bias: ?[]const f32) void {
    const h_out = (h_in + 3 - 3) / 2 + 1;
    const w_out = (w_in + 3 - 3) / 2 + 1;
    for (0..cout) |oc| {
        for (0..h_out) |oy| {
            for (0..w_out) |ox| {
                var acc: f32 = if (bias) |b| b[oc] else 0;
                for (0..cin) |ic| {
                    for (0..3) |ky| {
                        const iy_signed: i64 = @as(i64, @intCast(oy * 2 + ky)) - 2;
                        if (iy_signed < 0 or iy_signed >= @as(i64, @intCast(h_in))) continue;
                        const iy: usize = @intCast(iy_signed);
                        for (0..3) |kx| {
                            const ix_signed: i64 = @as(i64, @intCast(ox * 2 + kx)) - 2;
                            if (ix_signed < 0 or ix_signed >= @as(i64, @intCast(w_in))) continue;
                            const ix: usize = @intCast(ix_signed);
                            const widx = (((oc * cin + ic) * 3) + ky) * 3 + kx;
                            acc += inp[(ic * h_in + iy) * w_in + ix] * w[widx];
                        }
                    }
                }
                out[(oc * h_out + oy) * w_out + ox] = acc;
            }
        }
    }
}

/// Depthwise causal Conv2D 3x3 stride2, asymmetric padding (top/left 2, bottom/right 1).
pub fn depthwiseConv2dCausalS2(out: []f32, inp: []const f32, w: []const f32, bias: ?[]const f32, channels: usize, h_in: usize, w_in: usize) void {
    const h_out = (h_in + 3 - 3) / 2 + 1;
    const w_out = (w_in + 3 - 3) / 2 + 1;
    for (0..channels) |c| {
        const bc: f32 = if (bias) |b| b[c] else 0;
        for (0..h_out) |oy| {
            for (0..w_out) |ox| {
                var acc: f32 = bc;
                for (0..3) |ky| {
                    const iy_signed: i64 = @as(i64, @intCast(oy * 2 + ky)) - 2;
                    if (iy_signed < 0 or iy_signed >= @as(i64, @intCast(h_in))) continue;
                    const iy: usize = @intCast(iy_signed);
                    for (0..3) |kx| {
                        const ix_signed: i64 = @as(i64, @intCast(ox * 2 + kx)) - 2;
                        if (ix_signed < 0 or ix_signed >= @as(i64, @intCast(w_in))) continue;
                        const ix: usize = @intCast(ix_signed);
                        acc += inp[(c * h_in + iy) * w_in + ix] * w[c * 9 + ky * 3 + kx];
                    }
                }
                out[(c * h_out + oy) * w_out + ox] = acc;
            }
        }
    }
}

/// Single output-channel Conv2D 3x3 stride2 pad1 (parallel split unit).
pub fn conv2dOcS2P1(out_oc: []f32, inp: []const f32, w_oc: []const f32, bias_v: f32, cin: usize, h_in: usize, w_in: usize) void {
    const h_out = (h_in + 2 - 3) / 2 + 1;
    const w_out = (w_in + 2 - 3) / 2 + 1;
    for (0..h_out) |oy| {
        for (0..w_out) |ox| {
            var acc: f32 = bias_v;
            for (0..cin) |ic| {
                for (0..3) |ky| {
                    const iy_signed: i64 = @as(i64, @intCast(oy * 2 + ky)) - 1;
                    if (iy_signed < 0 or iy_signed >= @as(i64, @intCast(h_in))) continue;
                    const iy: usize = @intCast(iy_signed);
                    for (0..3) |kx| {
                        const ix_signed: i64 = @as(i64, @intCast(ox * 2 + kx)) - 1;
                        if (ix_signed < 0 or ix_signed >= @as(i64, @intCast(w_in))) continue;
                        const ix: usize = @intCast(ix_signed);
                        acc += inp[(ic * h_in + iy) * w_in + ix] * w_oc[(ic * 3 + ky) * 3 + kx];
                    }
                }
            }
            out_oc[oy * w_out + ox] = acc;
        }
    }
}

test "dot and norms" {
    const a = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const b = [_]f32{ 1, 0, 1, 0, 1, 0, 1, 0, 1 };
    try std.testing.expectEqual(@as(f32, 25), dotF32(a[0..], b[0..]));
    const ia = [_]i8{ 1, -2, 3, -4, 5, 6, -7, 8, 9, -10, 11, 12, -13, 14, -15, 16, 17 };
    const ib = [_]i8{ 2, 2, -1, 0, 3, -3, 1, 1, -2, 2, 0, 1, -1, -1, 2, 2, 1 };
    try std.testing.expectEqual(dotI8Scalar(ia[0..], ib[0..]), dotI8(ia[0..], ib[0..]));
    var out: [3]f32 = undefined;
    const inp = [_]f32{ 1, 2, 3 };
    const wgt = [_]f32{ 1, 1, 1 };
    rmsNorm(out[0..], inp[0..], wgt[0..], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9258), out[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413), gelu(1.0), 1e-3);
    try std.testing.expectEqual(@as(f32, 0), gelu(0));
}

test "blocked f32 matmul covers tile cascade" {
    const rows: usize = 17;
    const k: usize = 29;
    const n: usize = 11;
    const alloc = std.testing.allocator;
    const a = try alloc.alloc(f32, rows * k);
    defer alloc.free(a);
    const wdata = try alloc.alloc(f32, n * k);
    defer alloc.free(wdata);
    const bias = try alloc.alloc(f32, n);
    defer alloc.free(bias);
    for (a, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.31);
    for (wdata, 0..) |*v, idx| v.* = @cos(@as(f32, @floatFromInt(idx)) * 0.17);
    for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx)) * 0.05;
    const w = dt.TensorView{ .bytes = std.mem.sliceAsBytes(wdata), .dtype = .f32, .shape = .{ n, k, 0, 0 }, .ndim = 2 };
    const expect = try alloc.alloc(f32, rows * n);
    defer alloc.free(expect);
    matMulScalar(a, k, n, w, bias, expect);
    const got = try alloc.alloc(f32, rows * n);
    defer alloc.free(got);
    // Whole range, then every split of the row range across calls.
    matMulBlockF32(a, k, n, w, bias, got, 0, rows, 0, n);
    for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
    for (1..rows) |split| {
        @memset(got, 0);
        matMulBlockF32(a, k, n, w, bias, got, 0, split, 0, n);
        matMulBlockF32(a, k, n, w, bias, got, split, rows, 0, n);
        for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
    }
}

test "q8 panel matmul matches scalar reference on subranges" {
    const alloc = std.testing.allocator;
    // Build raw q8_0 weight bytes directly (row-major 34-byte blocks).
    const makeQ8 = struct {
        fn f(n: usize, k: usize) ![]u8 {
            const blocks_per_row = k / 32;
            const bytes = try alloc.alloc(u8, n * blocks_per_row * 34);
            for (0..n * blocks_per_row) |b| {
                const scale_bits = dt.f32ToF16(0.01 + @as(f32, @floatFromInt(b % 7)) * 0.002);
                std.mem.writeInt(u16, bytes[b * 34 ..][0..2], scale_bits, .little);
                for (0..32) |i| {
                    const v: i32 = @as(i32, @intCast(((b * 31 + i * 17 + 5) % 255))) - 127;
                    bytes[b * 34 + 2 + i] = @bitCast(@as(i8, @intCast(v)));
                }
            }
            return bytes;
        }
    }.f;
    // dequantQ8Vec must be bit-identical to the scalar reference,
    // including a subnormal scale.
    {
        var blk: [34]u8 = undefined;
        std.mem.writeInt(u16, blk[0..2], 0x0001, .little);
        for (0..32) |i| blk[2 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 16)));
        var fast: [32]f32 = undefined;
        var slow: [32]f32 = undefined;
        dequantQ8Vec(blk[0..], fast[0..]);
        dt.dequantQ8_0(blk[0..], slow[0..]);
        try std.testing.expectEqualSlices(f32, slow[0..], fast[0..]);
    }
    // Shapes cover: multi-panel cols, single activation row, odd k tail
    // (k=40: one full block + 8 ignored elements, matching scalar semantics).
    const shapes = [_]struct { rows: usize, k: usize, n: usize }{
        .{ .rows = 13, .k = 96, .n = 7 },
        .{ .rows = 1, .k = 96, .n = 7 },
        .{ .rows = 5, .k = 40, .n = 3 },
        .{ .rows = 2, .k = 64, .n = 1 },
        .{ .rows = 17, .k = 32, .n = 5 },
        .{ .rows = 2, .k = 16416, .n = 2 },
    };
    for (shapes) |s| {
        const qbytes = try makeQ8(s.n, s.k);
        defer alloc.free(qbytes);
        const w = dt.TensorView{ .bytes = qbytes, .dtype = .q8_0, .shape = .{ s.n, s.k, 0, 0 }, .ndim = 2 };
        const a = try alloc.alloc(f32, s.rows * s.k);
        defer alloc.free(a);
        for (a, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.37) * 0.7;
        const bias = try alloc.alloc(f32, s.n);
        defer alloc.free(bias);
        for (bias, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx)) * 0.03 - 0.05;
        const expect = try alloc.alloc(f32, s.rows * s.n);
        defer alloc.free(expect);
        matMulScalar(a, s.k, s.n, w, bias, expect);
        const got = try alloc.alloc(f32, s.rows * s.n);
        defer alloc.free(got);
        matMulBlockQ8_0(a, s.k, s.n, w, bias, got, 0, s.rows, 0, s.n);
        for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
        // Non-par vec matmul goes through the same panel path.
        matMulVec(a, s.k, s.n, w, bias, got);
        for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
        // Subrange calls must only touch their region.
        if (s.rows > 2 and s.n > 2) {
            @memset(got, 9e9);
            matMulBlockQ8_0(a, s.k, s.n, w, bias, got, 1, s.rows - 1, 1, s.n - 1);
            for (0..s.rows) |r| {
                for (0..s.n) |c| {
                    const idx = r * s.n + c;
                    if (r >= 1 and r < s.rows - 1 and c >= 1 and c < s.n - 1) {
                        try std.testing.expectApproxEqAbs(expect[idx], got[idx], 1e-4);
                    } else {
                        try std.testing.expectEqual(@as(f32, 9e9), got[idx]);
                    }
                }
            }
        }
        // Fused GEMV row must match the scalar row.
        if (s.rows >= 1) {
            var gv: f32 = 0;
            var sv: f32 = 0;
            matVecRowVec(w, a[0..s.k], bias, &gv, 0);
            matVecRowScalar(w, a[0..s.k], bias, &sv, 0);
            try std.testing.expectApproxEqAbs(sv, gv, 1e-4);
        }
    }
}

test "q4 panel matmul matches scalar reference" {
    const alloc = std.testing.allocator;
    // dequantQ4Vec must be bit-identical to the scalar reference, including
    // negative and subnormal scales.
    {
        var blk: [18]u8 = undefined;
        for (0..16) |i| blk[2 + i] = @intCast(((i * 5 + 3) & 0x0F) | (((i * 11 + 7) & 0x0F) << 4));
        inline for ([_]u16{ 0x3C00, 0xBC00, 0x0001 }) |scale_bits| {
            std.mem.writeInt(u16, blk[0..2], scale_bits, .little);
            var fast: [32]f32 = undefined;
            var slow: [32]f32 = undefined;
            dequantQ4Vec(blk[0..], fast[0..]);
            dt.dequantQ4_0(blk[0..], slow[0..]);
            try std.testing.expectEqualSlices(f32, slow[0..], fast[0..]);
        }
    }
    const rows = 9;
    const k = 64;
    const n = 7;
    const blocks_per_row = k / 32;
    const qbytes = try alloc.alloc(u8, n * blocks_per_row * 18);
    defer alloc.free(qbytes);
    for (0..n * blocks_per_row) |b| {
        std.mem.writeInt(u16, qbytes[b * 18 ..][0..2], dt.f32ToF16(0.015 + @as(f32, @floatFromInt(b % 5)) * 0.002), .little);
        for (0..16) |i| {
            const lo: u8 = @intCast((b * 13 + i * 5) % 16);
            const hi: u8 = @intCast((b * 7 + i * 11 + 3) % 16);
            qbytes[b * 18 + 2 + i] = lo | (hi << 4);
        }
    }
    const w = dt.TensorView{ .bytes = qbytes, .dtype = .q4_0, .shape = .{ n, k, 0, 0 }, .ndim = 2 };
    const a = try alloc.alloc(f32, rows * k);
    defer alloc.free(a);
    for (a, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.29) * 0.6;
    const bias = try alloc.alloc(f32, n);
    defer alloc.free(bias);
    for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.02 - 0.04;
    const expect = try alloc.alloc(f32, rows * n);
    defer alloc.free(expect);
    matMulScalar(a, k, n, w, bias, expect);
    const got = try alloc.alloc(f32, rows * n);
    defer alloc.free(got);
    matMulBlockQ4_0(a, k, n, w, bias, got, 0, rows, 0, n);
    for (expect, got) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-4);
    @memset(got, 9e9);
    matMulBlockQ4_0(a, k, n, w, bias, got, 1, rows - 1, 1, n - 1);
    for (0..rows) |r| {
        for (0..n) |c| {
            const idx = r * n + c;
            if (r >= 1 and r < rows - 1 and c >= 1 and c < n - 1) {
                try std.testing.expectApproxEqAbs(expect[idx], got[idx], 1e-4);
            } else {
                try std.testing.expectEqual(@as(f32, 9e9), got[idx]);
            }
        }
    }
    // Single-row decode uses the fused q4 GEMV path rather than panels.
    for (0..n) |c| {
        var fast: f32 = 0;
        var slow: f32 = 0;
        matVecRowVec(w, a[0..k], bias, &fast, c);
        matVecRowScalar(w, a[0..k], bias, &slow, c);
        try std.testing.expectApproxEqAbs(slow, fast, 1e-4);
    }
}

test "vector exp softmax gelu silu accuracy" {
    const alloc = std.testing.allocator;
    const n: usize = 103;
    const xs = try alloc.alloc(f32, n);
    defer alloc.free(xs);
    for (xs, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 1.7) * 9.0;
    const sm = try alloc.dupe(f32, xs);
    defer alloc.free(sm);
    const ref = try alloc.alloc(f32, n);
    defer alloc.free(ref);
    {
        var mx: f32 = -std.math.inf(f32);
        for (xs) |v| mx = @max(mx, v);
        var sum: f32 = 0;
        for (ref, xs) |*rv, xv| {
            rv.* = @exp(xv - mx);
            sum += rv.*;
        }
        for (ref) |*rv| rv.* /= sum;
    }
    softmaxInPlace(sm);
    for (ref, sm) |e, g| try std.testing.expectApproxEqAbs(e, g, 1e-6);
    var ssum: f32 = 0;
    for (sm) |v| ssum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ssum, 1e-5);

    const gv = try alloc.dupe(f32, xs);
    defer alloc.free(gv);
    geluInPlace(gv);
    for (gv, xs) |g, xv| try std.testing.expectApproxEqAbs(gelu(xv), g, 1e-5);

    const sv2 = try alloc.dupe(f32, xs);
    defer alloc.free(sv2);
    siluInPlace(sv2);
    for (sv2, xs) |g, xv| try std.testing.expectApproxEqAbs(silu(xv), g, 1e-5);
}
