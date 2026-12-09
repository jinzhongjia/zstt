//! 内核实现（同一源码被 build.zig 编译为 scalar 与 simd 两个模块）。
//! 编译期按本模块目标的 CPU 特性决定是否走 @Vector 路径；运行时由 dispatch.zig 选表。
//! 标量参考与向量实现同文件共存，单测逐元素对比（int8 点积要求完全一致）。
const std = @import("std");
const builtin = @import("builtin");
const dt = @import("../loader/dtype.zig");

pub fn hasFeature(name: []const u8) bool {
    // Zig 0.17：builtin.cpu.features 是 Feature.Set 位集；按架构 Feature 枚举名查索引。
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

// ---------- 点积 ----------

pub fn dotF32Scalar(a: []const f32, b: []const f32) f32 {
    var acc: f32 = 0;
    for (a, 0..) |x, i| acc += x * b[i];
    return acc;
}

pub fn dotF32Vec(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const va: V = a[i..][0..8].*;
        const vb: V = b[i..][0..8].*;
        acc += va * vb;
    }
    var s: f32 = @reduce(.Add, acc);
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

/// int8 点积：向量路径用 i32 宽化逐块累加，与标量逐位一致（溢出语义为 wrapping，由调用方保证规模）。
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

// ---------- 量化行点积（权重侧块解包） ----------

fn dotRowQuantImpl(comptime vec: bool, w: dt.TensorView, row: usize, x: []const f32, k: usize) f32 {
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
                const f32s: []const align(1) f32 = @ptrCast(row_slice);
                const aligned: []const f32 = @alignCast(f32s);
                break :blk dotF32Impl(vec, x[0..k], aligned);
            }
            // safetensors 数据区起点不保证 4 对齐：逐元素小端读取。
            var acc: f32 = 0;
            for (0..k) |j| {
                const wv: f32 = @bitCast(std.mem.readInt(u32, row_slice[j * 4 ..][0..4], .little));
                acc += x[j] * wv;
            }
            break :blk acc;
        },
        .f16, .bf16 => blk: {
            const es: usize = 2;
            const off = row * k * es;
            var acc: f32 = 0;
            for (0..k) |j| {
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

/// 单行：out = W[row]·x + bias[row]。W 形状 [out][in]。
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

/// 全矩阵：out[M] = W·x（W:[M][K]，x 长度 K）。顺序固定、每行单线程计算保证确定性。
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

/// 批量：out[M×N] = A[M×K] · W^T（W:[N][K]）+ bias[N]。
pub fn matMulImpl(comptime vec: bool, a: []const f32, k: usize, n: usize, w: dt.TensorView, bias: ?[]const f32, out: []f32) void {
    const rows = @divTrunc(out.len, n);
    for (0..n) |j| {
        const bj: f32 = if (bias) |b| b[j] else 0;
        for (0..rows) |i| {
            out[i * n + j] = dotRowPlainImpl(vec, w, j, a[i * k ..][0..k], k) + bj;
        }
    }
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

// ---------- 归一化与激活 ----------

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
    // Abramowitz–Stegun 7.1.26（|ε| ≤ 1.5e-7）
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
    for (x) |*v| v.* = gelu(v.*);
}
pub fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}
pub fn siluInPlace(x: []f32) void {
    for (x) |*v| v.* = silu(v.*);
}
pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    for (0..out.len) |i| out[i] = silu(gate[i]) * up[i];
}
pub fn softmaxInPlace(x: []f32) void {
    if (x.len == 0) return;
    var mx = x[0];
    for (x) |v| mx = @max(mx, v);
    var sum: f32 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - mx);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (x) |*v| v.* *= inv;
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

// ---------- RoPE ----------

pub const RopeMode = enum { neo_x, gpt_j };

/// 对 Q、K 的全部 head 施加 RoPE。就地修改 q/k（布局 [heads][head_dim]，单 token）。
/// cos/sin 表形状 [head_dim/2]（位置已在表内选择，调用方按 pos 切片传入）。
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

/// 构建单个位置的 cos/sin（长度 head_dim/2），频率 theta^{-2i/d}。
pub fn ropeTableForPos(pos: usize, head_dim: usize, theta: f64, cos_out: []f32, sin_out: []f32) void {
    const half = head_dim / 2;
    for (0..half) |i| {
        const freq = std.math.pow(f64, theta, -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(head_dim)));
        const ang = @as(f64, @floatFromInt(pos)) * freq;
        cos_out[i] = @floatCast(@cos(ang));
        sin_out[i] = @floatCast(@sin(ang));
    }
}

// ---------- 注意力（单 head 小实现，模型层以此为基元） ----------

/// out[tq] = softmax(q[tq]·K[0..tk]/√d (+因果掩码)) · V。布局均为 [T][d]。
/// causal=true 时 query t 只能看 key ≤ t；cross 时 kv_len 可能 > q_len。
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

// ---------- 卷积 ----------

/// Conv1D：out[Cout][T] = Σ_cin Σ_k w·in（padding 零填充，stride）。
/// 权重为已展开 f32（模型层负责把 F16/BF16 权重 materialize）。
pub fn conv1d(
    out: []f32,
    inp: []const f32,
    w: []const f32,
    cin: usize,
    cout: usize,
    t_in: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    bias: ?[]const f32,
    t_out: usize,
) void {
    for (0..cout) |oc| {
        for (0..t_out) |t| {
            var acc: f32 = if (bias) |b| b[oc] else 0;
            const base = @as(i64, @intCast(t * stride)) - @as(i64, @intCast(pad));
            for (0..cin) |ic| {
                for (0..kernel) |ki| {
                    const src = base + @as(i64, @intCast(ki));
                    if (src < 0 or src >= @as(i64, @intCast(t_in))) continue;
                    acc += inp[ic * t_in + @as(usize, @intCast(src))] * w[((oc * cin + ic) * kernel) + ki];
                }
            }
            out[oc * t_out + t] = acc;
        }
    }
}

/// 单输出通道 Conv1D（并行切分用）：out[t] = bias + Σ_cin Σ_k w[cin,k]·in[cin][t·stride+k−pad]。
pub fn conv1dOc(out: []f32, inp: []const f32, w_oc: []const f32, bias_v: f32, cin: usize, t_in: usize, kernel: usize, stride: usize, pad: usize, t_out: usize) void {
    for (0..t_out) |t| {
        var acc: f32 = bias_v;
        const base = @as(i64, @intCast(t * stride)) - @as(i64, @intCast(pad));
        for (0..cin) |ic| {
            for (0..kernel) |ki| {
                const src = base + @as(i64, @intCast(ki));
                if (src < 0 or src >= @as(i64, @intCast(t_in))) continue;
                acc += inp[ic * t_in + @as(usize, @intCast(src))] * w_oc[ic * kernel + ki];
            }
        }
        out[t] = acc;
    }
}

/// Depthwise Conv1D（单通道组）：out[c][t] = Σ_k w[c][k]·in[c][t·stride+k−pad]。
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

/// Conv2D 3x3 stride2 pad1（Qwen AuT 块）：in[Cin][H][W]，固定 k=3,s=2,p=1。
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
    // GELU 在模型层统一施加（此处不做，便于与 HF Conv2d+GELU 分层对照）。
}

/// Depthwise Conv2D 3x3 stride2 pad1（Cohere subsampling）：in[C][H][W]，w[C][9]。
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

/// Pointwise Conv2D 1x1：in[Cin][H][W] → out[Cout][H][W]，w[Cout][Cin]。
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
