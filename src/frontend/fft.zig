//! 通用混合基数 FFT（Cooley–Tukey 递归，素数长度回退朴素 DFT）。
//! 未归一化正变换 X[k] = Σ x[n]·e^{-2πi·k·n/N}，与 torch.stft 口径一致。
//! scratch 长度须 ≥ 输入长度；与朴素 DFT 在单测中逐元素对齐（含 N=400）。
const std = @import("std");

pub const C32 = struct {
    re: f32 = 0,
    im: f32 = 0,
    pub fn add(a: C32, b: C32) C32 {
        return .{ .re = a.re + b.re, .im = a.im + b.im };
    }
    pub fn mul(a: C32, b: C32) C32 {
        return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
    }
    pub fn scale(a: C32, s: f32) C32 {
        return .{ .re = a.re * s, .im = a.im * s };
    }
};

fn twiddle(k: usize, n: usize) C32 {
    // f64 角度计算后转 f32，误差远小于单测容差。
    const ang = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
    return .{ .re = @floatCast(@cos(ang)), .im = @floatCast(@sin(ang)) };
}

fn smallestFactor(n: usize) ?usize {
    if (n < 4) return null;
    var p: usize = 2;
    while (p * p <= n) : (p += 1) {
        if (n % p == 0) return p;
    }
    return null;
}

fn rec(in: []const C32, step: usize, out: []C32, scratch: []C32) void {
    recT(in, step, out, scratch, null, 0);
}

/// 预计算全尺寸旋转因子表：table[k] = exp(-2πi·k/N)，N 为根尺寸。
/// 子问题尺寸 n（N 的因子）的 W_n^a = table[(a%n)·(N/n)]，避免逐次 trig 调用。
pub fn buildTable(alloc: std.mem.Allocator, n: usize) error{OutOfMemory}![]C32 {
    const table = try alloc.alloc(C32, n);
    for (0..n) |k| table[k] = twiddle(k, n);
    return table;
}

fn recT(in: []const C32, step: usize, out: []C32, scratch: []C32, table: ?[]const C32, root_n: usize) void {
    const n = out.len;
    std.debug.assert(n == scratch.len or scratch.len >= n);
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    const tw = struct {
        fn f(a: usize, nn: usize, tbl: ?[]const C32, rn: usize) C32 {
            if (tbl) |t| {
                if (rn == nn) return t[a % nn];
                return t[(a % nn) * (rn / nn)];
            }
            return twiddle(a % nn, nn);
        }
    }.f;
    const p = smallestFactor(n) orelse {
        // 素数/小长度：朴素 DFT
        for (0..n) |k| {
            var acc = C32{};
            for (0..n) |t| {
                const w = tw((k * t) % n, n, table, root_n);
                acc = acc.add(in[t * step].mul(w));
            }
            out[k] = acc;
        }
        return;
    };
    const m = n / p;
    // p 个 m 点子 DFT -> scratch[j*m ..]
    for (0..p) |j| {
        recT(in[j * step ..], step * p, scratch[j * m ..][0..m], out[j * m ..][0..m], table, root_n);
    }
    // X[k] = Σ_j W_n^{j·k} · X_j[k mod m]
    for (0..n) |k| {
        var acc = C32{};
        const km = k % m;
        for (0..p) |j| {
            const w = tw((j * k) % n, n, table, root_n);
            acc = acc.add(scratch[j * m + km].mul(w));
        }
        out[k] = acc;
    }
}

/// out/scratch 长度须与 input 相同。
pub fn transform(input: []const C32, out: []C32, scratch: []C32) void {
    std.debug.assert(input.len == out.len and out.len == scratch.len);
    if (input.len == 0) return;
    rec(input, 1, out, scratch);
}

/// 带预计算旋转因子表的变换（table 由 buildTable(根尺寸) 生成，根尺寸须为 input 长度）。
pub fn transformWithTable(input: []const C32, out: []C32, scratch: []C32, table: []const C32) void {
    std.debug.assert(input.len == out.len and out.len == scratch.len and table.len == input.len);
    if (input.len == 0) return;
    recT(input, 1, out, scratch, table, input.len);
}

fn naiveDft(input: []const C32, out: []C32) void {
    const n = input.len;
    for (0..n) |k| {
        var acc = C32{};
        for (0..n) |t| {
            const w = twiddle((k * t) % n, n);
            acc = acc.add(input[t].mul(w));
        }
        out[k] = acc;
    }
}

fn lcg(state: *u32) f32 {
    state.* = state.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt((state.* >> 8) & 0xFFFF)) / 32768.0 - 1.0;
}

test "fft with twiddle table vs naive 400" {
    const a = std.testing.allocator;
    const n = 400;
    const inp = try a.alloc(C32, n);
    defer a.free(inp);
    var seed: u32 = 999;
    for (inp) |*x| x.* = .{ .re = lcg(&seed), .im = lcg(&seed) };
    const out = try a.alloc(C32, n);
    defer a.free(out);
    const scr = try a.alloc(C32, n);
    defer a.free(scr);
    const ref = try a.alloc(C32, n);
    defer a.free(ref);
    const table = try buildTable(a, n);
    defer a.free(table);
    transformWithTable(inp, out, scr, table);
    naiveDft(inp, ref);
    var maxerr: f32 = 0;
    for (0..n) |i| {
        maxerr = @max(maxerr, @abs(out[i].re - ref[i].re));
        maxerr = @max(maxerr, @abs(out[i].im - ref[i].im));
    }
    try std.testing.expect(maxerr < 1e-3);
}

test "fft table real sine 160Hz" {
    const a = std.testing.allocator;
    const n = 400;
    const inp = try a.alloc(C32, n);
    defer a.free(inp);
    for (inp, 0..) |*x, i| {
        x.* = .{ .re = 0.8 * @sin(2.0 * std.math.pi * 160.0 * @as(f32, @floatFromInt(i)) / 16000.0), .im = 0 };
    }
    const out = try a.alloc(C32, n);
    defer a.free(out);
    const scr = try a.alloc(C32, n);
    defer a.free(scr);
    const ref = try a.alloc(C32, n);
    defer a.free(ref);
    const table = try buildTable(a, n);
    defer a.free(table);
    transformWithTable(inp, out, scr, table);
    naiveDft(inp, ref);
    var maxerr: f32 = 0;
    for (0..n) |i| {
        maxerr = @max(maxerr, @abs(out[i].re - ref[i].re));
        maxerr = @max(maxerr, @abs(out[i].im - ref[i].im));
    }
    try std.testing.expect(maxerr < 1e-3);
}

test "fft vs naive incl 400" {
    const a = std.testing.allocator;
    const sizes = [_]usize{ 1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 25, 30, 64, 100, 400 };
    for (sizes) |n| {
        const inp = try a.alloc(C32, n);
        defer a.free(inp);
        var seed: u32 = 12345 + @as(u32, @intCast(n));
        for (inp) |*x| x.* = .{ .re = lcg(&seed), .im = lcg(&seed) };
        const out = try a.alloc(C32, n);
        defer a.free(out);
        const scr = try a.alloc(C32, n);
        defer a.free(scr);
        const ref = try a.alloc(C32, n);
        defer a.free(ref);
        transform(inp, out, scr);
        naiveDft(inp, ref);
        var maxerr: f32 = 0;
        for (0..n) |i| {
            maxerr = @max(maxerr, @abs(out[i].re - ref[i].re));
            maxerr = @max(maxerr, @abs(out[i].im - ref[i].im));
        }
        try std.testing.expect(maxerr < 1e-3);
    }
}
