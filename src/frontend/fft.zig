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
    pub fn sub(a: C32, b: C32) C32 {
        return .{ .re = a.re - b.re, .im = a.im - b.im };
    }
    pub fn scale(a: C32, s: f32) C32 {
        return .{ .re = a.re * s, .im = a.im * s };
    }
};

fn twiddle(k: usize, n: usize) C32 {
    const ang = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
    return .{ .re = @floatCast(@cos(ang)), .im = @floatCast(@sin(ang)) };
}

fn smallestFactor(n: usize) ?usize {
    if (n < 4) return null;
    if (n % 2 == 0) return 2;
    var p: usize = 3;
    while (p * p <= n) : (p += 2) {
        if (n % p == 0) return p;
    }
    return null;
}

fn rec(in: []const C32, step: usize, out: []C32, scratch: []C32) void {
    recT(in, step, out, scratch, null, 0);
}

inline fn twAt(idx: usize, n: usize, table: ?[]const C32, table_stride: usize) C32 {
    if (table) |t| return t[idx * table_stride];
    return twiddle(idx, n);
}

pub fn buildTable(alloc: std.mem.Allocator, n: usize) error{OutOfMemory}![]C32 {
    const table = try alloc.alloc(C32, n);
    for (0..n) |k| table[k] = twiddle(k, n);
    return table;
}

fn recT(in: []const C32, step: usize, out: []C32, scratch: []C32, table: ?[]const C32, table_stride: usize) void {
    const n = out.len;
    std.debug.assert(n == scratch.len or scratch.len >= n);
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    const p = smallestFactor(n) orelse {
        // Prime (or tiny) size: direct DFT. The twiddle exponent is
        // advanced incrementally (idx = (j*k) mod n) instead of a
        // multiply/modulo per term.
        for (0..n) |k| {
            var acc = in[0];
            var idx: usize = 0;
            for (1..n) |t| {
                idx += k;
                if (idx >= n) idx -= n;
                acc = acc.add(in[t * step].mul(twAt(idx, n, table, table_stride)));
            }
            out[k] = acc;
        }
        return;
    };
    const m = n / p;
    for (0..p) |j| {
        recT(in[j * step ..], step * p, scratch[j * m ..][0..m], out[j * m ..][0..m], table, table_stride * p);
    }
    if (p == 2) {
        // Butterfly: out[km] = a + b*W_n^km, out[km+m] = a - b*W_n^km.
        for (0..m) |km| {
            const a: C32 = scratch[km];
            const b: C32 = scratch[m + km];
            const bw: C32 = if (km == 0) b else b.mul(twAt(km, n, table, table_stride));
            out[km] = a.add(bw);
            out[km + m] = a.sub(bw);
        }
        return;
    }
    // General radix-p combine (p=5 for n=400/25): out[q*m+km] =
    // sum_j scratch[j*m+km] * W_n^(j*(q*m+km)), exponent incremental.
    for (0..m) |km| {
        for (0..p) |q| {
            const k = q * m + km;
            var acc: C32 = scratch[km];
            var idx: usize = 0;
            for (1..p) |j| {
                idx += k;
                if (idx >= n) idx -= n;
                acc = acc.add(scratch[j * m + km].mul(twAt(idx, n, table, table_stride)));
            }
            out[k] = acc;
        }
    }
}

pub fn transform(input: []const C32, out: []C32, scratch: []C32) void {
    std.debug.assert(input.len == out.len and out.len == scratch.len);
    if (input.len == 0) return;
    rec(input, 1, out, scratch);
}

fn fftPow2(input: []const C32, out: []C32, table: []const C32) void {
    const n = out.len;
    if (n == 1) {
        out[0] = input[0];
        return;
    }
    // Bit-reversal permutation copy (incremental reversed counter).
    var jrev: usize = 0;
    for (0..n) |i| {
        out[jrev] = input[i];
        var mask: usize = n >> 1;
        while (mask != 0 and (jrev & mask) != 0) {
            jrev ^= mask;
            mask >>= 1;
        }
        jrev ^= mask;
    }
    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len / 2;
        const step = n / len;
        var base: usize = 0;
        while (base < n) : (base += len) {
            if (len == 2) {
                const a = out[base];
                const b = out[base + 1];
                out[base] = a.add(b);
                out[base + 1] = a.sub(b);
            } else if (len == 4) {
                const a0 = out[base];
                const b0 = out[base + 2];
                out[base] = a0.add(b0);
                out[base + 2] = a0.sub(b0);
                const a1 = out[base + 1];
                const b1raw = out[base + 3];
                const b1: C32 = .{ .re = b1raw.im, .im = -b1raw.re }; // * W4^1 (= -i)
                out[base + 1] = a1.add(b1);
                out[base + 3] = a1.sub(b1);
            } else {
                for (0..half) |k| {
                    const a = out[base + k];
                    const b = out[base + k + half].mul(table[k * step]);
                    out[base + k] = a.add(b);
                    out[base + k + half] = a.sub(b);
                }
            }
        }
    }
}

pub fn transformWithTable(input: []const C32, out: []C32, scratch: []C32, table: []const C32) void {
    std.debug.assert(input.len == out.len and out.len == scratch.len and table.len == input.len);
    if (input.len == 0) return;
    const n = input.len;
    if (n >= 2 and (n & (n - 1)) == 0) {
        fftPow2(input, out, table);
        return;
    }
    recT(input, 1, out, scratch, table, 1);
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

test "fft pow2 table vs naive" {
    const a = std.testing.allocator;
    const sizes = [_]usize{ 2, 4, 8, 16, 64, 256, 512 };
    for (sizes) |n| {
        const inp = try a.alloc(C32, n);
        defer a.free(inp);
        var seed: u32 = 999 + @as(u32, @intCast(n));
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
