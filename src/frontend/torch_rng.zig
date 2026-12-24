const std = @import("std");

const N = 624;
const M = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UMASK: u32 = 0x80000000;
const LMASK: u32 = 0x7fffffff;

const Mt19937 = struct {
    state: [N]u32 = undefined,
    left: i32 = 1,
    next: usize = 0,
    cached_double: ?f64 = null,

    fn init(seed64: u64) Mt19937 {
        var r = Mt19937{};
        r.state[0] = @truncate(seed64);
        for (1..N) |j| {
            const prev = r.state[j - 1];
            r.state[j] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(j));
        }
        return r;
    }

    fn twist(u: u32, v: u32) u32 {
        const mixed = (u & UMASK) | (v & LMASK);
        return (mixed >> 1) ^ (if ((v & 1) != 0) MATRIX_A else 0);
    }

    fn nextState(self: *Mt19937) void {
        self.left = N;
        self.next = 0;
        var p: usize = 0;
        for (0..N - M) |_| {
            self.state[p] = self.state[p + M] ^ twist(self.state[p], self.state[p + 1]);
            p += 1;
        }
        for (0..M - 1) |_| {
            self.state[p] = self.state[p + M - N] ^ twist(self.state[p], self.state[p + 1]);
            p += 1;
        }
        self.state[p] = self.state[p + M - N] ^ twist(self.state[p], self.state[0]);
    }

    fn random(self: *Mt19937) u32 {
        self.left -= 1;
        if (self.left == 0) self.nextState();
        var y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        return y;
    }

    fn random64(self: *Mt19937) u64 {
        const hi: u64 = self.random();
        const lo: u64 = self.random();
        return (hi << 32) | lo;
    }

    fn uniformF32(self: *Mt19937) f32 {
        const mask = (@as(u64, 1) << 24) - 1;
        return @as(f32, @floatFromInt(self.random() & mask)) * (1.0 / @as(f32, 1 << 24));
    }

    fn uniformF64(self: *Mt19937) f64 {
        const mask = (@as(u64, 1) << 53) - 1;
        return @as(f64, @floatFromInt(self.random64() & mask)) * (1.0 / @as(f64, 1 << 53));
    }

    fn normalScalarF64(self: *Mt19937) f64 {
        if (self.cached_double) |v| {
            self.cached_double = null;
            return v;
        }
        const uni1 = self.uniformF64();
        const uni2 = self.uniformF64();
        const radius = @sqrt(-2.0 * std.math.log1p(-uni2));
        const theta = 2.0 * std.math.pi * uni1;
        self.cached_double = radius * @sin(theta);
        return radius * @cos(theta);
    }
};

fn normalFill16(data: []f32) void {
    for (0..8) |j| {
        const uni1: f32 = 1.0 - data[j];
        const uni2: f32 = data[j + 8];
        const radius: f32 = @sqrt(-2.0 * @log(uni1));
        const theta64: f64 = 2.0 * std.math.pi * @as(f64, uni2);
        const theta: f32 = @floatCast(theta64);
        data[j] = radius * @cos(theta);
        data[j + 8] = radius * @sin(theta);
    }
}

/// Fill `out` with the same deterministic CPU noise sequence as
/// `torch.randn(out.len, dtype=torch.float32, generator=torch.Generator().manual_seed(seed))`.
/// PyTorch's contiguous fast path uses its overlapping 16-sample tail
/// recomputation; reproducing that layout is necessary because Cohere seeds
/// dither by the exact input length.
pub fn torchRandn(out: []f32, seed: u64) void {
    var rng = Mt19937.init(seed);
    if (out.len < 16) {
        for (out) |*v| v.* = @floatCast(rng.normalScalarF64());
        return;
    }
    for (out) |*v| v.* = rng.uniformF32();
    var pos: usize = 0;
    while (pos + 15 < out.len) : (pos += 16) normalFill16(out[pos..][0..16]);
    if (out.len % 16 != 0) {
        const tail = out[out.len - 16 ..];
        for (tail) |*v| v.* = rng.uniformF32();
        normalFill16(tail);
    }
}

test "torch randn matches PyTorch seeded sequences" {
    var out: [32]f32 = undefined;
    torchRandn(out[0..16], 16);
    const want16 = [_]f32{ -0.339642197, -0.770232797, 1.78782487, -0.621302962, -1.09010696, -0.0786461085, 1.290079, -0.828009963 };
    for (want16, out[0..8]) |want, got| try std.testing.expectApproxEqAbs(want, got, 2e-6);
    torchRandn(out[0..32], 32);
    const want32 = [_]f32{ -1.74156272, -0.363503277, 0.980327547, -1.73870182, 0.353031784, -0.202591091, -0.507060587, 0.212467849 };
    for (want32, out[0..8]) |want, got| try std.testing.expectApproxEqAbs(want, got, 2e-6);
    var small: [1]f32 = undefined;
    torchRandn(&small, 1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.661352158), small[0], 2e-6);
}
