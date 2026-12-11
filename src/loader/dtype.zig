const std = @import("std");

pub const LoadError = error{
    InvalidHeader,
    Truncated,
    OffsetOutOfBounds,
    ShapeOverflow,
    UnsupportedDtype,
    UnsupportedFormat,
    MissingTensor,
    DimensionMismatch,
    InvalidConfig,
    MissingSpecialToken,
    OutOfMemory,
};

pub const DType = enum {
    f32,
    f16,
    bf16,
    q8_0,
    q4_0,
    q4_k,
    unknown,

    pub fn fromSafetensors(name: []const u8) DType {
        if (std.mem.eql(u8, name, "F32")) return .f32;
        if (std.mem.eql(u8, name, "F16")) return .f16;
        if (std.mem.eql(u8, name, "BF16")) return .bf16;
        return .unknown;
    }
    pub fn elemSize(dt: DType) ?usize {
        return switch (dt) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .q8_0 => null,
            .q4_0 => null,
            .q4_k => null,
            .unknown => null,
        };
    }
    pub fn blockInfo(dt: DType) ?struct { elems: usize, bytes: usize } {
        return switch (dt) {
            .q8_0 => .{ .elems = 32, .bytes = 34 },
            .q4_0 => .{ .elems = 32, .bytes = 18 },
            .q4_k => .{ .elems = 256, .bytes = 144 },
            else => null,
        };
    }
};

pub const TensorView = struct {
    bytes: []const u8,
    dtype: DType = .f32,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,

    pub fn numel(self: TensorView) LoadError!usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| {
            if (d == 0) return error.DimensionMismatch;
            const r = @mulWithOverflow(n, d);
            if (r[1] != 0) return error.ShapeOverflow;
            n = r[0];
        }
        if (self.ndim == 0) return 1;
        return n;
    }
    pub fn dim(self: TensorView, i: usize) usize {
        return if (i < self.ndim) self.shape[i] else 1;
    }
    pub fn validate(self: TensorView) LoadError!void {
        const n = try self.numel();
        if (self.dtype.blockInfo()) |bi| {
            if (n % bi.elems != 0) return error.DimensionMismatch;
            const blocks = n / bi.elems;
            const need = @mulWithOverflow(blocks, bi.bytes);
            if (need[1] != 0) return error.ShapeOverflow;
            if (self.bytes.len != need[0]) return error.OffsetOutOfBounds;
            return;
        }
        const es = self.dtype.elemSize() orelse return error.UnsupportedDtype;
        const need = @mulWithOverflow(n, es);
        if (need[1] != 0) return error.ShapeOverflow;
        if (self.bytes.len != need[0]) return error.OffsetOutOfBounds;
    }
    pub fn scalarF32(self: TensorView) ?f32 {
        if (self.bytes.len == 0) return null;
        return switch (self.dtype) {
            .f32 => if (self.bytes.len >= 4) @as(f32, @bitCast(readU32(self.bytes))) else null,
            .f16 => f16ToF32(readU16(self.bytes)),
            .bf16 => bf16ToF32(readU16(self.bytes)),
            else => null,
        };
    }
    pub fn valueAtF32(self: TensorView, idx: usize) f32 {
        return switch (self.dtype) {
            .f32 => @as(f32, @bitCast(readU32(self.bytes[idx * 4 ..]))),
            .f16 => f16ToF32(std.mem.readInt(u16, self.bytes[idx * 2 ..][0..2], .little)),
            .bf16 => bf16ToF32(std.mem.readInt(u16, self.bytes[idx * 2 ..][0..2], .little)),
            .q8_0, .q4_0, .q4_k => blk: {
                const bi = self.dtype.blockInfo().?;
                var buf: [256]f32 = undefined;
                dequantBlock(self.dtype, self.bytes[(idx / bi.elems) * bi.bytes ..][0..bi.bytes], buf[0..bi.elems]);
                break :blk buf[idx % bi.elems];
            },
            else => 0,
        };
    }
    pub fn materializeF32(self: TensorView, alloc: std.mem.Allocator) LoadError![]f32 {
        const n = try self.numel();
        if (self.dtype == .f32) {
            const out = try alloc.alloc(f32, n);
            for (0..n) |i| out[i] = self.valueAtF32(i);
            return out;
        }
        if (self.dtype == .f16 or self.dtype == .bf16) {
            const out = try alloc.alloc(f32, n);
            for (0..n) |i| out[i] = self.valueAtF32(i);
            return out;
        }
        if (self.dtype.blockInfo()) |bi| {
            if (n % bi.elems != 0 or self.bytes.len < (n / bi.elems) * bi.bytes) return error.DimensionMismatch;
            const out = try alloc.alloc(f32, n);
            for (0..n / bi.elems) |b| {
                dequantBlock(self.dtype, self.bytes[b * bi.bytes ..][0..bi.bytes], out[b * bi.elems ..][0..bi.elems]);
            }
            return out;
        }
        return error.UnsupportedDtype;
    }
};

pub fn readU16(b: []const u8) u16 {
    return std.mem.readInt(u16, b[0..2], .little);
}
pub fn readU32(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}
pub fn readU64(b: []const u8) u64 {
    return std.mem.readInt(u64, b[0..8], .little);
}
pub fn readI32(b: []const u8) i32 {
    return std.mem.readInt(i32, b[0..4], .little);
}
pub fn readI64(b: []const u8) i64 {
    return std.mem.readInt(i64, b[0..8], .little);
}

pub fn f16ToF32(h: u16) f32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1F;
    const frac: u32 = h & 0x03FF;
    var bits: u32 = undefined;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            var e: i32 = 1;
            var f: u32 = frac;
            while ((f & 0x0400) == 0) {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            bits = sign | @as(u32, @intCast(127 - 15 + e)) << 23 | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (frac << 13);
    } else {
        bits = sign | (@as(u32, @intCast(@as(i32, exp) - 15 + 127))) << 23 | (frac << 13);
    }
    return @bitCast(bits);
}

pub fn f32ToF16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    const sign: u16 = @as(u16, @intCast((bits >> 16) & 0x8000));
    const exp = @as(i32, @intCast((bits >> 23) & 0xFF)) - 112;
    const frac = bits & 0x7FFFFF;
    if (exp >= 31) return sign | 0x7C00;
    if (exp <= 0) {
        if (exp < -10) return sign;
        var m = frac | 0x800000;
        const shift: u5 = @intCast(14 - exp);
        const lsb = (m >> shift) & 1;
        const rem = m & ((@as(u32, 1) << shift) - 1);
        const half: u32 = @as(u32, 1) << (shift - 1);
        m >>= shift;
        if (rem > half or (rem == half and lsb != 0)) m += 1;
        return sign | @as(u16, @intCast(m));
    }
    var m = frac >> 13;
    const rem = frac & 0x1FFF;
    if (rem > 0x1000 or (rem == 0x1000 and (m & 1) != 0)) m += 1;
    if (m >= 0x400) {
        if (exp + 1 >= 31) return sign | 0x7C00;
        return sign | @as(u16, @intCast(@as(u16, @intCast(exp + 1)) << 10));
    }
    return sign | (@as(u16, @intCast(exp)) << 10) | @as(u16, @intCast(m));
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}
pub fn f32ToBf16(f: f32) u16 {
    const bits: u32 = @bitCast(f);
    const round: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% round) >> 16);
}

pub fn dequantBlock(dtype: DType, block: []const u8, out: []f32) void {
    switch (dtype) {
        .q8_0 => dequantQ8_0(block, out),
        .q4_0 => dequantQ4_0(block, out),
        .q4_k => dequantQ4K(block, out),
        else => unreachable,
    }
}

pub fn dequantQ8_0(block: []const u8, out: []f32) void {
    const scale = f16ToF32(readU16(block));
    for (0..32) |i| {
        const v: i8 = @bitCast(block[2 + i]);
        out[i] = scale * @as(f32, @floatFromInt(v));
    }
}
pub fn dequantQ4_0(block: []const u8, out: []f32) void {
    const scale = f16ToF32(readU16(block));
    for (0..16) |i| {
        const byte = block[2 + i];
        const lo: i32 = @as(i32, byte & 0x0F);
        const hi: i32 = @as(i32, byte >> 4);
        out[i] = scale * @as(f32, @floatFromInt(lo - 8));
        out[i + 16] = scale * @as(f32, @floatFromInt(hi - 8));
    }
}
test "q4_0 uses canonical gguf nibble order" {
    var block: [18]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], f32ToF16(1.0), .little);
    block[2] = 0x1f;
    var out: [32]f32 = @splat(0);
    dequantQ4_0(block[0..], out[0..]);
    try std.testing.expectEqual(@as(f32, 7.0), out[0]);
    try std.testing.expectEqual(@as(f32, -7.0), out[16]);
}

pub fn dequantQ4K(block: []const u8, out: []f32) void {
    const d = f16ToF32(readU16(block[0..2]));
    const dmin = f16ToF32(readU16(block[2..4]));
    const scales_bytes = block[4..16];
    const qs = block[16..144];
    var sc: [8]f32 = undefined;
    var mn: [8]f32 = undefined;
    var vals: [16]u6 = undefined;
    const pk: u96 = @as(u96, @bitCast(@as([12]u8, scales_bytes.*)));
    for (0..16) |i| {
        vals[i] = @intCast((pk >> @intCast(i * 6)) & 63);
    }
    for (0..8) |g| {
        sc[g] = @as(f32, @floatFromInt(vals[g])) * d;
        mn[g] = @as(f32, @floatFromInt(vals[g + 8])) * dmin;
    }
    for (0..256) |idx| {
        const byte_idx = idx / 2;
        const byte = qs[byte_idx];
        const nib: u32 = if (idx % 2 == 0) byte & 0x0F else byte >> 4;
        const grp = idx / 32;
        out[idx] = mn[grp] + @as(f32, @floatFromInt(nib)) * sc[grp];
    }
}

test "half roundtrip" {
    inline for ([_]f32{ 0, 1, -1, 0.5, -2.5, 3.14159, 1000, 1e-3 }) |v| {
        const back = f16ToF32(f32ToF16(v));
        try std.testing.expectApproxEqAbs(v, back, @abs(v) * 0.01 + 1e-3);
    }
    try std.testing.expectEqual(@as(f32, 1.0), f16ToF32(0x3C00));
    try std.testing.expectEqual(@as(f32, -2.0), f16ToF32(0xC000));
    try std.testing.expectEqual(@as(f32, 0.5), bf16ToF32(0x3F00));
    try std.testing.expectEqual(bf16ToF32(f32ToBf16(1.5)), @as(f32, 1.5));
    var blk: [34]u8 = undefined;
    @memset(&blk, 0);
    std.mem.writeInt(u16, blk[0..2], f32ToF16(0.5), .little);
    blk[2] = @bitCast(@as(i8, -4));
    blk[3] = @bitCast(@as(i8, 8));
    var out: [32]f32 = undefined;
    dequantQ8_0(blk[0..], out[0..]);
    try std.testing.expectEqual(@as(f32, -2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 4.0), out[1]);
}

test "half subnormal roundtrip" {
    try std.testing.expectApproxEqAbs(@as(f32, 5.9604645e-8), f16ToF32(0x0001), 1e-10);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0976e-5), f16ToF32(0x03FF), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 6.104e-5), f16ToF32(0x0400), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, -1.29e-5), f16ToF32(f32ToF16(-1.29e-5)), 1e-7);
    inline for ([_]f32{ 1e-6, 3e-6, 1.3e-5, 5e-5, 6e-5, 6.2e-5, 1e-4 }) |v| {
        const back = f16ToF32(f32ToF16(v));
        try std.testing.expectApproxEqRel(v, back, 0.02);
    }
}
