const std = @import("std");

pub const WavError = error{
    InvalidWav,
    UnsupportedFormat,
    Truncated,
    OutOfMemory,
};

pub const Decoded = struct {
    samples: []const f32,
    sample_rate_in: u32,
};

fn u16le(b: []const u8) u16 {
    return std.mem.readInt(u16, b[0..2], .little);
}
fn u32le(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}

pub fn decodeWav(alloc: std.mem.Allocator, bytes: []const u8) WavError!Decoded {
    if (bytes.len < 12) return error.Truncated;
    if (!std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) return error.InvalidWav;
    if (bytes.len < 44) return error.Truncated;
    var pos: usize = 12;
    var fmt_ok = false;
    var audio_format: u16 = 0;
    var channels: u16 = 0;
    var sample_rate: u32 = 0;
    var bits: u16 = 0;
    var data_start: usize = 0;
    var data_len: usize = 0;
    while (pos + 8 <= bytes.len) {
        const id = bytes[pos..][0..4];
        const size64 = u32le(bytes[pos + 4 ..][0..4]);
        const size: usize = @intCast(size64);
        const body_start = pos + 8;
        if (body_start +| size > bytes.len) return error.Truncated;
        if (std.mem.eql(u8, id, "fmt ")) {
            if (size < 16) return error.InvalidWav;
            audio_format = u16le(bytes[body_start..][0..2]);
            channels = u16le(bytes[body_start + 2 ..][0..2]);
            sample_rate = u32le(bytes[body_start + 4 ..][0..4]);
            bits = u16le(bytes[body_start + 14 ..][0..2]);
            fmt_ok = true;
        } else if (std.mem.eql(u8, id, "data")) {
            data_start = body_start;
            data_len = size;
        }
        pos = body_start + size + (size & 1);
    }
    if (!fmt_ok or data_len == 0) return error.InvalidWav;
    if (channels == 0 or channels > 8 or sample_rate == 0) return error.InvalidWav;

    const is_pcm = audio_format == 1;
    const is_float = audio_format == 3;
    if (!is_pcm and !is_float) return error.UnsupportedFormat;
    if (is_pcm and !(bits == 8 or bits == 16 or bits == 24 or bits == 32)) return error.UnsupportedFormat;
    if (is_float and bits != 32) return error.UnsupportedFormat;

    const bytes_per_sample: usize = @intCast(bits / 8);
    const frame_bytes = bytes_per_sample * @as(usize, channels);
    const n_frames = data_len / frame_bytes;
    if (n_frames == 0) return error.InvalidWav;

    const mono = try alloc.alloc(f32, n_frames);
    errdefer alloc.free(mono);
    // Mono fast paths (the common ASR input shape): hoist the format
    // switch out of the per-sample loop so the conversion is a plain
    // sequential pass. Arithmetic matches the generic loop below.
    // (Slice reinterpretation of the LE sample data needs a LE host;
    // big-endian hosts fall through to the generic loop.)
    var endian_probe: u16 = 1;
    const host_little = std.mem.asBytes(&endian_probe)[0] == 1;
    if (host_little and channels == 1 and is_pcm and bits == 16) {
        const raw = bytes[data_start..][0 .. n_frames * 2];
        if (@intFromPtr(raw.ptr) % @alignOf(i16) == 0) {
            const vals = std.mem.bytesAsSlice(i16, raw);
            for (vals, mono) |v, *dst| {
                dst.* = @as(f32, @floatFromInt(v)) / 32768.0;
            }
        } else {
            for (mono, 0..) |*dst, i| {
                dst.* = @as(f32, @floatFromInt(std.mem.readInt(i16, raw[i * 2 ..][0..2], .little))) / 32768.0;
            }
        }
    } else if (host_little and channels == 1 and is_float and bits == 32) {
        const raw = bytes[data_start..][0 .. n_frames * 4];
        if (@intFromPtr(raw.ptr) % @alignOf(f32) == 0) {
            @memcpy(mono, std.mem.bytesAsSlice(f32, raw));
        } else {
            for (mono, 0..) |*dst, i| {
                dst.* = @as(f32, @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)));
            }
        }
    } else if (channels == 1 and is_pcm and bits == 8) {
        const raw = bytes[data_start..][0..n_frames];
        for (raw, mono) |v, *dst| {
            dst.* = (@as(f32, @floatFromInt(v)) - 128.0) / 128.0;
        }
    } else {
        var f: usize = 0;
        const inv_ch: f32 = 1.0 / @as(f32, @floatFromInt(channels));
        while (f < n_frames) : (f += 1) {
            var sum: f32 = 0;
            var c: usize = 0;
            while (c < channels) : (c += 1) {
                const off = data_start + f * frame_bytes + c * bytes_per_sample;
                const raw = bytes[off..][0..bytes_per_sample];
                const v: f32 = switch (bits) {
                    8 => (@as(f32, @floatFromInt(raw[0])) - 128.0) / 128.0,
                    16 => @as(f32, @floatFromInt(std.mem.readInt(i16, raw[0..2], .little))) / 32768.0,
                    24 => blk: {
                        const u: u32 = @as(u32, raw[0]) | (@as(u32, raw[1]) << 8) | (@as(u32, raw[2]) << 16);
                        const s: i32 = if (u & 0x800000 != 0) @as(i32, @intCast(u)) - 0x1000000 else @intCast(u);
                        break :blk @as(f32, @floatFromInt(s)) / 8388608.0;
                    },
                    32 => if (is_float) @as(f32, @bitCast(std.mem.readInt(u32, raw[0..4], .little))) else @as(f32, @floatFromInt(std.mem.readInt(i32, raw[0..4], .little))) / 2147483648.0,
                    else => unreachable,
                };
                sum += v;
            }
            mono[f] = sum * inv_ch;
        }
    }

    if (sample_rate == 16000) return .{ .samples = mono, .sample_rate_in = sample_rate };
    const resampled = try resampleLinear(alloc, mono, sample_rate, 16000);
    alloc.free(mono);
    return .{ .samples = resampled, .sample_rate_in = sample_rate };
}

pub fn resampleLinear(alloc: std.mem.Allocator, in: []const f32, src_rate: u32, dst_rate: u32) error{OutOfMemory}![]f32 {
    if (src_rate == dst_rate) {
        const out = try alloc.alloc(f32, in.len);
        @memcpy(out, in);
        return out;
    }
    if (in.len == 0) return try alloc.alloc(f32, 0);
    const out_len64 = (in.len - 1) * @as(u64, dst_rate) / src_rate + 1;
    const out_len: usize = @intCast(out_len64);
    const out = try alloc.alloc(f32, out_len);
    // Exact rational stepping: output i reads position
    // i*src_rate/dst_rate = idx + rem/dst_rate, maintained with integer
    // adds instead of a floating multiply + floor per sample.
    const base_step: usize = src_rate / dst_rate;
    const rem_step: u32 = src_rate % dst_rate;
    const dst_f: f32 = @floatFromInt(dst_rate);
    var idx: usize = 0;
    var rem: u32 = 0;
    for (0..out_len) |i| {
        const frac: f32 = @as(f32, @floatFromInt(rem)) / dst_f;
        if (idx + 1 < in.len) {
            out[i] = in[idx] * (1 - frac) + in[idx + 1] * frac;
        } else {
            out[i] = in[in.len - 1];
        }
        rem += rem_step;
        idx += base_step;
        if (rem >= dst_rate) {
            rem -= dst_rate;
            idx += 1;
        }
    }
    return out;
}

pub fn encodeWav16(alloc: std.mem.Allocator, samples: []const f32) error{OutOfMemory}![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    const data_len: u32 = @intCast(samples.len * 2);
    const header = struct {
        fn w(list: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) void {
            list.appendSlice(a, s) catch unreachable;
        }
        fn w32(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) void {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, v, .little);
            list.appendSlice(a, b[0..]) catch unreachable;
        }
        fn w16(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u16) void {
            var b: [2]u8 = undefined;
            std.mem.writeInt(u16, &b, v, .little);
            list.appendSlice(a, b[0..]) catch unreachable;
        }
    };
    header.w(&out, alloc, "RIFF");
    header.w32(&out, alloc, 36 + data_len);
    header.w(&out, alloc, "WAVE");
    header.w(&out, alloc, "fmt ");
    header.w32(&out, alloc, 16);
    header.w16(&out, alloc, 1);
    header.w16(&out, alloc, 1);
    header.w32(&out, alloc, 16000);
    header.w32(&out, alloc, 32000);
    header.w16(&out, alloc, 2);
    header.w16(&out, alloc, 16);
    header.w(&out, alloc, "data");
    header.w32(&out, alloc, data_len);
    for (samples) |s| {
        const clamped = std.math.clamp(s, -1, 1);
        const v: i16 = @intFromFloat(@round(clamped * 32767));
        var b: [2]u8 = undefined;
        std.mem.writeInt(i16, &b, v, .little);
        out.appendSlice(alloc, b[0..]) catch return error.OutOfMemory;
    }
    return out.toOwnedSlice(alloc);
}

test "wav roundtrip and resample" {
    const a = std.testing.allocator;
    var samples: [1600]f32 = undefined;
    for (&samples, 0..) |*s, i| s.* = @sin(@as(f32, @floatFromInt(i)) * 0.1);
    const wav = try encodeWav16(a, samples[0..]);
    defer a.free(wav);
    const dec = try decodeWav(a, wav);
    defer a.free(dec.samples);
    try std.testing.expectEqual(@as(usize, 1600), dec.samples.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0), dec.samples[0], 1e-3);
    const r = try resampleLinear(a, samples[0..], 32000, 16000);
    defer a.free(r);
    try std.testing.expectEqual(@as(usize, 800), r.len);
    try std.testing.expectError(error.InvalidWav, decodeWav(a, "not a wav file at all......"));
}

test "resample rational stepping matches formula" {
    const a = std.testing.allocator;
    var samples: [1000]f32 = undefined;
    for (&samples, 0..) |*s, i| s.* = @sin(@as(f32, @floatFromInt(i)) * 0.07) + 0.3 * @cos(@as(f32, @floatFromInt(i)) * 0.013);
    const rates = [_][2]u32{ .{ 32000, 16000 }, .{ 44100, 16000 }, .{ 16000, 48000 }, .{ 8000, 16000 }, .{ 22050, 44100 }, .{ 16000, 8000 } };
    for (rates) |r| {
        const out = try resampleLinear(a, samples[0..], r[0], r[1]);
        defer a.free(out);
        const step: f64 = @as(f64, @floatFromInt(r[0])) / @as(f64, @floatFromInt(r[1]));
        for (out, 0..) |v, i| {
            const posf = @as(f64, @floatFromInt(i)) * step;
            const idx: usize = @intFromFloat(@floor(posf));
            const frac: f32 = @floatCast(posf - @floor(posf));
            const expect: f32 = if (idx + 1 < samples.len) samples[idx] * (1 - frac) + samples[idx + 1] * frac else samples[samples.len - 1];
            try std.testing.expectApproxEqAbs(expect, v, 1e-6);
        }
    }
}
