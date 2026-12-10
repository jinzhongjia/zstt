const std = @import("std");

pub const WavError = error{
    InvalidWav,
    UnsupportedFormat,
    Truncated,
    OutOfMemory,
};

pub const Decoded = struct {
    /// Samples resampled to 16 kHz (see decodeWav).
    samples: []const f32,
    /// Rate of `samples`, always 16000 after decodeWav resampling.
    /// Callers must pass this (not the file header rate) as the rate
    /// of `samples`; reporting the header rate here caused engine
    /// transcribe to resample a second time and garble non-16 kHz
    /// input.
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
    const resampled = try resample(alloc, mono, sample_rate, 16000);
    alloc.free(mono);
    // Samples are now 16 kHz; report the rate of the returned
    // samples so engine.transcribe does not resample them again.
    return .{ .samples = resampled, .sample_rate_in = 16000 };
}

/// Bandlimited resampling with a Blackman-windowed sinc kernel.
///
/// Linear interpolation has no anti-alias filter on downsampling and
/// strong spectral images on upsampling; raw-waveform frontends
/// (Moonshine) and even mel frontends degrade badly on 8 kHz or
/// 44.1 kHz input through it. The kernel width scales with the rate
/// ratio so the cutoff tracks min(src, dst) Nyquist either way, and
/// weights are renormalized over in-bounds taps so DC is preserved
/// at the edges.
///
/// Kernel weights depend only on the fractional output position,
/// which cycles with `dst/gcd(src,dst)` distinct phases (1 for
/// 48k->16k, 441 for 44.1k->16k), so a polyphase table is built once
/// and per-output work is plain multiply-adds (~32 ratio-scaled taps
/// per sample). Rates whose phase count would make the table huge
/// fall back to computing weights on the fly.
pub fn resample(alloc: std.mem.Allocator, in: []const f32, src_rate: u32, dst_rate: u32) error{OutOfMemory}![]f32 {
    if (in.len == 0) return try alloc.alloc(f32, 0);
    if (src_rate == dst_rate or src_rate == 0 or dst_rate == 0) {
        const out = try alloc.alloc(f32, in.len);
        @memcpy(out, in);
        return out;
    }
    const out_len64 = (in.len - 1) * @as(u64, dst_rate) / src_rate + 1;
    const out_len: usize = @intCast(out_len64);
    const out = try alloc.alloc(f32, out_len);
    const ratio: f64 = @as(f64, @floatFromInt(dst_rate)) / @as(f64, @floatFromInt(src_rate));
    // Ideal lowpass cutoff in cycles per input sample.
    const cutoff: f64 = 0.5 * @min(1.0, ratio);
    // Kernel half-width: 16 sinc lobes on each side.
    const half: f64 = 8.0 / cutoff;
    const k_half: i64 = @intFromFloat(@ceil(half));
    const taps: usize = @intCast(2 * k_half + 1);
    const weight = struct {
        fn f(cutoff_: f64, half_: f64, d: f64) f64 {
            const u: f64 = d / half_;
            if (@abs(u) >= 1.0) return 0;
            const x: f64 = 2.0 * cutoff_ * d;
            const sinc: f64 = if (@abs(x) < 1e-12) 1.0 else @sin(std.math.pi * x) / (std.math.pi * x);
            const window: f64 = 0.42 + 0.5 * @cos(std.math.pi * u) + 0.08 * @cos(2.0 * std.math.pi * u);
            return 2.0 * cutoff_ * sinc * window;
        }
    }.f;
    // Polyphase table when the phase count is sane.
    var g: u64 = src_rate;
    var b_: u64 = dst_rate;
    while (b_ != 0) {
        const t = g % b_;
        g = b_;
        b_ = t;
    }
    const phases: usize = @intCast(@as(u64, dst_rate) / g);
    var table: ?[]f64 = null;
    if (@as(u128, phases) * taps <= (1 << 22)) {
        const tab = alloc.alloc(f64, phases * taps) catch return error.OutOfMemory;
        errdefer alloc.free(tab);
        for (0..phases) |p| {
            const frac: f64 = @as(f64, @floatFromInt(p * g)) / @as(f64, @floatFromInt(dst_rate));
            for (0..taps) |j| {
                const d: f64 = @as(f64, @floatFromInt(@as(i64, @intCast(j)) - k_half)) - frac;
                tab[p * taps + j] = weight(cutoff, half, d);
            }
        }
        table = tab;
    }
    defer if (table) |tab| alloc.free(tab);
    const n_in: i64 = @intCast(in.len);
    for (0..out_len) |i| {
        var sum: f64 = 0;
        var wsum: f64 = 0;
        if (table) |tab| {
            // Exact rational position: pos = i*src/dst.
            const total: u64 = @as(u64, @intCast(i)) * src_rate;
            const center: i64 = @intCast(total / dst_rate);
            const phase: usize = @intCast((total % dst_rate) / g);
            const row = tab[phase * taps ..][0..taps];
            for (row, 0..) |h, j| {
                if (h == 0) continue;
                const idx: i64 = center + @as(i64, @intCast(j)) - k_half;
                if (idx < 0 or idx >= n_in) continue;
                sum += h * @as(f64, in[@intCast(idx)]);
                wsum += h;
            }
        } else {
            const pos: f64 = @as(f64, @floatFromInt(i)) / ratio;
            const lo64: i64 = @intFromFloat(@floor(pos - half));
            const hi64: i64 = @intFromFloat(@ceil(pos + half));
            var idx = lo64;
            while (idx <= hi64) : (idx += 1) {
                if (idx < 0 or idx >= n_in) continue;
                const h: f64 = weight(cutoff, half, @as(f64, @floatFromInt(idx)) - pos);
                sum += h * @as(f64, in[@intCast(idx)]);
                wsum += h;
            }
        }
        out[i] = if (wsum != 0) @floatCast(sum / wsum) else 0;
    }
    return out;
}

/// Backwards-compatible alias for `resample` (now bandlimited, not linear).
pub fn resampleLinear(alloc: std.mem.Allocator, in: []const f32, src_rate: u32, dst_rate: u32) error{OutOfMemory}![]f32 {
    return resample(alloc, in, src_rate, dst_rate);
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
    // Regression: decodeWav resamples to 16 kHz and must report the
    // rate of the returned samples. Reporting the header rate made
    // engine.transcribe resample a second time, garbling all
    // non-16 kHz input. Patch the header to 8 kHz (same payload,
    // half the rate = double the duration after resampling).
    const wav8k = try a.dupe(u8, wav);
    defer a.free(wav8k);
    std.mem.writeInt(u32, wav8k[24..][0..4], 8000, .little);
    std.mem.writeInt(u32, wav8k[28..][0..4], 16000, .little);
    const dec8 = try decodeWav(a, wav8k);
    defer a.free(dec8.samples);
    try std.testing.expectEqual(@as(u32, 16000), dec8.sample_rate_in);
    try std.testing.expect(dec8.samples.len >= 3198 and dec8.samples.len <= 3202);
}

test "resample preserves DC and reconstructs in-band sines" {
    const a = std.testing.allocator;
    // DC must survive any rate pair (edge renormalization).
    var dc: [512]f32 = undefined;
    @memset(dc[0..], 0.25);
    const dc_rates = [_][2]u32{ .{ 32000, 16000 }, .{ 44100, 16000 }, .{ 16000, 48000 }, .{ 8000, 16000 }, .{ 22050, 44100 }, .{ 16000, 8000 } };
    for (dc_rates) |r| {
        const out = try resample(a, &dc, r[0], r[1]);
        defer a.free(out);
        for (out) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-5);
    }
    // A sine below both Nyqists must reconstruct analytically away
    // from the edges (linear interpolation fails this on upsampling
    // by leaving image energy, and on 44.1k->16k by aliasing).
    const Case = struct { src: u32, dst: u32, freq: f64 };
    const cases = [_]Case{
        .{ .src = 8000, .dst = 16000, .freq = 1000 },
        .{ .src = 44100, .dst = 16000, .freq = 1000 },
        .{ .src = 48000, .dst = 16000, .freq = 2500 },
        .{ .src = 16000, .dst = 48000, .freq = 3000 },
        .{ .src = 22050, .dst = 16000, .freq = 700 },
    };
    for (cases) |c| {
        const n: usize = @intCast(c.src);
        const input = try a.alloc(f32, n);
        defer a.free(input);
        for (input, 0..) |*v, i| {
            v.* = @floatCast(@sin(2.0 * std.math.pi * c.freq * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(c.src))));
        }
        const out = try resample(a, input, c.src, c.dst);
        defer a.free(out);
        // Interior only: skip roughly one kernel half-width at each end.
        const margin: usize = @intCast(64 * c.dst / c.src + 64);
        if (out.len <= 2 * margin) continue;
        for (out[margin .. out.len - margin], margin..) |v, i| {
            const expect: f32 = @floatCast(@sin(2.0 * std.math.pi * c.freq * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(c.dst))));
            try std.testing.expectApproxEqAbs(expect, v, 0.02);
        }
    }
}

test "resample suppresses above-Nyquist energy on downsampling" {
    const a = std.testing.allocator;
    // 10 kHz sine at 44.1 kHz: above the 16 kHz Nyquist (8 kHz), so a
    // proper anti-alias filter must remove it (linear interpolation
    // folds it back near 6 kHz at near-full amplitude).
    const n: usize = 44100;
    const input = try a.alloc(f32, n);
    defer a.free(input);
    for (input, 0..) |*v, i| {
        v.* = @floatCast(@sin(2.0 * std.math.pi * 10000.0 * @as(f64, @floatFromInt(i)) / 44100.0));
    }
    const out = try resample(a, input, 44100, 16000);
    defer a.free(out);
    var acc: f64 = 0;
    for (out[1000 .. out.len - 1000]) |v| acc += @as(f64, v) * @as(f64, v);
    const rms: f64 = @sqrt(acc / @as(f64, @floatFromInt(out.len - 2000)));
    try std.testing.expect(rms < 0.05);
}
