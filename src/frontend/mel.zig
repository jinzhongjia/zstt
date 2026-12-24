const std = @import("std");
const fft = @import("fft.zig");
const torch_rng = @import("torch_rng.zig");

pub const PadMode = enum { zero, reflect_start, reflect_both };

pub const Params = struct {
    n_fft: u32 = 400,
    hop: u32 = 160,
    sample_rate: u32 = 16000,
    n_mels: u32 = 80,
    fmin: f32 = 0,
    fmax: f32 = 8000,
    target_frames: u32 = 0,
    drop_last_frame: bool = false,
    normalize: bool = true,
    pad_mode: PadMode = .zero,
    win_length: u32 = 0,
    window_periodic: bool = true,
    preemphasis: f32 = 0,
    log_kind: LogKind = .log10,
    per_bin_normalize: bool = false,
    kaldi_mel: bool = false,
    window_hamming: bool = false,
    window_povey: bool = false,
    snip_edges: bool = false,
    remove_dc_frame: bool = false,
    input_scale: f32 = 1.0,
    dither: f32 = 0,
};

pub const LogKind = enum { log10, ln, ln_clamp };

fn reflectIndex(idx: i64, len: usize) usize {
    if (len <= 1) return 0;
    const period: i64 = @intCast(2 * (len - 1));
    var m = @mod(idx, period);
    if (m < 0) m += period;
    if (m >= @as(i64, @intCast(len))) m = period - m;
    return @intCast(m);
}

/// Kaldi's snip_edges=false padding repeats the edge sample (index -1 -> 0),
/// unlike torch-style reflection (index -1 -> 1).
fn kaldiReflectIndex(idx: i64, len: usize) usize {
    if (len <= 1) return 0;
    const period: i64 = @intCast(2 * len);
    var m = @mod(idx, period);
    if (m < 0) m += period;
    if (m >= @as(i64, @intCast(len))) m = period - 1 - m;
    return @intCast(m);
}

pub const Mel = struct {
    data: []const f32,
    frames: usize,
    n_mels: usize,
};

pub fn hzToMel(f: f32) f32 {
    if (f < 1000.0) return f * (3.0 / 200.0);
    return 15.0 + 27.0 * @log(f / 1000.0) / @log(@as(f32, 6.4));
}
pub fn melToHz(m: f32) f32 {
    if (m < 15.0) return m * (200.0 / 3.0);
    return 1000.0 * std.math.pow(f32, 6.4, (m - 15.0) / 27.0);
}

fn kaldiHzToMel(f: f32) f32 {
    return 1127.0 * @log(1.0 + f / 700.0);
}
fn kaldiMelToHz(m: f32) f32 {
    return 700.0 * (@exp(m / 1127.0) - 1.0);
}

pub fn buildFilterbank(alloc: std.mem.Allocator, p: Params) error{OutOfMemory}![]f32 {
    const n_freqs: usize = @as(usize, p.n_fft) / 2 + 1;
    const fb = try alloc.alloc(f32, @as(usize, p.n_mels) * n_freqs);
    @memset(fb, 0);
    if (p.kaldi_mel) {
        const mel_min = kaldiHzToMel(p.fmin);
        const mel_max = kaldiHzToMel(p.fmax);
        const n_pts: usize = @as(usize, p.n_mels) + 2;
        const pts = try alloc.alloc(f32, n_pts);
        defer alloc.free(pts);
        for (0..n_pts) |i| {
            const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_pts - 1));
            pts[i] = kaldiMelToHz(mel_min + t * (mel_max - mel_min));
        }
        const bin_hz: f32 = @as(f32, @floatFromInt(p.sample_rate)) / @as(f32, @floatFromInt(p.n_fft));
        for (0..p.n_mels) |m| {
            const left = pts[m];
            const center = pts[m + 1];
            const right = pts[m + 2];
            for (0..n_freqs) |k| {
                const hz = @as(f32, @floatFromInt(k)) * bin_hz;
                var w: f32 = 0;
                if (hz >= left and hz <= center and center > left) {
                    w = (hz - left) / (center - left);
                } else if (hz > center and hz <= right and right > center) {
                    w = (right - hz) / (right - center);
                }
                fb[m * n_freqs + k] = w;
            }
        }
        return fb;
    }
    const mel_min = hzToMel(p.fmin);
    const mel_max = hzToMel(p.fmax);
    const n_pts: usize = @as(usize, p.n_mels) + 2;
    const pts = try alloc.alloc(f32, n_pts);
    defer alloc.free(pts);
    for (0..n_pts) |i| {
        const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_pts - 1));
        pts[i] = melToHz(mel_min + t * (mel_max - mel_min));
    }
    const bin_hz: f32 = @as(f32, @floatFromInt(p.sample_rate)) / @as(f32, @floatFromInt(p.n_fft));
    for (0..p.n_mels) |m| {
        const left = pts[m];
        const center = pts[m + 1];
        const right = pts[m + 2];
        const enorm: f32 = 2.0 / (right - left);
        for (0..n_freqs) |k| {
            const hz = @as(f32, @floatFromInt(k)) * bin_hz;
            var w: f32 = 0;
            if (hz >= left and hz <= center and center > left) {
                w = (hz - left) / (center - left);
            } else if (hz > center and hz <= right and right > center) {
                w = (right - hz) / (right - center);
            }
            fb[m * n_freqs + k] = w * enorm;
        }
    }
    return fb;
}

pub fn naturalFrames(sample_count: usize, p: Params) usize {
    return 1 + sample_count / @as(usize, p.hop);
}

fn poveyWindow(i: usize, n: usize) f32 {
    const denom: f32 = @floatFromInt(@max(n - 1, 1));
    const hann = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / denom);
    return std.math.pow(f32, hann, 0.85);
}

pub fn computeLogMel(alloc: std.mem.Allocator, samples: []const f32, p: Params) error{OutOfMemory}!Mel {
    const n_fft: usize = p.n_fft;
    const hop: usize = p.hop;
    const win_len0: usize = if (p.win_length == 0) n_fft else p.win_length;
    var frames = naturalFrames(samples.len, p);
    if (p.snip_edges) {
        frames = if (samples.len >= win_len0) 1 + (samples.len - win_len0) / hop else 1;
    } else if (p.kaldi_mel) {
        // Kaldi flushes: num_frames = (num_samples + frame_shift/2) / frame_shift.
        frames = (samples.len + hop / 2) / hop;
    }
    if (p.drop_last_frame and frames > 1) frames -= 1;
    if (p.target_frames > 0) frames = p.target_frames;
    const n_freqs = n_fft / 2 + 1;
    const fb = try buildFilterbank(alloc, p);
    defer alloc.free(fb);
    // Sparse support of each filterbank row: triangular mel filters are
    // nonzero on a short contiguous bin range, but the dense matrix is
    // (n_mels x n_freqs). Skipping the exact-zero weights outside
    // [start, end) sums the same terms in the same order.
    const fb_ranges = try alloc.alloc(usize, @as(usize, p.n_mels) * 2);
    defer alloc.free(fb_ranges);
    for (0..p.n_mels) |m| {
        const row = fb[m * n_freqs ..][0..n_freqs];
        var start: usize = n_freqs;
        var end: usize = n_freqs;
        for (row, 0..) |w, k| {
            if (w != 0) {
                if (start == n_freqs) start = k;
                end = k + 1;
            }
        }
        fb_ranges[m * 2] = start;
        fb_ranges[m * 2 + 1] = end;
    }
    const win_len: usize = win_len0;
    var src_samples = samples;
    var emphasized: ?[]f32 = null;
    if (p.input_scale != 1.0 or p.dither != 0 or (p.preemphasis != 0 and !p.remove_dc_frame)) {
        const buf = try alloc.alloc(f32, samples.len);
        emphasized = buf;
        // Use the preprocessing buffer itself for the seeded noise sequence,
        // then overwrite it in-place with the dithered/pre-emphasized signal.
        if (p.dither != 0 and samples.len != 0) torch_rng.torchRandn(buf, samples.len);
        var prev_base: f32 = 0;
        for (samples, 0..) |v, i| {
            var base = v * p.input_scale;
            if (p.dither != 0) base += p.dither * buf[i];
            var scaled = base;
            if (p.preemphasis != 0 and !p.remove_dc_frame) {
                scaled = if (i == 0) scaled else scaled - p.preemphasis * prev_base;
            }
            buf[i] = scaled;
            prev_base = base;
        }
        src_samples = buf;
    }
    defer if (emphasized) |b| alloc.free(b);

    const buf_in = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(buf_in);
    const buf_out = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(buf_out);
    const scratch = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(scratch);
    const power = try alloc.alloc(f32, n_freqs);
    defer alloc.free(power);

    const win = try alloc.alloc(f32, win_len);
    defer alloc.free(win);
    for (0..win_len) |i| {
        if (p.window_povey) {
            win[i] = poveyWindow(i, win_len);
        } else if (p.window_hamming) {
            const denom: f32 = @floatFromInt(@max(win_len - 1, 1));
            win[i] = 0.54 - 0.46 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / denom);
        } else {
            const denom: f32 = if (p.window_periodic) @floatFromInt(win_len) else @floatFromInt(@max(win_len - 1, 1));
            win[i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / denom);
        }
    }
    const tw_table = try fft.buildTable(alloc, n_fft);
    defer alloc.free(tw_table);
    // Real-input packing: the FFT input is real-valued, so for even
    // n_fft a half-size complex FFT of even/odd-packed samples plus an
    // O(n_fft/2) recovery yields the same power spectrum (to FP
    // rounding) at roughly half the FFT cost.
    const use_pack = n_fft >= 2 and n_fft % 2 == 0;
    const half_n: usize = n_fft / 2;
    const packed_in = try alloc.alloc(fft.C32, if (use_pack) half_n else 0);
    defer alloc.free(packed_in);
    const packed_out = try alloc.alloc(fft.C32, if (use_pack) half_n else 0);
    defer alloc.free(packed_out);
    const packed_scratch = try alloc.alloc(fft.C32, if (use_pack) half_n else 0);
    defer alloc.free(packed_scratch);
    const half_table = try fft.buildTable(alloc, if (use_pack) half_n else 0);
    defer alloc.free(half_table);

    const data = try alloc.alloc(f32, frames * @as(usize, p.n_mels));
    errdefer alloc.free(data);
    const half_win: usize = win_len / 2;
    const fft_offset: usize = if (p.snip_edges) 0 else (n_fft - win_len) / 2;
    const len_i64: i64 = @intCast(src_samples.len);
    const log_floor: f32 = switch (p.log_kind) {
        .log10 => @log10(@as(f32, 1e-10)),
        .ln => @log(@as(f32, 5.9604645e-8)),
        .ln_clamp => @log(@as(f32, 1.1920929e-7)),
    };
    const frame_buf = try alloc.alloc(f32, win_len);
    defer alloc.free(frame_buf);
    for (0..frames) |t| {
        const win_start: i64 = if (p.snip_edges)
            @intCast(t * hop)
        else if (p.kaldi_mel)
            @as(i64, @intCast(t * hop + hop / 2)) - @as(i64, @intCast(half_win))
        else
            @as(i64, @intCast(t * hop)) - @as(i64, @intCast(half_win));
        const win_end: i64 = win_start + @as(i64, @intCast(win_len));
        const fully_outside = (win_end <= 0 or win_start >= len_i64);
        const can_skip = fully_outside and (p.pad_mode == .zero or (p.pad_mode == .reflect_start and win_start >= len_i64));
        if (can_skip) {
            for (0..p.n_mels) |m| data[t * @as(usize, p.n_mels) + m] = log_floor;
            continue;
        }
        const interior = win_start >= 0 and win_end <= len_i64;
        if (interior) {
            // Fast path (all but the first/last frame): the window lies
            // fully inside the signal, so no per-sample bounds/reflect
            // logic and no frame_buf round-trip are needed. Only the
            // zero-padding outside [fft_offset, fft_offset+win_len) is reset.
            @memset(buf_in[0..fft_offset], .{});
            @memset(buf_in[fft_offset + win_len ..], .{});
            const src_slice = src_samples[@intCast(win_start)..][0..win_len];
            const dst_slice = buf_in[fft_offset..][0..win_len];
            if (p.remove_dc_frame) {
                var mean: f32 = 0;
                for (src_slice) |v| mean += v;
                mean /= @as(f32, @floatFromInt(win_len));
                if (p.preemphasis != 0) {
                    // Streaming equivalent of the old backward in-place
                    // pass: each sample uses the previous DC-removed
                    // value (and itself for i==0), all unmodified.
                    var prev_dc: f32 = 0;
                    for (src_slice, win, dst_slice, 0..) |v, w, *dst, i| {
                        const dc = v - mean;
                        const prev = if (i == 0) dc else prev_dc;
                        dst.* = .{ .re = (dc - p.preemphasis * prev) * w, .im = 0 };
                        prev_dc = dc;
                    }
                } else {
                    for (src_slice, win, dst_slice) |v, w, *dst| {
                        dst.* = .{ .re = (v - mean) * w, .im = 0 };
                    }
                }
            } else {
                for (src_slice, win, dst_slice) |v, w, *dst| {
                    dst.* = .{ .re = v * w, .im = 0 };
                }
            }
        } else {
            for (buf_in) |*x| x.* = .{};
            for (0..win_len) |i| {
                const src_signed: i64 = win_start + @as(i64, @intCast(i));
                var v: f32 = 0;
                if (src_signed >= 0 and src_signed < len_i64) {
                    v = src_samples[@intCast(src_signed)];
                } else if (src_samples.len > 0) {
                    const reflectFn: *const fn (i64, usize) usize = if (p.kaldi_mel) &kaldiReflectIndex else &reflectIndex;
                    switch (p.pad_mode) {
                        .zero => {},
                        .reflect_start => if (src_signed < 0) {
                            v = src_samples[reflectFn(src_signed, src_samples.len)];
                        },
                        .reflect_both => {
                            v = src_samples[reflectFn(src_signed, src_samples.len)];
                        },
                    }
                }
                frame_buf[i] = v;
            }
            if (p.remove_dc_frame) {
                var mean: f32 = 0;
                for (frame_buf) |v| mean += v;
                mean /= @as(f32, @floatFromInt(win_len));
                for (frame_buf) |*v| v.* -= mean;
                if (p.preemphasis != 0) {
                    var i: usize = win_len;
                    while (i > 0) {
                        i -= 1;
                        frame_buf[i] -= p.preemphasis * (if (i == 0) frame_buf[0] else frame_buf[i - 1]);
                    }
                }
            }
            for (0..win_len) |i| {
                buf_in[fft_offset + i] = .{ .re = frame_buf[i] * win[i], .im = 0 };
            }
        }
        if (use_pack) {
            for (0..half_n) |i| {
                packed_in[i] = .{ .re = buf_in[2 * i].re, .im = buf_in[2 * i + 1].re };
            }
            fft.transformWithTable(packed_in, packed_out, packed_scratch, half_table);
            for (0..half_n) |k| {
                const yk = packed_out[k];
                const ymk = if (k == 0) packed_out[0] else packed_out[half_n - k];
                // E[k] = (Y[k] + conj(Y[-k]))/2, O[k] = (Y[k] - conj(Y[-k]))/(2i)
                const e_re = 0.5 * (yk.re + ymk.re);
                const e_im = 0.5 * (yk.im - ymk.im);
                const o_re = 0.5 * (yk.im + ymk.im);
                const o_im = -0.5 * (yk.re - ymk.re);
                var t_re = o_re;
                var t_im = o_im;
                if (k != 0) {
                    const w = tw_table[k];
                    t_re = o_re * w.re - o_im * w.im;
                    t_im = o_re * w.im + o_im * w.re;
                }
                const xr = e_re + t_re;
                const xi = e_im + t_im;
                power[k] = xr * xr + xi * xi;
                if (k == 0) {
                    const xr2 = e_re - t_re;
                    const xi2 = e_im - t_im;
                    power[half_n] = xr2 * xr2 + xi2 * xi2;
                }
            }
        } else {
            fft.transformWithTable(buf_in, buf_out, scratch, tw_table);
            for (buf_out[0..n_freqs], power) |c, *pw| {
                pw.* = c.re * c.re + c.im * c.im;
            }
        }
        for (0..p.n_mels) |m| {
            var acc: f32 = 0;
            const s = fb_ranges[m * 2];
            const e = fb_ranges[m * 2 + 1];
            const row = fb[m * n_freqs + s ..][0 .. e - s];
            for (row, power[s..e]) |wgt, pv| acc += wgt * pv;
            data[t * @as(usize, p.n_mels) + m] = switch (p.log_kind) {
                .log10 => @log10(@max(acc, 1e-10)),
                .ln => @log(acc + 5.9604645e-8),
                .ln_clamp => @log(@max(acc, 1.1920929e-7)),
            };
        }
    }
    if (p.per_bin_normalize and data.len > 0) {
        const valid: usize = if (p.target_frames > 0) frames else @min(frames, src_samples.len / @max(hop, 1));
        if (valid > 1) {
            // Row-major passes instead of per-bin column passes over the
            // strided (frames x n_mels) layout. Each bin's accumulator
            // still sees its values in the same t-ascending order, so
            // the arithmetic is bitwise identical to the column version;
            // data is frames*n_mels and is now streamed sequentially.
            const nm: usize = p.n_mels;
            const stats = try alloc.alloc(f32, nm * 2);
            defer alloc.free(stats);
            const means = stats[0..nm];
            const denoms = stats[nm..][0..nm];
            @memset(means, 0);
            @memset(denoms, 0);
            for (0..valid) |t| {
                const row = data[t * nm ..][0..nm];
                for (row, means) |v, *mean| mean.* += v;
            }
            const valid_f: f32 = @floatFromInt(valid);
            for (means) |*mean| mean.* /= valid_f;
            for (0..valid) |t| {
                const row = data[t * nm ..][0..nm];
                for (row, means, denoms) |v, mean, *varr| {
                    const dv = v - mean;
                    varr.* += dv * dv;
                }
            }
            const var_denom: f32 = @floatFromInt(valid - 1);
            for (denoms) |*varr| {
                varr.* = @sqrt(varr.* / var_denom) + 1e-5;
            }
            for (0..valid) |t| {
                const row = data[t * nm ..][0..nm];
                for (row, means, denoms) |*v, mean, denom| {
                    v.* = (v.* - mean) / denom;
                }
            }
            for (valid..frames) |t| {
                @memset(data[t * nm ..][0..nm], 0);
            }
        }
    } else if (p.normalize and data.len > 0) {
        var mx: f32 = data[0];
        for (data) |v| mx = @max(mx, v);
        const floor_v = mx - 8.0;
        for (data) |*v| v.* = (@max(v.*, floor_v) + 4.0) / 4.0;
    }
    return .{ .data = data, .frames = frames, .n_mels = p.n_mels };
}

test "mel long signal burst frame" {
    const a = std.testing.allocator;
    const samples = try a.alloc(f32, 87315);
    defer a.free(samples);
    @memset(samples, 0);
    for (280..1280) |i| {
        samples[i] = 0.47 * @sin(2.0 * std.math.pi * 160.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    }
    const mel = try computeLogMel(a, samples, .{ .n_mels = 80, .normalize = false });
    defer a.free(mel.data);
    try std.testing.expectApproxEqAbs(@as(f32, 1.43), mel.data[3 * 80 + 4], 0.15);
    var mx: f32 = -1e30;
    for (mel.data) |v| mx = @max(mx, v);
    try std.testing.expect(mx < 3.0);
}

test "mel frames and filterbank" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 101), naturalFrames(16000, Params{}));
    const fb = try buildFilterbank(a, Params{ .n_mels = 80 });
    defer a.free(fb);
    const n_freqs: usize = 201;
    var prev_peak: usize = 0;
    var ok = true;
    for ([_]usize{ 0, 20, 40, 60, 79 }) |m| {
        var peak: usize = 0;
        var best: f32 = -1;
        for (0..n_freqs) |k| {
            const v = fb[m * n_freqs + k];
            if (v > best) {
                best = v;
                peak = k;
            }
        }
        if (peak < prev_peak) ok = false;
        prev_peak = peak;
    }
    try std.testing.expect(ok);

    const samples = try a.alloc(f32, 16000);
    defer a.free(samples);
    for (samples, 0..) |*s, i| s.* = 0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const mel = try computeLogMel(a, samples, .{ .n_mels = 80, .target_frames = 300, .drop_last_frame = false });
    defer a.free(mel.data);
    try std.testing.expectEqual(@as(usize, 300), mel.frames);
    var lo: f32 = 0;
    var hi: f32 = 0;
    for (0..30) |m| lo = @max(lo, mel.data[10 * 80 + m]);
    for (60..80) |m| hi = @max(hi, mel.data[10 * 80 + m]);
    try std.testing.expect(lo > hi);
    const q = try computeLogMel(a, samples, .{ .n_mels = 128, .drop_last_frame = true });
    defer a.free(q.data);
    try std.testing.expectEqual(@as(usize, 100), q.frames);
}

test "povey window" {
    const n = 400;
    try std.testing.expectApproxEqAbs(@as(f32, 0), poveyWindow(0, n), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1), poveyWindow(199, n), 1e-3);
    for (1..n / 2) |i| {
        try std.testing.expectApproxEqAbs(poveyWindow(i, n), poveyWindow(n - 1 - i, n), 1e-6);
    }

    const a = std.testing.allocator;
    const samples = try a.alloc(f32, 16000);
    defer a.free(samples);
    for (samples, 0..) |*s, i| s.* = 0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const hann = try computeLogMel(a, samples, .{ .n_mels = 80, .normalize = false, .window_periodic = false });
    defer a.free(hann.data);
    const povey = try computeLogMel(a, samples, .{ .n_mels = 80, .normalize = false, .window_povey = true });
    defer a.free(povey.data);
    const both = try computeLogMel(a, samples, .{ .n_mels = 80, .normalize = false, .window_povey = true, .window_hamming = true });
    defer a.free(both.data);
    try std.testing.expectEqual(hann.data.len, povey.data.len);
    var differs = false;
    for (hann.data, povey.data) |h, v| {
        if (@abs(h - v) > 1e-3) differs = true;
    }
    try std.testing.expect(differs);
    for (povey.data, both.data) |v, b| try std.testing.expectApproxEqAbs(v, b, 1e-6);
}

test "dither is deterministic and perturbs output; preemphasis honors input_scale" {
    const a = std.testing.allocator;
    const samples = try a.alloc(f32, 4000);
    defer a.free(samples);
    for (samples, 0..) |*s, i| s.* = 0.25 * @sin(2.0 * std.math.pi * 300.0 * @as(f32, @floatFromInt(i)) / 16000.0);
    const base: Params = .{ .n_mels = 40, .preemphasis = 0.97, .normalize = false, .log_kind = .ln };
    var dp = base;
    dp.dither = 1e-3;
    const plain = try computeLogMel(a, samples, base);
    defer a.free(plain.data);
    const d1 = try computeLogMel(a, samples, dp);
    defer a.free(d1.data);
    const d2 = try computeLogMel(a, samples, dp);
    defer a.free(d2.data);
    try std.testing.expectEqualSlices(f32, d1.data, d2.data);
    var differs = false;
    for (plain.data, d1.data) |x, y| {
        if (x != y) differs = true;
    }
    try std.testing.expect(differs);
    // Pre-emphasis with input_scale must match the hand-computed reference.
    var sp = base;
    sp.input_scale = 2.0;
    const scaled = try computeLogMel(a, samples, sp);
    defer a.free(scaled.data);
    const pre = try a.alloc(f32, samples.len);
    defer a.free(pre);
    for (samples, 0..) |v, i| pre[i] = if (i == 0) v * 2.0 else v * 2.0 - 0.97 * (samples[i - 1] * 2.0);
    var rp = base;
    rp.preemphasis = 0;
    const ref = try computeLogMel(a, pre, rp);
    defer a.free(ref.data);
    for (scaled.data, ref.data) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-4);
}
