//! Slaney 风格 log-mel 前端（Whisper / Cohere / Qwen3-ASR 共用参数化实现）。
//! Framing：两端零填充 n_fft/2（center），周期 Hann 窗，未归一化 FFT，功率谱 |X|²，
//! log10(max(·,1e-10))（与 HF 一致，不乘 10），动态范围 max(x, max−8)，归一化 (x+4)/4（可关）。
//! Whisper 目标帧数在调用方以 target_frames=3000 请求；Qwen 以 drop_last_frame 请求；
//! Cohere 自然帧数。口径与 tools/parity_mel.py 一致。
const std = @import("std");
const fft = @import("fft.zig");

pub const PadMode = enum { zero, reflect_start, reflect_both };

pub const Params = struct {
    n_fft: u32 = 400,
    hop: u32 = 160,
    sample_rate: u32 = 16000,
    n_mels: u32 = 80,
    fmin: f32 = 0,
    fmax: f32 = 8000,
    target_frames: u32 = 0, // 0 = 自然帧数；>0 补零/截断到该帧数
    drop_last_frame: bool = false,
    normalize: bool = true, // 动态范围 +(x+4)/4；某些前端（Cohere）构造时可关（仍执行 log10）
    pad_mode: PadMode = .zero, // whisper=reflect_start（pad_or_trim 后左 reflect）、qwen=reflect_both、cohere=zero
};

fn reflectIndex(idx: i64, len: usize) usize {
    if (len <= 1) return 0;
    const period: i64 = @intCast(2 * (len - 1));
    var m = @mod(idx, period);
    if (m < 0) m += period;
    if (m >= @as(i64, @intCast(len))) m = period - m;
    return @intCast(m);
}

pub const Mel = struct {
    data: []const f32, // 行主序 [frames][n_mels]
    frames: usize,
    n_mels: usize,
};

/// Slaney：1000 Hz 以下线性（mel = f·3/200），以上对数段。
pub fn hzToMel(f: f32) f32 {
    if (f < 1000.0) return f * (3.0 / 200.0);
    return 15.0 + 27.0 * @log(f / 1000.0) / @log(@as(f32, 6.4));
}
pub fn melToHz(m: f32) f32 {
    if (m < 15.0) return m * (200.0 / 3.0);
    return 1000.0 * std.math.pow(f32, 6.4, (m - 15.0) / 27.0);
}

/// 构建滤波器组 [n_mels][n_fft/2+1]（Slaney 面积归一，与 librosa 一致）。
pub fn buildFilterbank(alloc: std.mem.Allocator, p: Params) error{OutOfMemory}![]f32 {
    const n_freqs: usize = @as(usize, p.n_fft) / 2 + 1;
    const fb = try alloc.alloc(f32, @as(usize, p.n_mels) * n_freqs);
    @memset(fb, 0);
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
    // center 零填充后：1 + floor(len / hop)
    return 1 + sample_count / @as(usize, p.hop);
}

pub fn computeLogMel(alloc: std.mem.Allocator, samples: []const f32, p: Params) error{OutOfMemory}!Mel {
    const n_fft: usize = p.n_fft;
    const hop: usize = p.hop;
    var frames = naturalFrames(samples.len, p);
    if (p.drop_last_frame and frames > 1) frames -= 1;
    if (p.target_frames > 0) frames = p.target_frames;
    const n_freqs = n_fft / 2 + 1;
    const fb = try buildFilterbank(alloc, p);
    defer alloc.free(fb);

    const buf_in = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(buf_in);
    const buf_out = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(buf_out);
    const scratch = try alloc.alloc(fft.C32, n_fft);
    defer alloc.free(scratch);
    const power = try alloc.alloc(f32, n_freqs);
    defer alloc.free(power);

    const win = try alloc.alloc(f32, n_fft);
    defer alloc.free(win);
    for (0..n_fft) |i| {
        // 周期 Hann
        win[i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n_fft)));
    }
    const tw_table = try fft.buildTable(alloc, n_fft);
    defer alloc.free(tw_table);

    const data = try alloc.alloc(f32, frames * @as(usize, p.n_mels));
    errdefer alloc.free(data);
    const half: usize = n_fft / 2;
    const len_i64: i64 = @intCast(samples.len);
    for (0..frames) |t| {
        // 窗口与信号区间无交集且填充模式不会映回信号时整帧为零：直接填 log 地板值。
        const win_start: i64 = @as(i64, @intCast(t * hop)) - @as(i64, @intCast(half));
        const win_end: i64 = win_start + @as(i64, @intCast(n_fft));
        const fully_outside = (win_end <= 0 or win_start >= len_i64);
        const can_skip = fully_outside and (p.pad_mode == .zero or (p.pad_mode == .reflect_start and win_start >= len_i64));
        if (can_skip) {
            const log_floor: f32 = @log10(@as(f32, 1e-10));
            for (0..p.n_mels) |m| data[t * @as(usize, p.n_mels) + m] = log_floor;
            continue;
        }
        for (0..n_fft) |i| {
            const src_signed: i64 = @as(i64, @intCast(t * hop + i)) - @as(i64, @intCast(half));
            var v: f32 = 0;
            if (src_signed >= 0 and src_signed < len_i64) {
                v = samples[@intCast(src_signed)];
            } else if (samples.len > 0) {
                switch (p.pad_mode) {
                    .zero => {},
                    .reflect_start => if (src_signed < 0) {
                        v = samples[reflectIndex(src_signed, samples.len)];
                    },
                    .reflect_both => {
                        v = samples[reflectIndex(src_signed, samples.len)];
                    },
                }
            }
            buf_in[i] = .{ .re = v * win[i], .im = 0 };
        }
        fft.transformWithTable(buf_in, buf_out, scratch, tw_table);
        for (0..n_freqs) |k| {
            power[k] = buf_out[k].re * buf_out[k].re + buf_out[k].im * buf_out[k].im;
        }
        for (0..p.n_mels) |m| {
            var acc: f32 = 0;
            const row = fb[m * n_freqs ..][0..n_freqs];
            for (row, 0..) |wgt, k| acc += wgt * power[k];
            data[t * @as(usize, p.n_mels) + m] = @log10(@max(acc, 1e-10));
        }
    }
    if (p.normalize and data.len > 0) {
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
    // 160Hz 正弦突发在 bin4 的 log10 mel 应约 log10(26.9)=1.43（防 ×10 回归）。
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
    // 首个滤波器峰值应在低频，末个在高频（峰位单调递增的大致检查）
    const n_freqs: usize = 201;
    var prev_peak: usize = 0;
    var ok = true;
    for ([_]usize{ 0, 20, 40, 60, 79 }) |m| {
        var peak: usize = 0;
        var best: f32 = -1;
        for (0..n_freqs) |k| {
            const v = fb[m * n_freqs + k];
            if (v > best) { best = v; peak = k; }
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
    // 440Hz 能量应集中在低 mel 段（bin < 30 有明显高于高频段的值）
    var lo: f32 = 0;
    var hi: f32 = 0;
    for (0..30) |m| lo = @max(lo, mel.data[10 * 80 + m]);
    for (60..80) |m| hi = @max(hi, mel.data[10 * 80 + m]);
    try std.testing.expect(lo > hi);
    // Qwen 口径：丢末帧 => 100 帧/秒
    const q = try computeLogMel(a, samples, .{ .n_mels = 128, .drop_last_frame = true });
    defer a.free(q.data);
    try std.testing.expectEqual(@as(usize, 100), q.frames);
}
