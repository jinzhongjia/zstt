#!/usr/bin/env python3
"""Mel frontend check vs a pure-Python f64 reference (stdlib only)."""
import cmath
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave

N_FFT = 400
HOP = 160
SR = 16000


def fft(x):
    n = len(x)
    if n == 1:
        return x[:]
    p = None
    d = 2
    while d * d <= n:
        if n % d == 0:
            p = d
            break
        d += 1
    if p is None:
        return [sum(x[t] * cmath.exp(-2j * math.pi * k * t / n) for t in range(n)) for k in range(n)]
    m = n // p
    subs = [fft(x[j::p]) for j in range(p)]
    out = []
    for k in range(n):
        acc = 0j
        for j in range(p):
            acc += cmath.exp(-2j * math.pi * j * k / n) * subs[j][k % m]
        out.append(acc)
    return out


def hz_to_mel(f):
    return f * (3.0 / 200.0) if f < 1000.0 else 15.0 + 27.0 * math.log(f / 1000.0) / math.log(6.4)


def mel_to_hz(m):
    return m * (200.0 / 3.0) if m < 15.0 else 1000.0 * (6.4 ** ((m - 15.0) / 27.0))


def filterbank(n_mels):
    n_freqs = N_FFT // 2 + 1
    mel_min, mel_max = hz_to_mel(0.0), hz_to_mel(8000.0)
    pts = [mel_to_hz(mel_min + (mel_max - mel_min) * i / (n_mels + 1)) for i in range(n_mels + 2)]
    fb = [[0.0] * n_freqs for _ in range(n_mels)]
    for m in range(n_mels):
        left, center, right = pts[m], pts[m + 1], pts[m + 2]
        enorm = 2.0 / (right - left)
        for k in range(n_freqs):
            hz = k * SR / N_FFT
            w = 0.0
            if left <= hz <= center and center > left:
                w = (hz - left) / (center - left)
            elif center < hz <= right and right > center:
                w = (right - hz) / (right - center)
            fb[m][k] = w * enorm
    return fb


def _sample_at(samples, idx):
    n = len(samples)
    if n == 0:
        return 0.0
    if 0 <= idx < n:
        return samples[idx]
    if n == 1:
        return samples[0]
    period = 2 * (n - 1)
    m = idx % period
    return samples[m if m < n else period - m]


def reference_mel(samples, n_mels, target_frames):
    fb = filterbank(n_mels)
    win = [0.5 - 0.5 * math.cos(2 * math.pi * i / N_FFT) for i in range(N_FFT)]
    frames = target_frames
    out = []
    half = N_FFT // 2
    for t in range(frames):
        buf = []
        for i in range(N_FFT):
            idx = t * HOP + i - half
            v = _sample_at(samples, idx)
            buf.append(complex(v * win[i], 0.0))
        spec = fft(buf)
        power = [(c.real * c.real + c.imag * c.imag) for c in spec[: N_FFT // 2 + 1]]
        row = []
        for m in range(n_mels):
            acc = sum(fb[m][k] * power[k] for k in range(len(power)))
            row.append(math.log10(max(acc, 1e-10)))
        out.append(row)
    mx = max(max(r) for r in out)
    floor_v = mx - 8.0
    return [[(max(v, floor_v) + 4.0) / 4.0 for v in r] for r in out]


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    raw = [0.5 * math.sin(2 * math.pi * 440.0 * i / SR) + 0.25 * math.sin(2 * math.pi * 1234.0 * i / SR)
           for i in range(SR)]
    samples = [int(max(-1.0, min(1.0, s)) * 32767) / 32768.0 for s in raw]
    wav_samples = raw
    with tempfile.TemporaryDirectory() as td:
        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32767)) for s in wav_samples))
        proc = subprocess.run([exe, "mel-dump", "--audio", wav_path, "--n-mels", "80", "--expect-frames", "100"],
                              capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise SystemExit(f"mel-dump failed rc={proc.returncode}: {proc.stderr}")
    lines = proc.stdout.strip().splitlines()
    assert lines[0].startswith("# frames=100"), lines[0]
    zig = [[float(x) for x in ln.split("\t")] for ln in lines[1:]]
    ref = reference_mel(samples, 80, 100)
    assert len(zig) == len(ref) == 100 and len(zig[0]) == 80
    max_err = 0.0
    worst = (0, 0)
    for t in range(100):
        for m in range(80):
            e = abs(zig[t][m] - ref[t][m])
            if e > max_err:
                max_err = e
                worst = (t, m)
    print(f"worst frame={worst[0]} bin={worst[1]} zig={zig[worst[0]][worst[1]]} ref={ref[worst[0]][worst[1]]}")
    print(f"max_abs_err={max_err:.3e}")
    if max_err > 1e-3:
        raise SystemExit(f"FAIL: mel mismatch {max_err:.3e} > 1e-3")
    print("parity_mel OK")


if __name__ == "__main__":
    main()
