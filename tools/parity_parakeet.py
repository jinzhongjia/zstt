#!/usr/bin/env python3
"""Parakeet TDT config/frontend check (stdlib only).

Mirrors the upstream HF config for `nvidia/parakeet-tdt-0.6b-v3`
(encoder_config + TDT decoder + durations). Validates family detection in
`zstt inspect` and the mel frontend frame count (drop-last-frame, 128 mel,
per-bin normalized) via `mel-dump --parakeet`. Layer-level and transcript
parity on real weights are checked against transformers `ParakeetForTDT`
(see docs/DESIGN.md); this script only exercises invariants reproducible
without the weights.
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        os.makedirs(model_dir)
        config = {
            "model_type": "parakeet_tdt",
            "architectures": ["ParakeetForTDT"],
            "vocab_size": 8193,
            "blank_token_id": 8192,
            "decoder_hidden_size": 640,
            "num_decoder_layers": 2,
            "hidden_act": "relu",
            "max_symbols_per_step": 10,
            "durations": [0, 1, 2, 3, 4],
            "encoder_config": {
                "model_type": "parakeet_encoder",
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "intermediate_size": 4096,
                "hidden_act": "silu",
                "conv_kernel_size": 9,
                "subsampling_conv_channels": 256,
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "subsampling_factor": 8,
                "num_mel_bins": 128,
                "attention_bias": False,
                "convolution_bias": False,
                "scale_input": False,
            },
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and ("family: parakeet_tdt" in proc.stdout or "family: parakeet_asr" in proc.stdout), proc.stdout + proc.stderr
        assert "d_model=1024" in proc.stdout and "enc_layers=24" in proc.stdout
        assert "blank=8192" in proc.stdout and "vocab=8193" in proc.stdout
        assert "durations=5" in proc.stdout

        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(0.4 * 32767 * math.sin(2 * math.pi * 300 * i / 16000)))
                                    for i in range(16000)))
        proc = subprocess.run([exe, "mel-dump", "--parakeet", "--audio", wav_path], capture_output=True, text=True, timeout=120)
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        print(first)
        # 1 s at hop 160 with drop-last-frame => floor(16000/160) = 100 frames.
        assert "frames=100" in first and "n_mels=128" in first, first
        vals = []
        for ln in proc.stdout.splitlines()[1:]:
            vals.extend(float(x) for x in ln.split("\t"))
        assert vals and all(math.isfinite(v) for v in vals)
        # Per-bin normalization is part of the Parakeet frontend: with a
        # single stationary tone the normalized output must be centered
        # near zero mean per bin over time (Bessel-corrected unit variance).
        frames = 100
        n_mels = 128
        rows = [vals[t * n_mels:(t + 1) * n_mels] for t in range(frames)]
        for m in (0, 64, 127):
            col = [rows[t][m] for t in range(frames)]
            mean = sum(col) / len(col)
            var = sum((v - mean) ** 2 for v in col) / (len(col) - 1)
            assert abs(mean) < 1e-3, (m, mean)
            assert abs(math.sqrt(var) - 1.0) < 1e-2, (m, math.sqrt(var))
    print("parity_parakeet OK (config/frontend only; layer parity needs real weights)")


if __name__ == "__main__":
    main()
