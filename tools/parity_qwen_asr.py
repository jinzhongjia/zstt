#!/usr/bin/env python3
"""Qwen3-ASR config/frontend check (stdlib only)."""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave


def write_json(path, value):
    with open(path, "w") as f:
        json.dump(value, f)


def check_config(exe, td, name, config, expected):
    model_dir = os.path.join(td, name)
    os.makedirs(model_dir)
    write_json(os.path.join(model_dir, "config.json"), config)
    proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
    print(proc.stdout)
    assert proc.returncode == 0 and "family: qwen3_asr" in proc.stdout, proc.stdout + proc.stderr
    for fragment in expected:
        assert fragment in proc.stdout, proc.stdout


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        check_config(exe, td, "model-0.6b", {
            "model_type": "qwen3_asr",
            "audio_config": {"d_model": 896, "num_hidden_layers": 18, "num_attention_heads": 14, "conv_dim": 480},
            "text_config": {"hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
                            "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "rope_theta": 1000000},
        }, ["audio_d=896", "audio_layers=18", "hidden=1024", "vocab=151936"])
        check_config(exe, td, "model-1.7b", {
            "model_type": "qwen3_asr",
            "thinker_config": {
                "audio_config": {"d_model": 1024, "encoder_layers": 24, "num_hidden_layers": 24,
                                 "encoder_attention_heads": 16, "num_attention_heads": 16,
                                 "downsample_hidden_size": 480, "n_window": 50, "num_mel_bins": 128},
                "text_config": {"hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16,
                                "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
                                "rope_theta": 1000000, "rms_norm_eps": 0.000001},
            },
        }, ["audio_d=1024", "audio_layers=24", "hidden=2048", "vocab=151936"])

        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(0.4 * 32767 * math.sin(2 * math.pi * 300 * i / 16000)))
                                    for i in range(16000)))
        proc = subprocess.run([exe, "mel-dump", "--audio", wav_path, "--n-mels", "128"],
                              capture_output=True, text=True, timeout=120)
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        print(first)
        assert "frames=100" in first and "n_mels=128" in first, first
    print("parity_qwen_asr OK (0.6B/1.7B config and frontend; layer parity needs real weights)")


if __name__ == "__main__":
    main()
