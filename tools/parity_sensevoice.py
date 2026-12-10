#!/usr/bin/env python3
"""SenseVoiceSmall config/frontend check (stdlib only).

Covers both directory layouts zstt accepts:
  * converted safetensors dir (config.json, model_type=sensevoice)
  * native FunASR dir (config.yaml + model.pt)
Validates `inspect` family detection for both and the Kaldi fbank frame
count (snip-edges: (N-400)/160+1) via `mel-dump --sensevoice`.
Layer-level parity on real weights is checked against FunASR/torch
(see docs/DESIGN.md).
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
            "model_type": "sensevoice",
            "input_size": 560,
            "output_size": 512,
            "attention_heads": 4,
            "linear_units": 2048,
            "num_blocks": 50,
            "tp_blocks": 20,
            "kernel_size": 11,
            "n_mels": 80,
            "lfr_m": 7,
            "lfr_n": 6,
            "vocab_size": 25055,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: sensevoice" in proc.stdout, proc.stdout + proc.stderr
        assert "input=560" in proc.stdout and "blocks=50" in proc.stdout and "tp_blocks=20" in proc.stdout

        native_dir = os.path.join(td, "native")
        os.makedirs(native_dir)
        with open(os.path.join(native_dir, "config.yaml"), "w") as f:
            f.write(
                "encoder_conf:\n"
                "    output_size: 512\n"
                "    attention_heads: 4\n"
                "    linear_units: 2048\n"
                "    num_blocks: 50\n"
                "    tp_blocks: 20\n"
                "    kernel_size: 11\n"
                "frontend_conf:\n"
                "    fs: 16000\n"
                "    n_mels: 80\n"
                "    frame_length: 25\n"
                "    frame_shift: 10\n"
                "    lfr_m: 7\n"
                "    lfr_n: 6\n"
            )
        proc = subprocess.run([exe, "inspect", "--model", native_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: sensevoice" in proc.stdout, proc.stdout + proc.stderr
        assert "input=560" in proc.stdout and "blocks=50" in proc.stdout

        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(0.4 * 32767 * math.sin(2 * math.pi * 300 * i / 16000)))
                                    for i in range(16000)))
        proc = subprocess.run([exe, "mel-dump", "--sensevoice", "--audio", wav_path], capture_output=True, text=True, timeout=120)
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        print(first)
        # Snip-edges kaldi frames: (16000-400)/160+1 = 98, 80 mel bins (pre-LFR).
        assert "frames=98" in first and "n_mels=80" in first, first
    print("parity_sensevoice OK (config/frontend only; layer parity needs real weights)")


if __name__ == "__main__":
    main()
