#!/usr/bin/env python3
"""Nemotron 3.5 ASR config/frontend check (stdlib only).

Mirrors the upstream HF config (encoder_config + RNNT decoder + prompt
fields). Validates family detection in `zstt inspect` and the mel frontend
frame count (drop-last-frame, 128 mel) via `mel-dump --nemotron`.
Layer-level parity on real weights is checked with transformers
`Nemotron3_5AsrForRNNT` (see docs/DESIGN.md).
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
            "model_type": "nemotron3_5_asr",
            "architectures": ["Nemotron3_5AsrForRNNT"],
            "vocab_size": 13088,
            "blank_token_id": 13087,
            "decoder_hidden_size": 640,
            "num_decoder_layers": 2,
            "hidden_act": "relu",
            "max_symbols_per_step": 10,
            "num_prompts": 128,
            "prompt_intermediate_size": 2048,
            "default_prompt_id": 101,
            "encoder_config": {
                "model_type": "nemotron_asr_streaming_encoder",
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "intermediate_size": 4096,
                "conv_kernel_size": 9,
                "subsampling_conv_channels": 256,
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "subsampling_factor": 8,
                "num_mel_bins": 128,
                "sliding_window": 57,
                "default_num_lookahead_tokens": 3,
            },
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: nemotron_asr" in proc.stdout, proc.stdout + proc.stderr
        assert "d_model=1024" in proc.stdout and "enc_layers=24" in proc.stdout
        assert "blank=13087" in proc.stdout and "vocab=13088" in proc.stdout

        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", int(0.4 * 32767 * math.sin(2 * math.pi * 300 * i / 16000)))
                                    for i in range(16000)))
        proc = subprocess.run([exe, "mel-dump", "--nemotron", "--audio", wav_path], capture_output=True, text=True, timeout=120)
        first = proc.stdout.splitlines()[0] if proc.stdout else ""
        print(first)
        # 1 s at hop 160 with drop-last-frame => floor(16000/160) = 100 frames.
        assert "frames=100" in first and "n_mels=128" in first, first
        vals = [float(x) for x in proc.stdout.splitlines()[1].split("\t")]
        assert all(math.isfinite(v) for v in vals)
    print("parity_nemotron OK (config/frontend only; layer parity needs real weights)")


if __name__ == "__main__":
    main()
