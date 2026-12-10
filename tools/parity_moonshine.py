#!/usr/bin/env python3
"""Moonshine config check (stdlib only).

Mirrors the upstream HF config (`MoonshineForConditionalGeneration`) and
validates family detection plus the parsed dimensions in `zstt inspect`.
Moonshine consumes the raw waveform (no mel frontend), so there is no
`mel-dump` mode; layer-level parity on real weights is checked against a
NumPy port of the HF reference (see docs/DESIGN.md), and
tests/integration.zig covers a synthetic end-to-end run.
"""
import json
import os
import subprocess
import sys
import tempfile


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        os.makedirs(model_dir)
        config = {
            "architectures": ["MoonshineForConditionalGeneration"],
            "model_type": "moonshine",
            "hidden_size": 288,
            "encoder_num_hidden_layers": 6,
            "decoder_num_hidden_layers": 6,
            "encoder_num_attention_heads": 8,
            "decoder_num_attention_heads": 8,
            "encoder_num_key_value_heads": 8,
            "decoder_num_key_value_heads": 8,
            "intermediate_size": 1152,
            "vocab_size": 32768,
            "max_position_embeddings": 194,
            "partial_rotary_factor": 0.9,
            "rope_theta": 10000.0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 2,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: moonshine" in proc.stdout, proc.stdout + proc.stderr
        assert "d_model=288" in proc.stdout
        assert "enc_layers=6" in proc.stdout and "dec_layers=6" in proc.stdout
        assert "vocab=32768" in proc.stdout
    print("parity_moonshine OK (config only; layer parity needs real weights)")


if __name__ == "__main__":
    main()
