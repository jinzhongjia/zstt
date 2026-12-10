#!/usr/bin/env python3
"""Zipformer config check (stdlib only).

Mirrors the sherpa-onnx/icefall export metadata (per-stack encoder dims,
layers, heads, kernel sizes, chunk and left context). Validates family
detection and parsed dimensions in `zstt inspect`. Layer-level parity on
real weights is checked against the sherpa-onnx ONNX streaming reference
(see docs/DESIGN.md).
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
            "model_type": "zipformer",
            "encoder_dim": [192, 256, 256, 256, 256, 256],
            "num_encoder_layers": [2, 2, 2, 2, 2, 2],
            "downsampling_factor": [1, 2, 4, 8, 4, 2],
            "num_heads": [4, 4, 4, 8, 4, 4],
            "feedforward_dim": [512, 768, 768, 768, 768, 768],
            "cnn_module_kernel": [31, 31, 15, 15, 15, 31],
            "query_head_dim": 32,
            "value_head_dim": 12,
            "pos_head_dim": 4,
            "pos_dim": 48,
            "output_downsampling_factor": 2,
            "feature_dim": 80,
            "vocab_size": 1000,
            "blank_id": 0,
            "decode_chunk_len": 64,
            "left_context_frames": 256,
            "is_ctc": True,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: zipformer" in proc.stdout, proc.stdout + proc.stderr
        assert "stacks=6" in proc.stdout and "vocab=1000" in proc.stdout
        assert "chunk=32" in proc.stdout and "left=256" in proc.stdout
    print("parity_zipformer OK (config only; layer parity needs real weights)")


if __name__ == "__main__":
    main()
