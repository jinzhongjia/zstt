#!/usr/bin/env python3
"""Loader check: toy safetensors dir + zstt inspect (stdlib only)."""
import json
import os
import struct
import subprocess
import sys
import tempfile


def write_safetensors(path, tensors):
    """tensors: list[(name, shape, flat_f32)]"""
    header = {}
    offset = 0
    data = bytearray()
    for name, shape, values in tensors:
        nbytes = len(values) * 4
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        data += struct.pack("<%df" % len(values), *values)
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(data)


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        os.makedirs(model_dir)
        config = {
            "model_type": "whisper", "d_model": 384, "encoder_layers": 6, "decoder_layers": 6,
            "encoder_attention_heads": 6, "decoder_attention_heads": 6, "n_mels": 80, "vocab_size": 51865,
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        write_safetensors(os.path.join(model_dir, "model.safetensors"),
                          [("model.encoder.conv1.weight", [384, 80, 3], [0.0] * (384 * 80 * 3))])
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        out = proc.stdout
        print(out)
        assert proc.returncode == 0, proc.stderr
        assert "family: whisper" in out, out
        assert "d_model=384" in out and "n_mels=80" in out and "vocab=51865" in out, out

        with open(os.path.join(model_dir, "config.json"), "w") as f:
            f.write("{not json")
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print("corrupt config inspect rc =", proc.returncode)
        assert proc.returncode != 0
    print("parity_loader OK")


if __name__ == "__main__":
    main()
