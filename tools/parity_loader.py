#!/usr/bin/env python3
"""加载器对照（纯标准库）：生成玩具 safetensors 目录，检查 `zstt inspect` 的家族识别与超参。

用法: python3 tools/parity_loader.py [zstt 二进制路径]
"""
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
    exe = sys.argv[1] if len(sys.argv) > 1 else "zig-out/bin/zstt"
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

        # 畸形 config.json 应报错而不是崩溃（inspect 只读配置；权重头校验在加载路径，
        # 由单测的截断/头长上限用例与 tests/integration.zig 变异测试覆盖）
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            f.write("{not json")
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print("corrupt config inspect rc =", proc.returncode)
        assert proc.returncode != 0
    print("parity_loader OK")


if __name__ == "__main__":
    main()
