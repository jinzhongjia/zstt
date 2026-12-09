#!/usr/bin/env python3
"""Cohere Transcribe 2.0 配置/前端对照（纯标准库）。

验证：config 家族识别（cohere_asr_v2）、128 mel 前端帧数口径。
FastConformer 编码器/解码器逐层数值 parity 需要真实 cohere-transcribe-2.0-nano
权重与 torch 环境，本脚本不宣称该项（见 DESIGN §10）。

用法: python3 tools/parity_cohere.py [zstt 二进制路径]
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
    exe = sys.argv[1] if len(sys.argv) > 1 else "zig-out/bin/zstt"
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        os.makedirs(model_dir)
        config = {
            "model_type": "cohere_asr_v2",
            "audio_config": {"d_model": 512, "num_hidden_layers": 24, "num_attention_heads": 8, "num_mel_bins": 128},
            "text_config": {"hidden_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8,
                            "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 64000},
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: cohere_asr_v2" in proc.stdout, proc.stdout + proc.stderr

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
        # mel-dump 固定 drop-last: 1 秒音频自然帧 101 -> 100
        assert "frames=100" in first and "n_mels=128" in first, first
    print("parity_cohere OK (config/frontend only; encoder/decoder layer parity needs real weights)")


if __name__ == "__main__":
    main()
