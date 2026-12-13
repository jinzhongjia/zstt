#!/usr/bin/env python3
"""Whisper toy-weight end-to-end check: thread-count determinism (stdlib only)."""
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import wave

D = 16
FF = 64
VOCAB = 261


def byte_token_cp(b):
    n = 0
    for i in range(b + 1):
        printable = (33 <= i <= 126) or (161 <= i <= 172) or (174 <= i <= 255)
        if not printable:
            if i == b:
                return 256 + n
            n += 1
    return b


def write_safetensors(path, entries):
    header = {}
    offset = 0
    data = bytearray()
    for name, shape, values in entries:
        nbytes = len(values) * 4
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        data += struct.pack("<%df" % len(values), *values)
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(data)


def build_model(model_dir, n_mels=80):
    rng = random.Random(424242)

    def vals(n, scale):
        return [rng.uniform(-scale, scale) for _ in range(n)]

    def ones(n):
        return [1.0 + rng.uniform(-0.01, 0.01) for _ in range(n)]

    def lin(name, rows, cols, out):
        out.append((name, [rows, cols], vals(rows * cols, 0.05)))

    def bias(name, n, out):
        out.append((name, [n], vals(n, 0.01)))

    def norm(name, n, out):
        out.append((name, [n], ones(n)))
        bias(name.replace("weight", "bias"), n, out)

    e = []
    e.append(("model.encoder.conv1.weight", [D, n_mels, 3], vals(D * n_mels * 3, 0.1)))
    bias("model.encoder.conv1.bias", D, e)
    e.append(("model.encoder.conv2.weight", [D, D, 3], vals(D * D * 3, 0.05)))
    bias("model.encoder.conv2.bias", D, e)
    e.append(("model.encoder.embed_positions.weight", [1500, D], vals(1500 * D, 0.01)))
    for prefix, is_dec in [("model.encoder.layers.0.", False), ("model.decoder.layers.0.", True)]:
        norm(prefix + "self_attn_layer_norm.weight", D, e)
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            lin(f"{prefix}self_attn.{proj}.weight", D, D, e)
            bias(f"{prefix}self_attn.{proj}.bias", D, e)
        if is_dec:
            norm(prefix + "encoder_attn_layer_norm.weight", D, e)
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                lin(f"{prefix}encoder_attn.{proj}.weight", D, D, e)
                bias(f"{prefix}encoder_attn.{proj}.bias", D, e)
        norm(prefix + "final_layer_norm.weight", D, e)
        lin(prefix + "fc1.weight", FF, D, e)
        bias(prefix + "fc1.bias", FF, e)
        lin(prefix + "fc2.weight", D, FF, e)
        bias(prefix + "fc2.bias", D, e)
    norm("model.encoder.layer_norm.weight", D, e)
    lin("model.decoder.embed_tokens.weight", VOCAB, D, e)
    e.append(("model.decoder.embed_positions.weight", [448, D], vals(448 * D, 0.01)))
    norm("model.decoder.layer_norm.weight", D, e)

    os.makedirs(model_dir, exist_ok=True)
    config = {
        "model_type": "whisper", "d_model": D, "encoder_layers": 1, "decoder_layers": 1,
        "encoder_attention_heads": 2, "decoder_attention_heads": 2, "num_mel_bins": n_mels,
        "encoder_ffn_dim": FF, "decoder_ffn_dim": FF,
        "vocab_size": VOCAB, "max_source_positions": 1500, "max_target_positions": 448,
        "decoder_start_token_id": 256,
    }
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump(config, f)
    write_safetensors(os.path.join(model_dir, "model.safetensors"), e)

    vocab = {}
    for b in range(256):
        vocab[chr(byte_token_cp(b))] = b
    specials = {"<|startoftranscript|>": 256, "<|en|>": 257, "<|transcribe|>": 258,
                "<|notimestamps|>": 259, "<|endoftext|>": 260}
    tok = {
        "model": {"vocab": vocab, "merges": []},
        "added_tokens": [{"content": k, "id": v, "special": True} for k, v in specials.items()],
    }
    with open(os.path.join(model_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok, f, ensure_ascii=False)
    generation = {
        "eos_token_id": 260, "decoder_start_token_id": 256,
        "task": "transcribe", "task_to_id": {"transcribe": 258, "translate": 258},
        "no_timestamps_token_id": 259, "suppress_tokens": [], "begin_suppress_tokens": [],
    }
    with open(os.path.join(model_dir, "generation_config.json"), "w") as f:
        json.dump(generation, f)
    with open(os.path.join(model_dir, "preprocessor_config.json"), "w") as f:
        json.dump({"feature_size": n_mels, "nb_max_frames": 3000, "n_fft": 400, "hop_length": 160}, f)


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        build_model(model_dir)
        model128_dir = os.path.join(td, "model128")
        build_model(model128_dir, n_mels=128)
        wav_path = os.path.join(td, "tone.wav")
        with wave.open(wav_path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            frames = b"".join(struct.pack("<h", int(0.5 * 32767 * math.sin(2 * math.pi * 440.0 * i / 16000)))
                              for i in range(16000))
            w.writeframes(frames)
        outs = []
        for label, mdir in [("80mel", model_dir), ("128mel", model128_dir)]:
            proc = subprocess.run(
                [exe, "transcribe", "--model", mdir, "--audio", wav_path,
                 "--threads", "1", "--max-tokens", "2"],
                capture_output=True, timeout=300)
            if proc.returncode != 0:
                raise SystemExit(f"{label} transcribe failed rc={proc.returncode}: {proc.stderr!r}")
            print(f"{label} output={proc.stdout.strip()!r}")
        for threads in ["1", "4"]:
            proc = subprocess.run(
                [exe, "transcribe", "--model", model_dir, "--audio", wav_path,
                 "--threads", threads, "--max-tokens", "16"],
                capture_output=True, timeout=300)
            if proc.returncode != 0:
                raise SystemExit(f"transcribe failed threads={threads} rc={proc.returncode}: {proc.stderr!r}")
            outs.append(proc.stdout)
            print(f"threads={threads} output={proc.stdout.strip()!r}")
        assert outs[0] == outs[1], "thread determinism violated"
    print("parity_whisper OK (toy 80/128-mel generation-metadata paths + thread determinism)")


if __name__ == "__main__":
    main()
