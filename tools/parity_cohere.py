#!/usr/bin/env python3
"""Cohere config/frontend check plus optional real-checkpoint transcript parity.

The default mode is stdlib-only and uses a synthetic full-size config. Real-model
mode expects the upstream checkpoint layout, including tests/samples.json:
  python3 tools/parity_cohere.py zig-out/bin/zstt --model /path/cohere-transcribe-2.0 --limit 4
"""
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave


def synthetic_check(exe):
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "model")
        os.makedirs(model_dir)
        config = {
            "model_type": "cohere_asr_v2",
            "encoder_config": {
                "hidden_size": 1280,
                "num_hidden_layers": 48,
                "num_attention_heads": 8,
                "intermediate_size": 3840,
                "rms_norm_eps": 2.44140625e-10,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                "conv_kernel_size": 9,
                "subsampling_conv_channels": 256,
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "num_mel_bins": 128,
            },
            "decoder_config": {
                "hidden_size": 1024,
                "num_hidden_layers": 8,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "intermediate_size": 3072,
                "max_position_embeddings": 4096,
                "vocab_size": 16384,
                "encoder_hidden_size": 1280,
            },
            "alignment_head_config": {
                "word_timestamp_layer": 8,
                "word_boundary_layer": 24,
                "hidden_size": 256,
                "kernel_size": 5,
                "word_boundary_dilations": [1, 2, 4, 8],
            },
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(config, f)
        proc = subprocess.run([exe, "inspect", "--model", model_dir], capture_output=True, text=True, timeout=60)
        print(proc.stdout)
        assert proc.returncode == 0 and "family: cohere_asr_v2" in proc.stdout, proc.stdout + proc.stderr
        assert "d_model=1280 enc=48 dec=8" in proc.stdout, proc.stdout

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
    print("parity_cohere synthetic OK (full-size config/frontend)")


def real_check(exe, model, samples_path, limit, auto, threads):
    with open(samples_path) as f:
        manifest = json.load(f)
    root = os.path.dirname(os.path.abspath(samples_path))
    rows = manifest["samples"][:limit if limit > 0 else None]
    exact = 0
    failures = []
    for idx, sample in enumerate(rows, 1):
        audio = os.path.join(root, sample["audio"])
        lang = "auto" if auto else sample["language"]
        cmd = [exe, "transcribe", "--model", model, "--audio", audio, "--lang", lang,
               "--threads", str(threads), "--no-gpu"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        got = proc.stdout.strip()
        want = sample["outputs"]["verbatim"]["transcript"].strip()
        ok = proc.returncode == 0 and got == want
        exact += bool(ok)
        status = "OK" if ok else "DIFF"
        print(f"[{idx}/{len(rows)}] {status} {sample['sample_id']} lang={sample['language']} mode={lang}")
        if not ok:
            failures.append((sample["sample_id"], want, got, proc.stderr.strip()))
            print(f"  want: {want}\n  got:  {got}")
    print(f"parity_cohere real: {exact}/{len(rows)} exact verbatim transcripts (auto={auto})")
    if failures:
        raise SystemExit(1)


def main():
    args = sys.argv[1:]
    exe = args.pop(0) if args and not args[0].startswith("--") else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")

    def opt(name, default=None):
        if name not in args:
            return default
        i = args.index(name)
        if i + 1 >= len(args):
            raise SystemExit(f"missing value for {name}")
        return args[i + 1]

    model = opt("--model")
    samples = opt("--samples")
    limit = int(opt("--limit", "0"))
    threads = int(opt("--threads", "4"))
    auto = "--auto" in args
    synthetic_check(exe)
    if model:
        if not samples:
            samples = os.path.join(model, "tests", "samples.json")
        real_check(exe, model, samples, limit, auto, threads)


if __name__ == "__main__":
    main()
