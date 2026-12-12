#!/usr/bin/env python3
"""GPU parity/engagement check for Metal graph paths.

For each model: run `zstt transcribe` with GPU (plus --debug to capture
graph fallback reasons) and with --no-gpu on the same audio, then compare
transcripts byte-for-byte and report wall times. A transcript match with
fallback lines means the CPU path produced both results (graph did not
engage); no fallback lines means the graph ran.

Usage:
  python3 tools/gpu_parity.py [--bin zig-out/bin/zstt] [--all] [model-dir ...]

Models default to the set under ~/.cache/zstt-models that have known-good
local weights; missing dirs are skipped. --all adds the larger models.
"""
import argparse
import os
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
MODELS = os.path.join(HOME, ".cache/zstt-models")
AUDIO_EN = os.path.join(MODELS, "test-audio/asr_en.wav")

# (dir name, lang, audio, only_with_all)
DEFAULT_SET = [
    ("openai-whisper-large-v3-turbo", "en", AUDIO_EN, False),
    ("cohere-transcribe-2.0-nano", "en", AUDIO_EN, False),
    ("nemotron-3.5-asr-streaming-0.6b", "en", AUDIO_EN, False),
    ("moonshine-streaming-tiny", "en", AUDIO_EN, False),
    ("qwen3-asr-0.6b", "en", AUDIO_EN, False),
    ("Fun-ASR-MLT-Nano-2512", "en", AUDIO_EN, False),
    ("parakeet-tdt-0.6b-v3", "en", AUDIO_EN, False),
    ("omniasr-ctc-300m-v2", "en", AUDIO_EN, False),
    ("cohere-transcribe-2.0", "en", AUDIO_EN, True),
    ("qwen3-asr-1.7b", "en", AUDIO_EN, True),
]


def run(binary, model_dir, audio, lang, gpu):
    cmd = [binary, "transcribe", "--model", model_dir, "--audio", audio,
           "--lang", lang, "--debug"]
    if not gpu:
        cmd.append("--no-gpu")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    dt = time.time() - t0
    text = p.stdout.strip()
    fallbacks = [ln for ln in p.stderr.splitlines() if "[gpu]" in ln]
    return text, dt, fallbacks, p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="zig-out/bin/zstt")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("models", nargs="*",
                    help="model dirs (default: standard set under ~/.cache/zstt-models)")
    args = ap.parse_args()

    if args.models:
        jobs = [(d, "en", AUDIO_EN) for d in args.models]
    else:
        jobs = [(os.path.join(MODELS, name), lang, audio)
                for name, lang, audio, only_all in DEFAULT_SET
                if not only_all or args.all]

    failures = 0
    for model_dir, lang, audio in jobs:
        name = os.path.basename(model_dir.rstrip("/"))
        if not os.path.isdir(model_dir):
            print(f"SKIP {name} (not found)")
            continue
        try:
            gpu_text, gpu_t, fallbacks, rc1 = run(args.bin, model_dir, audio, lang, True)
            cpu_text, cpu_t, _, rc2 = run(args.bin, model_dir, audio, lang, False)
        except subprocess.TimeoutExpired:
            print(f"FAIL {name} (timeout)")
            failures += 1
            continue
        match = gpu_text == cpu_text and rc1 == 0 and rc2 == 0
        status = "PASS" if match else "FAIL"
        if not match:
            failures += 1
        engaged = "graph-engaged" if not fallbacks else "fallback: " + "; ".join(fallbacks)
        print(f"{status} {name}: gpu={gpu_t:.2f}s cpu={cpu_t:.2f}s match={gpu_text == cpu_text} [{engaged}]")
        if not match:
            print(f"  gpu: {gpu_text[:160]!r}")
            print(f"  cpu: {cpu_text[:160]!r}")
    print(f"\n{'ALL PASS' if failures == 0 else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
