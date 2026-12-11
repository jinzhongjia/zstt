#!/usr/bin/env python3
"""Opt-in OmniASR CTC transcript parity check.

Uses a local HF-format OmniASR CTC directory and a local zstt binary. No model
or audio fixture is downloaded or committed by this script.
"""

import argparse
import math
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF-format OmniASR CTC directory")
    ap.add_argument("--audio", required=True, help="input WAV")
    ap.add_argument("--zstt", default="./zig-out/bin/zstt")
    ap.add_argument("--threads", default="8")
    args = ap.parse_args()

    try:
        import soundfile as sf
        import torch
        from scipy.signal import resample_poly
        from transformers import AutoProcessor, OmniASRForCTC
    except ImportError as e:
        print(f"missing parity dependency: {e}", file=sys.stderr)
        print("example: uv run --with torch --with transformers --with soundfile --with scipy python tools/parity_omniasr.py ...", file=sys.stderr)
        return 2

    samples, rate = sf.read(args.audio, dtype="float32")
    if samples.ndim != 1:
        samples = samples.mean(axis=1).astype("float32")
    if rate != 16000:
        gcd = math.gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // gcd, rate // gcd).astype("float32")

    processor = AutoProcessor.from_pretrained(args.model)
    model = OmniASRForCTC.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    inputs = processor(samples, sampling_rate=16000, return_tensors="pt", padding=False)
    with torch.inference_mode():
        ids = model.generate(**inputs)
    reference = processor.batch_decode(ids, skip_special_tokens=True)[0]

    proc = subprocess.run(
        [args.zstt, "transcribe", "--model", args.model, "--audio", args.audio, "--threads", args.threads],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    got = proc.stdout.rstrip("\n")
    print("reference:", reference)
    print("zstt:     ", got)
    if got != reference:
        print("parity: FAIL", file=sys.stderr)
        return 1
    print("parity: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
