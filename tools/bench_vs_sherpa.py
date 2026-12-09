#!/usr/bin/env python3
"""Same-machine benchmark: zstt vs sherpa-onnx, whisper-tiny fp32, 4 threads.

Usage:
  /tmp/zstt_venv/bin/python tools/bench_vs_sherpa.py \
      --zstt zig-out/bin/zstt --zstt-model /tmp/zstt_models/whisper-tiny \
      --sherpa-dir /tmp/zstt_models/sherpa-tiny/sherpa-onnx-whisper-tiny \
      --audio /tmp/zstt_say.wav --lang en
"""
import argparse
import re
import statistics
import subprocess
import sys
import time
import wave


def run_timed(cmd):
    t0 = time.time()
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, timeout=1200)
    dt = time.time() - t0
    m = re.search(r"(\d+)\s+maximum resident set size", p.stderr or "")
    rss_mb = int(m.group(1)) / 1e6 if m else -1
    return dt, rss_mb, (p.stdout or "").strip(), p.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zstt", default="zig-out/bin/zstt")
    ap.add_argument("--zstt-model", required=True)
    ap.add_argument("--sherpa-dir", required=True)
    ap.add_argument("--sherpa-python", default=sys.executable)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    w = wave.open(args.audio)
    dur = w.getnframes() / w.getframerate()

    ours = [args.zstt, "transcribe", "--model", args.zstt_model, "--audio", args.audio,
            "--lang", args.lang, "--threads", str(args.threads), "--max-tokens", "256"]
    sherpa = [args.sherpa_python, "tools/sherpa_whisper.py", "--model-dir", args.sherpa_dir,
              "--audio", args.audio, "--lang", args.lang, "--threads", str(args.threads)]

    results = {}
    for name, cmd in [("zstt", ours), ("sherpa-onnx", sherpa)]:
        run_timed(cmd)  # warmup
        times, rss, text = [], [], ""
        for _ in range(args.reps):
            dt, r, text, rc = run_timed(cmd)
            assert rc == 0, (name, rc)
            times.append(dt)
            rss.append(r)
        results[name] = (statistics.median(times), statistics.median(rss), text)
        print(f"{name}: {results[name][0]:.2f}s rss={results[name][1]:.0f}MB text={text!r}")

    print(f"\naudio={dur:.2f}s threads={args.threads}")
    for name, (dt, rss, _) in results.items():
        print(f"{name:12s} time={dt:6.2f}s  RTF={dt/dur:5.2f}  peakRSS={rss:5.0f} MB")


if __name__ == "__main__":
    main()
