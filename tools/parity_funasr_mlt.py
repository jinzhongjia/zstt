#!/usr/bin/env python3
"""Fun-ASR-MLT-Nano-2512 native-directory and transcript parity check.

Stdlib-only. Without a real model directory this checks YAML family detection.
With the upstream model directory (model.pt, config.yaml, Qwen3-0.6B/ and
example/*.mp3) it transcribes the five published examples and compares the
exact greedy FunASR reference transcripts. Pass --gguf to additionally export
a temporary Q8_0 GGUF and validate the same transcripts through it.
"""
import os
import shutil
import subprocess
import sys
import tempfile

EXPECTED = {
    "zh": "開放時間早上九點至下午五點。",
    "en": "The tribal chieftain called for the boy, and presented him with fifty pieces of gold.",
    "ja": "うちの中学は弁当制で、持って行けない場合は、五十円の学校販売のパンを買う。",
    "ko": "조금만 생각을 하면서 살면 훨씬 편할 거야.",
    "yue": "呢幾個字都表逹唔到我想講嘅意思",
}


def run(cmd, timeout=180):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def transcribe(exe, model, wav, lang):
    proc = run([exe, "transcribe", "--model", model, "--audio", wav,
                "--lang", lang, "--threads", "4"], timeout=180)
    if proc.returncode != 0:
        raise AssertionError(f"transcribe failed for {wav}: {proc.stderr}")
    return proc.stdout.strip()


def main():
    args = [a for a in sys.argv[1:] if a != "--gguf"]
    want_gguf = "--gguf" in sys.argv[1:]
    exe = args[0] if args else ("zig-out/bin/zstt.exe" if os.name == "nt" else "zig-out/bin/zstt")
    model_dir = args[1] if len(args) > 1 else os.environ.get("ZSTT_FUNASR_MLT_MODEL_DIR")
    if not os.path.exists(exe):
        raise SystemExit(f"zstt binary not found: {exe} (run zig build first)")

    with tempfile.TemporaryDirectory() as td:
        if not model_dir or not os.path.exists(os.path.join(model_dir, "model.pt")):
            synthetic = os.path.join(td, "synthetic")
            os.makedirs(synthetic)
            with open(os.path.join(synthetic, "config.yaml"), "w") as f:
                f.write("model: FunASRNano\nfrontend_conf:\n  fs: 16000\n  n_mels: 80\n  frame_length: 25\n  frame_shift: 10\n  lfr_m: 7\n  lfr_n: 6\n")
            proc = run([exe, "inspect", "--model", synthetic])
            print(proc.stdout)
            assert proc.returncode == 0 and "family: fun_asr_nano" in proc.stdout, proc.stdout + proc.stderr
            print("parity_funasr_mlt OK (config detection only; real weights absent)")
            return

        proc = run([exe, "inspect", "--model", model_dir])
        print(proc.stdout)
        assert proc.returncode == 0 and "family: fun_asr_nano" in proc.stdout, proc.stdout + proc.stderr

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise SystemExit("ffmpeg is required to decode upstream example/*.mp3 files")
        wavs = {}
        for lang in EXPECTED:
            mp3 = os.path.join(model_dir, "example", f"{lang}.mp3")
            if not os.path.exists(mp3):
                raise SystemExit(f"missing upstream example audio: {mp3}")
            wav = os.path.join(td, f"{lang}.wav")
            subprocess.run([ffmpeg, "-y", "-nostdin", "-loglevel", "error", "-i", mp3,
                            "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", wav],
                           check=True, timeout=60)
            wavs[lang] = wav

        for lang, expected in EXPECTED.items():
            got = transcribe(exe, model_dir, wavs[lang], lang)
            print(f"native {lang}: {got}")
            assert got == expected, (lang, got, expected)

        if want_gguf:
            gguf = os.path.join(td, "funasr-mlt-q8.gguf")
            proc = run([exe, "quantize", "--model", model_dir, "--out", gguf], timeout=300)
            if proc.returncode != 0:
                raise AssertionError(f"quantize failed: {proc.stderr}")
            for lang, expected in EXPECTED.items():
                got = transcribe(exe, gguf, wavs[lang], lang)
                print(f"gguf {lang}: {got}")
                assert got == expected, (lang, got, expected)

        print("parity_funasr_mlt OK" + (" (native + q8 GGUF)" if want_gguf else " (native)"))


if __name__ == "__main__":
    main()
