#!/usr/bin/env python3
"""Transcribe one wav with sherpa-onnx whisper (fp32 onnx). Used by bench_vs_sherpa.py."""
import argparse
import wave

import numpy as np
import sherpa_onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    d = args.model_dir
    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=f"{d}/tiny-encoder.onnx",
        decoder=f"{d}/tiny-decoder.onnx",
        tokens=f"{d}/tiny-tokens.txt",
        language=args.lang,
        task="transcribe",
        num_threads=args.threads,
        debug=False,
    )
    w = wave.open(args.audio)
    samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    stream = recognizer.create_stream()
    stream.accept_waveform(w.getframerate(), samples)
    recognizer.decode_stream(stream)
    print(stream.result.text)


if __name__ == "__main__":
    main()
