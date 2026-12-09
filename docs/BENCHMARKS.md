# Benchmark: zstt vs sherpa-onnx (whisper-tiny, fp32)

Machine: Apple M5 Pro, macOS. Threads: 4 (both). Median of 3 runs after warmup.
Audio: macOS `say` (Samantha en, Tingting zh), 16 kHz mono WAV.
zstt: `zig build -Doptimize=ReleaseFast`, model `openai/whisper-tiny` (151 MB safetensors).
sherpa-onnx: pip wheel + `sherpa-onnx-whisper-tiny` fp32 ONNX encoder/decoder, via Python (`tools/sherpa_whisper.py`).
RSS from `/usr/bin/time -l` (includes Python+ONNX Runtime for sherpa; zstt RSS includes mmap-resident weight pages).

| Audio | Engine | Time (s) | RTF | Peak RSS (MB) | Transcript |
|---|---|---|---|---|---|
| en 5.46 s | zstt | 4.48 | 0.82 | 228 | the quick brown fox jumps over the lazy dog, this is a test of offline speech recognition. |
| en 5.46 s | sherpa-onnx | 0.29 | 0.05 | 478 | The quick brown fox jumps over the lazy dog, this is a test of offline speech recognition. |
| zh 3.47 s | zstt | 4.48 | 1.29 | 228 | 你好,这是一个离现于英识别测试 |
| zh 3.47 s | sherpa-onnx | 0.27 | 0.08 | 455 | 你好,这是一个离现于英识别测识 |

Reproduce: `python tools/bench_vs_sherpa.py --zstt-model <dir> --sherpa-dir <dir> --audio <wav> --lang <code>`

## Reading

- Speed: sherpa-onnx is ~15x faster. Its ONNX Runtime GEMM/attention kernels are far more optimized than zstt's current Zig kernels (per-token projections + scalar attention loops). Closing this gap needs blocked GEMM and head-major attention layouts.
- Memory: zstt peak RSS is about half (single static binary, mmap weights, arena workspace; sherpa number includes CPython).
- zstt time is constant vs audio length here because Whisper always encodes 3000 frames.

## Real-weight validation (same date)

- whisper-tiny: English transcript exact (auto and `--lang en`); encoder/decoder match independent NumPy references layer by layer.
- cohere-transcribe-2.0-nano: English and Chinese transcripts exact; generated token ids match transformers reference.
- Qwen3-ASR-0.6B: English and Chinese transcripts exact (auto and forced language).
