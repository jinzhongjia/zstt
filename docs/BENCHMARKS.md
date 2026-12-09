# Benchmark: zstt vs sherpa-onnx (whisper-tiny, fp32)

Machine: Apple M5 Pro, macOS. Threads: 4 (both). Median of 3 runs after warmup.
Audio: macOS `say` (Samantha en, Tingting zh), 16 kHz mono WAV.
zstt: `zig build -Doptimize=ReleaseFast`, model `openai/whisper-tiny` (151 MB safetensors), default trim mode (encodes actual frames only, same policy as sherpa).
sherpa-onnx: pip wheel + `sherpa-onnx-whisper-tiny` fp32 ONNX encoder/decoder, via Python (`tools/sherpa_whisper.py`); timing includes Python + sherpa import and session creation.
RSS from `/usr/bin/time -l`. zstt RSS includes mmap-resident weight pages.

| Audio | Engine | Time (s) | RTF | Peak RSS (MB) | Transcript |
|---|---|---|---|---|---|
| en 5.46 s | zstt | 0.12 | 0.02 | 188 | the quick brown fox jumps over the lazy dog, this is a test of offline speech recognition. |
| en 5.46 s | sherpa-onnx | 0.29 | 0.05 | 478 | The quick brown fox jumps over the lazy dog, this is a test of offline speech recognition. |
| zh 3.47 s | zstt | 0.09 | 0.03 | 182 | 你好,这是一个离现于英识别测试 |
| zh 3.47 s | sherpa-onnx | 0.27 | 0.08 | 454 | 你好,这是一个离现于英识别测识 |

Reproduce: `python tools/bench_vs_sherpa.py --zstt-model <dir> --sherpa-dir <dir> --audio <wav> --lang <code>`

## Reading

- Wall time and RSS: zstt is faster and lighter in this subprocess-to-subprocess setup. Sherpa's number includes CPython startup/import; a native sherpa binary would narrow the gap.
- Exact HF mode (`--full-padding`, always 3000 frames): zstt 0.58 s at 4 threads on the en sample. Sherpa has no full-padding mode.
- Decode step (trimmed): ~1.6 ms/token at 4 threads. Encoder dominates at full length; attention runs as batched GEMMs.

## Real-weight validation

- whisper-tiny: English transcript exact (auto and `--lang en`); encoder/decoder match independent NumPy references layer by layer. Frontend matches torchaudio slaney at 2.4e-05 max.
- cohere-transcribe-2.0-nano: English and Chinese transcripts exact; generated ids match transformers reference.
- Qwen3-ASR-0.6B: English and Chinese transcripts exact (auto and forced language).
