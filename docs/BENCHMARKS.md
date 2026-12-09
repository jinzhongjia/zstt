# Benchmark: zstt vs sherpa-onnx (whisper-tiny, fp32)

Machine: Apple M5 Pro, macOS. Threads: 4 (both). Median of 3 runs after warmup.
Audio: macOS `say` (Samantha en, Tingting zh), 16 kHz mono WAV.
zstt: `zig build -Doptimize=ReleaseFast`, model `openai/whisper-tiny` (151 MB safetensors), `--trim-padding` mode (encodes actual frames only, same policy as sherpa; the default is now full 30 s padding).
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
- Exact HF mode (default, always 3000 frames): zstt CPU 0.61 s, zstt GPU 0.35 s at 4 threads on the en sample. Sherpa has no full-padding mode.
- Decode step (trimmed): ~1.6 ms/token at 4 threads. Encoder dominates at full length; attention runs as batched GEMMs.

## GPU offload (optional Vulkan backend)

Standalone spike (`tools/gpu_spike`, tiled SGEMM via dynamically loaded libvulkan, Apple M5 Pro through MoltenVK): 1500x384x384 in 1.86 ms (238 GFLOPS), max err 9e-8 vs CPU reference.

Integrated as an optional dispatch path (large GEMMs only, CPU fallback, `--no-gpu` to disable):

| Workload | zstt CPU | zstt GPU |
|---|---|---|
| en 5.46 s trimmed | 0.13 s | 0.14 s (init overhead dominates) |
| en 5.46 s full-padding | 0.61 s | 0.35 s |
| 30 s sine, full length | 0.55 s | 0.27 s |

GPU only wins when GEMM work is large enough to amortize device init, buffer uploads, and weight transposes. Windows/Linux use the same code path (dynamic loader; discrete GPU preferred over integrated); Windows GPU execution is compile-verified only, not yet run on Windows hardware.

## Cohere / Qwen timings (en sample, 4 threads, wall time)

| Model | CPU (`--no-gpu`) | GPU auto |
|---|---|---|
| cohere-transcribe-2.0-nano | 1.24 s | 1.28 s |
| Qwen3-ASR-0.6B | 5.71 s | 5.90 s |

Encoder projections are batched GEMMs in both models. BF16 GEMM/GEMV GPU
kernels exist (weights uploaded once, cached by host pointer) and engage
above size thresholds; on this MoltenVK setup the win is within noise for
Qwen/Cohere short clips (device-init overhead), while whisper full-padding
and long audio win ~2x (table above). Native Windows/Linux Vulkan drivers
have lower init/dispatch overhead than MoltenVK.

## Real-weight validation

- whisper-tiny: English transcript exact (auto and `--lang en`); encoder/decoder match independent NumPy references layer by layer. Frontend matches torchaudio slaney at 2.4e-05 max.
- cohere-transcribe-2.0-nano: English and Chinese transcripts exact; generated ids match transformers reference.
- Qwen3-ASR-0.6B: English and Chinese transcripts exact (auto and forced language).
