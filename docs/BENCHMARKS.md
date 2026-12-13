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

## CPU kernel microbenchmark

`zig build bench -Doptimize=ReleaseFast -- <threads>` times the core GEMM/GEMV
kernels on synthetic weights (`tools/bench_kernels.zig`). Machine: 4-vCPU
Xeon (Sapphire Rapids) VM, Linux; best of 15 (GEMM) / 301 (GEMV) runs. The VM
is shared, so treat differences under ~20% as noise.

Runtime kernel dispatch, `-Dtarget=x86_64-linux-gnu -Dcpu=baseline`, 4 threads:

| Kernel | Before (scalar only) | After (picks `x86_64_v4`) | `-Dcpu=native` |
|---|---|---|---|
| GEMM f32 1500x384x1536 | 133 ms | ~13-16 ms | 18 ms |
| GEMM bf16 200x1024x3072 | 97.7 ms | ~12 ms | 15.1 ms |
| GEMM q8_0 200x1024x3072 | 128 ms | ~7 ms | 7.2 ms |
| GEMM q4_0 200x1024x3072 | 157 ms | ~6.4 ms | 6.2 ms |

Q4_0 GEMV 1x1024x4096 with the int8 path (`ZSTT_INT8=1`, default) vs the f32
path (`ZSTT_INT8=0`), three runs each: 0.28-0.38 ms vs 0.37-0.49 ms on 1
thread, 0.08-0.17 ms vs 0.23-0.25 ms on 4.

## GPU offload (optional Metal/Vulkan backends)

Standalone spike (`tools/gpu_spike`, tiled SGEMM via dynamically loaded libvulkan, Apple M5 Pro through MoltenVK): 1500x384x384 in 1.86 ms (238 GFLOPS), max err 9e-8 vs CPU reference.

Integrated as an optional dispatch path (large GEMMs only, CPU fallback, `--no-gpu` to disable):

| Workload | zstt CPU | zstt GPU |
|---|---|---|
| en 5.46 s trimmed | 0.13 s | 0.14 s (init overhead dominates) |
| en 5.46 s full-padding | 0.61 s | 0.35 s |
| 30 s sine, full length | 0.55 s | 0.27 s |

GPU only wins when GEMM work is large enough to amortize device init, buffer uploads, and weight transposes. Windows/Linux use the Vulkan code path (dynamic loader; discrete GPU preferred over integrated); Windows GPU execution is compile-verified only, not yet run on Windows hardware. On macOS, dispatch prefers the pure-Zig native Metal backend when available and falls back to Vulkan/MoltenVK or CPU. Beyond the operation-level f32/BF16 GEMM and BF16 GEMV coverage shared with Vulkan, Metal also has the whole-graph transformer paths described below; measurements in the older tables below are Vulkan/MoltenVK measurements unless explicitly labeled otherwise.

Initial native Metal comparison on Apple M5 Pro (`ReleaseFast`, 4 threads, warm persistent processes, median inference time, JFK sample; model load and shader compilation excluded):

| Model / weights | CPU `--no-gpu` | Vulkan/MoltenVK | native Metal |
|---|---:|---:|---:|
| Whisper tiny HF/f32 | 196.7 ms | 237.1 ms | 101.6 ms |
| Cohere Transcribe 2.0 nano HF/BF16 | 1278.8 ms | 1108.2 ms | 1047.8 ms |
| Qwen3-ASR-0.6B HF/BF16 | 5083.7 ms | 4401.9 ms | 4461.8 ms |

All families now have graph-level Metal paths for their transformer stacks in f32, BF16 and F16 weights (Whisper encoder/decoder steps; Moonshine encoder/decoder steps including the streaming encoder frontend; Qwen3-ASR audio encoder, LLM prefill and decode steps; Cohere encoder/decoder steps; Nemotron FastConformer encoder plus RNNT LSTM/joint steps; Parakeet encoder and TDT steps; OmniASR encoder; Zipformer encoder stacks), with query-block tiled attention so long encodings stay in-graph. Quantized Q8_0/Q4_0/Q4_K weights accelerate at op level via dequantize-on-the-fly GEMM/GEMV kernels. The remaining gap to native ggml/Metal implementations is dominated by host-side frontend/control flow, synchronous boundaries outside those graphs, and the Zipformer subsampling/output assembly stages.

Qwen3-ASR full-graph validation on `asr_en.wav` (same `ReleaseFast`, 4-thread host, exact Metal/CPU transcript match): a cold CLI transcription measured approximately 1.62 s with Metal versus 9.92 s with `--no-gpu`; five repeated transcriptions in one persistent `serve` process measured 4.24 s total with Metal versus 45.43 s total on CPU. These are end-to-end process measurements rather than the isolated warm medians in the table above, but they show the impact of covering the Conv2D frontend, audio encoder, LLM prefill and decoder steps.

Fun-ASR-MLT validation on `asr_en.wav` exercises the new SenseVoice SAN-M/FSMN encoder graph as well as the Qwen decoder graphs. Five repeated transcriptions in one persistent `serve` process measured 4.46 s total with Metal versus 16.30 s with `--no-gpu`, with exact transcript equality. A cold single CLI transcription measured about 1.18 s with Metal versus about 3.20 s on CPU in the same environment.

Cohere Transcribe 2.0 nano graph validation (BF16 HF weights, `asr_en.wav`, exact Metal/CPU transcript match): a cold CLI transcription measured 0.88 s wall with Metal versus 1.62 s with `--no-gpu`.

Nemotron 3.5 ASR streaming-0.6b encoder-graph validation (`asr_en.wav` and `asr_zh.wav`, exact transcript match in both): three repeated transcriptions in one persistent `serve` process measured 2.89 s total with Metal versus 4.03 s with `--no-gpu` on the stock f32 HF weights, and 2.35 s versus 6.16 s on a BF16 zpack conversion of the same weights.

Graph dtype coverage (all exact Metal/CPU transcript matches, `--debug` shows no graph fallbacks): Whisper large-v3-turbo now runs its graphs on its stock F16 weights (cold CLI 2.66 s wall vs 6.67 s when the graphs were bypassed at the dtype check), and every graph family also accepts f32 and F16/BF16 zpack conversions of the same weights. Moonshine streaming's encoder (embedder frontend + sliding-window attention) runs as a graph too; its cold CLI time on `asr_en.wav` is ~0.47 s. Quantized weights use dequantize-on-the-fly Metal GEMM/GEMV kernels at op level: Whisper Q8_0 GGUF measured 3.19 s wall vs 4.17 s CPU on `asr_en.wav` with an identical transcript. Use `tools/gpu_parity.py` to re-check parity and graph engagement per model.

## Cohere / Qwen timings (en sample, 4 threads, wall time)

| Model | CPU (`--no-gpu`) | GPU auto |
|---|---|---|
| cohere-transcribe-2.0-nano | 0.94 s | 1.28 s |
| cohere-transcribe-2.0 (native BF16 safetensors, 10.02 s en clip) | 3.94 s | — |
| cohere-transcribe-2.0 (zstt Q8 GGUF, 10.02 s en clip) | 4.48 s | — |
| Qwen3-ASR-0.6B | 3.28 s | 2.84 s |

On the 10.02 s full-Cohere clip, `/usr/bin/time` reported 4.36 GiB maximum
RSS for native BF16 (dominated by demand-mapped weight pages) and 129 MiB
peak anonymous memory; the 2.8 GiB Q8 GGUF run reported 3.06 GiB maximum RSS
and 100 MiB peak anonymous memory. zstt GGUF export currently emits F32 or
Q8_0, not Q4.

BF16/F16 weights are packed into blocked f32 panels per GEMM call
(dispatch `packWeight`), eliminating repeated bf16->f32 conversion in the
inner loop: Cohere 1.64s -> 0.94s, Qwen 6.07s -> 3.28s on CPU (4 threads).
F32 weights are not packed (no measured gain). Packed buffers are freed
after each call; persistent caching was not needed to win.

Encoder projections are batched GEMMs in both models. BF16 GEMM/GEMV GPU
kernels exist (weights uploaded once, cached by host pointer) and engage
above size thresholds; on this MoltenVK setup the win is within noise for
Qwen/Cohere short clips (device-init overhead), while whisper full-padding
and long audio win ~2x (table above). Native Windows/Linux Vulkan drivers
have lower init/dispatch overhead than MoltenVK.

Decoder GEMVs can be batched into one submission (QKV, gate/up); on
MoltenVK the per-dispatch translation overhead still offsets small GEMVs,
so thresholds keep them on CPU except lm_head-class sizes. An FP16 GEMM
variant was measured and rejected: 171 vs 238 GFLOPS (fp32) at
1500x384x384 on this GPU, with max abs error 0.46 vs fp32 reference.

## Linux local measurements (Intel Core Ultra 7 255H, Mesa Vulkan iGPU)

Whisper-tiny, 10.02 s English clip, median of 3 runs, `ReleaseFast`.
"Before" is commit 403ac81; "After" adds the register-blocked F32/BF16
GEMM, vectorized softmax/GELU/SiLU, dynamic thread-pool grabbing, and
host-cached Vulkan readback buffers.

| Mode | Before | After |
|---|---|---|
| Full 30 s padding, CPU 1 thread | 3.24 s | 1.07 s |
| Full 30 s padding, CPU 6 threads | 1.17 s | 0.54 s |
| Full 30 s padding, CPU default threads (16) | 1.85 s | 0.69 s |
| Full 30 s padding, GPU auto, 1 thread | 2.86 s | 0.95 s |
| 65 s long audio, CPU 6 threads | 2.88 s | 1.34 s |
| 65 s long audio, GPU auto, 6 threads | 8.13 s | 2.04 s |

Notes:

- Default thread count is the logical CPU count, except on hybrid
  Linux CPUs where cpufreq groups reveal a performance-core minority
  (this machine: 6 P-cores), which is then the default. Explicit
  `--threads` always wins.
- The optimized full-padding default (0.69 s at default threads) now
  beats the pre-optimization trim mode (0.93 s), so the default stays
  exact HF padding. Trim-plus-silence experiments matched the
  full-padding output on only 4/28 FLEURS clips even with +12 s appended.
- On this integrated GPU the Vulkan GEMM shader (~83 GFLOPS in the spike
  benchmark; ~113 GFLOPS for the adopted 2-row K-tile-32 variant) is
  slower than the multithreaded CPU kernels; GPU auto still beats
  single-thread CPU. GPU readback now uses HOST_CACHED buffers (the
  previous coherent buffers read back at ~220 MB/s on Mesa/Intel and
  cost 1.46 s per long encode).
- Cohere-transcribe-2.0-nano, same clip, 6 threads: CPU 1.78 s, GPU
  auto 2.48 s. Qwen3-ASR-0.6B: CPU 6.0 s, GPU 7.4 s after batching the
  LLM prefill into per-layer GEMMs (was 16.2 s / 17.2 s when prefill
  stepped one position at a time and streamed all weights per token).
- Outputs on all 28 FLEURS clips are byte-identical before/after for
  Whisper and Cohere (CPU and GPU).
- F32/BF16 GEMM, BF16 GEMV, and batched BF16 GEMV correctness against
  CPU references is covered by dedicated tests in
  `src/platform/vulkan.zig`, run by `zig build test` in a libc-linked
  test module; they skip when no Vulkan ICD is present.

## A/B: Linux-side optimization series vs 310fb8d (this machine, 4 threads, best of 2)

| Workload | 310fb8d | HEAD | Delta |
|---|---|---|---|
| whisper en, `--full-padding` | 0.29 s | 0.21 s | 1.4x |
| whisper en, default | 0.14 s (trim) | 0.22 s (full-pad default) | semantic change, still < sherpa 0.29 s |
| cohere en | 1.27 s | 0.71 s | 1.8x |
| qwen en | 5.56 s | 2.70 s | 2.1x |

Changes: dynamic-block thread pool, register-blocked CPU GEMM (f32/bf16),
vectorized attention/transcendentals, batched Qwen prefill, 2-row GPU GEMM
shader (K-tile 32), whisper default back to exact 3000-frame padding with
chunked long audio in both modes. No regressions under equal settings;
tokenizer load measured at ~18 ms (not a bottleneck).

## Real-weight validation

- whisper-tiny: English transcript exact (auto and `--lang en`); encoder/decoder match independent NumPy references layer by layer. Frontend matches torchaudio slaney at 2.4e-05 max.
- cohere-transcribe-2.0-nano: English and Chinese transcripts exact; generated ids match transformers reference.
- cohere-transcribe-2.0 full: upstream's 28-sample/14-language verbatim suite matched transformers exactly for 27/28 clips with explicit language prompts and 26/28 with `--lang auto`. The explicit-language exception is upstream's known ambiguous English citation clip: zstt emits the same `Eroctive 2002.` transcript as the upstream NeMo reference rather than transformers' `(RockTiv, 2002)`. Auto-mode differences were punctuation/tokenization-only on one Arabic clip and one Japanese clip. Native BF16 and zstt Q8 GGUF both reproduced the 10.02 s English transcript exactly; `--mode clean` was smoke-validated against upstream's clean transcript on that clip.
- Qwen3-ASR-0.6B: English and Chinese transcripts exact (auto and forced language).

## Model matrix: Moonshine / Zipformer / X-ASR (Apple M5 Pro, macOS, 4 threads)

ReleaseFast, median of 5 runs on an otherwise idle machine (one warmup run
discarded), CLI end-to-end for zstt (process start, model load and tokenizer
included). RTF = wall time / audio duration, lower is better.
Chinese audio `zh_test.wav` (4.05 s), English `test.wav` (2.67 s).
Chart: [`docs/perf.svg`](perf.svg). Numbers are after the full optimization
pass (GEMM fma/tile; ONNX load-time weight packing + graph pre-binding;
register-blocked attention; Zipformer subsample convs routed to GEMM;
sparse/packed mel frontend; q8 panel dequantization; Moonshine per-head KV
packing + parallel decoder GEMVs; persistent thread pool with spawn fallback
for reentrant calls).

| Model / format | Audio | Time (s) | RTF |
|---|---|---|---|
| Moonshine Tiny (`.pt`) | en 2.67 s | 0.057 | 0.021 |
| Moonshine Base (`.pt`) | en 2.67 s | 0.090 | 0.034 |
| Zipformer CTC small zh (`.pt`) | zh 4.05 s | 0.060 | 0.015 |
| Zipformer CTC small zh (q8 GGUF) | zh 4.05 s | 0.058 | 0.014 |
| Zipformer CTC small zh (ONNX) | zh 4.05 s | 0.169 | 0.042 |
| X-ASR transducer (`.pt`) | zh 4.05 s | 0.111 | 0.028 |
| X-ASR transducer (q8 GGUF, 352 MB) | zh 4.05 s | 0.107 | 0.026 |
| X-ASR transducer (ONNX) | zh 4.05 s | 0.517 | 0.128 |

sherpa-onnx reference on the same ONNX files and audio (Python API,
recognizer creation + decode, 4 threads, same machine):

| Model | Create (s) | Decode (s) | Total (s) | RTF |
|---|---|---|---|---|
| Zipformer CTC small zh ONNX | 0.174 | 0.042 | 0.216 | 0.053 |
| X-ASR transducer ONNX | 0.411 | 0.284 | 0.695 | 0.172 |

Reading:

- zstt now beats sherpa-onnx's end-to-end total on every row measured here,
  including on the same ONNX files: Zipformer CTC `.pt` 0.060 s vs 0.216 s
  (~3.6x), X-ASR `.pt` 0.111 s vs 0.695 s (~6.3x), CTC ONNX 0.169 s vs
  0.216 s (~1.3x), X-ASR ONNX 0.517 s vs 0.695 s (~1.3x).
- q8 GGUF is now at speed parity with `.pt` (0.058 s vs 0.060 s; 0.107 s vs
  0.111 s) at roughly one third of the file size: weight panels are
  dequantized once per GEMM instead of once per activation row (before this
  the q8 paths were 3-5x slower than `.pt`).
- The built-in ONNX interpreter packs constant weights into cache-blocked
  panels once at load (extra RAM roughly the model size: +84 MiB for the
  CTC encoder, +570 MiB for X-ASR, originals retained) and pre-binds graph
  tensor names to slots, which took it from 14x/23x behind sherpa-onnx to
  ahead on end-to-end totals. Decode-only, sherpa-onnx's MLAS kernels still
  lead on the CTC encoder (0.042 s vs ~0.12 s of compute here) and are close
  on X-ASR (0.284 s vs ~0.33 s). The interpreter's value remains running
  ONNX-only checkpoints with no ONNX dependency.
- sherpa-onnx numbers include CPython API overhead; a native sherpa binary
  would be faster still.

## Fun-ASR-Nano-2512 (Apple M5 Pro, macOS, 4 threads)

ReleaseFast, warm median of 5, CLI end-to-end. Audio: `zh_test.wav` (4.05 s)
unless noted. Transcripts byte-identical to the sherpa-onnx reference on all
four validation clips (zh/en examples + zh_test + test), q8 GGUF included.

| Source | Time (s) | RTF | Max RSS |
|---|---|---|---|
| zstt `.pt` dir (1.97 GB) | 0.626 | 0.155 | 1.78 GB |
| zstt q8 GGUF (851 MiB) | 0.593 | 0.147 | 0.98 GB |
| sherpa-onnx create+decode | 1.768 (1.462 + 0.306) | 0.437 | — |

Reading: zstt is ~3x faster end-to-end than sherpa-onnx on this model,
mostly because sherpa's session creation costs 1.46 s while our mmap load
is ~50 ms. Decode-only, sherpa's MLAS kernels still lead (~0.31 s vs ~0.54 s
of compute here). The q8 GGUF halves RSS and slightly beats the `.pt` load
on wall time (quarter weight traffic in the logits GEMV); its lm_head is
deduplicated against the tied embedding at export.
