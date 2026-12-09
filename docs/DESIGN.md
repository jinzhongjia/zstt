# zstt design

Pure Zig (0.17.1), zero third-party inference dependencies. Core library does
not link libc (wasi excepted); the CLI and shared library link libc on
macOS/iOS and on glibc Linux when Vulkan is enabled, because loading
`libvulkan` needs the system dynamic loader. Weights are treated as untrusted input:
magic, header lengths, offsets, shapes, dtypes, and vocabularies are fully
validated at load; malformed files return errors, never panic.

## Loading

- Safetensors (single + sharded via `model.safetensors.index.json`), read
  zero-copy from mmap (POSIX) / `CreateFileMapping` (Windows) / caller buffer
  (WASM). F32/F16/BF16 tensors; non-float buffers are skipped after bounds checks.
- GGUF v2/v3 read/write (F32/F16/BF16/Q8_0/Q4_0/Q4_K). `zstt quantize` writes
  Q8_0 rows (`--f32` keeps everything F32), embedding tokenizer
  tokens/merges, the full model configuration and generation lists as
  `zstt.*` metadata so a single `.gguf` runs alone. Load/export covers
  Whisper, Cohere and Qwen3-ASR (zstt's own format; external GGUF
  tensor naming is not understood).
- `config.json` drives everything (family detection by `model_type`).
  No model token ids or vocabularies are hard-coded; special tokens are
  resolved by name at load.

Tensor views are `{bytes, dtype, shape[4], ndim}` into the mapping. Small
tensors (norms/biases) are materialized to f32 in an arena at load; large
matrices are read in their source dtype by the kernels.

## Frontend

- WAV decode (PCM 8/16/24/32, float32), downmix, linear resample to 16 kHz.
- Generic mixed-radix FFT (any size incl. 400) with precomputed twiddle table.
- Slaney log-mel, `log10(max(x,1e-10))`, dynamic range `max-8`, `(x+4)/4`.
  Whisper: 80/128 mel, reflect-start padding, pad/trim to 3000 frames
  (default, matches HF) or actual frames only (`--trim-padding`; faster but
  the decoder often repeats itself once the encoder output ends early).
  Audio longer than 30 s is split at low-energy points into <= 30 s chunks
  in both modes and decoded in parallel.
  Qwen3-ASR: 128 mel, reflect padding, drop last frame, no 3000 pad.
  Cohere: Kaldi-style — 0.97 preemphasis, symmetric Hann(400) in 512 FFT,
  `ln(mel+2^-24)`, per-bin mean/variance normalization over time.

## Kernels and dispatch

One `kernels.zig` compiled by `build.zig` as scalar and SIMD object files;
the module contains scalar and vector implementations. `dispatch` picks by
runtime CPU features (CPUID+XGETBV on x86_64, feature bitsets on aarch64,
simd128 compile-time on wasm), cached after first detection. When touching
that inline assembly, follow `docs/INLINE_ASM.md`. Parallel rows
are claimed from a shared atomic counter in blocks (the calling thread
participates, so hybrid CPUs self-balance): each output element is
computed by exactly one task with a fixed reduction order, so results are
thread-count invariant. F32/BF16 GEMMs use a 4x2 register-blocked kernel
with 8 accumulators; softmax/GELU/SiLU use a vector polynomial exp.

`matMulPar` (batched GEMM used by encoder projections and attention scores)
optionally offloads large f32 GEMMs to Vulkan (`-Denable-vulkan`, default
on): dynamically loaded `libvulkan`, best device wins (discrete >
integrated), host-visible buffers with per-size cache, CPU fallback on any
failure, `--no-gpu` disables. On Linux the offload is only compiled into
dynamically linked libc builds (`*-linux-gnu`); musl static and non-libc
builds are CPU-only, since Zig's built-in ELF loader cannot resolve
`libvulkan`'s libc imports. See `docs/BENCHMARKS.md`.

## Models

- **Whisper**: conv frontend, learned pos embedding (sinusoidal fallback),
  pre-LN encoder, KV-cached decoder with precomputed cross-KV, greedy with
  suppress-token and repetition handling, auto language detection.
- **Cohere v2**: Conv2D subsampling (SiLU, channel-major flatten), FastConformer
  encoder (Macaron FFN x0.5, QK-norm + NeoX RoPE, GLU depthwise conv with
  folded BatchNorm), GQA decoder with encoder bridge, `verbatim` prompt.
  Long audio is split at low-energy points near 35 s (processor-compatible).
- **Qwen3-ASR**: per-100-frame Conv2D chunks (480ch, GELU), per-chunk
  sinusoidal positions (sin first half, cos second half), 104-token window
  attention, `ln_post/proj1/proj2`, Qwen3 LLM with Q/K RMSNorm + NeoX RoPE,
  audio embeddings replace `<|audio_pad|>` positions, output split on
  `<asr_text>`.

## Memory

Weights are mmap views (zero copy). Activations live in a per-call arena;
KV caches are arena-allocated per transcription. The C ABI transfers text
ownership to the caller (`zstt_free_text`).

## Validation

- `zig build test`: unit tests (FFT vs naive DFT, mel, kernels scalar vs
  vector, loaders, malformed-input mutation) plus a toy-whisper end-to-end
  regression with thread-count determinism. Real weights are never committed.
- `tools/parity_*.py`: stdlib-only checks (mel, loader, toy whisper, config).
- Real-weight parity verified against transformers references for
  whisper-tiny, cohere-transcribe-2.0-nano, and Qwen3-ASR-0.6B.
