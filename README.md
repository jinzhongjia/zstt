# zstt

**zstt** is a pure-Zig, offline speech-to-text engine with no third-party inference engine dependencies. It loads model weights directly, runs optimized CPU kernels with optional Vulkan acceleration, and provides both a CLI and a small C ABI for embedding.

## Highlights

- **Self-contained inference:** no PyTorch, ONNX Runtime, or Python required at runtime.
- **Fast:** zero-copy weight mapping where supported, SIMD CPU kernels, multithreading, and optional Vulkan GEMM offload.
- **Portable:** cross-compiles to Windows, macOS, Linux (including static musl), and WebAssembly.
- **Embeddable:** C ABI with examples for C, Python, Go, and Rust.

## Supported models

- **Whisper** — validated with `whisper-tiny`; multilingual transcription with automatic language detection.
- **Cohere Transcribe 2.0** — validated with `cohere-transcribe-2.0-nano`.
- **Qwen3-ASR** — validated with `Qwen3-ASR-0.6B`.
- **Nemotron 3.5 ASR** — validated with `nemotron-3.5-asr-streaming-0.6b`; streaming FastConformer-RNNT architecture with language prompting.
- **SenseVoiceSmall** — SAN-M encoder + CTC; validated on English, Chinese, Japanese, Korean, and Cantonese.
- **Fun-ASR-Nano-2512** — SenseVoice encoder/adaptor + Qwen3-0.6B decoder; hotwords can be used as prompt context.
- **Moonshine** — validated with tiny and base checkpoints; raw-waveform convolutional frontend.
- **Moonshine Streaming (v2)** — validated with `moonshine-streaming-tiny`; 50 Hz time-domain frontend, sliding-window ergodic encoder, and an incremental C streaming API.
- **Zipformer / X-ASR** — icefall/k2 Zipformer2 CTC and RNNT transducer checkpoints, including X-ASR ONNX deployment graphs; decode-time hotword boosting. Use the token table that matches each checkpoint.

Real-weight validation compares transcripts (and, where available, intermediate tensors) against transformers, FunASR-family, or sherpa-onnx references. See [docs/DESIGN.md](docs/DESIGN.md) for model-specific implementation notes.

### Weight formats

- Model directories with `.safetensors` weights (single or sharded) or supported PyTorch zip checkpoints (`.pt`), plus the model config and tokenizer files.
- Native FunASR/FunAudioLLM directories for SenseVoiceSmall and Fun-ASR-Nano-2512 (`model.pt` + `config.yaml` + tokenizer files).
- GGUF v2/v3 inference (F32/F16/BF16/Q8_0/Q4_0/Q4_K) and zstt GGUF export (Q8_0 by default, F32 with `--f32`). The llama.cpp SenseVoice and NeMo-Speech.cpp Nemotron GGUF layouts are also recognized.
- Built-in ONNX-subset interpreter for supported Zipformer/X-ASR encoder/decoder/joiner and CTC graphs; no ONNX Runtime dependency.

## Performance snapshot

Representative end-to-end measurements from [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (Apple M5 Pro, 4 threads, `ReleaseFast`; RTF = wall time / audio duration, lower is better):

| Model / format | Audio | zstt | sherpa-onnx reference | Speed-up |
|---|---:|---:|---:|---:|
| Whisper tiny fp32 (`--trim-padding`) | en 5.46 s | 0.12 s (RTF 0.02) | 0.29 s (RTF 0.05) | ~2.4x |
| Zipformer2 CTC small zh (`.pt`) | zh 4.05 s | 0.060 s (RTF 0.015) | 0.216 s (RTF 0.053) | ~3.6x |
| X-ASR transducer (`.pt`) | zh 4.05 s | 0.111 s (RTF 0.028) | 0.695 s (RTF 0.172) | ~6.3x |
| Fun-ASR-Nano-2512 (q8 GGUF) | zh 4.05 s | 0.593 s (RTF 0.147) | 1.768 s (RTF 0.437) | ~3.0x |

zstt rows are CLI totals including model load; sherpa-onnx rows use its Python API and include recognizer/session creation, so a native sherpa binary would narrow the gap. The Whisper row uses `--trim-padding` to match the sherpa comparison; zstt's default is exact 30-second padding. Full methodology, CPU/GPU measurements, memory usage, and additional models are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md); the RTF chart is in [docs/perf.svg](docs/perf.svg).

## Quick start

Requires Zig 0.17.1.

```sh
zig build test
zig build -Doptimize=ReleaseFast

./zig-out/bin/zstt transcribe --model <model-dir|model.gguf|model.zpack|onnx-dir> --audio <audio.wav>
```

Other commands:

```sh
./zig-out/bin/zstt inspect --model <model-dir|model.gguf|model.zpack>
./zig-out/bin/zstt quantize --model <model-dir> --out model.gguf
./zig-out/bin/zstt convert --model <model-dir> --out model.zpack --quant q4
./zig-out/bin/zstt serve --model <model-dir>
```

`convert` writes ZSTT's optional `.zpack` single-file format. It embeds the
config/tokenizer blobs, keeps tensor payloads 64-byte aligned for mmap loading,
and uses q4_0 blocks by default for small artifacts. X-ASR ONNX directories are
repacked as executable slim ONNX graphs plus external quantized initializers,
not as opaque blobs. Use `--quant q8` for a larger accuracy margin or
`f16`/`bf16`/`f32` for dense output. `verify` checks the structural directory
and all payload CRC32s. See [docs/ZPACK.md](docs/ZPACK.md).

Useful CLI options include `--threads N`, `--lang auto|xx`, `--max-tokens N`, `--hotword <text>` (repeatable, where supported), `--hotword-boost N`, `--trim-padding`, `--no-gpu`, and `--debug`.

## Platforms and build options

Cross-compile targets:

- `x86_64-windows-gnu`
- `aarch64-macos`, `x86_64-macos`
- `x86_64-linux-musl`, `aarch64-linux-musl`
- `wasm32-freestanding`, `wasm32-wasi`

Use the standard `-Dtarget` and `-Doptimize` options for cross-compilation and optimization. Project-specific options include `-Dbuild-lib`, `-Denable-avxvnni`, `-Denable-vulkan`, and `-Dwasm-threads`. Vulkan offload is detected at runtime and falls back to CPU on failure; static musl builds are CPU-only.

## C ABI

The public header is [include/zstt.h](include/zstt.h). Examples are available for [C](examples/c/smoke.c), [Python ctypes](examples/python/ctypes_smoke.py), [Go cgo](examples/go/main.go), and [Rust](examples/rust/README.md).

```c
zstt_engine* eng = NULL;
zstt_engine_create("model-dir", &eng);

char* text = NULL;
zstt_transcribe_pcm(eng, samples, n, 16000, &text); /* caller owns text */

zstt_free_text(text);
zstt_engine_destroy(eng);
```

Moonshine Streaming checkpoints additionally support incremental 16 kHz PCM input:

```c
zstt_stream* stream = NULL;
zstt_stream_create(eng, &stream);
zstt_stream_feed_pcm(stream, samples, n, 16000);
zstt_stream_partial(stream, &text);   /* optional; caller owns text */
zstt_stream_finalize(stream, &text);  /* caller owns text */
zstt_stream_destroy(stream);
```

A stream is single-threaded and must be destroyed before its parent engine. `partial`/`finalize` greedily redecode the currently committed encoder memory; this can revise earlier partial text when new audio arrives. Encoder state is windowed, while decoder cross-attention memory necessarily grows with the current utterance (bounded by the checkpoint's 4096 adapter positions). GGUF export is not yet supported for this nested architecture.

## Documentation

- [Architecture and design notes](docs/DESIGN.md)
- [Benchmarks and reproduction steps](docs/BENCHMARKS.md)
- [Inline assembly guidelines](docs/INLINE_ASM.md)
