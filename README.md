# zstt

**zstt** is a pure-Zig, offline speech-to-text engine with no third-party inference engine dependencies. It loads model weights directly, runs optimized CPU kernels with optional native Metal/Vulkan acceleration, and provides both a CLI and a small C ABI for embedding.

## Highlights

- **Self-contained inference:** no PyTorch, ONNX Runtime, or Python required at runtime.
- **Fast:** zero-copy weight mapping where supported, SIMD CPU kernels, multithreading, optional native Metal/Vulkan GEMM offload, and graph-level Metal transformer execution for Whisper, Moonshine, SenseVoice/Fun-ASR encoding and Qwen/Fun-ASR decoding.
- **Portable:** cross-compiles to Windows, macOS, Linux (including static musl), and WebAssembly.
- **Embeddable:** C ABI with examples for C, Python, Go, and Rust.

## Supported models

- **Whisper** — validated with `whisper-tiny`, `whisper-large-v3-turbo`, and BuzzASR large-v3 language packs; multilingual transcription with automatic language detection or checkpoint-baked monolingual prompts.
- **Cohere Transcribe 2.0** — validated with the full 2B `cohere-transcribe-2.0` and `cohere-transcribe-2.0-nano`; native safetensors and zstt Q8 GGUF, explicit or automatic language prompting, and verbatim/clean transcript modes. Word timestamps/forced alignment are not currently exposed.
- **Qwen3-ASR** — validated with `Qwen3-ASR-0.6B`.
- **Nemotron 3.5 ASR** — validated with `nemotron-3.5-asr-streaming-0.6b`; streaming FastConformer-RNNT architecture with language prompting.
- **Parakeet-TDT** — NVIDIA NeMo FastConformer encoder with TDT (token-and-duration transducer) decoding. Loaded from safetensors or GGUF. `tools/parity_parakeet.py` checks config and frontend only; transcript parity against real weights is not recorded.
- **OmniASR-CTC** — wav2vec2-style raw-waveform frontend with a pre-norm transformer encoder and greedy CTC decoding (Unigram tokenizer). Loaded from safetensors or GGUF. `tools/parity_omniasr.py` compares against a transformers reference; transcript parity against real weights is not recorded.
- **SenseVoiceSmall** — SAN-M encoder + CTC; validated on English, Chinese, Japanese, Korean, and Cantonese.
- **Fun-ASR-Nano-2512** — SenseVoice encoder/adaptor + Qwen3-0.6B decoder; hotwords can be used as prompt context.
- **Moonshine** — validated with tiny and base checkpoints; raw-waveform convolutional frontend. The streaming-tiny variant also has an incremental C API (`zstt_stream_*`, see `include/zstt.h`); GGUF/zpack engines and other layouts report `ZSTT_ERR_UNSUPPORTED_FORMAT`.
- **Zipformer / X-ASR** — icefall/k2 Zipformer2 CTC and RNNT transducer checkpoints, including X-ASR ONNX deployment graphs; decode-time hotword boosting. Use the token table that matches each checkpoint.

Real-weight validation compares transcripts (and, where available, intermediate tensors) against transformers, FunASR-family, or sherpa-onnx references. See [docs/DESIGN.md](docs/DESIGN.md) for model-specific implementation notes.

### Weight formats

- Model directories with `.safetensors` weights (single or sharded) or supported PyTorch zip checkpoints (`.pt`), plus the model config and tokenizer files.
- Native FunASR/FunAudioLLM directories for SenseVoiceSmall and Fun-ASR-Nano-2512 (`model.pt` + `config.yaml` + tokenizer files).
- GGUF v2/v3 inference (F32/F16/BF16/Q8_0/Q4_0/Q4_K) and zstt GGUF export (Q8_0 by default, F32 with `--f32`). The llama.cpp SenseVoice and NeMo-Speech.cpp Nemotron GGUF layouts are also recognized.
- Built-in ONNX-subset interpreter for supported Zipformer/X-ASR encoder/decoder/joiner and CTC graphs; no ONNX Runtime dependency.


### Whisper large-v3-family checkpoints

Whisper support is shape- and metadata-driven rather than limited to tiny: 80- and 128-mel inputs, 4-to-32 decoder-layer large-v3 variants, 53k+ vocabularies, separate FFN widths, `generation_config.json` suppression/EOS/task/timestamp metadata, and both mainstream `tokenizer.json` and `vocab.json`/`merges.txt` tokenizer layouts are supported. BuzzASR monolingual packs use the high-ID replacement tokenizer and the language/task prompt baked into their generation config; `SunflowerASR/khmer` is not publicly downloadable without authorization and is therefore not a validated baseline.

Validated local smoke examples on Apple M5 Pro (`ReleaseFast`, 12 CPU threads, `--no-gpu`):

| Checkpoint | Clip | Result | Wall / peak RSS |
|---|---|---|---|
| `openai/whisper-large-v3-turbo` | 10.02 s English | exact expected sentence-cased transcript | 88.39 s / 1.97 GiB |
| `BuzzASR/finnish` | 6.9 s Finnish | matches the HF reference apart from one optional `ko` token in a low-confidence normalization output | 105.51 s / 4.00 GiB |

These 1.5B-class fp16 checkpoints are memory- and compute-intensive on CPU. RSS includes the mapped weights; a full 30 s window also allocates roughly 76 MiB of decoder KV for turbo and roughly 609 MiB for a full 32-layer large-v3 decoder. Quantized GGUF export preserves the tokenizer and generation metadata and reduces weight bandwidth/memory pressure. Long audio is split into independent non-overlapping windows of at most 30 s (cut at the quietest point of the last third) and decoded in parallel, not HF's timestamp-token seek algorithm. `--timestamps` prints one time-stamped segment per window and `--word-timestamps` adds per-word times from the alignment heads' cross-attention (openai/whisper DTW recipe), with window offsets applied so the timeline is continuous. Word timestamps are Whisper-only for now; no OpenAI duration heuristics (word clipping, punctuation merging beyond whitespace rules) are applied.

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
`f16`/`bf16`/`f32` for dense output. `--quant-keep-q8 <glob>` and
`--quant-keep-f32 <glob>` can be repeated for explicit mixed-precision tensor
overrides. `verify` checks the structural directory
and all payload CRC32s. See [docs/ZPACK.md](docs/ZPACK.md).

Useful CLI options include `--threads N`, `--lang auto|xx`, `--mode verbatim|clean` (Cohere), `--max-tokens N`, `--hotword <text>` (repeatable, where supported), `--hotword-boost N`, `--trim-padding`, `--timestamps`, `--word-timestamps` (Whisper), `--no-gpu`, and `--debug`.

## Platforms and build options

Cross-compile targets:

- `x86_64-windows-gnu`
- `aarch64-macos`, `x86_64-macos`
- `x86_64-linux-musl`, `aarch64-linux-musl`
- `wasm32-freestanding`, `wasm32-wasi`

Use the standard `-Dtarget` and `-Doptimize` options for cross-compilation and optimization. Project-specific options include `-Dbuild-lib`, `-Denable-avxvnni`, `-Denable-metal`, `-Denable-vulkan`, and `-Dwasm-threads`. Metal is preferred on macOS when available; Vulkan remains the fallback/cross-platform backend. GPU offload is detected at runtime and falls back to CPU on failure; static musl builds are CPU-only. CPU kernels for higher instruction sets (AVX2, AVX-512, VNNI, Arm dotprod) are built into every binary and picked at runtime, so a portable `-Dcpu=baseline` build still runs them.

## C ABI

The public header is [include/zstt.h](include/zstt.h). Examples are available for [C](examples/c/smoke.c), [C streaming](examples/c/stream.c), [Python ctypes](examples/python/ctypes_smoke.py), [Go cgo](examples/go/main.go), and [Rust](examples/rust/README.md).

```c
zstt_engine* eng = NULL;
zstt_engine_create("model-dir", &eng);

char* text = NULL;
zstt_transcribe_pcm(eng, samples, n, 16000, &text); /* caller owns text */

zstt_free_text(text);
zstt_engine_destroy(eng);
```

### Streaming

Incremental transcription (`zstt_stream_create`, `zstt_stream_feed_pcm`, `zstt_stream_partial`, `zstt_stream_finalize`) is available for Moonshine Streaming (tiny) only; other models return `ZSTT_ERR_UNSUPPORTED_FORMAT`. Input must be 16 kHz mono float PCM. See [examples/c/stream.c](examples/c/stream.c):

```c
zstt_stream* st = NULL;
zstt_stream_create(eng, &st);                    /* eng: Moonshine Streaming engine */
zstt_stream_feed_pcm(st, chunk, n, 16000);       /* repeat as audio arrives */
char* partial = NULL;
zstt_stream_partial(st, &partial);               /* text so far; caller frees */
zstt_free_text(partial);
char* text = NULL;
zstt_stream_finalize(st, &text);                 /* final text; caller frees */
zstt_free_text(text);
zstt_stream_destroy(st);                         /* destroy before the engine */
```

## License

MIT, see [LICENSE](LICENSE).

## Documentation

- [Architecture and design notes](docs/DESIGN.md)
- [Benchmarks and reproduction steps](docs/BENCHMARKS.md)
- [Inline assembly guidelines](docs/INLINE_ASM.md)
