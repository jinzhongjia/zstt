# zstt

Pure-Zig offline speech-to-text engine. No third-party inference dependencies.
Supports Whisper, Cohere Transcribe 2.0, Qwen3-ASR, Nemotron 3.5 ASR
Streaming (FastConformer-RNNT with language prompting), SenseVoiceSmall
(SAN-M encoder + CTC), Fun-ASR-Nano-2512 (SenseVoice encoder + adaptor +
Qwen3-0.6B decoder), Moonshine (conv frontend + RoPE encoder-decoder) and
Zipformer (icefall/k2 encoder with CTC or RNNT transducer heads)
from native Hugging Face directories
(`.safetensors` + `config.json` / `processor_config.json` + tokenizer),
GGUF, or ONNX (X-ASR encoder/decoder/joiner through a built-in ONNX-subset
interpreter) (zstt's own, plus the llama.cpp SenseVoice GGUF and the
NeMo-Speech.cpp Nemotron GGUF layouts). SenseVoice also loads natively
from its FunASR directory (`model.pt` + `config.yaml` +
SentencePiece `.bpe.model`); Fun-ASR-Nano-2512 loads from its FunAudioLLM
directory (`model.pt` + `config.yaml` + `Qwen3-0.6B/tokenizer.json`);
`tools/convert_sensevoice.py` converts it to
the safetensors layout.
Cross-compiles to Windows, macOS, Linux (musl static), and WebAssembly.

Validated on real weights: whisper-tiny, cohere-transcribe-2.0-nano,
Qwen3-ASR-0.6B, nemotron-3.5-asr-streaming-0.6b, SenseVoiceSmall,
Fun-ASR-Nano-2512, Moonshine tiny/base and streaming Zipformer2 CTC Chinese produce exact
transcripts (en/zh/ja/ko/yue as applicable) matching transformers /
FunASR-family / sherpa-onnx references. The X-ASR Zipformer transducer
checkpoint transcribes zh/en test audio correctly when paired with its
matching `lang_5000` token table.
See `docs/BENCHMARKS.md` for the sherpa-onnx comparison.

## Build

```sh
zig build test
zig build -Doptimize=ReleaseFast
./zig-out/bin/zstt transcribe --model <HF-dir|.gguf> --audio <16k.wav>
./zig-out/bin/zstt inspect --model <HF-dir|.gguf>
./zig-out/bin/zstt quantize --model <HF-dir> --out model.gguf
```

Targets: `x86_64-windows-gnu`, `aarch64-macos`, `x86_64-macos`,
`x86_64-linux-musl`, `aarch64-linux-musl`, `wasm32-freestanding`, `wasm32-wasi`.

Options: `-Doptimize`, `-Dbuild-lib`, `-Denable-avxvnni`, `-Denable-vulkan`,
`-Dwasm-threads`. CLI: `--threads N`, `--lang auto|xx`, `--max-tokens N`, `--hotword <text>` (repeatable, transducer models), `--hotword-boost N`,
`--trim-padding` (Whisper: encode only the real audio frames; faster but
prone to repetition, default is standard 30 s padding), `--no-gpu`, `--debug`.

## C ABI

See `include/zstt.h`. Consumers: `examples/c/smoke.c` (C),
`examples/python/ctypes_smoke.py` (ctypes), `examples/go/main.go` (cgo),
`examples/rust/README.md` (extern declarations).

```c
zstt_engine* eng = NULL;
zstt_engine_create("model-dir", &eng);
char* text = NULL;
zstt_transcribe_pcm(eng, samples, n, 16000, &text); /* caller owns text */
zstt_free_text(text);
zstt_engine_destroy(eng);
```

## Design

See `docs/DESIGN.md`. Baseline: Zig 0.17.1.
