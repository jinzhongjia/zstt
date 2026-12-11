# ZSTT Pack (`.zpack`)

`.zpack` is ZSTT's optional single-file deployment format. It is additive:
existing Hugging Face/safetensors/PyTorch/GGUF/ONNX loading paths are unchanged.

## Use

```sh
# Default: q4_0 matrices, smallest artifact
zig-out/bin/zstt convert --model models/Fun-ASR-Nano --out funasr-q4.zpack

# Higher accuracy margin, larger artifact
zig-out/bin/zstt convert --model models/Fun-ASR-Nano --out funasr-q8.zpack --quant q8

# Other width-preserving modes
zig-out/bin/zstt convert --model model-dir --out model.zpack --quant f16
zig-out/bin/zstt convert --model model-dir --out model.zpack --quant bf16
zig-out/bin/zstt convert --model model-dir --out model.zpack --quant f32

zig-out/bin/zstt inspect --model funasr-q4.zpack --verify
zig-out/bin/zstt verify --model funasr-q4.zpack
zig-out/bin/zstt transcribe --model funasr-q4.zpack --audio input.wav --lang zh
```

The same file works through `serve` and the C ABI because it is handled by the
normal `loadFromPath` engine entry point.

## Design

The format intentionally does **not** use zip/zstd-style whole-file compression.
Such compression makes downloads smaller, but the weights can no longer be used
directly from a memory map; a low-memory device would need a large decompression
pass and another in-memory copy at startup. Instead, compression comes from the
weight encoding itself:

- eligible two-dimensional matrices are stored as q4_0 or q8_0 blocked weights;
- small tensors, norms and biases remain dense;
- source fp16/bf16 dense tensors are not inflated to f32 in q4/q8 mode;
- payloads are 64-byte aligned and are used in place through `mmap`.

`inspect` performs fast structural inspection by default. `inspect --verify`
also prints the result of a full payload CRC32 scan. `zstt verify` performs
the same structural and payload verification with a machine-friendly exit
status. Normal transcription does not scan every weight first;
it validates the complete directory structure and then pages weights in on
demand.

## Binary layout, version 1

All integers are little endian. All payload offsets are absolute file offsets
and 64-byte aligned.

### Fixed header: 64 bytes

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 8 bytes | ASCII `ZSTTPK01` |
| 8 | u32 | format version, currently 1 |
| 12 | u32 | flags; bit 0 means payload CRC32 fields are present |
| 16 | u32 | tensor count |
| 20 | u32 | blob count |
| 24 | u64 | directory offset, currently 64 |
| 32 | u64 | payload data offset |
| 40 | u64 | exact file size |
| 48 | 16 bytes | reserved, zero |

### Tensor directory entry: 176 bytes each

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 112 bytes | NUL-terminated tensor name, maximum 111 bytes |
| 112 | u32 | dtype tag |
| 116 | u32 | rank, 1..4 |
| 120 | u32[4] | dimensions, unused entries zero |
| 136 | u64 | payload offset |
| 144 | u64 | encoded payload size |
| 152 | u32 | CRC32/ISO-HDLC of encoded payload |
| 156 | u32 | tensor flags, currently zero |
| 160 | 16 bytes | reserved, zero |

Dtype tags match the corresponding GGUF numeric tags where applicable:
`f32=0`, `f16=1`, `q4_0=2`, `q8_0=8`, `q4_k=12`, `bf16=30`.

Quantized blocks use the canonical GGUF q4_0 nibble order: byte `i` contains
element `i` in its low nibble and element `i+16` in its high nibble.

### Blob directory entry: 128 bytes each

Blobs carry the original small configuration/tokenizer files, for example
`config.json`, `config.yaml`, `generation_config.json`, `tokenizer.json`,
`vocab.json`, `merges.txt` or a SentencePiece `.bpe.model`.

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 64 bytes | NUL-terminated blob name, maximum 63 bytes |
| 64 | u64 | payload offset |
| 72 | u64 | payload size |
| 80 | u32 | CRC32/ISO-HDLC of payload |
| 84 | u32 | blob flags, currently zero |
| 88 | 40 bytes | reserved, zero |

## Validation rules

The reader rejects malformed input before use. Checks include magic/version,
unknown flags, exact file size, directory bounds, rank/dimension limits, dtype
tags, encoded size exactly matching shape and dtype, payload alignment, payload
ranges inside the data area, overlapping payloads, duplicate names, non-NUL
terminated names, reserved bytes and block-shape divisibility. Quantized tensors
must be two-dimensional and their inner dimension must be divisible by 32.

## Current conversion scope and trade-offs

- q4 is the default because it is the smallest directly executable artifact.
- q8 is available when a larger accuracy margin is preferred. In measurements on Fun-ASR-Nano, q8 preserved all tested reference transcripts exactly; q4 remained correct on short test utterances but produced one substitution in one longer Chinese sentence. Treat q4 as the size/memory-optimized profile and q8 as the accuracy-oriented profile. Relative inference speed is model and machine dependent because both formats pay a dequantization cost while saving memory bandwidth.
- q4/q8 conversion is lossy; `f16`, `bf16` and `f32` modes are width or
  precision conversions rather than block quantization.
- Native tensor models using safetensors or `.pt` are supported, including
  config-less Zipformer checkpoints whose layout can be inferred.
- X-ASR ONNX runtime directories are intentionally not converted yet because
  they contain executable ONNX graphs rather than a plain tensor table; their
  existing directory loading path remains supported.

## Measurements on one Apple M5 Pro host

These are single-machine smoke measurements, not a formal accuracy benchmark:

| model | source tensor bytes | q4 `.zpack` | size ratio |
|---|---:|---:|---:|
| Fun-ASR-Nano | 1.97 GB | 0.57 GB | 3.47x smaller |
| Qwen3-ASR-0.6B | 1.88 GB | 0.54 GB | 3.48x smaller |
| Whisper large-v3 Turbo | 1.62 GB | 0.47 GB | 3.47x smaller |
| Cohere Transcribe Nano | 0.91 GB | 0.34 GB | 2.68x smaller |

Examples with 4 threads:

- Fun-ASR-Nano short Chinese utterance: original 1.78 GB max RSS / 0.72 s;
  q4 0.59 GB max RSS / 0.87 s, identical transcript.
- Qwen3-ASR-0.6B Chinese utterance: original 3.03 GB max RSS / 2.27 s;
  q4 0.58 GB max RSS / 2.11 s, identical transcript.
- Fast structural `inspect` of the 568 MB Fun-ASR q4 artifact completed in
  about 0.01 s with about 5 MB max RSS because the payload is only mapped.

q4 is lossy. In one longer Fun-ASR Chinese utterance it substituted one
homophone (`开放` instead of `开饭`), while q8 matched the original transcript.
Use q8 when accuracy is more important than the additional size and memory.
