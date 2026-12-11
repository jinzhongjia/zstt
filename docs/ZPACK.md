# ZSTT Pack (`.zpack`)

`.zpack` is ZSTT's optional single-file deployment format. It is additive:
existing Hugging Face/safetensors/PyTorch/GGUF/ONNX loading paths are unchanged.

## Use

```sh
# Default: q4_0 matrices, smallest artifact
zig-out/bin/zstt convert --model models/Fun-ASR-Nano --out funasr-q4.zpack

# Higher accuracy margin, larger artifact
zig-out/bin/zstt convert --model models/Fun-ASR-Nano --out funasr-q8.zpack --quant q8

# Mixed precision: q4 by default, with sensitive tensor groups kept at q8/f32.
# Patterns use * and ? globs matched against complete tensor names and may be repeated.
zig-out/bin/zstt convert --model models/Moonshine --out moonshine-mixed.zpack --quant q4 \
  --quant-keep-q8 'model.decoder.layers.*.self_attn.*.weight' \
  --quant-keep-q8 'model.decoder.layers.*.encoder_attn.*.weight'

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

`--quant-keep-q8` upgrades matching q4 candidate tensors to q8_0;
`--quant-keep-f32` keeps matching quantized candidates dense and takes precedence
when both patterns match. The overrides only apply to tensors that already satisfy
the quantized-matrix shape rule; irregular small tensors are not forced into a
quantized layout. Mixed precision is intentionally explicit because the sensitive
tensor groups are model-dependent: measure transcript accuracy on a representative
set rather than assuming that any one tensor or layer is universally sensitive.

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

## X-ASR ONNX graph packing

X-ASR ONNX directories are supported as executable graphs, not as opaque ONNX
file blobs. Conversion parses the protobuf structure of
`encoder*.onnx`/`decoder*.onnx`/`joiner*.onnx` (or CTC `model.onnx`), copies the
complete graph structure, and removes only the `raw_data` payload of large fp32
initializers. Those initializers are written as namespaced `.zpack` tensors such
as `xasr/encoder/onnx::MatMul_14956`; eligible matrices use the selected q4/q8
encoding, while small tensors, integer tensors and irregular shapes remain dense
or embedded in the slim graph.

At load time zstt parses the slim graph with the same ONNX-subset interpreter as
the original directory. When an initializer has no embedded payload, the runtime
resolves the corresponding namespaced `.zpack` tensor by name and validates rank,
shape and dtype. Initializers consumed by anything other than MatMul right-hand
weights are still materialized as normal fp32 tensors, preserving the conservative
fallback. An eligible q4/q8 initializer whose every use is the right-hand input of
a MatMul is kept compressed in the mmap instead: the fused kernel dequantizes one
32-weight block in registers and immediately multiplies it into the activation,
without creating either a full fp32 initializer or the interpreter's additional
packed fp32 MatMul copy. Thus no ONNX operator semantics are rewritten or
approximated beyond the chosen weight quantization itself.

This direct path is deliberately narrow. If the same tensor is consumed by Add,
Slice, Gather, Conv, Gemm, a graph output, a shadowing subgraph value or MatMul
input A, the runtime uses the dense fallback. This keeps correctness independent
of conversion-time assumptions about the graph.

This is still a v1 `.zpack`: the container format did not need a version bump
because fixed tensors and blobs already carry the representation. The direct
kernel is specialized for q4_0 and q8_0 at compile time. For the dominant
streaming GEMV case it processes four adjacent 32-column blocks with independent
vector accumulators, folds each block scale into the scalar activation, and
factors the constant q4/q8 integer offset out of the whole k accumulation. This
avoids both per-weight scale multiplication and the expensive signed integer
conversion path while preserving the same mathematical result up to normal
floating-point reassociation.

Direct quantized execution still repeats decode work for every small streaming
step, so total user CPU is higher than the fp32-packed interpreter. The much
smaller memory footprint and memory traffic nevertheless make wall-clock time
competitive on a fast desktop; in single-threaded operation the q4 path can be
faster than the original fp32 path because it reads about 4x fewer weight bytes.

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
- X-ASR ONNX transducer directories using encoder/decoder/joiner graphs are
  converted as executable graphs. The same initializer-extraction mechanism is
  implemented for CTC `model.onnx` deployments, although the real-model smoke
  measurements below are for the transducer fixture. Very long initializer names
  that do not fit the 111-byte tensor-name limit are rejected rather than
  silently truncated.

## Measurements on one Apple M5 Pro host

These are single-machine smoke measurements, not a formal accuracy benchmark:

| model | source tensor bytes | q4 `.zpack` | size ratio |
|---|---:|---:|---:|
| Fun-ASR-Nano | 1.97 GB | 0.57 GB | 3.47x smaller |
| Qwen3-ASR-0.6B | 1.88 GB | 0.54 GB | 3.48x smaller |
| Whisper large-v3 Turbo | 1.62 GB | 0.47 GB | 3.47x smaller |
| Cohere Transcribe Nano | 0.91 GB | 0.34 GB | 2.68x smaller |
| X-ASR ONNX transducer | 586 MiB ONNX graph bytes | 96 MiB | 6.09x smaller |

Examples with 4 threads:

- Fun-ASR-Nano short Chinese utterance: original 1.78 GB max RSS / 0.72 s;
  q4 0.59 GB max RSS / 0.87 s, identical transcript.
- Qwen3-ASR-0.6B Chinese utterance: original 3.03 GB max RSS / 2.27 s;
  q4 0.58 GB max RSS / 2.11 s, identical transcript.
- X-ASR ONNX Chinese utterance, ReleaseFast with 4 threads and optimized direct
  quantized MatMul execution: original directory about 1.76 GiB max RSS /
  0.48-0.51 s warm (about 1.4 s user CPU); q4 `.zpack` about 210 MiB max RSS /
  0.54-0.55 s (about 2.0 s user CPU); q8 `.zpack` about 281 MiB max RSS /
  0.62 s (about 2.3 s user CPU). q4 and q8 transcripts both matched the
  original exactly in this smoke test. The q4 artifact was 96 MiB (6.09x
  smaller than the ONNX files); q8 was 168 MiB (3.50x smaller). With one
  thread, the same utterance was about 0.77 s for q4, 0.83 s for q8 and 0.98 s
  for the original fp32 directory in this measurement.
- Fast structural `inspect` of the 568 MB Fun-ASR q4 artifact completed in
  about 0.01 s with about 5 MB max RSS because the payload is only mapped.

q4 is lossy. In one longer Fun-ASR Chinese utterance it substituted one
homophone (`开放` instead of `开饭`), while q8 matched the original transcript.
Use q8 when accuracy is more important than the additional size and memory.
