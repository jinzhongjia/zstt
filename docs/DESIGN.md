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
- PyTorch zip checkpoints (`model.pt`, stored entries only): the central
  directory is parsed and the `data.pkl` pickle is executed by a bounded
  stack machine covering exactly the opcode/global subset `torch.save`
  emits for a plain tensor state dict (`OrderedDict` +
  `_rebuild_tensor_v2` + storage persistent ids). Tensor slices are
  zero-copy views into the mmap. This loads native FunASR SenseVoice
  directories (`config.yaml` + `model.pt` + SentencePiece model);
  `tools/convert_sensevoice.py` (stdlib-only) converts them to the
  safetensors layout instead.
- GGUF v2/v3 read/write (F32/F16/BF16/Q8_0/Q4_0/Q4_K), spec header order
  (tensor count, then kv count) and metadata types. `zstt quantize` writes
  Q8_0 rows (`--f32` keeps everything F32), embedding tokenizer
  tokens/merges, the full model configuration and generation lists as
  `zstt.*` metadata so a single `.gguf` runs alone. Load/export covers
  Whisper, Cohere, Qwen3-ASR, Nemotron and SenseVoice. Two external GGUF
  layouts are also understood by aliasing their tensor names/metadata at
  load: llama.cpp's SenseVoice GGUF (`sensevoice-small`, `sv.*`) and
  NeMo-Speech.cpp's Nemotron GGUF (`asr`, `asr.*`).
- `config.json` drives everything (family detection by `model_type`).
  No model token ids or vocabularies are hard-coded; special tokens are
  resolved by name at load. Tokenizer decode also handles Metaspace
  (`▁` word markers, Parakeet/Nemotron) and SentencePiece piece tables
  (SenseVoice `.bpe.model`, parsed as protobuf).
- ONNX is also a first-class weight format for models that are only
  published there: `loader/onnx.zig` parses the ONNX protobuf (nodes,
  attributes, initializers, input shapes, metadata) and `loader/onnx_run.zig`
  executes the graph with runtime shape inference over f32/i64 tensors
  (34 op types: broadcast elementwise, Shape/Gather/Slice/Concat/Reshape/
  Transpose/Expand/Tile/Where, MatMul/Gemm/Conv/Softmax, ...). The X-ASR
  encoder/decoder/joiner ONNX exports run directly this way; the first
  encoder chunk matches onnxruntime to 2e-6. It is slower than the native
  `.pt`/GGUF paths but supports ONNX-only checkpoints (X-ASR punctuation
  deployment).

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
  Nemotron 3.5: same framing as Cohere but no per-bin normalization.
  SenseVoice: Kaldi fbank — samples upscaled ×32768, per-frame DC removal
  then 0.97 preemphasis, symmetric Hamming(400) in 512 FFT, Kaldi mel
  scale (20–8000 Hz, no slaney norm), `ln(max(x,2^-24-ish floor))`,
  snip-edges framing, then LFR stacking (7 frames stride 6 → 560-dim).
  No CMVN at inference (the `am.mvn` path is unused by the reference).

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
- **Nemotron 3.5 ASR (streaming)**: causal Conv2D subsampling (×8, ReLU),
  24 FastConformer blocks with Transformer-XL relative attention
  (bias_u/bias_v + relative-K) under the cache-aware chunked-limited mask
  (56-frame left context in 4-frame chunks, 3-frame lookahead), causal
  depthwise conv module with LayerNorm, language-ID prompt fusion
  (one-hot over 128 prompt slots from `processor_config.json`, default
  `auto`), then a 2-layer LSTM RNNT decoder with greedy decoding
  (blank = last vocab id, max 10 symbols per frame). Offline whole-utterance
  decoding; the chunked mask makes it match the streaming reference.
- **SenseVoiceSmall**: 4 learned query embeddings (language / event /
  emotion / textnorm) prepended to the LFR features, ×√512 scaling plus
  sinusoidal positions (depth 560, positions from 1), then 70 pre-norm
  SAN-M layers (1× 560→512 + 49 + 20, split by a LayerNorm) whose
  attention runs in parallel with an FSMN depthwise-conv memory branch,
  ReLU FFNs, and a CTC head decoded greedily (argmax → collapse → drop
  blank → SentencePiece pieces, `<|...|>` tags stripped). Audio over
  30 s is split at low-energy points like the other families.
- **Moonshine (tiny/base)**: raw-waveform conv frontend (127/64 →
  GroupNorm over channels+time → 7/3 → 3/2, GELU between), no mel and no
  positional embedding table; transformer encoder with partial
  interleaved RoPE (GPT-J pair layout), then a KV-cached decoder with
  causal self-attention, cross-attention and a gated SiLU MLP
  (`fc1` 2× wide, first half up / second half gate). Greedy decoding from
  `<s>` to `</s>`; the LM head is tied to the token embedding.
- **Zipformer (icefall/k2)**: 80-dim Kaldi fbank (Povey window, per-frame DC
  removal + preemphasis, snip-edges=false with edge-repeating reflection) →
  Conv2dSubsampling (SwooshR, ConvNeXt with a streaming left pad, BiasNorm) →
  6 stacks with downsampling factors (1, 2, 4, 8, 4, 2): per stack
  zero-pad/truncate channels, learned weighted-sum downsample, Zipformer2 layers,
  repeat upsample and a learnable bypass combiner. Each layer follows icefall's
  order: shared relative-position attention weights (q/k/p with an as_strided
  relative gather and no 1/sqrt(d) scaling), FF1, NonlinAttention, SelfAttention1,
  ChunkCausal conv1, FF2, bypass-mid, SelfAttention2, conv2, FF3, BiasNorm,
  bypass. Attention is chunk-limited (bidirectional within a chunk, bounded left
  context) and the convolutions are chunk-causal, so one offline pass matches the
  streaming export. Final full-dimension concat, /2 downsample, then either a CTC
  head or the RNNT decoder (grouped Conv1d + ReLU, context 2) and tanh joiner.
  The HF X-ASR checkpoint loads through the extended torchzip reader; X-ASR's
  public `pretrained.pt` uses the `lang_5000` (no-punctuation) BPE table, while
  the deployment ONNX bundle ships a separate, punctuation-finetuned checkpoint
  with its own `tokens.txt` - use the token table that matches the checkpoint
  (the `.pt` transcribes zh/en test audio correctly with `lang_5000` tokens).
  Hotwords are supported at decode time (`--hotword`, `--hotword-boost`): the
  hotword text is greedily tokenized against the token table, a token trie is
  built, and the logits of tokens continuing the longest matched prefix are
  boosted before greedy argmax - no weight changes. Zipformer models also
  export to and load from GGUF (f32 or q8_0), including the transducer head.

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
  whisper-tiny, cohere-transcribe-2.0-nano, Qwen3-ASR-0.6B,
  nemotron-3.5-asr-streaming-0.6b (encoder/enc640/joint logits and en/zh
  transcripts match `Nemotron3_5AsrForRNNT` to float precision), and
  SenseVoiceSmall (en/zh/ja/ko/yue transcripts reproduce the FunASR
  reference, including the llama.cpp runtime's golden sample), and
  Moonshine tiny (token ids match a NumPy port of
  `MoonshineForConditionalGeneration` on the same audio; base produces the
  same transcript on the validation clip). Zipformer2 CTC Chinese matches the
  sherpa-onnx ONNX streaming reference exactly (`好这是一个测试今天天很好`).
