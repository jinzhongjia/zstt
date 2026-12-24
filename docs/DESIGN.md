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
  attributes including subgraph attributes, initializers, input shapes,
  metadata) and `loader/onnx_run.zig` executes the graph with runtime
  shape inference over f32/i64 tensors (broadcast elementwise,
  Shape/Gather/Slice/Concat/Reshape/Transpose/Expand/Tile/Where,
  MatMul/Gemm/Conv/Softmax, If subgraphs with outer-tensor captures,
  Mod/Less/ScatterND/Identity/Sin/Cos/Atan/Sign, ...). Both streaming
  exports (chunked, with `cached_*` state inputs and `processed_lens`)
  and offline exports (single pass with `x`/`x_lens` inputs and
  `log_probs`/`log_probs_len` outputs, e.g. sherpa-onnx's offline
  Zipformer2 CTC models) run this way. The X-ASR encoder/decoder/joiner
  ONNX exports run directly; the first encoder chunk matches
  onnxruntime to 2e-6. It is slower than the native `.pt`/GGUF paths
  but supports ONNX-only checkpoints (X-ASR punctuation deployment).

Tensor views are `{bytes, dtype, shape[4], ndim}` into the mapping. Small
tensors (norms/biases) are materialized to f32 in an arena at load; large
matrices are read in their source dtype by the kernels.

## Frontend

- WAV decode (PCM 8/16/24/32, float32), downmix, bandlimited resample
  to 16 kHz (Blackman-windowed sinc, cutoff tracks the lower Nyquist;
  `decodeWav` returns 16 kHz samples and reports 16000 as their rate,
  so `engine.transcribe` never resamples twice).
- Generic mixed-radix FFT (any size incl. 400) with precomputed twiddle table.
- Slaney log-mel, `log10(max(x,1e-10))`, dynamic range `max-8`, `(x+4)/4`.
  Whisper: 80/128 mel, reflect-start padding, pad/trim to 3000 frames
  (default, matches HF) or actual frames only (`--trim-padding`; faster but
  the decoder often repeats itself once the encoder output ends early).
  Audio longer than 30 s is decoded in independent non-overlapping 30 s
  windows. This bounded fallback is not HF's timestamp-aware long-form
  algorithm and may split a word at a window boundary.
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

`kernels.zig` holds scalar and vector implementations. `build.zig` compiles
it once for the build's own target and again, as separate modules in the
same binary, for higher CPU levels the target does not already guarantee:
`x86_64_v3`, `x86_64_v3_vnni` (with `-Denable-avxvnni`) and `x86_64_v4` on
x86_64, `aarch64_dotprod` on aarch64. `dispatch` picks the best set the CPU
supports (CPUID+XGETBV on x86_64, HWCAP/known-Apple on aarch64, simd128
compile-time on wasm), cached after first detection, so a baseline release
binary still runs AVX2/AVX-512 kernels. `ZSTT_KERNELS=<name>` (a variant
name, or anything else for the build's own set) forces a choice for
testing; it needs libc. When touching that inline assembly, follow
`docs/INLINE_ASM.md`.

Q4_0 GEMV quantizes the activation to 8 bits per block of 32 and multiplies
int8 x int4 directly (VNNI `vpdpbusd`, AVX2 `vpmaddubsw`, Arm `sdot`), the
same trade-off llama.cpp makes. Q8_0 keeps the exact f32 path, where int8
measured no faster. `ZSTT_INT8=0` turns the int8 path off. Parallel rows
are claimed from a shared atomic counter in blocks (the calling thread
participates, so hybrid CPUs self-balance): each output element is
computed by exactly one task with a fixed reduction order, so results are
thread-count invariant. F32/BF16 GEMMs use a 4x2 register-blocked kernel
with 8 accumulators; softmax/GELU/SiLU use a vector polynomial exp.

`matMulPar` (batched GEMM used by encoder projections and attention scores)
optionally offloads large f32/BF16 GEMMs to GPU. On macOS the preferred
backend is native Metal (`-Denable-metal`, default on). The host-side backend
is pure Zig: it dynamically loads `libobjc`, Foundation and Metal, calls the
Objective-C runtime directly, and embeds MSL compute shaders that are compiled
by Metal at runtime. There is no Swift, Objective-C or C++ shim. BF16 and
f32 weights are cached in their original layout in shared Metal buffers keyed
by their host weight addresses. Ephemeral attention operands are copied per
call into per-size scratch buffers rather than being mistaken for persistent
weights; activation/output buffers are reused by size.

Vulkan (`-Denable-vulkan`, default on) remains the fallback/cross-platform
backend: dynamically loaded `libvulkan`, best device wins (discrete >
integrated), host-visible buffers with per-size cache, CPU fallback on any
failure. `--no-gpu` disables both GPU backends. Outside the graph paths below,
both backends use synchronous operation-level offload, so small operations can
still be dominated by host copies and command completion latency.

Whisper encoder transformers and decoder token steps have graph-level
Metal paths. Moonshine encoder transformers and decoder token steps use
the same model: fused QKV/RoPE/attention/FFN/residual/logits kernels,
GPU-resident self-KV and explicit per-transcription KV buffers. (The
streaming Moonshine variant's whole encoder — embedder frontend and
sliding-window attention — also runs as one graph.) Qwen3-ASR and
Fun-ASR's Qwen decoder additionally have graph paths for the audio
transformer encoder/projection, causal LLM prefill and each decoder token
step. Those graphs cover RMSNorm, Q/K RMSNorm, NeoX RoPE, GQA, SwiGLU, KV-cache
writes and logits; the expensive stride-2 Conv2D frontend stages also have a
native Metal primitive. All graph paths accept f32, BF16 and F16 weights
(selected by a per-call weight kind); quantized weights (Q8_0/Q4_0) instead
use dequantize-on-the-fly GEMM/GEMV kernels at op level. With `--debug`,
graph wrappers report CPU fallbacks (`[gpu] <tag>: CPU fallback (<reason>)`)
so missing acceleration is visible instead of silent. SenseVoice/Fun-ASR audio encoding has a SAN-M graph
covering fused QKV projection, full attention, FSMN depthwise convolution,
ReLU FFNs, residuals, intermediate norms and final encoder norms. Cohere's
BF16 encoder transformer and decoder token steps have graph paths covering
fused projections, RoPE/GQA attention, cross-attention, SwiGLU, residuals and
logits. Nemotron's streaming FastConformer encoder has a graph path (f32 or
BF16 weights) covering the SwiGLU FFN blocks, chunk-masked relative-position
attention with learned bias_u/bias_v, the GLU convolution module and final
norm; its RNNT prediction/joint step also runs as Metal graphs (prompt
assembly stays host-side). Zipformer's encoder stacks each run as a Metal
graph (relative-position attention weights, nonlinear + self attentions,
fused causal/chunkwise conv modules); subsampling, downsampling and output
assembly stay host-side. This is graph-level transformer offload rather than a
literal single command buffer for the entire model: mel extraction, token
control/sampling, prompt/embedding assembly and some convolution input/output
copies remain host-side. The CPU implementation remains the fallback for
quantized weights, missing Metal support or incompatible shapes. On Linux the Vulkan
offload is only compiled into
dynamically linked libc builds (`*-linux-gnu`); musl static and non-libc
builds are CPU-only, since Zig's built-in ELF loader cannot resolve
`libvulkan`'s libc imports. See `docs/BENCHMARKS.md`.

## Models

- **Whisper**: conv frontend, learned pos embedding (sinusoidal fallback),
  pre-LN encoder, KV-cached decoder with precomputed cross-KV, greedy with
  suppress-token and repetition handling. Layer counts, widths, head counts,
  vocabulary size, FFN widths, positional-table sizes and 80/128-mel inputs
  come from config rather than tiny-model constants. `generation_config.json`
  supplies EOS/suppress/begin-suppress lists plus decoder-start, language,
  task, no-timestamp and timestamp-mode IDs. Mainstream multilingual
  checkpoints use language detection when `auto`; monolingual packs that bake
  `language`/`task` into generation config use those IDs directly. Both
  `tokenizer.json` and Whisper's `vocab.json`/`merges.txt`/
  `tokenizer_config.json`/`added_tokens.json` layout are supported; BuzzASR's
  duplicate low-ID placeholder/high-ID active special tokens resolve to the
  high IDs, and timestamp added tokens remain decodable non-special tokens.
- **Cohere v2**: Conv2D subsampling (SiLU, channel-major flatten), FastConformer
  encoder (Macaron FFN x0.5, QK-norm + NeoX RoPE, GLU depthwise conv with
  folded BatchNorm), GQA decoder with encoder bridge, language prompt plus
  `verbatim` or `clean` mode. Empty/`auto` language maps to upstream's
  `<|unklang|>` prompt. Long audio is split at low-energy points near 35 s
  (processor-compatible). The auxiliary CTC/alignment-head tensors in the
  checkpoint are ignored: word timestamps and forced alignment are not part
  of the current public text-only API. GGUF export is Q8_0/F32 only; generic
  Q4 GGUF tensor decoding exists but there is currently no zstt Q4 exporter
  or validated Cohere Q4 artifact.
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
  `<s>` to `</s>`; the LM head is `proj_out` when the checkpoint has one
  (moonshine-streaming-tiny does), otherwise the tied token embedding. The streaming
  variant (`moonshine_streaming`, e.g. moonshine-streaming-tiny) uses a
  different frontend — 5 ms waveform frames with per-frame CMVN, asinh
  compression, a linear layer and two stride-2 causal convs — plus gamma+1
  LayerNorms, per-layer sliding-window encoder attention without RoPE, and
  a learned encoder pos_emb added before cross-attention; its decoder
  (partial RoPE, gated MLP) matches the layout above.
  The incremental C streaming API (`zstt_stream_*`, `moonshine_streaming.zig`)
  runs a separate session over the same safetensors weights: frontend frame
  carry-over and causal-conv rings, per-layer K/V/input rings sized from the
  configured attention windows, and absolute-position adapter/cross-K/V rows
  appended once. Frames become decodable only after their cumulative right
  context arrives; finalize flushes the tail. `zstt_stream_partial`
  redecodes the current segment from BOS because new cross-attention memory
  can revise a prior hypothesis; it reuses the last result when no new rows
  arrived. Like offline transcription, the stream cuts audio into segments of
  at most 30 s at the quietest 0.1 s window of the last 10 s: the cut segment
  is re-encoded, finalized and decoded once, its text is committed, and a new
  session starts on the remainder, so per-call cost and memory stay bounded.
  The buffer holds up to 35 s (30 s plus offline's 5 s minimum tail) before a
  mid-stream cut, and finalize applies the minimum-tail rule once the total is
  known, so cut points match offline; a cut makes that call slower.
  Offline transcription and GGUF/zpack export keep using the Moonshine path
  above.
- **Parakeet-TDT**: NeMo FastConformer encoder (dw-striding subsampling,
  full relative-position attention, BatchNorm folded into the depthwise conv
  weights at load) reused through the Nemotron encoder graph with the conv
  LayerNorm skipped, plus TDT duration decoding over the RNNT LSTM/joint
  graphs. **OmniASR-CTC**: wav2vec2-style strided conv frontend with
  per-stage LayerNorm+GELU, grouped positional conv embedding, 24 pre-norm
  transformer layers (Metal graph, query-block tiled attention) and greedy
  CTC decoding; its tokenizer is Unigram (array vocabularies in
  `tokenizer.json` are supported by the loader).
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
  A `config.json` is optional for these checkpoints: when it is
  absent, `loadFromPath`/`inspect`/`quantize` preset-infer the
  Zipformer config from tensor shapes (`inferZipformerConfig` in
  `engine.zig` - stack dims/layers/heads/FF/kernel/downsampling
  from shapes, raw `model.*` weights preferred over a training
  checkpoint's `model_avg.*`, runtime chunk/left preset to 32/256).
  A user-supplied `config.json` always takes precedence; wrong dims
  in one fail cleanly with `DimensionMismatch`. For the public
  training checkpoint (`checkpoint-408000`, whose `model_avg`
  average is still degraded mid-training), the preset therefore
  uses the raw `model` weights - equivalent to this explicit
  config:
  `encoder_dim=[192,256,512,768,512,256]`,
  `num_encoder_layers=[2,2,4,5,4,2]`, `downsampling_factor=[1,2,4,8,4,2]`,
  `num_heads=[4,4,4,8,4,4]`, `feedforward_dim=[512,768,1536,2048,1536,768]`,
  `cnn_module_kernel=[31,31,15,15,15,31]`, query/value/pos head dims
  32/12/4, `pos_dim=48`, `decoder_dim=joiner_dim=512`, `vocab_size=5000`,
  `blank_id=0`, `context_size=2`, `chunk_frames=16`,
  `left_context_frames=64`, `"is_ctc": false`, `"has_encoder_proj": true`.
  An `export.py`-averaged `pretrained.pt` instead keys its averaged
  weights under `model_avg.*`; set `"use_model_avg": true` for those.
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
  A few tests optionally run against local real-weight fixtures when
  present (otherwise they skip): set `ZSTT_ONNX_DIR` to a directory
  holding `encoder-160ms.onnx`/`decoder-160ms.onnx` plus
  `chunk_feats.raw`/`chunk_enc.raw` onnxruntime probes, and
  `ZSTT_FUNASR_MODEL_DIR`/`ZSTT_FUNASR_AUDIO_DIR` to a Fun-ASR-Nano-2512
  directory and its oracle wav files.
- `tools/parity_*.py`: stdlib-only checks (mel, loader, toy whisper, config).
- Real-weight parity verified against transformers references for
  whisper-tiny, whisper-large-v3-turbo, BuzzASR-finnish (large-v3 architecture), cohere-transcribe-2.0-nano, Qwen3-ASR-0.6B,
  nemotron-3.5-asr-streaming-0.6b (encoder/enc640/joint logits and en/zh
  transcripts match `Nemotron3_5AsrForRNNT` to float precision), and
  SenseVoiceSmall (en/zh/ja/ko/yue transcripts reproduce the FunASR
  reference, including the llama.cpp runtime's golden sample), and
  Moonshine tiny (token ids match a NumPy port of
  `MoonshineForConditionalGeneration` on the same audio; base produces the
  same transcript on the validation clip), and Moonshine Streaming tiny
  (`moonshine-streaming-tiny` transcribes the Beckett clip exactly as the
  Hugging Face reference; chunked streaming final output matches batch output
  for chunk sizes from 1 sample through whole-file input). Zipformer2 CTC Chinese matches the
  sherpa-onnx ONNX streaming reference exactly (`好这是一个测试今天天很好`);
  the offline Zipformer2 CTC ONNX export (`x`/`x_lens`) matches the same
  reference through the interpreter's If-subgraph path.
