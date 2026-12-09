# zstt 设计文档（纯 Zig 跨平台离线语音转文字引擎）

> 状态：阶段 1 已落地并验证（见文末验收清单）；阶段 2–5 按 `任务` 文档分阶段推进。
> 本机基线：`zig 0.17.1`、macOS aarch64（Apple M5 Pro）、Python 3.15（仅标准库，无 torch/numpy）。
> 全工程 API 严格适配 Zig 0.17.1（`std.process.Init`、`std.Io`、`.empty` ArrayList、
> `cpu_features_add`/`CpuModel.explicit` 查询等），禁止回退到过时的 0.13/0.14 写法。

## 1. 目标与不可妥协约束

- 原生纯 Zig，零第三方推理依赖：禁止链接 `whisper.cpp`/`ggml`/ONNX Runtime/libtorch/FFmpeg。
- 热点算子用 `@Vector`；仅在 int8 点积热路径确有必要时用内联汇编（当前实现以
  `@Vector(i32)` 宽化点积精确实现，与标量实现逐位一致，不需要时不写汇编）。
- 核心库默认不依赖外部 libc（`link_libc=false`）：Linux musl 全静态、wasm freestanding、
  Windows/macOS 核心库均可独立链接。CLI 在宿主平台可链接系统 C 运行时（仅 CLI 层，
  不进入核心库），Linux CLI 走 musl 静态。
- 权重经只读内存映射（POSIX `mmap` / Windows `CreateFileMapping`+`MapViewOfFile` /
  WASM 外部传入缓冲区）就地读取；推理工作区用显式 `std.mem.Allocator` + 可复用 Arena，
  前向过程不做隐式零散分配。所有权重/配置/分词器文件视为不可信输入：魔数、JSON 头长度
  上限、张量偏移/边界、整数溢出、dtype、维度、词表合法性在加载期完整校验，
  畸形输入一律返回错误，绝不 panic 或越界。每条拒绝路径都有单测/模糊变异测试覆盖。
- 确定性：矩阵行划分到线程、每行内部固定顺序规约，线程数变化不改变结果（有专门测试）。

## 2. 权重加载抽象（不发明私有格式）

### 2.1 主路径：Hugging Face 原生目录

| 输入 | 加载器 | 备注 |
|---|---|---|
| `*.safetensors` 单文件 | `loader/safetensors.zig` | 头部长度上限 8 MiB；8 字节小端头长度；JSON 头；张量 `data_offsets` 相对数据区；支持 F32/F16/BF16/I64/U32 等 dtype 枚举，推理张量只接受 F32/F16/BF16 |
| 多分片 | `model.safetensors.index.json` | `weight_map` 名称→分片文件；每片独立映射，视图（mmap 基址+偏移）统一进同一张名表 |
| `config.json` | `loader/config.zig` + `loader/json.zig` | 按 `model_type`/`architectures` 识别家族（whisper / cohere_asr_v2 / qwen3_asr 等），超参全部动态读取，源码不硬编码任何具体模型 token id 或词表 |
| `preprocessor_config.json`、`generation_config.json` | 同上 | 采样率、mel 参数、EOS 等从文件读取，缺失时用算法级默认值并在结构体注明来源 |
| `tokenizer.json` 或 `vocab.json`+`merges.txt`+`tokenizer_config.json` | `tokenizer/` | 特殊 token 一律按字符串名在加载词表中查得（见 §5） |

张量视图（`loader/dtype.zig` 的 `TensorView`）：

```zig
pub const TensorView = struct {
    bytes: []const u8,          // 指向 mmap 数据区（零拷贝）
    dtype: DType,               // f32/f16/bf16/q8_0/q4_0/...
    shape: [4]usize, ndim: u8,  // 逻辑形状（已按 safetensors 语义，GGUF 已反转）
};
```

`asF32(arena)` 仅在小张量（norm/bias）上把 F16/BF16 就地展开到 Arena；
大矩阵（Linear 权重）在 `matmul` 内核里直接按源 dtype 点积，避免整份权重拷贝。

### 2.2 GGUF 路径（量化/轻量部署）

`loader/gguf.zig` 解析标准 GGUF v2/v3：魔数、版本、KV 元数据
（类型校验与长度上限）、张量信息（`name/ne[]/type/offset`，`ne` 反转为逻辑 shape）、
对齐（`general.alignment`，默认 32）。支持 dtype：F32、F16、Q8_0、Q4_0、Q4_K（枚举识别，
Q4_K 块解包在 `dtype.zig` 的 `dequantBlock`）。量化矩阵在 matmul 内核中逐块反量化点积。

`zstt quantize` 子命令（`loader/gguf_writer`，CLI 内）：读 safetensors 目录，
F32 Tensor → GGUF：内层维 %32==0 的 2D 权重写 Q8_0，其余写 F32；不依赖任何外部工具。

### 2.3 加载期轻量折叠（按需）

tied embedding 复用（`embed_tokens`/`lm_head`/`proj_out` 同名查找回退）、
QKV 拆分（若权重已是融合 QKV 则按头重排）、Q/K 预旋转可选优化开关。
BatchNorm 折叠与 Macaron 0.5 系数在 Cohere 编码器实现内按层完成（代码显式标注）。

## 3. 音频前端（`frontend/`）

- WAV：`wav.zig` 解析 RIFF/WAVE（PCM 8/16/24/32、float32、µ-law 拒绝并报错）、多声道混单、
  线性重采样到 16 kHz（算法级说明：线性内插，适合 16k ASR；非 48k→16k 的理想窗 sinc，
  文档明示，parity 脚本同口径）。
- FFT：`fft.zig` 通用混合基数 Cooley–Tukey（因子 2/3/5…，素数长度回退朴素 DFT），
  输入任意 n（含 Whisper 的非 2 次幂 400），与朴素 DFT 在单测中逐元素对齐（容差见测试）。
  未归一化正变换 `X[k]=Σx[n]e^{-2πikn/N}`，与 `torch.stft` 口径一致。
- Mel：`mel.zig` Slaney 风格滤波器组（1000 Hz 拐点分段线性/对数，面积归一
  `2/(f[i+2]-f[i])`，与 librosa/tochaudio `MelSpectrogram` 的构造一致），Hann 周期窗
  `0.5−0.5cos(2πn/N)`（`torch.hann_window` 默认 periodic）。
  Framing 约定（文档化、parity 脚本同口径）：信号两端零填充 `n_fft/2`（center），
  跳步 `hop` 切窗；Whisper 再把帧数补/截到 3000（30 s），Qwen3-ASR 丢弃末帧且不补齐，
  Cohere 不补齐到 3000。功率谱 `|X|²`，`log10(max(·,1e-10))`（与 HF 一致，不乘 10），
  动态范围 `max(x, x.max−8.0)`，归一化 `(x+4.0)/4.0`（每前端按配置开关，见 `mel.zig`）。

## 4. 内核与运行时分派（`kernels/`）

Zig 0.17 有硬性规则：同一源文件不能同时属于两个 module（实测报错
「file exists in modules」），故采用以下等价落地方式：

- 同一 `kernels.zig` 内同时提供标量与向量两套实现（`dotF32Scalar`/`dotF32Vec`、
  `matVecScalar`/`matVecVec` 等），`use_vector` 由模块目标 CPU 特性决定。
- `build.zig` 另行用 `kernels_obj.zig` 为入口分别编译
  `zstt_kernels_scalar.o`（基线 CPU）与 `zstt_kernels_simd.o`
  （x86_64_v3+可选 avxvnni / aarch64 dotprod+fullfp16 / wasm +simd128）
  两个对象文件产物，满足「按架构分别编译算子对象」要求并在 CI 中逐目标验证。
- `kernels/dispatch.zig` 按运行时特性在模块内双实现间选表：x86 用 CPUID+XGETBV
  （`platform/cpu.zig`），aarch64 用 `builtin.cpu.features` 位集查询，
  wasm 看模块是否编译了 simd128。选不到就回退标量，永不误用指令集。
  所有 SIMD 路径与标量参考有逐元素误差测试，int8 点积与标量完全一致。
- 未对齐的 f32 权重行（safetensors 数据区起点不保证 4 对齐）走逐元素小端读取，
  对齐时走向量点积，两路结果一致（由同一组测试覆盖）。

线程池 `kernels/pool.zig`：`parRows` 按行切分；单线程目标（freestanding/wasi/不支持线程）
自动退化顺序执行；spawn 失败同样退化，功能不受影响。

## 5. 分词器（`tokenizer/`，零硬编码词表/ID）

- GPT-2 字节级 BPE：`bytes_to_unicode` 映射、预分词器正则（手写扫描 GPT-2 pattern 类：
  收缩、字母/数字串、空白粘连等）、BPE 合并（`merges.txt` / `tokenizer.json` 的 merges）。
- `tokenizer.json`：`model.vocab`（token→id）+ `model.merges`；`added_tokens_decoder`
  给特殊 token 名→id。`vocab.json`+`merges.txt` 路径同理。
- UTF-8 byte-fallback：`<0xXX>` 形态 token 在解码时还原为原始字节后按 UTF-8 拼接。
- 特殊 token（Whisper 的 `<|startoftranscript|>`/语言/任务/时间戳、Qwen 的
  `<|audio_pad|>`/`<|im_start|>`/`<asr_text>` 等）全部在加载后按名查表；
  查不到即返回 `error.MissingSpecialToken`，源码中不出现任何模型具体数值 ID。
  （算法级常量仅限：mel 拐点 1000 Hz、RoPE theta 从 config 读、Cohere 候选名表。）

## 6. 三大架构实现要点（与 HF 参考实现的对齐清单）

### Whisper（`models/whisper.zig`，配置驱动：tiny/base/large-v3/turbo 同一代码路径）
- 前端 80/128 mel 由 `n_mels` 决定；Conv1D `k=3`（stride 1 后接 2）+ GELU；
  编码器位置嵌入：HF 实现是可学习嵌入，权重存在则用之、缺失回退正弦（任务书与 HF 冲突时
  以 HF `config.json`+参考实现为准，见任务 §七）；Pre-LN 编码器 + `ln_post`。
- 解码器：可学习位置嵌入 + Pre-LN 因果自注意力（KV Cache）+ 一次性预计算交叉 KV；
  输出与词嵌入 tied。贪心解码、重复保护（no-repeat ngram + repetition penalty 基础版，
  参数从 generation_config 读）、语言/任务/无时间戳控制 token 按名查表组装。

### Cohere Transcribe 2.0（`models/cohere_v2.zig`，配置驱动 450M nano / 2B）
- `dw_striding` 条带块下采样（SiLU ×8）+ FastConformer（RMSNorm/RoPE/QK-Norm/SwiGLU/
  Macaron FFN/Depthwise Conv，层数从 config 读）；轻量解码器 GQA+交叉 MHA，
  `embed_tokens`/`lm_head` 共享；语言（14 种/`auto`）与 `verbatim`/`clean` 控制 token
  按候选名查表组装，找不到则按“未指定”处理并在注释标注未用真实词表验证；
  >35 s 音频按低能量静音点分段拼接在 engine 层实现；词级时间戳头只留接口（返回空）。

### Qwen3-ASR（`models/qwen3_asr.zig`，0.6B/1.7B 同路径）
- 前端 128 mel，不补 3000、丢末帧；AuT：100 帧分块 → 3 层 Conv2D(3×3,s2,p1,480,GELU)
  → flatten → 无 bias `conv_out` 投影；正弦位置编码**每块从 0 重置**；
  104-token 窗口注意力（层数/宽度由 config 决定）；`ln_post/proj1(GELU)/proj2`。
- Qwen3 解码：GQA、Q/K 逐头 RMSNorm 后 NeoX split-half RoPE（theta 从 config 读，典型 1e6）、
  SwiGLU、全程无 bias、151936 词表规模由 `vocab_size` 决定（不硬编码）。
  Prompt 构造：用 AuT 输出**替换** `<|audio_pad|>` 位置 embedding 后 prefill+自回归至 EOS，
  解码文本按 `<asr_text>` 字面切分提取。

## 7. 内存布局

```
mmap(权重文件) ──零拷贝──> TensorView 表 (StringHashMap, Arena 持有字符串)
推理工作区: Workspace { arena(固定缓冲或 GPA), activations... }
  - mel [n_mels × T] f32、encoder 输出、KV Cache（decoder 层 × 位置上限 × kv_heads × head_dim）
  - 全部由调用方 Arena/固定缓冲 backing；禁止默认分配以外的隐式堆分配
```

调用方可用 `zstt_engine_create_with_workspace(buf)` 传入固定缓冲（测试覆盖）。

## 8. 平台与构建矩阵（`build.zig` 已验证命令）

```sh
zig build test                                   # 本机单测
zig build -Dtarget=x86_64-windows-gnu            # Windows exe + lib
zig build -Dtarget=aarch64-macos                 # macOS arm
zig build -Dtarget=x86_64-macos                  # macOS intel
zig build -Dtarget=x86_64-linux-musl             # Linux 全静态
zig build -Dtarget=aarch64-linux-musl
zig build -Dtarget=wasm32-freestanding           # 浏览器库（仅 lib，导出在 include/zstt.h）
zig build -Dtarget=wasm32-wasi                   # CLI/Node
```

选项：`-Doptimize=ReleaseFast`、`-Dbuild-lib=false`、`-Denable-avxvnni=false`、
`-Dwasm-threads=true`（wasm 加 atomics/bulk-memory 特性；浏览器多线程仍需页面侧
`crossOriginIsolated`，见 `wasm/`）。

## 9. 测试与 parity 策略

- Zig 单测：FFT vs 朴素 DFT、Mel 滤波器组解析式、标量/SIMD 对齐、int8 精确性、
  safetensors/GGUF 畸形输入变异（截断/改头长/越界偏移/坏魔数 → 必返回错误且不崩溃）、
  线程确定性、端到端玩具权重（合成 `.safetensors` 目录 + 合成波形）转写冒烟。
- `tools/parity_*.py`：仅依赖 Python 标准库（本机无 torch/numpy 时可跑的那部分：
  FFT/Mel 参考、合成玩具权重生成、头解析对照）。装有 torch 时脚本走真实逐层对照路径并在开头自检。
- 真实大模型权重不入库；CI 用合成玩具权重做离线回归（任务书 §七）。

## 10. 阶段验收口径

| 阶段 | 验收（可复现的实测动作） |
|---|---|
| 1 骨架+基础层 | `zig build test` 全绿；四平台/七目标交叉编译命令逐条通过；Mel 与 Python 参考误差 <1e-4（同口径参考实现） |
| 2 Whisper | HF whisper-tiny 目录端到端转写一致性 + GGUF 量化路径 + 线程确定性（缺真实权重时以玩具权重冒烟替代并在报告明示） |
| 3 Cohere | nano 目录逐层对齐 + 中英文/`verbatim`/`clean`（同上口径明示） |
| 4 Qwen3-ASR | 0.6B 目录逐项验证三易错点 + `<asr_text>` 提取（同上） |
| 5 优化与全平台 | RTF/峰值内存基准报告、浏览器 WASM 最小转写页可加载 |

> 诚实标注：阶段 2–4 的“与官方权重逐层数值一致”必须在有真实权重（或等价玩具权重）时
> 才能宣称。本仓库在没有真实大权重的情况下交付的是配置驱动、结构完整、可运行的代码路径
> 与合成权重回归测试；任何报告都不得把玩具冒烟说成官方权重 parity 通过。

### 本机实测记录（2026-12-09，Zig 0.17.1，Apple M5 Pro）

- `zig build test`：17/17 通过（14 单元 + 3 集成：玩具 Whisper 端到端、120 次字节变异不崩溃、C ABI 内存路径）。
- 七目标交叉编译（ReleaseFast）全部退出 0：`x86_64-windows-gnu`、`aarch64-macos`、
  `x86_64-macos`、`x86_64-linux-musl`、`aarch64-linux-musl`、`wasm32-freestanding`、
  `wasm32-wasi`；另 `wasm32-freestanding -Dcpu=baseline+simd128` 通过。
- Mel 数值对照（Python f64 参考）：`max_abs_err=1.8e-04`（f32 FFT 舍入量级，脚本容差 1e-3）。
- GGUF 闭环：safetensors→`quantize --f32` GGUF 转写输出与 safetensors 路径逐字节一致；
  Q8_0 路径可运行（玩具权重下 token 与 F32 相同）。产物尺寸：Windows exe≈1.15 MiB、
  musl 静态 exe≈5.8 MiB、freestanding wasm≈1.6 MiB、wasi exe≈2.6 MiB。
- C ABI 消费者实测：C（clang）、Python ctypes、Go cgo 三种宿主均编译运行通过；
  `.dylib/.so/.wasm` 导出符号齐全（`nm` 核查）。
- 玩具转写耗时（1 秒正弦、d_model=16 玩具、含 3000 帧补齐）：约 1.55 s/次（仅代码路径冒烟，
  不代表真实 whisper-tiny 的 RTF）；`mel-dump` 1 秒音频约 4 ms。
