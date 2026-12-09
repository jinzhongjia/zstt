# zstt — 纯 Zig 跨平台离线语音转文字引擎

用原生纯 Zig（零第三方推理依赖）统一支持 **Whisper**、**Cohere Transcribe 2.0**、
**Qwen3-ASR** 三个模型家族，直接加载 Hugging Face 原生目录（`.safetensors` +
`config.json` + tokenizer）或标准 **GGUF**，并交叉编译到
**Windows / macOS / Linux（musl 全静态）/ WebAssembly**。

## 快速开始

```sh
zig build test                                   # 全部单测（加载器/前端/内核/模型/集成）
zig build -Doptimize=ReleaseFast                 # 本机 CLI + C ABI 动态库
./zig-out/bin/zstt transcribe --model <HF模型目录> --audio <16k.wav>
./zig-out/bin/zstt inspect --model <HF模型目录或.gguf>
./zig-out/bin/zstt quantize --model <HF模型目录> --out model.gguf
./zig-out/bin/zstt mel-dump --audio <wav>        # 前端调试/数值对照输出
```

四平台构建（任务书指定目标全部验证）：

```sh
zig build -Dtarget=x86_64-windows-gnu
zig build -Dtarget=aarch64-macos
zig build -Dtarget=x86_64-macos
zig build -Dtarget=x86_64-linux-musl
zig build -Dtarget=aarch64-linux-musl            # 全静态单二进制
zig build -Dtarget=wasm32-freestanding           # 浏览器库 zig-out/lib/zstt.wasm
zig build -Dtarget=wasm32-wasi                   # CLI/Node zig-out/bin/zstt.wasm
```

## C ABI（供其他语言引用）

稳定接口见 [`include/zstt.h`](include/zstt.h)：`zstt_engine_create(_with_options)`、
`zstt_engine_create_from_memory`（WASM/嵌入式）、`zstt_transcribe_pcm`、
`zstt_free_text`、`zstt_engine_destroy`、`zstt_version`、`zstt_alloc`/`zstt_free`。

```c
#include "zstt.h"
zstt_engine* eng = NULL;
if (zstt_engine_create("model-dir", &eng) != ZSTT_OK) return 1;
char* text = NULL;
if (zstt_transcribe_pcm(eng, samples, n, 16000, &text) == ZSTT_OK) {
    printf("%s\n", text);
    zstt_free_text(text);
}
zstt_engine_destroy(eng);
```

已验证的消费者示例（全部实际编译运行通过）：

| 语言 | 示例 | 验证方式 |
|---|---|---|
| C | [`examples/c/smoke.c`](examples/c/smoke.c) | `cc -Iinclude examples/c/smoke.c -Lzig-out/lib -lzstt` |
| Python | [`examples/python/ctypes_smoke.py`](examples/python/ctypes_smoke.py) | `python3 examples/python/ctypes_smoke.py`（ctypes） |
| Go | [`examples/go/main.go`](examples/go/main.go) | cgo，`go run main.go` |
| Rust | [`examples/rust/README.md`](examples/rust/README.md) | 手写 `extern "C"` 声明 + `build.rs` 链接 |

错误码非零且不崩溃地返回（畸形权重按不可信输入在加载期完整校验）。

## 与 sherpa-onnx 对标的定位

目标：**在部署形态与关键指标上超过 sherpa-onnx**。当前阶段的诚实对照：

| 维度 | zstt | sherpa-onnx | 说明 |
|---|---|---|---|
| 运行时依赖 | 核心库零 libc、单二进制（Linux musl 全静态） | 依赖 ONNX Runtime 等原生库 | zstt 在分发与交叉编译上更简单 |
| 启动与内存 | mmap 零拷贝直读权重、Arena 工作区 | ONNX 运行时图优化成熟 | 阶段 5 用同机基准报告实测对比 |
| WASM | freestanding 浏览器库 + wasi CLI | 有 WASM 构建 | 两者均可浏览器运行 |
| 安全 | 权重全校验、畸形输入不 panic（有变异测试） | 以模型文件可信为前提 | zstt 的明确差异点 |
| 模型生态 | Whisper/Cohere/Qwen3-ASR 三家族统一引擎（进行中） | Zipformer/Paraformer 流式、TTS、VAD、说话人、关键词等完整生态 | **sherpa-onnx 生态仍领先**，zstt 按阶段补齐流式/VAD 等能力 |
| 绑定 | C ABI + Zig 原生模块 | C++/C/Java/JS/Python/Go/Rust/C# 等官方绑定 | zstt 先以 C ABI 覆盖主流 FFI |

结论口径：不宣称全面超越。以「零依赖单二进制 + 安全校验 + 确定性 + 四平台」
为差异点，模型广度与流式能力按 `docs/DESIGN.md` 的阶段计划逐项追平。

## 文档与测试

- 架构与张量规范：[`docs/DESIGN.md`](docs/DESIGN.md)
- 数值对照（纯标准库）：`python3 tools/parity_mel.py`、`tools/parity_loader.py`
- 玩具权重端到端回归：`zig build test`（真实大模型权重不入仓）

版本基线：Zig **0.17.1**（API 已严格按此版本适配）。
