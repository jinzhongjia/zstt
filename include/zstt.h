#ifndef ZSTT_H
#define ZSTT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 纯 Zig 离线语音转文字引擎 zstt —— 稳定 C ABI（见 docs/DESIGN.md）
 *
 * 模型以 Hugging Face 原生目录形式加载（safetensors + config.json + tokenizer），
 * 或单个标准 GGUF 文件。所有权重文件均按不可信输入校验，畸形文件返回非零错误码。
 */

typedef struct zstt_engine zstt_engine;

#define ZSTT_OK 0
#define ZSTT_ERR_INVALID_ARGUMENT 1
#define ZSTT_ERR_IO 2
#define ZSTT_ERR_UNSUPPORTED_FORMAT 3
#define ZSTT_ERR_CORRUPT_MODEL 4
#define ZSTT_ERR_MODEL_NOT_FOUND 5
#define ZSTT_ERR_OUT_OF_MEMORY 6
#define ZSTT_ERR_MISSING_SPECIAL_TOKEN 7
#define ZSTT_ERR_INTERNAL 8

/* 线程数：0 = 自动（按 CPU 核数），1 = 单线程（结果与多线程逐位一致） */
typedef struct zstt_options {
    uint32_t threads;
    int32_t  max_new_tokens;   /* <=0 表示用模型默认上限 */
    float    repetition_penalty; /* 1.0 = 不惩罚 */
} zstt_options;

const char* zstt_version(void);

/* 从 HF 目录加载；也可直接传单个 .gguf 文件路径 */
int32_t zstt_engine_create(const char* model_path, zstt_engine** out_engine);
int32_t zstt_engine_create_with_options(const char* model_path,
                                        const zstt_options* options,
                                        zstt_engine** out_engine);
void zstt_engine_destroy(zstt_engine* engine);

/* 转写 16kHz 单声道 f32 PCM；成功后 *out_text 的所有权转移给调用方，
 * 必须恰调用一次 zstt_free_text 释放（引擎不保留该指针，destroy 不释放它）。 */
int32_t zstt_transcribe_pcm(zstt_engine* engine,
                            const float* samples, size_t sample_count,
                            uint32_t sample_rate,
                            char** out_text);
void zstt_free_text(char* text);

/* 内存路径（WASM 浏览器 / 嵌入式宿主）：三个字节块分别为 config.json、
 * 单文件 model.safetensors、tokenizer.json；字节内容必须在 engine 存活期间保持有效，
 * 或拷贝进 zstt_alloc 分配的内存并在 destroy 后 zstt_free。 */
int32_t zstt_engine_create_from_memory(
    const uint8_t* config_json, size_t config_len,
    const uint8_t* safetensors, size_t safetensors_len,
    const uint8_t* tokenizer_json, size_t tokenizer_len,
    zstt_engine** out_engine);

/* 供 WASM/嵌入式宿主在引擎地址空间内分配缓冲（与 zstt_free 配对）。 */
void* zstt_alloc(size_t n);
void zstt_free(void* ptr, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* ZSTT_H */
