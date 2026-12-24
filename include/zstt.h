#ifndef ZSTT_H
#define ZSTT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct zstt_engine zstt_engine;
typedef struct zstt_stream zstt_stream;

#define ZSTT_OK 0
#define ZSTT_ERR_INVALID_ARGUMENT 1
#define ZSTT_ERR_IO 2
#define ZSTT_ERR_UNSUPPORTED_FORMAT 3
#define ZSTT_ERR_CORRUPT_MODEL 4
#define ZSTT_ERR_MODEL_NOT_FOUND 5
#define ZSTT_ERR_OUT_OF_MEMORY 6
#define ZSTT_ERR_MISSING_SPECIAL_TOKEN 7
#define ZSTT_ERR_INTERNAL 8

typedef struct zstt_options {
    uint32_t threads;
    int32_t  max_new_tokens;
    float    repetition_penalty;
} zstt_options;

const char* zstt_version(void);

int32_t zstt_engine_create(const char* model_path, zstt_engine** out_engine);
int32_t zstt_engine_create_with_options(const char* model_path,
                                        const zstt_options* options,
                                        zstt_engine** out_engine);
void zstt_engine_destroy(zstt_engine* engine);

/* On success, *out_text ownership transfers to the caller; release it exactly once with zstt_free_text. */
int32_t zstt_transcribe_pcm(zstt_engine* engine,
                            const float* samples, size_t sample_count,
                            uint32_t sample_rate,
                            char** out_text);
void zstt_free_text(char* text);

/* Incremental Moonshine Streaming API. The stream accepts only 16 kHz mono
 * float PCM. Feed is incremental; partial/finalize decode the audio fed so
 * far. Audio is split into segments of at most 30 s at the quietest point of
 * the last 10 s, as offline transcription does; once a segment is cut its text
 * is committed and later partial results no longer revise it. Stream length
 * is not limited, and each partial costs at most one segment's decode. The
 * stream buffers up to 35 s before cutting (offline's minimum-tail rule needs
 * the total length), and a cut re-encodes the segment inside that feed or
 * finalize call, so that call takes longer than its neighbours.
 * zstt_stream_create returns ZSTT_ERR_UNSUPPORTED_FORMAT for engines loaded
 * from GGUF/zpack, for models that are not Moonshine Streaming, and for
 * Moonshine Streaming layouts the shared Moonshine model cannot describe
 * (for example encoder and decoder of different widths, as in the small and
 * medium checkpoints). Feeding a finalized stream returns
 * ZSTT_ERR_INVALID_ARGUMENT. If feed or finalize fails, the stream is no
 * longer usable: every later feed/partial/finalize returns
 * ZSTT_ERR_INVALID_ARGUMENT, so destroy it. Destroy the stream before its
 * parent engine. On success, output text ownership transfers to the caller;
 * release it with zstt_free_text. */
int32_t zstt_stream_create(zstt_engine* engine, zstt_stream** out_stream);
void zstt_stream_destroy(zstt_stream* stream);
int32_t zstt_stream_feed_pcm(zstt_stream* stream,
                             const float* samples, size_t sample_count,
                             uint32_t sample_rate);
int32_t zstt_stream_partial(zstt_stream* stream, char** out_text);
int32_t zstt_stream_finalize(zstt_stream* stream, char** out_text);

int32_t zstt_engine_create_from_memory(
    const uint8_t* config_json, size_t config_len,
    const uint8_t* safetensors, size_t safetensors_len,
    const uint8_t* tokenizer_json, size_t tokenizer_len,
    zstt_engine** out_engine);

void* zstt_alloc(size_t n);
void zstt_free(void* ptr, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* ZSTT_H */
