/* Incremental (streaming) transcription with the zstt C ABI.
 *
 * Only Moonshine Streaming (e.g. moonshine-streaming-tiny) supports
 * zstt_stream_*; other models return ZSTT_ERR_UNSUPPORTED_FORMAT.
 *
 * Input is raw little-endian float32 mono PCM at 16 kHz. Make one with:
 *   ffmpeg -i in.wav -ac 1 -ar 16000 -f f32le audio.f32
 *
 * Build (after `zig build -Dbuild-lib`):
 *   cc -Iinclude examples/c/stream.c -Lzig-out/lib -lzstt \
 *      -Wl,-rpath,$PWD/zig-out/lib -o zstt_stream
 * Run:
 *   ./zstt_stream <model-dir> audio.f32
 */
#include "zstt.h"
#include <stdio.h>
#include <stdlib.h>

#define CHUNK 8000 /* 0.5 s at 16 kHz */

static int check(int32_t rc, const char* what) {
    if (rc != ZSTT_OK) {
        fprintf(stderr, "%s failed: rc=%d\n", what, rc);
        return 0;
    }
    return 1;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <model-dir> <audio.f32>\n", argv[0]);
        return 2;
    }

    FILE* f = fopen(argv[2], "rb");
    if (!f) { perror("open audio"); return 1; }
    float buf[CHUNK];

    zstt_engine* eng = NULL;
    zstt_stream* st = NULL;
    int ret = 1;
    if (!check(zstt_engine_create(argv[1], &eng), "engine_create")) goto done;
    if (!check(zstt_stream_create(eng, &st), "stream_create")) goto done;

    size_t n;
    while ((n = fread(buf, sizeof(float), CHUNK, f)) > 0) {
        if (!check(zstt_stream_feed_pcm(st, buf, n, 16000), "feed_pcm")) goto done;
        char* partial = NULL;
        if (!check(zstt_stream_partial(st, &partial), "partial")) goto done;
        printf("partial: %s\n", partial);
        zstt_free_text(partial);
    }

    char* text = NULL;
    if (!check(zstt_stream_finalize(st, &text), "finalize")) goto done;
    printf("final: %s\n", text);
    zstt_free_text(text);
    ret = 0;

done:
    fclose(f);
    if (st) zstt_stream_destroy(st); /* destroy the stream before the engine */
    if (eng) zstt_engine_destroy(eng);
    return ret;
}
