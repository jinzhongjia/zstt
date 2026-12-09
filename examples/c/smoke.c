/* zstt C ABI 消费者冒烟测试：cc -Iinclude examples/c/smoke.c -Lzig-out/lib -lzstt -Wl,-rpath,zig-out/lib -o /tmp/zstt_c_smoke && /tmp/zstt_c_smoke */
#include "zstt.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    const char* v = zstt_version();
    printf("version: %s\n", v);
    if (!v || strcmp(v, "0.1.0") != 0) { fprintf(stderr, "bad version\n"); return 1; }

    /* 不存在的路径应返回错误码而非崩溃 */
    zstt_engine* eng = NULL;
    int32_t rc = zstt_engine_create("/nonexistent/zstt-model-dir", &eng);
    printf("create(bad path) rc=%d\n", rc);
    if (rc == ZSTT_OK) { fprintf(stderr, "expected error\n"); return 1; }

    /* 畸形内存权重应返回错误码 */
    const unsigned char garbage[] = "not a safetensors file at all........";
    const unsigned char cfg[] = "{}";
    const unsigned char tok[] = "{}";
    rc = zstt_engine_create_from_memory(cfg, sizeof(cfg) - 1, garbage, sizeof(garbage) - 1,
                                        tok, sizeof(tok) - 1, &eng);
    printf("create_from_memory(garbage) rc=%d\n", rc);
    if (rc == ZSTT_OK) { fprintf(stderr, "expected error\n"); return 1; }

    zstt_engine_destroy(NULL); /* 空安全 */
    zstt_free_text(NULL);
    void* p = zstt_alloc(64);
    if (!p) { fprintf(stderr, "zstt_alloc failed\n"); return 1; }
    memset(p, 0, 64);
    zstt_free(p, 64);
    printf("C ABI smoke OK\n");
    return 0;
}
