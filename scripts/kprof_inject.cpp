// GPU timeline without nsys (which the stb sandbox cannot run): a CUPTI injection library. With
// CUDA_INJECTION64_PATH=libkprof.so and KPROF_OUT=FILE, every kernel, memcpy and memset of the process is
// written to FILE as "K|C|S start_ns end_ns stream name-or-bytes" lines when the process exits.
// Build: g++ -O2 -shared -fPIC -o libkprof.so kprof_inject.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcupti
#include <cupti.h>

#include <cstdio>
#include <cstdlib>

static FILE *out;

static void CUPTIAPI buffer_requested(uint8_t **buf, size_t *size, size_t *max_records) {
    *size = 16 << 20;
    *buf = (uint8_t *)aligned_alloc(8, *size);
    *max_records = 0;
}

static void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t *buf, size_t, size_t valid) {
    CUpti_Activity *r = nullptr;
    while (cuptiActivityGetNextRecord(buf, valid, &r) == CUPTI_SUCCESS) {
        if (r->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            const auto *k = (const CUpti_ActivityKernel10 *)r;
            fprintf(out, "K %llu %llu %u %s\n", (unsigned long long)k->start, (unsigned long long)k->end, k->streamId, k->name);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto *c = (const CUpti_ActivityMemcpy6 *)r;
            fprintf(out, "C %llu %llu %u %llu\n", (unsigned long long)c->start, (unsigned long long)c->end, c->streamId,
                    (unsigned long long)c->bytes);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            const auto *s = (const CUpti_ActivityMemset4 *)r;
            fprintf(out, "S %llu %llu %u %llu\n", (unsigned long long)s->start, (unsigned long long)s->end, s->streamId,
                    (unsigned long long)s->bytes);
        }
    }
    free(buf);
}

static void at_exit() {
    cuptiActivityFlushAll(1);
    fclose(out);
}

extern "C" int InitializeInjection(void) {
    const char *path = getenv("KPROF_OUT");
    if (!path || !(out = fopen(path, "w"))) return 0;
    cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    atexit(at_exit);
    return 1;
}
