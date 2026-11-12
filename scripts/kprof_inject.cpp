// GPU timeline without nsys (which the stb sandbox cannot run): a CUPTI injection library. With
// CUDA_INJECTION64_PATH=libkprof.so and KPROF_OUT=FILE, every kernel, memcpy and memset of the process is
// written to FILE as "K|C|S start_ns end_ns stream name-or-bytes" lines when the process exits. KPROF_API=1 also writes
// every CUDA runtime call as "R start_ns end_ns thread correlation cbid" and each kernel / copy / memset again as
// "Q start_ns end_ns stream correlation", so that a GPU event can be joined to the host call that queued it.
// KPROF_GRID=FILE also writes every kernel as "start_ns end_ns stream gridX gridY gridZ" lines to FILE.
// Build: g++ -O2 -shared -fPIC -o libkprof.so kprof_inject.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lcupti
#include <cupti.h>

#include <cstdio>
#include <cstdlib>

static FILE *out, *grid;
static bool api;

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
            if (api) fprintf(out, "Q %llu %llu %u %u\n", (unsigned long long)k->start, (unsigned long long)k->end, k->streamId, k->correlationId);
            if (grid) fprintf(grid, "%llu %llu %u %d %d %d\n", (unsigned long long)k->start, (unsigned long long)k->end, k->streamId, k->gridX, k->gridY, k->gridZ);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            const auto *c = (const CUpti_ActivityMemcpy6 *)r;
            fprintf(out, "C %llu %llu %u %llu\n", (unsigned long long)c->start, (unsigned long long)c->end, c->streamId,
                    (unsigned long long)c->bytes);
            if (api) fprintf(out, "Q %llu %llu %u %u\n", (unsigned long long)c->start, (unsigned long long)c->end, c->streamId, c->correlationId);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            const auto *s = (const CUpti_ActivityMemset4 *)r;
            fprintf(out, "S %llu %llu %u %llu\n", (unsigned long long)s->start, (unsigned long long)s->end, s->streamId,
                    (unsigned long long)s->bytes);
            if (api) fprintf(out, "Q %llu %llu %u %u\n", (unsigned long long)s->start, (unsigned long long)s->end, s->streamId, s->correlationId);
        } else if (r->kind == CUPTI_ACTIVITY_KIND_RUNTIME) {
            const auto *a = (const CUpti_ActivityAPI *)r;
            fprintf(out, "R %llu %llu %u %u %u\n", (unsigned long long)a->start, (unsigned long long)a->end, a->threadId,
                    a->correlationId, (unsigned)a->cbid);
        }
    }
    free(buf);
}

static void at_exit() {
    cuptiActivityFlushAll(1);
    fclose(out);
    if (grid) fclose(grid);
}

extern "C" int InitializeInjection(void) {
    const char *path = getenv("KPROF_OUT");
    if (!path || !(out = fopen(path, "w"))) return 0;
    cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    const char *ap = getenv("KPROF_API");
    if ((api = ap && ap[0] && atoi(ap))) cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
    if (const char *g = getenv("KPROF_GRID"); g && g[0]) grid = fopen(g, "w");
    atexit(at_exit);
    return 1;
}
