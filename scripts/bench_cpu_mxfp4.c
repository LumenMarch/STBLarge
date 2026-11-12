// CPU MXFP4 GEMV throughput on expert-sized matrices: how many GB/s of expert weights the cores can
// multiply while the GPU is idle (or busy with its own kernels, started separately).
//
// usage: bench_cpu_mxfp4 [threads ...]   (run alone on the machine; allocates about 1.6 GB)
// Weights: 128 experts of gate + up (4608 rows x 5120) as e2m1 nibbles (rows x 2560 bytes) plus one
// e8m0 scale per 32 (rows x 160 bytes), rotated so nothing stays in cache. Each thread takes a share of
// an expert's rows: per 32-block, NEON table lookup of the nibbles to int8 (2 x e2m1), widened to f32
// and multiplied into f32 accumulators with x, then scaled. Prints GB/s of weights + scales per thread
// count (threads pinned to the X925 cores 5-9, 15-19 first, then the A725 cores 0-4, 10-14).
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K 5120
#define ROWS 4608
#define EXPERTS 128
#define NB (K / 32)

static uint8_t *w, *sc;
static float x[K], y[ROWS];
static int nthreads, cur_expert;
static pthread_barrier_t bar;
static volatile int stop;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static const int8_t lut2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static void rows(int e, int r0, int r1) {
    const int8x16_t lut = vld1q_s8(lut2);
    const uint8_t *we = w + (size_t)e * ROWS * (K / 2), *se = sc + (size_t)e * ROWS * NB;
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = we + (size_t)r * (K / 2), *sr = se + (size_t)r * NB;
        float acc = 0.f;
        for (int b = 0; b < NB; b++) {
            const uint8x16_t q = vld1q_u8(wr + b * 16);
            const int8x16_t lo = vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(15)));
            const int8x16_t hi = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
            const int8x16x2_t z = vzipq_s8(lo, hi);  // element order 2i, 2i+1
            const float *xb = x + b * 32;
            float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
            for (int h = 0; h < 2; h++) {
                const int16x8_t s0 = vmovl_s8(vget_low_s8(z.val[h])), s1 = vmovl_s8(vget_high_s8(z.val[h]));
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vld1q_f32(xb + h * 16));
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vld1q_f32(xb + h * 16 + 4));
                a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vld1q_f32(xb + h * 16 + 8));
                a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vld1q_f32(xb + h * 16 + 12));
            }
            uint32_t bits = (uint32_t)sr[b] << 23;  // 2^(e - 127)
            float s;
            memcpy(&s, &bits, 4);
            acc += vaddvq_f32(vaddq_f32(a0, a1)) * s * .5f;
        }
        y[r] = acc;
    }
}

static void *worker(void *arg) {
    static const int order[20] = {5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 0, 1, 2, 3, 4, 10, 11, 12, 13, 14};
    const int t = (int)(intptr_t)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(order[t % 20], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    for (;;) {
        pthread_barrier_wait(&bar);
        if (stop) return NULL;
        const int per = (ROWS + nthreads - 1) / nthreads;
        rows(cur_expert, t * per, (t + 1) * per < ROWS ? (t + 1) * per : ROWS);
        pthread_barrier_wait(&bar);
    }
}

int main(int argc, char **argv) {
    const size_t wb = (size_t)EXPERTS * ROWS * (K / 2), sb = (size_t)EXPERTS * ROWS * NB;
    w = aligned_alloc(64, wb), sc = aligned_alloc(64, sb);
    for (size_t i = 0; i < wb; i++) w[i] = (uint8_t)(i * 2654435761u >> 13);
    for (size_t i = 0; i < sb; i++) sc[i] = 120 + (i % 8);
    for (int i = 0; i < K; i++) x[i] = (float)((i * 37) % 17 - 8) / 8;
    const int defaults[] = {1, 5, 10, 15, 20};
    const int nt = argc > 1 ? argc - 1 : 5;
    for (int c = 0; c < nt; c++) {
        nthreads = argc > 1 ? atoi(argv[c + 1]) : defaults[c];
        pthread_barrier_init(&bar, NULL, nthreads + 1);
        pthread_t th[64];
        stop = 0;
        for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, worker, (void *)(intptr_t)t);
        double best = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            const double t0 = now();
            for (int e = 0; e < EXPERTS; e++) {
                cur_expert = e;
                pthread_barrier_wait(&bar);
                pthread_barrier_wait(&bar);
            }
            const double dt = now() - t0;
            if (dt < best) best = dt;
        }
        stop = 1;
        pthread_barrier_wait(&bar);
        for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
        pthread_barrier_destroy(&bar);
        printf("threads %2d: %.1f GB/s, %.3f ms per expert gate+up (%.1f MB), y[7] %.3f\n", nthreads,
               (wb + sb) / best / 1e9, best / EXPERTS * 1e3, (double)(ROWS * (K / 2) + ROWS * NB) / 1e6, y[7]);
        fflush(stdout);
    }
    return 0;
}
