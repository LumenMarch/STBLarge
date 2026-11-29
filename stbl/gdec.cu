// STBL_GDEC's GPU side, second version (on by default with an x64 directory, STBL_GDEC_AUTO; core/gdec_store.cu is the engine side): x64 pieces (core/entx_format.h: 32
// sub-blocks of 64 code streams, interleaved by 32-value groups) decoded by a kernel straight into their cache slots. A compile
// unit of its own, linked after every other one but stbl/gdec_cpu.cpp (stbl/Makefile), so that the code before keeps its place;
// the engine reaches it through the C functions stbl_gdec_* below.
// A warp decodes 32 streams of a sub-block (32 groups of 32 values each, a step's 32 lanes reading 512 consecutive raw-plane bytes
// and writing 1 KiB): the microbenchmark's x_warp<64, FP8> (notes scripts/lossless/gdec-1127/src/gdbench.cu, its configurations
// "S64-xq" / "S64-xt"; the work of core/gdec_core.h's x_init / x_dec / x_put as is, md5 46f97156), checked byte for byte against
// the CPU decode there. A piece is 64 warp tasks; a block of TPB threads takes TPB / 32 of them a round (a "block task", all of one
// piece, its code table copied into shared memory first), the launch's block tasks strided over min(block tasks, SMs) blocks.
// Inputs are the reader's pinned stages (device-addressable), outputs the cache slots; the kernel reads no host memory but its
// pieces' coded bytes (no flags, no polling). Launches go round the decode streams (the lowest priority).
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>

#include "core/ent_format.h"
#include "core/gdec_api.h"
#include "core/gdec_core.h"
#include "core/gdec_gt.h"
#include "core/p7c_core.h"

namespace {

constexpr int kMaxBatch = 64, kS = 64, kStreams = 32;  // pieces a launch (the kernel's parameter block); x64; decode streams at most
constexpr int kTpb[3] = {256, 512, 1024};

struct GdecArgs {
    const uint8_t *in[kMaxBatch];
    uint8_t *out[kMaxBatch];
    uint32_t table[kMaxBatch];
    uint8_t lgk[kMaxBatch];
    const uint32_t *gt;  // the decode tables (2048 words each, gd::gt_aug form), on the device
    int n;
};

// gdbench.cu's x_warp<S, 0> (FP8), as is.
template <int S>
__device__ __forceinline__ void x_warp_fp8(const gd::PieceDesc &d, const uint32_t *gt, uint32_t part, uint32_t lane) {
    constexpr uint32_t G = gd::kSub / S / 32;
    gd::XLane x;
    gd::x_init<S>(x, d, part, lane);
    for (uint32_t g = 0; g < G; g++) {
        uint32_t rw[4], fw[8], cb = 0;
        gd::x_dec<S, 0>(x, d, gt, g, rw, fw, cb);
        gd::x_put<0>(x, d, rw, fw, cb, 0, 0);
    }
}

template <int TPB>
__global__ void __launch_bounds__(TPB, 1) gdec_kx(const GdecArgs a) {
    __shared__ uint32_t sgt[2048];
    constexpr int W = TPB / 32, CH = kS / W;  // warps a block; block tasks a piece
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int u = blockIdx.x; u < a.n * CH; u += gridDim.x) {
        const int p = u / CH;
        __syncthreads();  // the previous round's table is no longer read
        for (int i = threadIdx.x; i < 2048; i += TPB) sgt[i] = a.gt[(size_t)a.table[p] * 2048 + i];
        __syncthreads();
        gd::PieceDesc d{};
        d.in = a.in[p], d.out = a.out[p], d.lgk = a.lgk[p];
        x_warp_fp8<kS>(d, sgt, (uint32_t)(u % CH) * W + w, lane);
    }
}

// STBL_GDEC_P7 (on by default with an x64 directory, STBL_GDEC_AUTO; core/p7c_core.h): the 7-bit cache slots. gdec_k7<TPB, 0> decodes x64 pieces straight into their
// matrices' 7-bit arrays (the microbenchmark's "S64-xt-p7": gdbench.cu x_warp<64, 1>, core/gdec_core.h x_dec / x_put<1> with the
// warp's escape prefix by shuffles); gdec_k7<TPB, 1> ("pack") writes the same arrays from pieces the CPU decoded (fp8: their FP8
// bytes in the pinned decode buffer; in: the coded piece, for its sub-block headers), with core/p7c_core.h t_init / t_group in
// place of the stream decode, so both write the same bytes. A piece's arrays: its matrix's region at mb (p7c::lay), rows v0 / k ..
struct GdecArgs7 {
    const uint8_t *in[kMaxBatch];
    const uint8_t *fp8[kMaxBatch];
    uint8_t *mb[kMaxBatch];
    uint32_t table[kMaxBatch], v0[kMaxBatch], rows[kMaxBatch];
    uint8_t lgk[kMaxBatch];
    const uint32_t *gt;
    int n;
};

template <int S, int PACK>
__device__ __forceinline__ void x_warp7(const gd::PieceDesc &d, const uint32_t *gt, const uint8_t *fp8, uint32_t part, uint32_t lane) {
    constexpr uint32_t G = gd::kSub / S / 32;
    gd::XLane x;
    if (PACK) p7c::t_init<S>(x, d.in, part, lane);
    else gd::x_init<S>(x, d, part, lane);
    uint32_t ne = x.ne0;
    for (uint32_t g = 0; g < G; g++) {
        uint32_t rw[4], fw[8], cb = 0, pre = 0, tot = 0;
        const uint32_t n = PACK ? p7c::t_group(x, fp8, d.lgk, rw, fw, cb) : gd::x_dec<S, 1>(x, d, gt, g, rw, fw, cb);
        uint32_t inc = n;
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= (uint32_t)o) inc += y;
        }
        pre = inc - n, tot = __shfl_sync(0xffffffffu, inc, 31);
        gd::x_put<1>(x, d, rw, fw, cb, ne + pre, n);
        ne += tot;
    }
}

template <int TPB, int PACK>
__global__ void __launch_bounds__(TPB, 1) gdec_k7(const GdecArgs7 a) {
    __shared__ uint32_t sgt[PACK ? 1 : 2048];
    constexpr int W = TPB / 32, CH = kS / W;
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int u = blockIdx.x; u < a.n * CH; u += gridDim.x) {
        const int p = u / CH;
        if (!PACK) {
            __syncthreads();
            for (int i = threadIdx.x; i < 2048; i += TPB) sgt[i] = a.gt[(size_t)a.table[p] * 2048 + i];
            __syncthreads();
        }
        const p7c::Lay L = p7c::lay(a.rows[p], 1ull << a.lgk[p], 0, 0);
        gd::PieceDesc d{};
        d.in = a.in[p], d.lgk = a.lgk[p], d.v0 = a.v0[p], d.rows = a.rows[p];
        d.codes = a.mb[p], d.base_out = a.mb[p] + L.base, d.rowoff = (uint32_t *)(a.mb[p] + L.rowoff), d.exc = a.mb[p] + L.exc;
        x_warp7<kS, PACK>(d, sgt, a.fp8[p], (uint32_t)(u % CH) * W + w, lane);
    }
}

cudaError_t launch7(int k, int pack, const GdecArgs7 &a, int blocks, cudaStream_t st) {
    (void)cudaGetLastError();
    if (pack) gdec_k7<256, 1><<<blocks, 256, 0, st>>>(a);
    else
        switch (k) {
            case 0: gdec_k7<256, 0><<<blocks, 256, 0, st>>>(a); break;
            case 1: gdec_k7<512, 0><<<blocks, 512, 0, st>>>(a); break;
            default: gdec_k7<1024, 0><<<blocks, 1024, 0, st>>>(a); break;
        }
    return cudaGetLastError();
}

// The overlap self-test's probe: a GEMV-like read of a buffer by many short blocks (as the engine's expert and dense kernels), on the
// highest priority stream as the main stream is. The store depends on what is read, so the reads stay.
__global__ void __launch_bounds__(256) gdec_probe(const uint4 *w, size_t n4, uint32_t *y) {
    const size_t per = (n4 + gridDim.x - 1) / gridDim.x, b = (size_t)blockIdx.x * per, e = b + per < n4 ? b + per : n4;
    uint32_t acc = 0;
    for (size_t i = b + threadIdx.x; i < e; i += 256) {
        const uint4 v = w[i];
        acc ^= v.x + v.y + v.z + v.w;
    }
    if (acc == 0x9e3779b9u) y[blockIdx.x & 1023] = acc;
}

struct GdecDev {
    cudaStream_t st[kStreams] = {};
    int nst = 0, next = 0;
    uint32_t *gt = nullptr;
    const ent::Table *htab = nullptr;  // the engine's tables (alive while the model is): the self-test's CPU decode
    int ntab = 0, nsm = 0, sms = 0, tpb = 512;
    int ov_sms = 0;  // the overlap's SM count (third version; 0: the idle shape's)
    int k7 = 0, k7_regs = 0;  // STBL_GDEC_P7's GPU decode (gdec_k7<kTpb[k7], 0>) and its registers a thread
};

int tpb_index(int tpb) { return tpb == 256 ? 0 : tpb == 512 ? 1 : tpb == 1024 ? 2 : -1; }

cudaError_t launch(int k, const GdecArgs &a, int blocks, cudaStream_t st) {
    (void)cudaGetLastError();  // (an earlier call's status, e.g. a query's cudaErrorNotReady, is not this launch's)
    switch (k) {
        case 0: gdec_kx<256><<<blocks, 256, 0, st>>>(a); break;
        case 1: gdec_kx<512><<<blocks, 512, 0, st>>>(a); break;
        default: gdec_kx<1024><<<blocks, 1024, 0, st>>>(a); break;
    }
    return cudaGetLastError();
}

int blocks_for(int k, int n, int sms) {
    const int tasks = n * (kS / (kTpb[k] / 32));
    return tasks < sms ? tasks : sms;
}

// A launch of a.n pieces (shape k, sms) checked against the CPU decode of each: 0 same, -1 differs (*which: the piece), else a
// cudaError_t.
int check_shape(GdecDev &g, GdecArgs &a, int m, const uint32_t *len, const uint32_t *knr, int k, int sms, uint8_t *out, uint8_t *want,
                uint8_t *got, uint8_t *tmp, cudaStream_t st, int *which) {
    a.n = m;
    cudaError_t e = cudaMemsetAsync(out, 0, (size_t)m * ent::kPiece, st);
    if (!e) e = launch(k, a, blocks_for(k, m, sms), st);
    if (!e) e = cudaStreamSynchronize(st);
    for (int i = 0; !e && i < m; i++) {
        e = cudaMemcpy(got, out + (size_t)i * ent::kPiece, ent::kPiece, cudaMemcpyDeviceToHost);
        if (!e && (!stbl_entx_decode(a.in[i], len[i], kS, knr[i], g.htab, g.ntab, want, tmp) || memcmp(want, got, ent::kPiece))) {
            *which = i;
            return -1;
        }
    }
    return (int)e;
}

float span(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    return cudaEventElapsedTime(&ms, a, b) == cudaSuccess ? ms : 0;
}

float median(float *r, int n) {
    std::sort(r, r + n);
    return r[n / 2];
}

}  // namespace

extern "C" {

// The context: the code tables (ntab ent::Table) on the device, nstreams decode streams (the lowest priority). nullptr on failure
// (err says why).
void *stbl_gdec_open(const void *tables, int ntab, int nstreams, char *err, int errn) {
    GdecDev *g = new GdecDev;
    int dev = 0, lo = 0, hi = 0;
    g->nst = nstreams < 1 ? 1 : nstreams > kStreams ? kStreams : nstreams;
    cudaError_t e = cudaGetDevice(&dev);
    if (!e) e = cudaDeviceGetAttribute(&g->nsm, cudaDevAttrMultiProcessorCount, dev);
    if (!e) e = cudaDeviceGetStreamPriorityRange(&lo, &hi);
    for (int i = 0; !e && i < g->nst; i++) e = cudaStreamCreateWithPriority(&g->st[i], cudaStreamNonBlocking, lo);  // lo: the least priority
    if (!e) e = cudaMalloc(&g->gt, (size_t)ntab * 2048 * 4);
    if (!e) {
        uint32_t *h = (uint32_t *)malloc((size_t)ntab * 2048 * 4);
        for (int i = 0; h && i < ntab; i++) gdec_build_gt(((const ent::Table *)tables)[i], h + (size_t)i * 2048);
        e = h ? cudaMemcpy(g->gt, h, (size_t)ntab * 2048 * 4, cudaMemcpyHostToDevice) : cudaErrorMemoryAllocation;
        free(h);
    }
    if (e) {
        snprintf(err, errn, "set-up failed: %s", cudaGetErrorString(e));
        for (int i = 0; i < g->nst; i++)
            if (g->st[i]) cudaStreamDestroy(g->st[i]);
        cudaFree(g->gt);
        delete g;
        return nullptr;
    }
    g->ntab = ntab, g->htab = (const ent::Table *)tables, g->sms = g->nsm;
    // STBL_GDEC_P7's GPU decode: the most threads a block whose build needs no more local memory than the 256-thread one's (its
    // registers capped lower would spill)
    cudaFuncAttributes fa[3] = {};
    const void *k7[3] = {(const void *)gdec_k7<256, 0>, (const void *)gdec_k7<512, 0>, (const void *)gdec_k7<1024, 0>};
    bool fa_ok = true;
    for (int k = 0; k < 3; k++) fa_ok = fa_ok && !cudaFuncGetAttributes(&fa[k], k7[k]);
    for (int k = 2; fa_ok && k > 0 && !g->k7; k--)
        if (fa[k].localSizeBytes <= fa[0].localSizeBytes) g->k7 = k;
    g->k7_regs = fa[g->k7].numRegs;
    return g;
}

// STBL_GDEC_P7's GPU decode: its threads a block (and *regs, its registers a thread).
int stbl_gdec_k7(void *ctx, int *regs) {
    const GdecDev &g = *(GdecDev *)ctx;
    *regs = g.k7_regs;
    return kTpb[g.k7];
}

// The device address of pinned host memory (nullptr when it has none).
const uint8_t *stbl_gdec_devptr(const void *host) {
    void *d = nullptr;
    return cudaHostGetDevicePointer(&d, const_cast<void *>(host), 0) == cudaSuccess ? (const uint8_t *)d : nullptr;
}

void stbl_gdec_info(void *ctx, int *nsm, int *tpb, int *sms, int *nstreams) {
    const GdecDev &g = *(GdecDev *)ctx;
    *nsm = g.nsm, *tpb = g.tpb, *sms = g.sms, *nstreams = g.nst;
}

// The load's self-test: n x64 pieces (path, offset, coded bytes, rows a sub-block nr, log2 of the row length) read once, decoded on
// the GPU at every block shape (threads 256 / 512 / 1024 x SMs a launch SMs / 4, / 2, all; tpb / sms > 0: only those) and compared
// with the CPU decode byte for byte; each shape timed (the median of 3) at a launch of 1 piece and of kl pieces (the pieces repeated,
// the outputs shared by a piece's copies). Picks the least t1 + tl (within 3%: fewer SMs, then fewer threads). 1 on success (t, the
// context's shape), 0 on failure (err says why). Pieces that are not 2 MiB coded x64 pieces are skipped.
// ov (third version): then, at the picked threads a block and at each SM count of {SMs / 8, / 4, / 2} (ov_sms > 0: only it), the
// pieces decoded alone and compared, and decode launches (3 of 1 piece, then up to 16 of kl pieces) queued beside a run of the
// probe on a stream of the highest priority: their kernel times (the medians: to1, top = kl's / kl), the probe's extra time over its
// run alone per ms of their kernel time (d) and how far they ran past the probe (tail). The overlap's SM count is the least to1 +
// top x d (within 3%: fewer SMs).
int stbl_gdec_selftest(void *ctx, int n, const char *const *paths, const uint64_t *offs, const uint32_t *lens, const uint32_t *nr, const uint32_t *lgk,
                       int kl, int tpb, int sms, GdecTest *t, int ov, int ov_sms, GdecOvTest *o, char *err, int errn) {
    GdecDev &g = *(GdecDev *)ctx;
    memset(t, 0, sizeof *t);
    memset(o, 0, sizeof *o);
    kl = kl < 1 ? 1 : kl > kMaxBatch ? kMaxBatch : kl;
    if (n <= 0 || n > kMaxBatch) {
        snprintf(err, errn, "self-test: %d coded pieces found", n);
        return 0;
    }
    uint8_t *in = nullptr, *out = nullptr;
    const size_t stride = (size_t)ent::kPiece + 8192;
    cudaError_t e = cudaMallocHost(&in, (size_t)n * stride);
    if (!e) e = cudaMalloc(&out, (size_t)n * ent::kPiece);
    int m = 0, src[kMaxBatch];  // the pieces kept and their place in paths
    uint32_t len[kMaxBatch], knr[kMaxBatch];
    uint8_t klgk[kMaxBatch];
    for (int i = 0; !e && i < n; i++) {
        uint8_t *at = in + (size_t)m * stride;
        const int fd = open(paths[i], O_RDONLY);
        const bool rd = fd >= 0 && pread(fd, at, lens[i], (off_t)offs[i]) == (ssize_t)lens[i];
        if (fd >= 0) posix_fadvise(fd, (off_t)offs[i], ((off_t)lens[i] + 4095) / 4096 * 4096, POSIX_FADV_DONTNEED), close(fd);
        if (!rd) {
            snprintf(err, errn, "self-test: %s at %llu cannot be read", paths[i], (unsigned long long)offs[i]);
            cudaFreeHost(in), cudaFree(out);
            return 0;
        }
        ent::PieceHdr h;
        if (stbl_entx_header(at, lens[i], kS, nr[i], &h) && h.n == ent::kPiece && h.table < (uint32_t)g.ntab)
            len[m] = lens[i], knr[m] = nr[i], klgk[m] = (uint8_t)lgk[i], src[m++] = i;
    }
    if (e || !m) {
        if (e) snprintf(err, errn, "self-test: %s", cudaGetErrorString(e));
        else snprintf(err, errn, "self-test: none of the %d pieces read is a 2 MiB coded x64 piece", n);
        cudaFreeHost(in), cudaFree(out);
        return 0;
    }
    t->pieces = m, t->kl = kl;
    GdecArgs a;
    memset(&a, 0, sizeof a);
    a.gt = g.gt;
    for (int j = 0; j < kMaxBatch; j++) {
        const int i = j % m;
        a.in[j] = in + (size_t)i * stride, a.out[j] = out + (size_t)i * ent::kPiece, a.lgk[j] = klgk[i];
        a.table[j] = ((const ent::PieceHdr *)a.in[j])->table;
    }
    uint8_t *want = (uint8_t *)malloc(ent::kPiece), *got = (uint8_t *)malloc(ent::kPiece), *tmp = (uint8_t *)malloc(ent::kSubVals + 16);
    if (!want || !got || !tmp) e = cudaErrorMemoryAllocation;
    for (int i = 0; !e && i < m; i++)  // the CPU decode of each piece (the device tables were built from the same ent tables)
        if (!stbl_entx_decode(a.in[i], len[i], kS, knr[i], g.htab, g.ntab, want, tmp)) {
            snprintf(err, errn, "self-test: %s at %llu: the CPU decode refuses it", paths[src[i]], (unsigned long long)offs[src[i]]);
            cudaFreeHost(in), cudaFree(out), free(want), free(got), free(tmp);
            return 0;
        }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (!e) e = cudaEventCreate(&e0);
    if (!e) e = cudaEventCreate(&e1);
    int smv[3] = {g.nsm / 4 > 0 ? g.nsm / 4 : 1, g.nsm / 2 > 0 ? g.nsm / 2 : 1, g.nsm};
    if (sms > 0) smv[0] = smv[1] = smv[2] = sms < g.nsm ? sms : g.nsm;
    const cudaStream_t st = g.st[0];
    for (int k = 0; !e && k < 3; k++) {
        if (tpb && kTpb[k] != tpb) continue;
        for (int s = 0; !e && s < 3; s++) {
            if (s && smv[s] == smv[s - 1]) continue;
            // the outputs to check: a launch of m pieces (each its own output)
            a.n = m;
            e = cudaMemsetAsync(out, 0, (size_t)m * ent::kPiece, st);
            if (!e) e = launch(k, a, blocks_for(k, m, smv[s]), st);
            if (!e) e = cudaStreamSynchronize(st);
            for (int i = 0; !e && i < m; i++) {
                e = cudaMemcpy(got, out + (size_t)i * ent::kPiece, ent::kPiece, cudaMemcpyDeviceToHost);
                if (!e && (!stbl_entx_decode(a.in[i], len[i], kS, knr[i], g.htab, g.ntab, want, tmp) || memcmp(want, got, ent::kPiece))) {
                    snprintf(err, errn, "self-test: %s at %llu: the GPU decode (%d threads a block, %d SMs) differs from the CPU decode", paths[src[i]],
                             (unsigned long long)offs[src[i]], kTpb[k], smv[s]);
                    cudaEventDestroy(e0), cudaEventDestroy(e1), cudaFreeHost(in), cudaFree(out), free(want), free(got), free(tmp);
                    return 0;
                }
            }
            double ms2[2] = {0, 0};
            for (int z = 0; !e && z < 2; z++) {  // 1 piece, kl pieces: the median of 3
                a.n = z ? kl : 1;
                float r[3] = {0, 0, 0};
                for (int q = 0; !e && q < 3; q++) {
                    e = cudaEventRecord(e0, st);
                    if (!e) e = launch(k, a, blocks_for(k, a.n, smv[s]), st);
                    if (!e) e = cudaEventRecord(e1, st);
                    if (!e) e = cudaEventSynchronize(e1);
                    if (!e) e = cudaEventElapsedTime(&r[q], e0, e1);
                }
                std::sort(r, r + 3);
                ms2[z] = r[1];
            }
            if (e || t->nshape >= 9) break;
            const int j = t->nshape++;
            t->tpb[j] = kTpb[k], t->sms[j] = smv[s], t->t1[j] = ms2[0], t->tl[j] = ms2[1];
        }
    }
    if (e || !t->nshape) {
        cudaEventDestroy(e0), cudaEventDestroy(e1), cudaFreeHost(in), cudaFree(out), free(want), free(got), free(tmp);
        snprintf(err, errn, "self-test: %s", e ? cudaGetErrorString(e) : "no block shape (STBL_GDEC_TPB is not 256 / 512 / 1024?)");
        return 0;
    }
    int best = 0;
    for (int j = 1; j < t->nshape; j++)
        if (t->t1[j] + t->tl[j] < t->t1[best] + t->tl[best]) best = j;
    int pick = best;  // within 3% of the least: fewer SMs, then fewer threads
    for (int j = 0; j < t->nshape; j++)
        if (t->t1[j] + t->tl[j] <= 1.03 * (t->t1[best] + t->tl[best]) &&
            (t->sms[j] < t->sms[pick] || (t->sms[j] == t->sms[pick] && t->tpb[j] < t->tpb[pick])))
            pick = j;
    t->pick = pick;
    g.tpb = t->tpb[pick], g.sms = t->sms[pick];
    if (ov) {  // the overlap's SM count: decode launches beside the probe
        const int k = tpb_index(g.tpb);
        int cand[3] = {g.nsm / 8 > 0 ? g.nsm / 8 : 1, g.nsm / 4 > 0 ? g.nsm / 4 : 1, g.nsm / 2 > 0 ? g.nsm / 2 : 1}, nc = 3;
        if (ov_sms > 0) cand[0] = ov_sms < g.nsm ? ov_sms : g.nsm, nc = 1;
        int lo = 0, hi = 0, which = 0;
        bool said = false;  // err already says why
        cudaStream_t ps = nullptr;
        uint4 *pw = nullptr;
        uint32_t *py = nullptr;
        const size_t n4 = ((size_t)64 << 20) / sizeof(uint4);  // the probe reads 64 MiB (beyond the L2)
        const int pblocks = g.nsm * 32;
        cudaEvent_t ev[2 * 19 + 2] = {};
        e = cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (!e) e = cudaStreamCreateWithPriority(&ps, cudaStreamNonBlocking, hi);
        if (!e) e = cudaMalloc(&pw, n4 * sizeof(uint4));
        if (!e) e = cudaMalloc(&py, 1024 * sizeof(uint32_t));
        if (!e) e = cudaMemsetAsync(pw, 0, n4 * sizeof(uint4), ps);
        for (int i = 0; !e && i < 2 * 19 + 2; i++) e = cudaEventCreate(&ev[i]);
        float r[3] = {0, 0, 0};
        for (int q = 0; !e && q < 3; q++) {  // one probe, then a run of about 10 ms of them (the medians of 3)
            e = cudaEventRecord(e0, ps);
            if (!e) {
                gdec_probe<<<pblocks, 256, 0, ps>>>(pw, n4, py);
                e = cudaGetLastError();
            }
            if (!e) e = cudaEventRecord(e1, ps);
            if (!e) e = cudaEventSynchronize(e1);
            r[q] = span(e0, e1);
        }
        const float t_probe = e ? 1 : median(r, 3);
        const int R = t_probe > 0 ? std::max(4, std::min(200, (int)(10.0f / t_probe))) : 4;
        auto probes = [&] {
            cudaError_t x = cudaEventRecord(ev[0], ps);
            for (int j = 0; !x && j < R; j++) {
                gdec_probe<<<pblocks, 256, 0, ps>>>(pw, n4, py);
                x = cudaGetLastError();
            }
            return x ? x : cudaEventRecord(ev[1], ps);
        };
        for (int q = 0; !e && q < 3; q++) {
            e = probes();
            if (!e) e = cudaEventSynchronize(ev[1]);
            r[q] = span(ev[0], ev[1]);
        }
        const float t0 = e ? 0 : median(r, 3);
        o->probe_ms = t0;
        for (int c = 0; !e && c < nc && o->n < 4; c++) {
            const int s = cand[c];
            if (c && s == cand[c - 1]) continue;
            const int bad = check_shape(g, a, m, len, knr, k, s, out, want, got, tmp, st, &which);
            if (bad == -1) {
                snprintf(err, errn, "self-test: %s at %llu: the GPU decode (%d threads a block, %d SMs, overlap) differs from the CPU decode",
                         paths[src[which]], (unsigned long long)offs[src[which]], kTpb[k], s);
                said = true, e = cudaErrorUnknown;
                break;
            }
            e = (cudaError_t)bad;
            a.n = kl;
            for (int q = 0; !e && q < 3; q++) {  // kl pieces alone: how many launches fit beside the probe run
                e = cudaEventRecord(e0, st);
                if (!e) e = launch(k, a, blocks_for(k, kl, s), st);
                if (!e) e = cudaEventRecord(e1, st);
                if (!e) e = cudaEventSynchronize(e1);
                r[q] = span(e0, e1);
            }
            const float tl = e ? 1 : median(r, 3);
            const int D = std::max(1, std::min(16, (int)(0.4f * t0 / (tl > 0 ? tl : 1))));
            e = probes();
            for (int j = 0; !e && j < 3 + D; j++) {  // 3 launches of 1 piece, then D of kl, each between two events
                a.n = j < 3 ? 1 : kl;
                e = cudaEventRecord(ev[2 + 2 * j], st);
                if (!e) e = launch(k, a, blocks_for(k, a.n, s), st);
                if (!e) e = cudaEventRecord(ev[3 + 2 * j], st);
            }
            if (!e) e = cudaStreamSynchronize(st);
            if (!e) e = cudaStreamSynchronize(ps);
            if (e) break;
            float one[3], kls[16], sum = 0;
            for (int j = 0; j < 3 + D; j++) {
                const float x = span(ev[2 + 2 * j], ev[3 + 2 * j]);
                sum += x;
                if (j < 3) one[j] = x;
                else kls[j - 3] = x;
            }
            const float t1 = span(ev[0], ev[1]);
            const int z = o->n++;
            o->sms[z] = s, o->to1[z] = median(one, 3), o->top[z] = median(kls, D) / kl;
            o->d[z] = sum > 0 && t1 > t0 ? (t1 - t0) / sum : 0;
            o->tail[z] = std::max(0.0f, span(ev[1], ev[3 + 2 * (2 + D)]));
        }
        for (int i = 0; i < 2 * 19 + 2; i++)
            if (ev[i]) cudaEventDestroy(ev[i]);
        if (ps) cudaStreamDestroy(ps);
        cudaFree(pw), cudaFree(py);
        if (!e && o->n) {
            int ob = 0;
            for (int j = 1; j < o->n; j++)
                if (o->to1[j] + o->top[j] * o->d[j] < o->to1[ob] + o->top[ob] * o->d[ob]) ob = j;
            int op = ob;
            for (int j = 0; j < o->n; j++)
                if (o->to1[j] + o->top[j] * o->d[j] <= 1.03 * (o->to1[ob] + o->top[ob] * o->d[ob]) && o->sms[j] < o->sms[op]) op = j;
            o->pick = op, g.ov_sms = o->sms[op];
        } else if (!e) {
            e = cudaErrorUnknown;
            snprintf(err, errn, "self-test: the overlap part took no measure");
        } else if (!said) {
            snprintf(err, errn, "self-test (overlap): %s", cudaGetErrorString(e));
        }
    }
    cudaEventDestroy(e0), cudaEventDestroy(e1), cudaFreeHost(in), cudaFree(out), free(want), free(got), free(tmp);
    return e ? 0 : 1;
}

// The third version's split of a piece read (core/gdec_store.cu asks for every coded piece): when it lands on each side, when it is
// needed, and the side with the least lateness plus cost (notes scripts/glm/gdec-1127/计划-第三版-2026-11-27.md §2).
//   need: 0 for a demand piece and a prefetch piece its layer had routed; for another prefetch piece the online slack (read ->
//         routed) less its deviation; while the slack has fewer than 8 samples, the CPU's landing (it goes to the CPU)
//   CPU:  ahead x t_item / threads + W_c (+ its deviation)
//   GPU:  while the main stream is idle (asked, 1): (t_g1 + held x t_gp) x R_i, no cost; else (t_o1 + held x t_op) x R_o, cost
//         t_op x d (the compute's delay); each with its ratio's deviation
//   score = max(0, landing - need) + cost; the GPU when its score < bias x the CPU's (bias <= 0: whenever it may)
void stbl_gdec_route(const GdecRoute *r, const GdecAsk *a, GdecPick *p) {
    const int nth = r->nth > 0 ? r->nth : 1;
    p->qms = a->ahead * r->t_item / nth;
    p->lc = p->qms + r->wc.m + r->wc.d;
    if (a->idle == 1) {
        p->base = r->tg1 + a->held * r->tgp, p->lg = p->base * (r->ri.m + r->ri.d), p->pen = 0;
    } else {
        p->base = r->to1 + a->held * r->top, p->lg = p->base * (r->ro.m + r->ro.d), p->pen = r->top * r->ro.m * r->dov;
    }
    if (a->cls == 2) p->need = r->slack.n >= 8 ? std::max(0.0, r->slack.m - r->slack.d) : p->lc;
    else p->need = 0;
    const double sc = std::max(0.0, p->lc - p->need), sg = std::max(0.0, p->lg - p->need) + p->pen;
    const int g = a->idle == 1 ? 1 : 2;
    p->dest = !a->gpu_ok ? 0 : r->bias <= 0 ? g : sg < r->bias * sc ? g : 0;
}

void stbl_gdec_est(GdecEst *e, double x) {
    if (!e->n++) {
        e->m = x, e->d = x / 2 > 0 ? x / 2 : -x / 2;
        return;
    }
    const double dv = x - e->m;
    e->m += dv / 8, e->d += ((dv < 0 ? -dv : dv) - e->d) / 4;
}

// The fourth version's online quantiles, on log(x) (landings and ratios are positive and heavy-tailed: a step in the log domain is
// relative, so the tail does not set the bulk's step): lq_tau += h (tau - [x < q_tau]) with h = the log spread s (mean |log x - lq50|,
// gain 1/16) / 64; x below 1e-3 counts as 1e-3. The first sample taken as is. scripts/gdec/gdec_route4_test.cpp checks it on
// heavy-tailed samples. O(1), no history; the fields hold exp(lq) (q10 / q50 / q90) and s.
void stbl_gdec_q(GdecQ *q, double x) {
    const double lx = log(x > 1e-3 ? x : 1e-3);
    if (!q->n++) {
        q->q10 = q->q50 = q->q90 = exp(lx), q->s = 0.5;
        return;
    }
    double l10 = log(q->q10), l50 = log(q->q50), l90 = log(q->q90);
    const double dv = lx - l50;
    q->s += ((dv < 0 ? -dv : dv) - q->s) / 16;
    const double h = q->s / 64;
    l50 += h * (lx < l50 ? -0.5 : 0.5);
    l90 += h * (lx < l90 ? -0.1 : 0.9);
    l10 += h * (lx < l10 ? -0.9 : 0.1);
    q->q10 = exp(l10), q->q50 = exp(l50), q->q90 = exp(l90);
}

// The fourth version's split (notes scripts/glm/gdec-1127/计划-第四版-2026-11-27.md §1): landings by quantiles, not mean + deviation.
//   CPU:  ahead x t_item / threads + W_c's p50 / p90
//   GPU:  while the main stream is idle (asked, 1): (t_g1 + held x t_gp) x R_i's p50 / p90; else, only with STBL_GDEC_OV=1,
//         (t_o1 + held x t_op) x R_o's p50 / p90 plus the cost t_op x R_o's p50 x d; without it the CPU
//   need: 0 for a demand piece and a routed prefetch piece; for another prefetch piece the slack's p10 (early: the cautious side),
//         and while the slack has fewer than 8 samples the CPU
//   the GPU when its lateness max(0, landing - need) (+ cost) is below bias x the CPU's at p50 and not above it at p90 (both
//   on time: the CPU); the CPU anyway while its sliding share of the pieces the GPU could take is below STBL_GDEC_CPU_MIN
void stbl_gdec_route4(GdecRoute4 *r, const GdecAsk *a, GdecPick *p) {
    const int nth = r->nth > 0 ? r->nth : 1;
    p->qms = a->ahead * r->t_item / nth;
    const double lc50 = p->qms + r->wc.q50, lc90 = p->qms + r->wc.q90;
    double lg90;
    int g;
    if (a->idle == 1) {
        p->base = r->tg1 + a->held * r->tgp, p->lg = p->base * r->ri.q50, lg90 = p->base * r->ri.q90, p->pen = 0, g = 1;
    } else {
        p->base = r->to1 + a->held * r->top, p->lg = p->base * r->ro.q50, lg90 = p->base * r->ro.q90, p->pen = r->top * r->ro.q50 * r->dov, g = 2;
    }
    p->lc = lc50;
    const bool known = a->cls != 2 || r->slack.n >= 8;
    p->need = a->cls == 2 && known ? std::max(0.0, r->slack.q10) : 0;
    int dest = 0;
    if (a->gpu_ok && known && (g == 1 || r->ov) && !(r->cpu_min > 0 && r->share < r->cpu_min)) {
        const double sc50 = std::max(0.0, lc50 - p->need), sc90 = std::max(0.0, lc90 - p->need);
        const double sg50 = std::max(0.0, p->lg - p->need) + p->pen, sg90 = std::max(0.0, lg90 - p->need) + p->pen;
        if (r->bias <= 0 || (sg50 < r->bias * sc50 && sg90 <= r->bias * sc90)) dest = g;
    }
    if (a->gpu_ok) r->share += ((dest ? 0.0 : 1.0) - r->share) / 64;
    p->dest = dest;
}

// Queues the decode of n (<= 64) x64 pieces on the next decode stream: in[i] coded (device-addressable, 64 B readable past its
// end), out[i] its 2 MiB, table[i] its code table, lgk[i] log2 of its matrix's row length. Returns the cudaError_t of the launch;
// *stream: the stream it is on (the caller records the pieces' events there).
int stbl_gdec_launch(void *ctx, int n, const uint8_t *const *in, uint8_t *const *out, const uint32_t *table, const uint8_t *lgk, int ov,
                     void **stream) {
    GdecDev &g = *(GdecDev *)ctx;
    if (n <= 0 || n > kMaxBatch) return (int)cudaErrorInvalidValue;
    GdecArgs a;
    memset(&a, 0, sizeof a);
    a.gt = g.gt, a.n = n;
    for (int i = 0; i < n; i++) a.in[i] = in[i], a.out[i] = out[i], a.table[i] = table[i], a.lgk[i] = lgk[i];
    const cudaStream_t st = g.st[g.next];
    g.next = (g.next + 1) % g.nst;
    *stream = st;
    const int k = tpb_index(g.tpb);
    return (int)launch(k, a, blocks_for(k, n, ov && g.ov_sms ? g.ov_sms : g.sms), st);
}

// STBL_GDEC_P7: n (<= 64) x64 pieces into their matrices' 7-bit arrays (gdec_k7): decoded on the GPU (fp8 null; the next decode
// stream, as stbl_gdec_launch) or transcoded from the CPU's FP8 bytes fp8[i] (device-addressable) on `on` (the caller's stream; at
// most `sms` blocks, 0: the decode's). mb[i]: the matrix's region, v0[i] the piece's first value in it, rows[i] the matrix's rows.
// Returns the cudaError_t of the launch; *stream: the stream it is on.
int stbl_gdec_launch7(void *ctx, int n, const uint8_t *const *in, const uint8_t *const *fp8, uint8_t *const *mb, const uint32_t *table,
                      const uint8_t *lgk, const uint32_t *v0, const uint32_t *rows, int ov, void *on, int sms, void **stream) {
    GdecDev &g = *(GdecDev *)ctx;
    if (n <= 0 || n > kMaxBatch) return (int)cudaErrorInvalidValue;
    GdecArgs7 a;
    memset(&a, 0, sizeof a);
    a.gt = g.gt, a.n = n;
    for (int i = 0; i < n; i++)
        a.in[i] = in[i], a.fp8[i] = fp8 ? fp8[i] : nullptr, a.mb[i] = mb[i], a.table[i] = table[i], a.lgk[i] = lgk[i], a.v0[i] = v0[i],
        a.rows[i] = rows[i];
    cudaStream_t st = (cudaStream_t)on;
    if (!fp8) st = g.st[g.next], g.next = (g.next + 1) % g.nst;
    *stream = st;
    // the decode at stbl_gdec_open's block (on the GB10: 512, the microbenchmark's S64-xt-p7, 95 registers; 1024 caps them at 64)
    const int k = fp8 ? 0 : g.k7, lim = fp8 && sms > 0 ? sms : ov && g.ov_sms ? g.ov_sms : g.sms;
    return (int)launch7(k, fp8 != nullptr, a, blocks_for(k, n, lim), st);
}

void stbl_gdec_close(void *ctx) {
    GdecDev *g = (GdecDev *)ctx;
    if (!g) return;
    for (int i = 0; i < g->nst; i++)
        if (g->st[i]) cudaStreamSynchronize(g->st[i]), cudaStreamDestroy(g->st[i]);
    cudaFree(g->gt);
    delete g;
}

}  // extern "C"

// Test-only, same single-piece PACK specialization and block cap as launch7.
extern "C" int stbl_kc11_test_pack7(const uint8_t *header, const uint8_t *fp8, uint8_t *mb,
                                    int rows, int lgk, uint32_t first, int sms, cudaStream_t st) {
    GdecArgs7 a{};
    a.n = 1; a.in[0] = header; a.fp8[0] = fp8; a.mb[0] = mb;
    a.rows[0] = rows; a.lgk[0] = lgk; a.v0[0] = first;
    return int(launch7(0,1,a,blocks_for(0,1,sms),st));
}

#include "core/p7c_api.h"
// Single-piece GPU-routed comparison. Fix both entropy kernels at 512 threads.
extern "C" int stbl_kc11_test_x64(const uint8_t *in, const uint32_t *gt, uint8_t *scratch, uint8_t *mb,
                                  const uint8_t *meta, int rows, int lgk, unsigned first, unsigned cap, int kc10) {
    if (!kc10) {
        GdecArgs7 a{};
        a.in[0]=in; a.mb[0]=mb; a.rows[0]=rows; a.lgk[0]=lgk; a.v0[0]=first; a.n=1; a.gt=gt;
        return int(launch7(1,0,a,blocks_for(1,1,8),nullptr));
    }
    GdecArgs a{};
    a.in[0]=in; a.out[0]=scratch; a.lgk[0]=lgk; a.n=1; a.gt=gt;
    auto e = launch(1,a,blocks_for(1,1,8),nullptr);
    return e ? int(e) : stbl_kc11_pack(scratch,mb,meta,rows,1<<lgk,first,gd::kVals,cap,8,nullptr);
}
