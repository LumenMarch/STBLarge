// The PLE layer's n-gram rows from a table in device memory: the hash (Transformers Qwen4ExpTextNGramEmbedding.forward and
// _shift_right_ignore_eos, modeling_qwen4_exp.py @ 812d96e; the host's ngram_hash.h QwNgramHash) and the gather on the GPU, in one
// launch a chunk of positions. Integer arithmetic only: the rows are the host hash's bit for bit, the values the table's BF16 as
// stored. A compile unit (models/qwen4_exp/kq_dense.h stbl_qw_ng_gather).
#include "models/qwen4_exp/kq_dense.h"
#include "ops/common.cuh"

#include <stdexcept>

namespace {

constexpr int kChunk = 64;  // positions a launch (the window goes by value)

struct NgWin {
    int64_t t[kChunk + 3];  // the ngram - 1 (<= 3) tokens before the chunk's first position, then its positions'
};

// The context token `shift` positions before the window's position i (its own token at w[i]): eos when a position between is
// before the sequence or is eos (QwNgramHash::ctx).
__device__ __forceinline__ int64_t ng_ctx(const int64_t *w, int i, int shift, int64_t eos) {
    for (int s = 1; s <= shift; s++)
        if (w[i - s] == KQ_NG_BEFORE || w[i - s] == eos) return eos;
    return w[i - shift];
}

// Block j (a position of the chunk), 256 threads: threads below the row count hash the rows into shared memory (per n-gram size
// g = 2 .. ngram: mix = t0 m0 ^ t1 m1 ^ .. in uint64 (two's complement wrap), head i's row = remainder(mix, vsz[i]) + off[i], the
// remainder taking the divisor's sign), then the block copies the rows' hdim values each into e row j in head order.
__global__ void __launch_bounds__(256) kq_ng_gather(float *e, int64_t *rows, const uint16_t *table, int hdim, KqNgHash h, NgWin w, int j0) {
    pdl_wait();
    __shared__ int64_t r[16];
    const int j = blockIdx.x, nr = (h.ngram - 1) * h.heads, at = j + h.ngram - 1;  // at: the position's token in the window
    if ((int)threadIdx.x < nr) {
        const int i = threadIdx.x, g = 2 + i / h.heads;
        int64_t t[4];
        for (int s = 0; s < g; s++) t[s] = s ? ng_ctx(w.t, at, s, h.eos) : w.t[at];
        uint64_t mix = (uint64_t)t[0] * (uint64_t)h.mult[0];
        for (int s = 1; s < g; s++) mix ^= (uint64_t)t[s] * (uint64_t)h.mult[s];
        int64_t q = (int64_t)mix % h.vsz[i];
        if (q != 0 && (q < 0) != (h.vsz[i] < 0)) q += h.vsz[i];
        r[i] = q + h.off[i];
        if (rows) rows[(size_t)(j0 + j) * nr + i] = r[i];
    }
    __syncthreads();
    float *out = e + (size_t)(j0 + j) * nr * hdim;
    for (int c = threadIdx.x; c < nr * hdim; c += 256) {
        const int i = c / hdim;
        out[c] = __uint_as_float((uint32_t)table[(size_t)r[i] * hdim + c % hdim] << 16);
    }
}

}  // namespace

extern "C" void stbl_qw_ng_gather(float *e, int64_t *rows, const uint16_t *table, int hdim, const KqNgHash *h, const int64_t *win, int n,
                                  cudaStream_t st) {
    if (n <= 0) return;
    if (h->ngram < 2 || h->ngram > 4 || h->heads < 1 || (h->ngram - 1) * h->heads > 16 || hdim < 1)
        throw std::runtime_error("stbl_qw_ng_gather: an n-gram configuration the kernel does not take");
    const int ctx = h->ngram - 1;
    for (int j0 = 0; j0 < n; j0 += kChunk) {
        const int cnt = n - j0 < kChunk ? n - j0 : kChunk;
        NgWin w;
        for (int i = 0; i < ctx + cnt; i++) w.t[i] = win[j0 + i];
        launch(kq_ng_gather, cnt, 256, 0, st, e, rows, table, hdim, *h, w, j0);
    }
}

namespace {

// Block (b, piece i), 256 threads: words w of piece i (bytes [off[i], off[i] + len[i]) of base, 8-byte words, w counted from base) summed
// as sum of word * (2 w + 1) mod 2^64 (the order does not matter: the same value as the host's sum, ng_piece_sum in load.cu).
__global__ void __launch_bounds__(256) kq_ng_sum(unsigned long long *out, const uint64_t *base, const uint64_t *off, const uint64_t *len) {
    pdl_wait();
    const int i = blockIdx.y;
    const uint64_t w0 = off[i] / 8, w1 = (off[i] + len[i]) / 8;
    unsigned long long s = 0;
    for (uint64_t w = w0 + (uint64_t)blockIdx.x * 256 + threadIdx.x; w < w1; w += (uint64_t)gridDim.x * 256) s += base[w] * (2 * w + 1);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(out + i, s);
}

}  // namespace

extern "C" void stbl_qw_ng_sum(unsigned long long *out, const void *base, const uint64_t *off, const uint64_t *len, int n, cudaStream_t st) {
    if (n <= 0) return;
    if (n > 65535) throw std::runtime_error("stbl_qw_ng_sum: more than 65,535 pieces");
    cudaMemsetAsync(out, 0, (size_t)n * sizeof(unsigned long long), st);
    launch(kq_ng_sum, dim3(64, n), 256, 0, st, out, (const uint64_t *)base, off, len);
}
