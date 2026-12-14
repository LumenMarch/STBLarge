// Inkling 2 (models/inkling2/kernels.h): the routed experts' steps around the matrix products, in the official arithmetic
// (Transformers inkling2 + integrations/moe.py; the NVFP4 activation rule of fouroversix @ dadfad6 quantize/pytorch/reference.py,
// RoundStyle.nearest, ScaleRule.mae, one call per token row), and the checkpoint slices the expert tests read.
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"
#include "safetensors.h"

#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

// fp32 -> E4M3 (fn) byte: round to nearest even, subnormals in steps of 2^-9, larger than 448 to 448 (not reached here).
__device__ __forceinline__ uint32_t ik_e4m3(float x) {
    const uint32_t sign = (__float_as_uint(x) >> 31) << 7;
    const float a = fabsf(x);
    if (!(a > 0.f)) return sign;
    int e = (int)((__float_as_uint(a) >> 23) & 0xff) - 127;
    if (e > 8) return sign | 0x7e;
    if (e < -6) return sign | (uint32_t)rintf(__fmul_rn(a, 512.f));  // 8 = 0x08 = 2^-6 when it rounds up
    float r = rintf(__fmul_rn(a, __uint_as_float((uint32_t)(127 + 3 - e) << 23)));  // 8 .. 16, exact scaling
    if (r == 16.f) e++, r = 8.f;
    const uint32_t b = ((uint32_t)(e + 7) << 3) | (uint32_t)(r - 8.f);
    return sign | (b > 0x7e ? 0x7e : b);
}

__device__ __forceinline__ float ik_e4m3_val(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : __fmul_rn((float)m, 0x1p-9f);
    return (b & 0x80) ? -v : v;
}

// fake_quantize_to_e2m1 (RoundStyle.nearest): |t| < 2: round(2|t|) / 2; < 4: round(|t|); else 2 round(|t| / 2); sign(t) times it.
// torch.round is ties to even, as rintf.
__device__ __forceinline__ float ik_fq(float t) {
    const float a = fabsf(t);
    const float r = a < 2.f ? __fmul_rn(rintf(__fmul_rn(a, 2.f)), .5f) : a < 4.f ? rintf(a) : __fmul_rn(2.f, rintf(__fmul_rn(a, .5f)));
    return t > 0.f ? r : t < 0.f ? -r : 0.f;
}

// One scale candidate of a block of 16: codes q = fq(x * fp32(1 / fp32(dec * s))) (0 where s is 0), and the block's error
// sum_16 |fp32(fp32(fp32(q * s) * a) / 1536) - x| in torch 2.14's order for rows of 16 (16 lanes, a halving tree 8, 4, 2, 1).
__device__ __forceinline__ float ik_q46_try(const float *v, float a, float dec, float s, float *q) {
    const float inv = __fdiv_rn(1.f, __fmul_rn(dec, s));
    float e[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        q[j] = s != 0.f ? ik_fq(__fmul_rn(v[j], inv)) : 0.f;
        e[j] = fabsf(__fsub_rn(__fdiv_rn(__fmul_rn(__fmul_rn(q[j], s), a), 1536.f), v[j]));
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
#pragma unroll
        for (int j = 0; j < off; j++) e[j] = __fadd_rn(e[j], e[j + off]);
    return e[0];
}

// The e2m1 code of a value on fouroversix's grid; a value past 6 (possible only with a subnormal block scale) has none: 6, counted.
__device__ __forceinline__ uint32_t ik_e2m1_code(float q, int &bad) {
    const float a = fabsf(q);
    const uint32_t c = a < 2.f ? (uint32_t)__fmul_rn(a, 2.f) : a == 2.f ? 4u : a == 3.f ? 5u : a == 4.f ? 6u : 7u;
    bad += a > 6.f;
    return c | (q < 0.f ? 8u : 0u);
}

// 4/6 of one block: enc = 1536 / a; hp = (m / 6) enc; s6 = e4m3(hp), s4 = e4m3(hp 1.5); dec = 1 / enc; scale 4 when its error
// is strictly smaller (ties to 6). codes: two e2m1 a byte, the lower index in the low nibble.
__device__ __forceinline__ void ik_q46_block(const float *v, float a, uint32_t &lo, uint32_t &hi, uint32_t &sb, int &bad) {
    lo = hi = sb = 0;
    if (a == 0.f) return;
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) m = fmaxf(m, fabsf(v[j]));
    const float enc = __fdiv_rn(1536.f, a), hp = __fmul_rn(__fdiv_rn(m, 6.f), enc), dec = __fdiv_rn(1.f, enc);
    const uint32_t b6 = ik_e4m3(hp), b4 = ik_e4m3(__fmul_rn(hp, 1.5f));
    float q6[16], q4[16];
    const float e6 = ik_q46_try(v, a, dec, ik_e4m3_val(b6), q6), e4 = ik_q46_try(v, a, dec, ik_e4m3_val(b4), q4);
    const bool four = e4 < e6;
    sb = four ? b4 : b6;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const uint32_t c = ik_e2m1_code(four ? q4[j] : q6[j], bad);
        if (j < 8) lo |= c << (4 * j);
        else hi |= c << (4 * (j - 8));
    }
}

// A block a row: a = max |x| of the row (the per-token amax), then a thread a block of 16.
__global__ void __launch_bounds__(256) ik_q46(uint8_t *codes, uint8_t *scales, float *amax, int *bad_count, const float *x, int k) {
    pdl_wait();
    extern __shared__ float ik_sm[];  // 8 floats: the warps' maxima
    float *red = ik_sm;
    const int r = blockIdx.x, nb = k / 16;
    const float *xr = x + (size_t)r * k;
    float m = 0.f;
    for (int i = threadIdx.x; i < k; i += 256) m = fmaxf(m, fabsf(xr[i]));
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float a = red[0];
    for (int i = 1; i < 8; i++) a = fmaxf(a, red[i]);
    if (threadIdx.x == 0) amax[r] = a;
    for (int b = threadIdx.x; b < nb; b += 256) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; j++) v[j] = xr[b * 16 + j];
        uint32_t lo, hi, sb;
        int bad = 0;
        ik_q46_block(v, a, lo, hi, sb, bad);
        *(uint2 *)(codes + (size_t)r * (k / 2) + b * 8) = make_uint2(lo, hi);
        scales[(size_t)r * nb + b] = (uint8_t)sb;
        if (bad && bad_count) atomicAdd(bad_count, bad);
    }
}

// MXFP8 activations, a thread a block of 32: raw = max|x| fp32(1 / 448); byte = raw's exponent rounded up (mantissa bits added),
// at most 254, 0 when raw <= 2^-127; scale = 2^(byte - 127) (2^-127 for 0), inverse 1 / scale (2^127 for 0);
// codes = e4m3(clamp(x * inverse, -448, 448)).
__global__ void ik_mxq(uint8_t *codes, uint8_t *scales, const float *x, int k, int n) {
    pdl_wait();
    const int ks = k / 32, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * ks) return;
    const int r = i / ks, b = i % ks;
    const float *v = x + (size_t)r * k + b * 32;
    float am = 0.f;
    for (int j = 0; j < 32; j++) am = fmaxf(am, fabsf(v[j]));
    const float raw = __fmul_rn(am, 0x1.24924ap-9f);
    uint32_t ex = ((__float_as_uint(raw) + 0x7fffffu) & 0x7f800000u) >> 23;
    if (raw <= 0x1p-127f) ex = 0;
    else if (ex > 254) ex = 254;
    const float inv = ex ? __fdiv_rn(1.f, __uint_as_float(ex << 23)) : 0x1p127f;
    uint8_t *o = codes + (size_t)r * k + b * 32;
    for (int j = 0; j < 32; j++) o[j] = (uint8_t)ik_e4m3(fminf(fmaxf(__fmul_rn(v[j], inv), -448.f), 448.f));
    scales[i] = (uint8_t)ex;
}

// Softcapped SwiGLU over FC1 rows in the checkpoint's row order (gate j at 2 j, up j at 2 j + 1).
__global__ void ik_swiglu(float *h, const float *gu, int n, int inter, float cg, float cu) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * inter) return;
    const int r = i / inter, j = i % inter;
    const float g = gu[(size_t)r * 2 * inter + 2 * j], u = gu[(size_t)r * 2 * inter + 2 * j + 1];
    const float capg = __fmul_rn(tanhf(__fmul_rn(g, __fdiv_rn(1.f, cg))), cg);
    const float capu = __fmul_rn(tanhf(__fmul_rn(u, __fdiv_rn(1.f, cu))), cu);
    const float sg = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g)));
    h[i] = bf16r(__fmul_rn(__fmul_rn(capg, sg), capu));
}

// A block a row (STBL_IK_XFAST): the row's k values into shared memory (kSw: ik_swiglu's value from gu row r [2k]; else x row r),
// then quantized into dst row r (stride bytes apart; 4/6 with its amax as ik_q46, or MXFP8 as ik_mxq): stbl_ik_xquant's bytes for
// the row. The row is read whole before it is written, so dst may overlap the x rows row for row (in place: stride = 4 src_stride).
template <bool kFp4, bool kSw>
__global__ void __launch_bounds__(256) ik_rowq(uint8_t *dst, size_t stride, const float *src, size_t src_stride, int k, float cg, float cu) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    float *v = ik_sm, *red = ik_sm + k;
    const int r = blockIdx.x;
    const float *sr = src + (size_t)r * src_stride;
    float m = 0.f;
    for (int i = threadIdx.x; i < k; i += 256) {
        float h;
        if constexpr (kSw) {
            const float g = sr[2 * i], u = sr[2 * i + 1];
            const float capg = __fmul_rn(tanhf(__fmul_rn(g, __fdiv_rn(1.f, cg))), cg);
            const float capu = __fmul_rn(tanhf(__fmul_rn(u, __fdiv_rn(1.f, cu))), cu);
            const float sg = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g)));
            h = bf16r(__fmul_rn(__fmul_rn(capg, sg), capu));
        } else {
            h = sr[i];
        }
        v[i] = h;
        m = fmaxf(m, fabsf(h));
    }
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    uint8_t *o = dst + (size_t)r * stride;
    if constexpr (kFp4) {
        float a = red[0];
        for (int i = 1; i < 8; i++) a = fmaxf(a, red[i]);
        for (int b = threadIdx.x; b < k / 16; b += 256) {
            float x[16];
#pragma unroll
            for (int q = 0; q < 16; q++) x[q] = v[b * 16 + q];
            uint32_t lo, hi, sb;
            int bad = 0;
            ik_q46_block(x, a, lo, hi, sb, bad);
            *(uint2 *)(o + b * 8) = make_uint2(lo, hi);
            o[k / 2 + b] = (uint8_t)sb;
        }
        if (threadIdx.x == 0) *(float *)(o + k / 2 + k / 16) = a;
    } else {
        for (int b = threadIdx.x; b < k / 32; b += 256) {
            const float *x = v + b * 32;
            float am = 0.f;
            for (int q = 0; q < 32; q++) am = fmaxf(am, fabsf(x[q]));
            const float raw = __fmul_rn(am, 0x1.24924ap-9f);
            uint32_t ex = ((__float_as_uint(raw) + 0x7fffffu) & 0x7f800000u) >> 23;
            if (raw <= 0x1p-127f) ex = 0;
            else if (ex > 254) ex = 254;
            const float inv = ex ? __fdiv_rn(1.f, __uint_as_float(ex << 23)) : 0x1p127f;
            for (int q = 0; q < 32; q++) o[b * 32 + q] = (uint8_t)ik_e4m3(fminf(fmaxf(__fmul_rn(x[q], inv), -448.f), 448.f));
            o[k + b] = (uint8_t)ex;
        }
    }
}

// out[t][c] = bf16(sum over the k slots of fp32(rows[t][j][c] * w[t][j])).
__global__ void ik_combine(float *out, const float *rows, const float *w, int n, int k, int width, int order) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * width) return;
    const int t = i / width, c = i % width;
    float p[64];
    for (int j = 0; j < k; j++) p[j] = __fmul_rn(rows[((size_t)t * k + j) * width + c], w[t * k + j]);
    float v = 0.f;
    if (order == 1) {
        for (int j = 0; j < k; j++) v = __fadd_rn(v, p[j]);
    } else if (order == 2) {
        for (int h = k / 2; h > 0; h /= 2)
            for (int j = 0; j < h; j++) p[j] = __fadd_rn(p[j], p[j + h]);
        v = p[0];
    } else {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        int j = 0;
        for (; j + 3 < k; j += 4)
            for (int a = 0; a < 4; a++) acc[a] = __fadd_rn(acc[a], p[j + a]);
        for (int a = 0; j < k; j++, a++) acc[a] = __fadd_rn(acc[a], p[j]);
        v = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    }
    out[i] = bf16r(v);
}

std::mutex g_ck_mu;
std::map<std::string, std::unique_ptr<StDir>> g_ck;

}  // namespace

extern "C" {

void stbl_ik_q46(uint8_t *codes, uint8_t *scales, float *amax, int *bad, const float *x, int n, int k, cudaStream_t st) {
    if (k <= 0 || k % 16) throw std::runtime_error("stbl_ik_q46: k " + std::to_string(k) + " is not a multiple of 16");
    launch(ik_q46, dim3(n), 256, 8 * sizeof(float), st, codes, scales, amax, bad, x, k);
}

void stbl_ik_mxq(uint8_t *codes, uint8_t *scales, const float *x, int n, int k, cudaStream_t st) {
    if (k <= 0 || k % 32) throw std::runtime_error("stbl_ik_mxq: k " + std::to_string(k) + " is not a multiple of 32");
    launch(ik_mxq, dim3(GRID(n * (k / 32), 256)), 256, 0, st, codes, scales, x, k, n);
}

void stbl_ik_swiglu(float *h, const float *gu, int n, int inter, float cap_gate, float cap_up, cudaStream_t st) {
    launch(ik_swiglu, dim3(GRID(n * inter, 256)), 256, 0, st, h, gu, n, inter, cap_gate, cap_up);
}

void stbl_ik_rowq(uint8_t *dst, size_t stride, const float *src, size_t src_stride, int n, int k, int fp4, int swiglu, float cap_gate,
                  float cap_up, cudaStream_t st) {
    if (n <= 0) return;
    if (k <= 0 || k % 32 || (size_t)k * 4 + 32 > 48 * 1024 || ((uintptr_t)dst & 7) || stride % 8)
        throw std::runtime_error("stbl_ik_rowq: k " + std::to_string(k) + ", stride " + std::to_string(stride));
    const size_t smem = (size_t)k * 4 + 8 * 4;
    if (fp4) {
        if (swiglu) launch(ik_rowq<true, true>, dim3(n), 256, smem, st, dst, stride, src, src_stride, k, cap_gate, cap_up);
        else launch(ik_rowq<true, false>, dim3(n), 256, smem, st, dst, stride, src, src_stride, k, cap_gate, cap_up);
    } else {
        if (swiglu) launch(ik_rowq<false, true>, dim3(n), 256, smem, st, dst, stride, src, src_stride, k, cap_gate, cap_up);
        else launch(ik_rowq<false, false>, dim3(n), 256, smem, st, dst, stride, src, src_stride, k, cap_gate, cap_up);
    }
}

void stbl_ik_combine(float *out, const float *rows, const float *w, int n, int k, int width, int order, cudaStream_t st) {
    if (k < 1 || k > 64 || (order == 2 && (k & (k - 1))) || order < 0 || order > 2)
        throw std::runtime_error("stbl_ik_combine: k " + std::to_string(k) + " with order " + std::to_string(order));
    launch(ik_combine, dim3(GRID(n * width, 256)), 256, 0, st, out, rows, w, n, k, width, order);
}

int stbl_ik_ckpt_slice(const char *dir, const char *name, long index, const void **data, unsigned long long *nbytes,
                       unsigned long long *dims, int *ndim) {
    std::lock_guard<std::mutex> lk(g_ck_mu);
    auto &d = g_ck[dir];
    if (!d) {
        auto o = std::make_unique<StDir>();
        std::string err;
        if (!o->open(dir, err)) return -1;
        d = std::move(o);
    }
    const StTensor *t = d->tensor(name);
    if (!t) return -2;
    const int nd = (int)t->dims.size();
    for (int i = 0; i < nd && i < 8; i++) dims[i] = t->dims[nd - 1 - i];  // outermost first, as the safetensors header
    *ndim = nd;
    if (index < 0) {
        *data = d->data(*t), *nbytes = t->nbytes;
        return 0;
    }
    if (nd < 1 || (unsigned long long)index >= t->dims[nd - 1]) return -3;
    const uint64_t each = t->nbytes / t->dims[nd - 1];
    *data = d->data(*t) + each * (uint64_t)index, *nbytes = each;
    return 0;
}

}  // extern "C"
