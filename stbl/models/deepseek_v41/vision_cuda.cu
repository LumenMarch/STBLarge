// Pure-CUDA DeepSeek-V4.1 ViT + Aligner encoder (cuBLAS BF16 Tensor Cores loaded lazily via dlopen + custom CUDA kernels).
// Matches official inference/vision.py and inference/model.py merge_image_embeddings().
// Follows PR #4's optional-library pattern: checks <cublas_v2.h> via __has_include (-DSTBL_NO_CUBLAS treats it as absent),
// opens libcublas on first vision use via dlopen without linking -lcublas, and compiles cleanly out with a clear error when absent.
#include "models/deepseek_v41/vision_cuda.h"
#include "safetensors.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(STBL_NO_CUBLAS) && defined(__has_include)
#if __has_include(<cublas_v2.h>)
#define STBL_VISION_HAVE_CUBLAS 1
#include <cublas_v2.h>
#include <cuda_bf16.h>
#endif
#endif

#ifndef STBL_VISION_HAVE_CUBLAS

bool ds_vision_compiled() { return false; }

DsVision *ds_vision_create(const StDir &, const DsVisionCfg &, cudaStream_t) {
    throw std::runtime_error("DeepSeek-V4.1 vision was built without <cublas_v2.h> (cuBLAS unavailable)");
}

void ds_vision_free(DsVision *) {}

void ds_vision_encode_span(DsVision *, const float *, int, int, const int *, int, uint16_t *, cudaStream_t) {
    throw std::runtime_error("DeepSeek-V4.1 vision was built without <cublas_v2.h> (cuBLAS unavailable)");
}

#else  // STBL_VISION_HAVE_CUBLAS

bool ds_vision_compiled() { return true; }

namespace {

// Optional cuBLAS dlopen loader (same search order as PR #4 core/optlib.cu: beside libstbl.so first, then system path).
std::string vis_self_dir() {
    Dl_info i;
    if (!dladdr((void *)&vis_self_dir, &i) || !i.dli_fname) return "";
    const std::string s = i.dli_fname;
    const size_t k = s.rfind('/');
    return k == std::string::npos ? "" : s.substr(0, k + 1);
}

void *vis_open_lib(const char *feature, std::initializer_list<const char *> names, int flags = RTLD_NOW | RTLD_LOCAL) {
    const std::string dir = vis_self_dir();
    std::string tried, why;
    for (const char *n : names) {
        if (!dir.empty())
            if (void *h = dlopen((dir + n).c_str(), flags)) return h;
        if (void *h = dlopen(n, flags)) return h;
        if (const char *e = dlerror()) why = e;
        tried += (tried.empty() ? "" : ", ") + std::string(n);
    }
    throw std::runtime_error(std::string(feature) + " needs a library that could not be loaded (" + tried + "): " + why);
}

template <class Fn>
Fn vis_sym(void *lib, const char *name) {
    if (void *p = dlsym(lib, name)) return (Fn)p;
    throw std::runtime_error(std::string("DeepSeek-V4.1 vision: cuBLAS library has no ") + name);
}

struct VisBlas {
    using CreateFn = cublasStatus_t (*)(cublasHandle_t *);
    using DestroyFn = cublasStatus_t (*)(cublasHandle_t);
    using SetStreamFn = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
    using GemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void *,
                                        const void *, cudaDataType, int, const void *, cudaDataType, int, const void *,
                                        void *, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
    using GemmBatchedFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void *,
                                             const void *, cudaDataType, int, long long int, const void *, cudaDataType, int,
                                             long long int, const void *, void *, cudaDataType, int, long long int, int,
                                             cublasComputeType_t, cublasGemmAlgo_t);
    CreateFn create = nullptr;
    DestroyFn destroy = nullptr;
    SetStreamFn set_stream = nullptr;
    GemmExFn gemm_ex = nullptr;
    GemmBatchedFn gemm_batched = nullptr;
};

const VisBlas &vis_blas() {
    static const VisBlas b = [] {
        const std::string dir = vis_self_dir();
        for (const char *lt : {"libcublasLt.so.13", "libcublasLt.so.12"})
            if (!dir.empty() && dlopen((dir + lt).c_str(), RTLD_NOW | RTLD_GLOBAL)) break;
        void *lib = vis_open_lib("DeepSeek-V4.1 vision", {"libcublas.so.13", "libcublas.so.12", "libcublas.so"});
        VisBlas out;
        out.create = vis_sym<VisBlas::CreateFn>(lib, "cublasCreate_v2");
        out.destroy = vis_sym<VisBlas::DestroyFn>(lib, "cublasDestroy_v2");
        out.set_stream = vis_sym<VisBlas::SetStreamFn>(lib, "cublasSetStream_v2");
        out.gemm_ex = vis_sym<VisBlas::GemmExFn>(lib, "cublasGemmEx");
        out.gemm_batched = vis_sym<VisBlas::GemmBatchedFn>(lib, "cublasGemmStridedBatchedEx");
        return out;
    }();
    return b;
}

void ck_cuda(cudaError_t e, const char *what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("vision cuda ") + what + ": " + cudaGetErrorString(e));
}

void ck_blas(cublasStatus_t s, const char *what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("vision cublas ") + what + ": status " + std::to_string((int)s));
}

struct DevBuf {
    void *ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }
    void alloc(size_t n) {
        reset();
        if (n == 0) return;
        ck_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
        bytes = n;
    }
    void reset() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
    }
    __nv_bfloat16 *bf16() const { return (__nv_bfloat16 *)ptr; }
    float *f32() const { return (float *)ptr; }
    int *i32() const { return (int *)ptr; }
};

struct VisBlock {
    DevBuf norm1;       // [D] f32
    DevBuf wqkv_w;      // [3D, D] bf16
    DevBuf wqkv_b;      // [3D] bf16
    DevBuf wo_w;        // [D, D] bf16
    DevBuf wo_b;        // [D] bf16
    DevBuf norm2;       // [D] f32
    DevBuf mlp_w1;      // [2*I, D] bf16
    DevBuf mlp_w2;      // [D, I] bf16
};

// ---- helpers ----

__device__ __forceinline__ float vis_bf16r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float vis_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float vis_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Convert FP32 array to BF16.
__global__ void k_vis_f32_to_bf16(__nv_bfloat16 *dst, const float *src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// x[i] = bf16(y[i] + bias[c]) with y the FP32 GEMM output: bias added in FP32, rounded once (as nn.Linear).
__global__ void k_vis_add_bias_bf16(__nv_bfloat16 *x, const float *y, const __nv_bfloat16 *bias, int rows, int cols) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    const int c = (int)(idx % cols);
    x[idx] = __float2bfloat16_rn(y[idx] + __bfloat162float(bias[c]));
}

// x[i] = bf16(x[i] + bf16(y[i] + bias[c])) with y the FP32 GEMM output
// (matches x = x + wo(o): Linear adds bias in FP32 and rounds once, then the residual add rounds)
__global__ void k_vis_add_bias_res_bf16(__nv_bfloat16 *x, const float *y, const __nv_bfloat16 *bias,
                                        int rows, int cols) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    const int c = (int)(idx % cols);
    const float yb = vis_bf16r(y[idx] + __bfloat162float(bias[c]));
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + yb);
}

// x[i] = bf16(x[i] + y[i])
__global__ void k_vis_add_res_bf16(__nv_bfloat16 *x, const __nv_bfloat16 *y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

// RMSNorm: out[r, c] = bf16(w[c] * (x[r, c] * rsqrt(mean(x[r]^2) + eps)))
// 1 block per row, 256 threads.
__global__ void k_vis_rmsnorm_bf16(__nv_bfloat16 *out, const __nv_bfloat16 *x, const float *w,
                                   int rows, int dim, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16 *xr = x + (size_t)r * dim;
    __nv_bfloat16 *yr = out + (size_t)r * dim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    ss = vis_warp_sum(ss);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = ss;
    __syncthreads();
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); i++) tot += sm[i];
        inv_rms = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float sc = inv_rms;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]) * sc * w[c];
        yr[c] = __float2bfloat16_rn(v);
    }
}

// Split QKV [N, 3 * H * D] (FP32 GEMM output; + bias [3 * H * D], rounded once to BF16 as nn.Linear)
// into contiguous Q, K, V [H, N, D],
// applying 2D RoPE to Q and K matching official inference/vision.py:get_vision_cos_sin & apply_rotary.
// rope_dim = D / 2 (e.g. 32), half = rope_dim / 2 (e.g. 16).
// freqs[k] = h_idx * inv_freq[k] for k < half; w_idx * inv_freq[k - half] for half <= k < rope_dim.
// Grid: (N, H), Block: D/2 threads (e.g. 32).
__global__ void k_vis_qkv_rope_split(__nv_bfloat16 *Q, __nv_bfloat16 *K, __nv_bfloat16 *V,
                                     const float *qkv, const __nv_bfloat16 *bias,
                                     const float *inv_freq, int n_h, int n_w, int H, int D) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int k = threadIdx.x;  // 0 .. D/2 - 1
    const int N = n_h * n_w;
    if (tok >= N || h >= H || k >= D / 2) return;

    const int hd = H * D;
    const int rope_dim = D / 2;
    const int half = rope_dim / 2;
    const int h_idx = tok / n_w;
    const int w_idx = tok % n_w;
    const float angle = (k < half) ? ((float)h_idx * inv_freq[k]) : ((float)w_idx * inv_freq[k - half]);
    float sin_a, cos_a;
    sincosf(angle, &sin_a, &cos_a);

    const float *row = qkv + (size_t)tok * (3 * hd);
    const size_t dst_base = ((size_t)h * N + tok) * D;

    // Q (slice 0)
    {
        const int c0 = h * D + k;
        const int c1 = c0 + rope_dim;
        const float x0 = vis_bf16r(row[c0] + __bfloat162float(bias[c0]));
        const float x1 = vis_bf16r(row[c1] + __bfloat162float(bias[c1]));
        Q[dst_base + k]            = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
        Q[dst_base + k + rope_dim] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
    }
    // K (slice 1)
    {
        const int c0 = hd + h * D + k;
        const int c1 = c0 + rope_dim;
        const float x0 = vis_bf16r(row[c0] + __bfloat162float(bias[c0]));
        const float x1 = vis_bf16r(row[c1] + __bfloat162float(bias[c1]));
        K[dst_base + k]            = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
        K[dst_base + k + rope_dim] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
    }
    // V (slice 2, no RoPE)
    {
        const int c0 = 2 * hd + h * D + k;
        const int c1 = c0 + rope_dim;
        V[dst_base + k]            = __float2bfloat16_rn(row[c0] + __bfloat162float(bias[c0]));
        V[dst_base + k + rope_dim] = __float2bfloat16_rn(row[c1] + __bfloat162float(bias[c1]));
    }
}

// Row-wise softmax: S [rows, cols] FP32 -> P [rows, cols] BF16. 1 block per row, 256 threads.
__global__ void k_vis_softmax_f32_to_bf16(__nv_bfloat16 *P, const float *S, int rows, int cols) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float *sr = S + (size_t)r * cols;
    __nv_bfloat16 *pr = P + (size_t)r * cols;

    float mx = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = fmaxf(mx, sr[c]);
    mx = vis_warp_max(mx);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
    __syncthreads();
    __shared__ float row_max;
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, sm[i]);
        row_max = m;
    }
    __syncthreads();
    const float m = row_max;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += expf(sr[c] - m);
    sum = vis_warp_sum(sum);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
    __syncthreads();
    __shared__ float inv_sum;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); i++) s += sm[i];
        inv_sum = 1.0f / s;
    }
    __syncthreads();
    const float inv = inv_sum;

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        pr[c] = __float2bfloat16_rn(expf(sr[c] - m) * inv);
    }
}

// Transpose [H, N, D] -> [N, H * D]
__global__ void k_vis_hnd_to_nhd(__nv_bfloat16 *dst, const __nv_bfloat16 *src, int H, int N, int D) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * H * D;
    if (idx >= total) return;
    const int d = (int)(idx % D);
    const size_t t = idx / D;
    const int h = (int)(t % H);
    const int tok = (int)(t / H);
    dst[idx] = src[((size_t)h * N + tok) * D + d];
}

// SwiGLU: gu [N, 2 * I] -> mid [N, I] where gate = gu[:, :I], up = gu[:, I:]
__global__ void k_vis_swiglu_bf16(__nv_bfloat16 *mid, const __nv_bfloat16 *gu, int N, int I) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)N * I;
    if (idx >= total) return;
    const int c = (int)(idx % I);
    const int r = (int)(idx / I);
    const __nv_bfloat16 *row = gu + (size_t)r * (2 * I);
    const float g = __bfloat162float(row[c]);
    const float u = __bfloat162float(row[I + c]);
    const float sg = vis_bf16r(g / (1.0f + expf(-g)));
    mid[idx] = __float2bfloat16_rn(sg * u);
}

// Aligner 3x3 unfold matching PyTorch:
//   x = x.view(n_h, n_w, D).permute(2, 0, 1)            # [D, n_h, n_w]
//   x = F.pad(x, (0, -n_w % r, 0, -n_h % r))            # [D, hp, wp]
//   x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)  # [gh * gw, D * r * r]
// Column layout in [gh * gw, D * r * r]: col = d * (r * r) + dr * r + dc.
__global__ void k_vis_unfold_bf16(__nv_bfloat16 *dst, const __nv_bfloat16 *src,
                                  int n_h, int n_w, int D, int r, int gh, int gw) {
    const int rr = r * r;
    const int out_cols = D * rr;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)gh * gw * out_cols;
    if (idx >= total) return;
    const int col = (int)(idx % out_cols);
    const int blk = (int)(idx / out_cols);
    const int bw = blk % gw;
    const int bh = blk / gw;
    const int d = col / rr;
    const int rem = col % rr;
    const int dr = rem / r;
    const int dc = rem % r;
    const int ih = bh * r + dr;
    const int iw = bw * r + dc;
    if (ih < n_h && iw < n_w) {
        dst[idx] = src[((size_t)ih * n_w + iw) * D + d];
    } else {
        dst[idx] = __float2bfloat16_rn(0.0f);
    }
}

// x = bf16(gelu(bf16(y + bias[c]))) with y the FP32 GEMM output [rows, cols]; exact erf GELU.
__global__ void k_vis_bias_gelu_bf16(__nv_bfloat16 *x, const float *y, const __nv_bfloat16 *bias, int rows, int cols) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    const int c = (int)(idx % cols);
    const float v = vis_bf16r(y[idx] + __bfloat162float(bias[c]));
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = __float2bfloat16_rn(g);
}

// Assemble full image span [n_span, out_dim] BF16 from delimiter vectors and aligned features.
__global__ void k_vis_assemble_span(__nv_bfloat16 *dst, const __nv_bfloat16 *aligned,
                                    const __nv_bfloat16 *img_start, const __nv_bfloat16 *img_newline,
                                    const __nv_bfloat16 *img_end,
                                    const int *types, const int *img_row, int n_span, int out_dim) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_span * out_dim;
    if (idx >= total) return;
    const int c = (int)(idx % out_dim);
    const int s = (int)(idx / out_dim);
    const int tp = types[s];
    const __nv_bfloat16 *src = nullptr;
    if (tp == DS_VIS_IMAGE_START) src = img_start;
    else if (tp == DS_VIS_IMAGE_NEW_LINE) src = img_newline;
    else if (tp == DS_VIS_IMAGE_END) src = img_end;
    else src = aligned + (size_t)img_row[s] * out_dim;
    dst[idx] = src[c];
}

// Row-major C [M, N] = A [M, K] @ B [N, K]^T (all BF16, FP32 accumulate).
void vis_gemm_nt(cublasHandle_t blas, const __nv_bfloat16 *A, const __nv_bfloat16 *B, __nv_bfloat16 *C,
                 int M, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    // Column-major: C_col [N, M] = B_col [K, N]^T @ A_col [K, M]
    ck_blas(vis_blas().gemm_ex(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                               N, M, K,
                               &alpha,
                               B, CUDA_R_16BF, K,
                               A, CUDA_R_16BF, K,
                               &beta,
                               C, CUDA_R_16BF, N,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "GemmEx");
}

// Row-major C [M, N] = A [M, K] @ B [N, K]^T (A, B BF16; C FP32; FP32 accumulate).
void vis_gemm_nt_f32(cublasHandle_t blas, const __nv_bfloat16 *A, const __nv_bfloat16 *B, float *C,
                     int M, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    ck_blas(vis_blas().gemm_ex(blas, CUBLAS_OP_T, CUBLAS_OP_N,
                               N, M, K,
                               &alpha,
                               B, CUDA_R_16BF, K,
                               A, CUDA_R_16BF, K,
                               &beta,
                               C, CUDA_R_32F, N,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "GemmEx");
}

const StTensor &vis_need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("vision: missing tensor " + name);
    return *t;
}

DevBuf upload_bf16_tensor(const StDir &f, const std::string &name, size_t expected_elems, cudaStream_t st) {
    const StTensor &t = vis_need(f, name);
    if (t.type != DT_BF16) throw std::runtime_error("vision: expected BF16 tensor for " + name);
    size_t elems = 1;
    for (uint64_t d : t.dims) elems *= (size_t)d;
    if (elems != expected_elems)
        throw std::runtime_error("vision: unexpected shape for " + name + " (got " + std::to_string(elems) +
                                 ", expected " + std::to_string(expected_elems) + ")");
    DevBuf buf(t.nbytes);
    ck_cuda(cudaMemcpyAsync(buf.ptr, f.data(t), t.nbytes, cudaMemcpyHostToDevice, st), "upload bf16");
    return buf;
}

DevBuf upload_f32_from_tensor(const StDir &f, const std::string &name, size_t expected_elems, cudaStream_t st) {
    const StTensor &t = vis_need(f, name);
    size_t elems = 1;
    for (uint64_t d : t.dims) elems *= (size_t)d;
    if (elems != expected_elems)
        throw std::runtime_error("vision: unexpected shape for " + name + " (got " + std::to_string(elems) +
                                 ", expected " + std::to_string(expected_elems) + ")");
    std::vector<float> tmp(elems);
    if (t.type == DT_F32) {
        memcpy(tmp.data(), f.data(t), elems * sizeof(float));
    } else if (t.type == DT_BF16) {
        const uint16_t *p = (const uint16_t *)f.data(t);
        for (size_t i = 0; i < elems; i++) {
            uint32_t u = (uint32_t)p[i] << 16;
            memcpy(&tmp[i], &u, 4);
        }
    } else {
        throw std::runtime_error("vision: expected F32/BF16 tensor for " + name);
    }
    DevBuf buf(elems * sizeof(float));
    ck_cuda(cudaMemcpyAsync(buf.ptr, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice, st), "upload f32");
    ck_cuda(cudaStreamSynchronize(st), "upload f32 sync");
    return buf;
}

}  // namespace

struct DsVision {
    DsVisionCfg cfg;
    cublasHandle_t blas = nullptr;
    DevBuf inv_freq;          // [rope_dim / 2] f32
    DevBuf patch_w, patch_b;  // [D, 3*P*P], [D] bf16
    std::vector<VisBlock> blocks;
    DevBuf final_norm;        // [D] f32
    DevBuf align_w1, align_b1;  // [out_dim, D*r*r], [out_dim] bf16
    DevBuf align_w2, align_b2;  // [out_dim, out_dim], [out_dim] bf16
    DevBuf image_start, image_newline, image_end;  // [out_dim] bf16
    size_t weight_bytes = 0;

    ~DsVision() {
        if (blas) vis_blas().destroy(blas);
    }
};

DsVision *ds_vision_create(const StDir &f, const DsVisionCfg &cfg, cudaStream_t st) {
    auto v = std::make_unique<DsVision>();
    v->cfg = cfg;
    ck_blas(vis_blas().create(&v->blas), "cublasCreate");

    const int D = cfg.dim;
    const int H = cfg.n_heads;
    const int I = cfg.inter_dim;
    const int P = cfg.patch_size;
    const int r = cfg.downsample_ratio;
    const int O = cfg.out_dim;
    if (D <= 0 || H <= 0 || D % H != 0 || (D / H) % 4 != 0)
        throw std::runtime_error("vision: invalid dim/n_heads configuration");

    const int head_dim = D / H;
    const int rope_dim = head_dim / 2;
    const int half = rope_dim / 2;
    std::vector<float> inv_f(half);
    for (int k = 0; k < half; k++) {
        inv_f[k] = 1.0f / powf(cfg.rope_theta, (2.0f * (float)k) / (float)rope_dim);
    }
    v->inv_freq.alloc((size_t)half * sizeof(float));
    ck_cuda(cudaMemcpyAsync(v->inv_freq.ptr, inv_f.data(), (size_t)half * sizeof(float), cudaMemcpyHostToDevice, st),
            "inv_freq");

    const size_t patch_in = (size_t)3 * P * P;
    v->patch_w = upload_bf16_tensor(f, "vision.patch_embed.proj.weight", (size_t)D * patch_in, st);
    v->patch_b = upload_bf16_tensor(f, "vision.patch_embed.proj.bias", (size_t)D, st);

    v->blocks.reserve(cfg.n_layers);
    for (int i = 0; i < cfg.n_layers; i++) {
        const std::string p = "vision.blocks." + std::to_string(i) + ".";
        VisBlock b;
        b.norm1  = upload_f32_from_tensor(f, p + "norm1.weight", (size_t)D, st);
        b.wqkv_w = upload_bf16_tensor(f, p + "attn.wqkv.weight", (size_t)3 * D * D, st);
        b.wqkv_b = upload_bf16_tensor(f, p + "attn.wqkv.bias", (size_t)3 * D, st);
        b.wo_w   = upload_bf16_tensor(f, p + "attn.wo.weight", (size_t)D * D, st);
        b.wo_b   = upload_bf16_tensor(f, p + "attn.wo.bias", (size_t)D, st);
        b.norm2  = upload_f32_from_tensor(f, p + "norm2.weight", (size_t)D, st);
        b.mlp_w1 = upload_bf16_tensor(f, p + "mlp.w1.weight", (size_t)2 * I * D, st);
        b.mlp_w2 = upload_bf16_tensor(f, p + "mlp.w2.weight", (size_t)D * I, st);
        v->blocks.push_back(std::move(b));
    }

    v->final_norm = upload_f32_from_tensor(f, "vision.norm.weight", (size_t)D, st);
    const size_t align_in = (size_t)D * r * r;
    v->align_w1 = upload_bf16_tensor(f, "aligner.w1.weight", (size_t)O * align_in, st);
    v->align_b1 = upload_bf16_tensor(f, "aligner.w1.bias", (size_t)O, st);
    v->align_w2 = upload_bf16_tensor(f, "aligner.w2.weight", (size_t)O * O, st);
    v->align_b2 = upload_bf16_tensor(f, "aligner.w2.bias", (size_t)O, st);

    v->image_start   = upload_bf16_tensor(f, "image_start", (size_t)O, st);
    v->image_newline = upload_bf16_tensor(f, "image_newline", (size_t)O, st);
    v->image_end     = upload_bf16_tensor(f, "image_end", (size_t)O, st);

    ck_cuda(cudaStreamSynchronize(st), "vision load sync");

    size_t tot = v->patch_w.bytes + v->patch_b.bytes + v->final_norm.bytes +
                 v->align_w1.bytes + v->align_b1.bytes + v->align_w2.bytes + v->align_b2.bytes +
                 v->image_start.bytes + v->image_newline.bytes + v->image_end.bytes;
    for (const auto &b : v->blocks)
        tot += b.norm1.bytes + b.wqkv_w.bytes + b.wqkv_b.bytes + b.wo_w.bytes + b.wo_b.bytes +
               b.norm2.bytes + b.mlp_w1.bytes + b.mlp_w2.bytes;
    v->weight_bytes = tot;
    fprintf(stderr, "stbl: deepseek_v41 vision loaded (%d blocks, %.1f MiB BF16 on GPU, pure CUDA/cuBLAS)\n",
            cfg.n_layers, (double)tot / (1024.0 * 1024.0));
    return v.release();
}

void ds_vision_free(DsVision *v) {
    delete v;
}

void ds_vision_encode_span(DsVision *v, const float *patches_f32, int n_vit_h, int n_vit_w,
                           const int *types, int n_span, uint16_t *out_bf16, cudaStream_t st) {
    if (!v) throw std::runtime_error("vision: encoder not initialized");
    const DsVisionCfg &c = v->cfg;
    const int D = c.dim, H = c.n_heads, head_dim = D / H, I = c.inter_dim, P = c.patch_size, r = c.downsample_ratio;
    const int O = c.out_dim;
    const int patch_in = 3 * P * P;
    if (n_vit_h <= 0 || n_vit_w <= 0 || n_vit_h > 512 || n_vit_w > 512)
        throw std::runtime_error("vision: invalid patch grid dimensions");
    const int N = n_vit_h * n_vit_w;
    if (N > 65536) throw std::runtime_error("vision: too many ViT patches (" + std::to_string(N) + ")");

    const int gh = (n_vit_h + r - 1) / r;
    const int gw = (n_vit_w + r - 1) / r;
    const int n_out = gh * gw;
    if (n_span <= 0) throw std::runtime_error("vision: empty image span");

    // Validate types and build img_row mapping for DS_VIS_IMAGE slots
    std::vector<int> img_row(n_span, 0);
    int img_cnt = 0;
    for (int s = 0; s < n_span; s++) {
        if (types[s] == DS_VIS_IMAGE) {
            img_row[s] = img_cnt++;
        } else if (types[s] != DS_VIS_IMAGE_START && types[s] != DS_VIS_IMAGE_NEW_LINE && types[s] != DS_VIS_IMAGE_END) {
            throw std::runtime_error("vision: invalid token type " + std::to_string(types[s]));
        }
    }
    if (img_cnt != n_out) {
        throw std::runtime_error("vision: IMAGE slot count (" + std::to_string(img_cnt) +
                                 ") != aligned grid (" + std::to_string(n_out) + ")");
    }

    ck_blas(vis_blas().set_stream(v->blas, st), "cublasSetStream");

    auto grid1d = [](size_t n) -> unsigned { return (unsigned)((n + 255) / 256); };

    // Ephemeral GPU workspace (RAII freed on return or exception)
    DevBuf d_patches_f32((size_t)N * patch_in * sizeof(float));
    DevBuf d_patches((size_t)N * patch_in * 2);
    DevBuf d_x((size_t)N * D * 2);
    DevBuf d_xn((size_t)N * D * 2);
    DevBuf d_qkv((size_t)N * 3 * D * sizeof(float));  // FP32 output of the biased GEMMs (patch embed, wqkv, wo)
    DevBuf d_Q((size_t)H * N * head_dim * 2);
    DevBuf d_K((size_t)H * N * head_dim * 2);
    DevBuf d_V((size_t)H * N * head_dim * 2);
    DevBuf d_O((size_t)H * N * head_dim * 2);
    DevBuf d_tmp((size_t)N * D * 2);
    DevBuf d_gu((size_t)N * 2 * I * 2);
    DevBuf d_mid((size_t)N * I * 2);

    const int BQ = std::min(128, N);
    DevBuf d_S((size_t)H * BQ * N * sizeof(float));
    DevBuf d_P((size_t)H * BQ * N * 2);

    // 1. Upload patches_f32 -> BF16 -> PatchEmbed
    ck_cuda(cudaMemcpyAsync(d_patches_f32.ptr, patches_f32, (size_t)N * patch_in * sizeof(float),
                            cudaMemcpyHostToDevice, st), "upload patches");
    k_vis_f32_to_bf16<<<grid1d((size_t)N * patch_in), 256, 0, st>>>(
        d_patches.bf16(), d_patches_f32.f32(), (size_t)N * patch_in);
    vis_gemm_nt_f32(v->blas, d_patches.bf16(), v->patch_w.bf16(), d_qkv.f32(), N, D, patch_in);
    k_vis_add_bias_bf16<<<grid1d((size_t)N * D), 256, 0, st>>>(d_x.bf16(), d_qkv.f32(), v->patch_b.bf16(), N, D);
    ck_cuda(cudaStreamSynchronize(st), "patch embed sync");
    d_patches_f32.reset();
    d_patches.reset();

    // 2. ViT blocks
    const float attn_scale = 1.0f / sqrtf((float)head_dim);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_qkv = (long long)N * head_dim;

    for (int l = 0; l < c.n_layers; l++) {
        const VisBlock &b = v->blocks[l];

        // Attention sub-block
        k_vis_rmsnorm_bf16<<<N, 256, 0, st>>>(d_xn.bf16(), d_x.bf16(), b.norm1.f32(), N, D, 1e-6f);
        vis_gemm_nt_f32(v->blas, d_xn.bf16(), b.wqkv_w.bf16(), d_qkv.f32(), N, 3 * D, D);
        k_vis_qkv_rope_split<<<dim3(N, H), head_dim / 2, 0, st>>>(
            d_Q.bf16(), d_K.bf16(), d_V.bf16(), d_qkv.f32(), b.wqkv_b.bf16(),
            v->inv_freq.f32(), n_vit_h, n_vit_w, H, head_dim);

        // Chunked bidirectional SDPA with FP32 scores + BF16 Tensor Core GEMMs
        for (int q0 = 0; q0 < N; q0 += BQ) {
            const int bq = std::min(BQ, N - q0);
            const long long stride_sp = (long long)bq * N;
            // S [H, bq, N] (FP32) = (1/sqrt(D)) * Q[:, q0:q0+bq, :] @ K^T
            ck_blas(vis_blas().gemm_batched(
                        v->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, bq, head_dim,
                        &attn_scale,
                        d_K.bf16(), CUDA_R_16BF, head_dim, stride_qkv,
                        d_Q.bf16() + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                        &zero,
                        d_S.f32(), CUDA_R_32F, N, stride_sp,
                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "SDPA QK^T");

            k_vis_softmax_f32_to_bf16<<<H * bq, 256, 0, st>>>(d_P.bf16(), d_S.f32(), H * bq, N);

            // O[:, q0:q0+bq, :] (BF16) = P [H, bq, N] @ V [H, N, D]
            ck_blas(vis_blas().gemm_batched(
                        v->blas, CUBLAS_OP_N, CUBLAS_OP_N,
                        head_dim, bq, N,
                        &one,
                        d_V.bf16(), CUDA_R_16BF, head_dim, stride_qkv,
                        d_P.bf16(), CUDA_R_16BF, N, stride_sp,
                        &zero,
                        d_O.bf16() + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                        H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "SDPA PV");
        }

        k_vis_hnd_to_nhd<<<grid1d((size_t)N * D), 256, 0, st>>>(d_xn.bf16(), d_O.bf16(), H, N, head_dim);
        vis_gemm_nt_f32(v->blas, d_xn.bf16(), b.wo_w.bf16(), d_qkv.f32(), N, D, D);
        k_vis_add_bias_res_bf16<<<grid1d((size_t)N * D), 256, 0, st>>>(d_x.bf16(), d_qkv.f32(), b.wo_b.bf16(), N, D);

        // MLP sub-block (SwiGLU, no bias)
        k_vis_rmsnorm_bf16<<<N, 256, 0, st>>>(d_xn.bf16(), d_x.bf16(), b.norm2.f32(), N, D, 1e-6f);
        vis_gemm_nt(v->blas, d_xn.bf16(), b.mlp_w1.bf16(), d_gu.bf16(), N, 2 * I, D);
        k_vis_swiglu_bf16<<<grid1d((size_t)N * I), 256, 0, st>>>(d_mid.bf16(), d_gu.bf16(), N, I);
        vis_gemm_nt(v->blas, d_mid.bf16(), b.mlp_w2.bf16(), d_tmp.bf16(), N, D, I);
        k_vis_add_res_bf16<<<grid1d((size_t)N * D), 256, 0, st>>>(d_x.bf16(), d_tmp.bf16(), (size_t)N * D);
    }

    // Free ViT scratch before Aligner buffers to keep peak memory minimal
    ck_cuda(cudaStreamSynchronize(st), "vit blocks sync");
    d_S.reset(); d_P.reset(); d_Q.reset(); d_K.reset(); d_V.reset(); d_O.reset();
    d_qkv.reset(); d_gu.reset(); d_mid.reset(); d_tmp.reset();

    // 3. Final ViT RMSNorm
    k_vis_rmsnorm_bf16<<<N, 256, 0, st>>>(d_xn.bf16(), d_x.bf16(), v->final_norm.f32(), N, D, 1e-6f);

    // 4. Aligner (3x3 unfold -> w1 + GELU -> w2)
    const int align_in = D * r * r;
    DevBuf d_unfold((size_t)n_out * align_in * 2);
    k_vis_unfold_bf16<<<grid1d((size_t)n_out * align_in), 256, 0, st>>>(
        d_unfold.bf16(), d_xn.bf16(), n_vit_h, n_vit_w, D, r, gh, gw);

    DevBuf d_af((size_t)n_out * O * sizeof(float));  // FP32 output of aligner w1 / w2
    DevBuf d_a1((size_t)n_out * O * 2);
    vis_gemm_nt_f32(v->blas, d_unfold.bf16(), v->align_w1.bf16(), d_af.f32(), n_out, O, align_in);
    k_vis_bias_gelu_bf16<<<grid1d((size_t)n_out * O), 256, 0, st>>>(d_a1.bf16(), d_af.f32(), v->align_b1.bf16(), n_out, O);

    DevBuf d_aligned((size_t)n_out * O * 2);
    vis_gemm_nt_f32(v->blas, d_a1.bf16(), v->align_w2.bf16(), d_af.f32(), n_out, O, O);
    k_vis_add_bias_bf16<<<grid1d((size_t)n_out * O), 256, 0, st>>>(d_aligned.bf16(), d_af.f32(), v->align_b2.bf16(), n_out, O);

    // 5. Assemble full image span [n_span, O] BF16 with delimiter embeddings
    DevBuf d_types((size_t)n_span * sizeof(int));
    DevBuf d_img_row((size_t)n_span * sizeof(int));
    DevBuf d_span((size_t)n_span * O * 2);
    ck_cuda(cudaMemcpyAsync(d_types.ptr, types, (size_t)n_span * sizeof(int), cudaMemcpyHostToDevice, st), "types");
    ck_cuda(cudaMemcpyAsync(d_img_row.ptr, img_row.data(), (size_t)n_span * sizeof(int), cudaMemcpyHostToDevice, st), "img_row");

    k_vis_assemble_span<<<grid1d((size_t)n_span * O), 256, 0, st>>>(
        d_span.bf16(), d_aligned.bf16(), v->image_start.bf16(), v->image_newline.bf16(), v->image_end.bf16(),
        d_types.i32(), d_img_row.i32(), n_span, O);

    ck_cuda(cudaMemcpyAsync(out_bf16, d_span.ptr, (size_t)n_span * O * 2, cudaMemcpyDeviceToHost, st), "d2h span");
    ck_cuda(cudaStreamSynchronize(st), "vision encode sync");
}

#endif  // STBL_VISION_HAVE_CUBLAS
