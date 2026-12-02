// stblarge-hy4-f12n-chk-1128 的只读臂（测速对照，不进引擎）：照两个生产核的读法读权重、不解码不乘加，每个读到的 32 位字加进校验和。
//   k_rd_f12   = ops/expert_f12.cu k_gemv_f12_cols 的网格（128 线程、每 warp 4 行、ceil(rows / 16) × 矩阵数）、行记录一条 __ldcs(uint4)、
//                每段六条 __ldcs(uint4)（四条 raw、两条 index，地址同 ld(s)）、段 0 先读、提前一段读；8 个 lane 各把行记录计一次。
//                out[e * rows + r] = 该行 8 个 lane 的和（行记录 × 8 + 该行全部 dense 字）。
//   k_rd_wv12  = ops/gemv_wv_f12.cu k_gemv_wv_f12 的网格（rows ≥ 4096 时 256 线程，否则 64；每 warp 4 行）、四行各自的记录（start、base、
//                cnt[lane]）、每段每行一条 __ldcs(uint4) + 一条 __ldcs(uint2)（地址同 load(s)）、段 0 先读、提前一段读；不写共享内存。
//                out[rw / 4] = 该 warp 的和（四行的 dense 字 + Σ行 (Σlane cnt + 32 start + 32 base)）。
// 与完整核的差别（只读臂本来就该不同的）：没有 pdl_wait、没有解码 / 乘加 / 归约 / 写回，k_rd_wv12 没有共享内存与 __syncwarp；寄存器与驻留数可以不同。
// 编法：nvcc -O2 -std=c++17 -arch=<同库> -Xcompiler -fPIC -shared -Xptxas=-v kcread.cu -o libkcread.so（任务第 1 步）。
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

struct RdF12 {
    const uint8_t *w[16];
};

__device__ __forceinline__ uint32_t wsum(const uint4 &v) { return v.x + v.y + v.z + v.w; }

__global__ void __launch_bounds__(128) k_rd_f12(RdF12 b, int rows, int k, uint32_t *out) {
    const int e = blockIdx.y;
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;
    const size_t rowb = (size_t)k / 2 * 3;
    const uint8_t *wr = b.w[e] + (size_t)r * rowb;
    uint4 R[4], N[2];
    auto ld = [&](int s) {
        const uint4 *q = (const uint4 *)(wr + (size_t)s * 768);
#pragma unroll
        for (int i = 0; i < 4; i++) R[i] = __ldcs(q + i * 8 + j);
#pragma unroll
        for (int i = 0; i < 2; i++) N[i] = __ldcs(q + 32 + i * 8 + j);
    };
    const uint4 rec = __ldcs((const uint4 *)(b.w[e] + (size_t)rows * rowb) + r);
    ld(0);
    uint32_t sum = wsum(rec);
    const int ns = k / 512;
    for (int s = 0; s < ns; s++) {
        const uint4 Rc[4] = {R[0], R[1], R[2], R[3]}, Nc[2] = {N[0], N[1]};
        if (s + 1 < ns) ld(s + 1);
        sum += wsum(Rc[0]) + wsum(Rc[1]) + wsum(Rc[2]) + wsum(Rc[3]) + wsum(Nc[0]) + wsum(Nc[1]);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    if (j == 0 && rb < rows) out[(size_t)e * rows + r] = sum;
}

__global__ void k_rd_wv12(const uint8_t *dense, const uint8_t *rec, int rows, int k, uint32_t *out) {
    const int lane = threadIdx.x & 31;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4);
    const int ns = k / 512;
    const uint8_t *d0 = dense + (size_t)rw * ns * 768;
    uint32_t sum = 0;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint8_t *R = rec + (size_t)(rw + q) * 48;
        sum += (uint32_t)R[16 + lane] + *(const uint32_t *)R + (uint32_t)R[4];  // cnt[lane]、start、base（Wv12Rec 的偏移 16 + lane、0、4）
    }
    uint4 nr[4];
    uint2 nn[4];
    auto load = [&](int s) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint8_t *p = d0 + ((size_t)q * ns + s) * 768;
            nr[q] = __ldcs((const uint4 *)p + lane);
            nn[q] = __ldcs((const uint2 *)(p + 512) + lane);
        }
    };
    load(0);
    for (int s = 0; s < ns; s++) {
#pragma unroll
        for (int q = 0; q < 4; q++) sum += wsum(nr[q]) + nn[q].x + nn[q].y;
        if (s + 1 < ns) load(s + 1);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0 && rb < rows) out[rw / 4] = sum;
}

}  // namespace

extern "C" {

// n ≤ 16 个同形状的 f12 块（rows × k）：k_rd_f12，out[n][rows]。返回 0 = 形状不对或启动失败。
int kc_rd_f12(const void *const *w, int n, int rows, int k, uint32_t *out, cudaStream_t st) {
    if (n < 1 || n > 16 || rows < 4 || rows % 4 || k < 512 || k % 512) return 0;
    RdF12 b = {};
    for (int j = 0; j < n; j++) b.w[j] = (const uint8_t *)w[j];
    k_rd_f12<<<dim3((rows + 15) / 16, n), 128, 0, st>>>(b, rows, k, out);
    return cudaGetLastError() == cudaSuccess;
}

// 一个 wv12 块（dense、rec 两段）：k_rd_wv12，out[rows / 4]。返回 0 = 形状不对或启动失败。
int kc_rd_wv12(const void *dense, const void *rec, int rows, int k, uint32_t *out, cudaStream_t st) {
    if (rows < 4 || rows % 4 || k < 512 || k % 512) return 0;
    const int threads = rows >= 4096 ? 256 : 64;
    k_rd_wv12<<<(rows + threads / 8 - 1) / (threads / 8), threads, 0, st>>>((const uint8_t *)dense, (const uint8_t *)rec, rows, k, out);
    return cudaGetLastError() == cudaSuccess;
}

}  // extern "C"
