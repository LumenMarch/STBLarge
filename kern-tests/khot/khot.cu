// stblarge-khot-1129 的测核小库（任务第 1 步用 Sparky 现有的 nvcc 编成 libkhot.so：
//   /usr/local/cuda/bin/nvcc -O2 -std=c++17 -arch=<sm> -Xcompiler -fPIC -shared -Xptxas=-v khot.cu -o libkhot.so）。
// ctypes 载入，与被测的 libstbl.so 在同一进程、同一 CUDA 上下文。不含被测核、不改引擎：被测核由 Python 经各库已导出的入口直接发射，本库只在发射前后
// 排「冲 L2 [→ 重写输入] → 起点事件」与「终点事件 → 同步」，另有一个纯读核当「同字节纯读」臂。不删任何文件。
//   kh_pre 的 mode：0 不冲；1 普通读 96 MiB（L2 按 evict-normal 分配：原有的行全被挤掉，= 旧测法 torch FLUSH.sum() 的作用）；2 普通写 96 MiB（= 旧的 GLM
//     p7 kbench 的 flush.fill_(1.0)）；3 __ldcs 读 96 MiB（evict-first，= kspread）。rewrite_n > 0：冲完再把 src 的 rewrite_n 字节拷到 dst（输入向量；
//     写进 L2，等同引擎里上一个核刚写出它）。之后记起点事件；调用方紧接着用 ctypes 发被测核（发射在冲 L2 还在跑时就入队，GPU 不空闲），再调 kh_post。
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

namespace {

float4 *g_flush = nullptr;
float *g_sink = nullptr;
uint32_t *g_rsum = nullptr;
cudaEvent_t g_ev[2];
char g_err[512];
constexpr size_t kFlushBytes = (size_t)96 << 20;

int fail(const char *what, cudaError_t e) {
    snprintf(g_err, sizeof g_err, "%s: %d (%s)", what, (int)e, cudaGetErrorString(e));
    return 0;
}

__global__ void kh_flush_plain(const float4 *p, size_t n, float *sink) {
    float s = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = p[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 1234.5f) *sink = s;
}
__global__ void kh_flush_write(float4 *p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = make_float4(1.f, 1.f, 1.f, 1.f);
}
__global__ void kh_flush_cs(const float4 *p, size_t n, float *sink) {
    float s = 0.f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = __ldcs(p + i);
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 1234.5f) *sink = s;
}
__global__ void kh_copy(uint4 *dst, const uint4 *src, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = __ldcs(src + i);
}
// 纯读：16 B __ldcs、grid-stride（= 引擎 ops/bw_probe.cu 的读法），每个字进校验和。
__global__ void kh_read_k(const uint4 *p, size_t n, uint32_t *out) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        s += v.x + v.y + v.z + v.w;
    }
    atomicAdd(out, s);
}

}  // namespace

extern "C" {

const char *kh_err() { return g_err; }

int kh_init() {
    cudaError_t e = cudaFree(0);
    if (e != cudaSuccess) return fail("cudaFree(0)", e);
    if ((e = cudaMalloc(&g_flush, kFlushBytes)) || (e = cudaMalloc(&g_sink, 16)) || (e = cudaMalloc(&g_rsum, 16))) return fail("cudaMalloc", e);
    if ((e = cudaMemset(g_flush, 1, kFlushBytes))) return fail("cudaMemset", e);
    for (int i = 0; i < 2; i++)
        if ((e = cudaEventCreate(&g_ev[i]))) return fail("cudaEventCreate", e);
    return (e = cudaDeviceSynchronize()) == cudaSuccess ? 1 : fail("sync", e);
}

uint64_t kh_dev(uint64_t n) {
    void *p = nullptr;
    const cudaError_t e = cudaMalloc(&p, n < 16 ? 16 : n);
    return e == cudaSuccess ? (uint64_t)p : (uint64_t)fail("cudaMalloc", e);
}
int kh_h2d(uint64_t dst, const void *src, uint64_t n) {
    const cudaError_t e = cudaMemcpy((void *)dst, src, n, cudaMemcpyHostToDevice);
    return e == cudaSuccess ? 1 : fail("h2d", e);
}
int kh_d2h(void *dst, uint64_t src, uint64_t n) {
    const cudaError_t e = cudaMemcpy(dst, (const void *)src, n, cudaMemcpyDeviceToHost);
    return e == cudaSuccess ? 1 : fail("d2h", e);
}
int kh_d2d(uint64_t dst, uint64_t src, uint64_t n) {
    const cudaError_t e = cudaMemcpy((void *)dst, (const void *)src, n, cudaMemcpyDeviceToDevice);
    return e == cudaSuccess ? 1 : fail("d2d", e);
}
int kh_sync() {
    const cudaError_t e = cudaDeviceSynchronize();
    return e == cudaSuccess ? 1 : fail("sync", e);
}

void kh_pre(int mode, uint64_t dst, uint64_t src, uint64_t rewrite_n) {
    if (mode == 1) kh_flush_plain<<<192, 256>>>(g_flush, kFlushBytes / 16, g_sink);
    if (mode == 2) kh_flush_write<<<192, 256>>>(g_flush, kFlushBytes / 16);
    if (mode == 3) kh_flush_cs<<<192, 256>>>(g_flush, kFlushBytes / 16, g_sink);
    if (rewrite_n >= 16) kh_copy<<<96, 256>>>((uint4 *)dst, (const uint4 *)src, rewrite_n / 16);
    cudaEventRecord(g_ev[0]);
}

// 终点事件、同步；返回起点到终点的毫秒，出错返回 −1（原因在 kh_err）。
float kh_post() {
    cudaEventRecord(g_ev[1]);
    cudaEventSynchronize(g_ev[1]);
    float ms = -1.f;
    cudaEventElapsedTime(&ms, g_ev[0], g_ev[1]);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fail("kh_post", e);
        return -1.f;
    }
    return ms;
}

// 纯读臂：读 [p, p + n) 的 16 B 整字（n 向下取整到 16 的倍数），累加进 g_rsum（kh_read_reset 在 kh_pre 之前清零，不进计时）。返回 1 = 发射成功。
void kh_read_reset() { cudaMemsetAsync(g_rsum, 0, 4); }
int kh_read(uint64_t p, uint64_t n) {
    kh_read_k<<<192, 256>>>((const uint4 *)p, n / 16, g_rsum);
    return cudaGetLastError() == cudaSuccess;
}
uint32_t kh_read_sum() {
    uint32_t h = 0;
    cudaMemcpy(&h, g_rsum, 4, cudaMemcpyDeviceToHost);
    return h;
}

}  // extern "C"

extern "C" int kh11_map(size_t n, void **host, void **device) {
    cudaError_t e = cudaHostAlloc(host,n,cudaHostAllocMapped);
    if (!e) e = cudaHostGetDevicePointer(device,*host,0);
    return e == cudaSuccess ? 1 : fail("mapped buffer",e);
}
extern "C" void kh11_unmap(void *host) { cudaFreeHost(host); }
extern "C" int kh11_stream(cudaStream_t *out) {
    return cudaStreamCreateWithFlags(out,cudaStreamNonBlocking) == cudaSuccess;
}
extern "C" void kh11_close_stream(cudaStream_t st) { cudaStreamDestroy(st); }

extern "C" int kh11_sms() {
    int device, sms;
    return cudaGetDevice(&device) || cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device) ? 0 : sms;
}

extern "C" int kh11_sync_error() {
    const cudaError_t e = cudaDeviceSynchronize();
    fprintf(stderr,"kc10 test synchronization: %s (%d)\n",cudaGetErrorString(e),int(e));
    return e == cudaErrorIllegalInstruction || e == cudaErrorLaunchFailure;
}
