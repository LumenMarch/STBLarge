// Qwen4Exp's weight-streaming skeleton, shared by kernels_xpipe.cu (NVFP4 experts) and kernels_mxpipe.cu (MXFP8 projections): a warp
// copies its rows' bytes of the next stages into its own ring of NS stages in shared memory with 16-byte asynchronous copies
// (cp.async, PTX 7.0, sm_80+), keeps NS - 1 stages in flight, and its lanes then read their MMA fragments from shared memory. Nothing
// here knows a format: the kernels decode and multiply in their own code, in their reference kernels' arithmetic and order. Device
// functions and one host helper (ks_roll_d), each including unit's own copy in its anonymous namespace.
#pragma once
#include "models/qwen4_exp/kq_nvfp4.h"  // kq_l2_roll_d

#include <stdint.h>

namespace {

__device__ __forceinline__ void ks_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
// 8 bytes, through L1 (only for bytes no kernel writes during the launch: resident weights)
__device__ __forceinline__ void ks_cp8(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void ks_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void ks_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
// rows x bytes (bytes a multiple of 16; src rows stride bytes apart, 16-byte aligned) into dst rows pitch bytes apart, the warp's 32
// lanes taking the 16-byte chunks in turn.
__device__ __forceinline__ void ks_rows(uint8_t *dst, int pitch, const uint8_t *src, size_t stride, int rows, int bytes, int lane) {
    const int ch = bytes / 16;
    for (int i = lane; i < rows * ch; i += 32) ks_cp16(dst + i / ch * pitch + i % ch * 16, src + (size_t)(i / ch) * stride + i % ch * 16);
}
// Rolling L2 prefetch (STBL_QW_L2_ROLL): cp.async reads straight from memory arrive at about 183 GB/s, bytes prefetched into L2 a
// short lead ahead at about 230 (kernel probe 4, the expert kernel's two rates), so a stream prefetches the stage it will copy D stages
// later. Here: rows x bytes of src (rows stride bytes apart), each 128-byte line whose first byte is among them, so that a stream's
// successive stages prefetch every line once whatever their alignment.
__device__ __forceinline__ void ks_pf_rows(const uint8_t *src, size_t stride, int rows, int bytes, int lane) {
    for (int r = lane; r < rows; r += 32) {
        const uintptr_t a = (uintptr_t)(src + (size_t)r * stride);
        for (uintptr_t p = (a + 127) & ~(uintptr_t)127; p < a + (uintptr_t)bytes; p += 128) pdl_prefetch((const void *)p);
    }
}
// The stages ahead (kq_l2_roll_d, or so that the grid's lead is an eighth of L2: kernel probe 4, lines prefetched 7.5 MiB of traffic
// ahead stayed in its 24 MiB L2 and 11 MiB ahead were evicted before use) for warps streaming stage bytes each at once.
inline int ks_roll_d(int stage_bytes, long warps) {
    if (kq_l2_roll_d > 0) return kq_l2_roll_d;
    static const int l2 = [] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess ? v : 0;
    }();
    const long d = (long)l2 / 8 / ((long)stage_bytes * (warps > 0 ? warps : 1));
    return d < 1 ? 1 : d > 64 ? 64 : (int)d;
}

}  // namespace
