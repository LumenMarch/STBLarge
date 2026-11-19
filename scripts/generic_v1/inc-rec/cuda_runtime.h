// V1 load_order.cpp: the hostcheck stub of the CUDA runtime API (scripts/hostcheck/inc), but the allocations are recorded in
// order with their sizes (v1_allocs) and get addresses: device memory a fake one past the last, pinned host memory real
// page-aligned memory (the engine writes some of it on the host). Nothing runs on a device.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorNotReady = 600 };
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUgraph_st *cudaGraph_t;
typedef struct CUgraphExec_st *cudaGraphExec_t;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2, cudaEventRecordExternal = 1 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal = 1 };
inline const char *cudaGetErrorString(cudaError_t) { return "stub"; }
struct cudaDeviceProp {
    char name[256];
};
struct V1Alloc {
    char kind;  // d: cudaMalloc, h: cudaMallocHost / cudaHostAlloc, c: cuMemAlloc, f: cudaFree, s: a stream, e: an event
    size_t bytes;
};
inline std::vector<V1Alloc> &v1_allocs() {
    static std::vector<V1Alloc> v;
    return v;
}
inline void *v1_device(char kind, size_t n) {
    static uintptr_t next = (uintptr_t)1 << 44;
    v1_allocs().push_back({kind, n});
    void *p = (void *)next;
    next += (n + 4095) / 4096 * 4096 + 4096;
    return p;
}
inline void *v1_host(size_t n) {
    v1_allocs().push_back({'h', n});
    return aligned_alloc(4096, (n + 4095) / 4096 * 4096 + 4096);
}
template <class T>
inline cudaError_t cudaMalloc(T **p, size_t n) { *p = (T *)v1_device('d', n); return 0; }
template <class T>
inline cudaError_t cudaMallocHost(T **p, size_t n) { *p = (T *)v1_host(n); return 0; }
template <class T, class F>
inline cudaError_t cudaHostAlloc(T **p, size_t n, F) { *p = (T *)v1_host(n); return 0; }
template <class T>
inline cudaError_t cudaFree(T *) { v1_allocs().push_back({'f', 0}); return 0; }
template <class F>
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, F) { v1_allocs().push_back({'s', 0}); *s = nullptr; return 0; }
template <class F, class P>
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t *s, F, P) { v1_allocs().push_back({'s', 0}); *s = nullptr; return 0; }
inline cudaError_t cudaEventCreate(cudaEvent_t *e) { v1_allocs().push_back({'e', 0}); *e = nullptr; return 0; }
template <class F>
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, F) { v1_allocs().push_back({'e', 0}); *e = nullptr; return 0; }
#define STUB(name) template <class... A> inline cudaError_t name(A...) { return 0; }
STUB(cudaDeviceGetStreamPriorityRange) STUB(cudaDeviceSynchronize)
STUB(cudaEventElapsedTime) STUB(cudaEventQuery) STUB(cudaEventRecord) STUB(cudaEventRecordWithFlags) STUB(cudaEventSynchronize)
STUB(cudaFreeHost) STUB(cudaGraphDestroy) STUB(cudaGraphInstantiate) STUB(cudaGraphLaunch)
STUB(cudaMemcpy) STUB(cudaMemcpyAsync) STUB(cudaMemGetInfo) STUB(cudaMemset) STUB(cudaMemsetAsync)
STUB(cudaStreamBeginCapture) STUB(cudaStreamDestroy)
STUB(cudaStreamEndCapture) STUB(cudaStreamSynchronize) STUB(cudaStreamWaitEvent) STUB(cudaEventDestroy)
STUB(cudaGetLastError) STUB(cudaStreamQuery) STUB(cudaGraphExecDestroy) STUB(cudaSetDevice)
STUB(cudaGetDeviceProperties)
#undef STUB
