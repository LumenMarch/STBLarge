// hostcheck stub: just enough of the CUDA runtime API for a host-only clang -fsyntax-only of stbl/model.cu
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorNotReady = 600 };
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUgraph_st *cudaGraph_t;
typedef struct CUgraphExec_st *cudaGraphExec_t;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum { cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2, cudaEventRecordExternal = 1 };
enum cudaStreamCaptureMode { cudaStreamCaptureModeThreadLocal = 1 };
const char *cudaGetErrorString(cudaError_t);
struct cudaDeviceProp {
    char name[256];
};
#define STUB(name) template <class... A> inline cudaError_t name(A...) { return 0; }
STUB(cudaDeviceGetStreamPriorityRange) STUB(cudaDeviceSynchronize) STUB(cudaEventCreate) STUB(cudaEventCreateWithFlags)
STUB(cudaEventElapsedTime) STUB(cudaEventQuery) STUB(cudaEventRecord) STUB(cudaEventRecordWithFlags) STUB(cudaEventSynchronize)
STUB(cudaFree) STUB(cudaFreeHost) STUB(cudaGraphDestroy) STUB(cudaGraphInstantiate) STUB(cudaGraphLaunch) STUB(cudaMalloc)
STUB(cudaMallocHost) STUB(cudaMemcpy) STUB(cudaMemcpyAsync) STUB(cudaMemGetInfo) STUB(cudaMemset) STUB(cudaMemsetAsync)
STUB(cudaStreamBeginCapture) STUB(cudaStreamCreateWithFlags) STUB(cudaStreamCreateWithPriority) STUB(cudaStreamDestroy)
STUB(cudaStreamEndCapture) STUB(cudaStreamSynchronize) STUB(cudaStreamWaitEvent) STUB(cudaEventDestroy)
STUB(cudaHostAlloc) STUB(cudaGetLastError) STUB(cudaStreamQuery) STUB(cudaGraphExecDestroy) STUB(cudaSetDevice)
STUB(cudaGetDeviceProperties)
#undef STUB
