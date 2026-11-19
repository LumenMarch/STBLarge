// V1 load_order.cpp: the hostcheck stub of the CUDA driver API, cuMemAlloc recorded (cuda_runtime.h here)
#pragma once
#include "cuda_runtime.h"
typedef int CUresult;
enum { CUDA_SUCCESS = 0 };
typedef unsigned long long CUdeviceptr;
typedef cudaStream_t CUstream;
typedef unsigned long long CUmemGenericAllocationHandle;
enum CUmemLocationType { CU_MEM_LOCATION_TYPE_DEVICE = 1, CU_MEM_LOCATION_TYPE_HOST_NUMA = 3 };
enum CUmemAllocationType { CU_MEM_ALLOCATION_TYPE_PINNED = 1 };
enum { CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1, CU_STREAM_WAIT_VALUE_GEQ = 1,
       CU_STREAM_WRITE_VALUE_DEFAULT = 0 };
enum CUmoduleLoadingMode { CU_MODULE_EAGER_LOADING = 1, CU_MODULE_LAZY_LOADING = 2 };
struct CUmemLocation { CUmemLocationType type; int id; };
struct CUmemAllocationProp { CUmemAllocationType type; int requestedHandleTypes; CUmemLocation location; void *win32HandleMetaData; };
struct CUmemAccessDesc { CUmemLocation location; int flags; };
#define STUB(name) template <class... A> inline CUresult name(A...) { return 0; }
STUB(cuMemAddressFree) STUB(cuMemAddressReserve) STUB(cuMemCreate) STUB(cuMemGetAllocationGranularity)
STUB(cuMemMap) STUB(cuMemRelease) STUB(cuMemSetAccess) STUB(cuMemsetD32) STUB(cuMemUnmap) STUB(cuModuleGetLoadingMode)
STUB(cuStreamWaitValue32) STUB(cuStreamWriteValue32) STUB(cuMemFree)
#undef STUB
inline CUresult cuMemAlloc(CUdeviceptr *p, size_t n) { *p = (CUdeviceptr)(uintptr_t)v1_device('c', n); return 0; }
