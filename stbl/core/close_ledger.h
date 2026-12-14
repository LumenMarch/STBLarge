// What stbl_close frees (core/close_ledger.cpp, a compile unit of its own linked last): the device and pinned host buffers the
// engine's compile unit (stbl/model.cu and what it includes) allocates, each noted with the model it belongs to. stbl/model.cu
// includes this header before its own code, so its cudaMalloc / cudaMallocHost / cudaFree / cudaFreeHost calls go through
// the ledger; the other compile units call the CUDA runtime as before (each frees its own: leaf, sampling, the output head's rows,
// the x64 store's decode). A buffer is a model's when it is allocated while that model is being opened (stbl_open, any thread),
// or while that model is the only one open; with several open, a buffer allocated outside an open is noted for none and stays
// till the process ends, as before. A process-wide cache that must outlive a model is allocated with the name in parentheses,
// `(cudaMalloc)(&p, n)`, which no macro replaces.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>

#define STBL_LEDGER_FN __attribute__((visibility("hidden")))

extern "C" {
STBL_LEDGER_FN cudaError_t stbl_ledger_malloc(void **p, size_t bytes);
STBL_LEDGER_FN cudaError_t stbl_ledger_malloc_host(void **p, size_t bytes);
STBL_LEDGER_FN cudaError_t stbl_ledger_free(void *p);
STBL_LEDGER_FN cudaError_t stbl_ledger_free_host(void *p);
// A mapping the unit made of a kernel object it owns (an io_uring's rings, core/io_uring.cu ring_setup): unmapped with the model's
// buffers. The rings stay alive while any mapping of them is (closing the ring's descriptor is not enough), and with them the
// read buffers registered with the ring stay pinned; nothing else unmaps them.
STBL_LEDGER_FN void stbl_ledger_mapped(void *p, size_t bytes);
// A process-wide cache of another compile unit that grows with each model opened (e.g. per stream, and every load makes new
// streams): fn frees it; called by stbl_ledger_release when no model is open any more. Registered at each load (kept once).
STBL_LEDGER_FN void stbl_ledger_on_idle(void (*fn)(void));
// stbl_open: m's allocations start (any thread; STBL_LOAD_FAIL=alloc:K, a test of the load's error path: its K-th device or
// pinned buffer is refused as out of memory) ...
STBL_LEDGER_FN void stbl_ledger_open(const void *m);
// ... and end; ok: m is open (it owns what is allocated while it is the only open model; a failed load is opened too and then
// closed, stbl_close freeing what it took), else its buffers are noted for none.
STBL_LEDGER_FN void stbl_ledger_opened(const void *m, int ok);
// stbl_close, once nothing of m runs (its threads joined, the device synchronized, m deleted): with free_them, frees m's buffers
// and prints one line; without, they are noted for none (left to the process's end). Either way the STBL_* variables m's load
// set, changed or removed (and nothing changed since) are put back. Returns how many models are still open.
STBL_LEDGER_FN int stbl_ledger_release(const void *m, int free_them);
}

#define cudaMalloc(p, bytes) stbl_ledger_malloc((void **)(p), (bytes))
#define cudaMallocHost(p, bytes) stbl_ledger_malloc_host((void **)(p), (bytes))
#define cudaFree(p) stbl_ledger_free((void *)(p))
#define cudaFreeHost(p) stbl_ledger_free_host((void *)(p))
