// hostcheck: force-included before stbl/model.cu. CUDA's function qualifiers (the model.cu compile unit has no device
// code); on macOS also stand-ins for the Linux-only names it uses (inc-mac/ has linux/io_uring.h).
#pragma once
#include <fcntl.h>
#define __global__
#define __device__
#define __host__
#ifdef __APPLE__
#include <pthread.h>
#include <sys/mman.h>
#define O_DIRECT 0x4000
#define POSIX_FADV_DONTNEED 4
static inline int posix_fadvise(int, long, long, int) { return 0; }
#define MAP_POPULATE 0
#define STATX_DIOALIGN 0x2000U
struct statx { unsigned stx_mask; unsigned stx_dio_mem_align, stx_dio_offset_align; };
static inline int statx(int, const char *, int, unsigned, struct statx *) { return 0; }
typedef struct { unsigned long bits[16]; } cpu_set_t;
#define CPU_ZERO(s) ((void)(s))
#define CPU_SET(c, s) ((void)(c), (void)(s))
static inline int pthread_setaffinity_np(pthread_t, size_t, const cpu_set_t *) { return 0; }
#define CPU_ISSET(c, s) ((void)(c), (void)(s), 0)
#define CPU_SETSIZE 1024
static inline int sched_getaffinity(int, size_t, cpu_set_t *) { return -1; }
#endif
