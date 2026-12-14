// STBL_HEAD_ROWS (default off; core/head_rows.cpp, a compile unit of its own linked last): the output head's BF16 matrix
// [rows][k] off the device. A screened forward reads the candidate rows it needs from the checkpoint tensor holding the same
// bytes into a pinned buffer and runs the screen's own kernels on them there (stbl_head_screen_sel / _fin, ops/head_screen.cu);
// a full head (prefill's last position, a forward past the screen's cap, STBL_HEAD_SCREEN=2, logits asked for) streams the
// tensor through that buffer, stbl_gemv_bf16_n on each chunk of rows. =2: the device copy stays and every result from the
// drive is compared bit for bit with the one from it (plus a self-test at load).
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// After the load's last use of the device copy `head`: the rows from `path` at `offset` (rows x k BF16, row-major), a buffer of
// cap rows (the screen's cap: a position's candidates fit it), npos positions per call at most. Returns the pointer the engine
// passes as the head from now on (mode 1: an address range with no memory behind it; mode 2: head itself); *buf_bytes the
// memory it took. Throws on failure.
void *stbl_hr_open(int mode, const void *head, const char *path, uint64_t offset, int rows, int k, int cap, int npos,
                   cudaStream_t st, size_t *buf_bytes);
// The hooks at the top of stbl_head_screen and stbl_gemv_bf16_n: 0 (nothing done) unless w is that pointer.
int stbl_hr_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap,
                   void *scratch, cudaStream_t st);
int stbl_hr_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
                 cudaStream_t st);
// 1: w is the head the hooks take (mode 1: no memory behind it; mode 2: the device copy, each use also run from the drive).
int stbl_hr_owns(const void *w);
// The hook of core/sample.cu's stbl_head_screen_fin (sampling's candidates of a verify forward: count [n], cand [n][cap], rows
// w[cand]): their rows from the drive into the buffer and the same kernels on them, into out and val (mode 2: from the device copy,
// the drive's compared). 0 (nothing done) unless w is that pointer.
int stbl_hr_fin(int *out, float *val, const void *w, const float *x, const int *count, const int *cand, int n, int cap, cudaStream_t st);
// Prints the summary (and mode 2's comparisons) and frees the buffers; nothing when off.
void stbl_hr_close(void);

#ifdef __cplusplus
}
#endif
