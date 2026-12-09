// Qwen3.8-Flash-Next's official BF16 checkpoint kernels (models/qwen4_exp/kernels_bf16x.cu, kernels_f12q.cu): the routed experts'
// products in BF16 and on their 12-bit packed form (core/f12_format.h, format 2). Activations are fp32 device buffers holding BF16
// values. Every entry only queues work on st. Included by stbl/model.cu at file scope (core/parts.h STBL_PART_GLOBAL).
//
// The arithmetic of every column is the core's one-column BF16 GEMV's (ops/gemv_bf16.cu stbl_gemv_bf16 on that column alone): lane
// l of a row's warp adds x[i] * w[i] for i = l, l + 32, ... by FMA in that order, then the warp's xor butterfly (16, 8, 4, 2, 1),
// one rounding to BF16 when round_out. So a matrix of k = 640 (512 and a tail of 128) adds its last 4 blocks of 32 to the same
// 32 chains, and the f12 form gives the BF16 form's outputs bit for bit (the same chains on the same decoded values).
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ExpertOp::gemv's shape (n <= kMxBatch matrices of rows x k BF16, matrix j at w[j] with nc[j] <= 8 columns x[j * 8 + c] ->
// y[j * 8 + c], host arrays): k % 512 == 0 the core's stbl_gemv_bf16_cols (gate_up [1280][2560]), k % 512 == 128 this unit's
// kernel (down [2560][640]). Needs rows % 4 == 0, 16-byte aligned x, 8-byte aligned w (16 for k % 512 == 0). Returns 0 (nothing
// queued) for shapes or alignments it does not cover, else 1.
int stbl_qw_expert_bf16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                             int round_out, cudaStream_t st);
// The same on f12 blocks (format 2: k % 512 == 0 or 128, k >= 512; w[j] at matrix j's block, esc the escape list): every column
// bit for bit stbl_qw_expert_bf16_gemv's on the decoded matrix. Returns 0 (nothing queued) for shapes or alignments it does not
// cover, else 1.
int stbl_qw_expert_f12_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                            const uint16_t *esc, int round_out, cudaStream_t st);
// nm <= 3 BF16 matrices of the same x and k (matrix i: rows[i] x k at w[i], y[i] [n][rows[i]]; x [n] rows xs floats apart), n <= 8
// columns, with the weights streamed through shared memory (kernels_bfpipe.cu; STBL_QW_BF_PIPE): every output the core's
// stbl_gemv_bf16_n / stbl_gemv_multi output bit for bit. cls 0 .. 2 counts the call in that class (the exit line), -1 not; cfg null:
// derived from the shape and the device, else {x whole 1 / by stage 2 / 0 derived, stages (2 .. 8; else 4), P values a stage (0:
// derived), CTAs a SM (> 0) or -CTAs in all (0: derived)}. Needs k % 32 == 0, xs % 4 == 0, 16-byte aligned x and w. Returns 0
// (nothing queued) when it does not take the call, else 1.
int stbl_qw_bf16_pipe(float *const *y, const void *const *w, const int *rows, int nm, const float *x, size_t xs, int k, int n,
                      int round_out, int cls, const int *cfg, cudaStream_t st);
// How stbl_qw_bf16_pipe reads the weight rows from now on (STBL_QW_BF_READ; the same outputs in every form), bits: 1 the rows'
// asynchronous copies with an L2 evict-first policy (as the core GEMVs' streaming loads) instead of the default one; 2 with x whole
// (short x), each lane loading its own sums' values straight into registers (streaming loads), no weight stage in shared memory
// (there cfg's P, if > 0, pads the block's shared memory to that many bytes, at most 48 KiB, unused).
void stbl_qw_bf16_pipe_read(int bits);

// STBL_QW_PF_XBATCH=1 (models/qwen4_exp/kernels_xbq.cu): the layer-wise prefill's expert items of kQwXbMin pairs or more by the
// batched kernel (fewer stay with the decode kernels: they read the weights once for them as well). stbl_qw_pf_xbatch: 1 when on
// (read once a process; a line on stderr, and one of counts at exit), else 0; unset or empty, the value stbl_qw_pf_xbatch_default
// gave before the first read (the recipe's load: 1 on the BF16 checkpoint), else 0; "0" off. stbl_qw_xb_gemm: nm matrices of rows x k
// (form 1: f12 blocks with esc; 2: F11 blocks with esc the exception bytes, 4-byte aligned; 0: BF16 rows) at w[e], matrix e's columns
// the pairs q0[e] .. q0[e] + cnt[e] - 1, column q reading x row (xi ? xi[q] : q - xoff) of ldx floats and writing y row q - yoff of
// ldy floats, each column bit for bit the decode kernels' (stbl_qw_expert_f12_gemv / stbl_f11_cols / stbl_qw_expert_bf16_gemv).
// Returns 0 (nothing queued) for shapes or alignments it does not take.
enum { kQwXbMin = 16 };
void stbl_qw_pf_xbatch_default(int on);
int stbl_qw_pf_xbatch(void);
int stbl_qw_xb_gemm(int form, int nm, const void *const *w, const int *q0, const int *cnt, const uint16_t *esc, const float *x, const int *xi,
                    int ldx, int xoff, float *y, int ldy, int yoff, int rows, int k, int round_out, cudaStream_t st);

// models/qwen4_exp/kernels_zfold.cu (each output bit for bit the separate launches'; returns 0, nothing queued, for shapes or
// alignments it does not take). stbl_qw_f11w_pair (STBL_QW_SHGU): two F11 W blocks of rows < 4096 x k with the same x in one launch,
// y0 / y1 [n][rows], as stbl_gemv_f11 on each. stbl_qw_f11k_upmix (STBL_QW_UPMIX): the Gated Residual's up (F11 K block of 4 dim
// rows, dim the hidden size) on a [n] (xs floats a row) into G [n][rows], as stbl_gemv_f11, and in the same launch stbl_qw_hc_mix's
// outputs x [n][dim] and (inj non-null) inj from N, G, injl. stbl_qw_hc_mix_plain (STBL_QW_MIX_PLAIN): stbl_qw_hc_mix as a plain (not
// programmatic dependent) launch. dim as stbl_qw_hc_mix takes it (kq_dense.h).
int stbl_qw_f11w_pair(float *y0, float *y1, const void *blk0, const void *blk1, int rows, int k, const float *x, size_t xs, int round_out,
                      int n, cudaStream_t st);
int stbl_qw_f11k_upmix(float *G, const void *blk, int rows, int k, const float *a, size_t xs, int round_out, int n, float *x, float *inj,
                       const float *N, const float *injl, int dim, int mode, cudaStream_t st);
void stbl_qw_hc_mix_plain(float *x, float *inj, const float *N, const float *G, const float *injl, int n, int dim, int mode,
                          cudaStream_t st);

// kernels_zzf11rd.cu (STBL_QW_F11_ROWRD): stbl_f11_cols (ops/gemv_f11.cu) with the same arguments, returns and outputs bit for bit;
// a segment's code bytes read once by a row's eight threads together.
int stbl_qw_f11rd_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, const uint8_t *esc,
                       int round_out, cudaStream_t st);

#ifdef __cplusplus
}
#endif
