// core/p7c_api.h: stbl/p7c.cu's C functions (STBL_GDEC_P7, on by default with an x64 directory, STBL_GDEC_AUTO: the 7-bit cache slots' expert kernel and load state).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// STBL_GDEC_P7's strings (stbl_p7c_str): model.cu takes them from here, so that its own constants keep their places
enum P7Str { kP7Env, kP7Off, kP7NoX64, kP7EnvNur, kP7EnvDs, kP7EnvUr, kP7Refuse, kP7Segs, kP7NoGroup, kP7Seg, kP7Read, kP7Raw64, kP7EnvThreads, kP7Scan, kP7OpenFiles, kP7Shape, kP7NoForm, kP7On, kP7OnSeg, kP7Nl, kP7Close, kP7Gemv, kP7OffX64, kP7Auto, kP7OffForm, kP7Tpb, kP7Strs };
extern "C" {
const char *stbl_p7c_str(int i);  // P7Str i
int stbl_p7c_shape(int rows, int k, uint64_t ecap, uint64_t cs);  // the load's capacity of a matrix shape (0: a conflict / full)
void stbl_p7c_set_on(int on);                                     // a load took the 7-bit slots (1); its close (0)
int stbl_p7c_on();
void stbl_p7c_begin();  // before a load sets its shapes: the table emptied when no load on 7-bit slots is open
void stbl_p7c_lay(uint64_t rows, uint64_t k, uint64_t ecap, uint64_t cs, uint64_t *out5);  // p7c::lay: base, rowoff, exc, cs, end
// the load's switches (before the recipe's weights; x64: its experts' directory is an x64 one): STBL_GDEC, STBL_GDEC_XDEC, STBL_GDEC_P7,
// and STBL_GDEC_AUTO (with an x64 directory the ones not set are 1)
void stbl_p7c_decide(int x64);
int stbl_p7c_ask();   // STBL_GDEC_P7: 0 not asked, 1 set (and not 0), 2 by STBL_GDEC_AUTO
int stbl_p7c_want();  // STBL_GDEC_P7 (1) with STBL_GDEC=1 on an x64 directory: the load is to take the 7-bit slots (or fail)
int stbl_p7c_gdec();  // the load's STBL_GDEC
int stbl_p7c_xdec();  // the load's STBL_GDEC_XDEC (1 / 0)
// stbl_gemv_fp8b_cols (dot 1) on 7-bit matrix regions w[j] (core/p7c_core.h p7c::lay with the shape's capacity); 0: not a shape set
int stbl_gemv_fp8b_cols_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out,
                            cudaStream_t st);
}

extern "C" {
int stbl_p7c_layout10();
int stbl_gemv_fp8b_cols_kc10(const void *const *w, const int *nc, const float *const *x, float *const *y,
                             int n, int rows, int k, int round_out, cudaStream_t st);
// Offsets and lengths are in original FP8 bytes. meta is a device conversion record.
int stbl_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, int rows, int k,
                   uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st);
int stbl_kc11_pack_host(const uint8_t *host, uint8_t *slot, const uint8_t *meta, int rows, int k,
                        uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st);
int stbl_kc11_back(const uint8_t *slot, uint8_t *host, int rows, int k, uint32_t first, uint32_t bytes);
}
