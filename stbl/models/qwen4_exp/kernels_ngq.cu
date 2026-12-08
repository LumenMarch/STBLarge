// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the n-gram embedding rows' decode (kq_nvfp4.h stbl_qw_ngram_nvfp4). A position's
// 16 rows of 160 values, a row 80 bytes of E2M1 codes (value 2i in the low nibble of byte i) then 10 E4M3 scales (one per 16
// values), into e [n][2560] = bf16(fp32(e2m1 * fp32(e4m3)) * scale2) (the implementation plan's rounding table, item 14; to check
// against the reference's PLE embedding kernel on the machine: qwen-nv-k1). A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"

namespace {

__global__ void kq_ngram_nvfp4(float *e, const uint8_t *rows, float scale2, int n) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;  // value i of all positions
    if (i >= n * 2560) return;
    const int p = i / 2560, v = i % 2560, r = v / 160, c = v % 160;
    const uint8_t *row = rows + ((size_t)p * 16 + r) * 90;
    const float q = kFp4[(row[c >> 1] >> (4 * (c & 1))) & 15], s = e4m3_value(row[80 + c / 16]);
    e[i] = bf16r(__fmul_rn(__fmul_rn(q, s), scale2));
}

}  // namespace

extern "C" void stbl_qw_ngram_nvfp4(float *e, const uint8_t *rows, float scale2, int n, cudaStream_t st) {
    launch(kq_ngram_nvfp4, dim3(GRID(n * 2560, 256)), 256, 0, st, e, rows, scale2, n);
}
