// Inkling 2's routed experts (core/expert_store.h ExpertOp), NVFP4 (W4A4, 4/6 activations) or MXFP8 (W8A8) by layer: the input
// quantized a row at a time into moe_xq's rows (codes | scales [| amax], kernels.h stbl_ik_xrow_bytes), w13 (gate and up rows
// interleaved as stored: matrices 2) a column at a time (each column as a one-column product), the softcapped SwiGLU on the
// interleaved rows, its rows quantized in place for w2, w2. The routing weights on the outputs, the sum the core's in
// topk(sorted=False)'s order with torch's 4 accumulators over the non-innermost dimension (stbl_moe_sum_wx lanes 4, flags 0: fp32
// products, one rounding; S3 checked stbl_ik_combine's order 0, the same sum, against the official dumps). Reference: Inkling2's
// MoE (modeling_inkling2.py) on the experts of the S2 reference (NVFP4: fouroversix 4/6 activations, R2 factorized product).
// Not a compile unit.

template <int kFp4>
void ik_expert_in(float *dst, const float *x, int count, cudaStream_t st) {
    stbl_ik_xquant((uint8_t *)dst, (size_t)g_ik_xw * 4, x, g_ik_xw, count / g_ik_xw, g_ik_xw, kFp4, g_ik_xscr, st);
}

template <int kFp4>
void ik_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                    int rows, int k) {
    for (int j = 0; j < n; j++)
        for (int c = 0; c < nc[j]; c++) stbl_ik_xmm(y[j * 8 + c], (const uint8_t *)w[j], rows, k, (const uint8_t *)x[j * 8 + c], kFp4, g_ik_arm, m->st);
}

// cnt pairs' w13 rows gu [cnt][2 inter] -> the SwiGLU rows mid [cnt][inter]; q: quantized for w2 too (else mid_quant does it).
template <int kFp4>
void ik_expert_act2(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_ik_swiglu(mid, gu, cnt, inter, g_ik_cap_gate, g_ik_cap_up, st);
    if (q) stbl_ik_xquant((uint8_t *)mid, (size_t)inter * 4, mid, inter, cnt, inter, kFp4, g_ik_xscr, st);
}

template <int kFp4>
void ik_expert_mid(float *mid, int count, cudaStream_t st) {
    stbl_ik_xquant((uint8_t *)mid, (size_t)g_ik_inter * 4, mid, g_ik_inter, count / g_ik_inter, g_ik_inter, kFp4, g_ik_xscr, st);
}

const ExpertOp kIkExpertNv = {2,       WeightAt::kOnOutput, false,   true, ik_expert_in<1>, ik_expert_gemv<1>, nullptr, ik_expert_mid<1>,
                              ik_expert_act2<1>, nullptr, nullptr, nullptr, SumOrder::kTorchTopk, 4, 0};
const ExpertOp kIkExpertMx = {2,       WeightAt::kOnOutput, false,   true, ik_expert_in<0>, ik_expert_gemv<0>, nullptr, ik_expert_mid<0>,
                              ik_expert_act2<0>, nullptr, nullptr, nullptr, SumOrder::kTorchTopk, 4, 0};

const ExpertOp &IkRecipe::expert_op(int il) const { return fp4.at(il) ? kIkExpertNv : kIkExpertMx; }
