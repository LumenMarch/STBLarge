// Hy4-flash's routed experts (core/expert_store.h ExpertOp): BF16 gate_up and down in the latent width, the routing weights
// on the outputs, summed by expert id. Reference: Transformers PR #50903 c2ec850 HYV4FlashExperts with from_pretrained's
// default experts implementation, grouped_mm (transformers/integrations/moe.py grouped_mm_experts_forward): each grouped
// GEMM's output BF16, _apply_gate (gate clamped above at swiglu_limit, up both ways, silu(gate) * up in BF16), the BF16
// outputs times the fp32 weights, `weighted_out.view(tokens, top_k, dim).sum(dim=1)` in fp32 and one rounding to BF16.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

// The experts' input: the latent down-projection as it is (BF16 values; nothing to quantize).
void hy_expert_in(float *dst, const float *x, int count, cudaStream_t st) {
    CK(cudaMemcpyAsync(dst, x, (size_t)count * 4, cudaMemcpyDeviceToDevice, st));
}

// n matrices of rows x k at w[j], matrix j with nc[j] columns: the multi-column BF16 kernel, each column rounded to BF16 (the
// grouped GEMM's output dtype); shapes it does not cover column by column (the same arithmetic).
void hy_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                    int n, int rows, int k) {
    if (stbl_gemv_bf16_cols(w.data(), nc, x, y, n, rows, k, 1, m->st)) return;
    for (int j = 0; j < n; j++)
        for (int c = 0; c < nc[j]; c++) stbl_gemv_bf16(y[j * 8 + c], w[j], x[j * 8 + c], rows, k, 1, 0, m->st);
}

// matrices 2: the merged gate / up rows of cnt pairs -> SwiGLU (no weights: kOnOutput; nothing to quantize).
void hy_expert_act2(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_swiglu2_bf16(mid, gu, cnt, inter, limit, st);
}

void hy_expert_mid(float *mid, int count, cudaStream_t st) {}

// The routed sum is the core's (ExpertOp::sum_order kTorchTopk, core/moe_sched.cu op_sum): the terms in the order torch.topk
// (sorted=False) hands them over (core/router.h topk_hand_order), eo * w in fp32, added as torch's
// weighted_out.view(tokens, top_k, dim).sum(dim=1) does on the GPU in 4 accumulators (term t into t % 4, then the 4 in order:
// measured by test_hy4_ops.py, 0 differences against torch at 1 to 300 tokens), one rounding to BF16; shared null (LatentMoE:
// expert_combine adds it). The layer-wise prefill's BF16 outputs the same way.
void hy_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill.cu

// STBL_F12 (core/f12_store.cu): the same products read from f12 blocks, each column bit for bit hy_expert_gemv's on the decoded
// matrix; the f12 kernel covers every expert shape of the checkpoint (the converter takes no other), so no column-by-column path.
void hy_expert_gemv_f12(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                        int n, int rows, int k) {
    if (!stbl_gemv_f12_cols(w.data(), nc, x, y, n, rows, k, m->f12->esc, 1, m->st))
        throw std::runtime_error("STBL_F12: the f12 kernel does not cover " + std::to_string(rows) + " x " + std::to_string(k));
}

const ExpertOp kHyExpertOpF12 = {2, WeightAt::kOnOutput, true, true, hy_expert_in, hy_expert_gemv_f12, nullptr, hy_expert_mid,
                                 hy_expert_act2, nullptr, hy_expert_batch, nullptr, SumOrder::kTorchTopk, 4, 0};
const ExpertOp kHyExpertOp = {2,       WeightAt::kOnOutput, true,    true, hy_expert_in, hy_expert_gemv, nullptr, hy_expert_mid,
                              hy_expert_act2, nullptr, hy_expert_batch, nullptr, SumOrder::kTorchTopk, 4, 0, &kHyExpertOpF12};
