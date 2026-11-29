// GLM-5.3-Flash's routed experts (core/expert_store.h ExpertOp): FP8 gate, up and down with 128 x 128 block scales (the slot
// holds each matrix's scales right after its codes: models/glm5_next/load.cu glm_expert_srcs), W8A8 with per-128 dynamic
// activation quantization, the clamped SwiGLU in BF16, the routing weights on the outputs, summed by expert id. Reference:
// Transformers @ 671aa77 integrations/finegrained_fp8.py fp8_grouped_mm_experts_forward (from_pretrained's default experts
// implementation, glm-ref progress 2-1; the eager FP8Experts.forward gives the same values in the same order): every linear's
// output BF16, _apply_gate (gate clamped above at swiglu_limit, up both ways, silu(gate) * up in BF16), proj_out *
// routing_weights.to(bf16) in BF16, `weighted_out.view(T, k, H).sum(dim=1)` (fp32 sums, one rounding) in the order topk(sorted
// False) hands the experts over, taken to be by expert id (as for Hy4-flash; the eager loop's index_add_ by expert is that
// order too), then + shared_experts in BF16 (Glm5NextTextMoE.forward). Not a compile unit.

// The experts' input: x [n][xw] quantized per 128 (QA128) in place of each row (rows xw floats apart).
void glm_expert_in(float *dst, const float *x, int count, cudaStream_t st) {
    stbl_act_quant_b128(dst, g_glm_xw, x, g_glm_xw, g_glm_xw, count / g_glm_xw, st);
}

void glm_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                     int rows, int k) {
    if (stbl_gemv_fp8b_cols(w.data(), nc, x, y, n, rows, k, 1, kGlmFp8Dot, m->st)) return;
    for (int j = 0; j < n; j++)  // shapes the multi-column kernel does not take: column by column (the same arithmetic)
        for (int c = 0; c < nc[j]; c++) {
            const uint8_t *wj = (const uint8_t *)w[j];
            stbl_gemv_fp8b_n(y[j * 8 + c], rows, wj, (const float *)(wj + (size_t)rows * k), x[j * 8 + c], 0, rows, k, 1, 1, kGlmFp8Dot, m->st);
        }
}

// cnt pairs: the SwiGLU and its quantization for down, in one (kOnOutput: no weights here; mid_quant has nothing left to do).
void glm_expert_act(float *mid, const float *g, const float *u, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_glm_swiglu_q(mid, g, u, inter, cnt, inter, limit, st);
}

void glm_expert_mid(float *mid, int count, cudaStream_t st) {}

// The routed sum is the core's (ExpertOp::sum_order kTorchTopk, core/moe_sched.cu op_sum): the terms in the order torch.topk
// (sorted=False) hands them over (core/router.h topk_hand_order), which grouped_mm's `view(T, k, H).sum(dim=1)` adds in
// (finegrained_fp8.py fp8_grouped_mm_experts_forward, L708); 4 accumulators as torch's sum(dim=1) keeps for the K BF16 terms on
// the GPU (measured by test_glm_ops.py on data over many binades, as for Hy4-flash); flags 3: BF16 terms, the sum in BF16 before
// the shared FFN is added. The layer-wise prefill's BF16 outputs the same way.
void glm_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill.cu

// STBL_GDEC_P7 (on by default with an x64 directory, STBL_GDEC_AUTO; core/p7c_core.h): the same arithmetic on cache slots in the 7-bit form (GlmRecipe::load puts a copy of
// kGlmExpertOp with these two in stbl_model::p7_xop: on the heap, so that model.cu's data keep their places). stbl/p7c.cu's kernel stages
// the FP8 bytes k_fp8b_mmad_cols<1> stages (stbl_gemv_fp8b_cols' decode kernel), so every output is glm_expert_gemv's bit for bit.
void glm_expert_gemv_p7(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                        int rows, int k) {
    if (!stbl_gemv_fp8b_cols_p7c(w.data(), nc, x, y, n, rows, k, 1, m->st))
        throw std::runtime_error(stbl_p7c_str(kP7Gemv));  // (the string from stbl/p7c.cu)
}
void glm_expert_gemv_10(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                        int rows, int k) {
    if (!stbl_gemv_fp8b_cols_kc10(w.data(), nc, x, y, n, rows, k, 1, m->st))
        throw std::runtime_error("kc10: GEMV shape or column count");
}
void glm_expert_batch_p7(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill.cu

const ExpertOp kGlmExpertOp = {3,       WeightAt::kOnOutput, true,          true, glm_expert_in, glm_expert_gemv, glm_expert_act,
                               glm_expert_mid, nullptr, nullptr, glm_expert_batch, nullptr, SumOrder::kTorchTopk, 4, 3};

const ExpertOp &GlmRecipe::expert_op(int il) const { return kGlmExpertOp; }
