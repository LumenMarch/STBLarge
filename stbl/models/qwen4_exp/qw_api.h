// Qwen3.8-Flash-Next's recipe interface (models/qwen4_exp/): the weight kinds, the arithmetic roles, the dense projections' one
// dispatch point and the routed experts' tables, shared by the recipe's files. Not a compile unit: stbl/model.cu includes it
// inside the anonymous namespace, after core/recipe.h (core/parts.h STBL_PART_TYPES), before qround.h and state.h.

// The checkpoint's weight kind, decided at LoadStep::kConfig from config.json's quantization_config.quant_method ("modelopt": the
// 4-bit checkpoint) and kept in QwState::kind; every later branch reads that field.
enum class QwKind : uint8_t { kNvfp4, kBf16 };

// The arithmetic role of a pass's positions (4-bit checkpoint only; the BF16 checkpoint is always kDecode). The vLLM build
// computes the MXFP8 projections of a batch of at most 8 rows in A16 and of more rows in W8A8: kPrefillQ, a layer-wise prefill
// pass of more than 8 positions (QwState::role, set by pf_begin from the pass's n, not from its sub-chunks); kDecode, every
// forward (decode, verify) and shorter passes. kPrefillQ only with STBL_QW_VLLM_PREFILL=1 (QwRound::pf_role 1).
enum class QwRole : uint8_t { kDecode, kPrefillQ };

// A dense projection, each tensor by its checkpoint dtype.
enum class QwLinKind : uint8_t { kBF16, kMXFP8, kWV12, kF11 };
struct QwLinear {
    QwLinKind kind = QwLinKind::kBF16;
    const void *w = nullptr;     // kMXFP8: E4M3 [rows][k]; kBF16: BF16 [rows][k]; kWV12: the dense part (core/wv12_format.h); kF11: the block (core/f11_format.h)
    const uint8_t *s = nullptr;  // kMXFP8: E8M0 [rows][k / 32] (the checkpoint's layout and values); kWV12: the row records
    const uint16_t *esc = nullptr;  // kWV12: the escapes
    int rows = 0, k = 0;
    bool a16 = false;  // kMXFP8: the activations stay BF16 at every row count (the draft head's own MXFP8 copies)
};

// y [n][rows] = W x for x [n][k] rows xs floats apart (fp32 buffers of BF16 values; y BF16 values), queued on m->st (models/
// qwen4_exp/layer.cu): kBF16 -> stbl_gemv_bf16_n (n <= kMaxPos) / stbl_pf_strided; kWV12 -> stbl_gemv_wv_f12; kF11 -> stbl_gemv_f11
// (n <= kMaxPos) / the block decoded into QwState::f11_ws, then stbl_pf_strided; kMXFP8 ->
// stbl_qw_mxfp8_w8a8 (the activations quantized at every row count, QwState::mx_qact) unless a16 or STBL_QW_A16=1, then
// with role kPrefillQ stbl_qw_mxfp8_w8a8, else stbl_qw_mxfp8_a16 (n <= kMaxPos per launch). scratch: the MXFP8 work area (A16:
// the split-K partial sums [4][n][rows] floats; W8A8: the quantized activations, stbl_qw_mxfp8_xq_bytes), QwState::lin_ws when
// null.
void qw_lin(stbl_model *m, const QwLinear &l, float *y, const float *x, size_t xs, int n, QwRole role, void *scratch = nullptr);

// The routed experts' arithmetic (core/expert_store.h), by weight kind: the main model's NVFP4 W4A4 experts, the draft head's
// W4A16 ones (models/qwen4_exp/experts_nvfp4.cu); BF16 and its f12 form (experts_bf16.cu; kQwXopBf16.f12 = &kQwXopF12).
extern const ExpertOp kQwXopNvfp4, kQwXopNvfp4F, kQwXopNvfp4G, kQwXopNvfp4FG, kQwXopW4a16, kQwXopBf16, kQwXopF12;
extern const ExpertOp kQwXopNvfp4O, kQwXopNvfp4GO;  // the official FC1 tail without STBL_QW_X_FUSE (recipe.cu expert_op)
// The segment table of one expert group (prefix: "...mlp.experts.", the tensors' names before "{E}.gate_proj.weight") into xs:
// NVFP4 six segments (kq_nvfp4.h kQwSlot*) and the companion scalars computed on the host from the checkpoint's scalars into a
// pinned table (xs.cs_host[0]; w4a16: the draft head's, weight_scale_2 only); BF16 two segments (gate_up merged, down). Returns
// the slot's bytes.
uint64_t qw_layout_nvfp4(stbl_model *m, const std::string &prefix, int experts, bool w4a16, ExpertLayout &xs);
uint64_t qw_layout_bf16(stbl_model *m, const std::string &prefix, int experts, ExpertLayout &xs);

// A recipe step not written yet: throws "qwen4_exp: <what> is not implemented".
[[noreturn]] inline void qw_todo(const char *what) {
    throw std::runtime_error(std::string("qwen4_exp: ") + what + " is not implemented");
}
