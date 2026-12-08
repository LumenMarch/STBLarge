// Qwen3.8-Flash-Next's rounding points: where the two checkpoints' references round differently. The 4-bit checkpoint follows the
// vLLM build it is served with (vLLM b40673cd0, b12x 1.3.0 9043b448, the Inductor kernels of its compile cache); the BF16
// checkpoint (812d96e) follows Transformers (models/qwen4_exp/modeling_qwen4_exp.py @ dc8b05e5b7). QwState::round points at one of the two tables, chosen at
// LoadStep::kConfig by QwState::kind; each kernel entry of kq_dense.h names the field its `mode` takes, and the host picks the
// kernel's template instance by it. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after qw_api.h.
//
// Values marked "to check" are the best reading so far; the package that reads the reference's source fills them in.

// Most fields: 0 the vLLM / b12x form, 1 the Transformers form. rope also picks QSA's attention form: 1 Transformers' eager
// attention, 2 its default sdpa (torch's memory-efficient kernel); the RoPE is the same in both.
constexpr uint8_t kQwFormVllm = 0, kQwFormHf = 1, kQwFormHfSdpa = 2;
// QwRound::moe_sum's third value
constexpr uint8_t kQwSumGrouped = 2;

// The Gated Residual's write-back X += o (x) inj.
enum : uint8_t {
    kQwWbVllmNorm = 0,  // combine_and_mix -> combine_norm: sigmoid by an exact division, state + scale * o in fp32, one rounding,
                        // fused with the next module's grouped norm (b12x norm/hyperconnection/_cute.py:523-536)
    kQwWbVllmFma = 1,   // combine: fma(scale, o, state), scale = 2 rcp.approx(1 + exp_fast(-x / 4)), one rounding (_cute.py:452-463)
    kQwWbHfTwo = 2,     // X + bf(o * inj): two roundings, inj from BF16 arithmetic (modeling 1112-1147)
};

struct QwRound {
    uint8_t gr_wb;         // 1: every write-back but the PLE layer's attention side (kQwWb*)
    uint8_t gr_wb_ple;     // 1: the write-back before the PLE layer's update (vLLM: combine, then + PLE, then mix)
    uint8_t gr_fuse_norm;  // 1: with kQwWbVllmNorm, the fused norm reads the write-back's value 0 before / 1 after its BF16 rounding
    uint8_t gr_mix;        // 2: x = mean(sigmoid(G) * N), inj, silu(down / 4)
    uint8_t moe_sum;       // 5: the routed sum: 0 y_e = the 5 slices' bf16(alpha2 partial_s) (128 intermediate columns each) added in
                           //    slice order in BF16, then bf16(w * y_e) added in rank order in BF16 (numerically equivalent to
                           //    vLLM's atomic adds); 1 bf(h * w) added by expert id in BF16; kQwSumGrouped Transformers' grouped_mm
                           //    path (experts_bf16.cu qw_bf16_sumx: bf16(y_e * bf16(w)) in fp32 in torch's reduce order, one rounding)
    uint8_t shared_act;    // 6: the shared expert's SiLU(g) * u
    uint8_t shared_gate;   // 6: sigmoid(gate) * shared and its add
    uint8_t gdn_gate;      // 8: the GDN output's gated norm
    uint8_t gdn_conv;      // 9: the GDN short convolution, beta, the decay
    uint8_t rms;           // 10: the (1 + w) RMSNorm
    uint8_t kv_fp8;        // 11: the QSA cache: 1 FP8 E4M3 (scale 1.0), 0 BF16
    uint8_t rope;          // 12: the partial RoPE, and QSA's attention (kQwFormHf eager, kQwFormHfSdpa sdpa)
    uint8_t idx_key;       // 13: the indexer's raw keys: 0 BF16, 1 FP8 E4M3
    uint8_t ple;           // 15: the PLE body
    uint8_t pf_role;       // 18: the prefill's role (QwRole kPrefillQ for passes over 8 positions): 1 on, 0 off
    uint8_t route_split;   // 3: the router's softmax: passes of at most this many rows in the vLLM Triton variant, more rows in its
                           //    CUDA one (0: one variant, Transformers')
    uint8_t cnorm_fma;     // 1: combine_norm (kQwWbVllmNorm): its write-back state + scale * o and its sum of squares, 1 each
                           //    contracted into one fma, 0 a multiply and an add (stbl_qw_hc_combine_norm's fma; STBL_QW_CNORM_FMA)
    uint8_t gdn_fma;       // 9: the GDN prep's sum of squares and the recurrence's multiply-adds (kQwFormVllm), 1 contracted into
                           //    fma, 0 separate (stbl_qw_gdn_prep / conv_prep / rec's fma; STBL_QW_GDN_FMA)
};

// The 4-bit checkpoint (vLLM), read from the build's source: gr_fuse_norm 1 (combine_norm rounds the stream before its norm,
// _cute.py:668-676); gr_mix the Triton _gate_mean_kernel (norm/hyperconnection/_kernels.py:79-101); the routing weights stay fp32
// (moe_sum's form 0; form 1 rounds them); shared_act / shared_gate: no fused shared expert (moe_runner.py:288, 319); rope: no
// rounding between the q / k norm and the RoPE; idx_key BF16 (nvidia/qsa.py:991-1001). Instruction choices of the Triton and
// CuTe kernels (fma contraction, div / exp / sqrt forms) are left to the kernel tests on the machine. cnorm_fma 1: b12x's
// combine_norm in the served build matches the contracted form bit for bit (the separate form: 2 of 51,200 stream values differ,
// and 2 of the norm's); gdn_fma 1: b12x's GDN decode kernel (sequence/gdn_decode, the CuTe recurrence) in the served build matches
// the contracted form bit for bit, state and output, on every token of the kernel test's inputs.
constexpr QwRound kQwRoundVllm = {
    kQwWbVllmNorm, kQwWbVllmFma, 1, kQwFormVllm, kQwFormVllm, kQwFormVllm, kQwFormVllm,
    kQwFormVllm,   kQwFormVllm,  kQwFormVllm, 1, kQwFormVllm, 0, kQwFormVllm, 1, 128, 1, 1,
};

// The BF16 checkpoint (Transformers @ dc8b05e5b7; the line numbers are modeling_qwen4_exp.py's): gr_wb, gr_wb_ple the decoder
// layer's write-backs, a BF16 product then a BF16 add (1427-1428, 1433-1434; the PLE layer adds its update after the previous
// layer's write-back, 1410-1413), inj = 2 sigmoid(inject(N) / 4) in BF16 steps (1139); gr_fuse_norm 1: the norm reads the stored
// BF16 streams (1130); gr_mix the BF16 steps of 1130-1136 (the mean over the 4 streams of BF16 products); moe_sum: the BF16
// experts do not read it - they sum as Transformers' default experts path (grouped_mm) does, in experts_bf16.cu qw_bf16_sumx (the
// BF16 products bf16(h * bf16(w)) of a position summed in fp32 in rank order, one rounding, then + shared in BF16); the value 1
// left here is the eager loop's order (1054-1064: added into BF16 by expert id; the weights rounded at 1085);
// shared_act bf16(bf16(silu(g)) * u) (1025), shared_gate bf16(bf16(sigmoid(s)) * shared) and bf16(routed + shared) (1105-1107);
// gdn_gate the gated norm (182-198: fp32 norm, BF16, times w in BF16, times the fp32 sigmoid(z), BF16; activation
// output_gate_type, 572); gdn_conv F.conv1d in BF16 then SiLU in BF16 (234-253), beta = sigmoid(b) in BF16 (635), g = -exp(A_log)
// softplus(a + dt_bias) in fp32 (637; softplus the identity past 20, torch's threshold); rms the (1 + w) RMSNorm in fp32, one
// rounding (154-174); kv_fp8 0: the cache holds the BF16 k (normed, rotated) and v (988-989); rope: cos / sin rounded to BF16
// (140), the products and the add in BF16 (749-758); idx_key 0: raw keys BF16, a group key bf16(fp32 mean) normed and rotated at
// the group's start (854-861); ple the BF16 steps of 1368-1381; pf_role 0; route_split 0: torch.softmax over the BF16 logits
// (1080-1081, ops/router_softmax.cu STBL_RS_TORCH); the denominator (1084) as torch's sum(dim=-1) adds it (RouterSpec::sum_rule kRankTree).
// rope kQwFormHfSdpa: the attention as the default attn_implementation "sdpa" computes it (integrations/sdpa_attention.py; torch
// 2.14's memory-efficient kernel, models/qwen4_exp/kq_qsa_sdpa.cuh); kQwFormHf would be the eager attention (901-923).
constexpr QwRound kQwRoundHf = {
    kQwWbHfTwo, kQwWbHfTwo, 1, kQwFormHf, kQwFormHf, kQwFormHf, kQwFormHf,
    kQwFormHf,  kQwFormHf,  kQwFormHf, 0, kQwFormHfSdpa, 0, kQwFormHf, 0, 0, 0, 0,
};
