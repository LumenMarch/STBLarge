// The routing rule of the MoE layers (S4 of the generic-engine migration; design 3.2): how the router's logits become
// scores (on the GPU: route_scores in core/moe_sched.cu), which experts a position takes (the host's top k of score + bias,
// ties to the lower index: top_k) and the routed experts' weights (route_weight). The recipe declares it at load
// (Recipe::router); the expert and position counts stay in Cfg. Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace before core/engine_types.h, and scripts/generic_v1/route_weights.cpp includes it on its own (so it
// includes nothing and calls no kernel).

enum class ScoreFn : uint8_t {
    kSqrtSoftplus,  // sqrt(softplus(logit)): DeepSeek-V4.1
    kSigmoid,       // sigmoid(logit): Hy4-flash, GLM-5.3-Flash (no kernel yet: route_scores refuses it)
};

enum class NormRule : uint8_t {
    kSum,  // w = s / (the position's routed scores, added in rank order, + 1e-20) * scale: DeepSeek-V4.1, Hy4-flash, GLM-5.3
};

enum class WeightAt : uint8_t {
    kInAct,     // multiplied into the SwiGLU's output (DeepSeek-V4.1: stbl_swiglu_batch's weights)
    kOnOutput,  // multiplied onto the expert's output (Hy4-flash, GLM-5.3; no ExpertOp for it yet)
};

struct RouterSpec {
    ScoreFn fn = ScoreFn::kSqrtSoftplus;
    NormRule norm = NormRule::kSum;
    WeightAt at = WeightAt::kInAct;
    int n_group = 1, topk_group = 1;  // grouped selection: none of the three models groups (load refuses other values)
    float scale = 1.f;                // routed_scaling_factor: 1.5 (DeepSeek-V4.1), 3.998 (Hy4-flash), 2.5 (GLM-5.3)
};

// One routed expert's weight from its score s and `sum`, the scores of its position's routed experts added in rank order.
// The engine's expression as it stands (moe, wave_launch, the layer-wise prefill, the DSpark draft): not to be rearranged
// (s * (scale / sum) rounds differently). V1 compares it bit for bit with the old forms (scripts/generic_v1/route_weights.cpp).
inline float route_weight(const RouterSpec &r, float s, float sum) {
    float w = s;
    w /= sum + 1e-20f;
    w *= r.scale;
    return w;
}
