// The routing rule of the MoE layers (S4 of the generic-engine migration; design 3.2): how the router's logits become
// scores (on the GPU: route_scores in core/moe_sched.cu), which experts a position takes (the host's top k of score + bias,
// ties to the lower index: top_k), their rank order (rank_rule: route_topk) and the routed experts' weights (route_weight). The recipe declares it at load
// (Recipe::router); the expert and position counts stay in Cfg. Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace before core/engine_types.h, and a host-only check includes it on its own (so it
// includes nothing and calls no kernel).

enum class ScoreFn : uint8_t {
    kSqrtSoftplus,  // sqrt(softplus(logit)): DeepSeek-V4.1
    kSigmoid,       // sigmoid(logit) in fp32: Hy4-flash, GLM-5.3-Flash (ops/router_sigmoid.cu)
};

enum class NormRule : uint8_t {
    kSum,  // w = s / (the position's routed scores, added by RouterSpec::sum_rule, + 1e-20) * scale: DeepSeek-V4.1, Hy4-flash, GLM-5.3
};

// How the routed scores' sum (route_weight's `sum`) is added.
enum class SumRule : uint8_t {
    kRank,      // one by one in rank order (DeepSeek-V4.1)
    kPairTree,  // torch's topk_weights.sum(dim=-1) on the GPU: the scores in topk_hand_order, a halving tree v[i] += v[i + K / 2]
                // down to one (Hy4-flash, GLM-5.3-Flash; K a power of 2 up to 64, the load checks)
    kRankTree,  // torch's sum(dim=-1) of torch.topk(sorted=True)'s values on the GPU: the scores in rank order, zeros after them up
                // to the power of 2 P >= K, a halving tree v[i] += v[i + h], h = P / 2 .. 1 (qwen4_exp's BF16 checkpoint; K up to
                // 64, the load checks; against torch 2.14 at K = 10: 4,410 / 4,410 rows, one by one 1,904)
};

enum class WeightAt : uint8_t {
    kInAct,     // multiplied into the SwiGLU's output (DeepSeek-V4.1: stbl_swiglu_batch's weights)
    kOnOutput,  // multiplied onto the expert's output (Hy4-flash, GLM-5.3: ExpertOp::sum / the core's sum_order)
};

// The rank order of a position's K routed experts (the order the sum adds their outputs in, ExpertOp::sum / SumOrder::kRecipe).
enum class RankRule : uint8_t {
    kLowerFirst,   // score + bias down, equal keys the lower expert first (top_k's own order)
    kTorchSorted,  // as torch.topk(k, sorted=True) on CUDA orders them (torch_topk_order; K up to 32, the load checks)
};

struct RouterSpec {
    ScoreFn fn = ScoreFn::kSqrtSoftplus;
    NormRule norm = NormRule::kSum;
    WeightAt at = WeightAt::kInAct;
    int n_group = 1, topk_group = 1;  // grouped selection: none of the three models groups (load refuses other values)
    float scale = 1.f;                // routed_scaling_factor: 1.5 (DeepSeek-V4.1), 3.998 (Hy4-flash), 2.5 (GLM-5.3)
    SumRule sum_rule = SumRule::kRank;
    RankRule rank_rule = RankRule::kLowerFirst;
};

// The order torch.topk(k, sorted=True) hands a position's K routed experts over on CUDA for K <= 32: gatherTopK
// (TensorTopK.cu) leaves the keys above the K-th one in expert order, then those equal to it in expert order; Sort.cu
// sortKeyValueInplace (unstable, sort size <= 32) sorts them descending with the 32-slot bitonic network of SortUtils.cuh
// (bitonicSortKVInPlace, GTOp: slots past K invalid, sorted to the end). Equal keys come out where the network leaves them, not
// by expert. ids [K]: the K experts (top_k's set, in any order), rewritten in torch's order; key of expert e: s[e] + bias[e] (the
// values top_k compared). Measured against torch 2.14 on the GPU at K = 10 (2,560 rows, 2,112 of them with equal scores).
inline void torch_topk_order(int *ids, const float *s, const float *bias, int K) {
    constexpr int N = 32;
    float k[N];
    int v[N];
    bool ok[N];
    float kth = s[ids[0]] + bias[ids[0]];
    for (int t = 1; t < K; t++) kth = s[ids[t]] + bias[ids[t]] < kth ? s[ids[t]] + bias[ids[t]] : kth;
    for (int t = 0; t < K; t++) {  // gatherTopK's order: (equal to the K-th, expert) ascending, by insertion
        const int e = ids[t];
        const bool eq = s[e] + bias[e] == kth;
        int i = t;
        for (; i > 0 && ((s[v[i - 1]] + bias[v[i - 1]] == kth) > eq || ((s[v[i - 1]] + bias[v[i - 1]] == kth) == eq && v[i - 1] > e)); i--)
            v[i] = v[i - 1];
        v[i] = e;
    }
    for (int t = 0; t < N; t++) {
        ok[t] = t < K;
        k[t] = ok[t] ? s[v[t]] + bias[v[t]] : 0.f;
        if (!ok[t]) v[t] = -1;
    }
    auto cas = [&](int a, int b, bool dir) {  // bitonicSwap: invalid entries always sort to the end
        const bool sw = (k[a] > k[b] && ok[a]) || !ok[b];
        if (sw != dir) return;
        const float tk = k[a];
        const int tv = v[a];
        const bool to = ok[a];
        k[a] = k[b], v[a] = v[b], ok[a] = ok[b];
        k[b] = tk, v[b] = tv, ok[b] = to;
    };
    for (int size = 2; size < N; size *= 2)  // bitonicSort's steps; each step's N / 2 pairs are disjoint (the threads of a step)
        for (int stride = size / 2; stride > 0; stride /= 2)
            for (int t = 0; t < N / 2; t++) cas(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, (t & (size / 2)) != 0);
    for (int stride = N / 2; stride > 0; stride /= 2)
        for (int t = 0; t < N / 2; t++) cas(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, false);
    for (int t = 0; t < K; t++) ids[t] = v[t];
}

// The order torch.topk(k, sorted=False) hands a position's K routed experts over on CUDA (TensorTopK.cu gatherTopK: the k-th
// value found by radix select, then the indices strictly above it in index order, then the one equal to it), from the
// core's rank order ids[K] (best first, ties to the lower id): ranks 0 .. K - 2 by expert id, then rank K - 1. A tie with the
// K-th score is taken as absent (with one, torch hands the tied experts over in another order). r: the K rank numbers in
// that order. Measured against torch by test_hy4_ops.py and test_glm_ops.py.
inline void topk_hand_order(const int *ids, int K, int *r) {
    for (int t = 0; t < K - 1; t++) {  // insertion by expert id (the ids are distinct: the order std::sort gives)
        int i = t;
        for (; i > 0 && ids[r[i - 1]] > ids[t]; i--) r[i] = r[i - 1];
        r[i] = t;
    }
    r[K - 1] = K - 1;
}

// The scores' sum of a position's routed experts order[K] (best first; scores sc [E]) by RouterSpec::sum_rule.
inline float route_sum(const RouterSpec &r, const float *sc, const int *order, int K) {
    if (r.sum_rule == SumRule::kPairTree) {
        int rk[64];
        float v[64];
        topk_hand_order(order, K, rk);
        for (int t = 0; t < K; t++) v[t] = sc[order[rk[t]]];
        for (int h = K / 2; h >= 1; h /= 2)
            for (int i = 0; i < h; i++) v[i] = v[i] + v[i + h];
        return v[0];
    }
    if (r.sum_rule == SumRule::kRankTree) {
        float v[64];
        int P = 1;
        while (P < K) P *= 2;
        for (int t = 0; t < P; t++) v[t] = t < K ? sc[order[t]] : 0.f;
        for (int h = P / 2; h >= 1; h /= 2)
            for (int i = 0; i < h; i++) v[i] = v[i] + v[i + h];
        return v[0];
    }
    float s = 0.f;
    for (int i = 0; i < K; i++) s += sc[order[i]];
    return s;
}

// One routed expert's weight from its score s and `sum`, the scores of its position's routed experts (route_sum).
// The engine's expression as it stands (moe, wave_launch, the layer-wise prefill, the DSpark draft): not to be rearranged
// (s * (scale / sum) rounds differently). V1 compares it bit for bit with the old forms (a host-only check).
inline float route_weight(const RouterSpec &r, float s, float sum) {
    float w = s;
    w /= sum + 1e-20f;
    w *= r.scale;
    return w;
}
