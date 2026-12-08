// test_qwen_route.py's host reference (and, stbl_qw_route_ref_rules, the host routing under a RouterSpec's rank and sum rules): the
// routing the forward does now, on the host, from the softmax scores (ops/router_softmax.cu's
// output): core/moe_sched.cu top_k (repeated here verbatim: that file is not a unit of its own), core/router.h route_sum and
// route_weight (included), and the (position, expert) list in the order moe()'s routed_all and run_set take them. Built with the
// engine's host flags (nvcc -O2 -std=c++17) into the test's library; not part of the engine.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/router.h"
#include "models/qwen4_exp/kq_route.h"

namespace {
// core/moe_sched.cu top_k, verbatim
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}
}  // namespace

// sc [rows][E] scores, bias [E] or null (zeros, as the 4-bit checkpoint's layers keep bias_h), ids / w [rows][K], list as kq_route.h
// (rows <= kQwRtRows; else list[0] = -1).
extern "C" int stbl_qw_route_ref(const float *sc, const float *bias, int rows, int E, int K, float scale, int *ids, float *w, int *list) {
    RouterSpec r;
    r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput, r.sum_rule = SumRule::kRank, r.scale = scale;
    const std::vector<float> b = bias ? std::vector<float>(bias, bias + E) : std::vector<float>(E, 0.f);
    std::vector<std::vector<int>> order(rows);
    std::vector<int> routed_all;
    for (int j = 0; j < rows; j++) {
        order[j] = top_k(sc + (size_t)j * E, b, E, K);
        const float sum = route_sum(r, sc + (size_t)j * E, order[j].data(), K);
        for (int i = 0; i < K; i++) {
            ids[(size_t)j * K + i] = order[j][i];
            w[(size_t)j * K + i] = route_weight(r, sc[(size_t)j * E + order[j][i]], sum);
        }
        for (int e : order[j])
            if (std::find(routed_all.begin(), routed_all.end(), e) == routed_all.end()) routed_all.push_back(e);
    }
    if (!list) return 0;
    if (rows > kQwRtRows) return list[0] = -1, 0;
    const int U = (int)routed_all.size();
    list[0] = U;
    int q = 0;
    for (int u = 0; u < U; u++) {  // run_set's columns: expert u's pairs by position, then rank
        list[kQwRtUe + u] = routed_all[u], list[kQwRtOff + u] = q;
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < K; i++)
                if (order[j][i] == routed_all[u]) list[kQwRtPairs + q++] = j * K + i;
    }
    list[kQwRtOff + U] = q;
    return 0;
}

// The host's routing under a RouterSpec's rank and sum rules (core/moe_sched.cu route_topk, core/router.h route_sum and
// route_weight): rank_rule, sum_rule the RankRule and SumRule values (the BF16 checkpoint: kTorchSorted and its sum rule; the
// 4-bit one: kLowerFirst, kRank). sc [rows][E], bias [E] or null; ids / w [rows][K]. Returns -1 for a rule out of range.
extern "C" int stbl_qw_route_ref_rules(const float *sc, const float *bias, int rows, int E, int K, float scale, int rank_rule, int sum_rule,
                                       int *ids, float *w) {
    if (rank_rule < 0 || rank_rule > (int)RankRule::kTorchSorted || sum_rule < 0 || sum_rule > (int)SumRule::kRankTree || K < 1 || K > 64 ||
        (rank_rule == (int)RankRule::kTorchSorted && K > 32))
        return -1;
    RouterSpec r;
    r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput, r.scale = scale;
    r.rank_rule = (RankRule)rank_rule, r.sum_rule = (SumRule)sum_rule;
    const std::vector<float> b = bias ? std::vector<float>(bias, bias + E) : std::vector<float>(E, 0.f);
    for (int j = 0; j < rows; j++) {
        const float *s = sc + (size_t)j * E;
        std::vector<int> o = top_k(s, b, E, K);  // route_topk
        if (r.rank_rule == RankRule::kTorchSorted) torch_topk_order(o.data(), s, b.data(), K);
        const float sum = route_sum(r, s, o.data(), K);
        for (int i = 0; i < K; i++) ids[(size_t)j * K + i] = o[i], w[(size_t)j * K + i] = route_weight(r, s[o[i]], sum);
    }
    return 0;
}
