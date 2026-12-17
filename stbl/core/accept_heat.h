#pragma once
// STBL_ACCEPT_HEAT (default 0, off; 1 on): the eviction's use counts (stbl_model::ev_freq, which moe() raises for every expert a
// forward's positions route to) keep a verify forward's experts only for the positions the verify keeps and the first one it
// rejects. A draft's later positions are thrown away with it, and an expert only they routed to was not used by the output: its
// count is taken back, so that it does not stay warm in the cache in place of one the accepted path needs. Only what the cache
// keeps changes; the tokens are the verify's. Hosted by a drafter (Inkling 2's: models/inkling2/drafter.cu; DeepSeek-V4.1's:
// models/deepseek_v41/dspark.cu), with nothing in moe():
// note(il, n) records layer il's routing of the forward's n positions from the host scores moe() routed it by (stbl_model::route_h
// holds them until the next layer's routers are queued, so the drafter notes layer il at the next layer's input and the last at the
// final hidden state); fix() runs at the drafter's flush after the verify (m->batch_n is then the kept count) and takes back, per
// layer, the count of each expert that no kept position nor the first rejected one routed to (the amount moe() added, in the
// counts' frame as it stands now). Counts never go below 0. Not a compile unit: a drafter's file includes it.
struct AcceptHeat {
    bool on = false;
    int n = 0;          // positions of the noted forward (0: nothing pending)
    int64_t pos0 = -1;  // its first position
    std::vector<int> ord;                   // [layers][kMaxPos][topk] the routed experts
    std::vector<int> layer_n;               // [layers] row count routed at layer il (may drop at L20 under STBL_L20_PRUNE)
    std::vector<int64_t> at;                // [layers] the counts' frame (ev_pos0) when moe() added them
    std::vector<double> half;               // [layers] ev_half then
    std::vector<char> seen;                 // [layers] noted in this forward
    uint64_t fixes = 0, taken = 0;          // forwards fixed, counts taken back

    void open(const stbl_model *m) {
        const char *e = getenv("STBL_ACCEPT_HEAT");
        on = e && e[0] && atoi(e) != 0;
        if (!on) return;
        const Cfg &c = m->c;
        ord.assign((size_t)c.layers * kMaxPos * c.topk, 0), layer_n.assign(c.layers, 0), at.assign(c.layers, 0), half.assign(c.layers, 1.0), seen.assign(c.layers, 0);
        fprintf(stderr, "stbl: STBL_ACCEPT_HEAT: a verify's rejected positions after the first add no use counts to the eviction\n");
    }
    // Layer il of the forward in hand (n positions from m->batch_pos0), right after moe() routed it.
    void note(const stbl_model *m, int il, int nn) {
        if (!on || m->ev_tail <= 0 || nn < 2 || m->L[il].kind != LayerKind::kMoE) return;
        const Cfg &c = m->c;
        const int E = c.experts, K = c.topk;
        if (pos0 != m->batch_pos0 || (seen[il] && layer_n[il] != nn)) {
            std::fill(seen.begin(), seen.end(), 0);
            std::fill(layer_n.begin(), layer_n.end(), 0);
            n = nn, pos0 = m->batch_pos0;
        } else if (nn > n) {
            n = nn;
        }
        for (int j = 0; j < nn; j++) {
            const std::vector<int> o = route_topk(c.router, m->route_h + (size_t)j * E, m->L[il].bias_h, E, K);
            std::copy(o.begin(), o.end(), ord.begin() + ((size_t)il * kMaxPos + j) * K);
        }
        layer_n[il] = nn, at[il] = m->ev_pos0, half[il] = m->ev_half, seen[il] = 1;
    }
    // At the flush after the verify of the noted forward.
    void fix(stbl_model *m) {
        if (!on || n < 2) return;
        const int nn = n;
        n = 0;
        if (pos0 != m->batch_pos0 || m->batch_n >= nn || m->ev_tail <= 0) return;  // another forward since, or all kept
        const Cfg &c = m->c;
        const int E = c.experts, K = c.topk, last = m->batch_n;  // rows 0 .. last count (last: the first rejected)
        const int64_t clock = pos0 + m->ev_off;
        for (int il = 0; il < c.layers; il++) {
            if (!seen[il] || layer_n[il] <= last + 1) continue;
            const int lnn = layer_n[il];
            const int *o = ord.data() + (size_t)il * kMaxPos * K;
            auto in_rows = [&](int e, int j0, int j1) {
                for (int j = j0; j < j1; j++)
                    for (int i = 0; i < K; i++)
                        if (o[j * K + i] == e) return true;
                return false;
            };
            const double w = exp((double)(clock - at[il]) / half[il]) * exp(-(double)(m->ev_pos0 - at[il]) / m->ev_half);
            for (int j = last + 1; j < lnn; j++)
                for (int i = 0; i < K; i++) {
                    const int e = o[j * K + i];
                    if (in_rows(e, 0, last + 1) || in_rows(e, last + 1, j) || (i && std::find(o + j * K, o + j * K + i, e) != o + j * K + i)) continue;
                    double &v = m->ev_freq[(size_t)il * E + e];
                    v = std::max(0.0, v - w);
                    taken++;
                }
        }
        fixes++;
    }
};
