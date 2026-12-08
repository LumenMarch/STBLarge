// STBL_QW_GR_SEL's choice for one width (layer.cu qw_gr_tune): the timed rounds of the core's GEMV (t[0]) and of the streamed kernel
// (t[1]), each arm's median and interquartile range (the rounds sorted: the values at (R - 1) / 4 and R - 1 - (R - 1) / 4, a median the
// mean of the middle two for even R). The streamed kernel is taken where the core's median exceeds its median by more than the larger
// of the two ranges (the timing's own spread); otherwise the core's GEMV. Host code only (no CUDA), so that its rule can be tested alone.
#pragma once
#include <algorithm>
#include <vector>

struct QwGrPick {
    float med[2], iqr[2];
    bool streamed;
};

inline QwGrPick qw_gr_pick(std::vector<float> t0, std::vector<float> t1) {
    QwGrPick p{};
    std::vector<float> *t[2] = {&t0, &t1};
    for (int a = 0; a < 2; a++) {
        std::vector<float> &v = *t[a];
        std::sort(v.begin(), v.end());
        const size_t R = v.size(), q = R ? (R - 1) / 4 : 0;
        p.med[a] = R ? (R % 2 ? v[R / 2] : (v[R / 2 - 1] + v[R / 2]) / 2) : 0.f;
        p.iqr[a] = R ? v[R - 1 - q] - v[q] : 0.f;
    }
    p.streamed = !t0.empty() && !t1.empty() && p.med[0] - p.med[1] > std::max(p.iqr[0], p.iqr[1]);
    return p;
}
