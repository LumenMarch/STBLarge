// STBL_QW_GR_SEL's choice for one width (layer.cu qw_gr_tune): the timed rounds of the core's GEMV (t[0]) and of the streamed kernel
// (t[1]), each in the order taken; each arm's median and interquartile range (the rounds sorted: the values at (R - 1) / 4 and R - 1 -
// (R - 1) / 4, a median the mean of the middle two for even R), and the timing's own noise: for each arm the difference between the
// medians of the first and the second half of its rounds (the same kernel timed again), the larger of the two arms'. The streamed
// kernel is taken where the core's median exceeds its median by more than that noise; a tie within it, or the core faster, keeps the
// core's GEMV (the default path). A round or two far off moves a half's median less than an interquartile range of six rounds.
// Host code only (no CUDA), so that its rule can be tested alone.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

struct QwGrPick {
    float med[2], iqr[2];
    bool streamed;
    float noise;
};

inline float qw_gr_median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t R = v.size();
    return R ? (R % 2 ? v[R / 2] : (v[R / 2 - 1] + v[R / 2]) / 2) : 0.f;
}

inline QwGrPick qw_gr_pick(std::vector<float> t0, std::vector<float> t1) {
    QwGrPick p{};
    std::vector<float> *t[2] = {&t0, &t1};
    for (int a = 0; a < 2; a++) {
        std::vector<float> &v = *t[a];
        const size_t h = v.size() / 2;
        if (h) p.noise = std::max(p.noise, std::fabs(qw_gr_median({v.begin(), v.begin() + h}) - qw_gr_median({v.begin() + h, v.end()})));
        p.med[a] = qw_gr_median(v);
        std::sort(v.begin(), v.end());
        const size_t R = v.size(), q = R ? (R - 1) / 4 : 0;
        p.iqr[a] = R ? v[R - 1 - q] - v[q] : 0.f;
    }
    p.streamed = !t0.empty() && !t1.empty() && p.med[0] - p.med[1] > p.noise;
    return p;
}
