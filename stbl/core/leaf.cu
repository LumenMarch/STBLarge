// The draft head's runner-up as a leaf of the verify forward (core/leaf.h): the rule's choice, the temperature's fit on the
// request's labels, the runner-up's id and a kept leaf's copies. A compile unit of its own, linked last: none of its code or types
// is shared with stbl/model.cu, which calls it through core/leaf.h only.
#include "core/leaf.h"
#include "ops/common.cuh"
#include "ops/head_screen.cuh"  // kScreenParts: the draft screen's scratch layout (ops/draft_screen.cu stbl_ds_screen)

#include <math.h>
#include <stdio.h>

#include <algorithm>

namespace {

constexpr int kLeafMax = 8;    // drafts a round notes (the engine's kMaxPos)
constexpr int kLeafCopies = 128;
constexpr int kNone = 0x7f7f7f7f;  // an id slot's fill: no runner-up found

__global__ void k_leaf_id2_row(int *out, const float *row, const float *bias, int V, const float *top2, const int *ids) {
    pdl_wait();
    const float v2 = top2[1];
    const int i1 = *ids;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < V; e += gridDim.x * blockDim.x)
        if (e != i1 && row[e] + bias[e] == v2) atomicMin(out, e);
}

__global__ void k_leaf_id2_cand(int *out, const float *val, const int *cand, int cap, const int *cnt, const float *top2, const int *ids) {
    pdl_wait();
    const float v2 = top2[1];
    const int i1 = *ids, c = min(*cnt, cap);
    for (int i = threadIdx.x; i < c; i += blockDim.x)
        if (cand[i] != i1 && val[i] == v2) atomicMin(out, cand[i]);
}

struct LeafCp {
    float *dst;
    const float *src;
    size_t n;
};

__global__ void k_leaf_copy(const LeafCp *c) {
    pdl_wait();
    const LeafCp x = c[blockIdx.y];
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < x.n; i += (size_t)gridDim.x * blockDim.x) x.dst[i] = x.src[i];
}

void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("leaf: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

// The fit: P(runner-up right | draft wrong) = q = p e^(-margin / T) / (1 - p) (the draft head's own odds of its top two at
// temperature T over the rule's p), the labels in margin bins (kBinW wide, the last one open; their mean margin and p), T the
// maximum over a grid of ln T of the labels' log-likelihood minus kPrior / 2 (ln T - ln t0)^2 (the prior weighs as kPrior labels
// do near its value: QwCal's kPrior).
struct StblLeaf {
    static constexpr int kBins = 32;
    static constexpr double kBinW = 0.5, kPrior = 10.0;
    double t0 = 1, T = 1;
    int ratio = 0, dense = 0, maxpos = 8;
    StblLeafAdopt adopt = nullptr;
    // the round
    int pos0 = -1, nv = 0, noted = 0;
    double p[kLeafMax] = {}, mg[kLeafMax] = {};
    bool hung = false;
    int depth = 0, token = -1, col = -1;
    int *id2_dev = nullptr, *id2_h = nullptr;
    LeafCp *cp_dev = nullptr, *cp_h = nullptr;
    // the fit
    double n[kBins] = {}, y[kBins] = {}, msum[kBins] = {}, psum[kBins] = {};
    uint64_t labels = 0;
    // counters: rounds, leaves hung (the rule's, a test's), kept, refused (group rule, width), runner-up not found, labels right
    uint64_t rounds = 0, chosen = 0, forced = 0, kept = 0, ref_group = 0, ref_width = 0, notfound = 0, right = 0;

    double q(double pp, double m, double t) const {
        if (!(pp > 0) || !(pp < 1)) return pp >= 1 ? 1 - 1e-6 : 1e-6;
        const double v = pp * exp(-std::max(m, 0.0) / t) / (1 - pp);
        return std::min(1 - 1e-6, std::max(1e-6, v));
    }
    void fit() {
        double bestv = -INFINITY, bestt = t0;
        for (int i = 0; i <= 120; i++) {
            const double lt = log(0.25) + (log(16.0) - log(0.25)) * i / 120, t = exp(lt);
            double l = -0.5 * kPrior * (lt - log(t0)) * (lt - log(t0));
            for (int b = 0; b < kBins; b++)
                if (n[b] > 0) {
                    const double qq = q(psum[b] / n[b], msum[b] / n[b], t);
                    l += y[b] * log(qq) + (n[b] - y[b]) * log(1 - qq);
                }
            if (l > bestv) bestv = l, bestt = t;
        }
        T = bestt;
    }
    bool group_refused(int pl) const { return ratio > 0 && (pl + 1) % ratio == 0 && (pl + 1) / ratio > dense; }
};

extern "C" {

StblLeaf *stbl_leaf_new(double t0, int ratio, int dense, int maxpos, StblLeafAdopt adopt) {
    StblLeaf *L = new StblLeaf();
    L->t0 = L->T = t0 > 0 ? t0 : 1, L->ratio = ratio, L->dense = dense, L->maxpos = maxpos, L->adopt = adopt;
    ck(cudaMalloc(&L->id2_dev, kLeafMax * sizeof(int)), "id slots");
    ck(cudaMallocHost(&L->id2_h, kLeafMax * sizeof(int)), "id slots (host)");
    ck(cudaMalloc(&L->cp_dev, kLeafCopies * sizeof(LeafCp)), "copy list");
    ck(cudaMallocHost(&L->cp_h, kLeafCopies * sizeof(LeafCp)), "copy list (host)");
    return L;
}

void stbl_leaf_free(StblLeaf *L) {
    if (!L) return;
    cudaFree(L->id2_dev), cudaFreeHost(L->id2_h), cudaFree(L->cp_dev), cudaFreeHost(L->cp_h);
    delete L;
}

void stbl_leaf_round(StblLeaf *L, int pos0) {
    L->pos0 = pos0, L->nv = 0, L->noted = 0, L->hung = false, L->depth = 0, L->token = -1, L->col = -1;
    if (pos0 >= 0) L->rounds++;
}

void stbl_leaf_note(StblLeaf *L, int k, double p, double margin) {
    if (k < 0 || k >= kLeafMax) return;
    L->p[k] = p, L->mg[k] = margin, L->noted = std::max(L->noted, k + 1);
}

void stbl_leaf_id2(StblLeaf *L, int k, int exact, const float *row, const float *bias, int V, const void *scr, int cap, const int *cnt,
                   const float *top2, const int *ids, cudaStream_t st) {
    if (k < 0 || k >= kLeafMax || L->pos0 < 0) return;
    int *out = L->id2_dev + k;
    ck(cudaMemsetAsync(out, 0x7f, sizeof(int), st), "id slot");
    if (exact) return launch(k_leaf_id2_row, 64, 256, 0, st, out, row, bias, V, top2, ids);
    const float *val = (const float *)scr + 2 * kScreenParts;
    launch(k_leaf_id2_cand, 1, 256, 0, st, out, val, (const int *)(val + cap), cap, cnt, top2, ids);
}

int stbl_leaf_choose(StblLeaf *L, int nv, double best, int price2, double rate, double s, cudaStream_t st) {
    L->nv = nv;
    if (L->pos0 < 0 || nv < 1 || nv > L->noted) return 0;
    double A = 1, tok = 1;
    for (int i = 0; i < nv; i++) A *= L->p[i], tok += A;
    double bv = 0;
    int bk = -1;
    A = 1;
    for (int i = 0; i < nv; i++) {
        const double v = A * L->p[i] * exp(-std::max(L->mg[i], 0.0) / L->T);
        if (v > bv) bv = v, bk = i;
        A *= L->p[i];
    }
    if (bk < 0) return 0;
    const bool gain = price2 ? rate * s < bv : (best * tok + s) / (tok + bv) < best;
    if (!gain) return 0;
    if (nv + 2 > L->maxpos) return L->ref_width++, 0;
    if (L->group_refused(L->pos0 + bk + 1)) return L->ref_group++, 0;
    ck(cudaMemcpyAsync(L->id2_h, L->id2_dev, nv * sizeof(int), cudaMemcpyDeviceToHost, st), "id slots back");
    ck(cudaStreamSynchronize(st), "id slots back");
    const int id = L->id2_h[bk];
    if (id < 0 || id == kNone) return L->notfound++, 0;
    L->hung = true, L->depth = bk + 1, L->token = id, L->col = nv + 1, L->chosen++;
    return L->depth;
}

int stbl_leaf_force(StblLeaf *L, int pos0, int nv, int depth, int token) {
    stbl_leaf_round(L, pos0);
    L->rounds--;
    L->nv = nv;
    if (depth < 1 || depth > nv || nv + 2 > L->maxpos) return L->ref_width++, 0;
    if (L->group_refused(pos0 + depth)) return L->ref_group++, 0;
    L->hung = true, L->depth = depth, L->token = token, L->col = nv + 1, L->forced++;
    return 1;
}

int stbl_leaf_armed(const StblLeaf *L, int pos, int n, const int *tokens) {
    if (!L || !L->hung || pos != L->pos0 || n != L->col + 1 || tokens[n - 1] != L->token) return 0;
    return L->depth;
}

int stbl_leaf_get(const StblLeaf *L, int *pos0, int *depth, int *token, int *col) {
    if (!L || !L->hung) return 0;
    *pos0 = L->pos0, *depth = L->depth, *token = L->token, *col = L->col;
    return 1;
}

void stbl_leaf_disarm(StblLeaf *L) { L->hung = false, L->pos0 = -1, L->nv = 0; }

void stbl_leaf_label(StblLeaf *L, int k, int miss, int kept, cudaStream_t st) {
    if (kept) L->kept++;
    if (L->pos0 < 0 || k < 0 || k >= L->nv || k >= L->noted || miss < 0) return;
    ck(cudaMemcpyAsync(L->id2_h + k, L->id2_dev + k, sizeof(int), cudaMemcpyDeviceToHost, st), "id slot back");
    ck(cudaStreamSynchronize(st), "id slot back");
    const bool ok = L->id2_h[k] == miss;
    const double m = std::max(L->mg[k], 0.0);
    const int b = std::min(StblLeaf::kBins - 1, (int)(m / StblLeaf::kBinW));
    L->n[b] += 1, L->y[b] += ok, L->msum[b] += m, L->psum[b] += L->p[k], L->labels++, L->right += ok;
    L->fit();
}

StblLeafAdopt stbl_leaf_adopt_fn(const StblLeaf *L) { return L->adopt; }

void stbl_leaf_reset(StblLeaf *L) {
    for (int b = 0; b < StblLeaf::kBins; b++) L->n[b] = L->y[b] = L->msum[b] = L->psum[b] = 0;
    L->labels = 0, L->T = L->t0;
}

size_t stbl_leaf_words(const StblLeaf *) { return 4 * StblLeaf::kBins + 2; }

void stbl_leaf_save(const StblLeaf *L, double *w) {
    const int B = StblLeaf::kBins;
    for (int b = 0; b < B; b++) w[b] = L->n[b], w[B + b] = L->y[b], w[2 * B + b] = L->msum[b], w[3 * B + b] = L->psum[b];
    w[4 * B] = L->T, w[4 * B + 1] = (double)L->labels;
}

void stbl_leaf_load(StblLeaf *L, const double *w) {
    const int B = StblLeaf::kBins;
    for (int b = 0; b < B; b++) L->n[b] = w[b], L->y[b] = w[B + b], L->msum[b] = w[2 * B + b], L->psum[b] = w[3 * B + b];
    L->T = w[4 * B], L->labels = (uint64_t)w[4 * B + 1];
}

double stbl_leaf_t(const StblLeaf *L) { return L->T; }

void stbl_leaf_copy(StblLeaf *L, float *const *dst, const float *const *src, const size_t *n, int cnt, cudaStream_t st) {
    for (int c0 = 0; c0 < cnt; c0 += kLeafCopies) {
        const int c = std::min(kLeafCopies, cnt - c0);
        ck(cudaStreamSynchronize(st), "copy list (its staging reused)");
        size_t most = 1;
        for (int i = 0; i < c; i++) L->cp_h[i] = {dst[c0 + i], src[c0 + i], n[c0 + i]}, most = std::max(most, n[c0 + i]);
        ck(cudaMemcpyAsync(L->cp_dev, L->cp_h, c * sizeof(LeafCp), cudaMemcpyHostToDevice, st), "copy list up");
        launch(k_leaf_copy, dim3((unsigned)std::min<size_t>(64, (most + 255) / 256), c), 256, 0, st, (const LeafCp *)L->cp_dev);
    }
}

int stbl_leaf_counts(const StblLeaf *L, double *out, int n) {
    const double v[11] = {(double)L->rounds, (double)L->chosen, (double)L->forced, (double)L->kept, (double)L->ref_group, (double)L->ref_width,
                          (double)L->notfound, (double)L->labels, (double)L->right, L->T, L->t0};
    for (int i = 0; i < n && i < 11; i++) out[i] = v[i];
    return 11;
}

void stbl_leaf_close(const StblLeaf *L) {
    fprintf(stderr, "stbl: leaf: rounds %llu, leaves hung %llu (a test's %llu), kept %llu; not hung: the group rule %llu, the width %llu, runner-up "
                    "not found %llu; labels %llu (runner-up right %llu); T %.3f (prior %.3f)\n",
            (unsigned long long)L->rounds, (unsigned long long)L->chosen, (unsigned long long)L->forced, (unsigned long long)L->kept,
            (unsigned long long)L->ref_group, (unsigned long long)L->ref_width, (unsigned long long)L->notfound, (unsigned long long)L->labels,
            (unsigned long long)L->right, L->T, L->t0);
}

}  // extern "C"
