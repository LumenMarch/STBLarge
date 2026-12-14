// The images of the language model's sequence (vision.h, "the images of the language model's sequence"): their slots, 3-D
// positions (get_rope_index, modeling_qwen4_exp.py 2183-2289) and features, per model handle. The model reads them through
// stbl_qv_mm_cs (its RoPE rows) and stbl_qv_mm_embed (the image rows of its streams); a sequence without images never gets here
// (QwState::mm stays null). A host compile unit, linked with the vision units after everything else (stbl/Makefile VISION_LAST).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "models/qwen4_exp/vision.h"

struct QvSpan {
    int slot = 0, t = 0, h = 0, w = 0, n = 0;  // slots [slot, slot + n), n = t h w
    int base = 0;                              // the position its first token starts at (all three axes)
    int delta = 0;                             // D after it: a later text slot s is at s + delta
    uint16_t *emb = nullptr;                   // its features on the device [n][dim] (null: positions only, or freed)
};

// The rows' buffers of one stream (stbl_qv_mm_cs): each stream that asks for rows has its own, so a stream's kernels read only
// what that stream wrote before them (the stall-time guess runs qw_attn_mid on a stream of its own).
struct QvRows {
    std::vector<int> ph;      // the rows' positions on the host [rows][3]
    int *pdev = nullptr;      // and on the device
    float *tab = nullptr;     // the rows' table [rows][rot]
    size_t cap = 0;           // rows pdev / tab hold
};

struct QvMm {
    int dim = 0, hc = 0, rot = 0, lh = 0, lw = 0;
    std::vector<QvSpan> spans;
    std::map<cudaStream_t, QvRows> rows;
    const float *owner_cs = nullptr;  // the text table of the model that first asked for rows (another model at the same handle: refused)
    bool check = false;               // STBL_QV_MM_CHECK=1 when the set was made: every image row written is read back and compared
    long long n_gather = 0, n_shift = 0, n_rows = 0, n_check_diff = 0, n_check_rows = 0;  // stbl_qv_mm_stats
};

namespace {

std::mutex g_mu;
std::unordered_map<const void *, QvMm *> g_sets;
std::unordered_multimap<const void *, QvMm *> g_dropped;  // stbl_qv_mm_drop's sets, deleted at the model's close (stbl_qv_mm_forget)
std::atomic<int> g_nsets{0};  // sets in g_sets: a model that never registered an image pays one load of it per forward

void qv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision positions: ") + what + ": " + cudaGetErrorString(e));
}

void put_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

void free_emb(QvSpan &sp) {
    if (sp.emb) cudaFree(sp.emb);
    sp.emb = nullptr;
}

void free_rows(QvMm &mm) {
    for (auto &kv : mm.rows) {
        if (kv.second.pdev) cudaFree(kv.second.pdev);
        if (kv.second.tab) cudaFree(kv.second.tab);
    }
    mm.rows.clear();
}

// slot's position (t, h, w)
void pos_of(const QvMm &mm, int slot, int *out) {
    const QvSpan *last = nullptr;
    for (const QvSpan &sp : mm.spans) {
        if (sp.slot > slot) break;
        last = &sp;
    }
    if (!last) {
        out[0] = out[1] = out[2] = slot;
        return;
    }
    if (slot < last->slot + last->n) {
        const int i = slot - last->slot, hw = last->h * last->w;
        out[0] = last->base + i / hw, out[1] = last->base + i % hw / last->w, out[2] = last->base + i % last->w;
        return;
    }
    out[0] = out[1] = out[2] = slot + last->delta;
}

}  // namespace

extern "C" {

QvMm *stbl_qv_mm_find(const void *m) {
    if (g_nsets.load(std::memory_order_acquire) == 0) return nullptr;
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    return it == g_sets.end() ? nullptr : it->second;
}

int stbl_qv_mm_add(const void *m, int dim, int hc, int rot, int lh, int lw, int slot, int t, int h, int w, const uint16_t *emb, char *err,
                   int errlen) {
    try {
        if (dim <= 0 || hc <= 0 || rot <= 0 || rot % 2 || t <= 0 || h <= 0 || w <= 0 || slot < 0)
            throw std::runtime_error("bad sizes");
        std::lock_guard<std::mutex> g(g_mu);
        QvMm *&mm = g_sets[m];
        if (!mm) {
            mm = new QvMm();
            mm->dim = dim, mm->hc = hc, mm->rot = rot, mm->lh = lh, mm->lw = lw;
            const char *ck_env = getenv("STBL_QV_MM_CHECK");
            mm->check = ck_env && !strcmp(ck_env, "1");
            g_nsets.fetch_add(1, std::memory_order_release);
        }
        if (mm->dim != dim || mm->hc != hc || mm->rot != rot || mm->lh != lh || mm->lw != lw)
            throw std::runtime_error("sizes differ from the set's");
        QvSpan sp;
        sp.slot = slot, sp.t = t, sp.h = h, sp.w = w, sp.n = t * h * w;
        const QvSpan *prev = mm->spans.empty() ? nullptr : &mm->spans.back();
        if (prev && slot < prev->slot + prev->n)
            throw std::runtime_error("image at slot " + std::to_string(slot) + " before the previous one's end " +
                                     std::to_string(prev->slot + prev->n));
        sp.base = slot + (prev ? prev->delta : 0);
        // the next text position: + max(h, w) on the merged grid, t not counted (modeling_qwen4_exp.py 2281: current_pos +=
        // max(H, W) // merge; videos are refused)
        sp.delta = sp.base + std::max(h, w) - (slot + sp.n);
        if (emb) {
            const size_t bytes = (size_t)sp.n * dim * 2;
            qv_ck(cudaMalloc(&sp.emb, bytes), "cudaMalloc");
            // from pageable memory cudaMemcpy returns once the buffer is staged, «but the DMA to final destination may not have
            // completed» (CUDA runtime API, API synchronization behavior); the copy is on the legacy default stream, which the
            // engine's non-blocking stream does not wait for (stream synchronization behavior): wait for it here
            cudaError_t e = cudaMemcpy(sp.emb, emb, bytes, cudaMemcpyHostToDevice);
            if (e == cudaSuccess) e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                free_emb(sp);
                qv_ck(e, "upload");
            }
        }
        mm->spans.push_back(sp);
        return 0;
    } catch (const std::exception &e) {
        put_err(err, errlen, std::string("stbl_qv_mm_add: ") + e.what());
        return -1;
    }
}

void stbl_qv_mm_cut(const void *m, int pos) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    if (it == g_sets.end()) return;
    std::vector<QvSpan> &s = it->second->spans;
    while (!s.empty() && s.back().slot >= pos) {
        free_emb(s.back());
        s.pop_back();
    }
}

void stbl_qv_mm_done(const void *m, int pos) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    if (it == g_sets.end()) return;
    for (QvSpan &sp : it->second->spans)
        if (sp.slot + sp.n <= pos) free_emb(sp);
}

void stbl_qv_mm_drop(const void *m) {
    // emptied and taken out of the registry, not deleted: a model's QwState::mm may still point at it until its next forward's
    // lookup (a draft step in between reads an empty set: the text table)
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    if (it == g_sets.end()) return;
    QvMm *mm = it->second;
    for (QvSpan &sp : mm->spans) free_emb(sp);
    mm->spans.clear();
    free_rows(*mm);
    g_sets.erase(it);
    g_nsets.fetch_sub(1, std::memory_order_release);
    g_dropped.emplace(m, mm);
}

void stbl_qv_mm_forget(const void *m) {
    // at the model's close (QwRecipe::close: its forwards are over): its set, dropped or not, deleted, so that nothing of it stays
    // and a model opened later at the same handle starts without it
    stbl_qv_mm_drop(m);
    std::lock_guard<std::mutex> g(g_mu);
    auto r = g_dropped.equal_range(m);
    for (auto it = r.first; it != r.second; ++it) delete it->second;
    g_dropped.erase(r.first, r.second);
}

int stbl_qv_mm_stats(const void *m, long long *out) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    for (int i = 0; i < 8; i++) out[i] = 0;
    if (it == g_sets.end()) return -1;
    const QvMm &mm = *it->second;
    out[0] = mm.n_gather, out[1] = mm.n_shift, out[2] = mm.n_rows, out[3] = mm.n_check_diff, out[4] = mm.n_check_rows;
    return 0;
}

int stbl_qv_mm_count(const void *m) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    return it == g_sets.end() ? 0 : (int)it->second->spans.size();
}

int stbl_qv_mm_pos(const void *m, int slot, int *out) {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_sets.find(m);
    if (it == g_sets.end()) return -1;
    pos_of(*it->second, slot, out);
    return 0;
}

const float *stbl_qv_mm_cs(QvMm *mm, const float *cs, int lo, int hi, int rot, cudaStream_t st) {
    if (!mm || mm->spans.empty()) return cs;
    if (rot != mm->rot) throw std::runtime_error("vision positions: rotary dims " + std::to_string(rot) + ", the set's " + std::to_string(mm->rot));
    if (!mm->owner_cs) mm->owner_cs = cs;
    if (mm->owner_cs != cs)  // the handle's address reused by another model while this set was not dropped
        throw std::runtime_error("vision positions: the image set belongs to another model (stbl_qv_mm_drop before stbl_close)");
    const QvSpan &last = mm->spans.back();
    if (lo >= last.slot + last.n) {  // text after the last image: row s is the table's s + D
        mm->n_shift++;
        return cs + (ptrdiff_t)last.delta * rot;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    qv_ck(cudaStreamIsCapturing(st, &cap), "cudaStreamIsCapturing");
    if (cap != cudaStreamCaptureStatusNone)  // a graph would freeze this forward's rows and pointer
        throw std::runtime_error("vision positions: the rows asked for while the stream is being captured into a graph");
    QvRows &R = mm->rows[st];
    const size_t rows = (size_t)std::max(hi - lo, 1);
    if (rows > R.cap) {
        if (R.pdev) qv_ck(cudaFree(R.pdev), "cudaFree");
        if (R.tab) qv_ck(cudaFree(R.tab), "cudaFree");
        R.pdev = nullptr, R.tab = nullptr, R.cap = 0;
        qv_ck(cudaMalloc(&R.pdev, rows * 3 * sizeof(int)), "cudaMalloc");
        qv_ck(cudaMalloc(&R.tab, rows * rot * sizeof(float)), "cudaMalloc");
        R.cap = rows;
    }
    R.ph.resize(rows * 3);
    for (size_t r = 0; r < rows; r++) pos_of(*mm, lo + (int)r, &R.ph[3 * r]);
    // pageable memory: the copy is staged before the call returns, and runs in this stream's order (after the kernels of this
    // stream that read its previous rows; another stream has buffers of its own)
    qv_ck(cudaMemcpyAsync(R.pdev, R.ph.data(), rows * 3 * sizeof(int), cudaMemcpyHostToDevice, st), "positions upload");
    stbl_qv_mrope_rows(R.tab, cs, R.pdev, (int)rows, rot, mm->lh, mm->lw, st);
    mm->n_gather++;
    return R.tab - (ptrdiff_t)lo * rot;
}

void stbl_qv_mm_embed(QvMm *mm, float *X, int slot0, int n, int dim, int hc, cudaStream_t st) {
    if (!mm) return;
    if (dim != mm->dim || hc != mm->hc) throw std::runtime_error("vision positions: the model's sizes differ from the set's");
    for (const QvSpan &sp : mm->spans) {
        const int a = std::max(slot0, sp.slot), b = std::min(slot0 + n, sp.slot + sp.n);
        if (a >= b) continue;
        if (!sp.emb)  // fed again without its features (registered by position only, or freed after its prefill): never silently
            throw std::runtime_error("vision positions: slots " + std::to_string(a) + ".." + std::to_string(b - 1) + " of the image at slot " +
                                     std::to_string(sp.slot) + " fed without its features");
        float *dst = X + (size_t)(a - slot0) * hc * dim;
        const uint16_t *src = sp.emb + (size_t)(a - sp.slot) * dim;
        stbl_qv_embed_rows(dst, src, b - a, dim, hc, st);
        mm->n_rows += b - a;
        if (mm->check) {  // STBL_QV_MM_CHECK: the rows read back from the stream's buffer against the uploaded features, bit for bit
            const size_t nr = (size_t)(b - a);
            std::vector<float> got(nr * hc * dim);
            std::vector<uint16_t> want(nr * dim);
            qv_ck(cudaStreamSynchronize(st), "check sync");
            qv_ck(cudaMemcpy(got.data(), dst, got.size() * 4, cudaMemcpyDeviceToHost), "check read");
            qv_ck(cudaMemcpy(want.data(), src, want.size() * 2, cudaMemcpyDeviceToHost), "check read");
            for (size_t r = 0; r < nr; r++)
                for (int k = 0; k < hc; k++)
                    for (int c = 0; c < dim; c++) {
                        uint32_t u;
                        memcpy(&u, &got[(r * hc + k) * dim + c], 4);
                        mm->n_check_diff += u != ((uint32_t)want[r * dim + c] << 16);
                    }
            mm->n_check_rows += (long long)nr;
        }
    }
}

}  // extern "C"
