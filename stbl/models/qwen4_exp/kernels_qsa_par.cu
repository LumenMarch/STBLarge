// STBL_QW_QSA_PAR: the sdpa form of the QSA attention with its key blocks over many thread blocks (models/qwen4_exp/kq_qsa_par.cuh),
// bit for bit kernels_qsa.cu's kq_qsa_sdpa. A compile unit of its own: its kernels, scratch and switches live here; kernels_qsa.cu's
// stbl_qw_qsa_attn calls in when the switch is on.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_qsa_par.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

// An integer switch: unset or empty -> def; digits only, else refused.
static int qsp_env(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !e[0]) return def;
    for (const char *c = e; *c; c++)
        if (*c < '0' || *c > '9') throw std::runtime_error(std::string(name) + "=" + e + " is not a non-negative integer");
    return atoi(e);
}

static int qsp_par_def = 0;  // stbl_qw_qsa_par_default

extern "C" {

// STBL_QW_QSA_PAR's value where it is unset or empty (the recipe's load: 3 on the 4-bit checkpoint, 1 on the BF16 one), before the first stbl_qw_qsa_par_on.
void stbl_qw_qsa_par_default(int on) { qsp_par_def = on; }

// STBL_QW_QSA_PAR: unset or empty the default above (else 0), "0" off (kq_qsa_sdpa); "1", "2", "3" on, in kq_qsa_par.cuh's form 1, 2, 3;
// any other value refused.
int stbl_qw_qsa_par_on() {
    static const int v = [] {
        const int x = qsp_env("STBL_QW_QSA_PAR", qsp_par_def);
        if (x > 3) throw std::runtime_error("STBL_QW_QSA_PAR is 0, 1, 2 or 3");
        return x;
    }();
    return v;
}

// STBL_QW_QSA_PAR_PF: form 1's chain L2 prefetch distance in key blocks (unset: 0, none).
int stbl_qw_qsa_par_pf() {
    static const int pfb = qsp_env("STBL_QW_QSA_PAR_PF", 0);
    return pfb;
}

// The parallel form `form` (1, 2, 3) with form 1's chain L2 prefetch distance pfb (blocks; 0 none). The scratch (qspar::ws_bytes(),
// about 18 MB) is allocated at the first call, which must not be inside a stream capture; forms 2 and 3 also hold their blocks' P V
// (qspar::acc_fit: about 12 KB a position, kv head and key block), grown outside captures; a call inside a capture that would need
// it grown runs form 1 (the same bits).
// The scratch the first call allocates and the P V buffer acc_fit grows: kept while models are open, freed by stbl_qw_qsa_par_forget
// (load.cu qw_pipes_idle: when the last model closes).
static char *qsp_base = nullptr;
static float *qsp_acc = nullptr;
static size_t qsp_cap = 0;

size_t stbl_qw_qsa_par_forget() {
    const size_t n = (qsp_base ? qspar::ws_bytes() : 0) + qsp_cap * sizeof(float);
    if (qsp_base) cudaFree(qsp_base);
    if (qsp_acc) cudaFree(qsp_acc);
    qsp_base = nullptr, qsp_acc = nullptr, qsp_cap = 0;
    return n;
}

void stbl_qw_qsa_sdpa_par_v(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                            int pos0, int n, int qh, int epi, int form, int pfb, cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (n > qspar::kMaxN) throw std::runtime_error("stbl_qw_qsa_sdpa_par: more positions than kMaxPos");
    if (epi < 0 || epi > 2 || pfb < 0 || form < 1 || form > 3) throw std::runtime_error("stbl_qw_qsa_sdpa_par: bad epi, form or prefetch distance");
    char *&base = qsp_base;
    if (!base) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone)
            throw std::runtime_error("stbl_qw_qsa_sdpa_par: first call inside a stream capture (the scratch is allocated then)");
        if (cudaMalloc(&base, qspar::ws_bytes()) != cudaSuccess) throw std::runtime_error("stbl_qw_qsa_sdpa_par: scratch allocation failed");
        fprintf(stderr, "stbl: qwen4_exp: STBL_QW_QSA_PAR: the sdpa attention's key blocks in parallel (chain prefetch %d key blocks, "
                "scratch %.1f MB)\n", pfb, qspar::ws_bytes() / 1e6);
    }
    float *&acc = qsp_acc;
    size_t &cap = qsp_cap;
    if (form > 1) {
        const int fit = qspar::acc_fit(&acc, &cap, pos0, n, st);
        if (fit == 2) throw std::runtime_error("stbl_qw_qsa_sdpa_par: P V scratch allocation failed");
        if (fit == 1) form = 1;
    }
    qspar::run(o, q, gate, kc, vc, sel, nsel, pos0, n, qh, epi, form, pfb, qspar::ws_carve(base), acc, st, lc, lp);
}

// Form 1 with the chain's L2 prefetch distance pfb.
void stbl_qw_qsa_sdpa_par_pf(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                             int pos0, int n, int qh, int epi, int pfb, cudaStream_t st) {
    stbl_qw_qsa_sdpa_par_v(o, q, gate, kc, vc, sel, nsel, pos0, n, qh, epi, 1, pfb, st);
}

// The form STBL_QW_QSA_PAR names, with the prefetch distance STBL_QW_QSA_PAR_PF gives (stbl_qw_qsa_par_pf).
void stbl_qw_qsa_sdpa_par(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                          int pos0, int n, int qh, int epi, cudaStream_t st, int lc, int lp) {
    stbl_qw_qsa_sdpa_par_v(o, q, gate, kc, vc, sel, nsel, pos0, n, qh, epi, stbl_qw_qsa_par_on(), stbl_qw_qsa_par_pf(), st, lc, lp);
}

}  // extern "C"
