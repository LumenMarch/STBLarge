// STBL_F12_RES's reading and checks (res_io.h): host code only, built into libstbl.so by the same nvcc command and flags as
// safetensors.cpp (stbl/Makefile's RECIPE_HOST). The directory (stbl/f12resconv.cpp): res.bin, the wv12 blocks
// (core/wv12_format.h), and res.manifest, after the checkpoint's identity one line a matrix ("mat TENSOR SHARD OFFSET ROWS K AT
// BYTES ESCAPES CRC32C"), one a matrix the converter left BF16 ("skip TENSOR SHARD OFFSET ROWS K", its --skip-shape), the
// options ("scope ...") and the total ("total N RAW PACKED").
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <exception>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/crc32c.h"
#include "core/wv12_format.h"
#include "models/glm5_next/res_io.h"
#include "safetensors.h"

extern "C" void stbl_pf_xbatch_mode(int mode);  // kc10_xbatch.cu (core/kc10_api.h)
extern "C" void stbl_pf_strided_mode(int mode);  // prefill_strided.cu (kernels.h)

struct GlmResIo {
    struct Mat {
        std::string shard;
        uint64_t off = 0, at = 0, bytes = 0, esc = 0;
        int rows = 0, k = 0;
        uint32_t crc = 0;  // CRC32C of the block
        bool used = false;
    };
    std::string dir, tag;
    std::map<std::string, Mat> mats;   // by tensor name
    std::map<std::string, Mat> skips;  // matrices of a shape the converter left BF16 (its --skip-shape): only shard, offset, shape
    std::vector<std::map<std::string, Mat>::iterator> by_idx;  // GlmResMat::idx
    std::string scope;
    bool total = false;
    uint64_t t_n = 0, t_raw = 0, t_packed = 0;  // the total line
    int fd = -1;
    uint64_t raw = 0, packed = 0;
    std::vector<uint8_t> blk;  // the block glm_res_io_read gives
    std::vector<std::string> names;
    std::mt19937_64 rng{std::random_device{}()};
    int picks_n = 0;
    std::string picks;
};

static int glm_res_bad(const GlmResIo *r, char *err, int n, const std::string &why) {
    snprintf(err, n, "STBL_F12_RES: %s: %s", r->dir.c_str(), why.c_str());
    return 0;
}

static int glm_res_line(GlmResIo *r, const char *line, char *err, int n) {
    std::istringstream ls(line);
    std::string key, t, crc;
    ls >> key;
    if (key == "total") {
        if (r->total || !(ls >> r->t_n >> r->t_raw >> r->t_packed)) return glm_res_bad(r, err, n, std::string("res.manifest: ") + line);
        r->total = true;
        return 1;
    }
    if (key == "scope") {
        std::getline(ls, r->scope);
        return 1;
    }
    if (key == "skip") {
        GlmResIo::Mat x;
        if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k)) return glm_res_bad(r, err, n, std::string("res.manifest: ") + line);
        if (r->mats.count(t) || !r->skips.emplace(t, x).second) return glm_res_bad(r, err, n, "res.manifest names " + t + " twice");
        return 1;
    }
    if (key != "mat") return 1;
    GlmResIo::Mat x;
    char *e = nullptr;
    if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k >> x.at >> x.bytes >> x.esc >> crc) || crc.size() != 8 ||
        (x.crc = (uint32_t)strtoul(crc.c_str(), &e, 16), *e))
        return glm_res_bad(r, err, n, std::string("res.manifest: ") + line);
    if (r->skips.count(t) || !r->mats.emplace(t, x).second) return glm_res_bad(r, err, n, "res.manifest names " + t + " twice");
    return 1;
}

static int glm_res_ready(GlmResIo *r, char *err, int n) {
    if (r->mats.empty()) return glm_res_bad(r, err, n, "res.manifest names no matrix");
    // the blocks 4 KiB aligned, none overlapping another; the total line their count, BF16 bytes and packed bytes
    std::vector<std::pair<uint64_t, uint64_t>> span;
    uint64_t raw = 0, packed = 0;
    for (const auto &kv : r->mats) {
        const GlmResIo::Mat &x = kv.second;
        if (x.at % wv12::kAlign || x.bytes % wv12::kAlign) return glm_res_bad(r, err, n, kv.first + ": its block is not 4 KiB aligned");
        span.emplace_back(x.at, x.bytes);
        raw += (uint64_t)x.rows * x.k * 2, packed += x.bytes;
    }
    std::sort(span.begin(), span.end());
    for (size_t i = 1; i < span.size(); i++)
        if (span[i].first < span[i - 1].first + span[i - 1].second)
            return glm_res_bad(r, err, n, "res.manifest: two blocks overlap at " + std::to_string(span[i].first));
    if (!r->total || r->t_n != r->mats.size() || r->t_raw != raw || r->t_packed != packed)
        return glm_res_bad(r, err, n, "res.manifest's total line is not its " + std::to_string(r->mats.size()) + " matrices, " + std::to_string(raw) +
                                  " and " + std::to_string(packed) + " bytes");
    r->fd = ::open((r->dir + "/res.bin").c_str(), O_RDONLY);
    if (r->fd < 0) return glm_res_bad(r, err, n, "no res.bin");
    uint64_t end = 0;
    for (const auto &kv : r->mats) end = std::max(end, kv.second.at + kv.second.bytes);
    struct stat st;
    if (fstat(r->fd, &st) || (uint64_t)st.st_size != end) return glm_res_bad(r, err, n, "res.bin is not " + std::to_string(end) + " bytes");
    return 1;
}

GlmResIo *glm_res_io_open(const char *sw, const StDir *f, const stbl_model *m, GlmResIdentity identity, char *err, int n) {
    const std::string &p0 = f->paths.at(0);
    const std::string ckpt = p0.substr(0, p0.rfind('/'));
    std::unique_ptr<GlmResIo, void (*)(GlmResIo *)> r(new GlmResIo, glm_res_io_free);  // res.bin closed too on a refusal
    r->dir = strcmp(sw, "1") ? std::string(sw) : ckpt + ".f12res";
    try {
        for (const std::string &line : identity(m, ckpt, r->dir, &r->tag))
            if (!glm_res_line(r.get(), line.c_str(), err, n)) return nullptr;
    } catch (const std::exception &e) {  // the identity's refusal, as it words it
        snprintf(err, n, "%s", e.what());
        return nullptr;
    }
    if (!glm_res_ready(r.get(), err, n)) return nullptr;
    return r.release();
}

const char *glm_res_io_auto(const StDir *f) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f12res";
    if (access((dir + "/res.manifest").c_str(), F_OK) == 0) return "1";
    fprintf(stderr, "stbl: STBL_F12_RES: off (no %s/res.manifest; =1 or a directory requires one)\n", dir.c_str());
    return nullptr;
}

void glm_res_io_ent_auto(const StDir *f) {
    const char *v = getenv("STBL_ENT");
    if (v && v[0]) return;
    const std::string &p0 = f->paths.at(0);
    const std::string base = p0.substr(0, p0.rfind('/')), x = base + ".entx64", e = base + ".ent";
    const char *dir = nullptr;
    if (access((x + "/entx.manifest").c_str(), F_OK) == 0 && access((x + "/ent.manifest").c_str(), F_OK) != 0) dir = x.c_str();
    else if (access((e + "/ent.manifest").c_str(), F_OK) == 0) dir = e.c_str();
    else {
        fprintf(stderr, "stbl: STBL_ENT: off (no %s/entx.manifest or %s/ent.manifest; =1 or a directory requires one)\n", x.c_str(), e.c_str());
        return;
    }
    // A switch set that the copy refuses gives way (each test as where it is refused: STBL_F12 dvs::on, one derived expert store a
    // load; then ent_late / gdec_xlate's order, STBL_PF_PIECE as core/engine_load.cu parses it into m->pf_piece, not kPiece = 2 MiB).
    // STBL_NURSERY: refused only by the 7-bit cache (gdec_p7_open, on the switch's value), which an x64 copy turns on as
    // stbl_p7c_decide parses STBL_GDEC_AUTO (default 1), STBL_GDEC and STBL_GDEC_P7; the nursery itself never opens on this model
    // (nursery_open needs scales read with the codes, sdiv > 0; these experts have none), so with the .ent copy it is not refused.
    const char *f12 = getenv("STBL_F12"), *ur = getenv("STBL_URING"), *ds = getenv("STBL_DIRECT_SLOT"), *pp = getenv("STBL_PF_PIECE"),
               *pd = getenv("STBL_PF_DEFER"), *nu = getenv("STBL_NURSERY"), *au = getenv("STBL_GDEC_AUTO"), *gd = getenv("STBL_GDEC"),
               *p7 = getenv("STBL_GDEC_P7");
    const int on = au && au[0] ? atoi(au) != 0 : 1, g = gd && gd[0] ? atoi(gd) : on;
    const bool p7_on = dir == x.c_str() && (p7 && p7[0] ? atoi(p7) == 1 && g == 1 : on && g == 1);
    const char *by = f12 && f12[0] && strcmp(f12, "0") ? "STBL_F12"
                     : ur && ur[0] && !atoi(ur)       ? "STBL_URING"
                     : ds && ds[0] && atoi(ds)        ? "STBL_DIRECT_SLOT"
                     : p7_on && nu && nu[0] && atoi(nu) ? "STBL_NURSERY"
                     : pp && pp[0] && (std::max<uint64_t>(64, std::min<uint64_t>((2ull << 20) >> 10, (uint64_t)atoi(pp))) << 10) != (2ull << 20)
                         ? "STBL_PF_PIECE"
                     : pd && pd[0] && atoi(pd) > 0 ? "STBL_PF_DEFER"
                                                   : nullptr;
    if (!by) setenv("STBL_ENT", dir, 1);
    else fprintf(stderr, "stbl: STBL_ENT: off (%s=%s is set and %s does not run with it; =1 or a directory with it stops with that error)\n", by, getenv(by), dir);
}

void glm_res_io_switch_auto() {
    const char *ph = getenv("STBL_EVICT_PHASE");
    if (!ph || !ph[0]) setenv("STBL_EVICT_PHASE", "1", 1);
    const char *gb = getenv("STBL_GDEC_BIAS");  // core/gdec_store.cu gdec_open: <= 0, a demand piece goes to the GPU whenever it can take it
    if (!gb || !gb[0]) {
        setenv("STBL_GDEC_BIAS", "0", 1);
        fprintf(stderr, "stbl: STBL_GDEC_BIAS: 0 (GLM-5.3-Flash's recipe default, not set; a value set is used as is)\n");
    }
    const char *xb = getenv("STBL_PF_XBATCH");  // kc10_xbatch.cu read it when the library loaded: told as well
    if (!xb || !xb[0]) {
        setenv("STBL_PF_XBATCH", "1", 1);
        stbl_pf_xbatch_mode(1);
        fprintf(stderr, "stbl: STBL_PF_XBATCH: 1 (GLM-5.3-Flash's recipe default, not set; a value set is used as is)\n");
    }
    const char *sx = getenv("STBL_PF_STRIDED");  // prefill_strided.cu read it when the library loaded: told as well
    if (!sx || !sx[0]) {
        setenv("STBL_PF_STRIDED", "2", 1);
        stbl_pf_strided_mode(2);
        fprintf(stderr, "stbl: STBL_PF_STRIDED: 2 (GLM-5.3-Flash's recipe default, not set; a value set is used as is)\n");
    }
    const char *f8 = getenv("STBL_PF_FP8GEMM");  // pf_fp8gemm.cu reads it at its first call, in the prefill
    if (!f8 || !f8[0]) {
        setenv("STBL_PF_FP8GEMM", "1", 1);
        fprintf(stderr, "stbl: STBL_PF_FP8GEMM: 1 (GLM-5.3-Flash's recipe default, not set; a value set is used as is)\n");
    }
    const char *hr = getenv("STBL_HEAD_ROWS");
    if (hr && hr[0]) return;
    // A switch set that head_rows_open refuses gives way (each test as where it is refused): no screened output head (m->head_screen:
    // STBL_HEAD_SCREEN, else a draft head, STBL_DSPARK set and not 0, with its FP8 / MXFP6 copy, STBL_DS_HEAD8 not 0), or a draft head
    // that reads the BF16 head (STBL_DS_HEAD8=0).
    const char *hs = getenv("STBL_HEAD_SCREEN"), *dsp = getenv("STBL_DSPARK"), *h8 = getenv("STBL_DS_HEAD8");
    const bool draft = dsp && dsp[0] && strcmp(dsp, "0"), head8 = !h8 || !h8[0] || atoi(h8);
    const char *by = hs && hs[0] && !atoi(hs) ? "STBL_HEAD_SCREEN" : draft && !head8 ? "STBL_DS_HEAD8" : nullptr;
    if (by) fprintf(stderr, "stbl: STBL_HEAD_ROWS: off (%s=%s is set and the head's rows from the drive do not run with it; =1 with it stops with that error)\n", by, getenv(by));
    else if (hs && hs[0] ? atoi(hs) != 0 : draft && head8) setenv("STBL_HEAD_ROWS", "1", 1);
}

int glm_res_io_find(GlmResIo *r, const StDir *f, const char *name, int rows, int k, GlmResMat *out, char *err, int n) {
    const std::string tn = std::string(name) + ".weight";
    const StTensor *t = f->tensor(tn);
    const char *shard = t ? f->paths[t->shard].c_str() : tn.c_str();
    if (const char *sl = strrchr(shard, '/')) shard = sl + 1;
    const bool have = t != nullptr, bf16_2d = t && t->type == DT_BF16 && t->dims.size() == 2 && (int)t->dims[1] == rows && (int)t->dims[0] == k;
    const uint64_t off = t ? t->offset : 0;
    auto it = r->mats.find(tn);
    if (it == r->mats.end()) {  // left BF16 by the converter's scope: only if the manifest says so, for this very tensor
        auto sk = r->skips.find(tn);
        if (sk == r->skips.end()) return glm_res_bad(r, err, n, tn + ": not in res.manifest"), -1;
        GlmResIo::Mat &x = sk->second;
        if (!have || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.used)
            return glm_res_bad(r, err, n, tn + ": not the manifest's skipped tensor, shard, offset or shape"), -1;
        x.used = true;
        return 0;
    }
    GlmResIo::Mat &x = it->second;
    if (!have || !bf16_2d || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.bytes != wv12::block_bytes(rows, k, x.esc) ||
        x.used)
        return glm_res_bad(r, err, n, tn + ": not the manifest's tensor, shard, offset or shape"), -1;
    out->idx = (int)r->by_idx.size(), out->rows = rows, out->k = k, out->bytes = x.bytes, out->esc = x.esc;
    r->by_idx.push_back(it);
    return 1;
}

const void *glm_res_io_read(GlmResIo *r, const GlmResMat *m, char *err, int n) {
    const std::string &name = r->by_idx.at(m->idx)->first;
    GlmResIo::Mat &x = r->by_idx[m->idx]->second;
    r->blk.resize(x.bytes);
    if (pread(r->fd, r->blk.data(), x.bytes, (off_t)x.at) != (ssize_t)x.bytes) return glm_res_bad(r, err, n, name + ": cannot read its block"), nullptr;
    posix_fadvise(r->fd, (off_t)x.at, (off_t)x.bytes, POSIX_FADV_DONTNEED);
    if (!wv12::records_ok(r->blk.data(), x.rows, x.k, x.esc))
        return glm_res_bad(r, err, n, name + ": its row records do not fit its " + std::to_string(x.esc) + " escapes"), nullptr;
    if (stblcrc::crc32c(0, r->blk.data(), x.bytes) != x.crc) return glm_res_bad(r, err, n, name + ": its block is not the manifest's CRC32C"), nullptr;
    x.used = true, r->raw += (uint64_t)x.rows * x.k * 2, r->packed += x.bytes;
    return r->blk.data();
}

static int glm_res_all_used(GlmResIo *r, char *err, int n) {
    r->names.clear();
    for (const auto &kv : r->mats) {
        if (!kv.second.used) return glm_res_bad(r, err, n, kv.first + ": in res.manifest but not a matrix the load takes in this form");
        r->names.push_back(kv.first);
    }
    for (const auto &kv : r->skips)
        if (!kv.second.used) return glm_res_bad(r, err, n, kv.first + ": skipped in res.manifest but not a matrix the load takes");
    std::vector<uint8_t>().swap(r->blk);
    return 1;
}

static int glm_res_samples(GlmResIo *r) {
    int n = 4;
    if (const char *sv = getenv("STBL_F12_RES_SAMPLE"); sv && sv[0]) n = std::max(0, atoi(sv));
    r->picks_n = n;
    return n;
}

static const char *glm_res_pick(GlmResIo *r) { return r->names[r->rng() % r->names.size()].c_str(); }

static int glm_res_compare(GlmResIo *r, const char *tensor, const void *official, int fd, uint64_t off, uint64_t nbytes, char *err, int n) {
    const std::string tn = tensor;
    const GlmResIo::Mat &x = r->mats.at(tn);
    std::vector<uint8_t> blk(x.bytes);
    std::vector<uint16_t> dec((size_t)x.rows * x.k);
    const bool ok = pread(r->fd, blk.data(), x.bytes, (off_t)x.at) == (ssize_t)x.bytes &&
                    wv12::decode_block(blk.data(), x.rows, x.k, x.esc, dec.data()) &&
                    !memcmp(dec.data(), official, dec.size() * 2);
    // the official bytes out of the process and the page cache again (the load read the others not at all)
    const uintptr_t a0 = (uintptr_t)official & ~(uintptr_t)4095;
    madvise((void *)a0, (uintptr_t)official + nbytes - a0, MADV_DONTNEED);
    posix_fadvise(fd, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
    if (!ok) return glm_res_bad(r, err, n, tn + ": decoded, not the checkpoint's bytes (or cannot be read)");
    r->picks += (r->picks.empty() ? "" : ", ") + tn;
    return 1;
}

static void glm_res_summary(GlmResIo *r) {
    const int n = r->picks_n;
    fprintf(stderr, "stbl: STBL_F12_RES: %s (format %u, converter %s): %zu matrices resident in their wv12 form, %.2f GB for %.2f GB of "
            "BF16 (%.4f), %zu left BF16 (scope%s); sample check %d matrices decoded identical to the checkpoint%s%s%s\n", r->dir.c_str(), wv12::kVersion, r->tag.c_str(),
            r->names.size(), 1e-9 * r->packed, 1e-9 * r->raw, r->raw ? (double)r->packed / r->raw : 0.0, r->skips.size(),
            r->scope.empty() ? " all" : r->scope.c_str(), n, n ? " (" : "", r->picks.c_str(), n ? ")" : "");
}

// The cover check: for each checkpoint shard the matrices come from, its smallest matrix decoded and compared with the
// checkpoint's bytes now (a checkpoint whose contents changed with its shards' names, sizes and headers: core/derived_store.cu).
// keep(name): the matrices this close checks.
template <class Keep>
static int glm_res_cover(GlmResIo *r, const StDir *f, Keep &&keep, char *err, int n) {
    std::map<std::string, std::string> pick;  // shard -> its smallest matrix
    for (const auto &kv : r->mats) {
        if (!keep(kv.first)) continue;
        auto it = pick.find(kv.second.shard);
        const uint64_t v = (uint64_t)kv.second.rows * kv.second.k;
        if (it == pick.end() || v < (uint64_t)r->mats.at(it->second).rows * r->mats.at(it->second).k) pick[kv.second.shard] = kv.first;
    }
    const std::string picks = r->picks;
    for (const auto &kv : pick) {
        const StTensor &t = *f->tensor(kv.second);
        if (!glm_res_compare(r, kv.second.c_str(), f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) {
            std::string ckpt = f->paths[t.shard];
            ckpt = ckpt.substr(0, ckpt.rfind('/'));
            return glm_res_bad(r, err, n, kv.second + " (from " + kv.first + "): the checkpoint's bytes are not those the copy was made from: the checkpoint "
                                  "changed since the copy was made; move " + r->dir + " aside and run stblarge convert " + ckpt + ", which makes it again");
        }
    }
    r->picks = picks;
    return 1;
}

int glm_res_io_close(GlmResIo *r, const StDir *f, char *err, int n) {
    if (!glm_res_all_used(r, err, n)) return 0;
    for (int i = 0, k = glm_res_samples(r); i < k; i++) {
        const char *tn = glm_res_pick(r);
        const StTensor &t = *f->tensor(tn);
        if (!glm_res_compare(r, tn, f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) return 0;
    }
    if (!glm_res_cover(r, f, [](const std::string &) { return true; }, err, n)) return 0;
    glm_res_summary(r);
    return 1;
}

void glm_res_io_cuda_error(const char *call, const char *why) { throw std::runtime_error(std::string(call) + ": " + why); }

void glm_res_io_error(const char *why) { throw std::runtime_error(std::string("STBL_F12_RES: ") + why); }

void glm_res_io_free(GlmResIo *r) {
    if (!r) return;
    if (r->fd >= 0) {
        posix_fadvise(r->fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(r->fd);
    }
    delete r;
}
