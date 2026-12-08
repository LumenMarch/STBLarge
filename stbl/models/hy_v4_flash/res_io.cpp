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
#include "models/hy_v4_flash/res_io.h"
#include "safetensors.h"

struct HyResIo {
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
    std::vector<std::map<std::string, Mat>::iterator> by_idx;  // HyResMat::idx
    std::string scope;
    bool total = false;
    uint64_t t_n = 0, t_raw = 0, t_packed = 0;  // the total line
    int fd = -1;
    uint64_t raw = 0, packed = 0;
    std::vector<uint8_t> blk;  // the block hy_res_io_read gives
    std::vector<std::string> names;
    std::mt19937_64 rng{std::random_device{}()};
    int picks_n = 0;
    std::string picks;
};

static int bad(const HyResIo *r, char *err, int n, const std::string &why) {
    snprintf(err, n, "STBL_F12_RES: %s: %s", r->dir.c_str(), why.c_str());
    return 0;
}

static int res_line(HyResIo *r, const char *line, char *err, int n) {
    std::istringstream ls(line);
    std::string key, t, crc;
    ls >> key;
    if (key == "total") {
        if (r->total || !(ls >> r->t_n >> r->t_raw >> r->t_packed)) return bad(r, err, n, std::string("res.manifest: ") + line);
        r->total = true;
        return 1;
    }
    if (key == "scope") {
        std::getline(ls, r->scope);
        return 1;
    }
    if (key == "skip") {
        HyResIo::Mat x;
        if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k)) return bad(r, err, n, std::string("res.manifest: ") + line);
        if (r->mats.count(t) || !r->skips.emplace(t, x).second) return bad(r, err, n, "res.manifest names " + t + " twice");
        return 1;
    }
    if (key != "mat") return 1;
    HyResIo::Mat x;
    char *e = nullptr;
    if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k >> x.at >> x.bytes >> x.esc >> crc) || crc.size() != 8 ||
        (x.crc = (uint32_t)strtoul(crc.c_str(), &e, 16), *e))
        return bad(r, err, n, std::string("res.manifest: ") + line);
    if (r->skips.count(t) || !r->mats.emplace(t, x).second) return bad(r, err, n, "res.manifest names " + t + " twice");
    return 1;
}

static int res_ready(HyResIo *r, char *err, int n) {
    if (r->mats.empty()) return bad(r, err, n, "res.manifest names no matrix");
    // the blocks 4 KiB aligned, none overlapping another; the total line their count, BF16 bytes and packed bytes
    std::vector<std::pair<uint64_t, uint64_t>> span;
    uint64_t raw = 0, packed = 0;
    for (const auto &kv : r->mats) {
        const HyResIo::Mat &x = kv.second;
        if (x.at % wv12::kAlign || x.bytes % wv12::kAlign) return bad(r, err, n, kv.first + ": its block is not 4 KiB aligned");
        span.emplace_back(x.at, x.bytes);
        raw += (uint64_t)x.rows * x.k * 2, packed += x.bytes;
    }
    std::sort(span.begin(), span.end());
    for (size_t i = 1; i < span.size(); i++)
        if (span[i].first < span[i - 1].first + span[i - 1].second)
            return bad(r, err, n, "res.manifest: two blocks overlap at " + std::to_string(span[i].first));
    if (!r->total || r->t_n != r->mats.size() || r->t_raw != raw || r->t_packed != packed)
        return bad(r, err, n, "res.manifest's total line is not its " + std::to_string(r->mats.size()) + " matrices, " + std::to_string(raw) +
                                  " and " + std::to_string(packed) + " bytes");
    r->fd = ::open((r->dir + "/res.bin").c_str(), O_RDONLY);
    if (r->fd < 0) return bad(r, err, n, "no res.bin");
    uint64_t end = 0;
    for (const auto &kv : r->mats) end = std::max(end, kv.second.at + kv.second.bytes);
    struct stat st;
    if (fstat(r->fd, &st) || (uint64_t)st.st_size != end) return bad(r, err, n, "res.bin is not " + std::to_string(end) + " bytes");
    return 1;
}

HyResIo *hy_res_io_open(const char *sw, const StDir *f, int scout_q4, const stbl_model *m, HyResIdentity identity, char *err, int n) {
    const std::string &p0 = f->paths.at(0);
    const std::string ckpt = p0.substr(0, p0.rfind('/'));
    std::unique_ptr<HyResIo, void (*)(HyResIo *)> r(new HyResIo, hy_res_io_free);  // res.bin closed too on a refusal
    r->dir = strcmp(sw, "1") ? std::string(sw) : ckpt + ".f12res";
    if (scout_q4) return bad(r.get(), err, n, "STBL_HY_SCOUT_Q4 makes its MXFP4 copies from the BF16 matrices: not with STBL_F12_RES"), nullptr;
    try {
        for (const std::string &line : identity(m, ckpt, r->dir, &r->tag))
            if (!res_line(r.get(), line.c_str(), err, n)) return nullptr;
    } catch (const std::exception &e) {  // the identity's refusal, as it words it
        snprintf(err, n, "%s", e.what());
        return nullptr;
    }
    if (!res_ready(r.get(), err, n)) return nullptr;
    return r.release();
}

const char *hy_res_io_auto(const StDir *f) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f12res";
    if (access((dir + "/res.manifest").c_str(), F_OK) != 0) {
        fprintf(stderr, "stbl: STBL_F12_RES: off (no %s/res.manifest; =1 or a directory requires one)\n", dir.c_str());
        return nullptr;
    }
    // STBL_HY_SCOUT_Q4 set (hy_config's parse; hy_res_io_open refuses it): gives way.
    const char *e = getenv("STBL_HY_SCOUT_Q4");
    if (e && e[0] && (atoi(e) & 3)) {
        fprintf(stderr, "stbl: STBL_F12_RES: off (STBL_HY_SCOUT_Q4=%s is set and %s does not run with it; =1 or a directory with it stops with that error)\n", e, dir.c_str());
        return nullptr;
    }
    return "1";
}

void hy_res_io_f12_auto(const StDir *f) {
    const char *v = getenv("STBL_F12");
    if (v && v[0]) return;
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f12";
    if (access((dir + "/f12.manifest").c_str(), F_OK) != 0) {
        fprintf(stderr, "stbl: STBL_F12: off (no %s/f12.manifest; =1 or a directory requires one)\n", dir.c_str());
        return;
    }
    // STBL_ENT set (dvs::on; one derived expert store a load): gives way. STBL_NURSERY is not refused here: it never opens on this
    // model (nursery_open needs scales read with the codes, sdiv > 0; these experts have none), so m->f12 && m->nur_n never holds.
    const char *x = getenv("STBL_ENT");
    if (x && x[0] && strcmp(x, "0")) fprintf(stderr, "stbl: STBL_F12: off (STBL_ENT=%s is set and %s does not run with it; =1 or a directory with it stops with that error)\n", x, dir.c_str());
    else setenv("STBL_F12", dir.c_str(), 1);
}

int hy_res_io_find(HyResIo *r, const StDir *f, const char *name, int rows, int k, HyResMat *out, char *err, int n) {
    const std::string tn = std::string(name) + ".weight";
    const StTensor *t = f->tensor(tn);
    const char *shard = t ? f->paths[t->shard].c_str() : tn.c_str();
    if (const char *sl = strrchr(shard, '/')) shard = sl + 1;
    const bool have = t != nullptr, bf16_2d = t && t->type == DT_BF16 && t->dims.size() == 2 && (int)t->dims[1] == rows && (int)t->dims[0] == k;
    const uint64_t off = t ? t->offset : 0;
    auto it = r->mats.find(tn);
    if (it == r->mats.end()) {  // left BF16 by the converter's scope: only if the manifest says so, for this very tensor
        auto sk = r->skips.find(tn);
        if (sk == r->skips.end()) return bad(r, err, n, tn + ": not in res.manifest"), -1;
        HyResIo::Mat &x = sk->second;
        if (!have || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.used)
            return bad(r, err, n, tn + ": not the manifest's skipped tensor, shard, offset or shape"), -1;
        x.used = true;
        return 0;
    }
    HyResIo::Mat &x = it->second;
    if (!have || !bf16_2d || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.bytes != wv12::block_bytes(rows, k, x.esc) ||
        x.used)
        return bad(r, err, n, tn + ": not the manifest's tensor, shard, offset or shape"), -1;
    out->idx = (int)r->by_idx.size(), out->rows = rows, out->k = k, out->bytes = x.bytes, out->esc = x.esc;
    r->by_idx.push_back(it);
    return 1;
}

const void *hy_res_io_read(HyResIo *r, const HyResMat *m, char *err, int n) {
    const std::string &name = r->by_idx.at(m->idx)->first;
    HyResIo::Mat &x = r->by_idx[m->idx]->second;
    r->blk.resize(x.bytes);
    if (pread(r->fd, r->blk.data(), x.bytes, (off_t)x.at) != (ssize_t)x.bytes) return bad(r, err, n, name + ": cannot read its block"), nullptr;
    posix_fadvise(r->fd, (off_t)x.at, (off_t)x.bytes, POSIX_FADV_DONTNEED);
    if (!wv12::records_ok(r->blk.data(), x.rows, x.k, x.esc))
        return bad(r, err, n, name + ": its row records do not fit its " + std::to_string(x.esc) + " escapes"), nullptr;
    if (stblcrc::crc32c(0, r->blk.data(), x.bytes) != x.crc) return bad(r, err, n, name + ": its block is not the manifest's CRC32C"), nullptr;
    x.used = true, r->raw += (uint64_t)x.rows * x.k * 2, r->packed += x.bytes;
    return r->blk.data();
}

static int res_all_used(HyResIo *r, char *err, int n) {
    r->names.clear();
    for (const auto &kv : r->mats) {
        if (!kv.second.used) return bad(r, err, n, kv.first + ": in res.manifest but not a matrix the load takes in this form");
        r->names.push_back(kv.first);
    }
    for (const auto &kv : r->skips)
        if (!kv.second.used) return bad(r, err, n, kv.first + ": skipped in res.manifest but not a matrix the load takes");
    std::vector<uint8_t>().swap(r->blk);
    return 1;
}

static int res_samples(HyResIo *r) {
    int n = 4;
    if (const char *sv = getenv("STBL_F12_RES_SAMPLE"); sv && sv[0]) n = std::max(0, atoi(sv));
    r->picks_n = n;
    return n;
}

static const char *res_pick(HyResIo *r) { return r->names[r->rng() % r->names.size()].c_str(); }

static int res_compare(HyResIo *r, const char *tensor, const void *official, int fd, uint64_t off, uint64_t nbytes, char *err, int n) {
    const std::string tn = tensor;
    const HyResIo::Mat &x = r->mats.at(tn);
    std::vector<uint8_t> blk(x.bytes);
    std::vector<uint16_t> dec((size_t)x.rows * x.k);
    const bool ok = pread(r->fd, blk.data(), x.bytes, (off_t)x.at) == (ssize_t)x.bytes &&
                    wv12::decode_block(blk.data(), x.rows, x.k, x.esc, dec.data()) &&
                    !memcmp(dec.data(), official, dec.size() * 2);
    // the official bytes out of the process and the page cache again (the load read the others not at all)
    const uintptr_t a0 = (uintptr_t)official & ~(uintptr_t)4095;
    madvise((void *)a0, (uintptr_t)official + nbytes - a0, MADV_DONTNEED);
    posix_fadvise(fd, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
    if (!ok) return bad(r, err, n, tn + ": decoded, not the checkpoint's bytes (or cannot be read)");
    r->picks += (r->picks.empty() ? "" : ", ") + tn;
    return 1;
}

static void res_summary(HyResIo *r) {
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
static int hy_res_cover(HyResIo *r, const StDir *f, Keep &&keep, char *err, int n) {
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
        if (!res_compare(r, kv.second.c_str(), f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) {
            std::string ckpt = f->paths[t.shard];
            ckpt = ckpt.substr(0, ckpt.rfind('/'));
            return bad(r, err, n, kv.second + " (from " + kv.first + "): the checkpoint's bytes are not those the copy was made from: the checkpoint "
                                  "changed since the copy was made; move " + r->dir + " aside and run stblarge convert " + ckpt + ", which makes it again");
        }
    }
    r->picks = picks;
    return 1;
}

int hy_res_io_close(HyResIo *r, const StDir *f, char *err, int n) {
    if (!res_all_used(r, err, n)) return 0;
    for (int i = 0, k = res_samples(r); i < k; i++) {
        const char *tn = res_pick(r);
        const StTensor &t = *f->tensor(tn);
        if (!res_compare(r, tn, f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) return 0;
    }
    if (!hy_res_cover(r, f, [](const std::string &) { return true; }, err, n)) return 0;
    res_summary(r);
    return 1;
}

void hy_res_io_cuda_error(const char *call, const char *why) { throw std::runtime_error(std::string(call) + ": " + why); }

void hy_res_io_free(HyResIo *r) {
    if (!r) return;
    if (r->fd >= 0) {
        posix_fadvise(r->fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(r->fd);
    }
    delete r;
}

// ---------------------------------------------------------------- the first batch of the rest (res2_copy.cu)
// Appended after everything above and calling none of its static functions, so that their code stays as it was.

int hy_res_io_has(const HyResIo *r, const char *name) {
    const std::string tn = std::string(name) + ".weight";
    return r && (r->mats.count(tn) || r->skips.count(tn));
}

int hy_res_io_part_n(const HyResIo *r, const char *prefix) {
    const size_t pn = strlen(prefix);
    int n = 0;
    for (const auto *m : {&r->mats, &r->skips})
        for (const auto &kv : *m) n += !kv.first.compare(0, pn, prefix);
    return n;
}

int hy_res_io_close_part(HyResIo *r, const StDir *f, const char *prefix, int in, char *err, int n) {
    const size_t pn = strlen(prefix);
    auto mine = [&](const std::string &t) { return !t.compare(0, pn, prefix) == (in != 0); };
    auto fail = [&](const std::string &why) {
        snprintf(err, n, "STBL_F12_RES: %s: %s", r->dir.c_str(), why.c_str());
        return 0;
    };
    std::vector<std::string> names;
    size_t left = 0, skipped = 0;
    for (const auto &kv : r->mats) {
        if (!mine(kv.first)) {
            left++;
            continue;
        }
        if (!kv.second.used) return fail(kv.first + ": in res.manifest but not a matrix the load takes in this form");
        names.push_back(kv.first);
    }
    for (const auto &kv : r->skips) {
        if (!mine(kv.first)) continue;
        if (!kv.second.used) return fail(kv.first + ": skipped in res.manifest but not a matrix the load takes");
        skipped++;
    }
    std::vector<uint8_t>().swap(r->blk);
    int picks = 4;
    if (const char *sv = getenv("STBL_F12_RES_SAMPLE"); sv && sv[0]) picks = std::max(0, atoi(sv));
    std::string got;
    for (int i = 0; i < picks && !names.empty(); i++) {  // a random matrix decoded and compared with the checkpoint's bytes
        const std::string &tn = names[r->rng() % names.size()];
        const HyResIo::Mat &x = r->mats.at(tn);
        const StTensor &t = *f->tensor(tn);
        const void *official = f->data(t);
        std::vector<uint8_t> blk(x.bytes);
        std::vector<uint16_t> dec((size_t)x.rows * x.k);
        const bool ok = pread(r->fd, blk.data(), x.bytes, (off_t)x.at) == (ssize_t)x.bytes &&
                        wv12::decode_block(blk.data(), x.rows, x.k, x.esc, dec.data()) && !memcmp(dec.data(), official, dec.size() * 2);
        const uintptr_t a0 = (uintptr_t)official & ~(uintptr_t)4095;
        madvise((void *)a0, (uintptr_t)official + t.nbytes - a0, MADV_DONTNEED);
        posix_fadvise(f->fd[t.shard], (off_t)t.offset, (off_t)t.nbytes, POSIX_FADV_DONTNEED);
        if (!ok) return fail(tn + ": decoded, not the checkpoint's bytes (or cannot be read)");
        got += (got.empty() ? "" : ", ") + tn;
    }
    if (!hy_res_cover(r, f, mine, err, n)) return 0;
    if (in)
        fprintf(stderr, "stbl: STBL_F12_RES: %s: draft head: %zu matrices resident in their wv12 form, %.2f GB for %.2f GB of BF16 (%.4f), %zu left BF16; "
                "sample check %d matrices decoded identical to the checkpoint%s%s%s\n", r->dir.c_str(), names.size(), 1e-9 * r->packed, 1e-9 * r->raw,
                r->raw ? (double)r->packed / r->raw : 0.0, skipped, names.empty() ? 0 : picks, got.empty() ? "" : " (", got.c_str(), got.empty() ? "" : ")");
    else
        fprintf(stderr, "stbl: STBL_F12_RES: %s (format %u, converter %s): %zu matrices resident in their wv12 form, %.2f GB for %.2f GB of BF16 (%.4f), "
                "%zu left BF16 (scope%s); sample check %d matrices decoded identical to the checkpoint%s%s%s; %zu of the draft head's for it\n",
                r->dir.c_str(), wv12::kVersion, r->tag.c_str(), names.size(), 1e-9 * r->packed, 1e-9 * r->raw, r->raw ? (double)r->packed / r->raw : 0.0,
                skipped, r->scope.empty() ? " all" : r->scope.c_str(), names.empty() ? 0 : picks, got.empty() ? "" : " (", got.c_str(),
                got.empty() ? "" : ")", left);
    return 1;
}
