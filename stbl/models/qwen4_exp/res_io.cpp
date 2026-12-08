// Qwen3.8-Flash-Next's STBL_F12_RES reading and checks (res_io.h): GLM-5.3-Flash's models/glm5_next/res_io.cpp renamed, its STBL_ENT
// and switch defaults left out. Host code only, built into libstbl.so by the same nvcc command and flags (stbl/Makefile's QW_LAST). The directory (stbl/f12resconv.cpp): res.bin, the wv12 blocks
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
#include "core/f11_format.h"
#include "core/wv12_format.h"
#include "models/qwen4_exp/res_io.h"
#include "safetensors.h"

struct QwResIo {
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
    std::vector<std::map<std::string, Mat>::iterator> by_idx;  // QwResMat::idx
    std::string scope;
    bool total = false;
    uint64_t t_n = 0, t_raw = 0, t_packed = 0;  // the total line
    int fd = -1;
    uint64_t raw = 0, packed = 0;
    std::vector<uint8_t> blk;  // the block qw_res_io_read gives
    std::vector<std::string> names;
    std::mt19937_64 rng{std::random_device{}()};
    int picks_n = 0;
    std::string picks;
    bool f11 = false;  // STBL_F11_RES: the F11 blocks (core/f11_format.h) in place of wv12
    uint64_t max_vals = 0;  // the most values of a block read
    std::map<std::string, Mat> passed;  // manifest matrices the load took in their BF16 form (qw_res_io_pass), out of mats
};

static const char *qw_res_sw(const QwResIo *r) { return r->f11 ? "STBL_F11_RES" : "STBL_F12_RES"; }
static uint64_t qw_res_block_bytes(const QwResIo *r, int rows, int k, uint64_t esc) {
    return r->f11 ? f11::block_bytes(rows, k, esc) : wv12::block_bytes(rows, k, esc);
}

static int qw_res_bad(const QwResIo *r, char *err, int n, const std::string &why) {
    snprintf(err, n, "%s: %s: %s", qw_res_sw(r), r->dir.c_str(), why.c_str());
    return 0;
}

static int qw_res_line(QwResIo *r, const char *line, char *err, int n) {
    std::istringstream ls(line);
    std::string key, t, crc;
    ls >> key;
    if (key == "total") {
        if (r->total || !(ls >> r->t_n >> r->t_raw >> r->t_packed)) return qw_res_bad(r, err, n, std::string("res.manifest: ") + line);
        r->total = true;
        return 1;
    }
    if (key == "scope") {
        std::getline(ls, r->scope);
        return 1;
    }
    if (key == "skip") {
        QwResIo::Mat x;
        if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k)) return qw_res_bad(r, err, n, std::string("res.manifest: ") + line);
        if (r->mats.count(t) || !r->skips.emplace(t, x).second) return qw_res_bad(r, err, n, "res.manifest names " + t + " twice");
        return 1;
    }
    if (key != "mat") return 1;
    QwResIo::Mat x;
    char *e = nullptr;
    if (!(ls >> t >> x.shard >> x.off >> x.rows >> x.k >> x.at >> x.bytes >> x.esc >> crc) || crc.size() != 8 ||
        (x.crc = (uint32_t)strtoul(crc.c_str(), &e, 16), *e))
        return qw_res_bad(r, err, n, std::string("res.manifest: ") + line);
    if (r->skips.count(t) || !r->mats.emplace(t, x).second) return qw_res_bad(r, err, n, "res.manifest names " + t + " twice");
    return 1;
}

static int qw_res_ready(QwResIo *r, char *err, int n) {
    if (r->mats.empty()) return qw_res_bad(r, err, n, "res.manifest names no matrix");
    // the blocks 4 KiB aligned, none overlapping another; the total line their count, BF16 bytes and packed bytes
    std::vector<std::pair<uint64_t, uint64_t>> span;
    uint64_t raw = 0, packed = 0;
    for (const auto &kv : r->mats) {
        const QwResIo::Mat &x = kv.second;
        if (x.at % wv12::kAlign || x.bytes % wv12::kAlign) return qw_res_bad(r, err, n, kv.first + ": its block is not 4 KiB aligned");
        span.emplace_back(x.at, x.bytes);
        raw += (uint64_t)x.rows * x.k * 2, packed += x.bytes;
    }
    std::sort(span.begin(), span.end());
    for (size_t i = 1; i < span.size(); i++)
        if (span[i].first < span[i - 1].first + span[i - 1].second)
            return qw_res_bad(r, err, n, "res.manifest: two blocks overlap at " + std::to_string(span[i].first));
    if (!r->total || r->t_n != r->mats.size() || r->t_raw != raw || r->t_packed != packed)
        return qw_res_bad(r, err, n, "res.manifest's total line is not its " + std::to_string(r->mats.size()) + " matrices, " + std::to_string(raw) +
                                  " and " + std::to_string(packed) + " bytes");
    r->fd = ::open((r->dir + "/res.bin").c_str(), O_RDONLY);
    if (r->fd < 0) return qw_res_bad(r, err, n, "no res.bin");
    uint64_t end = 0;
    for (const auto &kv : r->mats) end = std::max(end, kv.second.at + kv.second.bytes);
    struct stat st;
    if (fstat(r->fd, &st) || (uint64_t)st.st_size != end) return qw_res_bad(r, err, n, "res.bin is not " + std::to_string(end) + " bytes");
    return 1;
}

QwResIo *qw_res_io_open(const char *sw, const StDir *f, const stbl_model *m, QwResIdentity identity, char *err, int n, int f11) {
    const std::string &p0 = f->paths.at(0);
    const std::string ckpt = p0.substr(0, p0.rfind('/'));
    std::unique_ptr<QwResIo, void (*)(QwResIo *)> r(new QwResIo, qw_res_io_free);  // res.bin closed too on a refusal
    r->f11 = f11 != 0;
    r->dir = strcmp(sw, "1") ? std::string(sw) : ckpt + (f11 ? ".f11res" : ".f12res");
    try {
        for (const std::string &line : identity(m, ckpt, r->dir, &r->tag))
            if (!qw_res_line(r.get(), line.c_str(), err, n)) return nullptr;
    } catch (const std::exception &e) {  // the identity's refusal, as it words it
        snprintf(err, n, "%s", e.what());
        return nullptr;
    }
    if (!qw_res_ready(r.get(), err, n)) return nullptr;
    return r.release();
}

const char *qw_res_io_auto(const StDir *f) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f12res";
    if (access((dir + "/res.manifest").c_str(), F_OK) == 0) return "1";
    fprintf(stderr, "stbl: STBL_F12_RES: off (no %s/res.manifest; =1 or a directory requires one)\n", dir.c_str());
    return nullptr;
}

int qw_res_io_f12_auto(const StDir *f, char *out, int n) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f12";
    if (access((dir + "/f12.manifest").c_str(), F_OK) != 0) {
        fprintf(stderr, "stbl: STBL_F12: off (no %s/f12.manifest; =1 or a directory requires one)\n", dir.c_str());
        return 0;
    }
    const char *x = getenv("STBL_ENT");  // one derived expert store a load (core/derived_store.cu): STBL_ENT set, this one gives way
    if (x && x[0] && strcmp(x, "0")) {
        fprintf(stderr, "stbl: STBL_F12: off (STBL_ENT=%s is set and %s does not run with it; =1 or a directory with it stops with that error)\n", x, dir.c_str());
        return 0;
    }
    if ((int)dir.size() >= n) {
        fprintf(stderr, "stbl: STBL_F12: off (the path %s is too long)\n", dir.c_str());
        return 0;
    }
    snprintf(out, n, "%s", dir.c_str());
    return 1;
}

int qw_res_io_f11x_auto(const StDir *f, char *out, int n) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f11";
    if (access((dir + "/f11.manifest").c_str(), F_OK) != 0) return 0;  // not there: STBL_F12's default and its lines as without it
    const char *x = getenv("STBL_ENT");  // one derived expert store a load (core/derived_store.cu): STBL_ENT set, this one gives way
    if (x && x[0] && strcmp(x, "0")) {
        fprintf(stderr, "stbl: STBL_F11: off (STBL_ENT=%s is set and %s does not run with it; =1 or a directory with it stops with that error)\n", x, dir.c_str());
        return 0;
    }
    if ((int)dir.size() >= n) {
        fprintf(stderr, "stbl: STBL_F11: off (the path %s is too long)\n", dir.c_str());
        return 0;
    }
    fprintf(stderr, "stbl: STBL_F11: the BF16 checkpoint's default, not set (%s/f11.manifest is there; =0 off)\n", dir.c_str());
    snprintf(out, n, "%s", dir.c_str());
    return 1;
}

int qw_res_io_find(QwResIo *r, const StDir *f, const char *name, int rows, int k, QwResMat *out, char *err, int n) {
    const std::string tn = std::string(name) + ".weight";
    const StTensor *t = f->tensor(tn);
    const char *shard = t ? f->paths[t->shard].c_str() : tn.c_str();
    if (const char *sl = strrchr(shard, '/')) shard = sl + 1;
    const bool have = t != nullptr, bf16_2d = t && t->type == DT_BF16 && t->dims.size() == 2 && (int)t->dims[1] == rows && (int)t->dims[0] == k;
    const uint64_t off = t ? t->offset : 0;
    auto it = r->mats.find(tn);
    if (it == r->mats.end()) {  // left BF16 by the converter's scope: only if the manifest says so, for this very tensor
        auto sk = r->skips.find(tn);
        if (sk == r->skips.end()) return qw_res_bad(r, err, n, tn + ": not in res.manifest"), -1;
        QwResIo::Mat &x = sk->second;
        if (!have || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.used)
            return qw_res_bad(r, err, n, tn + ": not the manifest's skipped tensor, shard, offset or shape"), -1;
        x.used = true;
        return 0;
    }
    QwResIo::Mat &x = it->second;
    if (!have || !bf16_2d || x.rows != rows || x.k != k || off != x.off || x.shard != shard || x.bytes != qw_res_block_bytes(r, rows, k, x.esc) ||
        x.used)
        return qw_res_bad(r, err, n, tn + ": not the manifest's tensor, shard, offset or shape"), -1;
    out->idx = (int)r->by_idx.size(), out->rows = rows, out->k = k, out->bytes = x.bytes, out->esc = x.esc;
    r->by_idx.push_back(it);
    return 1;
}

const void *qw_res_io_read(QwResIo *r, const QwResMat *m, char *err, int n) {
    const std::string &name = r->by_idx.at(m->idx)->first;
    QwResIo::Mat &x = r->by_idx[m->idx]->second;
    r->blk.resize(x.bytes);
    if (pread(r->fd, r->blk.data(), x.bytes, (off_t)x.at) != (ssize_t)x.bytes) return qw_res_bad(r, err, n, name + ": cannot read its block"), nullptr;
    posix_fadvise(r->fd, (off_t)x.at, (off_t)x.bytes, POSIX_FADV_DONTNEED);
    if (!(r->f11 ? f11::records_ok(r->blk.data(), x.rows, x.k, x.esc) : wv12::records_ok(r->blk.data(), x.rows, x.k, x.esc)))
        return qw_res_bad(r, err, n, name + ": its row records do not fit its " + std::to_string(x.esc) + " escapes"), nullptr;
    if (stblcrc::crc32c(0, r->blk.data(), x.bytes) != x.crc) return qw_res_bad(r, err, n, name + ": its block is not the manifest's CRC32C"), nullptr;
    x.used = true, r->raw += (uint64_t)x.rows * x.k * 2, r->packed += x.bytes;
    r->max_vals = std::max(r->max_vals, (uint64_t)x.rows * x.k);
    return r->blk.data();
}

static int qw_res_all_used(QwResIo *r, char *err, int n) {
    r->names.clear();
    for (const auto &kv : r->mats) {
        if (!kv.second.used) return qw_res_bad(r, err, n, kv.first + ": in res.manifest but not a matrix the load takes in this form");
        r->names.push_back(kv.first);
    }
    for (const auto &kv : r->skips)
        if (!kv.second.used) return qw_res_bad(r, err, n, kv.first + ": skipped in res.manifest but not a matrix the load takes");
    std::vector<uint8_t>().swap(r->blk);
    return 1;
}

static int qw_res_samples(QwResIo *r) {
    int n = 4;
    if (const char *sv = getenv("STBL_F12_RES_SAMPLE"); sv && sv[0]) n = std::max(0, atoi(sv));
    r->picks_n = n;
    return n;
}

static const char *qw_res_pick(QwResIo *r) { return r->names[r->rng() % r->names.size()].c_str(); }

static int qw_res_compare(QwResIo *r, const char *tensor, const void *official, int fd, uint64_t off, uint64_t nbytes, char *err, int n) {
    const std::string tn = tensor;
    const QwResIo::Mat &x = r->mats.at(tn);
    std::vector<uint8_t> blk(x.bytes);
    std::vector<uint16_t> dec((size_t)x.rows * x.k);
    const bool ok = pread(r->fd, blk.data(), x.bytes, (off_t)x.at) == (ssize_t)x.bytes &&
                    (r->f11 ? f11::decode_block(blk.data(), x.rows, x.k, x.esc, dec.data()) : wv12::decode_block(blk.data(), x.rows, x.k, x.esc, dec.data())) &&
                    !memcmp(dec.data(), official, dec.size() * 2);
    // the official bytes out of the process and the page cache again (the load read the others not at all)
    const uintptr_t a0 = (uintptr_t)official & ~(uintptr_t)4095;
    madvise((void *)a0, (uintptr_t)official + nbytes - a0, MADV_DONTNEED);
    posix_fadvise(fd, (off_t)off, (off_t)nbytes, POSIX_FADV_DONTNEED);
    if (!ok) return qw_res_bad(r, err, n, tn + ": decoded, not the checkpoint's bytes (or cannot be read)");
    r->picks += (r->picks.empty() ? "" : ", ") + tn;
    return 1;
}

static void qw_res_summary(QwResIo *r) {
    const int n = r->picks_n;
    fprintf(stderr, "stbl: %s: %s (format %u, converter %s): %zu matrices resident in their %s form, %.2f GB for %.2f GB of "
            "BF16 (%.4f), %zu left BF16 (scope%s); sample check %d matrices decoded identical to the checkpoint%s%s%s\n", qw_res_sw(r), r->dir.c_str(),
            r->f11 ? f11::kVersion : wv12::kVersion, r->tag.c_str(), r->names.size(), r->f11 ? "F11" : "wv12", 1e-9 * r->packed, 1e-9 * r->raw, r->raw ? (double)r->packed / r->raw : 0.0, r->skips.size(),
            r->scope.empty() ? " all" : r->scope.c_str(), n, n ? " (" : "", r->picks.c_str(), n ? ")" : "");
    if (!r->passed.empty()) {
        uint64_t raw = 0;
        for (const auto &kv : r->passed) raw += (uint64_t)kv.second.rows * kv.second.k * 2;
        fprintf(stderr, "stbl: %s: %zu more manifest matrices taken in their BF16 form by a switch (%.2f GB), their blocks not read\n",
                qw_res_sw(r), r->passed.size(), 1e-9 * raw);
    }
}

int qw_res_io_pass(QwResIo *r, const StDir *f, const char *name, int rows, int k, char *err, int n) {
    QwResMat x;
    const int got = qw_res_io_find(r, f, name, rows, k, &x, err, n);
    if (got <= 0) return got;  // -1: refused; 0: a skip line's (marked taken)
    auto it = r->by_idx.back();
    r->by_idx.pop_back();
    r->passed.insert(*it);
    r->mats.erase(it);
    return 1;
}

const char *qw_res_io_f11_auto(const StDir *f) {
    const std::string &p0 = f->paths.at(0);
    const std::string dir = p0.substr(0, p0.rfind('/')) + ".f11res";
    if (access((dir + "/res.manifest").c_str(), F_OK) == 0) {
        fprintf(stderr, "stbl: STBL_F11_RES: the BF16 checkpoint's default 1, not set (%s/res.manifest is there; =0 off)\n", dir.c_str());
        return "1";
    }
    fprintf(stderr, "stbl: STBL_F11_RES: off (no %s/res.manifest; =1 or a directory requires one)\n", dir.c_str());
    return nullptr;
}

// The cover check: for each checkpoint shard the matrices come from, its smallest matrix decoded and compared with the
// checkpoint's bytes now (a checkpoint whose contents changed with its shards' names, sizes and headers: core/derived_store.cu).
// keep(name): the matrices this close checks.
template <class Keep>
static int qw_res_cover(QwResIo *r, const StDir *f, Keep &&keep, char *err, int n) {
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
        if (!qw_res_compare(r, kv.second.c_str(), f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) {
            std::string ckpt = f->paths[t.shard];
            ckpt = ckpt.substr(0, ckpt.rfind('/'));
            return qw_res_bad(r, err, n, kv.second + " (from " + kv.first + "): the checkpoint's bytes are not those the copy was made from: the checkpoint "
                                  "changed since the copy was made; move " + r->dir + " aside and run stblarge convert " + ckpt + ", which makes it again");
        }
    }
    r->picks = picks;
    return 1;
}

int qw_res_io_close(QwResIo *r, const StDir *f, char *err, int n) {
    if (!qw_res_all_used(r, err, n)) return 0;
    for (int i = 0, k = qw_res_samples(r); i < k; i++) {
        const char *tn = qw_res_pick(r);
        const StTensor &t = *f->tensor(tn);
        if (!qw_res_compare(r, tn, f->data(t), f->fd[t.shard], t.offset, t.nbytes, err, n)) return 0;
    }
    if (!qw_res_cover(r, f, [](const std::string &) { return true; }, err, n)) return 0;
    qw_res_summary(r);
    return 1;
}

int qw_res_io_is_f11(const QwResIo *r) { return r && r->f11; }
uint64_t qw_res_io_max_vals(const QwResIo *r) { return r ? r->max_vals : 0; }

void qw_res_io_error(const char *why) { throw std::runtime_error(why); }

void qw_res_io_free(QwResIo *r) {
    if (!r) return;
    if (r->fd >= 0) {
        posix_fadvise(r->fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(r->fd);
    }
    delete r;
}
