// f12conv: the f12 converter (STBL_F12; core/f12_format.h). Reads a checkpoint's routed-expert BF16 tensors and writes their
// f12 form into a directory of its own (the checkpoint is only read): per MoE layer a file Lxx.f12 with expert e at
// e x expert_bytes, its blocks in the order of the PATTERNs ([gate_up][down] for Hy4-flash), and for the whole model the escape
// list exc.bin (u16), index.bin (per layer, expert and block: CRC32C of the block, CRC32C of the official bytes, escapes, first
// escape), stats.tsv (per matrix: escapes and the bytes with its share of the escape list) and, written last, f12.manifest
// (what the engine reads: the source shards' identities, the blocks of each layer). Each layer is written as Lxx.f12.part,
// read back from the drive (O_DIRECT where the file system has it), decoded and compared byte for byte with the official
// bytes, and only then renamed. A rerun resumes after the last layer in progress.tsv; it stops when it finds a layer's
// .part file or escape / index data past that point (a run that died mid-layer: left for a person to look at).
// The model-level gate: the f12 bytes with the escape list at most 0.90 of the BF16 bytes, the escape list at most 1% of
// them; otherwise no manifest (exit 4).
//   build: make f12conv (stbl/Makefile)
//   f12conv [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] CKPT OUT PATTERN...
// PATTERN: a 3-D BF16 tensor [experts][rows][k] per MoE layer, {L} for the layer number (model.json's expert_tensors).
// Exit: 0 done (or already done), 2 usage / input, 3 not enough free space, 4 gate not met, 5 a check failed or a rerun cannot resume.
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "core/f12_format.h"
#include "safetensors.h"

#ifndef O_DIRECT
#define O_DIRECT 0  // macOS (tests): buffered
#endif
#ifdef __APPLE__
#define fdatasync fsync
#endif

namespace {

[[noreturn]] void die(int code, const std::string &why) {
    fprintf(stderr, "f12conv: %s\n", why.c_str());
    exit(code);
}

int g_threads = 8;

// f(i, worker) for i in 0..n-1 over g_threads workers
void par(size_t n, const std::function<void(size_t, int)> &f) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    const int w = (int)std::min<size_t>(g_threads, std::max<size_t>(n, 1));
    for (int t = 0; t < w; t++)
        th.emplace_back([&, t] {
            for (size_t i; (i = next++) < n;) f(i, t);
        });
    for (auto &x : th) x.join();
}

struct Buf {  // 4 KiB aligned
    uint8_t *p = nullptr;
    size_t n = 0;
    void get(size_t want) {
        if (want <= n) return;
        free(p);
        if (posix_memalign((void **)&p, f12::kAlign, want)) die(5, "out of memory");
        n = want;
    }
    ~Buf() { free(p); }
};

constexpr uint64_t kChunk = 8ull << 20;

int open_direct(const std::string &path, int flags, mode_t mode = 0) {
    int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
    if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), flags, mode);  // a file system without O_DIRECT
    return fd;
}

// bytes [off, off + n) of fd into a 4 KiB aligned buffer (read in aligned chunks over the workers): returns where they start
const uint8_t *read_range(int fd, uint64_t off, uint64_t n, Buf &b) {
    const uint64_t a0 = off / f12::kAlign * f12::kAlign, a1 = (off + n + f12::kAlign - 1) / f12::kAlign * f12::kAlign;
    b.get(a1 - a0);
    std::atomic<bool> bad{false};
    par((a1 - a0 + kChunk - 1) / kChunk, [&](size_t i, int) {
        const uint64_t o = a0 + i * kChunk, len = std::min(kChunk, a1 - o), need = std::min(len, off + n - std::min(off + n, o));
        uint64_t got = 0;
        while (got < len) {
            const ssize_t r = pread(fd, b.p + (o - a0) + got, len - got, (off_t)(o + got));
            if (r <= 0) break;  // the file's end inside the last aligned chunk
            got += (uint64_t)r;
        }
        if (got < need) bad = true;
    });
    if (bad) die(5, "a read failed");
    return b.p + (off - a0);
}

void write_all(int fd, const uint8_t *p, uint64_t off, uint64_t n) {  // n and off multiples of 4 KiB
    std::atomic<bool> bad{false};
    par((n + kChunk - 1) / kChunk, [&](size_t i, int) {
        const uint64_t o = i * kChunk, len = std::min(kChunk, n - o);
        uint64_t put = 0;
        while (put < len) {
            const ssize_t r = pwrite(fd, p + o + put, len - put, (off_t)(off + o + put));
            if (r <= 0) {
                bad = true;
                return;
            }
            put += (uint64_t)r;
        }
    });
    if (bad) die(5, std::string("a write failed: ") + strerror(errno));
}

uint64_t file_size(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) ? ~0ull : (uint64_t)st.st_size;
}
bool exists(const std::string &p) { return file_size(p) != ~0ull; }

std::string hex8(uint32_t v) {
    char s[16];
    snprintf(s, sizeof s, "%08x", v);
    return s;
}

std::string base_name(const std::string &p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

struct Src {  // one block of every expert of a layer
    std::string tensor;
    int shard = 0;
    uint64_t off = 0, raw = 0;  // the tensor's data offset in its shard; an expert's BF16 bytes
    int rows = 0, k = 0;
    uint64_t at = 0, bytes = 0;  // the block in an expert's f12 bytes
};
struct Layer {
    int L = 0;
    std::vector<Src> src;
};

struct IndexEntry {
    uint32_t crc_block, crc_orig, esc, first;
};

void fsync_path(const std::string &p) {
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) fsync(fd), close(fd);
}

}  // namespace

int main(int argc, char **argv) {
    int group = 32;
    double min_free_gb = 100;
    std::string tag = "unknown", model_type = "unknown";
    int a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a += 2) {
        if (a + 1 >= argc) die(2, "usage");
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--threads") g_threads = std::max(1, atoi(v.c_str()));
        else if (k == "--group") group = std::max(1, atoi(v.c_str()));
        else if (k == "--min-free-gb") min_free_gb = atof(v.c_str());
        else if (k == "--tag") tag = v;
        else if (k == "--model-type") model_type = v;
        else die(2, "unknown option " + k);
    }
    if (argc - a < 3) die(2, "usage: f12conv [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] CKPT OUT PATTERN...");
    const std::string ckpt = argv[a], out = argv[a + 1];
    std::vector<std::string> pats(argv + a + 2, argv + argc);
    f12::crc32c(0, "", 0);  // the table, before any thread
    const auto t_start = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    if (exists(out + "/f12.manifest")) {
        printf("f12conv: %s/f12.manifest exists: already converted\n", out.c_str());
        return 0;
    }
    StDir f;
    std::string err;
    if (!f.open(ckpt, err)) die(2, err);

    // the layers: every L whose names exist for all patterns
    std::vector<Layer> layers;
    int E = -1;
    for (int L = 0; L < 4096; L++) {
        Layer ly;
        ly.L = L;
        int found = 0;
        uint64_t at = 0;
        for (const std::string &p : pats) {
            std::string name = p;
            const size_t q = name.find("{L}");
            if (q == std::string::npos) die(2, "pattern without {L}: " + p);
            name.replace(q, 3, std::to_string(L));
            const StTensor *t = f.tensor(name);
            if (!t) continue;
            found++;
            if (t->type != DT_BF16 || t->dims.size() != 3) die(2, name + ": not a 3-D BF16 tensor (f12 encodes BF16 only)");
            const int e = (int)t->dims[2], rows = (int)t->dims[1], k = (int)t->dims[0];
            if (E < 0) E = e;
            if (e != E) die(2, name + ": another expert count");
            if (!f12::shape_ok(rows, k)) die(2, name + ": a shape the f12 kernel does not cover (rows % 4, k % 512, k <= 2040)");
            Src s;
            s.tensor = name, s.shard = t->shard, s.off = t->offset, s.raw = t->nbytes / (uint64_t)e, s.rows = rows, s.k = k;
            s.at = at, s.bytes = f12::block_bytes(rows, k);
            at += s.bytes;
            ly.src.push_back(s);
        }
        if (found && found != (int)pats.size()) die(2, "layer " + std::to_string(L) + " has only some of the patterns");
        if (found) layers.push_back(ly);
    }
    if (layers.empty()) die(2, "no tensor matches the patterns");
    const int nt = (int)pats.size();
    uint64_t stride = 0, raw_e = 0;
    for (const Src &s : layers[0].src) stride += s.bytes, raw_e += s.raw;
    for (const Layer &ly : layers) {
        uint64_t s1 = 0;
        for (const Src &s : ly.src) s1 += s.bytes;
        if (s1 != stride) die(2, "layers with experts of other shapes");
    }
    const uint64_t raw_total = raw_e * E * layers.size(), f12_total = stride * E * layers.size();
    printf("f12conv: %zu layers x %d experts, %d blocks an expert: %llu -> %llu bytes an expert (%.4f), %.1f GB in all\n", layers.size(),
           E, nt, (unsigned long long)raw_e, (unsigned long long)stride, (double)stride / raw_e, f12_total / 1e9);
    if ((double)f12_total > 0.90 * raw_total) {
        printf("f12conv: the f12 form saves less than 10%%: not converted\n");
        return 4;
    }

    // resume: progress.tsv's layers, the part files at their recorded sizes
    if (mkdir(out.c_str(), 0775) && errno != EEXIST) die(2, "cannot make " + out);
    const std::string prog = out + "/progress.tsv", excp = out + "/exc.bin.part", idxp = out + "/index.bin.part",
                      stp = out + "/stats.tsv.part";
    size_t done = 0;
    uint64_t esc_total = 0, stats_bytes = 0;
    std::vector<std::pair<uint64_t, uint64_t>> esc_range;  // per layer done: its first escape and its count
    if (FILE *pf = fopen(prog.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof line, pf)) {
            int L;
            unsigned long long ef, ec, sb;
            if (sscanf(line, "layer %d %*s %llu %llu %llu", &L, &ef, &ec, &sb) != 4) continue;
            if (done >= layers.size() || layers[done].L != L || ef != esc_total) die(5, "progress.tsv does not fit these layers: " + std::string(line));
            esc_range.push_back({ef, ec});
            esc_total = ef + ec, stats_bytes = sb, done++;
        }
        fclose(pf);
    }
    for (size_t i = 0; i < done; i++) {
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.f12", layers[i].L);
        if (file_size(out + "/" + fn) != stride * E) die(5, std::string(fn) + ": missing or of another size");
    }
    if (done) {
        if (file_size(excp) != esc_total * 2 || file_size(idxp) != done * (uint64_t)E * nt * sizeof(IndexEntry) || file_size(stp) != stats_bytes)
            die(5, "the escape / index / stats part files do not end where progress.tsv says: a run stopped mid-layer; look before rerunning");
    } else if (exists(excp) || exists(idxp) || exists(stp)) {
        die(5, "part files without progress.tsv: look before rerunning");
    }
    if (done) printf("f12conv: resuming after layer %d (%zu of %zu done)\n", layers[done - 1].L, done, layers.size());

    {  // free space: what is left to write, and min_free_gb besides
        struct statvfs sv;
        if (statvfs(out.c_str(), &sv)) die(2, "statvfs " + out);
        const double free_b = (double)sv.f_bavail * sv.f_frsize, need = (double)stride * E * (layers.size() - done) + min_free_gb * 1e9;
        printf("f12conv: free %.1f GB, need %.1f GB (%.0f GB kept free)\n", free_b / 1e9, need / 1e9, min_free_gb);
        if (free_b < need) return 3;
    }

    // the source shards: one O_DIRECT descriptor each
    std::map<int, int> sfd;
    for (const Layer &ly : layers)
        for (const Src &s : ly.src)
            if (!sfd.count(s.shard)) {
                const int d = open_direct(f.paths[s.shard], O_RDONLY);
                if (d < 0) die(2, "cannot open " + f.paths[s.shard]);
                sfd[s.shard] = d;
            }

    FILE *fe = fopen(excp.c_str(), "ab"), *fi = fopen(idxp.c_str(), "ab"), *fs = fopen(stp.c_str(), "ab"), *fp = fopen(prog.c_str(), "a");
    if (!fe || !fi || !fs || !fp) die(5, "cannot open the part files in " + out);
    std::vector<Buf> sbuf(nt);
    Buf obuf;
    std::vector<std::vector<uint16_t>> tmp(g_threads);
    for (size_t li = done; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.f12", ly.L);
        const std::string fin = out + "/" + fn, fpart = fin + ".part";
        if (exists(fpart) || exists(fin)) die(5, std::string(fn) + "(.part) exists past progress.tsv: a run stopped mid-layer; look before rerunning");
        const int wfd = open_direct(fpart, O_WRONLY | O_CREAT | O_EXCL, 0664);
        if (wfd < 0) die(5, "cannot create " + fpart);
        const uint64_t esc_first = esc_total;
        std::vector<uint16_t> lesc;            // the layer's escapes
        std::vector<IndexEntry> lidx((size_t)E * nt);
        std::string lstats;
        uint64_t worst = 0;
        for (int e0 = 0; e0 < E; e0 += group) {
            const int ng = std::min(group, E - e0);
            std::vector<const uint8_t *> src(nt);
            for (int t = 0; t < nt; t++) src[t] = read_range(sfd[ly.src[t].shard], ly.src[t].off + (uint64_t)e0 * ly.src[t].raw, (uint64_t)ng * ly.src[t].raw, sbuf[t]);
            obuf.get((size_t)ng * stride);
            std::vector<std::vector<uint16_t>> esc((size_t)ng * nt);
            std::atomic<bool> bad{false};
            par((size_t)ng * nt, [&](size_t i, int) {
                const int g = (int)(i / nt), t = (int)(i % nt);
                const Src &s = ly.src[t];
                const uint16_t *w = (const uint16_t *)(src[t] + (uint64_t)g * s.raw);
                if (!f12::encode(w, s.rows, s.k, obuf.p + (uint64_t)g * stride + s.at, esc[i], 0)) bad = true;
                lidx[(size_t)(e0 + g) * nt + t].crc_orig = f12::crc32c(0, w, s.raw);
            });
            if (bad) die(5, "layer " + std::to_string(ly.L) + ": a block does not encode");
            std::vector<uint64_t> first((size_t)ng * nt);
            for (size_t i = 0; i < first.size(); i++) first[i] = esc_first + lesc.size(), lesc.insert(lesc.end(), esc[i].begin(), esc[i].end());
            if (esc_first + lesc.size() > 0xffffffffull) die(5, "more than 2^32 escapes");
            par((size_t)ng * nt, [&](size_t i, int) {
                const int g = (int)(i / nt), t = (int)(i % nt);
                const Src &s = ly.src[t];
                uint8_t *b = obuf.p + (uint64_t)g * stride + s.at;
                if (!f12::rebase(b, s.rows, s.k, first[i])) bad = true;
                IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                x.crc_block = f12::crc32c(0, b, s.bytes), x.esc = (uint32_t)esc[i].size(), x.first = (uint32_t)first[i];
            });
            if (bad) die(5, "escape list index overflow");
            write_all(wfd, obuf.p, (uint64_t)e0 * stride, (uint64_t)ng * stride);
            if (fdatasync(wfd)) die(5, "fdatasync " + fpart);
            // read back from the drive, decode, compare with the official bytes still in memory
            {
                const int rfd = open_direct(fpart, O_RDONLY);
                if (rfd < 0) die(5, "cannot reopen " + fpart);
                const uint8_t *back = read_range(rfd, (uint64_t)e0 * stride, (uint64_t)ng * stride, obuf);
                close(rfd);
                std::atomic<int> differ{0};
                par((size_t)ng * nt, [&](size_t i, int wk) {
                    const int g = (int)(i / nt), t = (int)(i % nt);
                    const Src &s = ly.src[t];
                    const uint8_t *b = back + (uint64_t)g * stride + s.at;
                    const IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                    std::vector<uint16_t> &d = tmp[wk];
                    d.resize((size_t)s.rows * s.k);
                    const bool ok = f12::crc32c(0, b, s.bytes) == x.crc_block &&
                                    f12::decode(b, s.rows, s.k, lesc.data(), esc_first, lesc.size(), d.data()) &&
                                    !memcmp(d.data(), src[t] + (uint64_t)g * s.raw, s.raw);
                    if (!ok && differ++ < 4) fprintf(stderr, "f12conv: layer %d expert %d block %d: read back differs\n", ly.L, e0 + g, t);
                });
                if (differ) die(5, "layer " + std::to_string(ly.L) + ": " + std::to_string(differ.load()) + " blocks read back differ");
            }
            for (int g = 0; g < ng; g++)
                for (int t = 0; t < nt; t++) {
                    const IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                    const Src &s = ly.src[t];
                    char line[160];
                    snprintf(line, sizeof line, "%d\t%d\t%d\t%d\t%d\t%u\t%.3e\t%.4f\n", ly.L, e0 + g, t, s.rows, s.k, x.esc,
                             x.esc / ((double)s.rows * s.k), (s.bytes + 2.0 * x.esc) / s.raw);
                    lstats += line;
                    worst = std::max<uint64_t>(worst, x.esc);
                }
        }
        close(wfd);
        // the layer is verified: its escapes, index entries and stats, then its name, then progress.tsv
        if (fwrite(lesc.data(), 2, lesc.size(), fe) != lesc.size() || fwrite(lidx.data(), sizeof(IndexEntry), lidx.size(), fi) != lidx.size() ||
            fwrite(lstats.data(), 1, lstats.size(), fs) != lstats.size() || fflush(fe) || fflush(fi) || fflush(fs) || fsync(fileno(fe)) ||
            fsync(fileno(fi)) || fsync(fileno(fs)))
            die(5, "cannot write the part files");
        if (rename(fpart.c_str(), fin.c_str())) die(5, "cannot rename " + fpart);
        fsync_path(out);
        esc_range.push_back({esc_first, lesc.size()});
        esc_total += lesc.size(), stats_bytes += lstats.size();
        fprintf(fp, "layer %d %s %llu %llu %llu\n", ly.L, fn, (unsigned long long)esc_first, (unsigned long long)lesc.size(),
                (unsigned long long)stats_bytes);
        fflush(fp), fsync(fileno(fp));
        printf("f12conv: layer %d: %zu escapes (%.2e of values, most in a block %llu), verified, %.0f s\n", ly.L, lesc.size(),
               lesc.size() / ((double)raw_e / 2 * E), (unsigned long long)worst, secs());
        fflush(stdout);
        if (2.0 * esc_total > 0.01 * raw_total) {
            printf("f12conv: the escape list passes 1%% of the BF16 bytes: not converted\n");
            return 4;
        }
    }
    fclose(fe), fclose(fi), fclose(fs), fclose(fp);
    const double ratio = (f12_total + 2.0 * esc_total) / raw_total;
    printf("f12conv: %.1f GB + %.3f GB of escapes for %.1f GB: %.4f\n", f12_total / 1e9, 2e-9 * esc_total, raw_total / 1e9, ratio);
    if (ratio > 0.90 || 2.0 * esc_total > 0.01 * raw_total) {
        printf("f12conv: the gate (0.90, escapes 1%%) is not met: no manifest\n");
        return 4;
    }

    // the manifest: the checkpoint's identity, the layers' files and blocks
    std::string man = "stbl-f12 " + std::to_string(f12::kVersion) + "\ntag " + tag + "\nmodel_type " + model_type + "\n";
    {
        const int d = ::open((ckpt + "/config.json").c_str(), O_RDONLY);
        const uint64_t n = file_size(ckpt + "/config.json");
        if (d < 0 || n == ~0ull) die(2, "config.json");
        std::vector<uint8_t> c(n);
        if (pread(d, c.data(), n, 0) != (ssize_t)n) die(2, "config.json");
        close(d);
        man += "config_crc32c " + hex8(f12::crc32c(0, c.data(), n)) + "\n";
    }
    man += "experts " + std::to_string(E) + "\nexpert_bytes " + std::to_string(stride) + "\nblocks " + std::to_string(nt) + "\n";
    for (int t = 0; t < nt; t++) man += "pattern " + std::to_string(t) + " " + pats[t] + "\n";
    for (const auto &kv : sfd) {
        const int sh = kv.first;
        uint64_t hlen;
        memcpy(&hlen, f.map[sh], 8);
        man += "shard " + base_name(f.paths[sh]) + " " + std::to_string(f.size[sh]) + " " + hex8(f12::crc32c(0, f.map[sh], 8 + hlen)) + "\n";
    }
    for (size_t li = 0; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.f12", ly.L);
        man += "layer " + std::to_string(ly.L) + " " + fn + " " + std::to_string(esc_range[li].first) + " " +
               std::to_string(esc_range[li].second) + "\n";
        for (int t = 0; t < nt; t++) {
            const Src &s = ly.src[t];
            man += "src " + std::to_string(ly.L) + " " + std::to_string(t) + " " + s.tensor + " " + base_name(f.paths[s.shard]) + " " +
                   std::to_string(s.off) + " " + std::to_string(s.rows) + " " + std::to_string(s.k) + " " + std::to_string(s.at) + " " +
                   std::to_string(s.bytes) + "\n";
        }
    }
    char tot[160];
    snprintf(tot, sizeof tot, "total %llu %llu %llu %.6f\nend\n", (unsigned long long)raw_total, (unsigned long long)f12_total,
             (unsigned long long)esc_total, ratio);
    man += tot;
    for (const char *nm : {"exc.bin", "index.bin", "stats.tsv"}) {
        const std::string from = out + "/" + nm + ".part", to = out + "/" + nm;
        if (exists(to) || rename(from.c_str(), to.c_str())) die(5, std::string("cannot rename ") + nm + ".part");
    }
    const std::string mp = out + "/f12.manifest.part";
    FILE *mf = fopen(mp.c_str(), "wx");
    if (!mf || fwrite(man.data(), 1, man.size(), mf) != man.size() || fflush(mf) || fsync(fileno(mf))) die(5, "cannot write the manifest");
    fclose(mf);
    if (rename(mp.c_str(), (out + "/f12.manifest").c_str())) die(5, "cannot rename the manifest");
    fsync_path(out);
    printf("f12conv: done in %.0f s: %s/f12.manifest\n", secs(), out.c_str());
    return 0;
}
