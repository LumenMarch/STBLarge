// entxconv: converts an STBL_ENT derived directory (stbl/entconv's output, read only) into the X layout (entx_format.h: x4 = the
// GPU-decode layout at the drive's stream density, or x64) in a directory of its own. Each piece is decoded with the engine's decoder
// (ent::decode_sub) and checked against the source index's CRC32C of the official bytes before it is coded again with the same code
// table; pieces the source stores as is stay as is, and an X piece above 2 MiB - 4 KiB is stored as is (entconv's rule). Each group of
// experts is written, synced, read back from the drive (O_DIRECT), decoded with entx_format.h and compared with the official bytes
// (byte for byte with the decoded source and by CRC32C with the index); only then does a layer's part file get its name.
// Output (entconv's layout, the same offsets): Lnnn.ent (expert e at e x stride, each 2 MiB piece at its own offset, padded to 4 KiB,
// holes between), tables.bin (the source's, unchanged), index.bin (entconv's 16-byte entries; entry = (layer's position x experts + e)
// x pieces + piece), stats.tsv, progress.tsv; when every layer and expert is converted, entx.manifest last (the source manifest with
// "stbl-entx 1", "layout xS", the source manifest's CRC32C, this index's CRC32C and totals). A sample run (--layers / --experts) writes
// sample.txt instead of a manifest: nothing can load it as a model.
// Writes: the coding threads only code; one writer thread writes the coded pieces in file order (ordered_writer.h, the same file as
// the engine's stbl/ordered_writer.h), so a layer file lies on the drive in order (--write par: every coding thread writes its own
// matrix's pieces at once, the old way, kept for comparisons only; the files' bytes are the same either way).
// Resumable: a rerun continues after progress.tsv's last layer (the index / stats part files cut back to what it records; a layer cut
// short is redone over its part file). Deletes nothing; never writes into SRC.
// Destination in the engine tree when it goes in: stbl/entxconv.cpp (built like entconv: stbl/Makefile, with core/entx_format.h).
//   build: g++ -O3 -std=c++17 -pthread -I<src> entxconv.cpp -o entxconv
//   entxconv [--threads N] [--layout x4|x64] [--layers L,L...] [--experts N] [--group N] [--min-free-gb G] [--write seq|par] SRC OUT
// Exit: 0 done (or already done); 2 usage / input; 3 not enough free space; 5 a check failed or a rerun cannot resume;
// 6 stopped by ENTXCONV_STOP_AFTER=N layers (tests); 7 stopped mid-layer by ENTXCONV_STOP_MID=1 (tests); 8 another run is converting
// into OUT.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "crc32c.h"
#include "entx_format.h"
#include "ordered_writer.h"

#ifndef O_DIRECT
#define O_DIRECT 0  // macOS (tests): buffered
#endif
#ifdef __APPLE__
#define fdatasync fsync
#endif

namespace {

constexpr uint64_t kAlign = 4096, kPiece = entx::kVals;
int g_threads = 8;

[[noreturn]] void die(int code, const std::string &why) {
    fprintf(stderr, "entxconv: %s\n", why.c_str());
    exit(code);
}
void par(size_t n, const std::function<void(size_t, int)> &f) {  // f(i, worker) over g_threads workers
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < (int)std::min<size_t>(g_threads, std::max<size_t>(n, 1)); t++)
        th.emplace_back([&, t] {
            for (size_t i; (i = next++) < n;) f(i, t);
        });
    for (auto &x : th) x.join();
}
struct Buf {  // 4 KiB aligned
    uint8_t *p = nullptr;
    explicit Buf(size_t n) {
        if (posix_memalign((void **)&p, kAlign, n)) die(5, "out of memory");
        memset(p, 0, n);
    }
    Buf(const Buf &) = delete;
    Buf(Buf &&o) noexcept : p(o.p) { o.p = nullptr; }
    ~Buf() { free(p); }
};
int open_direct(const std::string &path, int flags, mode_t mode = 0) {
    int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
    if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), flags, mode);
    return fd;
}
bool read_at(int fd, uint8_t *p, uint64_t n, uint64_t off, uint64_t need) {  // n aligned bytes, at least `need` of them before the file's end
    uint64_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r <= 0) break;
        got += (uint64_t)r;
    }
    if (got < n) memset(p + got, 0, n - got);
    return got >= need;
}
bool write_at(int fd, const uint8_t *p, uint64_t n, uint64_t off) {
    for (uint64_t put = 0; put < n;) {
        const ssize_t r = pwrite(fd, p + put, n - put, (off_t)(off + put));
        if (r <= 0) return false;
        put += (uint64_t)r;
    }
    return true;
}
uint64_t file_size(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) ? ~0ull : (uint64_t)st.st_size;
}
uint64_t file_blocks_bytes(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) ? ~0ull : (uint64_t)st.st_blocks * 512;
}
bool exists(const std::string &p) { return file_size(p) != ~0ull; }
double free_bytes(const std::string &dir) {
    struct statvfs sv;
    if (statvfs(dir.c_str(), &sv)) die(2, "statvfs " + dir);
    return (double)sv.f_bavail * sv.f_frsize;
}
std::string hex8(uint32_t v) {
    char s[16];
    snprintf(s, sizeof s, "%08x", v);
    return s;
}
void fsync_path(const std::string &p) {
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) fsync(fd), close(fd);
}
bool slurp(const std::string &p, std::vector<uint8_t> &v) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    v.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}
void write_new(const std::string &path, const void *p, size_t n) {  // through path.part: fsync, rename
    const std::string tp = path + ".part";
    FILE *f = fopen(tp.c_str(), "wb");
    if (!f || fwrite(p, 1, n, f) != n || fflush(f) || fsync(fileno(f))) die(5, "cannot write " + tp);
    fclose(f);
    if (rename(tp.c_str(), path.c_str())) die(5, "cannot rename " + tp);
}
struct Entry {
    uint32_t bytes, flags, crc_blob, crc_orig;
};
static_assert(sizeof(Entry) == 16, "index entry");

}  // namespace

int main(int argc, char **argv) {
    uint32_t S = 4;
    int group = 16, nexp_want = -1;
    double min_free_gb = 100;
    std::vector<int> want_layers;
    bool seq = true;  // --write seq (default): one writer thread in file order; par: the coding threads write at once
    int a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a += 2) {
        if (a + 1 >= argc) die(2, "usage");
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--threads") g_threads = std::max(1, atoi(v.c_str()));
        else if (k == "--layout") S = v == "x4" ? 4 : v == "x64" ? 64 : 0;
        else if (k == "--layers") {
            std::stringstream ss(v);
            for (std::string it; std::getline(ss, it, ',');) want_layers.push_back(atoi(it.c_str()));
        } else if (k == "--experts") nexp_want = atoi(v.c_str());
        else if (k == "--group") group = std::max(1, atoi(v.c_str()));
        else if (k == "--min-free-gb") min_free_gb = atof(v.c_str());
        else if (k == "--write" && (v == "seq" || v == "par")) seq = v == "seq";
        else die(2, "unknown option " + k);
    }
    if (!S || argc - a != 2) die(2, "usage: entxconv [--threads N] [--layout x4|x64] [--layers L,L...] [--experts N] [--group N] [--min-free-gb G] [--write seq|par] SRC OUT");
    const std::string src = argv[a], out = argv[a + 1];
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (exists(out + "/entx.manifest") || exists(out + "/sample.txt")) {
        printf("entxconv: %s is already converted\n", out.c_str());
        return 0;
    }

    // the source: manifest (its lines kept for ours), index, tables
    std::vector<uint8_t> man_src, idx, lens;
    if (!slurp(src + "/ent.manifest", man_src)) die(2, "no " + src + "/ent.manifest");
    uint64_t E = 0, stride = 0, PE = 0;
    struct Seg {
        uint64_t bytes = 0, rows = 0, k = 0, at = 0;
    };
    std::vector<Seg> seg;
    std::vector<std::pair<int, std::string>> layers;  // L, file (place = position)
    std::string idx_crc, tab_crc;
    {
        std::istringstream ms(std::string(man_src.begin(), man_src.end()));
        for (std::string line; std::getline(ms, line);) {
            std::istringstream ls(line);
            std::string key;
            ls >> key;
            if (key == "experts") ls >> E;
            else if (key == "expert_stride") ls >> stride;
            else if (key == "pieces") ls >> PE;
            else if (key == "index_crc32c") ls >> idx_crc;
            else if (key == "tables_crc32c") ls >> tab_crc;
            else if (key == "seg") {
                int p;
                std::string pat;
                Seg s;
                ls >> p >> pat >> s.bytes >> s.rows >> s.k >> s.at;
                if (p == (int)seg.size()) seg.push_back(s);
            } else if (key == "layer") {
                int L, ord;
                std::string f;
                if (ls >> L >> f >> ord && ord == (int)layers.size()) layers.push_back({L, f});
            }
        }
    }
    const int ns = (int)seg.size();
    if (!E || !stride || !PE || !ns || layers.empty() || PE * kPiece != stride) die(2, "ent.manifest: experts / stride / pieces / segs / layers missing");
    for (const Seg &s : seg)
        if (s.bytes % (4 * kPiece) || s.rows * s.k != s.bytes || (s.k != 2048 && s.k != 4096) || s.at % kPiece) die(2, "a segment is not whole pieces of rows x 2048 / 4096");
    if (!slurp(src + "/index.bin", idx) || idx.size() != layers.size() * E * PE * 16) die(2, "index.bin missing or of another size");
    if (!slurp(src + "/tables.bin", lens) || lens.size() != layers.size() * ns * 16) die(2, "tables.bin missing or of another size");
    if (!idx_crc.empty() && hex8(stblcrc::crc32c(0, idx.data(), idx.size())) != idx_crc) die(2, "index.bin is not the manifest's (CRC32C)");
    if (!tab_crc.empty() && hex8(stblcrc::crc32c(0, lens.data(), lens.size())) != tab_crc) die(2, "tables.bin is not the manifest's (CRC32C)");
    std::vector<ent::Table> tab(layers.size() * ns);
    for (size_t g = 0; g < tab.size(); g++)
        if (!ent::build_table(lens.data() + 16 * g, tab[g])) die(2, "a code table is not a code");

    // what to convert
    std::vector<int> todo;  // positions in layers
    if (want_layers.empty())
        for (size_t i = 0; i < layers.size(); i++) todo.push_back((int)i);
    for (int L : want_layers) {
        int i = 0;
        while (i < (int)layers.size() && layers[i].first != L) i++;
        if (i == (int)layers.size()) die(2, "layer " + std::to_string(L) + " is not in the source");
        todo.push_back(i);
    }
    const uint64_t NE = nexp_want > 0 ? std::min<uint64_t>(nexp_want, E) : E;
    const bool full = todo.size() == layers.size() && NE == E;
    printf("entxconv: %s -> %s, layout x%u, %zu of %zu layers x %llu of %llu experts (%s), %d threads\n", src.c_str(), out.c_str(), S, todo.size(),
           layers.size(), (unsigned long long)NE, (unsigned long long)E, full ? "the whole model" : "a sample: no manifest", g_threads);

    // resume
    if (mkdir(out.c_str(), 0775) && errno != EEXIST) die(2, "cannot make " + out);
    {  // an exclusive lock on OUT (flock, held until the process ends): two runs into one directory would cut back and append to
       // each other's part files, so the second stops (exit 8)
        const int lk = open(out.c_str(), O_RDONLY);
        if (lk < 0) die(2, "cannot open " + out);
        if (flock(lk, LOCK_EX | LOCK_NB)) die(8, "another run is converting into " + out + " (it holds the directory's lock): not run");
    }
    const std::string prog = out + "/progress.tsv", idxp = out + "/index.bin.part", stp = out + "/stats.tsv.part";
    size_t done = 0;
    uint64_t idx_bytes = 0, st_bytes = 0, coded_total = 0, disk_total = 0, alloc_total = 0, asis_total = 0, src_total = 0, src_disk_total = 0;
    if (FILE *pf = fopen(prog.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof line, pf)) {
            int L;
            unsigned long long cb, db, ab, ib, sb, rp;
            char lay[16];
            if (sscanf(line, "layer %d %*s %15s %llu %llu %llu %llu %llu %llu", &L, lay, &cb, &db, &ab, &rp, &ib, &sb) != 8) continue;
            if (done >= todo.size() || layers[todo[done]].first != L || std::string(lay) != "x" + std::to_string(S))
                die(5, "progress.tsv does not fit this run: " + std::string(line));
            coded_total += cb, disk_total += db, alloc_total += ab, asis_total += rp, idx_bytes = ib, st_bytes = sb, done++;
        }
        fclose(pf);
    }
    for (size_t i = 0; i < done; i++)
        if (file_size(out + "/" + layers[todo[i]].second) != stride * NE) die(5, layers[todo[i]].second + ": missing or of another size");
    for (const auto &[p, n] : {std::make_pair(idxp, idx_bytes), std::make_pair(stp, st_bytes)}) {  // cut back past the last finished layer
        const uint64_t have = exists(p) ? file_size(p) : 0;
        if (have < n) die(5, p + " is shorter than progress.tsv records: look before rerunning");
        if (have > n && truncate(p.c_str(), (off_t)n)) die(5, "cannot cut back " + p);
    }
    if (done) printf("entxconv: resuming after layer %d (%zu of %zu done)\n", layers[todo[done - 1]].first, done, todo.size());
    {
        const double fb = free_bytes(out), need = 0.86 * stride * NE * (todo.size() - done) + min_free_gb * 1e9;
        printf("entxconv: free %.1f GB, need about %.1f GB (%.0f GB kept free)\n", fb / 1e9, need / 1e9, min_free_gb);
        if (fb < need) return 3;
    }
    FILE *fi = fopen(idxp.c_str(), "ab"), *fs = fopen(stp.c_str(), "ab"), *fp = fopen(prog.c_str(), "a");
    if (!fi || !fs || !fp) die(5, "cannot open the part files in " + out);

    const uint64_t cap = 2 * kPiece;  // an encode's room
    std::vector<Buf> wbuf, rbuf;
    std::vector<std::vector<uint8_t>> tmp(g_threads, std::vector<uint8_t>(entx::kSub + 16)), chk(g_threads, std::vector<uint8_t>(kPiece + 16));
    for (int t = 0; t < g_threads; t++) wbuf.emplace_back(cap), rbuf.emplace_back(kPiece + kAlign);
    std::vector<uint8_t> dec((size_t)group * stride);  // a group's official bytes: expert g's piece j at (g x PE + j) x 2 MiB
    // the reorder buffer: 4 matrices a coding thread (a piece as written is at most 2 MiB); the segments must tile an expert in order,
    // so that a group's piece numbers g x PE + j are its file order and every one of them is put
    uint64_t mat_pieces = 1;
    if (seq) {
        uint64_t at = 0;
        for (const Seg &s : seg) {
            if (s.at != at) die(2, "the segments do not tile an expert in order");
            at += s.bytes, mat_pieces = std::max<uint64_t>(mat_pieces, s.bytes / kPiece);
        }
        if (at != stride) die(2, "the segments do not tile an expert in order");
    }
    owrite::Writer wr(seq ? 4 * (size_t)g_threads * mat_pieces : 1, seq ? kPiece : kAlign);
    if (!wr.ok_alloc()) die(5, "out of memory");
    printf("entxconv: writes: %s\n", seq ? ("one writer thread in file order, " + std::to_string(wr.slots()) + " pieces of 2 MiB buffered").c_str()
                                           : "every coding thread writes its own matrix's pieces (--write par)");
    for (size_t ti = done; ti < todo.size(); ti++) {
        const int li = todo[ti], L = layers[li].first;
        const std::string fn = layers[li].second, fin = out + "/" + fn, fpart = fin + ".part";
        if (exists(fin)) die(5, fn + " exists past progress.tsv: look before rerunning");
        if (exists(fpart)) printf("entxconv: layer %d: %s.part from a run cut short, written over\n", L, fn.c_str());
        const double tl = secs();
        const int rfd = open_direct(src + "/" + fn, O_RDONLY), wfd = open_direct(fpart, O_WRONLY | O_CREAT, 0664);
        if (rfd < 0) die(2, "cannot open " + src + "/" + fn);
        if (wfd < 0) die(5, "cannot open " + fpart);
        std::vector<Entry> lidx(NE * PE);
        double t_conv = 0, t_sync = 0, t_back = 0;
        const double lw0 = wr.t_write, li0 = wr.t_idle, lr0 = wr.t_room;
        for (uint64_t e0 = 0; e0 < NE; e0 += group) {
            const uint64_t ng = std::min<uint64_t>(group, NE - e0);
            std::atomic<int> bad{0};
            double tc = secs();
            if (seq) wr.begin(wfd, ng * PE);
            par(ng * ns, [&](size_t i, int w) {  // a matrix: read, decode, check, code, write its pieces
                const uint64_t g = i / ns, e = e0 + g;
                const int p = (int)(i % ns);
                const Seg &s = seg[p];
                const uint64_t j0 = s.at / kPiece, nj = s.bytes / kPiece;
                auto give_up = [&] {  // the writer still needs every piece number
                    if (seq)
                        for (uint64_t j = j0; j < j0 + nj; j++) wr.room(g * PE + j), wr.put(g * PE + j, 0, 0);
                };
                const ent::Table &t = tab[li * ns + p];
                for (uint64_t j = j0; j < j0 + nj; j++) {
                    Entry x;
                    memcpy(&x, idx.data() + ((li * E + e) * PE + j) * 16, 16);
                    uint8_t *v = dec.data() + (g * PE + j) * kPiece, *b = rbuf[w].p;
                    const uint64_t pad = ((uint64_t)x.bytes + kAlign - 1) / kAlign * kAlign;
                    if (x.bytes > kPiece || !read_at(rfd, b, pad, e * stride + j * kPiece, x.bytes) || stblcrc::crc32c(0, b, x.bytes) != x.crc_blob) {
                        bad++;
                        continue;
                    }
                    if (x.flags & 1) {
                        memcpy(v, b, kPiece);
                    } else {
                        ent::PieceHdr h;
                        if (!ent::header(b, x.bytes, h) || h.table != li * ns + p || h.n != kPiece) {
                            bad++;
                            continue;
                        }
                        for (int sb = 0; sb < h.nsub; sb++) ent::decode_sub(b, h, t, sb, v, tmp[w].data());
                    }
                    if (stblcrc::crc32c(0, v, kPiece) != x.crc_orig) bad++;  // the official bytes
                }
                if (bad) return give_up();
                std::vector<uint8_t> mbase;
                std::vector<uint32_t> mcum;
                const uint32_t lgk = s.k == 4096 ? 12 : 11;
                if (S >= 32) entx::side(dec.data() + (g * PE + j0) * kPiece, (uint32_t)s.rows, (uint32_t)s.k, mbase, mcum);
                for (uint64_t j = j0; j < j0 + nj; j++) {
                    const uint8_t *v = dec.data() + (g * PE + j) * kPiece;
                    Entry &y = lidx[e * PE + j];
                    memcpy(&y, idx.data() + ((li * E + e) * PE + j) * 16, 16);
                    uint8_t *o = wbuf[w].p;
                    uint64_t n = entx::encode(v, t, (uint16_t)(li * ns + p), y.crc_orig, S, o, (uint32_t)((j - j0) * kPiece), lgk,
                                              mbase.empty() ? nullptr : mbase.data(), mcum.empty() ? nullptr : mcum.data());
                    y.flags = 0;
                    if (!n || n > kPiece - kAlign) memcpy(o, v, kPiece), n = kPiece, y.flags = 1;
                    const uint64_t pad = (n + kAlign - 1) / kAlign * kAlign;
                    memset(o + n, 0, pad - n);
                    y.bytes = (uint32_t)n, y.crc_blob = stblcrc::crc32c(0, o, n);
                    if (seq) memcpy(wr.room(g * PE + j), o, pad), wr.put(g * PE + j, e * stride + j * kPiece, pad);
                    else if (!write_at(wfd, o, pad, e * stride + j * kPiece)) bad++;
                }
            });
            if (seq && !wr.end()) bad++;
            if (bad) die(5, "layer " + std::to_string(L) + " experts from " + std::to_string(e0) + ": " + std::to_string(bad.load()) +
                                " pieces could not be read, were not the source's bytes (CRC32C), or could not be written");
            t_conv += secs() - tc, tc = secs();
            if (fdatasync(wfd)) die(5, "fdatasync " + fpart);
            t_sync += secs() - tc, tc = secs();
            if (getenv("ENTXCONV_STOP_MID")) {
                printf("entxconv: stopped mid-layer %d (ENTXCONV_STOP_MID)\n", L);
                return 7;
            }
            const int bfd = open_direct(fpart, O_RDONLY);
            if (bfd < 0) die(5, "cannot reopen " + fpart);
            std::atomic<int> differ{0};
            par(ng * PE, [&](size_t i, int w) {  // read back from the drive, decode, compare
                const uint64_t g = i / PE, j = i % PE, e = e0 + g;
                int p = 0;
                while (p + 1 < ns && seg[p + 1].at <= j * kPiece) p++;
                const Entry &y = lidx[e * PE + j];
                const uint64_t pad = ((uint64_t)y.bytes + kAlign - 1) / kAlign * kAlign;
                uint8_t *b = rbuf[w].p, *c = chk[w].data();
                const uint8_t *v = dec.data() + (g * PE + j) * kPiece;
                bool ok = read_at(bfd, b, pad, e * stride + j * kPiece, y.bytes) && stblcrc::crc32c(0, b, y.bytes) == y.crc_blob;
                if (ok && y.flags) {
                    ok = !memcmp(b, v, kPiece);
                } else if (ok) {
                    ent::PieceHdr h;
                    ok = entx::header(b, y.bytes, S, (uint32_t)(entx::kSub / seg[p].k), h) && h.table == li * ns + p && h.crc == y.crc_orig;
                    if (ok) {
                        for (uint32_t u = 0; u < entx::kUnits; u++) entx::decode_unit(b, h, tab[li * ns + p], S, (uint32_t)(entx::kSub / seg[p].k), (int)u, c, tmp[w].data());
                        ok = !memcmp(c, v, kPiece) && stblcrc::crc32c(0, c, kPiece) == y.crc_orig;
                    }
                }
                if (!ok && differ++ < 4) fprintf(stderr, "entxconv: layer %d expert %llu piece %llu: read back differs\n", L, (unsigned long long)e, (unsigned long long)j);
            });
            close(bfd);
            if (differ) die(5, "layer " + std::to_string(L) + ": " + std::to_string(differ.load()) + " pieces read back differ");
            t_back += secs() - tc;
        }
        close(rfd);
        if (ftruncate(wfd, (off_t)(stride * NE)) || fdatasync(wfd)) die(5, "cannot set the size of " + fpart);
        close(wfd);
        uint64_t l_coded = 0, l_disk = 0, l_asis = 0, l_src = 0, l_src_disk = 0;  // l_src*: the same pieces in SRC
        std::string lstats;
        for (uint64_t e = 0; e < NE; e++)
            for (int p = 0; p < ns; p++) {
                uint64_t cb = 0, rp = 0;
                for (uint64_t j = seg[p].at / kPiece; j < (seg[p].at + seg[p].bytes) / kPiece; j++) {
                    const Entry &y = lidx[e * PE + j];
                    cb += y.bytes, rp += y.flags & 1, l_disk += ((uint64_t)y.bytes + kAlign - 1) / kAlign * kAlign;
                    uint32_t sb;
                    memcpy(&sb, idx.data() + ((li * E + e) * PE + j) * 16, 4);
                    l_src += sb, l_src_disk += ((uint64_t)sb + kAlign - 1) / kAlign * kAlign;
                }
                l_coded += cb, l_asis += rp;
                char line[160];
                snprintf(line, sizeof line, "%d\t%llu\t%d\t%llu\t%llu\t%.6f\t%llu\n", L, (unsigned long long)e, p, (unsigned long long)cb,
                         (unsigned long long)seg[p].bytes, (double)cb / seg[p].bytes, (unsigned long long)rp);
                lstats += line;
            }
        const uint64_t alloc = file_blocks_bytes(fpart);
        if (fwrite(lidx.data(), sizeof(Entry), lidx.size(), fi) != lidx.size() || fwrite(lstats.data(), 1, lstats.size(), fs) != lstats.size() ||
            fflush(fi) || fflush(fs) || fsync(fileno(fi)) || fsync(fileno(fs)))
            die(5, "cannot write the part files");
        if (rename(fpart.c_str(), fin.c_str())) die(5, "cannot rename " + fpart);
        fsync_path(out);
        idx_bytes += lidx.size() * sizeof(Entry), st_bytes += lstats.size();
        coded_total += l_coded, disk_total += l_disk, alloc_total += alloc, asis_total += l_asis, src_total += l_src, src_disk_total += l_src_disk;
        fprintf(fp, "layer %d %s x%u %llu %llu %llu %llu %llu %llu\n", L, fn.c_str(), S, (unsigned long long)l_coded, (unsigned long long)l_disk,
                (unsigned long long)alloc, (unsigned long long)l_asis, (unsigned long long)idx_bytes, (unsigned long long)st_bytes);
        fflush(fp), fsync(fileno(fp));
        const double lt = secs() - tl, raw = (double)stride * NE;
        printf("entxconv: layer %d: coded %.6f, on the drive %.6f (the source: %.6f, %.6f), %llu pieces as is, verified; %.1f s (read + decode + code + write %.1f, sync %.1f, "
               "read back + check %.1f) = %.2f GB/s of official bytes\n",
               L, l_coded / raw, l_disk / raw, l_src / raw, l_src_disk / raw, (unsigned long long)l_asis, lt, t_conv, t_sync, t_back, raw / lt / 1e9);
        if (seq)
            printf("entxconv: layer %d writes: the writer in pwrite %.2f s, waiting for the next piece %.2f s; the coders waiting for room %.2f s "
                   "(summed over threads)\n", L, wr.t_write - lw0, wr.t_idle - li0, wr.t_room - lr0);
        fflush(stdout);
        if (const char *sa = getenv("ENTXCONV_STOP_AFTER"); sa && ti + 1 - done >= (size_t)atoi(sa)) {
            printf("entxconv: stopped after %s layers (ENTXCONV_STOP_AFTER)\n", sa);
            return 6;
        }
    }
    fclose(fi), fclose(fs), fclose(fp);
    const double raw_total = (double)stride * NE * todo.size();
    char tot[256];
    snprintf(tot, sizeof tot, "total %.0f %llu %llu %llu %.6f\n", raw_total, (unsigned long long)coded_total, (unsigned long long)disk_total,
             (unsigned long long)alloc_total, disk_total / raw_total);
    printf("entxconv: %.3f GB as is -> %.3f GB coded (%.6f), %.3f GB on the drive (%.6f), %llu pieces as is, %.0f s\n", raw_total / 1e9, coded_total / 1e9,
           coded_total / raw_total, disk_total / 1e9, disk_total / raw_total, (unsigned long long)asis_total, secs());
    if (src_total && !done) printf("entxconv: the same pieces in the source: %.6f coded, %.6f on the drive\n", src_total / raw_total, src_disk_total / raw_total);
    for (const char *nm : {"index.bin", "stats.tsv"}) {
        const std::string from = out + "/" + nm + ".part", to = out + "/" + nm;
        if (exists(to) || rename(from.c_str(), to.c_str())) die(5, std::string("cannot rename ") + nm + ".part");
    }
    write_new(out + "/tables.bin", lens.data(), lens.size());
    std::vector<uint8_t> nidx;
    if (!slurp(out + "/index.bin", nidx)) die(5, "cannot read back index.bin");
    if (!full) {
        std::string s = "entxconv sample (not a model directory): layout x" + std::to_string(S) + ", experts 0.." + std::to_string(NE - 1) + " of " +
                        std::to_string(E) + ", layers";
        for (int li : todo) s += " " + std::to_string(layers[li].first);
        s += "\nsource " + src + " manifest_crc32c " + hex8(stblcrc::crc32c(0, man_src.data(), man_src.size())) + "\nindex_crc32c " +
             hex8(stblcrc::crc32c(0, nidx.data(), nidx.size())) + "\n" + tot;
        write_new(out + "/sample.txt", s.data(), s.size());
        printf("entxconv: done (sample): %s/sample.txt\n", out.c_str());
        return 0;
    }
    // the manifest: the source's lines, its first line and index CRC and totals replaced, the layout and the source added
    std::string man;
    {
        std::istringstream ms(std::string(man_src.begin(), man_src.end()));
        bool first = true;
        for (std::string line; std::getline(ms, line);) {
            if (first) {
                man += "stbl-entx 1\nlayout x" + std::to_string(S) + "\nsource_manifest_crc32c " + hex8(stblcrc::crc32c(0, man_src.data(), man_src.size())) + "\n";
                first = false;
            } else if (!line.compare(0, 13, "index_crc32c ")) {
                man += "index_crc32c " + hex8(stblcrc::crc32c(0, nidx.data(), nidx.size())) + "\n";
            } else if (!line.compare(0, 6, "total ")) {
                man += tot;
            } else {
                man += line + "\n";
            }
        }
    }
    write_new(out + "/entx.manifest", man.data(), man.size());
    fsync_path(out);
    printf("entxconv: done in %.0f s: %s/entx.manifest\n", secs(), out.c_str());
    return 0;
}
