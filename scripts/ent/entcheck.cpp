// entcheck: an STBL_ENT directory against its checkpoint, independently of the converter (no GPU): reads ent.manifest, tables.bin
// and index.bin, then for every piece (or a random sample) reads the coded piece from Lnnn.ent and the official bytes from the
// shard the manifest names, decodes the piece by sub-blocks over T threads (as the engine's decode threads share a piece) and
// compares byte for byte; checks the index CRCs; prints the pieces' decode time by threads (one piece at a time, its sub-blocks
// over 1 .. T threads) and the bytes allocated per layer file against the coded bytes.
//   build: c++ -O2 -std=c++17 -pthread -I stbl scripts/ent/entcheck.cpp -o entcheck
//   entcheck DIR CKPT [--sample N] [--threads T] [--seed S]
// Exit 0: every piece checked is identical and every index CRC holds.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/crc32c.h"
#include "core/ent_format.h"

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

struct Entry {
    uint32_t bytes, flags, crc_blob, crc_orig;
};

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    if (argc < 3) return fprintf(stderr, "usage: entcheck DIR CKPT [--sample N] [--threads T] [--seed S]\n"), 2;
    const std::string dir = argv[1], ckpt = argv[2];
    long sample = 0;
    int T = 6;
    uint64_t seed = 1;
    for (int a = 3; a + 1 < argc; a += 2) {
        if (!strcmp(argv[a], "--sample")) sample = atol(argv[a + 1]);
        else if (!strcmp(argv[a], "--threads")) T = std::max(1, atoi(argv[a + 1]));
        else if (!strcmp(argv[a], "--seed")) seed = strtoull(argv[a + 1], nullptr, 10);
    }
    std::ifstream mf(dir + "/ent.manifest");
    if (!mf) return fprintf(stderr, "no %s/ent.manifest\n", dir.c_str()), 2;
    uint64_t E = 0, stride = 0, PE = 0;
    int ns = 0;
    std::vector<uint64_t> seg_at, seg_bytes;
    struct Lay {
        int L;
        std::string file;
        int ord;
    };
    std::vector<Lay> lays;
    std::map<std::tuple<int, int, int>, std::pair<std::string, uint64_t>> src;  // (L, seg, e) -> shard, offset
    std::string line;
    bool end = false;
    while (std::getline(mf, line)) {
        std::istringstream ls(line);
        std::string k;
        ls >> k;
        if (k == "experts") ls >> E;
        else if (k == "expert_stride") ls >> stride;
        else if (k == "pieces") ls >> PE;
        else if (k == "segs") ls >> ns;
        else if (k == "seg") {
            int p;
            std::string pat;
            uint64_t b, r, c, at;
            ls >> p >> pat >> b >> r >> c >> at;
            seg_at.push_back(at), seg_bytes.push_back(b);
        } else if (k == "layer") {
            Lay l;
            ls >> l.L >> l.file >> l.ord;
            lays.push_back(l);
        } else if (k == "src") {
            int L, p, e;
            std::string sh;
            uint64_t off;
            ls >> L >> p >> e >> sh >> off;
            src[{L, p, e}] = {sh, off};
        } else if (k == "end") end = true;
    }
    if (!end || !E || !stride || !PE || (int)seg_at.size() != ns) return fprintf(stderr, "manifest incomplete\n"), 2;
    // tables
    std::vector<uint8_t> lens;
    {
        std::ifstream tf(dir + "/tables.bin", std::ios::binary);
        lens.assign(std::istreambuf_iterator<char>(tf), {});
    }
    if (lens.size() != lays.size() * ns * 16) return fprintf(stderr, "tables.bin: %zu bytes\n", lens.size()), 2;
    std::vector<ent::Table> tabs(lens.size() / 16);
    for (size_t i = 0; i < tabs.size(); i++)
        if (!ent::build_table(lens.data() + 16 * i, tabs[i])) return fprintf(stderr, "table %zu is not a code\n", i), 1;
    std::vector<Entry> idx(lays.size() * E * PE);
    {
        FILE *f = fopen((dir + "/index.bin").c_str(), "rb");
        if (!f || fread(idx.data(), sizeof(Entry), idx.size(), f) != idx.size()) return fprintf(stderr, "index.bin short\n"), 2;
        fclose(f);
    }
    // the pieces to check: (layer place, expert, piece)
    std::vector<uint64_t> pick(idx.size());
    for (uint64_t i = 0; i < pick.size(); i++) pick[i] = i;
    if (sample > 0 && (uint64_t)sample < pick.size()) {
        std::mt19937_64 rng(seed);
        std::shuffle(pick.begin(), pick.end(), rng);
        pick.resize(sample);
        std::sort(pick.begin(), pick.end());
    }
    std::map<std::string, int> fds;
    auto fd_of = [&](const std::string &path, bool direct) {
        auto it = fds.find(path);
        if (it != fds.end()) return it->second;
        int d = open(path.c_str(), O_RDONLY | (direct ? O_DIRECT : 0));
        if (d < 0) d = open(path.c_str(), O_RDONLY);
        return fds[path] = d;
    };
    uint8_t *blob = nullptr, *orig = nullptr;
    if (posix_memalign((void **)&blob, 4096, ent::kPiece + 4096) || posix_memalign((void **)&orig, 4096, ent::kPiece + 8192)) return 1;
    std::vector<uint8_t> out(ent::kPiece);
    std::vector<std::vector<uint8_t>> tmp(T, std::vector<uint8_t>(ent::kSubVals + 16));
    std::vector<double> tsum(T + 1, 0);
    uint64_t checked = 0, differ = 0, as_is = 0, coded = 0, timed = 0;
    for (uint64_t i : pick) {
        const uint64_t lo = i / (E * PE), e = (i / PE) % E, j = i % PE, o = j * ent::kPiece;
        const Entry &x = idx[i];
        int p = 0;
        while (p + 1 < ns && seg_at[p + 1] <= o) p++;
        const auto &sv = src.at({lays[lo].L, p, (int)e});
        const int fd = fd_of(dir + "/" + lays[lo].file, true), sd = fd_of(ckpt + "/" + sv.first, false);
        const uint64_t pad = ((uint64_t)x.bytes + 4095) / 4096 * 4096, so = sv.second + (o - seg_at[p]);
        bool ok = fd >= 0 && sd >= 0 && pread(fd, blob, pad, (off_t)(e * stride + o)) == (ssize_t)pad &&
                  pread(sd, orig, ent::kPiece, (off_t)so) == (ssize_t)ent::kPiece;
#ifdef __linux__
        if (sd >= 0) posix_fadvise(sd, (off_t)so, ent::kPiece, POSIX_FADV_DONTNEED);  // leave the page cache as it was
#endif
        ok = ok && stblcrc::crc32c(0, blob, x.bytes) == x.crc_blob && stblcrc::crc32c(0, orig, ent::kPiece) == x.crc_orig;
        if (ok && x.flags & 1) {
            ok = x.bytes == ent::kPiece && !memcmp(blob, orig, ent::kPiece), as_is++;
        } else if (ok) {
            ent::PieceHdr h;
            ok = ent::header(blob, x.bytes, h) && h.table / ns == lo && h.table < tabs.size() && h.n == ent::kPiece && h.crc == x.crc_orig;
            if (ok) {
                // sub-blocks over 1 .. T threads, timed on the first pieces; the last pass (T threads) is the one compared
                for (int t = 1; t <= T; t++) {
                    if (timed >= 64 && t < T) continue;
                    memset(out.data(), 0, out.size());
                    std::atomic<int> next{0};
                    const double t0 = now();
                    std::vector<std::thread> th;
                    for (int w = 1; w < t; w++)
                        th.emplace_back([&, w] {
                            for (int sb; (sb = next++) < h.nsub;) ent::decode_sub(blob, h, tabs[h.table], sb, out.data(), tmp[w].data());
                        });
                    for (int sb; (sb = next++) < h.nsub;) ent::decode_sub(blob, h, tabs[h.table], sb, out.data(), tmp[0].data());
                    for (auto &z : th) z.join();
                    if (timed < 64) tsum[t] += now() - t0;
                }
                timed++, coded++;
                ok = !memcmp(out.data(), orig, ent::kPiece);
            }
        }
        checked++;
        if (!ok && differ++ < 8) printf("DIFFERS: layer %d expert %llu piece %llu\n", lays[lo].L, (unsigned long long)e, (unsigned long long)j);
    }
    printf("checked %llu pieces (%llu coded, %llu as is): %llu differ\n", (unsigned long long)checked, (unsigned long long)coded,
           (unsigned long long)as_is, (unsigned long long)differ);
    if (timed) {
        printf("decode one 2 MiB piece (mean of %llu, thread start included), ms by threads:", (unsigned long long)std::min<uint64_t>(timed, 64));
        for (int t = 1; t <= T; t++) printf(" %d:%.3f", t, tsum[t] / std::min<uint64_t>(timed, 64) * 1e3);
        printf("\n");
    }
    for (const Lay &l : lays) {
        struct stat st;
        uint64_t data = 0;
        for (uint64_t k = 0; k < E * PE; k++) data += ((uint64_t)idx[l.ord * E * PE + k].bytes + 4095) / 4096 * 4096;
        if (!stat((dir + "/" + l.file).c_str(), &st))
            printf("layer %d %s: logical %llu, coded on the drive %llu, allocated %llu (%.4f of coded)\n", l.L, l.file.c_str(),
                   (unsigned long long)st.st_size, (unsigned long long)data, (unsigned long long)st.st_blocks * 512, st.st_blocks * 512.0 / data);
    }
    return differ != 0;
}
