// core/ent_format.h round trips (STBL_ENT, no GPU): code -> decode gives back every byte, whole pieces and sub-blocks in any
// order over several threads, on synthetic FP8 data of every kind and on real expert matrices given as files.
//   build: c++ -O2 -std=c++17 -pthread -I stbl scripts/ent/roundtrip.cpp -o roundtrip
//   roundtrip [FILE[@OFFSET:BYTES]...]   FILE: raw FP8 bytes, or BYTES of it at OFFSET (one expert matrix in a shard; the page
//                         cache it brings in is dropped); prints a line per case, exit 0 when all round trips are identical and
//                         the malformed headers are refused.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/crc32c.h"
#include "core/ent_format.h"

static int fails = 0;
static std::mt19937_64 rng(12345);

static uint8_t to_e4m3(float x) {  // round to nearest even, saturating at 448 (the checkpoint's FP8 never holds NaN; tests add it)
    const uint8_t s = std::signbit(x) ? 0x80 : 0;
    float a = std::fabs(x);
    if (a >= 448.f) return s | 0x7e;
    uint8_t best = 0;
    float bd = 1e30f;
    for (int c = 0; c < 0x7f; c++) {  // the 127 finite magnitudes
        const int e = c >> 3, m = c & 7;
        const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
        const float d = std::fabs(v - a);
        if (d < bd || (d == bd && !(c & 1))) bd = d, best = (uint8_t)c;
    }
    return s | best;
}

static bool roundtrip(const char *what, const std::vector<uint8_t> &v, const ent::Table *tabs, int ntab, int id, int threads) {
    const uint64_t n = v.size();
    if (!ent::piece_codable(n)) {
        printf("%-48s not codable (n %llu): stored as is\n", what, (unsigned long long)n);
        return true;
    }
    std::vector<uint8_t> c(ent::max_coded(n)), out(n, 0xa5), tmp(ent::kSubVals + 16);
    const uint32_t crc = stblcrc::crc32c(0, v.data(), n);
    const uint64_t z = ent::encode(v.data(), n, tabs[id], (uint16_t)id, crc, c.data());
    ent::PieceHdr h;
    bool ok = ent::header(c.data(), z, h) && h.crc == crc && ent::decode(c.data(), z, tabs, ntab, out.data(), tmp.data()) && out == v;
    // sub-blocks in a shuffled order over threads (as the decode threads share a piece)
    std::vector<uint8_t> out2(n, 0x5a);
    if (ok) {
        std::vector<int> order(h.nsub);
        for (int i = 0; i < h.nsub; i++) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < threads; t++)
            th.emplace_back([&] {
                std::vector<uint8_t> tm(ent::kSubVals + 16);
                for (int i; (i = next++) < h.nsub;) ent::decode_sub(c.data(), h, tabs[h.table], order[i], out2.data(), tm.data());
            });
        for (auto &x : th) x.join();
        ok = out2 == v && stblcrc::crc32c(0, out2.data(), n) == crc;
    }
    printf("%-48s n %8llu coded %8llu (%.4f) threads %d %s\n", what, (unsigned long long)n, (unsigned long long)z, (double)z / n, threads,
           ok ? "identical" : "DIFFERS");
    fails += !ok;
    return ok;
}

static ent::Table table_for(const std::vector<uint8_t> &v) {
    uint64_t cnt[16] = {};
    ent::count(v.data(), v.size(), cnt);
    uint8_t len[16];
    ent::build_lengths(cnt, len);
    ent::Table t;
    if (!ent::build_table(len, t)) printf("build_table refused lengths from build_lengths\n"), fails++;
    return t;
}

int main(int argc, char **argv) {
    // CRC32C: the instruction path against the table
    {
        std::vector<uint8_t> b(100003);
        for (auto &x : b) x = (uint8_t)rng();
        const bool ok = stblcrc::crc32c(0, b.data(), b.size()) == stblcrc::crc32c_table(0, b.data(), b.size()) &&
                        stblcrc::crc32c(0, "123456789", 9) == 0xe3069283u;
        printf("%-48s %s\n", "crc32c: instruction = table, check value", ok ? "ok" : "FAIL");
        fails += !ok;
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    auto gauss = [&](uint64_t n, float sd) {
        std::vector<uint8_t> v(n);
        for (auto &x : v) {
            float g = nd(rng) * sd;
            if (rng() % 10000 == 0) g *= 40;
            x = to_e4m3(g);
        }
        return v;
    };
    const uint64_t P = ent::kPiece;
    std::vector<std::pair<std::string, std::vector<uint8_t>>> cases;
    cases.push_back({"gaussian (weights-like) 2 MiB", gauss(P, 30.f)});
    cases.push_back({"gaussian, small scale 2 MiB", gauss(P, 0.02f)});
    {
        std::vector<uint8_t> v(P);
        for (auto &x : v) x = (uint8_t)rng();  // every byte, NaN patterns 0x7f / 0xff included
        cases.push_back({"uniform bytes (all 16 exponents, NaN)", v});
    }
    cases.push_back({"all zero", std::vector<uint8_t>(P, 0)});
    cases.push_back({"all 0x80 (-0)", std::vector<uint8_t>(P, 0x80)});
    {
        std::vector<uint8_t> v(P);
        for (auto &x : v) x = (uint8_t)(0x38 | (rng() & 0x87));  // one exponent
        cases.push_back({"one exponent", v});
    }
    {
        std::vector<uint8_t> v(P);  // exponent e with probability 2^-(e+1): code lengths up to the cap
        for (auto &x : v) {
            int e = 0;
            while (e < 15 && (rng() & 1)) e++;
            x = (uint8_t)((rng() & 0x87) | e << 3);
        }
        cases.push_back({"geometric exponents (lengths at the cap)", v});
    }
    cases.push_back({"short piece 64 values", gauss(64, 30.f)});
    cases.push_back({"piece 65536 + 64 values", gauss(ent::kSubVals + 64, 30.f)});
    cases.push_back({"piece 1.5 MiB", gauss(P * 3 / 4, 30.f)});
    cases.push_back({"not a multiple of 64 (stored as is)", gauss(1000, 30.f)});
    for (int a = 1; a < argc; a++) {
        std::string path = argv[a];
        unsigned long long off = 0, len = ~0ull;
        const size_t at = path.rfind('@');
        if (at != std::string::npos && sscanf(path.c_str() + at + 1, "%llu:%llu", &off, &len) == 2) path.resize(at);
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            printf("cannot open %s\n", path.c_str());
            fails++;
            continue;
        }
        std::vector<uint8_t> all;
        uint8_t buf[1 << 16];
        for (ssize_t k; all.size() < len && (k = pread(fd, buf, (size_t)std::min<unsigned long long>(sizeof buf, len - all.size()), (off_t)(off + all.size()))) > 0;)
            all.insert(all.end(), buf, buf + k);
#ifdef __linux__
        posix_fadvise(fd, (off_t)off, (off_t)all.size(), POSIX_FADV_DONTNEED);
#endif
        close(fd);
        if (len != ~0ull && all.size() != len) {
            printf("short read %s\n", argv[a]);
            fails++;
            continue;
        }
        for (uint64_t o = 0; o < all.size(); o += P) {
            const uint64_t k = std::min<uint64_t>(P, all.size() - o);
            cases.push_back({path.substr(path.rfind('/') + 1).substr(0, 18) + "@" + std::to_string(off) + " p" + std::to_string(o / P),
                             std::vector<uint8_t>(all.begin() + o, all.begin() + o + k)});
        }
    }
    // each case with its own table, and with the first case's table (a table from other data codes any piece)
    std::vector<ent::Table> tabs;
    for (auto &c : cases) tabs.push_back(table_for(c.second));
    uint64_t coded = 0, raw = 0;
    for (size_t i = 0; i < cases.size(); i++) {
        for (int th : {1, 3, 8}) roundtrip(cases[i].first.c_str(), cases[i].second, tabs.data(), (int)tabs.size(), (int)i, th);
        roundtrip((cases[i].first + " / table 0").c_str(), cases[i].second, tabs.data(), (int)tabs.size(), 0, 4);
        if (i >= 11 && ent::piece_codable(cases[i].second.size())) {  // the real files: the ratio in all
            std::vector<uint8_t> c(ent::max_coded(cases[i].second.size()));
            coded += ent::encode(cases[i].second.data(), cases[i].second.size(), tabs[i], 0, 0, c.data()), raw += cases[i].second.size();
        }
    }
    if (raw) printf("real files: %.4f of their bytes (own table per piece)\n", (double)coded / raw);
    // malformed pieces are refused
    {
        const auto &v = cases[0].second;
        std::vector<uint8_t> c(ent::max_coded(v.size())), out(v.size()), tmp(ent::kSubVals + 16);
        const uint64_t z = ent::encode(v.data(), v.size(), tabs[0], 0, 0, c.data());
        ent::PieceHdr h;
        int refused = 0, tries = 0;
        auto bad = [&](std::vector<uint8_t> d, uint64_t len) { tries++, refused += !ent::header(d.data(), len, h); };
        bad(c, z - 1);  // truncated
        { auto d = c; d[0] ^= 1; bad(d, z); }  // magic
        { auto d = c; ((ent::PieceHdr *)d.data())->n += 64; bad(d, z); }  // count
        { auto d = c; ((ent::PieceHdr *)d.data())->off[3] += 1; bad(d, z); }  // an offset
        { auto d = c; uint32_t *ln = (uint32_t *)(d.data() + ((ent::PieceHdr *)d.data())->off[5]); ln[2] += 1; bad(d, z); }  // a stream length
        const bool tab = !ent::decode(c.data(), z, tabs.data(), 0, out.data(), tmp.data());  // a table outside the list
        printf("%-48s %d of %d refused, unknown table %s\n", "malformed headers", refused, tries, tab ? "refused" : "ACCEPTED");
        fails += refused != tries || !tab;
    }
    {
        const uint8_t bad1[16] = {0}, bad2[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        ent::Table t;
        const bool ok = !ent::build_table(bad1, t) && !ent::build_table(bad2, t);
        printf("%-48s %s\n", "build_table refuses lengths that are not a code", ok ? "ok" : "FAIL");
        fails += !ok;
    }
    printf("%s\n", fails ? "FAILED" : "all identical");
    return fails != 0;
}
