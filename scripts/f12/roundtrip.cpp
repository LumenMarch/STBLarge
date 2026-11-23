// The f12 encoding without a GPU (stbl/core/f12_format.h): every matrix encoded, decoded and compared with its BF16 bits,
// and the block's layout compared with the layout the GPU kernel was checked on (scripts/lossless/gpu_f12.cu's pack_f12,
// copied below: its dense bytes, its per-row bases, and each (row, thread) escape list against the row records' cursors).
// Synthetic matrices (escape-heavy rows, a thread whose every value escapes, zeros, subnormals, Inf, NaN, windows at both
// ends) and, given as arguments, files of raw BF16 matrices (3072 x 1536 or 1536 x 1536 by size).
//   build: c++ -O2 -std=c++17 -I stbl scripts/f12/roundtrip.cpp -o roundtrip      usage: roundtrip [FILE.bf16 ...]
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "core/f12_format.h"

// gpu_f12.cu's pack_f12 (the host part, unchanged but for the types)
static size_t pack_f12(const std::vector<uint16_t> &w, int R, int K, std::vector<uint8_t> &pk, std::vector<uint8_t> &base,
                       std::vector<uint32_t> &rp, std::vector<uint32_t> &ex, std::vector<uint32_t> &lp, std::vector<uint16_t> &lv) {
    auto ex8 = [](uint16_t v) { return (v >> 7) & 0xff; };
    pk.assign((size_t)R * K * 3 / 2, 0), base.resize(R), rp.assign(R + 1, 0), ex.clear(), lp.assign((size_t)R * 8 + 1, 0), lv.clear();
    for (int r = 0; r < R; r++) {
        const uint16_t *v = w.data() + (size_t)r * K;
        int h[256] = {0};
        for (int c = 0; c < K; c++) h[ex8(v[c])]++;
        int best = -1, bb = 0, sum = 0;
        for (int e = 0; e < 15; e++) sum += h[e];
        for (int b0 = 0;; b0++) {
            if (sum > best) best = sum, bb = b0;
            if (b0 + 15 >= 256) break;
            sum += h[b0 + 15] - h[b0];
        }
        base[r] = (uint8_t)bb;
        uint8_t *row = pk.data() + (size_t)r * K * 3 / 2;
        for (int c = 0; c < K; c++) {
            const int s = c / 512, t = (c % 512) / 32, j = (c % 32) / 4, mm = c % 4;
            int id = ex8(v[c]) - bb;
            if (id < 0 || id > 14) id = 15, ex.push_back((uint32_t)c << 16 | v[c]);
            uint8_t *seg = row + (size_t)s * 768;
            seg[((t / 4) * 8 + j) * 16 + (t % 4) * 4 + mm] = (uint8_t)(((v[c] >> 8) & 0x80) | (v[c] & 0x7f));
            const int qn = (t % 8) * 4 + mm;
            seg[512 + ((t / 8) * 8 + j) * 16 + qn / 2] |= (uint8_t)(id << (4 * (qn & 1)));
        }
        rp[r + 1] = (uint32_t)ex.size();
        for (int j = 0; j < 8; j++) {
            for (uint32_t i = rp[r]; i < rp[r + 1]; i++)
                if ((int)((ex[i] >> 16) % 32) / 4 == j) lv.push_back((uint16_t)(ex[i] & 0xffffu));
            lp[(size_t)r * 8 + j + 1] = (uint32_t)lv.size();
        }
    }
    return ex.size();
}

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
    rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
    return (uint32_t)(rs >> 32);
}

static int fails = 0;

// One matrix through encode -> decode (with an offset into the escape list) and against pack_f12.
static void check(const char *name, const std::vector<uint16_t> &w, int rows, int k) {
    std::vector<uint8_t> blk(f12::block_bytes(rows, k));
    std::vector<uint16_t> esc;
    const uint64_t first = 1000003;  // a block placed after other matrices' escapes
    bool ok = f12::encode(w.data(), rows, k, blk.data(), esc, 0) && f12::rebase(blk.data(), rows, k, first);
    std::vector<uint16_t> out((size_t)rows * k, 0xdead);
    ok = ok && f12::decode(blk.data(), rows, k, esc.data(), first, esc.size(), out.data());
    const bool same = ok && !memcmp(out.data(), w.data(), w.size() * 2);
    // the GPU-checked layout
    std::vector<uint8_t> pk, base;
    std::vector<uint32_t> rp, ex, lp;
    std::vector<uint16_t> lv;
    pack_f12(w, rows, k, pk, base, rp, ex, lp, lv);
    bool lay = !memcmp(pk.data(), blk.data(), pk.size()) && lv == esc;
    const f12::RowRec *rec = (const f12::RowRec *)(blk.data() + f12::dense_bytes(rows, k));
    for (int r = 0; lay && r < rows; r++) {
        uint64_t cur = rec[r].start - first;
        lay = rec[r].base == base[r];
        for (int j = 0; j < 8 && lay; j++) {
            lay = cur == lp[(size_t)r * 8 + j];
            if (j < 7) cur += rec[r].cnt[j];
        }
        lay = lay && cur + 0 <= lp[(size_t)r * 8 + 8];
    }
    for (uint64_t b = f12::dense_bytes(rows, k) + (uint64_t)rows * f12::kRec; b < blk.size(); b++) lay = lay && !blk[b];
    printf("%-34s %4d x %4d  block %9zu B (%.4f of BF16)  escapes %8zu (%.2e)  round trip %s  layout %s\n", name, rows, k, blk.size(),
           blk.size() / (2.0 * w.size()), esc.size(), esc.size() / (double)w.size(), same ? "same" : "DIFFERS", lay ? "same" : "DIFFERS");
    fails += !same || !lay;
}

static uint16_t bf(int sign, int ex, int man) { return (uint16_t)(sign << 15 | (ex & 0xff) << 7 | (man & 0x7f)); }

int main(int argc, char **argv) {
    f12::crc32c(0, "", 0);
    const int R = 64, K = 1536;
    std::vector<uint16_t> w((size_t)R * K);
    // weights-like: exponents 118 +- a few
    for (auto &v : w) v = bf(rnd() & 1, 118 + (int)(rnd() % 9) - (rnd() % 9 == 0 ? 12 : 0), rnd());
    check("weights-like", w, R, K);
    // every row spread over all 256 exponents: at least 241 / 256 of a row escapes
    for (size_t i = 0; i < w.size(); i++) w[i] = bf(rnd() & 1, (int)(rnd() % 256), rnd());
    check("all exponents", w, R, K);
    // thread 3 of every row escapes on each of its 192 values; the others in the window
    for (int r = 0; r < R; r++)
        for (int c = 0; c < K; c++) w[(size_t)r * K + c] = (c % 32) / 4 == 3 ? bf(1, 200 + (int)(rnd() % 50), rnd()) : bf(0, 120 + (int)(rnd() % 3), rnd());
    check("one thread all escapes", w, R, K);
    // zeros, -0, subnormals, Inf, NaN among weights-like values
    for (size_t i = 0; i < w.size(); i++) {
        const uint32_t u = rnd() % 16;
        w[i] = u == 0 ? 0x0000 : u == 1 ? 0x8000 : u == 2 ? (uint16_t)(1 + rnd() % 127) : u == 3 ? 0x7f80 : u == 4 ? 0xff80
             : u == 5 ? (uint16_t)(0x7fc0 | (rnd() % 64)) : u == 6 ? 0xffff : bf(rnd() & 1, 120 + (int)(rnd() % 5), rnd());
    }
    check("zeros, subnormals, Inf, NaN", w, R, K);
    // windows at both ends of the exponent range
    for (int r = 0; r < R; r++)
        for (int c = 0; c < K; c++) w[(size_t)r * K + c] = r % 2 ? bf(rnd() & 1, 241 + (int)(rnd() % 15), rnd()) : bf(rnd() & 1, (int)(rnd() % 15), rnd());
    check("windows at 0 and 241", w, R, K);
    // other covered shapes
    std::vector<uint16_t> w2((size_t)8 * 2048 / 2 * 2);
    for (auto &v : w2) v = bf(rnd() & 1, 118 + (int)(rnd() % 9), rnd());
    check("8 x 1024", std::vector<uint16_t>(w2.begin(), w2.begin() + 8 * 1024), 8, 1024);
    check("4 x 512", std::vector<uint16_t>(w2.begin(), w2.begin() + 4 * 512), 4, 512);
    {  // shapes it refuses
        std::vector<uint8_t> b(1 << 20);
        std::vector<uint16_t> e;
        const bool bad = f12::encode(w.data(), 6, 512, b.data(), e, 0) || f12::encode(w.data(), 4, 500, b.data(), e, 0) ||
                         f12::encode(w.data(), 4, 2048 + 512, b.data(), e, 0);
        printf("refused shapes (6 x 512, 4 x 500, 4 x 2560): %s\n", bad ? "NOT REFUSED" : "refused");
        fails += bad;
    }
    for (int a = 1; a < argc; a++) {  // real matrices
        FILE *f = fopen(argv[a], "rb");
        if (!f) return perror(argv[a]), 2;
        fseek(f, 0, SEEK_END);
        const long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        const int rows = n == 3072L * 1536 * 2 ? 3072 : 1536, k = 1536;
        std::vector<uint16_t> m((size_t)n / 2);
        if (fread(m.data(), 1, n, f) != (size_t)n || (size_t)rows * k != m.size()) return fprintf(stderr, "%s: size\n", argv[a]), 2;
        fclose(f);
        const char *s = strrchr(argv[a], '/');
        check(s ? s + 1 : argv[a], m, rows, k);
    }
    printf("%s\n", fails ? "CHECK FAILED" : "all checks passed (bit for bit)");
    return fails ? 1 : 0;
}
