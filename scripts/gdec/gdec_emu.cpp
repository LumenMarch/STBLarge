// STBL_GDEC on the host, no GPU: stbl/gdec.cu's kernel work on x64 pieces (gdec_kx's block-task loop and x_warp_fp8, i.e.
// core/gdec_core.h's x_init / x_dec / x_put for each of a piece's 64 warp tasks x 32 lanes, with the tables of core/gdec_gt.h)
// against the CPU decode (core/entx_format.h's entx::decode, the engine's x64 decoder, stbl/gdec_cpu.cpp; NEON on arm64) and the
// original bytes, byte for byte, on pieces coded with entx::encode (the converter's encoder, with each matrix's 7-bit side data).
// Also the kernel's stride over blocks (every warp task of a launch run exactly once, for each block shape, piece count and block
// count), and negative cases (a wrong table, a flipped code bit: the decode must differ). Code tables: a tables.bin of the
// converter (16 code lengths each; the real GLM ones when given) plus synthetic ones.
//   gdec_emu [TABLES_BIN]      prints a line per check, exits 1 on any failure
//   build: c++ -O2 -std=c++17 -I<repo>/stbl scripts/gdec/gdec_emu.cpp -o gdec_emu
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "core/ent_format.h"
#include "core/entx_fast.h"
#include "core/entx_format.h"
#include "core/gdec_core.h"
#include "core/gdec_gt.h"

namespace {

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint64_t rnd() {
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return g_rng;
}

// 2 MiB of FP8 bytes: exponents drawn as the code expects them (P(s) ~ 2^-len[s]), sign and mantissa random; kind 1: edge bytes
// mixed in (0x00, 0x80, NaN 0x7f / 0xff, the largest exponents); kind 2: a single exponent; kind 3: all zero.
void piece(const uint8_t *len, int kind, std::vector<uint8_t> &v) {
    v.resize(ent::kPiece);
    uint32_t cum[17] = {0};
    for (int s = 0; s < 16; s++) cum[s + 1] = cum[s] + (1u << (ent::kMaxLen - len[s]));
    const int one = (int)(rnd() % 16);
    for (size_t i = 0; i < v.size(); i++) {
        const uint64_t r = rnd();
        int e = 0;
        const uint32_t u = (uint32_t)(r >> 40) % cum[16];
        while (cum[e + 1] <= u) e++;
        uint8_t b = (uint8_t)((r & 1) << 7 | e << 3 | ((r >> 1) & 7));
        if (kind == 1 && (r >> 20) % 61 == 0) {
            const uint8_t edge[6] = {0x00, 0x80, 0x7f, 0xff, 0x78, 0xf8};
            b = edge[(r >> 8) % 6];
        }
        if (kind == 2) b = (uint8_t)((r & 1) << 7 | one << 3 | ((r >> 1) & 7));
        if (kind == 3) b = 0;
        v[i] = b;
    }
}

// stbl/gdec.cu's x_warp_fp8<64> and gdec_kx<TPB>'s loop on the host: block b of `blocks`, the block tasks u = b, b + blocks, ..;
// each warp w of the block runs warp task (u % CH) W + w of piece u / CH. `seen` (if given) counts each (piece, task).
void emu_launch(int tpb, int blocks, const std::vector<const uint8_t *> &in, const std::vector<uint8_t *> &out, const std::vector<uint32_t> &tab,
                const std::vector<uint32_t> &lgk, const std::vector<uint32_t> &gt, std::vector<int> *seen = nullptr) {
    constexpr int kS = 64;
    const int W = tpb / 32, CH = kS / W, n = (int)in.size();
    for (int b = 0; b < blocks; b++)
        for (int u = b; u < n * CH; u += blocks) {
            const int p = u / CH;
            for (int w = 0; w < W; w++) {
                const uint32_t part = (uint32_t)(u % CH) * W + w;
                if (seen) {
                    (*seen)[p * kS + part]++;
                    continue;
                }
                for (uint32_t lane = 0; lane < 32; lane++) {
                    gd::PieceDesc d{};
                    d.in = in[p], d.out = out[p], d.lgk = lgk[p];
                    constexpr uint32_t G = gd::kSub / kS / 32;
                    gd::XLane x;
                    gd::x_init<kS>(x, d, part, lane);
                    for (uint32_t g = 0; g < G; g++) {
                        uint32_t rw[4], fw[8], cb = 0;
                        gd::x_dec<kS, 0>(x, d, gt.data() + (size_t)tab[p] * 2048, g, rw, fw, cb);
                        gd::x_put<0>(x, d, rw, fw, cb, 0, 0);
                    }
                }
            }
        }
}

}  // namespace

int main(int argc, char **argv) {
    int fail = 0;
    // stride over blocks: the launch shapes the engine uses (threads 256 / 512 / 1024, pieces 1..64, blocks min(block tasks, 1..48))
    int sn = 0, sbad = 0;
    for (int tpb : {256, 512, 1024})
        for (int sms = 1; sms <= 48; sms++)
            for (int n = 1; n <= 64; n++) {
                std::vector<int> seen(n * 64, 0);
                std::vector<const uint8_t *> in(n, nullptr);
                std::vector<uint8_t *> o(n, nullptr);
                std::vector<uint32_t> tb(n, 0), lg(n, 11), none;
                const int tasks = n * (64 / (tpb / 32));
                emu_launch(tpb, std::min(tasks, sms), in, o, tb, lg, none, &seen);
                bool ok = true;
                for (int x : seen) ok &= x == 1;
                sn++, sbad += !ok;
            }
    printf("STRIDE %d launch shapes, %d with a warp task not run exactly once\n", sn, sbad);
    fail |= sbad != 0;
    // the code tables
    std::vector<std::vector<uint8_t>> lens;
    std::string src = "synthetic";
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) return fprintf(stderr, "cannot read %s\n", argv[1]), 2;
        uint8_t l[16];
        while (fread(l, 1, 16, f) == 16) lens.emplace_back(l, l + 16);
        fclose(f);
        src = argv[1];
    }
    const size_t nreal = lens.size();
    for (int k = 0; k < 8; k++) {  // synthetic: counts from a few shapes, the converter's length rule
        uint64_t c[16];
        for (int s = 0; s < 16; s++) c[s] = k == 0 ? 1000 : k == 1 ? (s == 7 ? 1u << 30 : 1) : (uint64_t)(rnd() % (1u << (4 + 3 * (k % 5)))) + (s == 6 + k % 3) * (1u << 24);
        std::vector<uint8_t> l(16);
        ent::build_lengths(c, l.data());
        lens.push_back(l);
    }
    std::vector<ent::Table> tabs(lens.size());
    std::vector<uint32_t> gt(lens.size() * 2048);
    for (size_t t = 0; t < lens.size(); t++) {
        if (!ent::build_table(lens[t].data(), tabs[t])) return fprintf(stderr, "table %zu: not a code\n", t), 2;
        gdec_build_gt(tabs[t], gt.data() + t * 2048);
    }
    printf("TABLES %zu from %s + %zu synthetic\n", nreal, src.c_str(), lens.size() - nreal);
    // pieces: every table with a GLM-like piece (rows of 4096 and of 2048 in turn), the first 8 tables and the synthetic ones with
    // each edge kind; each piece is a matrix of its own (v0 0) for the side data
    std::vector<std::vector<uint8_t>> raw, coded;
    std::vector<uint32_t> ptab, plgk, pnr;
    std::vector<uint64_t> pbytes;
    std::vector<uint8_t> v, buf(2 * entx::kVals);
    for (size_t t = 0; t < lens.size(); t++)
        for (int kind = 0; kind < (t < 8 || t >= nreal ? 4 : 1); kind++) {
            piece(lens[t].data(), kind, v);
            const uint32_t lgk = (t + kind) % 2 ? 11 : 12, k = 1u << lgk, rows = entx::kVals / k;
            std::vector<uint8_t> mbase;
            std::vector<uint32_t> mcum;
            entx::side(v.data(), rows, k, mbase, mcum);
            const uint64_t nb = entx::encode(v.data(), tabs[t], (uint16_t)t, 0, 64, buf.data(), 0, lgk, mbase.data(), mcum.data());
            if (!nb || nb > ent::kPiece - ent::kAlign) continue;  // stored as is by the converter (not a coded piece)
            std::vector<uint8_t> c(ent::kPiece + 2 * ent::kAlign);
            memcpy(c.data(), buf.data(), nb);
            for (size_t i = nb; i < c.size(); i++) c[i] = (uint8_t)(0xa5 ^ i);  // the stage past the coded bytes
            raw.push_back(v), coded.push_back(c), ptab.push_back((uint32_t)t), plgk.push_back(lgk), pnr.push_back(entx::kSub >> lgk), pbytes.push_back(nb);
        }
    int bad = 0, cpu_bad = 0, hdr_bad = 0, xdec_bad = 0;
    std::vector<uint8_t> want(ent::kPiece), tmp(entx::kSub + 16);
    std::vector<std::vector<uint8_t>> out(raw.size(), std::vector<uint8_t>(ent::kPiece));
    int shape = 0;
    for (size_t p0 = 0; p0 < raw.size(); p0 += 7, shape++) {  // launches of 7 pieces, the shapes in turn
        const int tpb = shape % 3 == 0 ? 256 : shape % 3 == 1 ? 512 : 1024, sms = 1 + shape * 5 % 48;
        std::vector<const uint8_t *> in;
        std::vector<uint8_t *> o;
        std::vector<uint32_t> tb, lg;
        for (size_t p = p0; p < raw.size() && p < p0 + 7; p++) {
            ent::PieceHdr h;
            if (!entx::header(coded[p].data(), pbytes[p], 64, pnr[p], h) || h.n != ent::kPiece || h.nsub != 32 || h.table != ptab[p]) hdr_bad++;
            in.push_back(coded[p].data()), o.push_back(out[p].data()), tb.push_back(h.table), lg.push_back(plgk[p]);
        }
        const int tasks = (int)in.size() * (64 / (tpb / 32));
        emu_launch(tpb, std::min(tasks, sms), in, o, tb, lg, gt);
    }
    for (size_t p = 0; p < raw.size(); p++) {
        const bool cpu = entx::decode(coded[p].data(), pbytes[p], 64, pnr[p], tabs.data(), (int)tabs.size(), want.data(), tmp.data());
        cpu_bad += !cpu || memcmp(want.data(), raw[p].data(), ent::kPiece);
        bad += memcmp(out[p].data(), want.data(), ent::kPiece) != 0;
        ent::PieceHdr h;  // STBL_GDEC_XDEC's variants (core/entx_fast.h), the output pre-filled
        for (int v = 1; v < 4 && entx::header(coded[p].data(), pbytes[p], 64, pnr[p], h); v++) {
            memset(want.data(), 0xa5 ^ v, ent::kPiece);
            for (int u = 0; u < 32; u++) entxf::decode_unit(coded[p].data(), h, tabs[h.table], 64, pnr[p], u, want.data(), tmp.data(), v & 1, v & 2);
            xdec_bad += memcmp(want.data(), raw[p].data(), ent::kPiece) != 0;
        }
    }
    printf("EMU %zu x64 pieces: kernel work vs CPU decode differ %d; CPU decode vs the original bytes differ %d; headers refused %d\n", raw.size(), bad,
           cpu_bad, hdr_bad);
    printf("XDEC %zu x64 pieces x 3 variants (tail, join, both): vs the original bytes differ %d\n", raw.size(), xdec_bad);
    fail |= bad || cpu_bad || hdr_bad || xdec_bad || raw.empty();
    // negative cases: the decode must differ
    {
        std::vector<uint8_t> o(ent::kPiece), c = coded[0];
        size_t other = 0;
        while (other < lens.size() && lens[other] == lens[ptab[0]]) other++;
        emu_launch(512, 4, {c.data()}, {o.data()}, {(uint32_t)other}, {plgk[0]}, gt);
        const bool n1 = other < lens.size() && memcmp(o.data(), raw[0].data(), ent::kPiece) != 0;
        ent::PieceHdr h;
        entx::header(c.data(), pbytes[0], 64, pnr[0], h);
        c[h.off[0] + 4 * 64 + 4 + pnr[0] + 100] ^= 0x10;  // a code bit in sub-block 0's first stream
        emu_launch(512, 4, {c.data()}, {o.data()}, {ptab[0]}, {plgk[0]}, gt);
        const bool n2 = memcmp(o.data(), raw[0].data(), ent::kPiece) != 0;
        printf("NEG wrong table detected %d, flipped code bit detected %d\n", (int)n1, (int)n2);
        fail |= !n1 || !n2;
    }
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
