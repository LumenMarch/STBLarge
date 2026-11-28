// STBL_GDEC_P7 on the host, no GPU (notes scripts/glm/gdec-1127/设计-7位缓存-修订-2026-11-28.md §5 step 1): the 7-bit cache form
// (core/p7_format.h format 1) written by the two landings and read back by the expert kernel, each against core/p7_format.h's
// reference encoder (p7::encode_rows) and the original FP8 bytes, byte for byte:
//   ROUND  p7::encode_rows / decode_rows round trip on edge matrices: every byte value, rows whose window base is 0 and 9, a row of
//          escapes only, a row without escapes, NaN / zero / the largest exponents;
//   GPU    stbl/gdec.cu's gdec_kx7 work (core/gdec_core.h x_init / x_dec<64, 1> / x_put<1>, the warp's escape prefix by lanes) on the
//          x64 pieces of whole matrices (4 pieces each, v0 = 2 Mi i: escapes carried across pieces by the headers' esc0);
//   PACK   stbl/gdec.cu's p7c_pack work (core/p7c_core.h t_init / t_group, then x_put<1>) from the FP8 bytes and the coded headers;
//   KERN   stbl/p7c.cu's staging rebuild (k_fp8b_p7c_cols's p7_lane: the 32 bytes of a lane's chunk from nibbles, indices, the row's
//          base and the escapes before it) for every (row, block, chunk): the original bytes;
//   ECAP   stbl/gdec_cpu.cpp's stbl_p7c_tail_escapes (the load's count: the last piece's header and last sub-block only, the bytes
//          between overwritten) equals each matrix's escapes; p7c::lay's arrays in order, 16-aligned;
//   RAW    a piece stored as is (gdec_land's CPU path: stbl_p7c_encode_piece after the escapes through the piece before, counted as
//          the load does: stbl_p7c_tail_escapes on a coded piece, stbl_p7c_count_piece on one stored as is) in place of piece 1 / 2;
//   THRU   stbl_p7c_through (the load's count through a piece, pieces stored as is counted from their bytes) on a file of the matrix
//          with pieces 1 and 2 stored as is: through piece i = the escapes of pieces 0 .. i;
//   NEG    a row base one off, an escape prefix one off, a flipped index bit: must differ.
//   p7c_test                prints a line per check, exits 1 on any failure
//   build: c++ -O2 -std=c++17 -pthread -I<repo>/stbl scripts/gdec/p7c_test.cpp stbl/gdec_cpu.cpp -o p7c_test
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>

#include <algorithm>
#include <vector>

#include "core/ent_format.h"
#include "core/gdec_api.h"
#include "core/entx_format.h"
#include "core/gdec_core.h"
#include "core/gdec_gt.h"
#include "core/p7_format.h"
#include "core/p7c_core.h"

namespace {

uint64_t g_rng = 0x2545f4914f6cdd1dull;
uint64_t rnd() {
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return g_rng;
}

struct P7 {  // a matrix's 7-bit arrays
    std::vector<uint8_t> codes, base, exc;
    std::vector<uint32_t> rowoff;
    void init(uint32_t rows, uint32_t k, uint32_t ecap) {
        codes.assign((size_t)rows * (k / 128) * 112, 0x5a), base.assign(rows, 0xee), rowoff.assign(rows + 1, 0xdeadbeefu), exc.assign(ecap + 64, 0x33);
    }
    bool same(const P7 &o, uint32_t ne) const {
        return codes == o.codes && base == o.base && rowoff == o.rowoff && !memcmp(exc.data(), o.exc.data(), ne);
    }
};

// A matrix [rows][k] of FP8 bytes; kind 0: GLM-like (most exponents in a window that moves by row), 1: edge bytes mixed in,
// 2: every byte value in turn, 3: rows of special shapes (base 0, base 9, escapes only, no escapes) then GLM-like.
void matrix(uint32_t rows, uint32_t k, int kind, std::vector<uint8_t> &w) {
    w.resize((size_t)rows * k);
    for (uint32_t r = 0; r < rows; r++) {
        const int c = 1 + (int)(rnd() % 12);  // the row's centre exponent
        for (uint32_t i = 0; i < k; i++) {
            const uint64_t x = rnd();
            int e = c + (int)(x % 7) - 3 + ((x >> 8) % 23 == 0 ? (int)((x >> 16) % 15) - 7 : 0);
            e = e < 0 ? 0 : e > 15 ? 15 : e;
            uint8_t b = (uint8_t)((x >> 32 & 1) << 7 | e << 3 | ((x >> 40) & 7));
            if (kind == 1 && (x >> 48) % 29 == 0) {
                const uint8_t edge[8] = {0x00, 0x80, 0x7f, 0xff, 0x78, 0xf8, 0x07, 0x87};
                b = edge[(x >> 52) % 8];
            }
            if (kind == 2) b = (uint8_t)((r * k + i) * 7 + r);
            if (kind == 3 && r < 4) {
                if (r == 0) b = (uint8_t)((x & 0x87) | (x >> 9) % 7 << 3);        // exponents 0..6: base 0, no escapes
                if (r == 1) b = (uint8_t)((x & 0x87) | (9 + (x >> 9) % 7) << 3);  // exponents 9..15: base 9, no escapes
                if (r == 2) b = (uint8_t)((x & 0x87) | ((x >> 9) & 1 ? 0 : 15) << 3);  // only 0 and 15: escapes
                if (r == 3) b = (uint8_t)((x & 0x87) | 4 << 3);                   // one exponent
            }
            w[(size_t)r * k + i] = b;
        }
    }
}

// The kernel's p7_lane on the host: lane (row g8 = lane / 4, chunk ch = lane % 4) of block kb; e0: the row's escapes before the
// block; pre: the escapes in the row's chunks before ch (the kernel's shuffle prefix).
void lane_rebuild(const uint8_t *blk, uint32_t bse, uint32_t e, const uint8_t *exc, int ch, uint8_t *out32) {
    uint32_t nw[4], iw[3];
    memcpy(nw, blk + 16 * ch, 16), memcpy(iw, blk + 64 + 12 * ch, 12);
    for (int i = 0; i < 32; i++) {
        const int p = 3 * i;
        uint32_t v = iw[p >> 5] >> (p & 31);
        if ((p & 31) > 29) v |= iw[(p >> 5) + 1] << (32 - (p & 31));
        const uint32_t idx = v & 7, n = (nw[i >> 3] >> (4 * (i & 7))) & 15u;
        out32[i] = idx == 7u ? exc[e++] : (uint8_t)((n >> 3) << 7 | ((bse + idx) & 15u) << 3 | (n & 7u));
    }
}
uint32_t chunk_escapes(const uint8_t *blk, int ch) {
    uint32_t c = 0;
    for (int i = 0; i < 32; i++) c += p7::idx_at(blk, 32 * ch + i) == 7;
    return c;
}

// A warp task's 32 lanes in lock step (the kernels' x_warp<64, 1>): per step every lane's group, the escapes' exclusive prefix
// over the lanes, then the stores. gpu: decode the streams (gt), else transcode from fp8.
void warp(const gd::PieceDesc &d, const uint32_t *gt, const uint8_t *fp8, uint32_t part, bool gpu) {
    constexpr int S = 64;
    constexpr uint32_t G = gd::kSub / S / 32;
    gd::XLane x[32];
    for (uint32_t l = 0; l < 32; l++) {
        if (gpu) gd::x_init<S>(x[l], d, part, l);
        else p7c::t_init<S>(x[l], d.in, part, l);
    }
    uint32_t ne = x[0].ne0;
    for (uint32_t g = 0; g < G; g++) {
        uint32_t rw[32][4], fw[32][8], cb[32], n[32];
        for (uint32_t l = 0; l < 32; l++) n[l] = gpu ? gd::x_dec<S, 1>(x[l], d, gt, g, rw[l], fw[l], cb[l]) : p7c::t_group(x[l], fp8, d.lgk, rw[l], fw[l], cb[l]);
        uint32_t pre = 0;
        for (uint32_t l = 0; l < 32; l++) gd::x_put<1>(x[l], d, rw[l], fw[l], cb[l], ne + pre, n[l]), pre += n[l];
        ne += pre;
    }
}

}  // namespace

int main() {
    int fail = 0;
    // ROUND
    {
        int bad = 0, n = 0;
        for (int kind = 0; kind < 4; kind++)
            for (uint32_t k : {128u, 2048u, 4096u}) {
                const uint32_t rows = 256;
                std::vector<uint8_t> w, back((size_t)rows * k);
                matrix(rows, k, kind, w);
                const uint64_t ne = p7::count_escapes(w.data(), rows, k);
                P7 a;
                a.init(rows, k, (uint32_t)ne);
                const uint32_t got = p7::encode_rows(w.data(), (int)k, 0, (int)rows, a.codes.data(), a.base.data(), a.rowoff.data(), nullptr, a.exc.data(), 0);
                a.rowoff[rows] = got;
                p7::decode_rows(a.codes.data(), a.base.data(), a.rowoff.data(), a.exc.data(), (int)k, 0, (int)rows, back.data());
                bad += back != w || got != ne;
                if (kind == 3) bad += a.base[0] != 0 || a.base[1] != 9 || a.rowoff[1] != 0 || a.rowoff[2] != 0 || a.rowoff[3] - a.rowoff[2] < k / 4;
                n++;
            }
        printf("ROUND %d edge matrices: encode / decode differ %d\n", n, bad);
        fail |= bad != 0;
    }
    // GPU / PACK / KERN / ECAP on whole matrices of x64 pieces
    int gbad = 0, pbad = 0, kbad = 0, ebad = 0, nm = 0, np = 0, lbad = 0, rbad = 0, tbad = 0;
    uint32_t emax = 0;
    for (int kind = 0; kind < 4; kind++)
        for (uint32_t lgk : {12u, 11u}) {
            const uint32_t k = 1u << lgk, rows = 4 * entx::kVals / k;  // 4 pieces
            std::vector<uint8_t> w;
            matrix(rows, k, kind, w);
            uint64_t cnt[16] = {};
            for (uint8_t b : w) cnt[(b >> 3) & 15]++;
            uint8_t len[16];
            ent::build_lengths(cnt, len);
            ent::Table tab;
            if (!ent::build_table(len, tab)) return fprintf(stderr, "not a code\n"), 2;
            std::vector<uint32_t> gt(2048);
            gdec_build_gt(tab, gt.data());
            std::vector<uint8_t> mbase;
            std::vector<uint32_t> mcum;
            entx::side(w.data(), rows, k, mbase, mcum);
            const uint32_t ne = mcum[(size_t)rows * k];
            P7 ref, gpu, pack, raw;
            ref.init(rows, k, ne), gpu.init(rows, k, ne), pack.init(rows, k, ne), raw.init(rows, k, ne);
            uint32_t through0 = 0;  // escapes through piece 0 (coded), as the load counts them
            ref.rowoff[rows] = p7::encode_rows(w.data(), (int)k, 0, (int)rows, ref.codes.data(), ref.base.data(), ref.rowoff.data(), nullptr, ref.exc.data(), 0);
            std::vector<uint8_t> buf(2 * entx::kVals), last;
            char tpath[1024];  // THRU's file (8 MiB, sparse) in $TMPDIR (the caller's temporary directory), overwritten by each matrix
            snprintf(tpath, sizeof tpath, "%s/p7c_test_thru.bin", getenv("TMPDIR") ? getenv("TMPDIR") : ".");
            const int tfd = open(tpath, O_RDWR | O_CREAT | O_TRUNC, 0644);
            uint32_t tlen[4] = {};
            uint64_t last_nb = 0;
            for (uint32_t p = 0; p < 4; p++) {
                const uint32_t v0 = p * entx::kVals;
                const uint64_t nb = entx::encode(w.data() + v0, tab, 0, 0, 64, buf.data(), v0, lgk, mbase.data(), mcum.data());
                if (!nb) return fprintf(stderr, "encode failed\n"), 2;
                std::vector<uint8_t> c(std::max<uint64_t>(nb, ent::kPiece) + 2 * ent::kAlign);  // (the every-byte matrix codes above 2 MiB)
                memcpy(c.data(), buf.data(), nb);
                for (size_t i = nb; i < c.size(); i++) c[i] = (uint8_t)(0xa5 ^ i);
                if (p == 0) {
                    std::vector<uint8_t> o2(ent::kPiece), t2(entx::kSub + 16);
                    through0 = stbl_p7c_tail_escapes(c.data(), nb, 64, lgk, &tab, 1, o2.data(), t2.data());
                }
                for (int which = 0; which < 3; which++) {
                    P7 &o = which == 2 ? raw : which ? pack : gpu;
                    if (which == 2 && (p == 1 || p == 2)) {  // stored as is: pieces 1 and 2 (the second after another one stored as is)
                        const uint32_t nr = entx::kVals / k, r0 = v0 / k, e0 = p == 1 ? through0 : through0 + stbl_p7c_count_piece(w.data() + entx::kVals, (int)k, (int)nr);
                        std::vector<uint8_t> cd((size_t)nr * (k / 128) * 112), bs(nr), ex(entx::kVals + 16);
                        std::vector<uint32_t> ro(nr + 1);  // (encode_rows also writes rowoff[nr])
                        const uint32_t m = stbl_p7c_encode_piece(w.data() + v0, (int)k, (int)nr, e0, cd.data(), bs.data(), ro.data(), ex.data());
                        memcpy(o.codes.data() + (size_t)r0 * (k / 128) * 112, cd.data(), cd.size()), memcpy(o.base.data() + r0, bs.data(), nr);
                        memcpy(o.rowoff.data() + r0, ro.data(), 4 * nr), memcpy(o.exc.data() + e0, ex.data(), m);
                        continue;
                    }
                    gd::PieceDesc d{};
                    d.in = c.data(), d.codes = o.codes.data(), d.base_out = o.base.data(), d.rowoff = o.rowoff.data(), d.exc = o.exc.data();
                    d.v0 = v0, d.lgk = lgk, d.rows = rows;
                    for (uint32_t part = 0; part < 64; part++) warp(d, gt.data(), w.data() + v0, part, which == 0);
                }
                np++;
                if (p == 3) last = c, last_nb = nb;
                const bool asis = p == 1 || p == 2 || nb > ent::kPiece - ent::kAlign;  // (the converter stores the latter as is too)
                tlen[p] = asis ? (uint32_t)entx::kVals | 0x80000000u : (uint32_t)nb;
                if (tfd >= 0 && pwrite(tfd, asis ? w.data() + v0 : c.data(), asis ? entx::kVals : ((nb + 4095) / 4096 * 4096), (off_t)v0) < 0) tbad++;
            }
            gbad += !gpu.same(ref, ne), pbad += !pack.same(ref, ne), rbad += !raw.same(ref, ne);
            {  // THRU: one expert of one segment (stride 8 MiB), its 4 pieces
                const uint64_t dseg[1] = {0};
                const uint32_t sl[1] = {lgk};
                for (uint32_t p = 0; p < 4 && tfd >= 0; p++) {
                    const uint32_t want = ref.rowoff[(p + 1) * (entx::kVals / k) - 1] +
                                          (uint32_t)p7::count_escapes(w.data() + ((size_t)(p + 1) * (entx::kVals / k) - 1) * k, 1, (int)k);
                    const uint32_t got = stbl_p7c_through(tpath, tlen, p, 4ull * entx::kVals, dseg, 1, sl, 64, &tab, 1);
                    tbad += got != want;
                    if (getenv("P7C_V")) printf("  THRU kind %d lgk %u piece %u: %u want %u\n", kind, lgk, p, got, want);
                }
                if (tfd < 0) tbad++;
                else close(tfd);
            }
            // KERN: every lane of every (8-row group, block) of the reference arrays
            const uint32_t nblk = k / 128;
            std::vector<uint8_t> back((size_t)rows * k);
            for (uint32_t r = 0; r < rows; r++) {
                uint32_t e = ref.rowoff[r];
                for (uint32_t kb = 0; kb < nblk; kb++) {
                    const uint8_t *blk = ref.codes.data() + ((size_t)r * nblk + kb) * 112;
                    for (int ch = 0; ch < 4; ch++) {
                        lane_rebuild(blk, ref.base[r], e, ref.exc.data(), ch, back.data() + (size_t)r * k + kb * 128 + 32 * ch);
                        e += chunk_escapes(blk, ch);
                    }
                }
            }
            kbad += back != w;
            // ECAP: the load's count from the last piece, the bytes between its header and its last sub-block overwritten
            ent::PieceHdr h;
            memcpy(&h, last.data(), sizeof h);
            for (uint32_t i = sizeof h; i < h.off[31]; i++) last[i] = (uint8_t)(i * 131);
            std::vector<uint8_t> o2(ent::kPiece), t2(entx::kSub + 16);
            const uint32_t bound = stbl_p7c_tail_escapes(last.data(), last_nb, 64, lgk, &tab, 1, o2.data(), t2.data());
            ebad += bound != ne;
            if (getenv("P7C_V")) printf("  kind %d lgk %u escapes %u counted %u\n", kind, lgk, ne, bound);
            emax = ne > emax ? ne : emax;
            nm++;
            // the layout of this matrix with its bound
            const p7c::Lay L = p7c::lay(rows, k, bound, 2048);
            lbad += L.base != (uint64_t)rows * nblk * 112 || L.rowoff < L.base + rows || L.exc < L.rowoff + 4ull * (rows + 1) || L.cs < L.exc + bound ||
                    L.end < L.cs + 2048 || (L.base | L.rowoff | L.exc | L.cs | L.end) % 16;
            // NEG (first matrix): a base one off, an escape prefix one off, a flipped index bit
            if (nm == 1) {
                P7 m1 = ref, m2 = ref, m3 = ref;
                m1.base[5] ^= 1, m2.rowoff[7] += 1, m3.codes[64 + 3] ^= 0x04;
                int det = 0;
                for (P7 *m : {&m1, &m2, &m3}) {
                    std::vector<uint8_t> b2((size_t)rows * k);
                    p7::decode_rows(m->codes.data(), m->base.data(), m->rowoff.data(), m->exc.data(), (int)k, 0, (int)rows, b2.data());
                    det += b2 != w;
                }
                printf("NEG base / escape prefix / index bit: detected %d of 3\n", det);
                fail |= det != 3;
            }
        }
    printf("GPU %d matrices (%d x64 pieces): 7-bit decode vs p7::encode_rows differ %d\n", nm, np, gbad);
    printf("PACK %d matrices: transcode from FP8 vs p7::encode_rows differ %d\n", nm, pbad);
    printf("RAW %d matrices (pieces 1 and 2 stored as is): vs p7::encode_rows differ %d\n", nm, rbad);
    printf("THRU %d matrices x 4 pieces (1 and 2 stored as is): the load's count through a piece differs %d\n", nm, tbad);
    printf("KERN %d matrices: the kernel's staging rebuild vs the original bytes differ %d\n", nm, kbad);
    printf("ECAP %d matrices: the load's count differs %d (most escapes %u); layouts wrong %d\n", nm, ebad, emax, lbad);
    fail |= gbad || pbad || kbad || ebad || lbad || rbad || tbad || !nm;
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
