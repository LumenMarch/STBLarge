// The wv12 encoding of a resident BF16 matrix (STBL_F12_RES, Hy4-flash's linear_gate / q_b / o_proj; the measurement that chose it:
// a kernel benchmark of 12-bit layouts, 11-24): lossless, 12 bits a value laid out for the wide-row GEMV's loads, read by
// ops/gemv_wv_f12.cu (k_gemv_wv_f12, bit for bit stbl_gemv_bf16_n on the decoded matrix). Shared by the converter
// (stbl/f12resconv.cpp), the Hy4 recipe's load (models/hy_v4_flash/res_io.cpp) and the tests. Not a compile unit and no includes of
// its own (the includer has <stdint.h>, <string.h> and <vector>).
//
// A block of a rows x k matrix (rows % 4 == 0, k % 512 == 0), 4 KiB aligned in its file:
//   dense   rows x (k / 512) stages x 768 bytes; stage s of row r at (r * (k / 512) + s) * 768: 512 raw bytes, then 256 bytes of
//           4-bit indexes. Lane l of a warp covers the stage's values v = (l + 32 i) * 8 + e (i = 0, 1; e = 0..7), the values its
//           two 16-byte BF16 loads would bring in k_gemv_wv: the value's raw byte (its sign and 7 mantissa bits) at l * 16 + t,
//           its index at 512 + l * 8 + t / 2, shift 4 * (t & 1), t = i * 8 + e. The value's exponent is the row's base + its
//           index; index 15 is an escape: the value is the next entry of the lane's escapes in the row.
//   records rows x 48 bytes (Rec): the row's first escape (counted from the matrix's first), its base, each lane's escapes.
//   escapes the matrix's escaping BF16 values, row by row; in a row lane by lane; a lane's in stage order, then t.
//   padding to a multiple of 4 KiB, zeros.
// The base of a row is the lowest start of the 15 exponents that cover most of its values.
#pragma once
namespace wv12 {

constexpr uint32_t kVersion = 2;  // res.manifest's format (2: each mat line ends with its block's CRC32C); the block's is unchanged
constexpr uint64_t kRec = 48;
constexpr uint64_t kAlign = 4096;

struct Rec {
    uint32_t start;   // the row's first escape among the matrix's
    uint8_t base;     // the exponent of index 0
    uint8_t pad[11];
    uint8_t cnt[32];  // escapes of lanes 0..31 in the row
};
static_assert(sizeof(Rec) == kRec, "wv12 record");

inline bool shape_ok(int rows, int k) { return rows >= 4 && rows % 4 == 0 && k > 0 && k % 512 == 0; }
inline uint64_t dense_bytes(int rows, int k) { return (uint64_t)rows * (uint64_t)k / 2 * 3; }
inline uint64_t block_bytes(int rows, int k, uint64_t esc) {
    return (dense_bytes(rows, k) + (uint64_t)rows * kRec + 2 * esc + kAlign - 1) / kAlign * kAlign;
}

// The row records of a block with esc_n escapes consistent, as the kernel trusts them (a lane's cursor indexes the escapes): each
// row's first escape where the previous row's end, the lanes' counts adding up to esc_n, every base low enough that base + 14
// stays an exponent.
inline bool records_ok(const uint8_t *blk, int rows, int k, uint64_t esc_n) {
    if (!shape_ok(rows, k)) return false;
    const uint8_t *rec = blk + dense_bytes(rows, k);
    uint64_t next = 0;
    for (int r = 0; r < rows; r++) {
        Rec R;
        memcpy(&R, rec + (uint64_t)r * kRec, kRec);
        if (R.start != next || R.base > 241) return false;
        for (int lane = 0; lane < 32; lane++) next += R.cnt[lane];
    }
    return next == esc_n;
}

// Value t (0..15) of lane `lane` in a stage: its index among the stage's 512 values.
inline int value_of(int lane, int t) { return ((t / 8) * 32 + lane) * 8 + t % 8; }

inline uint8_t row_base(const uint16_t *w, int k) {
    int h[256] = {0};
    for (int c = 0; c < k; c++) h[(w[c] >> 7) & 0xFF]++;
    int best = -1, bb = 0, s = 0;
    for (int e = 0; e < 15; e++) s += h[e];
    for (int b = 0; b + 15 <= 256; b++) {
        if (s > best) best = s, bb = b;
        if (b + 15 < 256) s += h[b + 15] - h[b];
    }
    return (uint8_t)bb;
}

// Encodes w (rows x k BF16 bits): dense (dense_bytes) and rec (rows x kRec) written, the escapes appended to esc (a row's start
// counted from esc's size at the call). False: a shape not covered, or a lane of a row with more than 255 escapes.
inline bool encode(const uint16_t *w, int rows, int k, uint8_t *dense, uint8_t *rec, std::vector<uint16_t> &esc) {
    if (!shape_ok(rows, k)) return false;
    const int ns = k / 512;
    std::vector<uint16_t> mine[32];
    for (int r = 0; r < rows; r++) {
        const uint16_t *v = w + (uint64_t)r * k;
        Rec R;
        memset(&R, 0, sizeof R);
        R.start = (uint32_t)esc.size(), R.base = row_base(v, k);
        for (auto &x : mine) x.clear();
        for (int s = 0; s < ns; s++) {
            uint8_t *st = dense + ((uint64_t)r * ns + s) * 768;
            memset(st, 0, 768);
            for (int lane = 0; lane < 32; lane++)
                for (int t = 0; t < 16; t++) {
                    const uint16_t x = v[s * 512 + value_of(lane, t)];
                    const int d = ((x >> 7) & 0xFF) - R.base;
                    const uint8_t nib = (d >= 0 && d < 15) ? (uint8_t)d : 15;
                    st[lane * 16 + t] = (uint8_t)(((x >> 8) & 0x80) | (x & 0x7F));
                    st[512 + lane * 8 + t / 2] |= (uint8_t)(nib << (4 * (t & 1)));
                    if (nib == 15) mine[lane].push_back(x);
                }
        }
        for (int lane = 0; lane < 32; lane++) {
            if (mine[lane].size() > 255) return false;
            R.cnt[lane] = (uint8_t)mine[lane].size();
            esc.insert(esc.end(), mine[lane].begin(), mine[lane].end());
        }
        memcpy(rec + (uint64_t)r * kRec, &R, kRec);
    }
    return true;
}

// The whole block of a matrix: dense, records, escapes, zero padding; blk must hold block_bytes(rows, k, esc.size()).
inline bool encode_block(const uint16_t *w, int rows, int k, std::vector<uint8_t> &blk, uint64_t &esc_n) {
    std::vector<uint16_t> esc;
    std::vector<uint8_t> dr(dense_bytes(rows, k) + (uint64_t)rows * kRec);
    if (!encode(w, rows, k, dr.data(), dr.data() + dense_bytes(rows, k), esc)) return false;
    esc_n = esc.size();
    blk.assign(block_bytes(rows, k, esc_n), 0);
    memcpy(blk.data(), dr.data(), dr.size());
    if (esc_n) memcpy(blk.data() + dr.size(), esc.data(), esc_n * 2);
    return true;
}

// Decodes a block (with esc_n escapes after its records) into out (rows x k BF16 bits); false when the records do not fit it.
inline bool decode_block(const uint8_t *blk, int rows, int k, uint64_t esc_n, uint16_t *out) {
    if (!shape_ok(rows, k)) return false;
    const int ns = k / 512;
    const uint8_t *rec = blk + dense_bytes(rows, k);
    const uint16_t *esc = (const uint16_t *)(rec + (uint64_t)rows * kRec);
    uint64_t next = 0;
    for (int r = 0; r < rows; r++) {
        Rec R;
        memcpy(&R, rec + (uint64_t)r * kRec, kRec);
        if (R.start != next) return false;
        uint64_t cur[32], c = R.start;
        for (int lane = 0; lane < 32; lane++) cur[lane] = c, c += R.cnt[lane];
        if (c > esc_n) return false;
        next = c;
        for (int s = 0; s < ns; s++) {
            const uint8_t *st = blk + ((uint64_t)r * ns + s) * 768;
            for (int lane = 0; lane < 32; lane++)
                for (int t = 0; t < 16; t++) {
                    const uint8_t raw = st[lane * 16 + t], nib = (st[512 + lane * 8 + t / 2] >> (4 * (t & 1))) & 15;
                    out[(uint64_t)r * k + s * 512 + value_of(lane, t)] =
                        nib == 15 ? esc[cur[lane]++] : (uint16_t)(((raw & 0x80) << 8) | ((uint16_t)(R.base + nib) << 7) | (raw & 0x7F));
                }
        }
        uint64_t first = R.start;
        for (int lane = 0; lane < 32; lane++) {
            if (cur[lane] != first + R.cnt[lane]) return false;
            first += R.cnt[lane];
        }
    }
    return next == esc_n;
}

}  // namespace wv12
