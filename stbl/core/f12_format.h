// The f12 encoding of a BF16 matrix (STBL_F12; design: notes 设计-Hy4核内12位打包-2026-11-23.md): lossless, 12 bits a value in
// the form the expert kernel (ops/expert_f12.cu) reads, the values that escape it in a separate list. Decoded, a block gives
// back the matrix's BF16 bits exactly. Shared by the converter (stbl/f12conv.cpp), the engine's load check
// (core/f12_store.cu) and the tests. Not a compile unit and no includes of its own (the includer has <stdint.h>, <string.h>
// and <vector>), so that stbl/model.cu can include it inside its anonymous namespace.
//
// A block of a rows x k matrix (rows % 4 == 0, k % 512 == 0, k <= 2040):
//   dense   rows x (k * 3 / 2) bytes. Row r's values in segments of 512, 768 bytes each: 512 raw bytes (sign and the 7
//           mantissa bits of a value) then 256 bytes of 4-bit indexes; value c of the segment is the c'th of block
//           t = c / 32, thread j = (c % 32) / 4, m = c % 4, its raw byte at ((t / 4) * 8 + j) * 16 + (t % 4) * 4 + m and its
//           index at 512 + ((t / 8) * 8 + j) * 16 + qn / 2, nibble qn & 1, qn = (t % 8) * 4 + m: thread j of a row's 8 reads
//           4 + 2 coalesced 16-byte words per segment (scripts/lossless/gpu_f12.cu's pack_f12, checked bit for bit there).
//           A value's exponent byte is the row's base + its index; index 15 is an escape: the value is the next entry of
//           the escape list of its (row, thread j), in column order.
//   records rows x 16 bytes after the dense part (RowRec): the row's first escape's index in the escape list (all the
//           matrices' escapes in one list: the index is global), its base, and the escapes of threads 0..6 in the row (thread
//           j's first escape is start + cnt[0] + ... + cnt[j - 1]). The escapes of a row are in thread order, each thread's
//           in column order.
//   padding to a multiple of 4 KiB (none for Hy4-flash's 3072 x 1536 and 1536 x 1536), zeros.
// The base of a row is the start of the 15 exponents that cover most of its values (the lowest such start).

namespace f12 {

constexpr uint32_t kVersion = 1;
constexpr int kSegVals = 512;
constexpr int kSegBytes = 768;
constexpr uint64_t kRec = 16;
constexpr uint64_t kAlign = 4096;

struct RowRec {
    uint32_t start;  // the row's first escape in the escape list
    uint8_t base;    // the exponent of index 0
    uint8_t cnt[7];  // escapes of threads 0..6 in the row
    uint32_t pad;
};
static_assert(sizeof(RowRec) == kRec, "f12 row record");

inline bool shape_ok(int rows, int k) { return rows > 0 && k > 0 && rows % 4 == 0 && k % kSegVals == 0 && k / 8 <= 255; }
inline uint64_t dense_bytes(int rows, int k) { return (uint64_t)rows * (uint64_t)k / 2 * 3; }
inline uint64_t block_bytes(int rows, int k) { return (dense_bytes(rows, k) + (uint64_t)rows * kRec + kAlign - 1) / kAlign * kAlign; }

// Value c of a row: its raw byte and index byte within the row's dense bytes, and the index's shift in that byte.
inline void place(int c, uint64_t &raw_at, uint64_t &idx_at, int &shift) {
    const int s = c / kSegVals, t = (c % kSegVals) / 32, j = (c % 32) / 4, mm = c % 4, qn = (t % 8) * 4 + mm;
    raw_at = (uint64_t)s * kSegBytes + ((t / 4) * 8 + j) * 16 + (t % 4) * 4 + mm;
    idx_at = (uint64_t)s * kSegBytes + 512 + ((t / 8) * 8 + j) * 16 + qn / 2;
    shift = 4 * (qn & 1);
}

// Encodes w (rows x k BF16 bits) into blk (block_bytes(rows, k) bytes, all written) and appends the escapes to esc; row
// records count escape indexes from esc_first + esc.size() at the call. False when a shape or an index does not fit.
inline bool encode(const uint16_t *w, int rows, int k, uint8_t *blk, std::vector<uint16_t> &esc, uint64_t esc_first) {
    if (!shape_ok(rows, k)) return false;
    memset(blk, 0, block_bytes(rows, k));
    const uint64_t rowb = (uint64_t)k / 2 * 3;
    RowRec *rec = (RowRec *)(blk + dense_bytes(rows, k));
    std::vector<uint16_t> mine[8];
    for (int r = 0; r < rows; r++) {
        const uint16_t *v = w + (uint64_t)r * k;
        int h[256] = {0};
        for (int c = 0; c < k; c++) h[(v[c] >> 7) & 0xff]++;
        int best = -1, bb = 0, sum = 0;
        for (int e = 0; e < 15; e++) sum += h[e];
        for (int b0 = 0;; b0++) {  // the lowest start of the most covered 15
            if (sum > best) best = sum, bb = b0;
            if (b0 + 15 >= 256) break;
            sum += h[b0 + 15] - h[b0];
        }
        uint8_t *row = blk + (uint64_t)r * rowb;
        for (int j = 0; j < 8; j++) mine[j].clear();
        for (int c = 0; c < k; c++) {
            uint64_t ra, ia;
            int sh;
            place(c, ra, ia, sh);
            int id = ((v[c] >> 7) & 0xff) - bb;
            if (id < 0 || id > 14) id = 15, mine[(c % 32) / 4].push_back(v[c]);
            row[ra] = (uint8_t)(((v[c] >> 8) & 0x80) | (v[c] & 0x7f));
            row[ia] |= (uint8_t)(id << sh);
        }
        const uint64_t start = esc_first + esc.size();
        if (start > 0xffffffffull) return false;
        RowRec &q = rec[r];
        q.start = (uint32_t)start, q.base = (uint8_t)bb;
        for (int j = 0; j < 8; j++) {
            if (j < 7) {
                if (mine[j].size() > 255) return false;
                q.cnt[j] = (uint8_t)mine[j].size();
            }
            esc.insert(esc.end(), mine[j].begin(), mine[j].end());
        }
    }
    return esc_first + esc.size() <= 0x100000000ull;
}

// Adds `add` to every row record's start (a block encoded with esc_first 0 moved to its place in the list). False on overflow.
inline bool rebase(uint8_t *blk, int rows, int k, uint64_t add) {
    RowRec *rec = (RowRec *)(blk + dense_bytes(rows, k));
    for (int r = 0; r < rows; r++) {
        if (rec[r].start + add > 0xffffffffull) return false;
        rec[r].start = (uint32_t)(rec[r].start + add);
    }
    return true;
}

// Decodes blk into out (rows x k BF16 bits); esc holds the escape list's entries esc_first .. esc_first + esc_n - 1. False
// when a row's escapes fall outside them.
inline bool decode(const uint8_t *blk, int rows, int k, const uint16_t *esc, uint64_t esc_first, uint64_t esc_n, uint16_t *out) {
    const uint64_t rowb = (uint64_t)k / 2 * 3;
    const RowRec *rec = (const RowRec *)(blk + dense_bytes(rows, k));
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = blk + (uint64_t)r * rowb;
        uint64_t cur[8];
        cur[0] = rec[r].start;
        for (int j = 1; j < 8; j++) cur[j] = cur[j - 1] + rec[r].cnt[j - 1];
        for (int c = 0; c < k; c++) {
            uint64_t ra, ia;
            int sh;
            place(c, ra, ia, sh);
            const uint32_t rb = row[ra], id = (row[ia] >> sh) & 15u;
            uint16_t bits = (uint16_t)(((rb & 0x80u) << 8) | ((rec[r].base + id) << 7) | (rb & 0x7fu));
            if (id == 15u) {
                const uint64_t i = cur[(c % 32) / 4]++;
                if (i < esc_first || i >= esc_first + esc_n) return false;
                bits = esc[i - esc_first];
            }
            out[(uint64_t)r * k + c] = bits;
        }
    }
    return true;
}

// CRC32C (Castagnoli), bytewise table: the converter's and the load check's identities, not a hot path. The first call
// fills the table: make it before starting threads.
inline uint32_t crc32c(uint32_t crc, const void *p, uint64_t n) {
    static uint32_t T[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int b = 0; b < 8; b++) c = c & 1 ? (c >> 1) ^ 0x82F63B78u : c >> 1;
            T[i] = c;
        }
        ready = true;
    }
    const uint8_t *s = (const uint8_t *)p;
    crc = ~crc;
    for (uint64_t i = 0; i < n; i++) crc = T[(crc ^ s[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

}  // namespace f12
