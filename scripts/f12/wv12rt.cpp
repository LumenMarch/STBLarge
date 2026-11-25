// core/wv12_format.h on synthetic matrices: each block decoded back bit for bit; a lane of a row with more than 255 escapes
// refused. Part of scripts/f12/res_run.sh, which also uses `wv12rt crc FILE OFFSET BYTES` (prints the CRC32C of that range,
// as res.manifest's mat lines carry it) to make a block whose checksum still fits.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "core/crc32c.h"
#include "core/wv12_format.h"

int main(int argc, char **argv) {
    if (argc == 5 && !strcmp(argv[1], "crc")) {
        FILE *f = fopen(argv[2], "rb");
        std::vector<uint8_t> b(strtoull(argv[4], nullptr, 10));
        if (!f || fseeko(f, (off_t)strtoull(argv[3], nullptr, 10), SEEK_SET) || fread(b.data(), 1, b.size(), f) != b.size()) return 2;
        fclose(f);
        printf("%08x\n", stblcrc::crc32c(0, b.data(), b.size()));
        return 0;
    }
    srand(1124);
    int bad = 0;
    const int shapes[][2] = {{8, 512}, {16, 1024}, {12, 3072}, {4, 16384}, {64, 1024}};
    const char *kinds[] = {"weights", "every exponent", "Inf / NaN / subnormals / zeros"};
    for (int kind = 0; kind < 3; kind++)
        for (auto &sh : shapes) {
            const int rows = sh[0], k = sh[1];
            std::vector<uint16_t> w((size_t)rows * k);
            for (auto &x : w) {
                const int r = rand();
                if (kind == 0) x = (uint16_t)(((r & 1) << 15) | ((118 + r / 2 % 9 - (r % 2000 == 0 ? 12 : 0)) << 7) | (r / 32 % 128));
                else if (kind == 1) x = (uint16_t)(r % 65536);
                else {
                    const uint16_t sp[] = {0x0000, 0x8000, 0x7F80, 0xFF80, 0xFFFF, 0x7FC1, 0x0001, 0x8077, 0x3F80};
                    x = r % 3 ? sp[r / 3 % 9] : (uint16_t)(0x3C00 + r / 7 % 0x400);
                }
            }
            std::vector<uint8_t> blk;
            uint64_t esc = 0;
            const bool enc = wv12::encode_block(w.data(), rows, k, blk, esc);
            std::vector<uint16_t> o(w.size());
            bool over = false;  // independently: does a lane of a row escape more than 255 times?
            for (int r = 0; r < rows && !over; r++) {
                const uint8_t b = wv12::row_base(&w[(size_t)r * k], k);
                int cnt[32] = {0};
                for (int c = 0; c < k; c++) {
                    const int d = ((w[(size_t)r * k + c] >> 7) & 0xFF) - b;
                    if (d < 0 || d >= 15) cnt[(c % 512) / 8 % 32]++;
                }
                for (int l = 0; l < 32; l++) over |= cnt[l] > 255;
            }
            const bool ok = !enc ? over
                                 : !over && blk.size() == wv12::block_bytes(rows, k, esc) && blk.size() % wv12::kAlign == 0 &&
                                       wv12::decode_block(blk.data(), rows, k, esc, o.data()) && o == w;
            printf("%s %d x %d: %s, %llu escapes, %s\n", kinds[kind], rows, k, enc ? "encoded" : "refused", (unsigned long long)esc, ok ? "ok" : "BAD");
            bad += !ok;
        }
    std::vector<uint16_t> w(4 * 512, 0x3F80);  // a decode that must fail: the records claim more escapes than there are
    std::vector<uint8_t> blk;
    uint64_t esc = 0;
    wv12::encode_block(w.data(), 4, 512, blk, esc);
    std::vector<uint16_t> o(w.size());
    blk[wv12::dense_bytes(4, 512) + 16] = 3;  // row 0 lane 0: 3 escapes that are not there
    const bool refused = !wv12::decode_block(blk.data(), 4, 512, esc, o.data());
    printf("a block whose records do not fit its escapes: %s\n", refused ? "refused, ok" : "BAD");
    bad += !refused;
    printf("wv12rt: %s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
