// CRC32C (Castagnoli) for the derived expert stores (STBL_ENT; STBL_F12 can take it over): the identities the converters write
// and the load checks. The ARMv8 CRC instructions where the compiler has them, else a table; both give the same values.
// Self-contained (included at file scope).
#pragma once
#include <stdint.h>
#include <string.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace stblcrc {

inline uint32_t crc32c_table(uint32_t crc, const void *p, uint64_t n) {
    static const struct T {
        uint32_t v[256];
        T() {
            for (uint32_t i = 0; i < 256; i++) {
                uint32_t c = i;
                for (int b = 0; b < 8; b++) c = c & 1 ? (c >> 1) ^ 0x82F63B78u : c >> 1;
                v[i] = c;
            }
        }
    } t;
    const uint8_t *s = (const uint8_t *)p;
    crc = ~crc;
    for (uint64_t i = 0; i < n; i++) crc = t.v[(crc ^ s[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

// crc32c(0, p, n) of n bytes; crc32c(c, p2, n2) continues c over more bytes.
inline uint32_t crc32c(uint32_t crc, const void *p, uint64_t n) {
#if defined(__ARM_FEATURE_CRC32)
    const uint8_t *s = (const uint8_t *)p;
    crc = ~crc;
    for (; n >= 8; n -= 8, s += 8) {
        uint64_t x;
        memcpy(&x, s, 8);
        crc = __crc32cd(crc, x);
    }
    for (; n; n--, s++) crc = __crc32cb(crc, *s);
    return ~crc;
#else
    return crc32c_table(crc, p, n);
#endif
}

}  // namespace stblcrc
