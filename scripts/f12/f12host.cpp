// core/f12_format.h as a small shared library for the tests (stbl/test_f12.py, through ctypes): the converter's encoder and decoder.
//   build: c++ -O2 -std=c++17 -shared -fPIC -I stbl scripts/f12/f12host.cpp -o libf12host.so
#include <stdint.h>
#include <string.h>

#include <vector>

#include "core/f12_format.h"

extern "C" {

uint64_t f12_block_bytes(int rows, int k) { return f12::shape_ok(rows, k) ? f12::block_bytes(rows, k) : 0; }

// Encodes w (rows x k BF16 bits) into blk, its escapes into esc (room for cap) counted from esc_first; returns the escapes, or
// -1 (shape, room or index).
int64_t f12_encode(const uint16_t *w, int rows, int k, uint8_t *blk, uint16_t *esc, uint64_t cap, uint64_t esc_first) {
    std::vector<uint16_t> e;
    if (!f12::encode(w, rows, k, blk, e, esc_first) || e.size() > cap) return -1;
    memcpy(esc, e.data(), e.size() * 2);
    return (int64_t)e.size();
}

// Decodes blk into out; esc holds the list's entries esc_first .. esc_first + esc_n - 1. 0 ok, -1 not.
int f12_decode(const uint8_t *blk, int rows, int k, const uint16_t *esc, uint64_t esc_first, uint64_t esc_n, uint16_t *out) {
    return f12::decode(blk, rows, k, esc, esc_first, esc_n, out) ? 0 : -1;
}
}
