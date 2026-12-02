// stblarge-khot-1129 的主机侧小库（任务第 1 步编：/usr/bin/c++ -O2 -std=c++17 -shared -fPIC -I <dc3a14467 构建>/stbl p7host.cpp -o libp7host.so）。
// 只是把 GLM 引擎 dflt-glm（dc3a144）的 core/p7_format.h 里现成的参考编码器 / 解码器（格式 1，内联函数）包成 C 入口给 ctypes 用，不改一字：
//   p7h_count(w, rows, k)                          = p7::count_escapes
//   p7h_encode(w, rows, k, region, base_off, rowoff_off, exc_off)
//                                                  = p7::encode_rows(w, k, 0, rows, region, region + base_off, rowoff, nullptr, region + exc_off, 0)：
//                                                    把一个 FP8 矩阵编进 p7c::lay 的区域（codes 在 0；cur 为空 = 格式 1）。返回转义数。
//   p7h_decode(region, rows, k, base_off, rowoff_off, exc_off, out) = p7::decode_rows（CPU 解回，核对编码）。
#include "core/p7_format.h"

extern "C" {
unsigned long long p7h_count(const uint8_t *w, int rows, int k) { return p7::count_escapes(w, rows, k); }
unsigned p7h_encode(const uint8_t *w, int rows, int k, uint8_t *region, unsigned long long base_off, unsigned long long rowoff_off,
                    unsigned long long exc_off) {
    return p7::encode_rows(w, k, 0, rows, region, region + base_off, (uint32_t *)(region + rowoff_off), nullptr, region + exc_off, 0);
}
void p7h_decode(const uint8_t *region, int rows, int k, unsigned long long base_off, unsigned long long rowoff_off, unsigned long long exc_off,
                uint8_t *out) {
    p7::decode_rows(region, region + base_off, (const uint32_t *)(region + rowoff_off), region + exc_off, k, 0, rows, out);
}
}

#include "core/kc10_layout.h"
#include <cstring>

namespace {
uint32_t read32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
void write32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }

// [32 uint4][32 uint2][32 words], or two banks of 32 uint4 in the raw control.
int carrier(int lane, int q, bool raw) {
    if (q < 4) return lane * 4 + q;
    if (raw) return 128 + lane * 4 + q - 4;
    return q < 6 ? 128 + 2 * lane + q - 4 : 192 + lane;
}
int owner_k(int lane, int q) {
    return (q / 2) * 32 + (q % 2) * 16 + (lane % 4) * 4;
}
int window8(const uint8_t *row, int k) {
    int h[16]{};
    for (int i = 0; i < k; ++i) ++h[(row[i] >> 3) & 15];
    int best = 0, score = -1;
    for (int base = 0; base <= 8; ++base) {
        int hits = 0;
        for (int e = base; e < base + 8; ++e) hits += h[e];
        if (hits > score) best = base, score = hits;
    }
    return best;
}
}

extern "C" uint64_t p10_bound(int rows, int k, int raw) {
    if (rows <= 0 || k <= 0 || rows % 128 || k % 128 || (raw != 0 && raw != 1)) return 0;
    const auto l = kc10::layout(rows, k, raw);
    return !raw && l.tiles > UINT32_MAX / 128 ? 0 : l.bound;
}

// Input and output buffers are disjoint. Host and Spark both use little endian.
extern "C" uint64_t p10_encode(const uint8_t *w, const float *scales, int rows, int k, int raw,
                               uint8_t *dst, uint64_t capacity) {
    const auto bound = p10_bound(rows, k, raw);
    if (!bound || capacity < bound) return 0;
    const auto l = kc10::layout(rows, k, raw);
    std::memset(dst, 0, l.codes);
    std::memcpy(dst, scales, l.scales_bytes);
    if (!raw)
        for (int r = 0; r < rows; ++r) dst[l.base + r] = window8(w + uint64_t(r) * k, k) * 8;
    uint32_t used = 0;
    for (uint64_t tile = 0; tile < l.tiles; ++tile) {
        const int row0 = int(tile / (k / 128)) * 8, k0 = int(tile % (k / 128)) * 128;
        uint8_t *data = dst + l.codes + tile * (raw ? 1024 : 896);
        uint32_t first = used, a = 0, b = 0;
        for (int lane = 0; lane < 32; ++lane) {
            int r = row0 + lane / 4;
            uint32_t words[8]{}, fix = 0;
            int base = raw ? 0 : dst[l.base + r];
            for (int q = 0; q < 8; ++q) {
                for (int j = 0; j < 4; ++j) {
                    int v = w[uint64_t(r) * k + k0 + owner_k(lane, q) + j];
                    uint32_t reg = raw ? v : (v & 128) | ((v - base) & 63);
                    words[q] |= reg << (8 * j);
                    if (!raw && ((v ^ (reg + base)) & 64)) fix |= 1u << (8 * j + q);
                }
            }
            for (int q = 0; q < (raw ? 8 : 7); ++q) {
                uint32_t word = words[q];
                if (!raw) word |= ((words[7] >> (q == 6 ? 7 : q)) & 0x01010101u) << 6;
                write32(data + 4 * carrier(lane, q, raw), word);
            }
            if (fix) {
                int n = __builtin_popcount(fix);
                if (n != 2) a |= 1u << lane;
                if (n >= 2) b |= 1u << lane;
                if (n >= 3) {
                    write32(dst + l.side + used, fix);
                    used += 4;
                } else {
                    dst[l.side + used++] = __builtin_ctz(fix);
                    if (n == 2) dst[l.side + used++] = __builtin_ctz(fix & (fix - 1));
                }
            }
        }
        if (!raw) {
            uint8_t *h = dst + l.directory + tile * 12;
            write32(h, first); write32(h + 4, a); write32(h + 8, b);
        }
    }
    if (!raw) std::memset(dst + l.side + used, 0, 8);
    return raw ? l.side : l.side + used + 8;
}

extern "C" int p10_decode(const uint8_t *src, uint64_t size, int rows, int k, int raw,
                          uint8_t *w, float *scales) {
    if (!p10_bound(rows, k, raw)) return 0;
    const auto l = kc10::layout(rows, k, raw);
    uint64_t pos = l.side;
    if (pos > size) return 0;
    std::memcpy(scales, src, l.scales_bytes);
    for (uint64_t tile = 0; tile < l.tiles; ++tile) {
        const uint8_t *data = src + l.codes + tile * (raw ? 1024 : 896);
        uint32_t a = 0, b = 0;
        if (!raw) {
            const auto h = src + l.directory + tile * 12;
            if (read32(h) != pos - l.side) return 0;
            a = read32(h + 4); b = read32(h + 8);
        }
        for (int lane = 0; lane < 32; ++lane) {
            unsigned mode = ((a >> lane) & 1) + 2 * ((b >> lane) & 1);
            unsigned bytes = mode == 3 ? 4 : mode;
            if (pos + bytes > size) return 0;
            uint32_t fix = 0;
            if (mode == 3) fix = read32(src + pos);
            else for (unsigned i = 0; i < bytes; ++i) {
                if (src[pos+i] >= 32) return 0;
                fix |= 1u << src[pos+i];
            }
            pos += bytes;
            const int r = int(tile / (k / 128)) * 8 + lane / 4;
            const int k0 = int(tile % (k / 128)) * 128;
            for (int j = 0; j < 4; ++j) {
                int last = 0;
                for (int q = 0; q < 8; ++q) {
                    int v = q < 7 || raw ? data[4 * carrier(lane, q, raw) + j] : last;
                    if (!raw) {
                        if (q < 7) last |= ((v >> 6) & 1) << (q == 6 ? 7 : q);
                        v = ((v & 191) + src[l.base + r]) ^ (((fix >> (8*j+q)) & 1) << 6);
                    }
                    w[uint64_t(r) * k + k0 + owner_k(lane, q) + j] = uint8_t(v);
                }
            }
        }
    }
    return size == pos + (raw ? 0 : 8);
}

#include "core/entx_format.h"
#include "core/gdec_gt.h"
#include "core/crc32c.h"
// Build a real dense x64 piece from the official bytes. PACK reads its row
// bases and sub-block escape prefixes; the first escape is matrix-relative.
extern "C" uint64_t kh_x64_piece(const uint8_t *w, int lgk, uint32_t esc0, uint8_t *dst, uint32_t *gt) {
    uint64_t hist[16]{};
    for (uint32_t i=0; i<entx::kVals; ++i) ++hist[(w[i]>>3)&15];
    uint8_t len[16];
    ent::Table tab;
    ent::build_lengths(hist,len);
    if (!ent::build_table(len,tab)) return 0;
    std::vector<uint8_t> base;
    std::vector<uint32_t> cum;
    gdec_build_gt(tab,gt);
    entx::side(w,entx::kVals>>lgk,1u<<lgk,base,cum);
    for (auto &v : cum) v += esc0;
    return entx::encode(w,tab,0,stblcrc::crc32c(0,w,entx::kVals),64,dst,0,lgk,base.data(),cum.data());
}
