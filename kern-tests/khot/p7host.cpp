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
