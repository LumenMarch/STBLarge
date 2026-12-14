// The default image backend's hot loops on the CPU (stbl/vision_np.py calls them through ctypes; NumPy computes the same values
// when the library is not there). Integers only: the floating-point steps stay in Python.
//   stbl_img_pass  one 1-D pass of torchvision's antialiased bicubic resize of a uint8 image (torch's separable uint8 kernel,
//                  aten/src/ATen/native/cpu/UpSampleKernel.cpp v2.14.0): out = clamp((2^(p-1) + sum_j src[xmin + j] x w[j]) >> p,
//                  0, 255) in 32-bit integers, the int16-valued weights given (vision_np.aa_weights computes them in Python)
//   stbl_img_patches  the model's BF16 patches from the resized uint8 image: each value through its channel's 256-entry table
//                  (vision_np.norm_bf16's: the normalization and BF16 rounding of the 256 values, computed in NumPy), laid out
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

template <class F>
void split(int64_t n, int threads, F f) {
    int t = (int)std::max<int64_t>(1, std::min<int64_t>(threads, n));
    std::vector<std::thread> th;
    th.reserve(t - 1);
    for (int i = 1; i < t; i++) th.emplace_back(f, n * i / t, n * (i + 1) / t);
    f(0, n / t);
    for (auto &x : th) x.join();
}

inline uint8_t clamp8(int32_t v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

}  // namespace

// src [planes][H][W][ch] uint8 contiguous (a channels-first image: ch 1; a channels-last one: planes 1, ch 3 (RGB) or 4 (RGBX, the
// fourth value carried along)); axis 2 along W to out: dst [planes][H][out][ch], three values a pixel from RGBX; axis 1 along H to
// out: dst [planes][out][W][ch]. xmin, xsize [out]; w [out][K] int32; p the precision. Returns 0, or -1 for an argument out of
// range (nothing written).
template <int CIN, int COUT>
static void pass_w(const uint8_t *src, uint8_t *dst, int64_t rows, int64_t W, int64_t out, const int64_t *xmin, const int64_t *xsize,
                   const int32_t *w, int64_t K, int p, int threads) {
    const int32_t half = 1 << (p - 1);
    split(rows, threads, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            const uint8_t *s = src + r * W * CIN;
            uint8_t *d = dst + r * out * COUT;
            for (int64_t i = 0; i < out; i++) {
                const uint8_t *si = s + xmin[i] * CIN;
                const int32_t *wi = w + i * K;
                int32_t acc[COUT];
                for (int c = 0; c < COUT; c++) acc[c] = half;
                for (int64_t j = 0; j < xsize[i]; j++)
                    for (int c = 0; c < COUT; c++) acc[c] += (int32_t)si[j * CIN + c] * wi[j];
                for (int c = 0; c < COUT; c++) d[i * COUT + c] = clamp8(acc[c] >> p);
            }
        }
    });
}

#if defined(__ARM_NEON)
// pass_w<CIN, 3> with NEON (CIN 3 or 4: RGB or RGBX pixels, three channels out): eight pixels at a time (vld3 / vld4 split the
// channels), int16 weights times the widened values summed in int32 (integers: the same sums in any order); the taps past a row's
// end, and the last ones when eight more would pass it, one at a time
template <int CIN>
static void pass_w3_neon(const uint8_t *src, uint8_t *dst, int64_t rows, int64_t W, int64_t out, const int64_t *xmin,
                         const int64_t *xsize, const int32_t *w, int64_t K, int p, int threads) {
    const int32_t half = 1 << (p - 1);
    const int64_t K8 = (K + 7) / 8 * 8;
    std::vector<int16_t> w16(out * K8, 0);  // |weight| < 2^15 (the precision is chosen so): int16 exactly
    for (int64_t i = 0; i < out; i++)
        for (int64_t j = 0; j < xsize[i]; j++) w16[i * K8 + j] = (int16_t)w[i * K + j];
    split(rows, threads, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; r++) {
            const uint8_t *s = src + r * W * CIN;
            uint8_t *d = dst + r * out * 3;
            for (int64_t i = 0; i < out; i++) {
                const int64_t n = xsize[i];
                const uint8_t *si = s + xmin[i] * CIN;
                const int16_t *wi = w16.data() + i * K8;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0);
                int64_t j = 0;
                for (; j < n && xmin[i] + j + 8 <= W; j += 8) {  // weights past n are 0 (up to K8)
                    uint8x8_t p0, p1, p2;
                    if constexpr (CIN == 4) {
                        const uint8x8x4_t q = vld4_u8(si + j * 4);
                        p0 = q.val[0], p1 = q.val[1], p2 = q.val[2];
                    } else {
                        const uint8x8x3_t q = vld3_u8(si + j * 3);
                        p0 = q.val[0], p1 = q.val[1], p2 = q.val[2];
                    }
                    const int16x8_t wv = vld1q_s16(wi + j);
                    const int16x8_t c0 = vreinterpretq_s16_u16(vmovl_u8(p0));
                    const int16x8_t c1 = vreinterpretq_s16_u16(vmovl_u8(p1));
                    const int16x8_t c2 = vreinterpretq_s16_u16(vmovl_u8(p2));
                    a0 = vmlal_s16(a0, vget_low_s16(c0), vget_low_s16(wv));
                    a0 = vmlal_high_s16(a0, c0, wv);
                    a1 = vmlal_s16(a1, vget_low_s16(c1), vget_low_s16(wv));
                    a1 = vmlal_high_s16(a1, c1, wv);
                    a2 = vmlal_s16(a2, vget_low_s16(c2), vget_low_s16(wv));
                    a2 = vmlal_high_s16(a2, c2, wv);
                }
                int32_t t0 = half + vaddvq_s32(a0), t1 = half + vaddvq_s32(a1), t2 = half + vaddvq_s32(a2);
                for (; j < n; j++) {
                    const int32_t wj = wi[j];
                    t0 += (int32_t)si[j * CIN] * wj;
                    t1 += (int32_t)si[j * CIN + 1] * wj;
                    t2 += (int32_t)si[j * CIN + 2] * wj;
                }
                d[i * 3] = clamp8(t0 >> p);
                d[i * 3 + 1] = clamp8(t1 >> p);
                d[i * 3 + 2] = clamp8(t2 >> p);
            }
        }
    });
}
#endif

extern "C" int stbl_img_pass(const uint8_t *src, uint8_t *dst, int64_t planes, int64_t H, int64_t W, int64_t ch, int axis, int64_t out,
                             const int64_t *xmin, const int64_t *xsize, const int32_t *w, int64_t K, int p, int threads) {
    if (p < 1 || p > 30 || (axis != 1 && axis != 2) || out < 1 || K < 1 || planes < 1 || H < 1 || W < 1 ||
        (ch != 1 && ch != 3 && ch != 4))
        return -1;
    const int64_t in = axis == 2 ? W : H;
    for (int64_t i = 0; i < out; i++)
        if (xmin[i] < 0 || xsize[i] < 0 || xsize[i] > K || xmin[i] + xsize[i] > in) return -1;
    if (axis == 2) {
#if defined(__ARM_NEON)
        if (ch == 4)
            pass_w3_neon<4>(src, dst, planes * H, W, out, xmin, xsize, w, K, p, threads);
        else if (ch == 3)
            pass_w3_neon<3>(src, dst, planes * H, W, out, xmin, xsize, w, K, p, threads);
#else
        if (ch == 4)
            pass_w<4, 3>(src, dst, planes * H, W, out, xmin, xsize, w, K, p, threads);
        else if (ch == 3)
            pass_w<3, 3>(src, dst, planes * H, W, out, xmin, xsize, w, K, p, threads);
#endif
        else
            pass_w<1, 1>(src, dst, planes * H, W, out, xmin, xsize, w, K, p, threads);
        return 0;
    }
    const int32_t half = 1 << (p - 1);
    const int64_t n = W * ch;  // a row's values, contiguous
    split(planes * out, threads, [&](int64_t r0, int64_t r1) {
        std::vector<int32_t> acc(n);
        for (int64_t r = r0; r < r1; r++) {
            const int64_t c = r / out, i = r % out;
            const uint8_t *s = src + (c * H + xmin[i]) * n;
            const int32_t *wi = w + i * K;
            uint8_t *d = dst + (c * out + i) * n;
            int64_t x0 = 0;
#if defined(__ARM_NEON)
            // sixteen values at a time, the sums kept in registers across the taps (int16 weights: exact, as in pass_w3_neon);
            // >> p then saturation to [0, 255] is clamp8(acc >> p)
            const int32x4_t shift = vdupq_n_s32(-p);
            for (; x0 + 16 <= n; x0 += 16) {
                int32x4_t q0 = vdupq_n_s32(half), q1 = q0, q2 = q0, q3 = q0;
                for (int64_t j = 0; j < xsize[i]; j++) {
                    const uint8x16_t v = vld1q_u8(s + j * n + x0);
                    const int16_t wj = (int16_t)wi[j];
                    const int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
                    const int16x8_t hi = vreinterpretq_s16_u16(vmovl_high_u8(v));
                    q0 = vmlal_n_s16(q0, vget_low_s16(lo), wj);
                    q1 = vmlal_high_n_s16(q1, lo, wj);
                    q2 = vmlal_n_s16(q2, vget_low_s16(hi), wj);
                    q3 = vmlal_high_n_s16(q3, hi, wj);
                }
                const uint16x8_t u0 = vcombine_u16(vqmovun_s32(vshlq_s32(q0, shift)), vqmovun_s32(vshlq_s32(q1, shift)));
                const uint16x8_t u1 = vcombine_u16(vqmovun_s32(vshlq_s32(q2, shift)), vqmovun_s32(vshlq_s32(q3, shift)));
                vst1q_u8(d + x0, vcombine_u8(vqmovn_u16(u0), vqmovn_u16(u1)));
            }
#endif
            std::fill(acc.begin() + x0, acc.end(), half);
            for (int64_t j = 0; j < xsize[i]; j++) {
                const uint8_t *sj = s + j * n;
                const int32_t wj = wi[j];
                for (int64_t x = x0; x < n; x++) acc[x] += (int32_t)sj[x] * wj;
            }
            for (int64_t x = x0; x < n; x++) d[x] = clamp8(acc[x] >> p);
        }
    });
    return 0;
}

// The model's patches straight from the uint8 image: src [C][h][w] at src[c x sp + y x sh + x x sw], seen zero-padded at the right
// and bottom to [C][H][W] (a padded pixel: the value 0); each value through its channel's lut [C][256]; P x P patches, each
// [C][T][P][P] (the T copies the same), patch n of the (H / P) x (W / P) grid at row gy, column gx: rows != 0, row by row
// (n = gy (W / P) + gx); rows == 0, in M x M blocks (block rows, block columns, then the block's rows and columns).
// dst [n][C][T][P][P]. Returns 0, or -1 for an argument out of range.
extern "C" int stbl_img_patches(const uint8_t *src, int64_t sp, int64_t sh, int64_t sw, int64_t C, int64_t h, int64_t w, int64_t H,
                                int64_t W, const uint16_t *lut, int64_t P, int64_t M, int64_t T, int rows, uint16_t *dst, int threads) {
    if (C < 1 || P < 1 || M < 1 || T < 1 || H % (P * M) || W % (P * M) || h > H || w > W || h < 0 || w < 0) return -1;
    const int64_t gh = H / P, gw = W / P, per = C * T * P * P;
    split(gh * gw, threads, [&](int64_t n0, int64_t n1) {
        std::vector<uint16_t> row(P);
        for (int64_t n = n0; n < n1; n++) {
            int64_t gy, gx;
            if (rows) {
                gy = n / gw;
                gx = n % gw;
            } else {
                const int64_t blk = n / (M * M), in = n % (M * M), bw = gw / M;
                gy = (blk / bw) * M + in / M;
                gx = (blk % bw) * M + in % M;
            }
            uint16_t *d = dst + n * per;
            for (int64_t c = 0; c < C; c++) {
                const uint16_t *L = lut + c * 256;
                for (int64_t py = 0; py < P; py++) {
                    const int64_t y = gy * P + py;
                    for (int64_t px = 0; px < P; px++) {
                        const int64_t x = gx * P + px;
                        row[px] = (y < h && x < w) ? L[src[c * sp + y * sh + x * sw]] : L[0];
                    }
                    for (int64_t t = 0; t < T; t++) std::copy(row.begin(), row.end(), d + ((c * T + t) * P + py) * P);
                }
            }
        }
    });
    return 0;
}
