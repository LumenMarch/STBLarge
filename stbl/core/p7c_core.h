// core/p7c_core.h: STBL_GDEC_P7's 7-bit cache slots (on by default with an x64 directory, STBL_GDEC_AUTO; notes scripts/glm/gdec-1127/设计-7位缓存-修订-2026-11-28.md), the part
// the host and the GPU share: where a matrix's arrays lie in its slot region, and the transcode of a CPU-decoded x64 piece (its FP8
// bytes in the pinned decode buffer, its sub-block headers in the read stage) into those arrays. The transcode keeps the x64 decode's
// work split (core/gdec_core.h x_init: warp task `part`, lane, step g, the group of 32 values at x.pv) and stores each group with the
// same x_put<1> the GPU decode's 7-bit variant uses, so the two landings write the same bytes (escapes at the matrix's running count:
// the sub-block header's esc0 + epre). The form is core/p7_format.h's format 1 (glm-p7-kb 7741b97).
// A matrix rows x k (k, rows multiples of 128) in its region, 16-aligned arrays back to back:
//   codes [rows][k / 128][112] | base [rows] | rowoff [rows + 1] u32 | exc [ecap] (+16 bytes of slack) | the companion scales.
// Header-only, every function GD_HD (host: static inline).
#pragma once
#include <stdint.h>

#include "gdec_core.h"

namespace p7c {

struct Lay {
    uint64_t base, rowoff, exc, cs, end;  // offsets from the region's start (codes at 0); end: the region's bytes (16-aligned)
};
GD_HD uint64_t up16(uint64_t x) { return (x + 15) & ~(uint64_t)15; }
GD_HD Lay lay(uint64_t rows, uint64_t k, uint64_t ecap, uint64_t cs_bytes) {
    Lay l;
    l.base = rows * (k / 128) * 112;
    l.rowoff = up16(l.base + rows);
    l.exc = up16(l.rowoff + 4 * (rows + 1));
    l.cs = up16(l.exc + ecap + 16);
    l.end = up16(l.cs + cs_bytes);
    return l;
}

// x_init's placement without the stream reader (dense X): the lane's first group (x.pv), the sub-block's row bases (x.bsub) and the
// warp's first escape in the matrix (x.ne0). in: the coded piece (its headers).
template <int S>
GD_HD void t_init(gd::XLane &x, const uint8_t *in, uint32_t part, uint32_t lane) {
    constexpr uint32_t G = gd::kSub / S / 32;
    const uint32_t sid = part * 32 + lane, sb = sid / S, s = sid % S, c = s / 32;
    const uint8_t *sub = in + gd::ldu32(in + 16 + 4 * sb);
    const uint32_t gi = c * 32 * G + lane;
    x.bsub = sub + 4 * S + 4, x.pv = sb * gd::kSub + 32 * gi;
    x.ne0 = GD_LD32(sub + 2 * S) + gd::ldu16(sub + 2 * S + 4 + 2 * (32 * c));
}

// The lane's group at x.pv from the FP8 bytes fp8 (the piece's 2 MiB): fw (8 words, values in order) and rw (the raw plane's form:
// byte q = nibble of value q | nibble of value q + 16 << 4, nibble = sign << 3 | mantissa); cb the row's base; returns its escapes.
GD_HD uint32_t t_group(const gd::XLane &x, const uint8_t *fp8, uint32_t lgk, uint32_t *rw, uint32_t *fw, uint32_t &cb) {
    for (int j = 0; j < 8; j++) fw[j] = GD_LD32(fp8 + x.pv + 4 * j);
    for (int j = 0; j < 4; j++) {
        const uint32_t a = fw[j], b = fw[4 + j];
        rw[j] = (((a >> 4) & 0x08080808u) | (a & 0x07070707u)) | (((b >> 4) & 0x08080808u) | (b & 0x07070707u)) << 4;
    }
    cb = x.bsub[(x.pv & (gd::kSub - 1)) >> lgk];
    return gd::p7_nesc(fw, cb);
}

}  // namespace p7c
