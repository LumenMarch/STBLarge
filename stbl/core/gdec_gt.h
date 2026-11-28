// STBL_GDEC: the GPU decode table of an ent code table (stbl/gdec.cu builds them at the load; scripts/gdec/gdec_emu.cpp checks the
// decode with them on the host): the microbenchmark's gdh::build_gt (notes scripts/lossless/gdec-1127/src/gdec_host.h, as is: a
// further symbol joins a lookup while its code fits the 11 bits, ent::build_table's tm rule), in the lean kernel's form (gd::gt_aug).
// Self-contained beside core/ent_format.h and core/gdec_core.h; host only.
#pragma once
#include "core/ent_format.h"
#include "core/gdec_core.h"

inline void gdec_build_gt(const ent::Table &t, uint32_t *gt) {
    const uint32_t M = (1u << ent::kMaxLen) - 1;
    for (uint32_t w = 0; w <= M; w++) {
        const uint32_t e = t.t1[w], l = e >> 8;
        uint32_t syms = e & 15, nb = l, ns = 1, rem = ent::kMaxLen - l, x = w >> l, cum[3] = {l, 0, 0};
        for (int k = 0; k < 2; k++) {
            const uint32_t e2 = t.t1[x], l2 = e2 >> 8;
            if (!l2 || l2 > rem) break;
            syms |= (e2 & 15) << (4 * ns), nb += l2, cum[ns] = nb, ns++, rem -= l2, x >>= l2;
        }
        gt[w] = gd::gt_aug(syms | ns << 12 | cum[0] << 14 | cum[1] << 18 | cum[2] << 22);
    }
}
