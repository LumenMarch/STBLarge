// STBL_ENT's decode threads' work (core/ent_store.cu): a range of sub-blocks of a coded piece, compiled by the host compiler so
// that core/ent_format.h's NEON path is used (stbl/model.cu, compiled by nvcc, takes its portable path).
#include "core/ent_format.h"

extern "C" void stbl_ent_decode_subs(const uint8_t *piece, const void *hdr, const void *table, int sb0, int sb1, uint8_t *out, uint8_t *tmp) {
    const ent::PieceHdr &h = *(const ent::PieceHdr *)hdr;
    const ent::Table &t = *(const ent::Table *)table;
    for (int sb = sb0; sb < sb1; sb++) ent::decode_sub(piece, h, t, sb, out, tmp);
}
