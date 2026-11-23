// STBL_F12 without a GPU: stbl_open on a stand-in checkpoint (scripts/f12/fake_small.py) with the environment's STBL_F12, built
// like scripts/hy4_v1's programs (stbl/model.cu host-only, the kernels stubbed). Prints the load's error, or the cache slot and
// per MoE layer the segment table, checked against the f12 layout (core/f12_format.h): each layer's file after the checkpoint's
// shards, expert e at e x the expert's bytes, the blocks back to back in segment order, matrix k at its block.
//   f12load DIR
#include "model.cu"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (const char *k : {"STBL_CALIB=0", "STBL_PREFETCH=0", "STBL_DIRECT_SLOT=0", "STBL_URING=0", "STBL_HEAD_SCREEN=0", "STBL_EMBED_RESIDENT=1"})
        putenv((char *)k);
    char err[1024] = {};
    stbl_model *m = stbl_open(argv[1], 4096, 128, err, sizeof err);  // 2 x 32 + 1 slots at least (load's check)
    if (!m) return printf("stbl_open: %s\n", err), 1;
    int bad = 0, n = 0;
    const int E = m->c.experts;
    printf("slot %llu bytes, f12 %s", (unsigned long long)m->ec.slot_bytes, m->f12 ? m->f12->dir.c_str() : "off");
    if (m->f12) printf(", %zu files after %d shards, %llu escapes", m->f12->paths.size(), m->f12->shard0, (unsigned long long)m->f12->esc_n);
    printf("\n");
    for (int il = 0; il < m->c.layers; il++) {
        const ExpertLayout &xs = m->L[il].xs;
        if (!xs.nseg) continue;
        uint64_t at = 0;
        // the arithmetic taken: the recipe's f12 form (which has none of its own) with STBL_F12, else the one that has it
        bool ok = m->f12 ? !m->L[il].xop->f12 : xs.enc == 0 && m->L[il].xop->f12;
        if (m->f12) {
            ok = ok && xs.enc == 1 && xs.slot == m->ec.slot_bytes;
            for (int p = 0; p < xs.nseg; p++) {
                const int rows = p == 0 ? 2 * m->c.inter : m->c.xw, k = p == 0 ? m->c.xw : m->c.inter;  // gate_up, down
                ok = ok && xs.seg[p].at == at && xs.seg[p].bytes == f12::block_bytes(rows, k) && !xs.seg[p].sdiv;
                for (int e = 0; e < E; e++)
                    ok = ok && xs.src[p][e].shard == m->f12->shard0 + n && xs.src[p][e].w == (uint64_t)e * xs.slot + at;
                at += xs.seg[p].bytes;
            }
            ok = ok && at == xs.slot && xs.mat_at[0] == 0 && xs.mat_at[1] == xs.seg[1].at;
        }
        printf("layer %d enc %d slot %llu seg0 %llu+%llu seg1 %llu+%llu mat_at %llu %llu expert %d at shard %d +%llu: %s\n", il, xs.enc,
               (unsigned long long)xs.slot, (unsigned long long)xs.seg[0].at, (unsigned long long)xs.seg[0].bytes,
               (unsigned long long)xs.seg[1].at, (unsigned long long)xs.seg[1].bytes, (unsigned long long)xs.mat_at[0],
               (unsigned long long)xs.mat_at[1], E - 1, xs.src[0][E - 1].shard, (unsigned long long)xs.src[0][E - 1].w, ok ? "ok" : "BAD");
        bad += !ok, n++;
    }
    printf("f12load: %d MoE layers, %d not as expected\n", n, bad);
    stbl_close(m);
    return bad ? 1 : 0;
}
