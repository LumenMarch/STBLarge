// Hy4-flash, no GPU: what stbl_open uploads and allocates on the stand-in checkpoint (check.py fake: the real shard headers,
// the data a hole). Compiles stbl/model.cu host-only against the recording CUDA stubs of scripts/generic_v1/inc-rec (every
// allocation recorded; no device), the kernels' C entry points no-op stubs (run.sh), config.json read by the engine itself
// (CkptMeta::open, HyRecipe::meta). Two opens: without the draft head
// and with it (STBL_DSPARK=1). Prints resident (stbl_model::resident: the weights the load uploaded), the other device memory,
// the context, for check.py resident.
//   resident DIR CTX
#include "model.cu"

#include <fstream>
#include <sstream>


int main(int argc, char **argv) {
    if (argc < 3) return 2;
    setenv("STBL_CALIB", "0", 1);
    setenv("STBL_PREFETCH", "0", 1);
    setenv("STBL_DIRECT_SLOT", "0", 1);
    setenv("STBL_URING", "0", 1);
    const int ctx = atoi(argv[2]);
    double res[2] = {}, dev[2] = {};
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) setenv("STBL_DSPARK", "1", 1);
        v1_allocs().clear();
        const size_t up0 = g_uploaded;
        char err[512] = {};
        stbl_model *m = stbl_open(argv[1], ctx, 1024, err, sizeof err);  // the load's minimum: (WAVE ? 2 : 1) x min(8 topk, E) + 1
        if (!m) return fprintf(stderr, "stbl_open: %s\n", err), 1;
        size_t d = 0;
        for (const V1Alloc &a : v1_allocs())
            if (a.kind == 'd' || a.kind == 'c') d += a.bytes;
        res[pass] = m->resident;
        dev[pass] = (double)d - (double)(g_uploaded - up0) - (double)m->ec.slots * m->ec.slot_bytes;  // less the weights and the cache
        fprintf(stderr, "resident: pass %d: %zu allocations, slot %llu bytes, layers %d (dense layer 0: %d), drafter %s\n", pass,
                v1_allocs().size(), (unsigned long long)m->ec.slot_bytes, m->c.layers, m->L[0].kind == LayerKind::kDense,
                m->drafter ? m->drafter->name() : "-");
        stbl_close(m);
    }
    printf("resident: %.0f\nresident_dfly: %.0f\ndevice: %.0f\ndevice_dfly: %.0f\nctx: %d\n", res[0], res[1], dev[0], dev[1], ctx);
    return 0;
}
