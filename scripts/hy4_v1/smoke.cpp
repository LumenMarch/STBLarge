// Hy4-flash, no GPU: the recipe's host side through whole forwards on the stand-in checkpoint (check.py fake), the kernels no-op
// stubs and the CUDA runtime the recording stubs (scripts/generic_v1/inc-rec): nothing is computed (the routers' scores stay 0,
// the logits 0), but every host step runs: the forward loop over 42 layers (dense layer 0, Engram reads and hashing, iHC, the
// attention's key lists and ring writes with their undo records, the indexer past dense_max, the MoE's routing and expert reads
// from the shards, the LatentMoE combine), multi-position forwards and rollbacks, stbl_prefill (forwards of 8), the DFly draft
// round (serial output head), the layer-wise prefill and the session state's size. Exits 0 when no step throws.
//   smoke DIR
#include "model.cu"

#include <fstream>
#include <sstream>


static int fails = 0;
static void step(stbl_model *m, const char *what, int rc) {
    printf("%-58s %s (pos %d)\n", what, rc < 0 ? "FAIL" : "ok", stbl_pos(m));
    if (rc < 0) printf("    %s\n", stbl_error(m)), fails++;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (const char *k : {"STBL_CALIB=0", "STBL_PREFETCH=0", "STBL_DIRECT_SLOT=0", "STBL_URING=0", "STBL_HEAD_SCREEN=0",
                          "STBL_EMBED_RESIDENT=1", "STBL_DSPARK=1"})
        putenv((char *)k);
    char err[512] = {};
    stbl_model *m = stbl_open(argv[1], 4096, 1024, err, sizeof err);  // room for the prefill's buffers and pool
    if (!m) return fprintf(stderr, "stbl_open: %s\n", err), 1;
    std::vector<int> toks;
    for (int i = 0; i < 21; i++) toks.push_back(i == 3 ? 120002 : 1000 + 37 * i);  // one padding token (no Engram there)
    std::vector<float> logits(m->c.vocab);
    step(m, "stbl_prefill 21 tokens (forwards of 8)", stbl_prefill(m, toks.data(), (int)toks.size(), logits.data()));
    int nx[kMaxPos];
    step(m, "stbl_step_n 1 position", stbl_step_n(m, toks.data(), 1, nullptr, nx));
    step(m, "stbl_step_n 6 positions", stbl_step_n(m, toks.data(), 6, nullptr, nx));
    step(m, "stbl_rollback keep 2", stbl_rollback(m, 2));
    int ids[8];
    float conf[8];
    int r = stbl_draft(m, 5, ids, conf);
    step(m, "stbl_draft (DFly, 5 drafts, serial head)", r);
    r = stbl_draft_auto(m, 5, ids, conf, 0.1, 0.01, 0.005);
    step(m, "stbl_draft_auto (the conf auto rule)", r);
    for (int &id : ids) id = std::max(0, std::min(id, m->c.vocab - 1));  // the stubs leave the ids unset
    int v[6] = {5, ids[0], ids[1], ids[2], ids[3], ids[4]};
    step(m, "verify: stbl_step_n 6 positions", stbl_step_n(m, v, 6, nullptr, nx));
    step(m, "stbl_rollback keep 4", stbl_rollback(m, 4));
    // past dense_max: the indexer's queries, group scores and picks; the draft's recalled history
    m->pos = 3001, m->batch_n = 0;
    hy_of(m)->history.resize(3001, 1000);
    step(m, "stbl_step_n 8 positions at 3001 (IndexPool)", stbl_step_n(m, toks.data(), 8, nullptr, nx));
    step(m, "stbl_rollback keep 5", stbl_rollback(m, 5));
    step(m, "stbl_draft at 3006 (recalled groups)", stbl_draft(m, 7, ids, conf));
    step(m, "stbl_step_n 3 positions across a group end", stbl_step_n(m, toks.data(), 3, nullptr, nx));
    const size_t ss = stbl_state_size(m);
    printf("%-58s %zu bytes\n", "stbl_state_size at the position", ss);
    stbl_reset(m);
    step(m, "stbl_reset, stbl_step_n 2 positions", stbl_step_n(m, toks.data(), 2, nullptr, nx));
    // the layer-wise prefill (from 64 positions): Engram batch reads, groups of 8 through the decode steps, the experts by expert
    std::vector<int> big;
    for (int i = 0; i < 300; i++) big.push_back(i == 7 ? 120002 : 2000 + 13 * i);
    stbl_reset(m);
    step(m, "stbl_prefill 300 tokens (layer-wise)", stbl_prefill(m, big.data(), (int)big.size(), logits.data()));
    step(m, "stbl_draft after the layer-wise prefill", stbl_draft(m, 9, ids, conf));
    step(m, "verify: stbl_step_n 6 positions", stbl_step_n(m, v, 6, nullptr, nx));
    step(m, "stbl_rollback keep 3", stbl_rollback(m, 3));
    step(m, "stbl_prefill 100 more tokens (layer-wise, a second pass)", stbl_prefill(m, big.data(), 100, logits.data()));
    stbl_close(m);
    printf("smoke: %s\n", fails ? "FAIL" : "every step ran");
    return fails ? 1 : 0;
}
