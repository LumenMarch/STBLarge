// GLM-5.3-Flash, no GPU: the recipe's host side through whole forwards on the stand-in checkpoint (fake_ckpt.py), the kernels
// no-op stubs and the CUDA runtime the recording stubs (scripts/generic_v1/inc-rec): nothing is computed, but every host step
// runs: the load (config, FP8 128 x 128 linears, the segment table with resident companion scales, the MTP layer and its expert
// group), the forward loop over 45 layers (dense layers 0 .. 2, KDA with its pending fold count, MLA with the k-pool indexer
// past 2048 keys, the MoE's routing and expert reads from the shards), multi-position forwards and rollbacks (kRecurrent's
// pending count), the MTP draft round (serial head: flush, first step, later steps), the layer-wise prefill (two passes), and
// the session save (state_fold first) and load. Exits 0 when no step throws and the recurrent bookkeeping holds.
//   smoke DIR [lens]
#include "model.cu"

static int fails = 0;
static void step(stbl_model *m, const char *what, int64_t rc) {
    printf("%-60s %s (pos %d, pending %d, parity %d)\n", what, rc < 0 ? "FAIL" : "ok", stbl_pos(m), m->rec_pend, m->rec_par);
    if (rc < 0) printf("    %s\n", stbl_error(m)), fails++;
}
static void expect(bool ok, const char *what) {
    printf("%-60s %s\n", what, ok ? "ok" : "FAIL");
    fails += !ok;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (const char *k : {"STBL_CALIB=0", "STBL_DIRECT_SLOT=0", "STBL_URING=0", "STBL_HEAD_SCREEN=0", "STBL_EMBED_RESIDENT=1", "STBL_DSPARK=1"})
        putenv((char *)k);
    // smoke DIR lens: the look-ahead lens and the prefetch on (their host side: the lens's queueing, the guesses from its scores)
    if (argc < 3 || strcmp(argv[2], "lens")) putenv((char *)"STBL_PREFETCH=0");
    char err[512] = {};
    stbl_model *m = stbl_open(argv[1], 4096, 1024, err, sizeof err);
    if (!m) return fprintf(stderr, "stbl_open: %s\n", err), 1;
    GlmState &s = *glm_of(m);
    printf("load: %d layers (%d KDA), %zu state entries (recurrent %d), %zu expert groups, slot %llu B, resident %.3f GB\n",
           m->c.layers, s.nkda, m->state.e.size(), (int)m->state.recurrent, m->xg.size(), (unsigned long long)m->ec.slot_bytes,
           m->resident / 1e9);
    expect(m->xg.size() == (size_t)m->c.layers + 1 && m->drafter, "MTP expert group after the main layers");
    expect(m->L[3].xs.seg[0].cs_bytes == 2048 && m->L[3].xs.cs_host[2], "companion scales in the segment table");
    std::vector<int> toks;
    for (int i = 0; i < 21; i++) toks.push_back(1000 + 37 * i);
    std::vector<float> logits(m->c.vocab);
    step(m, "stbl_prefill 21 tokens (forwards of 8)", stbl_prefill(m, toks.data(), (int)toks.size(), logits.data()));
    int nx[kMaxPos];
    step(m, "stbl_step_n 1 position", stbl_step_n(m, toks.data(), 1, nullptr, nx));
    expect(m->rec_pend == 1, "one position pending after a 1-position forward");
    step(m, "stbl_step_n 6 positions", stbl_step_n(m, toks.data(), 6, nullptr, nx));
    step(m, "stbl_rollback keep 2", stbl_rollback(m, 2));
    expect(m->rec_pend == 2, "rollback keeps 2 pending (no copy)");
    int ids[8];
    float conf[8];
    step(m, "stbl_draft (MTP, 3 drafts, serial head)", stbl_draft(m, 5, ids, conf));
    step(m, "stbl_draft_auto (the conf auto rule)", stbl_draft_auto(m, 5, ids, conf, 0.1, 0.01, 0.005));
    for (int &id : ids) id = std::max(0, std::min(id, m->c.vocab - 1));
    int v[4] = {5, ids[0], ids[1], ids[2]};
    step(m, "verify: stbl_step_n 4 positions", stbl_step_n(m, v, 4, nullptr, nx));
    step(m, "stbl_rollback keep 1", stbl_rollback(m, 1));
    // the session: save folds the pending positions first, load starts with none
    std::vector<uint8_t> buf(stbl_state_size(m));
    step(m, "stbl_state_save (state_fold first)", stbl_state_save(m, buf.data(), buf.size()));
    expect(m->rec_pend == 0, "nothing pending after the save");
    step(m, "stbl_step_n 3 positions", stbl_step_n(m, toks.data(), 3, nullptr, nx));
    step(m, "stbl_state_load", stbl_state_load(m, buf.data(), buf.size()));
    expect(m->rec_pend == 0, "nothing pending after the load");
    step(m, "stbl_step_n 2 positions after the load", stbl_step_n(m, toks.data(), 2, nullptr, nx));
    // past 2048 keys: the indexer's scores and picks, the MTP's reused picks
    m->pos = 3001, m->batch_n = 0, m->rec_pend = 0;
    step(m, "stbl_step_n 8 positions at 3001 (k-pool picks)", stbl_step_n(m, toks.data(), 8, nullptr, nx));
    step(m, "stbl_rollback keep 5", stbl_rollback(m, 5));
    step(m, "stbl_step_n 1 position", stbl_step_n(m, toks.data(), 1, nullptr, nx));
    step(m, "stbl_draft at 3007 (picked keys reused)", stbl_draft(m, 7, ids, conf));
    step(m, "stbl_step_n 3 positions across a group end", stbl_step_n(m, toks.data(), 3, nullptr, nx));
    printf("%-60s %zu bytes\n", "stbl_state_size at the position", stbl_state_size(m));
    stbl_reset(m);
    step(m, "stbl_reset, stbl_step_n 2 positions", stbl_step_n(m, toks.data(), 2, nullptr, nx));
    std::vector<int> big;
    for (int i = 0; i < 300; i++) big.push_back(2000 + 13 * i);
    stbl_reset(m);
    step(m, "stbl_prefill 300 tokens (layer-wise)", stbl_prefill(m, big.data(), (int)big.size(), logits.data()));
    expect(m->rec_pend == 0, "nothing pending after the layer-wise prefill");
    step(m, "stbl_draft after the layer-wise prefill", stbl_draft(m, 9, ids, conf));
    step(m, "verify: stbl_step_n 4 positions", stbl_step_n(m, v, 4, nullptr, nx));
    step(m, "stbl_rollback keep 3", stbl_rollback(m, 3));
    step(m, "stbl_prefill 100 more tokens (layer-wise, pending folded)", stbl_prefill(m, big.data(), 100, logits.data()));
    expect(m->rec_pend == 0, "nothing pending after the second pass");
    stbl_close(m);
    printf("smoke: %s\n", fails ? "FAIL" : "every step ran");
    return fails ? 1 : 0;
}
