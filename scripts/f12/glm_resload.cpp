// STBL_F12_RES on GLM-5.3-Flash without a GPU: stbl_open on the stand-in checkpoint (scripts/glm_v1/fake_ckpt.py) with the
// environment's STBL_F12_RES, built like scripts/glm_v1's smoke (stbl/model.cu host-only, the kernels stubbed). Prints the load's
// error, or per layer the forms its matrices took: with the switch, every KDA layer's q_proj, k_proj, v_proj and o_proj in their
// wv12 form (GLinear::ws = w + the dense bytes) and every other matrix as before; without it, all BF16 (ws null). The MLA
// layers' and the draft head's matrices stay as they were either way.
//   glm_resload DIR
#include "model.cu"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (const char *k : {"STBL_CALIB=0", "STBL_PREFETCH=0", "STBL_DIRECT_SLOT=0", "STBL_URING=0", "STBL_HEAD_SCREEN=0", "STBL_EMBED_RESIDENT=1"})
        putenv((char *)k);
    char err[1024] = {};
    stbl_model *m = stbl_open(argv[1], 4096, 1024, err, sizeof err);
    if (!m) return printf("stbl_open: %s\n", err), 1;
    const bool res = getenv("STBL_F12_RES") && strcmp(getenv("STBL_F12_RES"), "0") && getenv("STBL_F12_RES")[0];
    const GlmState &s = *glm_of(m);
    const int HD = s.c.kda_heads * s.c.kda_hd;
    int bad = 0, packed = 0, kda = 0;
    auto wv = [](const GLinear &l) { return l.w && !l.fp8 && l.ws == (const float *)((const uint8_t *)l.w + wv12::dense_bytes(l.rows, l.k)); };
    auto bf = [](const GLinear &l) { return !l.fp8 && !l.ws && l.w; };
    for (int il = 0; il < m->c.layers; il++) {
        const GlmLayer &y = s.layer[il];
        bool ok;
        if (y.kda) {
            kda++;
            const GLinear *p4[4] = {&y.q, &y.k, &y.v, &y.o};
            ok = y.q.rows == HD && y.o.k == HD && bf(y.fa) && bf(y.fb) && bf(y.ga) && bf(y.gb) && bf(y.b);
            for (const GLinear *p : p4) ok &= res ? wv(*p) : bf(*p), packed += wv(*p);
        } else {
            ok = y.q_a.fp8 && y.q_b.fp8 && y.kv_a.fp8 && y.o_mla.fp8 && bf(y.kv_b) && bf(y.wq_b) && !wv(y.q) && !wv(y.o);
        }
        if (!ok) bad++;
        if (!ok || il < 4) printf("layer %d %s: q %s, k %s, v %s, o %s: %s\n", il, y.kda ? "KDA" : "MLA", wv(y.q) ? "wv12" : "bf16",
                                  wv(y.k) ? "wv12" : "bf16", wv(y.v) ? "wv12" : "bf16", wv(y.kda ? y.o : y.o_mla) ? "wv12" : (y.kda ? "bf16" : "fp8"), ok ? "ok" : "BAD");
    }
    printf("glm_resload: %d layers (%d KDA), %d matrices in wv12 form (switch %s, recipe %s), %s\n", m->c.layers, kda, packed, res ? "on" : "off",
           dynamic_cast<GlmRecipe *>(m->recipe.get()) ? "GlmRecipe" : dynamic_cast<GlmResRecipe *>(m->recipe.get()) ? "GlmResRecipe" : "?",
           bad ? "BAD" : "all as expected");
    stbl_close(m);
    return bad ? 1 : 0;
}
