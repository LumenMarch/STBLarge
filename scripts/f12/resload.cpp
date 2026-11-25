// STBL_F12_RES without a GPU: stbl_open on a stand-in checkpoint (scripts/f12/fake_small.py) with the environment's
// STBL_F12_RES, built like scripts/hy4_v1's programs (stbl/model.cu host-only, the kernels stubbed). Prints the load's error, or
// per layer the forms the attention's matrices took: with the switch, linear_gate, q_b_proj and o_proj in their wv12 form
// (Linear::type kHyWv12, s = w + the dense bytes) and every other matrix as before; without it, all BF16. DFly's matrices stay
// BF16 either way. RESLOAD_SKIP_SHAPE=ROWSxK: with the switch, matrices of that shape expected BF16 (the converter's --skip-shape).
//   resload DIR
#include "model.cu"

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    for (const char *k : {"STBL_CALIB=0", "STBL_PREFETCH=0", "STBL_DIRECT_SLOT=0", "STBL_URING=0", "STBL_HEAD_SCREEN=0", "STBL_EMBED_RESIDENT=1"})
        putenv((char *)k);
    char err[1024] = {};
    stbl_model *m = stbl_open(argv[1], 4096, 128, err, sizeof err);
    if (!m) return printf("stbl_open: %s\n", err), 1;
    const bool res = getenv("STBL_F12_RES") && strcmp(getenv("STBL_F12_RES"), "0") && getenv("STBL_F12_RES")[0];
    const HyState &s = *hy_of(m);
    int bad = 0, packed = 0, sr = 0, sk = 0;
    if (const char *e = getenv("RESLOAD_SKIP_SHAPE")) sscanf(e, "%dx%d", &sr, &sk);
    auto want = [&](const Linear &l) { return res && !(l.rows == sr && l.k == sk); };
    auto wv = [](const Linear &l) {
        return l.type == kHyWv12 && l.s == (const uint8_t *)l.w + wv12::dense_bytes(l.rows, l.k);
    };
    for (int il = 0; il < m->c.layers; il++) {
        const HyLayer &y = s.layer[il];
        const bool ok = wv(y.gate) == want(y.gate) && wv(y.q_b) == want(y.q_b) && wv(y.o) == want(y.o) && y.q_a.type == DT_BF16 &&
                        y.kv_a.type == DT_BF16 && y.kv_b.type == DT_BF16 && (!want(y.gate) || y.gate.rows == y.heads * s.c.vdim) &&
                        (!want(y.o) || y.o.k == y.heads * s.c.vdim) && (wv(y.q_b) || y.q_b.type == DT_BF16);
        packed += wv(y.gate) + wv(y.q_b) + wv(y.o);
        if (!ok) bad++;
        if (!ok || il < 2) printf("layer %d heads %d: gate %s %dx%d, q_b %s, o %s %dx%d, q_a / kv_a / kv_b BF16: %s\n", il, y.heads,
                                  wv(y.gate) ? "wv12" : "bf16", y.gate.rows, y.gate.k, wv(y.q_b) ? "wv12" : "bf16", wv(y.o) ? "wv12" : "bf16",
                                  y.o.rows, y.o.k, ok ? "ok" : "BAD");
    }
    printf("resload: %d layers, %d matrices in wv12 form (switch %s), %s\n", m->c.layers, packed, res ? "on" : "off", bad ? "BAD" : "all as expected");
    stbl_close(m);
    return bad ? 1 : 0;
}
