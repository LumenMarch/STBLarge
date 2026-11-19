// split_engine.py: stbl/model.cu lines 4174-4193, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The routed experts in the checkpoint under `pre` (layers.L. / mtp.S.): gate w1, up w3, down w2, each FP4 codes
// (I8 [rows][cols / 2], value 2i in the low nibble) and E8M0 scales ([rows][cols / 32]) in one shard. A cache slot holds
// each as its codes, then its scales (STBL_MX_PACK=1: as 17-byte blocks, stbl_mxfp4_pack); returns the slot bytes.
uint64_t expert_srcs(const StDir &f, Layer &l, const std::string &pre, int experts) {
    const char *w[3] = {"w1", "w3", "w2"};
    for (int p = 0; p < 3; p++) {
        l.exp_src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = pre + "ffn.experts." + std::to_string(e) + "." + w[p];
            const StTensor *t = f.tensor(n + ".weight"), *s = f.tensor(n + ".scale");
            if (!t || !s || t->type != DT_I8 || s->type != DT_F8_E8M0 || t->nbytes != s->nbytes * 16 ||
                t->shard != s->shard || (e && s->nbytes * 17 != l.exp_bytes[p]))
                throw std::runtime_error("unexpected expert tensor " + n);
            l.exp_src[p][e] = {t->shard, t->offset, s->offset};
            l.exp_bytes[p] = s->nbytes * 17;
        }
    }
    return l.exp_bytes[0] + l.exp_bytes[1] + l.exp_bytes[2];
}
