// The derived expert stores' declarations for the load, the reader setup, the close and the recipes (the code is at the end of
// stbl/model.cu: core/derived_store.cu, core/f12_store.cu, core/ent_store.cu). Not a compile unit: stbl/model.cu includes it
// inside the anonymous namespace, after core/ent_decl.h.

// STBL_F12 (core/f12_store.cu): the f12 form of the routed experts the load took.
struct F12Store {
    std::string dir;
    std::vector<std::string> paths;  // the layers' files, read through stbl_model::rfd[shard0 + i] (ExpSrc::shard)
    int shard0 = 0;                  // the checkpoint's shards come first
    uint16_t *esc = nullptr;         // the escape list (u16 BF16 bits, all the matrices'), on the device
    uint64_t esc_n = 0;
    int f11 = 0;                     // STBL_F11 (core/f11_store.cu): the blocks are F11's, esc holds its exception bytes
};
// The derived copies' source sha256s their manifests lacked (core/derived_store.cu): written at the end of a load that
// succeeded (ok), else dropped.
void derived_writeback(bool ok);
F12Store *f12_open(stbl_model *m, const std::string &ckpt);  // after LoadStep::kWeights, before the slot size; nullptr with STBL_F12 off
void f12_fds(stbl_model *m);                                 // the f12 files' read descriptors, after the shards' in m->rfd
// STBL_F11 (core/f11_store.cu): the experts' F11 form, for a recipe whose expert kernels read it (at the end of its LoadStep::kWeights;
// the core's f12_open is then not called); nullptr with STBL_F11 off.
F12Store *f11_open(stbl_model *m, const std::string &ckpt);
