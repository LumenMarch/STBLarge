// STBL_ENT (core/ent_store.cu, included at the end of stbl/model.cu): the declarations the load, the reader setup and the close
// call. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after core/io_uring.h.
struct EntStore;
EntStore *ent_open(stbl_model *m, const std::string &ckpt);  // after the expert groups exist; nullptr with STBL_ENT off
uint64_t ent_expert_disk_bytes(const stbl_model *m);         // an expert's mean bytes on the drive (the derived switches' E)
void ent_fds(stbl_model *m);                                 // the derived files' read descriptors, after the shards' in m->rfd
void ent_late(stbl_model *m);                                // the switches it does not run with: refuses them
void uring_loop_ent(stbl_model *m);                          // the io_uring reader with the decode (instead of uring_loop)
void ent_close(stbl_model *m);                               // after the reader has stopped
