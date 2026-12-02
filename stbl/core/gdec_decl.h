// STBL_GDEC (core/gdec_store.cu, included at the end of stbl/model.cu): the declarations the load, the reader setup and the close
// call. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after core/derived_decl.h.
struct GdecStore;
bool gdec_xopen(stbl_model *m, const std::string &ckpt);  // in place of ent_open when STBL_ENT names an x64 directory: sets m->gdec
void gdec_decide(const std::string &ckpt);                 // before the recipe's weights: the switches they follow (STBL_GDEC_P7)
uint64_t gdec_p7_open(stbl_model *m, uint64_t expert_bytes);  // STBL_GDEC_P7 after gdec_xopen: the 7-bit slots' bytes (else expert_bytes)
void gdec_xfds(stbl_model *m);                            // the derived files' read descriptors (m->gdec set), after the shards'
void gdec_open(stbl_model *m);                            // after the reader's switches; STBL_GDEC=1 needs m->gdec (else: off)
int gdec_extra(const stbl_model *m);                      // reader buffers it holds pieces in (STBL_GDEC_HOLD), beside the reader's depth
void gdec_uring_loop(stbl_model *m);                      // the io_uring reader of an x64 directory (instead of uring_loop_ent)
void gdec_close(stbl_model *m);                           // after the reader has stopped (in place of ent_close)
void kc11_uring_loop(stbl_model *m);
void (*gdec_reader_for(const stbl_model *m))(stbl_model *);
uint64_t kc11_index_bytes(const stbl_model *m);
uint64_t kc13_open_store(stbl_model *, uint64_t);
void glm_expert_gemv_10(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                        int rows, int k);
void glm_expert_batch_10(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
