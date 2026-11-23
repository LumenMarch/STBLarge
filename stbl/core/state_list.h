// The state list (S6 of the generic-engine migration; design 3.4): every buffer that later positions read, declared by the
// recipe once at load (Recipe::state) in session order. From it the core makes the session's blocks (core/state.cu), saves
// and restores what a stall-time guess's front half writes, logs what a multi-position forward overwrites and rolls it back,
// and sizes those save areas (core/state_list.cu). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace, before core/engine.h.

enum class StateKind : uint8_t {
    kRing,       // `rows` rows, position p in row p % rows (DeepSeek's window KV, Hy4-flash's SWA ring): whole in a session
    kAppend,     // position p in row p / per, never rewritten (DeepSeek's compressed KV and index keys, per = the ratio): a
                 // session holds the rows up to the position; a rollback only moves the position back
    kSlot,       // `rows` rows rewritten in place, position p in row p % rows (DeepSeek's compressor half-block state)
    kRecurrent,  // one state (`rows` x `row` floats, whole in a session) that every position updates (GLM-5.3's KDA), kept by
                 // deferred commit: the buffer always holds the committed state; a forward's kernels read it, first fold into it
                 // the positions the last forward recorded and kept (stbl_model::rec_pend, from the record buffers of parity
                 // rec_par), write it back, and record their own positions in the other parity's buffers without committing
                 // them. So a rollback only lowers rec_pend (no copy), a stall-time guess reads it without writing (its
                 // `written` is false: nothing to save), a session save folds first (Recipe::state_fold) and the layer-wise
                 // prefill commits every position it runs. The recipe owns the record buffers.
};

struct StateEntry {
    StateKind kind;
    int layer;    // the layer whose forward writes it (0 .. layers - 1); a draft head's blocks: layers + block
    float *p;
    size_t row;   // floats per row
    int rows;     // rows allocated
    int per = 1;  // kAppend: positions per row
    bool written = true;     // whether its layer's forward writes it (what a guess saves); DeepSeek's index keys of a kv source
                             // layer without an indexer: no
    float **undo = nullptr;  // kRing: where the core puts this ring's undo rows [kMaxPos][row], which the kernel that writes
                             // the ring's rows fills (DeepSeek's stbl_win_write); without one the rows are logged by copy
};

struct StateList {
    std::vector<StateEntry> e;              // in session order
    std::vector<std::vector<int>> of;       // per layer (main, then draft blocks): its entries' indices
    std::vector<int64_t> *hist = nullptr;   // a word per position on the host (DeepSeek: the Engram history): saved, truncated
                                            // by a rollback
    bool recurrent = false;                 // some entry is kRecurrent (the core keeps rec_pend / rec_par)
};
