// The model recipe (S3 of the generic-engine migration; design 3.2): what a model gives the core's forward. The core
// runs the forward loop, the CUDA graph segments (graph_part, gkey), the MoE (routing, expert cache and reads) and the
// output head; a recipe queues the model's own steps of each layer around them. One subclass per model
// (models/<model_type>/recipe.cu), found by core/registry.cu from config.json. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/moe_sched.h.
//
// The calls are host-side and a few per layer (about ten, so some hundreds of virtual calls per forward); nothing in a hot
// loop (the per-piece reads, take_slot's scan, the per-position top-k, the experts' columns) goes through a recipe.
//
// A layer, as the core runs it (forward, block_front / block_back in core/engine_graph.cu):
//   layer_input(il)         host, before the front half (DeepSeek: the layer's Engram, the draft head's inputs)
//   front(il, part 0)       graph segment gkey(il, n, 0): may only queue work on m->st (no host sync, no host branch on
//                           the position: graph replays read it from m->d_pos)
//   front(il, part 1)       host, between the segments (DeepSeek: the attention's candidate blocks)
//   front(il, part 2)       graph segment gkey(il, n, 1), as part 0; it leaves the FFN input in m->xn and the stream the
//                           back half adds to in m->res; the core's moe_front follows in the same segment: the routers,
//                           lookahead_input(il) for the next layer's router, shared_ffn(il)
//   front_end(il)           host, after the segments
//   back(il)                after the core's moe (the experts' sum in m->sub): the stream for the next layer
// Still to come:
// list (S6), the layer-wise prefill's dense part (S7), the draft head (Drafter: S8).
class Recipe {
   public:
    virtual ~Recipe() = default;
    virtual const char *name() const = 0;  // the config.json model_type
    // The MoE layers' routing rule (core/router.h), from the checkpoint's config.
    virtual RouterSpec router(const CkptMeta &g) const = 0;
    // A forward's start (after the core's checks and undo log reset): embedding, row lookups, the stream's initial value.
    virtual void begin(stbl_model *m, const int *tokens, int n) = 0;
    virtual void layer_input(stbl_model *m, int il, int n) {}
    virtual void front(stbl_model *m, int il, int n, int part) = 0;
    virtual void front_end(stbl_model *m, int il, int n) {}
    // Host work once layer 0's front half is queued.
    virtual void begin_late(stbl_model *m, int n) {}
    // The next layer's router input [n][dim] from res, the stream after layer il's attention (moe_front, in the second
    // graph segment, when lookahead() and the guesses are on): queued on m->st, returns the buffer. Without one the next
    // layer's router reads this layer's FFN input (router2 beside the router).
    virtual bool lookahead(const stbl_model *m) const { return false; }
    virtual const float *lookahead_input(stbl_model *m, int il, const float *res, int n) { return nullptr; }
    // The shared FFN of layer il on its FFN input x (moe_front, after the router scores' event, in the second graph
    // segment; it runs on the GPU while the host routes): its output [n][dim] into m->moe_out, which the experts' sum adds.
    virtual void shared_ffn(stbl_model *m, int il, const float *x, int n) = 0;
    // Every buffer later positions read (core/state_list.h), in session order: called once at load, after the buffers exist.
    virtual void state(stbl_model *m, StateList &s) const = 0;
    // The routed experts' arithmetic of layer il (core/expert_store.h), taken once at load into Layer::xop.
    virtual const ExpertOp &expert_op(int il) const = 0;
    virtual void back(stbl_model *m, int il, int n) = 0;
    // After the last layer: the output head's input [n][dim] into m->xn.
    virtual void final_hidden(stbl_model *m, int n) = 0;
    // Part of gkey (0..3): the graph segments' buffers that alternate between forwards.
    virtual uint32_t graph_variant(const stbl_model *m, int il) const { return 0; }
    // The layer-wise prefill (core/prefill_pass.cu): the buffers of the recipe's dense part, allocated through a (whose
    // p.ncap / p.sub give the positions of a pass / of a sub-chunk); called once at load to count them, then per prefill.
    virtual void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {}
    // stbl_block_test: one layer at position pos on the caller's stream (its layout is the recipe's); returns 0.
    virtual int block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                           float *pre_out, int stage) {
        throw std::runtime_error(std::string(name()) + ": no layer test (stbl_block_test)");
    }
};
