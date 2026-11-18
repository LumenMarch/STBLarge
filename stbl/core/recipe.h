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
//                           back half adds to in m->res; the core's moe_front (routers, shared expert) follows in the
//                           same segment
//   front_end(il)           host, after the segments
//   back(il)                after the core's moe (the experts' sum in m->sub): the stream for the next layer
// Still to come: the model description (ModelDesc, RouterSpec and the expert segment table, ExpertOp: S4), the state
// list (S6), the layer-wise prefill's dense part (S7), the draft head (Drafter: S8).
class Recipe {
   public:
    virtual ~Recipe() = default;
    virtual const char *name() const = 0;  // the config.json model_type
    // A forward's start (after the core's checks and undo log reset): embedding, row lookups, the stream's initial value.
    virtual void begin(stbl_model *m, const int *tokens, int n) = 0;
    // Whether this forward's host steps synchronize m->st (then the core queues no layer's front half early).
    virtual bool host_sync(const stbl_model *m, int n) const { return false; }
    virtual void layer_input(stbl_model *m, int il, int n) {}
    virtual void front(stbl_model *m, int il, int n, int part) = 0;
    virtual void front_end(stbl_model *m, int il, int n) {}
    // Host work once layer 0's front half is queued.
    virtual void begin_late(stbl_model *m, int n) {}
    virtual void back(stbl_model *m, int il, int n) = 0;
    // After the last layer: the output head's input [n][dim] into m->xn.
    virtual void final_hidden(stbl_model *m, int n) = 0;
    // Part of gkey (0..3): the graph segments' buffers that alternate between forwards.
    virtual uint32_t graph_variant(const stbl_model *m, int il) const { return 0; }
    // stbl_block_test: one layer at position pos on the caller's stream (its layout is the recipe's); returns 0.
    virtual int block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                           float *pre_out, int stage) {
        throw std::runtime_error(std::string(name()) + ": no layer test (stbl_block_test)");
    }
};
