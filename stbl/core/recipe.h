// The model recipe (S3 of the generic-engine migration; design 3.2): what a model gives the core. One subclass per
// model (models/<model_type>/recipe.cu), found by core/registry.cu from config.json. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/moe_sched.h.
class Recipe {
   public:
    virtual ~Recipe() = default;
    virtual const char *name() const = 0;  // the config.json model_type
};
