// The places where the models' code goes into the engine's compile unit (stbl/model.cu, prefill.cuh, core/registry.cu).
// Each model directory models/<model_type>/ has an entry header model.cuh that includes its files, each at one of these
// parts (#if STBL_MODEL_PART == STBL_PART_...); stbl/gen_models.sh writes build/models.gen.cuh, which includes every
// model's model.cuh (the directories sorted by name) and is itself included at each part with STBL_MODEL_PART set. So a
// model is added by its directory alone. A new model needs only GLOBAL / TYPES / ACCESS for its headers, RECIPE for its
// code, REGISTRY for its line of the recipe table and PREFILL for its layer-wise prefill; the other parts keep the
// DeepSeek-V4.1 recipe's files where they were among the core's (the same compile unit, so the same code). Not a compile
// unit: stbl/model.cu includes it at file scope.
#define STBL_PART_GLOBAL 1     // file scope, after stbl.h: the model's own C headers (its kernels' entry points)
#define STBL_PART_TYPES 2      // anonymous namespace, after core/recipe.h: the model's state types
#define STBL_PART_ACCESS 3     // anonymous namespace, after core/engine.h (stbl_model complete): accessors of its state
#define STBL_PART_UPLOAD 4     // after core/engine_upload.cu
#define STBL_PART_MOE 5        // before core/moe_sched.cu
#define STBL_PART_ATTN 6       // after core/moe_sched.cu
#define STBL_PART_ROWS 7       // after core/row_table.cu
#define STBL_PART_GUESS 8      // after core/moe_guess.cu
#define STBL_PART_SPEC 9       // after core/moe_predictor.cu
#define STBL_PART_HEAD 10      // after core/head.cu
#define STBL_PART_RECIPE 11    // after core/engine_graph.cu: the recipe (every core function before the forward is declared)
#define STBL_PART_REGISTRY 12  // inside core/registry.cu's table: {"model_type", "architectures[0]", factory},
#define STBL_PART_PREFILL 13   // prefill.cuh, after core/prefill.cu: the recipe's layer-wise prefill
#define STBL_PART_CONC 14      // anonymous namespace, last in stbl/model.cu (core/conc_types.h before it): the model's sequence slots and
                               // the steps of a batched forward that depend on the sequence (core/conc.cu), defining its ConcOps
#define STBL_PART_CONC_TABLE 15  // inside core/conc.cu's table: {"model_type", &its ConcOps},
#define STBL_PART_API 16         // extern "C", last in stbl/model.cu: model-specific C API entry points
