// GLM-5.3-Flash's entry header (core/parts.h; the engine collects it once the model-directory registration is in the base).
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kernels.h"
#include "res_io.h"  // STBL_F12_RES's reading and checks (res_io.cpp, its own compile unit)
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "../../core/wv12_format.h"
#include "recipe.cu"
#include "load.cu"
#include "attn.cu"
#include "experts.cu"
#include "res_copy.cu"  // STBL_F12_RES: GlmResRecipe
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"glm5_next", "Glm5NextForConditionalGeneration", glm5_next_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill.cu"
#include "mtp.cu"
#include "res_copy_pf.cu"  // STBL_F12_RES: GlmResRecipe::pf_alloc / pf_gemv / pf_front
#endif
