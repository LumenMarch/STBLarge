// GLM-5.3-Flash's entry header (core/parts.h; the engine collects it once the model-directory registration is in the base).
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kernels.h"
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "recipe.cu"
#include "load.cu"
#include "attn.cu"
#include "experts.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"glm5_next", "Glm5NextForConditionalGeneration", glm5_next_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill.cu"
#include "mtp.cu"
#endif
