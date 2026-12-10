// Inkling 2's entry header (core/parts.h).
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kernels.h"
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "recipe.cu"
#include "load.cu"
#include "experts.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"inkling2", "Inkling2ForConditionalGeneration", inkling2_recipe},
#endif
