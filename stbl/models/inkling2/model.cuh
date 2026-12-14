// Inkling 2's entry header (core/parts.h).
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "kernels.h"
#include "../qwen4_exp/res_io.h"  // STBL_F11_RES's reading and checks (the qwen recipe's res_io.cpp, its own compile unit)
#include "../qwen4_exp/vision.h"  // the sequence's images: their features in place of the placeholders' embeddings (vision_mm.cpp)
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "../../core/f11_format.h"
#include "recipe.cu"
#include "load.cu"
#include "experts.cu"
#include "drafter.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"inkling2", "Inkling2ForConditionalGeneration", inkling2_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill.cu"
#elif STBL_MODEL_PART == STBL_PART_CONC
#include "conc.cu"
#elif STBL_MODEL_PART == STBL_PART_CONC_TABLE
{"inkling2", &kIkConcOps},
#endif
