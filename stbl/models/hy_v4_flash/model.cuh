// Hy4-flash's entry header (core/parts.h): its files at the parts of the engine's compile unit.
#if STBL_MODEL_PART == STBL_PART_GLOBAL
#include "engram_hash.h"
#include "kernels.h"
#elif STBL_MODEL_PART == STBL_PART_TYPES
#include "state.h"
#elif STBL_MODEL_PART == STBL_PART_ACCESS
#include "access.h"
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "experts.cu"
#include "attn_mla.cu"
#include "engram.cu"
#include "recipe.cu"
#include "load.cu"
#include "dfly.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"hy_v4_flash", "HYV4FlashForConditionalGeneration", hy_v4_flash_recipe},
#elif STBL_MODEL_PART == STBL_PART_PREFILL
#include "prefill.cu"
#endif
