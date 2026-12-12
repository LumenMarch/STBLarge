// Qwen4-35B-A3B's entry header (core/parts.h): model_type qwen4_moe runs the qwen4_exp recipe (models/qwen4_exp/): Transformers'
// Qwen4Moe* classes are Qwen4Exp*'s with other sizes (modular_qwen4_moe.py), which the recipe takes from config.json. Its own
// files here are the Python layer's (model.json, chat.py, tools.py, the official chat encoding encoding_qwen4.py).
#if STBL_MODEL_PART == STBL_PART_REGISTRY
{"qwen4_moe", "Qwen4MoeForConditionalGeneration", qwen4_moe_recipe},
#elif STBL_MODEL_PART == STBL_PART_CONC_TABLE
{"qwen4_moe", &kQwConcOps},  // the recipe's sequence slots (models/qwen4_exp/conc.cu)
#endif
