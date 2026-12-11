// Pure-CUDA DeepSeek-V4.1 ViT + Aligner + image delimiter encoder (zero PyTorch).
// Compiled as a standalone CUDA unit linked last into libstbl.so; cuBLAS is opened lazily via dlopen (nothing linked).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

struct StDir;

struct DsVisionCfg {
    bool enabled = false;
    int n_layers = 32;
    int dim = 1024;
    int n_heads = 16;
    int inter_dim = 2816;
    int patch_size = 14;
    int downsample_ratio = 3;
    int max_image_tokens = 1024;
    int min_pixels = 295936;
    int out_dim = 5120;
    int image_token_id = 129264;
    float rope_theta = 10000.0f;
};

// Token type ids matching official inference/image_processor.py
enum DsVisionTokType : int {
    DS_VIS_IMAGE_START = 0,
    DS_VIS_IMAGE = 1,
    DS_VIS_IMAGE_NEW_LINE = 2,
    DS_VIS_IMAGE_END = 3,
};

struct DsVision;

// True when this binary was built with <cublas_v2.h> (runtime libcublas is still opened lazily via dlopen).
bool ds_vision_compiled();

// Load all 266 vision / aligner / image_* weights from the opened safetensors directory onto the GPU.
// Throws std::runtime_error on missing/mismatched tensors or CUDA/cuBLAS errors.
DsVision *ds_vision_create(const StDir &f, const DsVisionCfg &cfg, cudaStream_t st);
void ds_vision_free(DsVision *v);

// Encode one image's patches_f32 [n_vit_h * n_vit_w, 3 * patch_size^2] (row-major FP32)
// through ViT + Aligner and assemble the full image span [n_span, out_dim] BF16 (host uint16_t)
// using types[0..n_span-1] in {DS_VIS_IMAGE_START, DS_VIS_IMAGE, DS_VIS_IMAGE_NEW_LINE, DS_VIS_IMAGE_END}.
void ds_vision_encode_span(DsVision *v, const float *patches_f32, int n_vit_h, int n_vit_w,
                           const int *types, int n_span, uint16_t *out_bf16, cudaStream_t st);
