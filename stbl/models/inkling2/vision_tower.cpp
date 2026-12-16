// Inkling 2 Small's vision tower as an object of its own (vision.h): config.json's vision_config and model.visual.* read by a StDir
// of its own (nothing of the engine's model is touched), BF16 weights uploaded as stored (q, k and v stacked into one matrix, row for
// row the same products), then Inkling2VisionModel.forward (modeling_inkling2.py 1609-1647) step by step: the cells cut into patches
// and their linear embedding (no bias), the class token and the learned 32 x 32 position grid interpolated to each image's patch grid
// (vision_utils.py 191-297: bilinear, align_corners false, the patches in merge-block order), pre_layernorm, per layer LayerNorm,
// q / k / v, the pairwise axial RoPE (rows and columns from 1, the class token at (0, 0)), attention within each image (its class
// token and patches: one segment an image), out_proj, the layer scale's residual, LayerNorm, fc1, erf GELU, fc2, the layer scale's
// residual; then each image token's M x M patch rows side by side (class tokens left out) through proj_in, erf GELU, proj_out.
// The GEMMs are the GLM tower's tiled BF16 form reading BF16 inputs (raster group 4), copied with this tower's epilogues
// (kernels_vision.cu stbl_iv_linear: the RoPE into the attention's pack, the GELU into BF16, the layer scale's residual into the
// stream: no pass of their own); the attention is the GLM tower's head-dim-64 default variant 10 writing BF16. Every GEMM input is
// BF16 bits, the residual stream fp32; one encode's buffers are one allocation. A host compile unit.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/glm5_next/vision.h"
#include "models/inkling2/vision.h"
#include "models/qwen4_exp/vision.h"
#include "safetensors.h"

namespace {

const char *const kIvPre = "model.visual.";

struct IvCfg {
    int depth = 0, dim = 0, heads = 0, hd = 0, inter = 0, patch = 0, merge = 0, side = 0, proj = 0, out = 0;
    float eps = 0, theta = 0;
    int pk() const { return 3 * patch * patch; }
    int cell() const { return merge * patch; }
};

constexpr int kIvAttnVar = 10;  // the attention's variant (the GLM tower's default, STBL_GV_FAST_ATTN)

struct IvLayer {
    const uint16_t *n1w, *n1b, *n2w, *n2b, *ls1, *ls2;
    GvLinear qkv, o, fc1, fc2;
};

void iv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

// config.json's vision_config (Inkling2VisionConfig's names and defaults; rope_theta: the class's default axial 10000) with the
// checks the steps need
void iv_cfg(const char *dir, IvCfg &c) {
    CkptMeta g;
    g.add_json(std::string(dir) + "/config.json", "vision_config", "v.");
    if (!g.kv.count("v.hidden_size")) throw std::runtime_error("vision tower: config.json has no vision_config");
    auto u = [&](const char *k, int d) { return g.kv.count(std::string("v.") + k) ? (int)g.u32(std::string("v.") + k) : d; };
    auto f = [&](const char *k, double d) { return g.kv.count(std::string("v.") + k) ? (double)g.f32(std::string("v.") + k) : d; };
    c.dim = u("hidden_size", 1024), c.depth = u("num_hidden_layers", 23), c.heads = u("num_attention_heads", 16);
    c.patch = g.kv.count("v.native_patch_size") ? u("native_patch_size", 20) : u("patch_size", 20);
    c.merge = g.kv.count("v.adapter_merge_size") ? u("adapter_merge_size", 2) : u("spatial_merge_size", 2);
    c.side = u("posemb_grid_size", 32), c.proj = u("projection_hidden_dim", 4096), c.out = u("text_hidden_size", 4608);
    c.inter = g.kv.count("v.intermediate_size") ? u("intermediate_size", 0) : (int)(c.dim * f("mlp_ratio", 4.0));
    c.eps = (float)f("layer_norm_eps", 1e-5), c.theta = (float)f("rope_parameters.rope_theta", 10000.0);
    c.hd = c.heads ? c.dim / c.heads : 0;
    if (g.kv.count("v.hidden_act") && (g.strs("v.hidden_act").empty() || g.strs("v.hidden_act")[0] != "gelu"))
        throw std::runtime_error("vision tower: hidden_act is not gelu");
    if (g.kv.count("v.projector_bias") && g.strs("v.projector_bias").size() && g.strs("v.projector_bias")[0] == "1")  // JSON true is "1" (CkptMeta)
        throw std::runtime_error("vision tower: projector_bias true (this tower is written for none)");
    if (g.kv.count("v.num_channels") && u("num_channels", 3) != 3) throw std::runtime_error("vision tower: num_channels is not 3");
    if (!c.heads || c.dim % c.heads || c.hd != 64 || c.dim % 16 || c.inter % 16 || c.pk() % 8 || c.proj % 16 || c.out % 8 ||
        c.merge < 1 || c.side < 2 || (c.merge * c.merge * c.dim) % 16)
        throw std::runtime_error("vision tower: sizes this tower is not written for");
}

// one encode's tables and buffer sizes from its grid (tokens; t must be 1), as the official helpers lay them out
struct IvPlan {
    long tokens = 0, patches = 0, S = 0;
    std::vector<int> src, taps, pos, cu;  // [S], [patches][4], [S][2], [images + 1]
    std::vector<float> wts;              // [patches][4]
    std::vector<size_t> dev;             // the device buffers in encode's order (bytes)
};

// the axis taps of _interpolation_axis_taps_weights (bilinear, align_corners false, border), fp32 as torch computes them
void iv_axis(int index, int size, int side, int *tap, float *w) {
    const float src = ((float)index + 0.5f) * (float)side / (float)size - 0.5f;
    const float fl = floorf(src);
    for (int o = 0; o < 2; o++) {
        const long raw = (long)fl + o;
        tap[o] = (int)std::min<long>(std::max<long>(raw, 0), side - 1);
        const float dist = fabsf(src - fl - (float)o);
        w[o] = std::max(1.f - dist, 0.f);
    }
}

IvPlan iv_plan(const IvCfg &c, const int *grid, int images) {
    IvPlan p;
    const int M = c.merge;
    p.cu.push_back(0);
    for (int i = 0; i < images; i++) {
        const int T = grid[3 * i], R = grid[3 * i + 1], C = grid[3 * i + 2];
        if (T != 1 || R <= 0 || C <= 0) throw std::runtime_error("vision tower: grid " + std::to_string(i) + " is not (1, rows, cols)");
        const int h = R * M, w = C * M, bw = w / M;
        p.src.push_back(-1), p.pos.push_back(0), p.pos.push_back(0);  // the class token at (0, 0)
        for (int q = 0; q < h * w; q++) {
            const int in_col = q % M, in_row = (q / M) % M, bcol = (q / (M * M)) % bw, brow = q / (M * M * bw);
            const int row = brow * M + in_row, col = bcol * M + in_col;
            int ht[2], wt[2];
            float hw[2], ww[2];
            iv_axis(row, h, c.side, ht, hw);
            iv_axis(col, w, c.side, wt, ww);
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) p.taps.push_back(ht[a] * c.side + wt[b]), p.wts.push_back(hw[a] * ww[b]);
            p.src.push_back((int)p.patches++), p.pos.push_back(row + 1), p.pos.push_back(col + 1);
        }
        p.cu.push_back(p.cu.back() + h * w + 1);
        p.tokens += (long)R * C;
    }
    p.S = p.patches + images;
    if (p.S > 65535L * 16 || p.tokens <= 0) throw std::runtime_error("vision tower: " + std::to_string(p.S) + " rows in one encode");
    const size_t S = p.S, P = p.patches, T = p.tokens, D = c.dim, f = 4;
    const size_t b = 2, I = c.inter;
    p.dev = {T * c.cell() * c.cell() * 3 * b,                     // 0 cells
             P * c.pk() * b,                                      // 1 the patches' values (BF16)
             P * D * f,                                           // 2 pe
             S * D * f, S * D * b, S * D * f,                     // 3 h, 4 xn (BF16), 5 the embedding before pre_layernorm
             3 * S * D * b, S * D * b, S * I * b,                 // 6 the pack, 7 the attention (BF16), 8 fc1's GELU (BF16)
             T * c.merge * c.merge * D * b, T * c.proj * b,       // 9 patch rows, 10 proj_in's GELU (BF16)
             std::max({S * D, T * (size_t)c.out}) * b,            // 11 BF16 staging and the features
             S * 4, P * 16, P * 16, S * 8, p.cu.size() * 4, (size_t)c.hd / 4 * 4};  // 12 src, 13 taps, 14 wts, 15 pos, 16 cu, 17 inv
    return p;
}

long long iv_weight_bytes(const IvCfg &c) {
    const long long D = c.dim, md = (long long)c.merge * c.merge * D;
    long long b = D * c.pk() + (long long)c.side * c.side * D + 2 * D + 2 * D;  // patch, table, cls x 2, ln_pre
    b += c.depth * (6 * D + 3 * D * D + 3 * D + D * D + D + (long long)c.inter * D + c.inter + D * c.inter + D);
    b += (long long)c.proj * md + (long long)c.out * c.proj;
    return 2 * b;
}

struct IvOwned {
    StDir f;
    std::vector<void *> dev;
    std::vector<IvLayer> layer;
    cudaStream_t st = nullptr;
};

}  // namespace

struct IvTower {
    IvCfg c;
    IvOwned o;
    const uint16_t *pos = nullptr, *cls = nullptr, *cls_pos = nullptr, *pre_w = nullptr, *pre_b = nullptr;
    GvLinear patch, m1, m2;
    long long last_ws = 0;
};

namespace {

void *iv_up(IvTower &t, const void *src, size_t bytes) {
    void *d = nullptr;
    iv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    t.o.dev.push_back(d);
    iv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

const StTensor &iv_need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(kIvPre + name);
    if (!t) throw std::runtime_error("vision tower: no tensor " + std::string(kIvPre) + name);
    return *t;
}

// NAME, BF16 of count values (shape [rows][k] for a matrix), uploaded as stored
const uint16_t *iv_bf16(IvTower &t, const std::string &name, size_t count) {
    const StTensor &x = iv_need(t.o.f, name);
    if (x.type != DT_BF16 || x.nbytes != count * 2)
        throw std::runtime_error("vision tower: " + std::string(kIvPre) + name + " is not BF16 of " + std::to_string(count) + " values");
    return (const uint16_t *)iv_up(t, t.o.f.data(x), x.nbytes);
}

GvLinear iv_lin(IvTower &t, const std::string &name, int rows, int k, bool bias) {
    GvLinear l;
    l.rows = rows, l.k = k;
    l.w = iv_bf16(t, name + ".weight", (size_t)rows * k);
    l.bias = bias ? iv_bf16(t, name + ".bias", rows) : nullptr;
    return l;
}

// q, k and v stacked: rows [q; k; v] of [dim][dim] each, their biases likewise (each output row the same products as its own layer's)
GvLinear iv_qkv(IvTower &t, const std::string &b, int dim) {
    std::vector<uint16_t> w((size_t)3 * dim * dim), bias((size_t)3 * dim);
    const char *nm[3] = {"q_proj", "k_proj", "v_proj"};
    for (int i = 0; i < 3; i++) {
        const StTensor &x = iv_need(t.o.f, b + "self_attn." + nm[i] + ".weight"), &y = iv_need(t.o.f, b + "self_attn." + nm[i] + ".bias");
        if (x.type != DT_BF16 || x.nbytes != (size_t)dim * dim * 2 || y.type != DT_BF16 || y.nbytes != (size_t)dim * 2)
            throw std::runtime_error("vision tower: " + std::string(kIvPre) + b + "self_attn." + nm[i] + " is not BF16 [" + std::to_string(dim) + "]");
        memcpy(w.data() + (size_t)i * dim * dim, t.o.f.data(x), x.nbytes);
        memcpy(bias.data() + (size_t)i * dim, t.o.f.data(y), y.nbytes);
    }
    GvLinear l;
    l.rows = 3 * dim, l.k = dim;
    l.w = (const uint16_t *)iv_up(t, w.data(), w.size() * 2);
    l.bias = (const uint16_t *)iv_up(t, bias.data(), bias.size() * 2);
    return l;
}

void iv_free(IvTower *t) {
    for (void *p : t->o.dev) cudaFree(p);
    t->o.dev.clear();
    if (t->o.st) cudaStreamDestroy(t->o.st), t->o.st = nullptr;
}

void put_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

}  // namespace

extern "C" IvTower *stbl_iv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<IvTower> t(new IvTower);
    try {
        IvCfg &c = t->c;
        iv_cfg(dir, c);
        std::string e;
        if (!t->o.f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
        const int D = c.dim, md = c.merge * c.merge * D;
        t->patch = iv_lin(*t, "backbone.embeddings.patch_embedding", D, c.pk(), false);
        t->pos = iv_bf16(*t, "backbone.embeddings.position_embedding", (size_t)c.side * c.side * D);
        t->cls = iv_bf16(*t, "backbone.embeddings.class_embedding", D);
        t->cls_pos = iv_bf16(*t, "backbone.embeddings.cls_position_embedding", D);
        t->pre_w = iv_bf16(*t, "backbone.ln_pre.weight", D), t->pre_b = iv_bf16(*t, "backbone.ln_pre.bias", D);
        t->o.layer.resize(c.depth);
        for (int i = 0; i < c.depth; i++) {
            const std::string b = "backbone.layers." + std::to_string(i) + ".";
            IvLayer &l = t->o.layer[i];
            l.n1w = iv_bf16(*t, b + "ln_1.weight", D), l.n1b = iv_bf16(*t, b + "ln_1.bias", D);
            l.n2w = iv_bf16(*t, b + "ln_2.weight", D), l.n2b = iv_bf16(*t, b + "ln_2.bias", D);
            l.ls1 = iv_bf16(*t, b + "ls_1.gamma", D), l.ls2 = iv_bf16(*t, b + "ls_2.gamma", D);
            l.qkv = iv_qkv(*t, b, D);
            l.o = iv_lin(*t, b + "self_attn.out_proj", D, D, true);
            l.fc1 = iv_lin(*t, b + "mlp.c_fc", c.inter, D, true), l.fc2 = iv_lin(*t, b + "mlp.c_proj", D, c.inter, true);
        }
        t->m1 = iv_lin(*t, "proj_in", c.proj, md, false), t->m2 = iv_lin(*t, "proj_out", c.out, c.proj, false);
        if (t->o.f.tensor(std::string(kIvPre) + "proj_in.bias") || t->o.f.tensor(std::string(kIvPre) + "proj_out.bias"))
            throw std::runtime_error("vision tower: the projector has biases (this tower is written for none)");
        iv_ck(cudaStreamCreateWithFlags(&t->o.st, cudaStreamNonBlocking), "stream");
        fprintf(stderr, "stbl: inkling2: vision tower: %d layers of %d (%d heads), patch %d, merge %d -> %d, grid %d, theta %g, %.2f GiB\n",
                c.depth, D, c.heads, c.patch, c.merge, c.out, c.side, (double)c.theta, iv_weight_bytes(c) / 1073741824.0);
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        iv_free(t.get());
        return nullptr;
    }
    return t.release();
}

extern "C" void stbl_iv_close(IvTower *t) {
    if (!t) return;
    iv_free(t);
    delete t;
}

extern "C" long long stbl_iv_last_ws(const IvTower *t) { return t ? t->last_ws : 0; }

extern "C" int stbl_iv_need_bytes(const char *dir, long tokens, long long *out, char *err, int errlen) {
    try {
        IvCfg c;
        iv_cfg(dir, c);
        if (tokens <= 0) throw std::runtime_error("vision tower: tokens " + std::to_string(tokens));
        const int g[3] = {1, 1, (int)tokens};
        const IvPlan p = iv_plan(c, g, 1);
        long long ws = 0;
        for (size_t b : p.dev) ws += (long long)(b + 255) / 256 * 256;
        out[0] = iv_weight_bytes(c), out[1] = ws;
        out[2] = (long long)(p.src.size() + p.taps.size() + p.pos.size() + p.cu.size()) * 4 + (long long)p.wts.size() * 4;
        out[3] = p.patches * c.dim + p.S * c.dim * (2 + c.depth) + p.tokens * (c.proj + c.out);
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_iv_encode(IvTower *t, const uint16_t *cells, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err,
                              int errlen) {
    std::vector<void *> tmp;
    try {
        const IvCfg &c = t->c;
        const cudaStream_t st = t->o.st;
        const IvPlan p = iv_plan(c, grid, images);
        const int D = c.dim, S = (int)p.S, P = (int)p.patches, T = (int)p.tokens;
        std::vector<uint8_t *> b;
        long long ws = 0;
        for (size_t bytes : p.dev) ws += (long long)(bytes + 255) / 256 * 256;
        void *base = nullptr;
        iv_ck(cudaMalloc(&base, (size_t)ws), "cudaMalloc");
        tmp.push_back(base);
        b.resize(p.dev.size());
        {  // the buffers' offsets, each rounded up to 256 bytes
            size_t off = 0;
            for (size_t i = 0; i < p.dev.size(); i++) b[i] = (uint8_t *)base + off, off += (p.dev[i] + 255) / 256 * 256;
        }
        t->last_ws = ws;
        uint16_t *dcells = (uint16_t *)b[0], *Xb = (uint16_t *)b[1], *XNb = (uint16_t *)b[4], *pack = (uint16_t *)b[6], *Ab = (uint16_t *)b[7];
        uint16_t *F1b = (uint16_t *)b[8], *PRb = (uint16_t *)b[9], *M1b = (uint16_t *)b[10], *ob = (uint16_t *)b[11];
        float *PE = (float *)b[2], *H = (float *)b[3], *E = (float *)b[5];
        int *dsrc = (int *)b[12], *dtaps = (int *)b[13], *dpos = (int *)b[15], *dcu = (int *)b[16];
        float *dwts = (float *)b[14], *dinv = (float *)b[17];
        std::vector<float> inv(c.hd / 4);
        const int spatial = c.hd / 2;
        for (int i = 0; i < c.hd / 4; i++) inv[i] = 1.f / powf(c.theta, (float)(2 * i) / (float)spatial);
        auto put = [&](void *d, const void *s, size_t bytes) { iv_ck(cudaMemcpyAsync(d, s, bytes, cudaMemcpyHostToDevice, st), "copy"); };
        put(dcells, cells, (size_t)T * c.cell() * c.cell() * 3 * 2);
        put(dsrc, p.src.data(), p.src.size() * 4), put(dtaps, p.taps.data(), p.taps.size() * 4), put(dwts, p.wts.data(), p.wts.size() * 4);
        put(dpos, p.pos.data(), p.pos.size() * 4), put(dcu, p.cu.data(), p.cu.size() * 4), put(dinv, inv.data(), inv.size() * 4);
        size_t at = 0;
        auto rec_b = [&](const uint16_t *bits, size_t count) {
            if (!dump) return;
            iv_ck(cudaMemcpyAsync(dump + at, bits, count * 2, cudaMemcpyDeviceToHost, st), "dump");
            iv_ck(cudaStreamSynchronize(st), "dump");
            at += count;
        };
        auto rec = [&](const float *src, size_t count) {
            if (!dump) return;
            stbl_qv_bf16_out(ob, src, count, st);
            rec_b(ob, count);
        };
        auto lin = [&](int kind, float *y, uint16_t *yb, const GvLinear &l, const uint16_t *xb, int n, const uint16_t *gamma = nullptr) {
            stbl_iv_linear(kind, y, yb, xb, l.w, l.bias, l.rows, l.k, n, gamma, dpos, dinv, c.heads, c.hd, st);
        };
        stbl_iv_cells(Xb, dcells, T, c.patch, c.merge, st);
        lin(kIvF32, PE, nullptr, t->patch, Xb, P);
        rec(PE, (size_t)P * D);
        stbl_iv_embed(E, PE, dsrc, dtaps, dwts, t->pos, t->cls, t->cls_pos, S, D, st);
        rec(E, (size_t)S * D);
        stbl_iv_layernorm(H, nullptr, E, t->pre_w, t->pre_b, S, D, c.eps, st);
        rec(H, (size_t)S * D);
        for (int i = 0; i < c.depth; i++) {
            const IvLayer &l = t->o.layer[i];
            stbl_iv_layernorm(nullptr, XNb, H, l.n1w, l.n1b, S, D, c.eps, st);
            lin(kIvQkv, nullptr, pack, l.qkv, XNb, S);
            stbl_gv_attn_v(kIvAttnVar, nullptr, Ab, pack, dcu, images, S, c.heads, st);
            lin(kIvRes, H, nullptr, l.o, Ab, S, l.ls1);
            stbl_iv_layernorm(nullptr, XNb, H, l.n2w, l.n2b, S, D, c.eps, st);
            lin(kIvGelu, nullptr, F1b, l.fc1, XNb, S);
            lin(kIvRes, H, nullptr, l.fc2, F1b, S, l.ls2);
            rec(H, (size_t)S * D);
        }
        stbl_iv_patch_rows(PRb, H, dsrc, S, D, st);
        lin(kIvGelu, nullptr, M1b, t->m1, PRb, T);
        rec_b(M1b, (size_t)T * c.proj);
        lin(kIvBits, nullptr, ob, t->m2, M1b, T);
        rec_b(ob, (size_t)T * c.out);
        iv_ck(cudaMemcpyAsync(out, ob, (size_t)T * c.out * 2, cudaMemcpyDeviceToHost, st), "out");
        iv_ck(cudaStreamSynchronize(st), "encode");
        iv_ck(cudaGetLastError(), "encode");
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        if (t && t->o.st) cudaStreamSynchronize(t->o.st);
        for (void *q : tmp) cudaFree(q);
        return -1;
    }
    for (void *q : tmp) cudaFree(q);
    return 0;
}
