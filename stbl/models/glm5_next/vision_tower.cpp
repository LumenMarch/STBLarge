// GLM-5.3-Flash's vision tower as an object of its own (vision.h): config.json's vision_config and model.visual.* read from the
// checkpoint directory by a StDir of its own (mapped for the open only, then given back), every tensor BF16 as stored and
// uploaded once; then Glm5NextVisionModel.forward (modeling_glm5_next.py 1846-1887) step by step:
//   patch_embed  Conv3d as a GEMM over the C x T x P x P values of a patch, bf16, + bias, bf16
//   RoPE         (row, col) of each patch in the merge order; cos / sin on the device (the official module computes them on the GPU)
//   block        x + proj(attn(rope(k_norm(k)), rope(q_norm(q)), v)); x + down(swiglu(gate(norm2 x), up(norm2 x))), norm1 / norm2 the
//                RMSNorm; attention within each image's frame (cu_seqlens), the Qwen tower's tiled kernels (STBL_GV_ATTN)
//   merge        post_layernorm (RMSNorm); 4 consecutive patches of the merge order are one 2 x 2 block, so the Conv2d is a GEMM over
//                [4][dim] rows with the kernel copied to [out][kh][kw][dim] at the open (a copy: no arithmetic), bf16, + bias, bf16
//   merger       proj (no bias), LayerNorm (eps 1e-5), erf GELU, the clamped SwiGLU, down
// Nothing it allocates outlives stbl_gv_close: the weights, the stream; an encode's buffers are given back before it returns.
// A host compile unit linked after every other unit (stbl/Makefile GLM_VISION_LAST).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "safetensors.h"
#include "models/glm5_next/vision.h"
#include "models/qwen4_exp/vision.h"

namespace {

struct GvOwned {
    std::vector<void *> dev;
    std::vector<GvBlock> blk;
    size_t bytes = 0;
};

void gv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

void *gv_up(GvOwned &o, const void *src, size_t bytes) {
    void *d = nullptr;
    gv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    o.dev.push_back(d);
    o.bytes += bytes;
    gv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

const StTensor &gv_need(const StDir &f, const std::string &name, size_t count) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("vision tower: no tensor " + name);
    if (t->type != DT_BF16 || t->nbytes != count * 2) throw std::runtime_error("vision tower: " + name + " is not BF16 of " + std::to_string(count));
    return *t;
}

const uint16_t *gv_bf16(GvOwned &o, const StDir &f, const std::string &name, size_t count) {
    const StTensor &t = gv_need(f, name, count);
    return (const uint16_t *)gv_up(o, f.data(t), t.nbytes);
}

GvLinear gv_lin(GvOwned &o, const StDir &f, const std::string &name, int rows, int k, bool bias) {
    GvLinear l;
    l.rows = rows, l.k = k;
    l.w = gv_bf16(o, f, name + ".weight", (size_t)rows * k);
    if (bias) l.bias = gv_bf16(o, f, name + ".bias", rows);
    else if (f.tensor(name + ".bias")) throw std::runtime_error("vision tower: " + name + " has a bias (the official layer has none)");
    return l;
}

int gv_env(const char *name, int def) {
    const char *e = getenv(name);
    return e && e[0] ? atoi(e) : def;
}

void gv_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

// an encode's device buffers, given back when it goes out of scope
struct GvTmp {
    std::vector<void *> p;
    void *get(size_t bytes) {
        void *d = nullptr;
        gv_ck(cudaMalloc(&d, bytes ? bytes : 4), "cudaMalloc");
        p.push_back(d);
        return d;
    }
    ~GvTmp() {
        for (void *d : p) cudaFree(d);
    }
};

struct GvSeq {  // the segments and the RoPE tables of one encode's grid
    int n = 0;
    std::vector<int> cu;
    float *cosv = nullptr, *sinv = nullptr;
    int *dcu = nullptr;
};

GvSeq gv_seq(GvTower *t, GvTmp &tmp, const int *grid, int images) {
    const GvCfg &c = t->c;
    GvSeq s;
    s.cu.push_back(0);
    long n = 0;
    for (int i = 0; i < images; i++) {
        const int T = grid[3 * i], H = grid[3 * i + 1], W = grid[3 * i + 2];
        if (T <= 0 || H <= 0 || W <= 0 || H % c.merge || W % c.merge) throw std::runtime_error("vision tower: grid " + std::to_string(i) + " not whole merge blocks");
        for (int f = 0; f < T; f++) s.cu.push_back(s.cu.back() + H * W);  // get_vision_cu_seqlens: a segment a frame
        n += (long)T * H * W;
    }
    if (images <= 0 || n <= 0 || n > (1L << 22)) throw std::runtime_error("vision tower: " + std::to_string(n) + " patches in one encode");
    s.n = (int)n;
    std::vector<int> rc((size_t)n * 2);
    std::vector<float> inv(c.hd / 4);
    stbl_gv_rc(grid, images, c.merge, rc.data());
    stbl_gv_inv_freq(&c, inv.data());
    int *drc = (int *)tmp.get(rc.size() * 4);
    float *dinv = (float *)tmp.get(inv.size() * 4);
    s.dcu = (int *)tmp.get(s.cu.size() * 4);
    gv_ck(cudaMemcpyAsync(drc, rc.data(), rc.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    gv_ck(cudaMemcpyAsync(dinv, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    gv_ck(cudaMemcpyAsync(s.dcu, s.cu.data(), s.cu.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    s.cosv = (float *)tmp.get((size_t)n * c.hd * 4), s.sinv = (float *)tmp.get((size_t)n * c.hd * 4);
    stbl_qv_rope_table(s.cosv, s.sinv, drc, dinv, s.n, c.hd, t->st);
    return s;
}

struct GvBuf {  // the block's working buffers (fp32, BF16 values)
    float *H, *XN, *QKV, *A, *G, *U;
};

GvBuf gv_buf(const GvCfg &c, GvTmp &tmp, int n) {
    GvBuf b;
    b.H = (float *)tmp.get((size_t)n * c.dim * 4), b.XN = (float *)tmp.get((size_t)n * c.dim * 4);
    b.QKV = (float *)tmp.get((size_t)n * 3 * c.dim * 4), b.A = (float *)tmp.get((size_t)n * c.dim * 4);
    b.G = (float *)tmp.get((size_t)n * c.inter * 4), b.U = (float *)tmp.get((size_t)n * c.inter * 4);
    return b;
}

void gv_block(GvTower *t, int i, const GvBuf &b, const GvSeq &s) {
    const GvCfg &c = t->c;
    const GvBlock &k = t->blk[i];
    const cudaStream_t st = t->st;
    const int n = s.n, g = t->sw.gemm;
    stbl_gv_rmsnorm(b.XN, b.H, k.n1, n, c.dim, c.eps, st);
    stbl_gv_linear(b.QKV, &k.qkv, b.XN, nullptr, n, 1, g, st);
    stbl_gv_qk_norm(b.QKV, k.qn, k.kn, n, c.heads, c.hd, c.eps, st);
    stbl_qv_rope(b.QKV, s.cosv, s.sinv, n, c.heads, c.hd, st);
    stbl_qv_attention_tiled(b.A, b.QKV, s.dcu, (int)s.cu.size() - 1, n, c.heads, c.hd, 1, t->sw.attn, st);
    stbl_gv_linear(b.H, &k.proj, b.A, b.H, n, 2, g, st);
    stbl_gv_rmsnorm(b.XN, b.H, k.n2, n, c.dim, c.eps, st);
    stbl_gv_linear(b.G, &k.gate, b.XN, nullptr, n, 1, g, st);
    stbl_gv_linear(b.U, &k.up, b.XN, nullptr, n, 1, g, st);
    stbl_gv_swiglu(b.G, b.G, b.U, (size_t)n * c.inter, c.limit, st);
    stbl_gv_linear(b.H, &k.down, b.G, b.H, n, 2, g, st);
}

}  // namespace

extern "C" GvTower *stbl_gv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<GvTower> t(new GvTower);
    std::unique_ptr<GvOwned> o(new GvOwned);
    try {
        CkptMeta g;
        g.add_json(std::string(dir) + "/config.json", "vision_config", "v.");
        if (!g.kv.count("v.depth")) throw std::runtime_error("vision tower: config.json has no vision_config");
        if (g.strs("v.model_type").empty() || g.strs("v.model_type")[0] != "glm5_next_vision")
            throw std::runtime_error("vision tower: vision_config model_type is not glm5_next_vision");
        GvCfg &c = t->c;
        c.depth = (int)g.u32("v.depth"), c.dim = (int)g.u32("v.hidden_size"), c.heads = (int)g.u32("v.num_heads");
        c.inter = (int)g.u32("v.intermediate_size"), c.in_ch = (int)g.u32("v.in_channels"), c.patch = (int)g.u32("v.patch_size");
        c.tpatch = (int)g.u32("v.temporal_patch_size"), c.merge = (int)g.u32("v.spatial_merge_size"), c.out = (int)g.u32("v.out_hidden_size");
        c.proj_inter = (int)g.u32("v.projection_intermediate_size");
        c.eps = g.f32("v.rms_norm_eps"), c.limit = g.f32("v.swiglu_limit");
        c.hd = c.heads ? c.dim / c.heads : 0;
        if (g.strs("v.hidden_act").empty() || g.strs("v.hidden_act")[0] != "silu") throw std::runtime_error("vision tower: hidden_act is not silu");
        if (g.u32("v.attention_bias") != 1) throw std::runtime_error("vision tower: attention_bias is not true");
        if (!c.heads || c.dim % c.heads || c.hd % 32 || c.hd > 96 || c.dim % 128 || c.out % 128 || c.inter % 8 || c.proj_inter % 8 ||
            c.patch_k() % 8 || c.merge != 2)
            throw std::runtime_error("vision tower: sizes this tower is not written for");
        // vision_config without rope_parameters: Glm5NextVisionConfig's default_rope_type "axial" with the standardized default
        // theta 10000 (the official run's rope_parameters: {rope_theta 10000, rope_type axial})
        const bool has_theta = g.kv.count("v.rope_parameters.rope_theta") > 0;
        c.theta = has_theta ? (double)g.f32("v.rope_parameters.rope_theta") : 10000.0;
        {
            StDir f;
            std::string e;
            if (!f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
            const std::string v = "model.visual.";
            const int pk = c.patch_k(), md = c.dim * c.merge * c.merge;
            t->patch = gv_lin(*o, f, v + "patch_embed.proj", c.dim, pk, true);
            o->blk.resize(c.depth);
            for (int i = 0; i < c.depth; i++) {
                const std::string b = v + "blocks." + std::to_string(i) + ".";
                GvBlock &k = o->blk[i];
                k.n1 = gv_bf16(*o, f, b + "norm1.weight", c.dim), k.n2 = gv_bf16(*o, f, b + "norm2.weight", c.dim);
                k.qn = gv_bf16(*o, f, b + "attn.q_norm.weight", c.hd), k.kn = gv_bf16(*o, f, b + "attn.k_norm.weight", c.hd);
                k.qkv = gv_lin(*o, f, b + "attn.qkv", 3 * c.dim, c.dim, true), k.proj = gv_lin(*o, f, b + "attn.proj", c.dim, c.dim, true);
                k.gate = gv_lin(*o, f, b + "mlp.gate_proj", c.inter, c.dim, true), k.up = gv_lin(*o, f, b + "mlp.up_proj", c.inter, c.dim, true);
                k.down = gv_lin(*o, f, b + "mlp.down_proj", c.dim, c.inter, true);
            }
            t->blk = o->blk.data();
            t->post = gv_bf16(*o, f, v + "post_layernorm.weight", c.dim);
            {  // downsample.weight [out][dim][kh][kw] -> [out][kh][kw][dim]: the merge order's [4][dim] rows read straight
                const StTensor &dw = gv_need(f, v + "downsample.weight", (size_t)c.out * md);
                const uint16_t *src = (const uint16_t *)f.data(dw);
                const int m2 = c.merge * c.merge;
                std::vector<uint16_t> w((size_t)c.out * md);
                for (size_t r = 0; r < (size_t)c.out; r++)
                    for (int ch = 0; ch < c.dim; ch++)
                        for (int q = 0; q < m2; q++) w[r * md + (size_t)q * c.dim + ch] = src[r * md + (size_t)ch * m2 + q];
                t->down.rows = c.out, t->down.k = md;
                t->down.w = (const uint16_t *)gv_up(*o, w.data(), w.size() * 2);
                t->down.bias = gv_bf16(*o, f, v + "downsample.bias", c.out);
            }
            t->mproj = gv_lin(*o, f, v + "merger.proj", c.out, c.out, false);
            t->mnw = gv_bf16(*o, f, v + "merger.post_projection_norm.weight", c.out);
            t->mnb = gv_bf16(*o, f, v + "merger.post_projection_norm.bias", c.out);
            t->mgate = gv_lin(*o, f, v + "merger.gate_proj", c.proj_inter, c.out, false);
            t->mup = gv_lin(*o, f, v + "merger.up_proj", c.proj_inter, c.out, false);
            t->mdown = gv_lin(*o, f, v + "merger.down_proj", c.out, c.proj_inter, false);
            size_t used = 0;
            for (const auto &kv : f.tensors)
                if (kv.first.compare(0, v.size(), v) == 0) used++;
            const size_t want = 2 + (size_t)c.depth * 14 + 1 + 2 + 1 + 2 + 3;  // every model.visual.* tensor read above
            if (used != want) throw std::runtime_error("vision tower: " + std::to_string(used) + " model.visual tensors, " + std::to_string(want) + " read");
        }  // the checkpoint's mappings and descriptors given back here
        GvSwitch &s = t->sw;
        const GvSwitch d;
        s.attn = gv_env("STBL_GV_ATTN", d.attn), s.gemm = gv_env("STBL_GV_GEMM", d.gemm);
        if (s.attn < 1 || s.attn > 4) throw std::runtime_error("vision tower: STBL_GV_ATTN 1 to 4");
        if (s.gemm != 0 && s.gemm != 1) throw std::runtime_error("vision tower: STBL_GV_GEMM 0 or 1");
        gv_ck(cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking), "stream");
        fprintf(stderr, "stbl: vision tower: %d blocks of %d (%d heads), patch %d x %d x %d, merge %d -> %d, theta %g%s; attn %d gemm %d; %.2f GiB\n",
                c.depth, c.dim, c.heads, c.tpatch, c.patch, c.patch, c.merge, c.out, c.theta, has_theta ? "" : " (the config class's default)",
                s.attn, s.gemm, o->bytes / 1073741824.0);
    } catch (const std::exception &x) {
        gv_err(err, errlen, x.what());
        for (void *p : o->dev) cudaFree(p);
        return nullptr;
    }
    t->owned = o.release();
    return t.release();
}

extern "C" void stbl_gv_close(GvTower *t) {
    if (!t) return;
    if (t->st) {
        cudaStreamSynchronize(t->st);
        cudaStreamDestroy(t->st);
    }
    GvOwned *o = (GvOwned *)t->owned;
    if (o) {
        for (void *p : o->dev) cudaFree(p);
        delete o;
    }
    delete t;
}

extern "C" size_t stbl_gv_weight_bytes(const GvTower *t) { return t && t->owned ? ((const GvOwned *)t->owned)->bytes : 0; }

extern "C" size_t stbl_gv_encode_bytes(const GvTower *t, long n) {
    const GvCfg &c = t->c;
    const long nm = n / (c.merge * c.merge);
    const size_t f = 4;
    size_t b = (size_t)n * (2 * c.patch_k() + f * c.patch_k());                             // patches BF16, then fp32
    b += (size_t)n * f * (2 * c.dim + 3 * c.dim + c.dim + 2 * c.inter);                  // H XN QKV A G U
    b += (size_t)n * (2 * 4 + 2 * c.hd * f) + (size_t)nm * f * (3 * c.out + 2 * c.proj_inter) + (size_t)nm * 2 * c.out;
    return b + (1u << 20);
}

extern "C" int stbl_gv_encode(GvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    try {
        GvTmp tmp;
        const GvCfg &c = t->c;
        const cudaStream_t st = t->st;
        const int pk = c.patch_k(), m2 = c.merge * c.merge, g = t->sw.gemm;
        GvSeq s = gv_seq(t, tmp, grid, images);
        const int N = s.n, NM = N / m2;
        uint16_t *pd = (uint16_t *)tmp.get((size_t)N * pk * 2);
        gv_ck(cudaMemcpyAsync(pd, patches, (size_t)N * pk * 2, cudaMemcpyHostToDevice, st), "copy");
        float *X0 = (float *)tmp.get((size_t)N * pk * 4);
        GvBuf b = gv_buf(c, tmp, N);
        float *D = (float *)tmp.get((size_t)NM * c.out * 4), *P = (float *)tmp.get((size_t)NM * c.out * 4);
        float *MG = (float *)tmp.get((size_t)NM * c.proj_inter * 4), *MU = (float *)tmp.get((size_t)NM * c.proj_inter * 4);
        uint16_t *ob = (uint16_t *)tmp.get((size_t)std::max<long>((long)N * c.dim, (long)NM * c.out) * 2);
        size_t at = 0;
        auto rec = [&](const float *src, size_t count) {
            if (!dump) return;
            stbl_qv_bf16_out(ob, src, count, st);
            gv_ck(cudaMemcpyAsync(dump + at, ob, count * 2, cudaMemcpyDeviceToHost, st), "dump");
            gv_ck(cudaStreamSynchronize(st), "dump");
            at += count;
        };
        stbl_qv_bf16_in(X0, pd, (size_t)N * pk, st);
        stbl_gv_linear(b.H, &t->patch, X0, nullptr, N, 0, g, st);
        rec(b.H, (size_t)N * c.dim);
        for (int i = 0; i < c.depth; i++) {
            gv_block(t, i, b, s);
            rec(b.H, (size_t)N * c.dim);
        }
        stbl_gv_rmsnorm(b.XN, b.H, t->post, N, c.dim, c.eps, st);
        rec(b.XN, (size_t)N * c.dim);
        stbl_gv_linear(D, &t->down, b.XN, nullptr, NM, 0, g, st);  // XN [N][dim] read as [N / 4][4 dim]
        rec(D, (size_t)NM * c.out);
        stbl_gv_linear(P, &t->mproj, D, nullptr, NM, 1, g, st);
        stbl_gv_layernorm(P, P, t->mnw, t->mnb, NM, c.out, 1e-5f, st);
        stbl_qv_gelu(P, (size_t)NM * c.out, 1, 0, st);
        stbl_gv_linear(MG, &t->mgate, P, nullptr, NM, 1, g, st);
        stbl_gv_linear(MU, &t->mup, P, nullptr, NM, 1, g, st);
        stbl_gv_swiglu(MG, MG, MU, (size_t)NM * c.proj_inter, c.limit, st);
        stbl_gv_linear(D, &t->mdown, MG, nullptr, NM, 1, g, st);
        rec(D, (size_t)NM * c.out);
        stbl_qv_bf16_out(ob, D, (size_t)NM * c.out, st);
        gv_ck(cudaMemcpyAsync(out, ob, (size_t)NM * c.out * 2, cudaMemcpyDeviceToHost, st), "out");
        gv_ck(cudaStreamSynchronize(st), "encode");
        gv_ck(cudaGetLastError(), "encode");
    } catch (const std::exception &x) {
        if (t && t->st) cudaStreamSynchronize(t->st);  // the kernels done before their buffers go back
        gv_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}

extern "C" int stbl_gv_blocks(GvTower *t, int i0, int i1, const uint16_t *x, const int *grid, int images, uint16_t *y, char *err, int errlen) {
    try {
        if (i0 < 0 || i1 > t->c.depth || i0 >= i1) throw std::runtime_error("vision tower: blocks " + std::to_string(i0) + " .. " + std::to_string(i1));
        GvTmp tmp;
        const GvCfg &c = t->c;
        GvSeq s = gv_seq(t, tmp, grid, images);
        GvBuf b = gv_buf(c, tmp, s.n);
        uint16_t *ob = (uint16_t *)tmp.get((size_t)s.n * c.dim * 2);
        gv_ck(cudaMemcpyAsync(ob, x, (size_t)s.n * c.dim * 2, cudaMemcpyHostToDevice, t->st), "copy");
        stbl_qv_bf16_in(b.H, ob, (size_t)s.n * c.dim, t->st);
        for (int i = i0; i < i1; i++) gv_block(t, i, b, s);
        stbl_qv_bf16_out(ob, b.H, (size_t)s.n * c.dim, t->st);
        gv_ck(cudaMemcpyAsync(y, ob, (size_t)s.n * c.dim * 2, cudaMemcpyDeviceToHost, t->st), "out");
        gv_ck(cudaStreamSynchronize(t->st), "blocks");
        gv_ck(cudaGetLastError(), "blocks");
    } catch (const std::exception &x) {
        if (t && t->st) cudaStreamSynchronize(t->st);
        gv_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}
