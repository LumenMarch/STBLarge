// GLM-5.3-Flash's vision tower as an object of its own (vision.h): config.json's vision_config and model.visual.* read from the
// checkpoint directory by a StDir of its own (mapped for the open only, then given back), every tensor BF16 as stored and
// uploaded once; then Glm5NextVisionModel.forward (modeling_glm5_next.py 1846-1887) step by step:
//   patch_embed  Conv3d as a GEMM over the C x T x P x P values of a patch, bf16, + bias, bf16
//   RoPE         (row, col) of each patch in the merge order; cos / sin on the device (the official module computes them on the GPU)
//   block        x + proj(attn(rope(k_norm(k)), rope(q_norm(q)), v)); x + down(swiglu(gate(norm2 x), up(norm2 x))), norm1 / norm2 the
//                RMSNorm; attention within each image's frame (cu_seqlens): vision_kernels.cu's fast kernel for head dim 64 (the
//                Qwen tower's mode-3 arithmetic, its bits; STBL_GV_FAST_ATTN=0: the Qwen tower's kernels in STBL_GV_ATTN's mode)
//   merge        post_layernorm (RMSNorm); 4 consecutive patches of the merge order are one 2 x 2 block, so the Conv2d is a GEMM over
//                [4][dim] rows with the kernel copied to [out][kh][kw][dim] at the open (a copy: no arithmetic), bf16, + bias, bf16
//   merger       proj (no bias), LayerNorm (eps 1e-5), erf GELU, the clamped SwiGLU, down
// Nothing it allocates outlives stbl_gv_close: the weights, the stream, the workspace (one per tower: every encode's buffers are
// carved from it by one plan, gv_plan; it grows to the largest encode, so a request never pays for cudaMalloc / cudaFree of
// its buffers). The tower's own ledger (stbl_gv_live) counts its device bytes, blocks and streams, and is 0 after every close.
// A host compile unit linked after every other unit (stbl/Makefile GLM_VISION_LAST).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "safetensors.h"
#include "models/glm5_next/vision.h"
#include "models/qwen4_exp/vision.h"

namespace {

std::atomic<long long> g_bytes{0}, g_blocks{0}, g_streams{0}, g_towers{0};  // the ledger (stbl_gv_live)

struct GvOwned {
    std::vector<void *> dev;
    std::vector<GvBlock> blk;
    size_t bytes = 0;
    void *ws = nullptr;
    size_t ws_bytes = 0;
    void *pin = nullptr;  // STBL_GV_UPLOAD 1, 2: the page-locked stage of the patches (in the ledger with the device bytes)
    size_t pin_bytes = 0;
    double prof[6] = {-1, -1, -1, -1, -1, -1};
};

void gv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

void *gv_malloc(size_t bytes) {
    void *d = nullptr;
    gv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    g_bytes += (long long)bytes, g_blocks += 1;
    return d;
}

void gv_free(void *d, size_t bytes) {
    if (!d) return;
    cudaFree(d);
    g_bytes -= (long long)bytes, g_blocks -= 1;
}

void *gv_up(GvOwned &o, const void *src, size_t bytes) {
    void *d = gv_malloc(bytes);
    o.dev.push_back(d);
    o.bytes += bytes;
    gv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

void gv_pin_free(GvOwned &o) {
    if (!o.pin) return;
    cudaFreeHost(o.pin);
    g_bytes -= (long long)o.pin_bytes, g_blocks -= 1;
    o.pin = nullptr, o.pin_bytes = 0;
}

void gv_release(GvOwned &o) {  // the weights, the workspace and the page-locked stage
    size_t total = 0;
    for (void *p : o.dev) cudaFree(p);
    total = o.bytes;
    g_bytes -= (long long)total, g_blocks -= (long long)o.dev.size();
    o.dev.clear(), o.bytes = 0;
    gv_free(o.ws, o.ws_bytes);
    o.ws = nullptr, o.ws_bytes = 0;
    gv_pin_free(o);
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

// gate_proj and up_proj as one linear layer [2 rows][k] (and their biases), rows interleaved by 8: gate rows 8q .. 8q + 7, then up's
// (a copy: no arithmetic), so the tiled GEMM's thread holds a gate value and the up value of the same column (kind 3)
GvLinear gv_pair(GvOwned &o, const StDir &f, const std::string &gate, const std::string &up, int rows, int k, bool bias, float limit) {
    if (rows % 8) throw std::runtime_error("vision tower: " + gate + " rows not a multiple of 8");
    const StTensor &g = gv_need(f, gate + ".weight", (size_t)rows * k), &u = gv_need(f, up + ".weight", (size_t)rows * k);
    const uint16_t *gw = (const uint16_t *)f.data(g), *uw = (const uint16_t *)f.data(u);
    std::vector<uint16_t> w((size_t)2 * rows * k);
    for (int q = 0; q < rows / 8; q++)
        for (int e = 0; e < 8; e++) {
            memcpy(&w[((size_t)16 * q + e) * k], gw + ((size_t)8 * q + e) * k, (size_t)k * 2);
            memcpy(&w[((size_t)16 * q + 8 + e) * k], uw + ((size_t)8 * q + e) * k, (size_t)k * 2);
        }
    GvLinear l;
    l.rows = 2 * rows, l.k = k, l.limit = limit;
    l.w = (const uint16_t *)gv_up(o, w.data(), w.size() * 2);
    if (bias) {
        const uint16_t *gb = (const uint16_t *)f.data(gv_need(f, gate + ".bias", rows)), *ub = (const uint16_t *)f.data(gv_need(f, up + ".bias", rows));
        std::vector<uint16_t> b((size_t)2 * rows);
        for (int q = 0; q < rows / 8; q++)
            for (int e = 0; e < 8; e++) b[16 * q + e] = gb[8 * q + e], b[16 * q + 8 + e] = ub[8 * q + e];
        l.bias = (const uint16_t *)gv_up(o, b.data(), b.size() * 2);
    } else if (f.tensor(gate + ".bias") || f.tensor(up + ".bias")) {
        throw std::runtime_error("vision tower: " + gate + " has a bias (the official layer has none)");
    }
    return l;
}

// the switches of vision.h from the environment, each checked against its range (a value outside it: thrown, the open fails)
void gv_switches(GvSwitch &s, int hd);

int gv_env(const char *name, int def) {
    const char *e = getenv(name);
    return e && e[0] ? atoi(e) : def;
}

void gv_switches(GvSwitch &s, int hd) {
    const GvSwitch d;
    s.attn = gv_env("STBL_GV_ATTN", d.attn), s.gemm = gv_env("STBL_GV_GEMM", d.gemm), s.group = gv_env("STBL_GV_GEMM_GROUP", d.group);
    s.fast_attn = gv_env("STBL_GV_FAST_ATTN", d.fast_attn), s.profile = gv_env("STBL_GV_PROFILE", d.profile), s.xbf = gv_env("STBL_GV_XBF", d.xbf);
    s.gasync = gv_env("STBL_GV_GEMM_ASYNC", d.gasync), s.upload = gv_env("STBL_GV_UPLOAD", d.upload);
    if (s.attn < 1 || s.attn > 4) throw std::runtime_error("vision tower: STBL_GV_ATTN 1 to 4");
    if (s.gemm != 0 && s.gemm != 1) throw std::runtime_error("vision tower: STBL_GV_GEMM 0 or 1");
    if (s.group < 0) throw std::runtime_error("vision tower: STBL_GV_GEMM_GROUP >= 0");
    if (s.fast_attn < 0 || s.fast_attn > 15) throw std::runtime_error("vision tower: STBL_GV_FAST_ATTN 0 to 15");
    if (s.gasync != 0 && s.gasync != 1) throw std::runtime_error("vision tower: STBL_GV_GEMM_ASYNC 0 or 1");
    if (s.upload < 0 || s.upload > 2) throw std::runtime_error("vision tower: STBL_GV_UPLOAD 0 to 2");
    if (s.xbf < 0 || s.xbf > 2) throw std::runtime_error("vision tower: STBL_GV_XBF 0 to 2");
    if (s.profile != 0 && s.profile != 1) throw std::runtime_error("vision tower: STBL_GV_PROFILE 0 or 1");
    if (s.fast_attn && hd != 64) s.fast_attn = 0;  // the fast kernels are written for head dim 64 only
}

// stbl_gv_linear's tiled argument for an M x rows x k GEMM with an x of bx bytes a value: 0 (the one-warp form), the switch's group, or
// with STBL_GV_GEMM_GROUP 0 the shape's own (round 2's rule, mac/sim_group.py checked it against the measured rasters): 1 when all of
// W and one M tile of x fit in 3 / 4 of L2, else min(M tiles, max(1, L2 / 2 / one M tile of x))
int gv_group(const GvTower *t, long M, const GvLinear &L, int bx) {
    if (!t->sw.gemm) return 0;
    if (t->sw.group > 0) return t->sw.group;
    const double l2 = t->l2 > 0 ? t->l2 : 0, tile = 128.0 * L.k * bx;
    if ((double)L.rows * L.k * 2 + tile <= 0.75 * l2) return 1;
    const long mt = (M + 127) / 128;
    return (int)std::max(1L, std::min(mt, std::max(1L, (long)(0.5 * l2 / tile))));
}

void gv_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

// One encode's buffers, carved from the workspace in this order (offsets 256-aligned); n patches, images segments.
struct GvPlan {
    size_t total = 0;
    uint16_t *pd = nullptr, *ob = nullptr, *pack = nullptr;
    float *X0 = nullptr, *H = nullptr, *XN = nullptr, *QKV = nullptr, *A = nullptr, *G = nullptr, *U = nullptr;
    float *D = nullptr, *P = nullptr, *MG = nullptr, *MU = nullptr, *cosv = nullptr, *sinv = nullptr, *inv = nullptr;
    float *S = nullptr, *MS = nullptr;  // the SwiGLU outputs: G / MG on the tiled path; their own on the one-warp path (G U / MG MU its scratch)
    uint16_t *XNb = nullptr, *Ab = nullptr, *Sb = nullptr;  // STBL_GV_XBF 1, 2: the GEMMs' BF16 inputs
    int *rc = nullptr, *cu = nullptr;
};

GvPlan gv_plan(const GvCfg &c, long n, int segs, char *base, int tiled, int xbf = 0) {
    GvPlan p;
    const long nm = n / (c.merge * c.merge);
    size_t at = 0;
    auto take = [&](size_t bytes) {
        char *q = base ? base + at : nullptr;
        at += (bytes + 255) & ~(size_t)255;
        return q;
    };
    p.pd = (uint16_t *)take((size_t)n * c.patch_k() * 2);
    p.X0 = (float *)take((size_t)n * c.patch_k() * 4);
    p.H = (float *)take((size_t)n * c.dim * 4), p.XN = (float *)take((size_t)n * c.dim * 4);
    p.QKV = (float *)take((size_t)n * 3 * c.dim * 4), p.A = (float *)take((size_t)n * c.dim * 4);
    p.G = (float *)take((size_t)n * c.inter * 4), p.U = (float *)take((size_t)n * c.inter * 4);
    p.pack = (uint16_t *)take((size_t)n * 3 * c.dim * 2);
    p.D = (float *)take((size_t)nm * c.out * 4), p.P = (float *)take((size_t)nm * c.out * 4);
    p.MG = (float *)take((size_t)nm * c.proj_inter * 4), p.MU = (float *)take((size_t)nm * c.proj_inter * 4);
    p.ob = (uint16_t *)take((size_t)std::max<long>(n * c.dim, nm * c.out) * 2);
    p.cosv = (float *)take((size_t)n * c.hd * 4), p.sinv = (float *)take((size_t)n * c.hd * 4);
    p.rc = (int *)take((size_t)n * 2 * 4), p.inv = (float *)take((size_t)c.hd / 4 * 4 + 16), p.cu = (int *)take((size_t)(segs + 1) * 4);
    if (tiled) {
        p.S = p.G, p.MS = p.MG;
    } else {
        p.S = (float *)take((size_t)n * c.inter * 4), p.MS = (float *)take((size_t)nm * c.proj_inter * 4);
        if (base && ((char *)p.U != (char *)p.G + (size_t)n * c.inter * 4 || (char *)p.MU != (char *)p.MG + (size_t)nm * c.proj_inter * 4))
            throw std::runtime_error("vision tower: the one-warp path's scratch (G U, MG MU) is not contiguous");
    }
    if (tiled && xbf) {
        p.XNb = (uint16_t *)take((size_t)n * c.dim * 2), p.Ab = (uint16_t *)take((size_t)n * c.dim * 2);
        p.Sb = (uint16_t *)take((size_t)n * c.inter * 2);
    }
    p.total = at;
    return p;
}

// the workspace for n patches and segs segments (grown when too small: the stream drained first), the plan on it
GvPlan gv_ws(GvTower *t, long n, int segs) {
    GvOwned *o = (GvOwned *)t->owned;
    const size_t need = gv_plan(t->c, n, segs, nullptr, t->sw.gemm, t->sw.xbf).total;
    if (need > o->ws_bytes) {
        gv_ck(cudaStreamSynchronize(t->st), "sync");
        gv_free(o->ws, o->ws_bytes);
        o->ws = nullptr, o->ws_bytes = 0;
        o->ws = gv_malloc(need);
        o->ws_bytes = need;
    }
    return gv_plan(t->c, n, segs, (char *)o->ws, t->sw.gemm, t->sw.xbf);
}

struct GvSeq {  // the segments of one encode's grid
    int n = 0;
    std::vector<int> cu;
};

GvSeq gv_seq(const GvCfg &c, const int *grid, int images) {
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
    return s;
}

// the RoPE table of the grid on the device (the official module computes it on the GPU: fp32 position x inv_freq, cosf / sinf)
void gv_rope(GvTower *t, const GvPlan &p, const GvSeq &s, const int *grid, int images) {
    const GvCfg &c = t->c;
    std::vector<int> rc((size_t)s.n * 2);
    std::vector<float> inv(c.hd / 4);
    stbl_gv_rc(grid, images, c.merge, rc.data());
    stbl_gv_inv_freq(&c, inv.data());
    gv_ck(cudaMemcpyAsync(p.rc, rc.data(), rc.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    gv_ck(cudaMemcpyAsync(p.inv, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    gv_ck(cudaMemcpyAsync(p.cu, s.cu.data(), s.cu.size() * 4, cudaMemcpyHostToDevice, t->st), "copy");
    stbl_qv_rope_table(p.cosv, p.sinv, p.rc, p.inv, s.n, c.hd, t->st);
    gv_ck(cudaStreamSynchronize(t->st), "copy");  // the host vectors go out of scope
}

void gv_block(GvTower *t, int i, const GvPlan &b, const GvSeq &s, cudaEvent_t *ev) {
    const GvCfg &c = t->c;
    const GvBlock &k = t->blk[i];
    const cudaStream_t st = t->st;
    const int n = s.n, segs = (int)s.cu.size() - 1, g = t->sw.gemm;  // g: 0 the one-warp form (each GEMM's raster: gv_group)
    const int xbf = g ? t->sw.xbf : 0;  // (the one-warp form reads fp32)
    const bool fused = xbf == 2 && t->sw.fast_attn;  // the attention writes BF16 itself on the fast path only
    // a GEMM on a BF16-valued fp32 input x, or on its BF16 bits xb: as the switch says (1: converted here; 2: xb written already)
    auto lin = [&](float *y, uint16_t *yb, const GvLinear *L, const float *x, uint16_t *xb, const float *res, int kind, bool have_xb) {
        if (!xbf) return stbl_gv_linear(y, L, x, kind == 3 ? b.G : res, n, kind, gv_group(t, n, *L, 4), st);
        if (!have_xb) stbl_gv_f2b(xb, x, (size_t)n * L->k, st);
        stbl_gv_linear_b(y, yb, L, xb, res, n, kind, gv_group(t, n, *L, 2), t->sw.gasync, st);
    };
    if (xbf == 2) stbl_gv_rmsnorm_b(b.XNb, b.H, k.n1, n, c.dim, c.eps, st);
    else stbl_gv_rmsnorm(b.XN, b.H, k.n1, n, c.dim, c.eps, st);
    lin(b.QKV, nullptr, &k.qkv, b.XN, b.XNb, nullptr, 1, xbf == 2);
    if (ev) cudaEventRecord(ev[0], st);
    if (t->sw.fast_attn) {  // q / k norms, RoPE and the BF16 pack in one pass, then the attention on the pack
        stbl_gv_qkrope_pack(b.pack, b.QKV, k.qn, k.kn, b.cosv, b.sinv, n, c.heads, c.hd, c.eps, st);
        stbl_gv_attn_v(t->sw.fast_attn, fused ? nullptr : b.A, fused ? b.Ab : nullptr, b.pack, b.cu, segs, n, c.heads, st);
    } else {
        stbl_gv_qk_norm(b.QKV, k.qn, k.kn, n, c.heads, c.hd, c.eps, st);
        stbl_qv_rope(b.QKV, b.cosv, b.sinv, n, c.heads, c.hd, st);
        stbl_qv_attention_tiled(b.A, b.QKV, b.cu, segs, n, c.heads, c.hd, 1, t->sw.attn, st);
    }
    if (ev) cudaEventRecord(ev[1], st);
    lin(b.H, nullptr, &k.proj, b.A, b.Ab, b.H, 2, fused);
    if (xbf == 2) stbl_gv_rmsnorm_b(b.XNb, b.H, k.n2, n, c.dim, c.eps, st);
    else stbl_gv_rmsnorm(b.XN, b.H, k.n2, n, c.dim, c.eps, st);
    // gate, up and the SwiGLU (the one-warp path: G U its scratch); xbf 2: its output as BF16 bits for down
    lin(xbf == 2 ? nullptr : b.S, xbf == 2 ? b.Sb : nullptr, &k.gu, b.XN, b.XNb, nullptr, 3, xbf == 2);
    lin(b.H, nullptr, &k.down, b.S, b.Sb, b.H, 2, xbf == 2);
}

// config.json's vision_config into c, with the checks the kernels need (stbl_gv_open, stbl_gv_need_bytes); true when the file
// gives rope_theta (false: the config class's default)
bool gv_read_cfg(const char *dir, GvCfg &c) {
    CkptMeta g;
    g.add_json(std::string(dir) + "/config.json", "vision_config", "v.");
    if (!g.kv.count("v.depth")) throw std::runtime_error("vision tower: config.json has no vision_config");
    if (g.strs("v.model_type").empty() || g.strs("v.model_type")[0] != "glm5_next_vision")
        throw std::runtime_error("vision tower: vision_config model_type is not glm5_next_vision");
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
    return has_theta;
}

}  // namespace

extern "C" GvTower *stbl_gv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<GvTower> t(new GvTower);
    std::unique_ptr<GvOwned> o(new GvOwned);
    try {
        GvCfg &c = t->c;
        const bool has_theta = gv_read_cfg(dir, c);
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
                k.gu = gv_pair(*o, f, b + "mlp.gate_proj", b + "mlp.up_proj", c.inter, c.dim, true, c.limit);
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
            t->mgu = gv_pair(*o, f, v + "merger.gate_proj", v + "merger.up_proj", c.proj_inter, c.out, false, c.limit);
            t->mdown = gv_lin(*o, f, v + "merger.down_proj", c.out, c.proj_inter, false);
            size_t used = 0;
            for (const auto &kv : f.tensors)
                if (kv.first.compare(0, v.size(), v) == 0) used++;
            const size_t want = 2 + (size_t)c.depth * 14 + 1 + 2 + 1 + 2 + 3;  // every model.visual.* tensor read above
            if (used != want) throw std::runtime_error("vision tower: " + std::to_string(used) + " model.visual tensors, " + std::to_string(want) + " read");
        }  // the checkpoint's mappings and descriptors given back here
        gv_switches(t->sw, c.hd);
        {
            int dev = 0;
            gv_ck(cudaGetDevice(&dev), "device");
            gv_ck(cudaDeviceGetAttribute(&t->l2, cudaDevAttrL2CacheSize, dev), "attribute");
            gv_ck(cudaDeviceGetAttribute(&t->pageable, cudaDevAttrPageableMemoryAccess, dev), "attribute");
        }
        gv_ck(cudaStreamCreateWithFlags(&t->st, cudaStreamNonBlocking), "stream");
        g_streams += 1;
        const GvSwitch &s = t->sw;
        fprintf(stderr, "stbl: vision tower: %d blocks of %d (%d heads), patch %d x %d x %d, merge %d -> %d, theta %g%s; attn %s%s gemm %d group %d "
                "async %d xbf %d upload %d; %.2f GiB\n", c.depth, c.dim, c.heads, c.tpatch, c.patch, c.patch, c.merge, c.out, c.theta,
                has_theta ? "" : " (the config class's default)", s.fast_attn ? "fast " : "", std::to_string(s.fast_attn ? s.fast_attn : s.attn).c_str(),
                s.gemm, s.group, s.gasync, s.xbf, s.upload, o->bytes / 1073741824.0);
    } catch (const std::exception &x) {
        gv_err(err, errlen, x.what());
        gv_release(*o);
        return nullptr;
    }
    t->owned = o.release();
    g_towers += 1;
    return t.release();
}

extern "C" void stbl_gv_close(GvTower *t) {
    if (!t) return;
    if (t->st) {
        cudaStreamSynchronize(t->st);
        cudaStreamDestroy(t->st);
        g_streams -= 1;
    }
    GvOwned *o = (GvOwned *)t->owned;
    if (o) {
        gv_release(*o);
        delete o;
    }
    delete t;
    g_towers -= 1;
}

extern "C" void stbl_gv_live(long long *out) {
    out[0] = g_bytes.load(), out[1] = g_blocks.load(), out[2] = g_streams.load(), out[3] = g_towers.load();
}

extern "C" size_t stbl_gv_weight_bytes(const GvTower *t) { return t && t->owned ? ((const GvOwned *)t->owned)->bytes : 0; }

extern "C" int stbl_gv_need_bytes(const char *dir, long patches, long long *out, char *err, int errlen) {
    try {
        GvCfg c;
        gv_read_cfg(dir, c);
        StDir f;
        std::string e;
        if (!f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
        long long w = 0;
        for (const auto &[name, t] : f.tensors)
            if (name.rfind("model.visual.", 0) == 0) w += (long long)t.nbytes;
        out[0] = w;
        GvSwitch sw;
        gv_switches(sw, c.hd);  // the switches a tower opened now would take (its workspace depends on them)
        out[1] = (long long)gv_plan(c, patches, 64, nullptr, sw.gemm, sw.xbf).total;  // as stbl_gv_encode_bytes
        return 0;
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        return -1;
    }
}

extern "C" size_t stbl_gv_encode_bytes(const GvTower *t, long n) { return gv_plan(t->c, n, 64, nullptr, t->sw.gemm, t->sw.xbf).total; }

extern "C" void stbl_gv_last_profile(const GvTower *t, double *out) {
    const GvOwned *o = (const GvOwned *)t->owned;
    for (int i = 0; i < 6; i++) out[i] = o ? o->prof[i] : -1;
}

extern "C" int stbl_gv_encode(GvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    GvOwned *o = (GvOwned *)t->owned;
    const bool prof = t->sw.profile != 0;
    std::vector<cudaEvent_t> ev;
    try {
        const GvCfg &c = t->c;
        const cudaStream_t st = t->st;
        const int pk = c.patch_k(), m2 = c.merge * c.merge;
        if (prof) {
            ev.resize(6 + 2 * c.depth);
            for (auto &e : ev) gv_ck(cudaEventCreate(&e), "event");
            gv_ck(cudaEventRecord(ev[0], st), "event");
        }
        const GvSeq s = gv_seq(c, grid, images);
        const int N = s.n, NM = N / m2;
        const GvPlan b = gv_ws(t, N, (int)s.cu.size() - 1);
        gv_rope(t, b, s, grid, images);
        const size_t pbytes = (size_t)N * pk * 2;
        const uint16_t *pdev = b.pd;  // what the conversion reads: the device copy, or (STBL_GV_UPLOAD 2) the caller's memory itself
        if (t->sw.upload == 2 && t->pageable) {
            pdev = patches;
        } else if (t->sw.upload) {  // through the page-locked stage (the stream is idle here: the last encode ended with a sync)
            if (o->pin_bytes < pbytes) {
                gv_pin_free(*o);
                gv_ck(cudaMallocHost(&o->pin, pbytes), "cudaMallocHost");
                o->pin_bytes = pbytes, g_bytes += (long long)pbytes, g_blocks += 1;
            }
            memcpy(o->pin, patches, pbytes);
            gv_ck(cudaMemcpyAsync(b.pd, o->pin, pbytes, cudaMemcpyHostToDevice, st), "copy");
        } else {
            gv_ck(cudaMemcpyAsync(b.pd, patches, pbytes, cudaMemcpyHostToDevice, st), "copy");
        }
        size_t at = 0;
        auto rec = [&](const float *src, size_t count) {
            if (!dump) return;
            stbl_qv_bf16_out(b.ob, src, count, st);
            gv_ck(cudaMemcpyAsync(dump + at, b.ob, count * 2, cudaMemcpyDeviceToHost, st), "dump");
            gv_ck(cudaStreamSynchronize(st), "dump");
            at += count;
        };
        if (prof) cudaEventRecord(ev[1], st);
        stbl_qv_bf16_in(b.X0, pdev, (size_t)N * pk, st);
        stbl_gv_linear(b.H, &t->patch, b.X0, nullptr, N, 0, gv_group(t, N, t->patch, 4), st);
        if (prof) cudaEventRecord(ev[2], st);
        rec(b.H, (size_t)N * c.dim);
        for (int i = 0; i < c.depth; i++) {
            gv_block(t, i, b, s, prof ? &ev[6 + 2 * i] : nullptr);
            rec(b.H, (size_t)N * c.dim);
        }
        if (prof) cudaEventRecord(ev[3], st);
        stbl_gv_rmsnorm(b.XN, b.H, t->post, N, c.dim, c.eps, st);
        rec(b.XN, (size_t)N * c.dim);
        stbl_gv_linear(b.D, &t->down, b.XN, nullptr, NM, 0, gv_group(t, NM, t->down, 4), st);  // XN [N][dim] read as [N / 4][4 dim]
        rec(b.D, (size_t)NM * c.out);
        stbl_gv_linear(b.P, &t->mproj, b.D, nullptr, NM, 1, gv_group(t, NM, t->mproj, 4), st);
        stbl_gv_layernorm(b.P, b.P, t->mnw, t->mnb, NM, c.out, 1e-5f, st);
        stbl_qv_gelu(b.P, (size_t)NM * c.out, 1, 0, st);
        stbl_gv_linear(b.MS, &t->mgu, b.P, b.MG, NM, 3, gv_group(t, NM, t->mgu, 4), st);
        stbl_gv_linear(b.D, &t->mdown, b.MS, nullptr, NM, 1, gv_group(t, NM, t->mdown, 4), st);
        if (prof) cudaEventRecord(ev[4], st);
        rec(b.D, (size_t)NM * c.out);
        stbl_qv_bf16_out(b.ob, b.D, (size_t)NM * c.out, st);
        gv_ck(cudaMemcpyAsync(out, b.ob, (size_t)NM * c.out * 2, cudaMemcpyDeviceToHost, st), "out");
        if (prof) cudaEventRecord(ev[5], st);
        gv_ck(cudaStreamSynchronize(st), "encode");
        gv_ck(cudaGetLastError(), "encode");
        if (prof) {
            float ms = 0, att = 0;
            auto el = [&](int a, int z) {
                cudaEventElapsedTime(&ms, ev[a], ev[z]);
                return (double)ms;
            };
            for (int i = 0; i < c.depth; i++) att += (float)el(6 + 2 * i, 7 + 2 * i);
            o->prof[0] = el(0, 1), o->prof[1] = el(1, 2), o->prof[2] = att, o->prof[3] = el(2, 3) - att, o->prof[4] = el(3, 4), o->prof[5] = el(0, 5);
        }
    } catch (const std::exception &x) {
        if (t->st) cudaStreamSynchronize(t->st);
        for (auto &e : ev) cudaEventDestroy(e);
        gv_err(err, errlen, x.what());
        return -1;
    }
    for (auto &e : ev) cudaEventDestroy(e);
    return 0;
}

extern "C" int stbl_gv_blocks(GvTower *t, int i0, int i1, const uint16_t *x, const int *grid, int images, uint16_t *y, char *err, int errlen) {
    try {
        if (i0 < 0 || i1 > t->c.depth || i0 >= i1) throw std::runtime_error("vision tower: blocks " + std::to_string(i0) + " .. " + std::to_string(i1));
        const GvCfg &c = t->c;
        const GvSeq s = gv_seq(c, grid, images);
        const GvPlan b = gv_ws(t, s.n, (int)s.cu.size() - 1);
        gv_rope(t, b, s, grid, images);
        gv_ck(cudaMemcpyAsync(b.ob, x, (size_t)s.n * c.dim * 2, cudaMemcpyHostToDevice, t->st), "copy");
        stbl_qv_bf16_in(b.H, b.ob, (size_t)s.n * c.dim, t->st);
        for (int i = i0; i < i1; i++) gv_block(t, i, b, s, nullptr);
        stbl_qv_bf16_out(b.ob, b.H, (size_t)s.n * c.dim, t->st);
        gv_ck(cudaMemcpyAsync(y, b.ob, (size_t)s.n * c.dim * 2, cudaMemcpyDeviceToHost, t->st), "out");
        gv_ck(cudaStreamSynchronize(t->st), "blocks");
        gv_ck(cudaGetLastError(), "blocks");
    } catch (const std::exception &x) {
        if (t && t->st) cudaStreamSynchronize(t->st);
        gv_err(err, errlen, x.what());
        return -1;
    }
    return 0;
}
