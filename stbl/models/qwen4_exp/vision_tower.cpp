// Qwen4Exp's vision tower as an object of its own (vision.h): config.json's vision_config and model.visual.* read from the
// checkpoint directory by a StDir of its own (the shards mapped once more; nothing of the engine's model is touched), weights
// uploaded as stored (MXFP8 codes and scales, BF16), NVFP4 weight-only matrices decoded into BF16 code x block scale (exact:
// at most 6 significant bits) with the fp32 global scale applied in the epilogue; then the forward of modeling_qwen4_exp.py
// Qwen4ExpVisionModel.forward (2081-2125) step by step on kernels_vision.cu. A host compile unit (stbl/Makefile QW_LAST).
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
#include "models/qwen4_exp/vision.h"

namespace {

struct QvOwned {
    StDir f;
    std::vector<void *> dev;
    std::vector<QvBlock> blk;
    cudaStream_t st = nullptr;
};

void qv_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

void *up(QvOwned &o, const void *src, size_t bytes) {
    void *d = nullptr;
    qv_ck(cudaMalloc(&d, bytes), "cudaMalloc");
    o.dev.push_back(d);
    qv_ck(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), "upload");
    return d;
}

const StTensor &qv_need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("vision tower: no tensor " + name);
    return *t;
}

const uint16_t *qv_bf16(QvOwned &o, const std::string &name, size_t count) {
    const StTensor &t = qv_need(o.f, name);
    if (t.type != DT_BF16 || t.nbytes != count * 2) throw std::runtime_error("vision tower: " + name + " is not BF16 of " + std::to_string(count));
    return (const uint16_t *)up(o, o.f.data(t), t.nbytes);
}

float e2m1(unsigned c) {
    static const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
float e4m3(uint8_t b) {
    if ((b & 0x7f) == 0x7f) return NAN;
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? ldexpf(1.f + m / 8.f, e - 7) : ldexpf(m / 8.f, -6);
    return (b & 0x80) ? -v : v;
}
uint16_t bf16_bits_exact(float x) {  // x is exactly a BF16 value here (checked)
    uint32_t u;
    memcpy(&u, &x, 4);
    if (u & 0xffffu) throw std::runtime_error("vision tower: an NVFP4 code x scale product is not a BF16 value");
    return (uint16_t)(u >> 16);
}

// NAME.weight [rows][k] as stored: F8_E4M3 with an E8M0 / U8 scale per 32 (MXFP8); U8 two E2M1 a byte (low nibble the even k) with
// an F8_E4M3 scale per 16 and an F32 weight_scale_2 (NVFP4 weight-only); or BF16. NAME.bias BF16 [rows].
QvLinear lin(QvOwned &o, const std::string &name, int rows, int k) {
    const StTensor &t = qv_need(o.f, name + ".weight");
    QvLinear l;
    l.rows = rows, l.k = k;
    if (o.f.tensor(name + ".input_scale")) throw std::runtime_error("vision tower: " + name + " has an input_scale (static activations: not this checkpoint's layout)");
    if (t.type == DT_F8_E4M3) {
        const StTensor &sc = qv_need(o.f, name + ".weight_scale");
        if (t.nbytes != (uint64_t)rows * k || k % 32 || sc.nbytes != (uint64_t)rows * (k / 32) || (sc.type != ~0u && sc.type != DT_F8_E8M0))
            throw std::runtime_error("vision tower: " + name + " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(k) + "]");
        l.mx = true, l.w = (const uint8_t *)up(o, o.f.data(t), t.nbytes), l.s = (const uint8_t *)up(o, o.f.data(sc), sc.nbytes);
    } else if (t.type == ~0u && t.nbytes == (uint64_t)rows * k / 2) {
        const StTensor &sc = qv_need(o.f, name + ".weight_scale"), &s2 = qv_need(o.f, name + ".weight_scale_2");
        if (k % 16 || sc.type != DT_F8_E4M3 || sc.nbytes != (uint64_t)rows * (k / 16) || s2.type != DT_F32 || s2.nbytes != 4)
            throw std::runtime_error("vision tower: " + name + " is not NVFP4 weight-only [" + std::to_string(rows) + "][" + std::to_string(k) + "]");
        const uint8_t *q = o.f.data(t), *s = o.f.data(sc);
        std::vector<uint16_t> d((size_t)rows * k);
        for (size_t r = 0; r < (size_t)rows; r++)
            for (int j = 0; j < k; j++) {
                const uint8_t b = q[r * (k / 2) + j / 2];
                d[r * k + j] = bf16_bits_exact(e2m1((j & 1) ? b >> 4 : b & 15) * e4m3(s[r * (k / 16) + j / 16]));
            }
        l.wd = (const uint16_t *)up(o, d.data(), d.size() * 2);
        memcpy(&l.ws2, o.f.data(s2), 4);
    } else if (t.type == DT_BF16 && t.nbytes == (uint64_t)rows * k * 2) {
        l.wd = (const uint16_t *)up(o, o.f.data(t), t.nbytes);
    } else {
        throw std::runtime_error("vision tower: " + name + ".weight is not MXFP8, NVFP4 or BF16 [" + std::to_string(rows) + "][" + std::to_string(k) + "]");
    }
    l.bias = qv_bf16(o, name + ".bias", rows);
    return l;
}

int env_int(const char *name, int def) {
    const char *e = getenv(name);
    return e && e[0] ? atoi(e) : def;
}

void put_err(char *err, int len, const std::string &s) {
    if (err && len > 0) snprintf(err, (size_t)len, "%s", s.c_str());
}

}  // namespace

extern "C" QvTower *stbl_qv_open(const char *dir, char *err, int errlen) {
    std::unique_ptr<QvTower> t(new QvTower);
    std::unique_ptr<QvOwned> o(new QvOwned);
    try {
        CkptMeta g;
        g.add_json(std::string(dir) + "/config.json", "vision_config", "v.");
        if (!g.kv.count("v.depth")) throw std::runtime_error("vision tower: config.json has no vision_config");
        QvCfg &c = t->c;
        c.depth = (int)g.u32("v.depth"), c.dim = (int)g.u32("v.hidden_size"), c.heads = (int)g.u32("v.num_heads");
        c.inter = (int)g.u32("v.intermediate_size"), c.in_ch = (int)g.u32("v.in_channels"), c.patch = (int)g.u32("v.patch_size");
        c.tpatch = (int)g.u32("v.temporal_patch_size"), c.merge = (int)g.u32("v.spatial_merge_size"), c.out = (int)g.u32("v.out_hidden_size");
        c.npos = (int)g.u32("v.num_position_embeddings");
        c.hd = c.dim / c.heads, c.side = (int)lround(sqrt((double)c.npos));
        if (g.strs("v.hidden_act").empty() || g.strs("v.hidden_act")[0] != "gelu_pytorch_tanh")
            throw std::runtime_error("vision tower: hidden_act is not gelu_pytorch_tanh");
        if (c.side * c.side != c.npos || c.dim % c.heads || c.hd % 4 || c.hd > 96 || c.dim % 8 || c.out % 8)
            throw std::runtime_error("vision tower: sizes this tower is not written for");
        // vision_config without rope_parameters: Qwen3_5VisionConfig / Qwen4ExpVisionConfig default_rope_type "axial" and the
        // standardized default theta (10000; machine check V0 prints the official inv_freq)
        const bool has_theta = g.kv.count("v.rope_parameters.rope_theta") > 0;
        c.theta = has_theta ? (double)g.f32("v.rope_parameters.rope_theta") : 10000.0;
        std::string e;
        if (!o->f.open(dir, e)) throw std::runtime_error("vision tower: " + e);
        const int pk = c.patch_k();
        t->patch_w = qv_bf16(*o, "model.visual.patch_embed.proj.weight", (size_t)c.dim * pk);
        t->patch_b = qv_bf16(*o, "model.visual.patch_embed.proj.bias", c.dim);
        t->pos = qv_bf16(*o, "model.visual.pos_embed.weight", (size_t)c.npos * c.dim);
        o->blk.resize(c.depth);
        for (int i = 0; i < c.depth; i++) {
            const std::string b = "model.visual.blocks." + std::to_string(i) + ".";
            QvBlock &k = o->blk[i];
            k.n1w = qv_bf16(*o, b + "norm1.weight", c.dim), k.n1b = qv_bf16(*o, b + "norm1.bias", c.dim);
            k.n2w = qv_bf16(*o, b + "norm2.weight", c.dim), k.n2b = qv_bf16(*o, b + "norm2.bias", c.dim);
            k.qkv = lin(*o, b + "attn.qkv", 3 * c.dim, c.dim), k.proj = lin(*o, b + "attn.proj", c.dim, c.dim);
            k.fc1 = lin(*o, b + "mlp.linear_fc1", c.inter, c.dim), k.fc2 = lin(*o, b + "mlp.linear_fc2", c.dim, c.inter);
        }
        t->blk = o->blk.data();
        const int md = c.dim * c.merge * c.merge;
        t->mnw = qv_bf16(*o, "model.visual.merger.norm.weight", c.dim), t->mnb = qv_bf16(*o, "model.visual.merger.norm.bias", c.dim);
        t->mfc1 = lin(*o, "model.visual.merger.linear_fc1", md, md), t->mfc2 = lin(*o, "model.visual.merger.linear_fc2", c.out, md);
        QvSwitch &s = t->sw;
        const QvSwitch d;
        s.ln_fma = env_int("STBL_QV_LN_FMA", d.ln_fma), s.ln_threads = env_int("STBL_QV_LN_THREADS", d.ln_threads);
        s.ln_swap = env_int("STBL_QV_LN_SWAP", d.ln_swap), s.gelu_fma = env_int("STBL_QV_GELU_FMA", d.gelu_fma);
        s.pos_sum = env_int("STBL_QV_POS_SUM", d.pos_sum), s.rope_host = env_int("STBL_QV_ROPE_HOST", d.rope_host);
        s.attn_pbf = env_int("STBL_QV_ATTN_PBF", d.attn_pbf), s.attn = env_int("STBL_QV_ATTN", d.attn);
        if (s.attn < 0 || s.attn > 4) throw std::runtime_error("vision tower: STBL_QV_ATTN 0 to 4");
        if (s.ln_threads != 128 && s.ln_threads != 256 && s.ln_threads != 512) throw std::runtime_error("vision tower: STBL_QV_LN_THREADS 128, 256 or 512");
        qv_ck(cudaStreamCreateWithFlags(&o->st, cudaStreamNonBlocking), "stream");
        fprintf(stderr,
                "stbl: vision tower: %d blocks of %d (%d heads), patch %d x %d x %d, merge %d -> %d, theta %g%s; ln_fma %d ln_threads %d ln_swap %d "
                "gelu_fma %d pos_sum %d rope_host %d attn_pbf %d attn %d\n",
                c.depth, c.dim, c.heads, c.tpatch, c.patch, c.patch, c.merge, c.out, c.theta, has_theta ? "" : " (the config class's default)",
                s.ln_fma, s.ln_threads, s.ln_swap, s.gelu_fma, s.pos_sum, s.rope_host, s.attn_pbf, s.attn);
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        for (void *p : o->dev) cudaFree(p);
        return nullptr;
    }
    t->owned = o.release();
    return t.release();
}

extern "C" void stbl_qv_close(QvTower *t) {
    if (!t) return;
    QvOwned *o = (QvOwned *)t->owned;
    if (o) {
        for (void *p : o->dev) cudaFree(p);
        if (o->st) cudaStreamDestroy(o->st);
        delete o;
    }
    delete t;
}

extern "C" int stbl_qv_encode(QvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen) {
    std::vector<void *> tmp;
    try {
        QvOwned *o = (QvOwned *)t->owned;
        const QvCfg &c = t->c;
        const cudaStream_t st = o->st;
        const int mg2 = c.merge * c.merge, pk = c.patch_k(), md = c.dim * mg2;
        long n = 0;
        std::vector<int> cu(1, 0);
        for (int i = 0; i < images; i++) {
            const int T = grid[3 * i], H = grid[3 * i + 1], W = grid[3 * i + 2];
            if (T <= 0 || H <= 0 || W <= 0 || H % c.merge || W % c.merge) throw std::runtime_error("vision tower: grid " + std::to_string(i) + " not whole merge blocks");
            for (int f = 0; f < T; f++) cu.push_back(cu.back() + H * W);  // get_vision_cu_seqlens: a segment a frame
            n += (long)T * H * W;
        }
        // the GEMMs' grid takes 16 positions a block, at most 65,535 blocks (the serve's own pixel limit is below this)
        if (n <= 0 || n > 65535L * 16) throw std::runtime_error("vision tower: " + std::to_string(n) + " patches in one encode");
        const int N = (int)n, NM = N / mg2;
        std::vector<int> taps((size_t)N * 4), rc((size_t)N * 2);
        std::vector<float> wts((size_t)N * 4), cosv((size_t)N * c.hd), sinv((size_t)N * c.hd), inv(c.hd / 4);
        stbl_qv_tables(&c, grid, images, taps.data(), wts.data(), rc.data(), cosv.data(), sinv.data());
        stbl_qv_inv_freq(&c, inv.data());
        auto dev = [&](size_t bytes) {
            void *p = nullptr;
            qv_ck(cudaMalloc(&p, bytes), "cudaMalloc");
            tmp.push_back(p);
            return p;
        };
        auto put = [&](const void *src, size_t bytes) {
            void *p = dev(bytes);
            qv_ck(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, st), "copy");
            return p;
        };
        size_t xqb = 0;
        for (int i = 0; i < c.depth; i++)
            for (const QvLinear *l : {&t->blk[i].qkv, &t->blk[i].proj, &t->blk[i].fc1, &t->blk[i].fc2})
                if (l->mx) xqb = std::max(xqb, stbl_qv_xq_bytes(N, l->k));
        for (const QvLinear *l : {&t->mfc1, &t->mfc2})
            if (l->mx) xqb = std::max(xqb, stbl_qv_xq_bytes(NM, l->k));
        const uint16_t *pd = (const uint16_t *)put(patches, (size_t)N * pk * 2);
        const int *dtaps = (const int *)put(taps.data(), taps.size() * 4), *dcu = (const int *)put(cu.data(), cu.size() * 4);
        const float *dwts = (const float *)put(wts.data(), wts.size() * 4);
        float *dcos, *dsin;
        if (t->sw.rope_host) {
            dcos = (float *)put(cosv.data(), cosv.size() * 4), dsin = (float *)put(sinv.data(), sinv.size() * 4);
        } else {
            dcos = (float *)dev(cosv.size() * 4), dsin = (float *)dev(sinv.size() * 4);
            const int *drc = (const int *)put(rc.data(), rc.size() * 4);
            const float *dinv = (const float *)put(inv.data(), inv.size() * 4);
            stbl_qv_rope_table(dcos, dsin, drc, dinv, N, c.hd, st);
        }
        float *X0 = (float *)dev((size_t)N * pk * 4), *H = (float *)dev((size_t)N * c.dim * 4), *XN = (float *)dev((size_t)N * c.dim * 4);
        float *QKV = (float *)dev((size_t)N * 3 * c.dim * 4), *A = (float *)dev((size_t)N * c.dim * 4), *F1 = (float *)dev((size_t)N * c.inter * 4);
        float *M1 = (float *)dev((size_t)NM * md * 4), *O = (float *)dev((size_t)NM * c.out * 4);
        uint8_t *xq = xqb ? (uint8_t *)dev(xqb) : nullptr;
        uint16_t *ob = (uint16_t *)dev((size_t)std::max<long>((long)N * c.dim, (long)NM * c.out) * 2);
        size_t dump_at = 0;
        auto rec = [&](const float *src, size_t count) {
            if (!dump) return;
            stbl_qv_bf16_out(ob, src, count, st);
            qv_ck(cudaMemcpyAsync(dump + dump_at, ob, count * 2, cudaMemcpyDeviceToHost, st), "dump");
            qv_ck(cudaStreamSynchronize(st), "dump");
            dump_at += count;
        };
        // patch_embed: pixel values to BF16 (the caller's), Conv3d as a GEMM, + bias
        stbl_qv_bf16_in(X0, pd, (size_t)N * pk, st);
        stbl_qv_patch(H, t->patch_w, t->patch_b, X0, N, c.dim, pk, st);
        rec(H, (size_t)N * c.dim);
        stbl_qv_pos_add(H, t->pos, dtaps, dwts, N, c.dim, t->sw.pos_sum, st);
        rec(H, (size_t)N * c.dim);
        for (int i = 0; i < c.depth; i++) {
            const QvBlock &b = t->blk[i];
            stbl_qv_layernorm(XN, H, b.n1w, b.n1b, N, c.dim, t->sw.ln_fma, t->sw.ln_threads, t->sw.ln_swap, st);
            stbl_qv_linear(QKV, &b.qkv, XN, nullptr, N, 1, xq, st);
            stbl_qv_rope(QKV, dcos, dsin, N, c.heads, c.hd, st);
            if (t->sw.attn) stbl_qv_attention_tiled(A, QKV, dcu, (int)cu.size() - 1, N, c.heads, c.hd, t->sw.attn_pbf, t->sw.attn, st);
            else stbl_qv_attention(A, QKV, dcu, (int)cu.size() - 1, N, c.heads, c.hd, t->sw.attn_pbf, st);
            stbl_qv_linear(H, &b.proj, A, H, N, 2, xq, st);
            stbl_qv_layernorm(XN, H, b.n2w, b.n2b, N, c.dim, t->sw.ln_fma, t->sw.ln_threads, t->sw.ln_swap, st);
            stbl_qv_linear(F1, &b.fc1, XN, nullptr, N, 1, xq, st);
            stbl_qv_gelu(F1, (size_t)N * c.inter, 0, t->sw.gelu_fma, st);
            stbl_qv_linear(H, &b.fc2, F1, H, N, 2, xq, st);
            rec(H, (size_t)N * c.dim);
        }
        // merger: LayerNorm per patch, view [N / 4][4 dim], fc1, erf GELU, fc2
        stbl_qv_layernorm(XN, H, t->mnw, t->mnb, N, c.dim, t->sw.ln_fma, t->sw.ln_threads, t->sw.ln_swap, st);
        stbl_qv_linear(M1, &t->mfc1, XN, nullptr, NM, 1, xq, st);
        stbl_qv_gelu(M1, (size_t)NM * md, 1, 0, st);
        stbl_qv_linear(O, &t->mfc2, M1, nullptr, NM, 1, xq, st);
        rec(O, (size_t)NM * c.out);
        stbl_qv_bf16_out(ob, O, (size_t)NM * c.out, st);
        qv_ck(cudaMemcpyAsync(out, ob, (size_t)NM * c.out * 2, cudaMemcpyDeviceToHost, st), "out");
        qv_ck(cudaStreamSynchronize(st), "encode");
        qv_ck(cudaGetLastError(), "encode");
    } catch (const std::exception &x) {
        put_err(err, errlen, x.what());
        for (void *p : tmp) cudaFree(p);
        return -1;
    }
    for (void *p : tmp) cudaFree(p);
    return 0;
}
