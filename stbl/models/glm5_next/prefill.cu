// GLM-5.3-Flash's layer-wise prefill (core/recipe.h pf_*; core/prefill_pass.cu runs the pass): every position of a pass through
// a layer before the next layer, the routed experts read once per layer for the whole pass (ExpertOp::batch). Bit for bit the
// decode path: KDA runs a sub-chunk's positions through the decode path's convolution and recurrence kernels in one launch
// each (the recurrence commits them: the state the last of them leaves, as a run of one-position forwards would; the last
// forward's kept positions folded first), its BF16 products through stbl_pf_strided (each column as stbl_gemv_bf16), the FP8
// ones through stbl_gemv_fp8b_n (8 columns a launch, each as one column); MLA runs in groups of kMaxPos positions through the
// decode path's own steps (its rows written into the caches in position order). The pass's streams stay in GlmPf::S. Not a
// compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after core/prefill.cu.

// glm_gemv for a sub-chunk's BF16 product (the KDA projections), STBL_PF_FAST=2 first (core/pf_fast.cu: an FP32 GEMM on the exact F32
// values, not bit for bit the decode path); glm_gemv itself, which the decode path runs, is untouched.
void glm_pf_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa) {
    if (!l.fp8 && n > kMaxPos && pff_bf16(m, l.w, l.rows, l.k, y, x, (int)xs, n, true)) return;
    glm_gemv(m, l, y, x, xs, n, qa);
}

void GlmRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    const GlmCfg &h = glm_of(m)->c;
    GlmPf &f = glm_of(m)->pf;
    const size_t N = p.ncap, S = std::min(p.sub, p.ncap), H = (size_t)c.hc * c.dim, HD = (size_t)h.kda_heads * h.kda_hd;
    const size_t mix = (size_t)(2 + c.hc) * c.hc, rr = stbl_glm_kda_rec_row(h.kda_hd);
    const size_t qa_w = stbl_qa128_floats(std::max({c.dim, h.heads * h.vdim, h.dense_inter, h.q_rank}));
    const size_t inter = std::max(h.dense_inter, c.inter);
    f.S = a.dev(N * H), f.post = a.dev(N * c.hc), f.comb = a.dev(N * c.hc * c.hc);
    f.pre = a.dev(S * c.hc), f.apost = a.dev(S * c.hc), f.acomb = a.dev(S * c.hc * c.hc), f.part = a.dev(S * mix);
    f.hcin = a.dev(S * c.dim), f.x = a.dev(S * c.dim), f.att = a.dev(S * c.dim);
    f.qkv_raw = a.dev(3 * S * HD), f.qkv = a.dev(3 * S * HD);
    f.fa = a.dev(S * h.kda_hd), f.fb = a.dev(S * HD), f.ga = a.dev(S * h.kda_hd), f.gb = a.dev(S * HD), f.bb = a.dev(S * h.kda_heads);
    f.rec = a.dev(S * h.kda_heads * rr), f.qn = a.dev(S * HD), f.o = a.dev(S * HD), f.on = a.dev(S * HD);
    f.qa = a.dev(S * qa_w);
    f.g = a.dev(S * inter), f.u = a.dev(S * inter), f.mid = a.dev(S * inter);
    f.dout = a.dev((size_t)p.pairs_cap * c.dim);
}

// The pass's start: a sequence's start zeroes the KDA states; the embeddings into every copy of the streams.
void GlmRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    GlmPf &f = s.pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    f.n = n;
    f.tokens.assign(tokens, tokens + n);
    if (m->pos == 0) glm_zero_states(m);
    s.mm = stbl_qv_mm_find(m);
    for (int j0 = 0; j0 < n; j0 += S) {
        const int sn = std::min(S, n - j0);
        if (m->emb.fd[0] >= 0) {
            CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
            const size_t row = (size_t)c.dim * 2;
            for (int j = 0; j < sn; j++)
                if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                    throw std::runtime_error("embedding row read failed");
            CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
            stbl_pf_embed(f.S + j0 * H, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
        } else {
            stbl_pf_embed(f.S + j0 * H, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
        }
        if (s.mm) stbl_qv_mm_embed(s.mm, f.S + j0 * H, m->pos + j0, sn, c.dim, c.hc, m->st);  // image tokens: their features
    }
}

// Rows j0 .. j0 + sn - 1 of layer il up to the FFN input: attn_hc, the attention (KDA: the sub-chunk at once; MLA: kMaxPos
// positions at a time), attn_hc's merge into the streams, ffn_hc (its merge's coefficients kept for pf_back) and the norm into p.xn.
void GlmRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    GlmPf &f = s.pf;
    GlmLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim, HD = (size_t)h.kda_heads * h.kda_hd;
    float *Sg = f.S + (size_t)j0 * H;
    auto hc_in = [&](int q, float *pre, float *post, float *comb, const float *norm, float *out) {
        stbl_glm_hc_coef(pre, post, comb, Sg, W.hc_fn[q], W.hc_scale[q], W.hc_base[q], c.hc, c.dim, h.sinkhorn, c.eps, h.hc_eps, sn,
                         f.part, m->st);
        stbl_hy_ihc_pre(f.hcin, Sg, pre, c.hc, c.dim, sn, m->st);
        stbl_hy_rms_norm(out, c.dim, f.hcin, c.dim, norm, sn, c.dim, c.eps, m->st);
    };
    hc_in(0, f.pre, f.apost, f.acomb, W.in_norm, f.x);
    if (W.kda) {
        glm_pf_gemv(m, W.q, f.qkv_raw, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.k, f.qkv_raw + sn * HD, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.v, f.qkv_raw + 2 * sn * HD, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.fa, f.fa, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.fb, f.fb, f.fa, h.kda_hd, sn, nullptr);
        glm_pf_gemv(m, W.ga, f.ga, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.gb, f.gb, f.ga, h.kda_hd, sn, nullptr);
        glm_pf_gemv(m, W.b, f.bb, f.x, c.dim, sn, nullptr);
        stbl_glm_kda_conv(f.qkv, W.ring, f.qkv_raw, W.conv_w, (int)(3 * HD), h.conv_kw, sn, m->pos + j0, h.ring, 1, m->st);
        stbl_glm_kda_prep(f.rec, f.qn, f.qkv, f.fb, f.bb, W.A_log, W.dt, h.lower, h.kda_heads, h.kda_hd, sn, m->st);
        const float *rec_old = s.rec[m->rec_par] + (size_t)W.kidx * s.rec_layer;
        stbl_glm_kda_rec(W.S, rec_old, j0 == 0 ? m->rec_pend : 0, f.rec, f.qn, f.o, sn, 1, 1, h.kda_heads, h.kda_hd, m->st);
        stbl_glm_gated_norm(f.on, f.o, f.gb, W.o_norm, h.kda_heads, h.kda_hd, c.eps, sn, m->st);
        glm_pf_gemv(m, W.o, f.att, f.on, HD, sn, nullptr);
    } else {
        for (int g = 0; g < sn; g += kMaxPos) {
            const int cnt = std::min(kMaxPos, sn - g);
            glm_attn_pre(m, W, f.x + (size_t)g * c.dim, cnt);
            glm_attn_mid(m, W, cnt, m->pos + j0 + g, false);
            glm_attn_post(m, W, cnt, f.att + (size_t)g * c.dim);
        }
    }
    stbl_glm_hc_post(Sg, Sg, f.att, f.apost, f.acomb, c.hc, c.dim, sn, m->st);
    hc_in(1, f.pre, f.post + (size_t)j0 * c.hc, f.comb + (size_t)j0 * c.hc * c.hc, W.post_norm, p.xn);
}

// The routed experts' input (ExpertOp::in_quant of p.xn) into p.xq rows j0.., the shared expert's output into p.shared rows j0...
void GlmRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    GlmPf &f = s.pf;
    const GlmLayer &W = s.layer[il];
    float *xq = p.xq + (size_t)j0 * c.dim;
    stbl_act_quant_b128(xq, c.dim, p.xn, c.dim, c.dim, sn, m->st);
    glm_gemv(m, W.sh_gate, f.g, nullptr, 0, sn, nullptr, xq, c.dim);
    glm_gemv(m, W.sh_up, f.u, nullptr, 0, sn, nullptr, xq, c.dim);
    stbl_glm_swiglu_q(f.mid, f.g, f.u, c.inter, sn, c.inter, c.swiglu_limit, m->st);
    glm_gemv(m, W.sh_down, p.shared + (size_t)j0 * c.dim, nullptr, 0, sn, nullptr, f.mid, c.inter);
}

void GlmRecipe::pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
    GlmState &s = *glm_of(m);
    GlmPf &f = s.pf;
    const GlmLayer &W = s.layer[il];
    glm_mlp(m, W.d_gate, W.d_up, W.d_down, p.xn, p.shared + (size_t)j0 * m->c.dim, sn, f.qa, f.g, f.u, f.mid);
}

void GlmRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    GlmPf &f = glm_of(m)->pf;
    float *Sg = f.S + (size_t)j0 * c.hc * c.dim;
    stbl_glm_hc_post(Sg, Sg, p.sub_out, f.post + (size_t)j0 * c.hc, f.comb + (size_t)j0 * c.hc * c.hc, c.hc, c.dim, sn, m->st);
}

void GlmRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    stbl_glm_hc_mean(s.hcin, s.pf.S + (size_t)j * c.hc * c.dim, c.hc, c.dim, 1, m->st);
    stbl_hy_rms_norm(p.xn, c.dim, s.hcin, c.dim, m->out_norm, 1, c.dim, c.eps, m->st);
}

// The layer-wise prefill's form of the experts (core/prefill_pass.cu): per expert its pairs, gate and up as the decode path
// computes each column (the same multi-column kernel), the SwiGLU and its quantization, down, the BF16 outputs into p.eo row yi.
void glm_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    GlmPf &f = glm_of(m)->pf;
    const int D = c.dim, I = c.inter;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) glm_expert_gemv(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += 8) {
                const int cn = std::min(8, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < 8; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMxBatch) flush();
            }
        flush();
    };
    auto xin = [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * D; };
    cols(xs.mat_at[0], I, D, xin, [&](int q) { return p.g + (size_t)q * I; });
    cols(xs.mat_at[1], I, D, xin, [&](int q) { return p.u + (size_t)q * I; });
    stbl_glm_swiglu_q(p.mid, p.g, p.u, I, b.q, I, limit, st);
    cols(xs.mat_at[2], D, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return f.dout + (size_t)q * D; });
    stbl_glm_scatter_bf16(p.eo, f.dout, p.yi, b.q, D, st);
}

// STBL_GDEC_P7: glm_expert_batch on 7-bit slots (the borrowed slots' experts land in that form too), line for line but its GEMV
void glm_expert_gemv_p7(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                        int rows, int k);  // experts.cu
void glm_expert_batch_p7(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    GlmPf &f = glm_of(m)->pf;
    const int D = c.dim, I = c.inter;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) glm_expert_gemv_p7(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += 8) {
                const int cn = std::min(8, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < 8; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMxBatch) flush();
            }
        flush();
    };
    auto xin = [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * D; };
    cols(xs.mat_at[0], I, D, xin, [&](int q) { return p.g + (size_t)q * I; });
    cols(xs.mat_at[1], I, D, xin, [&](int q) { return p.u + (size_t)q * I; });
    stbl_glm_swiglu_q(p.mid, p.g, p.u, I, b.q, I, limit, st);
    cols(xs.mat_at[2], D, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return f.dout + (size_t)q * D; });
    stbl_glm_scatter_bf16(p.eo, f.dout, p.yi, b.q, D, st);
}
