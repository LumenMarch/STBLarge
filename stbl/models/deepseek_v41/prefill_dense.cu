// The DeepSeek-V4.1 recipe's part of the layer-wise prefill (S7 of the generic-engine migration; core/prefill_pass.cu runs
// the pass): its buffers (DsPf) and the dense part, in the decode path's arithmetic (models/deepseek_v41/attn_dsa.cu,
// recipe.cu). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// core/prefill.cu.

// The dense part's buffers of a pass of at most p.ncap positions, in sub-chunks of p.sub.
void DsRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)c.ds->heads * c.ds->head_dim, N = p.ncap, S = std::min(p.sub, p.ncap);
    d.hb = a.dev16(N * H);
    d.pre_mix = a.dev(N * c.hc), d.pre_ffn = a.dev(N * c.hc), d.post2 = a.dev(N * c.hc), d.comb2 = a.dev(N * c.hc * c.hc);
    d.kvs = a.dev(N * c.ds->head_dim), d.compk = a.dev((N + 8) * c.ds->head_dim), d.compg = a.dev((N + 8) * c.ds->head_dim);
    d.picks = a.devi(N * c.ds->index_topk);
    d.h = a.dev(S * H), d.res = a.dev(S * H), d.t0 = a.dev(S * std::max<size_t>(qd, H));
    d.qr = a.dev(S * c.ds->q_rank), d.q = a.dev(S * qd), d.o = a.dev(S * qd), d.low = a.dev(S * c.ds->o_groups * c.ds->o_rank);
    d.idx_q = a.dev(S * c.ds->ih * c.ds->idim), d.idx_w = a.dev(S * c.ds->ih), d.part = a.dev(S * 65);
    d.pre_attn = a.dev(S * c.hc), d.post = a.dev(S * c.hc), d.comb = a.dev(S * c.hc * c.hc);
    d.attn_sc = a.dev(S * stbl_pf_attn_scores_per_query());
    d.iscore = a.dev((size_t)64 * (m->ctx + 8));  // 64 queries at a time
    d.lat = a.dev((N / 1 + 8) * c.ds->head_dim), d.keys = a.dev((N + 8) * c.ds->idim);
    d.moe_g_s = a.dev(S * c.inter), d.moe_u_s = a.dev(S * c.inter), d.moe_mid_s = a.dev(S * c.inter);
    const int rows = (m->ds->eng_ngram - 1) * m->ds->eng_heads, nl = (int)m->ds->eng_layers.size();
    if (nl) {
        d.eng_vals = a.dev(S * rows * 256), d.eng_kv = a.dev(S * (c.hc + 1) * c.dim);
        d.eng_raw = (uint8_t *)a.raw(S * rows * 264);
        a.host(d.eng_stage, (size_t)nl * N * rows * 264);
    }
    d.nq_dev = a.devi(N);  // per position of the pass: a pinned row is never rewritten while queued
    a.host(d.nq_h, N * sizeof(int));
    d.nm_dev = a.devi(N);
    a.host(d.nm_h, N * sizeof(int));
    if (c.ds->cand_layer >= 0 && m->ctx > (int64_t)c.ds->cand_blocks * c.ds->cand_block) {
        d.ldk = (size_t)m->ctx / c.ds->cand_block + 8;
        d.ckeep = (uint8_t *)a.raw(N * d.ldk);
        d.cbs = a.dev((size_t)64 * d.ldk);
        d.cnb = a.devi(64);
        d.cpicks = a.devi((size_t)64 * c.ds->cand_blocks);
    }
    d.mh = a.dev((size_t)128 * std::max<size_t>(m->ds->dc.targets.size(), 1) * c.dim);
}

// The pass's start: the tokens' Engram history and rows (read in the background, first engram layer first, positions in
// order, while the layers before them run: eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in, 2
// when a read failed), the embeddings into every copy of the stream and the one-hot pre_mix (the first copy), into hb.
void DsRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    for (int j = 0; j < n; j++) m->ds->history.push_back((int64_t)m->ds->token_map[tokens[j]]);
    // Engram rows of every position and engram layer, read (first engram layer first, positions in order) while the layers
    // before them run; eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in (2: a read failed)
    const int erows = (m->ds->eng_ngram - 1) * m->ds->eng_heads, nl = (int)m->ds->eng_layers.size();
    d.eng_done.reset(new std::atomic<uint8_t>[std::max(1, nl * n)]());
    if (nl) {
        if (m->ds->eng_ring.ur) row_reap(m->ds->eng_ring, -1);
        RowBatch rb;  // STBL_ENG_DIRECT & 1: O_DIRECT
        for (int li = 0; li < nl; li++) rb.tab.push_back(&m->L[m->ds->eng_layers[li]].ds->eng_rows);
        rb.n = n, rb.rows = erows, rb.ncap = (size_t)p.ncap, rb.stage = d.eng_stage;
        rb.first = (int64_t)m->ds->history.size() - n;
        rb.rows_of = [](const void *ctx, int li, int64_t q) { return engram_rows((const stbl_model *)ctx, li, (int)q); };
        rb.ctx = m, rb.direct = (m->ds->eng_direct & 1) != 0, rb.align = m->dio_align;
        d.eng_read = row_batch_read(rb, d.eng_done.get());
    }
    // embedding and the one-hot pre_mix, sub-chunk by sub-chunk into hb (p.tok_dev holds the tokens)
    {
        std::vector<float> one((size_t)n * c.hc, 0.f);
        for (int j = 0; j < n; j++) one[(size_t)j * c.hc] = 1.f;
        CK(cudaMemcpyAsync(d.pre_mix, one.data(), one.size() * 4, cudaMemcpyHostToDevice, m->st));
        for (int j0 = 0; j0 < n; j0 += S) {
            const int sn = std::min(S, n - j0);
            if (m->emb.fd[0] >= 0) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                const size_t row = (size_t)c.dim * 2;
                for (int j = 0; j < sn; j++)
                    if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                        throw std::runtime_error("embedding row read failed");
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(d.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else {
                stbl_pf_embed(d.h, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
            }
            stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
        }
        CK(cudaStreamSynchronize(m->st));  // `one` goes out of scope
    }
}

// Compressor groups: the pass's rows of compk / compg start at row `lead` (the earlier positions of the first group come
// from the state).
void DsRecipe::pf_layer(stbl_model *m, PfState &p, int il, int n) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, ratio = c.ds->ratio[il], hd = c.ds->head_dim;
    const int lead = ratio > 1 ? P0 % ratio : 0;
    if (l.ds->kv_source && ratio > 1 && lead) {
        CK(cudaMemcpyAsync(d.compk + (size_t)(8 - lead) * hd, l.ds->comp_state_kv, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(d.compg + (size_t)(8 - lead) * hd, l.ds->comp_state_sc, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
    }
}

// Rows j0 .. j0 + sn - 1: Engram, the draft head's inputs (the last positions), mHC, the attention (its products, the
// compressor's latents and index keys of the groups completing here, the picks, the sparse attention, the output), hc_post
// into hb, the FFN side's mHC and norm into p.xn.
void DsRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, pos0 = P0 + j0, ratio = c.ds->ratio[il], hd = c.ds->head_dim;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)c.ds->heads * c.ds->head_dim;
    const float *rope_t = ratio ? m->ds->rope_comp : m->ds->rope_plain;
    const int erows = (m->ds->eng_ngram - 1) * m->ds->eng_heads;
    const int ds_n = m->ds->dspark ? std::min(n, 128) : 0;  // the last positions whose draft windows the prefill fills
    float *compk = d.compk + (size_t)8 * hd, *compg = d.compg + (size_t)8 * hd;  // row j: position P0 + j
    stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    if (l.ds->engram >= 0) {
        const int li = l.ds->engram;
        for (int j = j0; j < j0 + sn; j++) {  // this sub-chunk's rows
            int v;
            while ((v = d.eng_done[(size_t)li * n + j].load()) == 0) std::this_thread::yield();
            if (v == 2) throw std::runtime_error("engram row read failed");
        }
        CK(cudaMemcpyAsync(d.eng_raw, d.eng_stage + ((size_t)li * p.ncap + j0) * erows * 264, (size_t)sn * erows * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(d.eng_vals, d.eng_raw, sn * erows, m->st);
        pf_linear(m, p, l.ds->eng_kv, d.eng_kv, d.eng_vals, sn, true);
        stbl_pf_engram_gate(d.h, d.eng_kv, l.ds->eng_q, l.ds->eng_k, c.dim, c.hc, c.eps, sn, m->st);
    }
    const std::vector<int> &tg = m->ds->dc.targets;
    for (int t = 0; ds_n && t < (int)tg.size(); t++)
        if (il == tg[t])
            for (int j = std::max(j0, n - ds_n); j < j0 + sn; j++)
                stbl_hc_mean(d.mh + ((size_t)(j - (n - ds_n)) * tg.size() + t) * c.dim, d.h + (size_t)(j - j0) * H, c.hc, c.dim, m->st);
    stbl_pf_hc_mixes(d.pre_attn, d.post, d.comb, d.h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0], c.hc, c.dim,
                     c.ds->sinkhorn, c.eps, c.ds->hc_eps, sn, d.part, m->st);
    stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
    if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, d.t0, nullptr, 0);
    stbl_rms_norm(p.xn, d.t0, l.ds->norm[0], sn, c.dim, c.eps, m->st);
    pf_mark(m, p, 0);
    // attention products (attention() part 0)
    float *kvs = d.kvs + (size_t)j0 * hd;
    pf_linear(m, p, l.ds->wq_a, d.t0, p.xn, sn, true);
    stbl_rms_norm(d.qr, d.t0, l.ds->q_norm, sn, c.ds->q_rank, c.eps, m->st);
    pf_linear(m, p, l.ds->wkv, d.t0, p.xqs, sn, true, l.ds->wq_a.type == DT_F8_E4M3);
    stbl_rms_norm(kvs, d.t0, l.ds->kv_norm, sn, hd, c.eps, m->st);
    stbl_rope_n(kvs, hd, rope_t + (size_t)pos0 * c.ds->rope, sn, 1, hd, c.ds->rope, 0, m->st);
    stbl_act_quant_fp8(kvs, sn * hd, m->st);
    pf_linear(m, p, l.ds->wq_b, d.q, d.qr, sn, true);
    stbl_rope_n(d.q, qd, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->heads, hd, c.ds->rope, 0, m->st);
    if (ratio) {
        if (l.ds->kv_source) {
            pf_linear(m, p, l.ds->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
            if (ratio > 1) pf_linear(m, p, l.ds->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
        }
        if (l.ds->index_source) {
            pf_linear(m, p, l.ds->idx_wq_b, d.idx_q, d.qr, sn, true);
            stbl_rope_n(d.idx_q, (size_t)c.ds->ih * c.ds->idim, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->ih, c.ds->idim, c.ds->rope, 0, m->st);
            stbl_act_quant_fp4(d.idx_q, sn * c.ds->ih * c.ds->idim, 32, 0, m->st);
            pf_linear(m, p, l.ds->idx_proj, d.idx_w, p.xn, sn, true);
            stbl_scale_bf16(d.idx_w, (float)(1.0 / sqrt((double)c.ds->idim) * (1.0 / sqrt((double)c.ds->ih))), sn * c.ds->ih, m->st);
        }
    }
    pf_mark(m, p, 1);
    // the compressor's latents of the groups completing in this sub-chunk, their index keys, the picks
    if (ratio) {
        if (l.ds->kv_source) {
            // groups g (positions g * ratio .. g * ratio + ratio - 1) whose last position is in this sub-chunk
            const int gs = pos0 / ratio, ng = (pos0 + sn) / ratio - gs;
            if (ng > 0) {
                float *lat = l.ds->comp_kv + (size_t)gs * hd;
                if (ratio == 1) {
                    stbl_rms_norm(lat, compk + (size_t)(gs - P0) * hd, l.ds->comp_norm, ng, hd, c.eps, m->st);
                } else {
                    const long r0 = (long)gs * ratio - P0;  // row of the group's first position (>= -lead)
                    stbl_pf_compress_pool(d.lat, compk + r0 * hd, compg + r0 * hd, ratio, hd, ng, m->st);
                    stbl_rms_norm(lat, d.lat, l.ds->comp_norm, ng, hd, c.eps, m->st);
                }
                if (l.ds->index_source) {  // index keys from the latents before their RoPE
                    float *key = l.ds->idx_k + (size_t)gs * c.ds->idim;
                    pf_linear(m, p, l.ds->idx_wk, d.keys, lat, ng, true);
                    stbl_rms_norm(key, d.keys, l.ds->idx_k_norm, ng, c.ds->idim, c.eps, m->st);
                    stbl_pf_rope(key, c.ds->idim, m->ds->rope_comp, gs * ratio, ratio, ng, 1, c.ds->idim, c.ds->rope, 0, m->st);
                    stbl_act_quant_fp4(key, ng * c.ds->idim, 32, 0, m->st);
                }
                stbl_pf_rope(lat, hd, m->ds->rope_comp, gs * ratio, ratio, ng, 1, hd, c.ds->rope, 0, m->st);
                stbl_act_quant_fp4(lat, ng * hd, 16, 1, m->st);
            }
        }
        if (l.ds->index_source) pf_index(m, p, il, P0, j0, sn);
    }
    pf_mark(m, p, 2);
    // sparse attention (part 2)
    const int rs = ratio ? pick_ratio(c, il) : 0, last = pos0 + sn - 1;
    const int nmax = std::min(c.ds->window, last + 1) + (ratio ? std::min(c.ds->index_topk, (last + 1) / rs) : 0);
    stbl_pf_sparse_attn(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, l.ds->win_kv, c.ds->window,
                        ratio ? m->L[owner_of(c, il)].ds->comp_kv : l.ds->win_kv, d.kvs, d.picks, c.ds->index_topk, c.ds->index_topk,
                        rs, P0, j0, sn, nmax, l.ds->sinks, c.ds->heads, hd, (float)(1.0 / sqrt((double)hd)), d.attn_sc, m->st);
    pf_mark(m, p, 3);
    stbl_rope_n(d.o, qd, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->heads, hd, c.ds->rope, 1, m->st);
    stbl_act_quant_fp8(d.o, sn * (int)qd, m->st);
    if (l.ds->wo_a8)
        stbl_pf_strided(d.low, l.ds->wo_a8, 2, l.ds->wo_a8s, d.o, (int)qd, c.ds->o_groups * c.ds->o_rank, c.ds->o_groups * c.ds->o_rank,
                        (int)qd / c.ds->o_groups, sn, 1, c.ds->o_rank, m->st);
    else
        stbl_pf_strided(d.low, l.ds->wo_a.w, 1, nullptr, d.o, (int)qd, c.ds->o_groups * c.ds->o_rank, c.ds->o_groups * c.ds->o_rank,
                        (int)qd / c.ds->o_groups, sn, 1, c.ds->o_rank, m->st);
    pf_linear(m, p, l.ds->wo_b, p.sub_out, d.low, sn, true);
    // the FFN input
    stbl_hc_post_n(d.res, p.sub_out, d.h, d.post, d.comb, c.hc, c.dim, sn, m->st);
    stbl_pf_hc_mixes(d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc,
                     d.res, l.ds->hc_fn[1], l.ds->hc_scale[1], l.ds->hc_base[1], c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps, sn,
                     d.part, m->st);
    stbl_hc_pre_n(d.t0, d.res, d.pre_attn, c.hc, c.dim, sn, m->st);
    stbl_rms_norm(p.xn, d.t0, l.ds->norm[1], sn, c.dim, c.eps, m->st);
    stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.res, (size_t)sn * H, m->st);  // hb now holds res
}

// The routed experts' input (FP8 per 32) into p.xq, which the shared expert (FP8 w1, w3, w2) reads too.
void DsRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const Layer &l = m->L[il];
    float *xq = p.xq + (size_t)j0 * c.dim;
    stbl_act_quant_fp8_to(xq, p.xn, sn * c.dim, m->st);
    pf_linear(m, p, l.sh_w1, d.moe_g_s, xq, sn, true, true);
    pf_linear(m, p, l.sh_w3, d.moe_u_s, xq, sn, true, true);
    stbl_swiglu(d.moe_mid_s, d.moe_g_s, d.moe_u_s, 1.f, c.swiglu_limit, sn * c.inter, m->st);
    pf_linear(m, p, l.sh_w2, p.shared + (size_t)j0 * c.dim, d.moe_mid_s, sn, true);
    pf_mark(m, p, 4);
}

// The pass's rows of the window ring (its KV rows) and of the compressor's half-block state (its kv / gate rows).
const float *DsRecipe::pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) {
    const DsLayer &l = *m->L[il].ds;
    DsPf &d = m->ds->pf;
    const size_t hd = m->c.ds->head_dim;
    if (s.p == l.win_kv) return d.kvs;
    if (l.comp_state_kv && s.p == l.comp_state_kv) return d.compk + 8 * hd;
    if (l.comp_state_sc && s.p == l.comp_state_sc) return d.compg + 8 * hd;
    return nullptr;
}

// hc_post of the layer's output (p.sub_out) into hb, the next layer's stream; STBL_PF_DUMP appends it.
void DsRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const size_t H = (size_t)c.hc * c.dim;
    stbl_bf16_to_f32_async(d.res, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    stbl_hc_post_n(d.h, p.sub_out, d.res, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc,
                   c.dim, sn, m->st);
    stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
    if (p.dump) {
        std::vector<float> hv = to_host(m, d.h, (int)(sn * H));
        fwrite(hv.data(), 4, hv.size(), p.dump);
    }
}

void DsRecipe::pf_layer_end(stbl_model *m, PfState &p, int il) {
    DsPf &d = m->ds->pf;
    std::swap(d.pre_mix, d.pre_ffn);
}

// Row j's output head input: hc_pre with its pre_mix, the output norm.
void DsRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const size_t H = (size_t)c.hc * c.dim;
    stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j * H, H, m->st);
    stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j * c.hc, c.hc, c.dim, 1, m->st);
    stbl_rms_norm(p.xn, d.t0, m->out_norm, 1, c.dim, c.eps, m->st);
}

// The Engram reads are over (ok: a failed one throws here).
void DsRecipe::pf_end(stbl_model *m, PfState &p, bool ok) {
    DsPf &d = m->ds->pf;
    if (!d.eng_read.valid()) return;
    if (ok) return d.eng_read.get();
    try {
        d.eng_read.get();
    } catch (...) {
    }
}

// The routed experts of a prefill group (ExpertOp::batch): gate and up of every expert in one tree GEMM over their pairs
// (MXFP4 codes with their E8M0 scales, as in the slot), SwiGLU times the routing weights, FP8 quantization, down into p.eo.
void ds_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    std::vector<PfMatH> gu, dn;
    for (int g = 0; g < b.ne; g++) {
        const uint8_t *w = b.slot[g];
        const int q0 = b.q0[g];
        gu.push_back({w + xs.seg[0].at, w + xs.seg[0].scale_at, p.xq, p.xi + q0, p.g + (size_t)q0 * c.inter, nullptr, b.cnt[g]});
        dn.push_back({w + xs.seg[2].at, w + xs.seg[2].scale_at, p.mid + (size_t)q0 * c.inter, nullptr, p.eo, p.yi + q0, b.cnt[g]});
    }
    for (int g = 0; g < b.ne; g++) {
        PfMatH x = gu[g];
        x.w = b.slot[g] + xs.seg[1].at, x.s = b.slot[g] + xs.seg[1].scale_at, x.y = p.u + ((float *)gu[g].y - p.g);
        gu.push_back(x);
    }
    const void *mg = pf_mats(m, p, gu);
    const int fmt = 2;
    stbl_pf_tree(mg, (int)gu.size(), b.widest, fmt, p.tr, c.inter, c.dim, c.dim, c.inter, 1, 0, st);
    stbl_pf_swiglu(p.mid, p.g, p.u, p.wts, limit, c.inter, b.q, st);
    stbl_act_quant_fp8(p.mid, b.q * c.inter, st);
    const void *md = pf_mats(m, p, dn);
    stbl_pf_tree(md, (int)dn.size(), b.widest, fmt, p.tr, c.dim, c.inter, c.inter, c.dim, 1, 1, st);
}
