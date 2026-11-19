// split_engine.py: stbl/model.cu lines 3883-4143, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// run.py's --conf auto: verify seconds ~ a + s * positions, draft_s the draft's seconds.
struct DraftRule {
    double a, s, draft_s;
};
// STBL_CONF_MARGIN: P(draft right | the drafts before it right) = sigmoid(w0 conf + w1 + w2 margin), fitted on the
// rerank1 runs of en-essay, zh-story and en-chat (none in the speed suite; sim/conf_price_eval.py); kMgGate: see above.
constexpr double kMgW[3] = {0.736, -0.837, 0.387}, kMgGate = 4.0;

// generic: mixed
// Drafts the block's tokens after `token` (n of them; n 0: dspark_block_size), the greedy token following the last
// position. ids[k] is the guess for the position k + 1 after `token`; conf[k] its confidence logit. Returns n; with a rule
// (STBL_DRAFT_LAZY), only the drafts the rule verifies, their count (the rest: ids -1, conf NaN past the deciding one).
// n (<= kMaxPos) other than the block: a longer block (more noise tokens); shift > 0: a relay, `token` taken to sit
// shift positions after the last position's successor (the window still ends at the last position).
int ds_draft(stbl_model *m, int token, int *ids, float *conf, const DraftRule *rule = nullptr, int n = 0, int shift = 0) {
    const Cfg &c = m->c;
    if (!m->ds->dspark) throw std::runtime_error("no draft head loaded (STBL_DSPARK)");
    if (m->pos < 2) throw std::runtime_error("draft needs at least two positions");
    if (token < 0 || token >= c.vocab) throw std::runtime_error("token out of range");
    using clk = std::chrono::steady_clock;
    const auto t_start = clk::now();
    auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    trace_ev(m, 'd', 0, 0);
    ds_flush(m);
    const int i = m->pos - 1, B = m->ds->dc.block, XE = m->ds->dc.experts;
    if (n == 0) n = B;
    if (n < 1 || n > kMaxPos || shift < 0) throw std::runtime_error("bad draft block");
    const size_t H = (size_t)c.hc * c.dim;
    const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};
    int toks[kMaxPos];
    for (int j = 0; j < n; j++) toks[j] = j == 0 ? token : m->ds->dc.noise;
    embed_rows(m, toks, n);
    for (int j = 0; j < n; j++) {
        stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : toks[j], c.dim, c.hc, m->st);
        CK(cudaMemcpyAsync(m->ds->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
    m->ds->ds_nw_on = m->ds->ds_nowait && n == B && !m->ds->ds_exp && m->ur;
    if (m->ds->ds_nw_on) {  // STBL_DS_NOWAIT: which draft experts count as cached is fixed here, before any block runs
        m->ds->ds_nw_drafts++;
        m->ds->ds_have.resize(m->ds->D.size() * XE);
        for (size_t L = 0; L < m->ds->D.size(); L++)
            for (int e = 0; e < XE; e++)
                m->ds->ds_have[L * XE + e] = resident(m, (uint64_t)(c.layers + L) << 32 | (uint32_t)e);
    }
    for (int L = 0; L < (int)m->ds->D.size(); L++) ds_block(m, L, i, n, i + 1 + shift);
    m->ds->ds_nw_on = false;
    stbl_hc_pre_n(m->t0, m->h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->xn, m->t0, m->ds->ds_norm, n, c.dim, c.eps, m->st);
    auto head = [&] {
        if (m->ds->ds_head8) {  // STBL_DS_HEAD8: drafts only steer the verification, so an FP8 head reading half the bytes will do
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_fp8_n(m->logits, m->ds->ds_head8, m->ds->ds_head8_s, m->xq, c.vocab, c.dim, 0, n, m->st);
        } else if (m->ds->ds_head6) {  // STBL_HEAD_MX6=2
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            stbl_gemv_mx6_n(m->logits, m->ds->ds_head6, m->xq, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        } else {
            stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        }
    };
    if (!rule) head();
    const std::vector<float> xk = to_host(m, m->t0, n * c.dim);  // also completes the blocks (and the output head)
    trace_ev(m, 'h', 0, 0);
    const int R = m->ds->dc.rank;  // the markov embedding's width
    auto confidence = [&](int k, const float *emb) {  // draft k's: its block output and the markov embedding of the token before
        double s = 0;
        for (int d = 0; d < c.dim; d++) s += (double)m->ds->ds_conf[d] * xk[(size_t)k * c.dim + d];
        for (int d = 0; d < R; d++) s += (double)m->ds->ds_conf[c.dim + d] * emb[d];
        return (float)s;
    };
    if (rule) {  // drafts_to_verify step by step: its expected time per token falls to one minimum, so stop at the first rise
        m->dc_b = 0.9 * m->dc_b + 0.1 * since(t_start);
        m->round_t0 = t_start, m->round_open = true, m->fit_a = rule->a, m->fit_s = rule->s;
        for (int k = 0; k < n; k++) ids[k] = -1, conf[k] = NAN;
        stbl_embed(m->ds->ds_emb, m->ds->ds_mk_embd, token, R, 1, m->st);
        const bool mg = m->conf_margin;
        const double H = std::max(m->dc_hm - m->dc_m, 0.0), rate = m->rt_tok / m->rt_sec;
        auto score = [&](int nv, double tokens) {  // the rule minimises this over the draft count nv
            const double draft = m->conf_price ? m->dc_b + (nv ? H + nv * m->dc_m : 0.0) : rule->draft_s;
            const double sec = draft + rule->a + rule->s * (nv + 1);
            return m->conf_price == 2 ? rate * sec - tokens : sec / tokens;
        };
        auto p_right = [&](int k, float cf, double margin) {  // drafts past the block (STBL_DRAFT_EXT) with kDsExtBias
            const double ext = k < B ? 0.0 : kDsExtBias;
            return 1 / (1 + exp(-((mg ? kMgW[0] * cf + kMgW[1] + kMgW[2] * margin : 1.15 * cf - 0.1) + ext)));
        };
        const int V = m->draft_vocab > 0 && m->ds->ds_head8 ? std::min(m->draft_vocab, c.vocab) : c.vocab;  // rows scored
        std::vector<float> hvv(R + 2);  // host: the markov embedding of the newest draft, then its top two values
        float *hv = hvv.data();
        int id[kMaxPos];
        std::copy_n(to_host(m, m->ds->ds_emb, R).data(), R, hv);
        int steps = 0;  // STBL_HEAD_DUMP: drafts whose argmax ran
        // STBL_DS_SCREEN: logits hold the MXFP4 copy's scores until a position has too many candidates (then the full head)
        bool exact = !(m->ds->ds_q4 && V == c.vocab);
        auto step = [&](int k) {  // draft k: (with the first, the output head,) markov bias, argmax and the next embedding
            const auto t0 = clk::now();
            steps++;
            if (k == 0 && V == c.vocab) {
                if (exact) head();
                else {
                    stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                    const uint8_t *w4 = m->ds->ds_q4, *s4 = m->ds->ds_q4_s;
                    const float *xs[kMaxPos];
                    float *ys[kMaxPos];
                    for (int j = 0; j < n; j++) xs[j] = m->xq + (size_t)j * c.dim, ys[j] = m->logits + (size_t)j * V;
                    const void *wp = w4, *sp = s4;
                    stbl_gemv_mxfp4_cols_split(&wp, &sp, &n, xs, ys, 1, V, c.dim, m->st);
                    stbl_norm_ru(m->ds->ds_xnorm, m->xq, n, c.dim, m->st);
                    if (m->ds->ds_chk && m->ds->ds_head6)  // STBL_DS_SCREEN=2: the full head too, to check every screened draft against
                        stbl_gemv_mx6_n(m->ds->ds_chk, m->ds->ds_head6, m->xq, (size_t)c.dim, V, c.dim, n, m->st);
                    else if (m->ds->ds_chk)
                        stbl_gemv_fp8_n(m->ds->ds_chk, m->ds->ds_head8, m->ds->ds_head8_s, m->xq, V, c.dim, 0, n, m->st);
                }
            }
            if (k == 0 && V < c.vocab) {  // STBL_DRAFT_VOCAB: logits [n][V]
                stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
                stbl_gemv_fp8_n(m->logits, m->ds->ds_head8, m->ds->ds_head8_s, m->xq, V, c.dim, 0, n, m->st);
            }
            stbl_gemv_bf16(m->ds->ds_bias, m->ds->ds_mk_head, m->ds->ds_emb, c.vocab, R, 0, 0, m->st);
            auto pick = [&] {
                if (exact)
                    stbl_argmax2_add(m->ds->ds_ids + k, m->ds->ds_top2 + 2 * k, m->logits + (size_t)k * V, m->ds->ds_bias, V, m->ds->ds_pv,
                                     m->ds->ds_pi, m->ds->ds_pv2, m->st);
                else
                    stbl_ds_screen(m->ds->ds_ids + k, m->ds->ds_top2 + 2 * k, m->ds->ds_cnt + k, m->logits + (size_t)k * V, m->ds->ds_bias,
                                   m->ds->ds_cb, m->ds->ds_head6 ? m->ds->ds_head6 : m->ds->ds_head8, m->ds->ds_head6 ? nullptr : m->ds->ds_head8_s,
                                   m->xq + (size_t)k * c.dim, m->ds->ds_xnorm + k,
                                   m->ds->ds_screen_c, V, c.dim, kScreenCap, m->ds->ds_scr, m->st);
                if (k + 1 < n) stbl_embed_dev(m->ds->ds_emb, m->ds->ds_mk_embd, m->ds->ds_ids + k, R, m->st);
                CK(cudaMemcpyAsync(hv, m->ds->ds_emb, R * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(hv + R, m->ds->ds_top2 + 2 * k, 2 * 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(id + k, m->ds->ds_ids + k, 4, cudaMemcpyDeviceToHost, m->st));
            };
            pick();
            int cnt = 0, cid = 0;
            float cv[2];
            if (!exact) CK(cudaMemcpyAsync(&cnt, m->ds->ds_cnt + k, 4, cudaMemcpyDeviceToHost, m->st));
            if (!exact && m->ds->ds_chk) {
                stbl_argmax2_add(m->ds->ds_chk_id, (float *)(m->ds->ds_chk_id + 2), m->ds->ds_chk + (size_t)k * V, m->ds->ds_bias, V, m->ds->ds_pv, m->ds->ds_pi,
                                 m->ds->ds_pv2, m->st);
                CK(cudaMemcpyAsync(&cid, m->ds->ds_chk_id, 4, cudaMemcpyDeviceToHost, m->st));
                CK(cudaMemcpyAsync(cv, m->ds->ds_chk_id + 2, 8, cudaMemcpyDeviceToHost, m->st));
            }
            CK(cudaStreamSynchronize(m->st));
            if (!exact) {
                m->ds->dss_counts.push_back(cnt);
                if (m->ds->ds_chk && cnt <= kScreenCap && (cid != id[k] || memcmp(cv, hv + R, 8))) m->ds->dss_bad++;
                if (cnt > kScreenCap) {  // too many candidates: the full head from here on
                    m->ds->dss_full++;
                    exact = true;
                    head();
                    pick();  // the bias is still that of draft k; the next embedding comes from the new id
                    CK(cudaStreamSynchronize(m->st));
                }
            }
            double &avg = k == 0 ? m->dc_hm : m->dc_m;
            avg = 0.9 * avg + 0.1 * since(t0);
        };
        double acc = 1, tokens = 1, best = score(0, tokens);
        int nv = 0;
        const uint64_t rd = m->conf_rounds;
        const int force = rd < m->conf_force.size() ? m->conf_force[rd] : -1;
        if (m->conf_log)
            fprintf(m->conf_log, "R %llu %d %d %.6f %.6f %.6f %.6f %.6f %.6f\n", (unsigned long long)rd, m->pos, n, rule->a, rule->s,
                    m->dc_b, H, m->dc_m, best);
        for (int k = 0; k < n; k++) {
            conf[k] = confidence(k, hv);
            if (force >= 0 ? k >= force : mg && k == 0 && !(score(1, 1 + p_right(0, conf[0], kMgGate)) < best)) break;  // not even then: skip the head
            if (mg) step(k);
            const double mgn = mg ? hv[R] - hv[R + 1] : 0.0, p = p_right(k, conf[k], mgn);
            acc *= p;
            tokens += acc;
            const double v = score(k + 1, tokens);
            if (m->conf_log) fprintf(m->conf_log, "k %d %.4f %.4f %.5f %.5f %.6f\n", k, conf[k], mgn, p, tokens, v);
            if (force < 0 && !(v < best)) break;
            best = v, nv = k + 1;
            if (!mg) step(k);
        }
        if (m->conf_log) fprintf(m->conf_log, "N %d\n", nv);
        std::copy(id, id + nv, ids);
        if (m->hd_draft) {  // STBL_HEAD_DUMP: {pos, token, n, nv, steps, ids[kMaxPos]}, xq [n][dim], xn [n][dim]
            int hdr[5 + kMaxPos] = {m->pos, token, n, nv, steps};
            for (int k = 0; k < kMaxPos; k++) hdr[5 + k] = k < n && k < steps ? id[k] : -1;
            stbl_act_quant_fp8_to(m->xq, m->xn, n * c.dim, m->st);
            const std::vector<float> q = to_host(m, m->xq, n * c.dim), x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 5 + kMaxPos, m->hd_draft);
            fwrite(q.data(), 4, q.size(), m->hd_draft);
            fwrite(x.data(), 4, x.size(), m->hd_draft);
            fflush(m->hd_draft);
        }
        trace_ev(m, 'e', 0, 0);
        m->ext_nv = nv;
        return nv;
    }
    // generic: experimental (STBL_DSGUESS, STBL_COSTLOG)
    if (m->dsguess > 0 || m->costlog) {  // STBL_DSGUESS / STBL_COSTLOG: every layer's router on the draft streams
        const int E = c.experts;
        m->dsg_pred.assign(c.layers, {});
        std::fill(m->cost_pred, m->cost_pred + kMaxPos, 0.f);
        for (int il = 0; il < c.layers; il++) {
            stbl_rms_norm(m->moe_xq, m->t0, m->L[il].ds->norm[1], n, c.dim, c.eps, m->st);
            router_gemv(m->L[il], m->router2, m->moe_xq, E, c.dim, n, m->st);
            stbl_sqrt_softplus(m->router2, n * E, m->st);
            const std::vector<float> s = to_host(m, m->router2, n * E);
            for (int j = 0; j < n; j++) {
                const float *r = s.data() + (size_t)j * E;
                if (m->dsguess > 0) m->dsg_pred[il].push_back(top_k(r, m->L[il].bias_h, E, std::min(m->dsguess, E)));
                if (!m->costlog) continue;
                double mx = -1e30, sum = 0, exp_cold = 0;
                for (int e = 0; e < E; e++) mx = std::max(mx, 4.0 * (r[e] + m->L[il].bias_h[e]));
                std::vector<double> w(E);
                for (int e = 0; e < E; e++) sum += w[e] = exp(4.0 * (r[e] + m->L[il].bias_h[e]) - mx);
                for (int e = 0; e < E; e++)
                    if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) exp_cold += std::min(1.0, 6 * w[e] / sum);
                m->cost_pred[j] += (float)exp_cold;
            }
        }
        m->cost_ready = m->costlog != nullptr;
        std::fill(m->cost_act, m->cost_act + kMaxPos, 0);
    }
    for (int k = 0; k < n; k++) {  // on the device: the markov bias of the previous token, then argmax
        if (k == 0) stbl_embed(m->ds->ds_emb, m->ds->ds_mk_embd, token, R, 1, m->st);
        else stbl_embed_dev(m->ds->ds_emb, m->ds->ds_mk_embd, m->ds->ds_ids + k - 1, R, m->st);
        CK(cudaMemcpyAsync(m->ds->ds_embs + (size_t)k * R, m->ds->ds_emb, R * 4, cudaMemcpyDeviceToDevice, m->st));
        stbl_gemv_bf16(m->ds->ds_bias, m->ds->ds_mk_head, m->ds->ds_emb, c.vocab, R, 0, 0, m->st);
        stbl_argmax_add(m->ds->ds_ids + k, m->logits + (size_t)k * c.vocab, m->ds->ds_bias, c.vocab, m->ds->ds_pv, m->ds->ds_pi, m->st);
        if (m->draft_alt) {  // the runner-up of row k + bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, m->ds->ds_bias, c.vocab);
            int b1 = 0, b2 = -1;
            for (int v = 1; v < c.vocab; v++) {
                const float x = row[v] + b[v];
                if (x > row[b1] + b[b1]) b2 = b1, b1 = v;
                else if (b2 < 0 || x > row[b2] + b[b2]) b2 = v;
            }
            m->alt[k] = b2;
        }
        if (m->draft_topk) {  // STBL_DRAFT_TOPK: the top candidates of row k with and without the bias, on the host
            const std::vector<float> row = to_host(m, m->logits + (size_t)k * c.vocab, c.vocab), b = to_host(m, m->ds->ds_bias, c.vocab);
            std::vector<float> rb(c.vocab);
            for (int v = 0; v < c.vocab; v++) rb[v] = row[v] + b[v];
            if (k == 0) {
                const int head[2] = {m->pos, token};
                fwrite(head, 4, 2, m->draft_topk);
            }
            for (int t = 0; t < 2; t++) {
                const std::vector<float> &x = t ? row : rb;
                const int K = t ? 64 : 16;
                std::vector<int> ix(c.vocab);
                for (int v = 0; v < c.vocab; v++) ix[v] = v;
                std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int p, int q) { return x[p] > x[q]; });
                std::vector<float> val(K);
                for (int j = 0; j < K; j++) val[j] = x[ix[j]];
                fwrite(ix.data(), 4, K, m->draft_topk);
                fwrite(val.data(), 4, K, m->draft_topk);
            }
        }
    }
    std::vector<int> id(n);
    CK(cudaMemcpyAsync(id.data(), m->ds->ds_ids, n * sizeof(int), cudaMemcpyDeviceToHost, m->st));
    const std::vector<float> emb = to_host(m, m->ds->ds_embs, n * R);  // completes the copy above too
    for (int k = 0; k < n; k++) ids[k] = id[k], conf[k] = confidence(k, emb.data() + (size_t)k * R);
    trace_ev(m, 'e', 0, 0);
    return n;
}
