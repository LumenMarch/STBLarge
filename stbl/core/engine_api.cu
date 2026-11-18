// split_engine.py: stbl/model.cu lines 5196-5551, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside extern "C".

stbl_model *stbl_open(const char *path, int ctx, int expert_slots, char *err, int errlen) {
    stbl_model *m = new stbl_model();
    try {
        load(m, path, ctx, expert_slots);
        return m;
    } catch (const std::exception &e) {
        if (err && errlen > 0) snprintf(err, errlen, "%s", e.what());
        delete m;
        return nullptr;
    }
}

int stbl_step(stbl_model *m, int token, float *logits) {
    try {
        int next;
        forward(m, &token, 1, logits, &next);
        return next;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_step_n(stbl_model *m, const int *tokens, int n, float *logits, int *next) {
    try {
        forward(m, tokens, n, logits, next);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    try {
        ev_long_set(m, false);
        const int r = prefill(m, tokens, n, logits);
        m->ev_long_from = m->pos;
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_rollback(stbl_model *m, int keep) {
    try {
        if (m->round_open) {  // a stbl_draft_auto round ends here: its tokens and seconds (draft + verify) for the rate
            m->round_open = false, m->conf_rounds++;
            m->rt_tok = 0.97 * m->rt_tok + keep;
            m->rt_sec = 0.97 * m->rt_sec + std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count();
            if (m->conf_log)
                fprintf(m->conf_log, "K %d %.6f\n", keep, std::chrono::duration<double>(std::chrono::steady_clock::now() - m->round_t0).count());
        }
        m->ext_next = m->ext_nv >= kDsBlock && keep > m->ext_nv;  // the round's 5 or more drafts all kept
        m->ext_nv = 0;
        rollback(m, keep);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

void stbl_reset(stbl_model *m) {
    ev_long_set(m, false);
    m->ev_off += m->pos;  // the eviction clock carries on
    m->pos = 0;
    m->ev_long_from = 0;
    m->ds->history.clear();
    m->batch_n = 0;
    m->ds->ds_pos = 0;
    m->round_open = false;
    m->ext_next = false, m->ext_nv = 0;
}

void stbl_draft_alt(const stbl_model *m, int *alt) {
    std::copy(m->alt, m->alt + kDsBlock, alt);
}

// generic: mixed
int stbl_draft(stbl_model *m, int token, int *ids, float *conf) {
    try {
        using clk = std::chrono::steady_clock;
        auto t = clk::now();
        auto lap = [&] {
            const auto t1 = clk::now();
            const float d = (float)std::chrono::duration<double>(t1 - t).count();
            t = t1;
            return d;
        };
        const int r = ds_draft(m, token, ids, conf);
        if (m->draft_ext_log && m->pos + 1 + 5 + kDsBlock <= m->ctx) {  // STBL_DRAFT_EXT_LOG: the longer blocks and the relay too
            float sec[4] = {lap()}, c6[6], c7[7], cr[kDsBlock];
            int i6[6], i7[7], ir[kDsBlock];
            ds_draft(m, token, i6, c6, nullptr, 6), sec[1] = lap();
            ds_draft(m, token, i7, c7, nullptr, 7), sec[2] = lap();
            ds_draft(m, ids[kDsBlock - 1], ir, cr, nullptr, kDsBlock, kDsBlock), sec[3] = lap();
            const int head[2] = {m->pos, token};
            fwrite(head, 4, 2, m->draft_ext_log);
            fwrite(ids, 4, kDsBlock, m->draft_ext_log), fwrite(conf, 4, kDsBlock, m->draft_ext_log);
            fwrite(i6, 4, 6, m->draft_ext_log), fwrite(c6, 4, 6, m->draft_ext_log);
            fwrite(i7, 4, 7, m->draft_ext_log), fwrite(c7, 4, 7, m->draft_ext_log);
            fwrite(ir, 4, kDsBlock, m->draft_ext_log), fwrite(cr, 4, kDsBlock, m->draft_ext_log);
            fwrite(sec, 4, 4, m->draft_ext_log);
        }
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_head_screen_mode(const stbl_model *m) { return m->head_screen; }

int stbl_top1(const stbl_model *m, float *out) {
    std::copy(m->top1, m->top1 + std::max(m->top1_n, 0), out);
    return m->top1_n;
}

int stbl_draft_lazy(const stbl_model *m) { return m->ds->dspark && m->draft_lazy; }

int stbl_draft_auto(stbl_model *m, int token, int *ids, float *conf, double a, double s, double draft_s) {
    try {
        const DraftRule rule{a, s, draft_s};
        int n = m->draft_ext && m->ext_next && m->pos + kDsExt <= m->ctx ? kDsExt : kDsBlock;
        if (m->conf_rounds < m->conf_force_blk.size() && m->conf_force_blk[m->conf_rounds] > 0 && m->pos + kDsExt <= m->ctx)
            n = m->conf_force_blk[m->conf_rounds];
        return ds_draft(m, token, ids, conf, &rule, n);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// generic: deepseek
int stbl_block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in,
                    float *h_out, float *pre_out, int stage) {
    try {
        const Cfg &c = m->c;
        const size_t n = (size_t)c.hc * c.dim;
        m->pos = pos;
        m->batch_n = 1;
        if (pos == 0) m->ds->history.clear();
        if ((int)m->ds->history.size() == pos) m->ds->history.push_back((int64_t)m->ds->token_map[token]);
        if ((int)m->ds->history.size() != pos + 1) throw std::runtime_error("positions must be fed in order");
        // copies go on m->st: a plain cudaMemcpy runs on the legacy stream, which the non-blocking
        // m->st does not wait for, and may return before a pageable source reaches the device
        if (stage >= 3) {
            CK(cudaMemcpyAsync(m->xn, h_in, (size_t)c.dim * 4, cudaMemcpyHostToDevice, m->st));
            if (stage == 3)
                for (int part = 0; part < 3; part++) attention(m, il, m->xn, m->sub, 1, part);
            else moe_front(m, il, m->xn, 1), moe(m, il, m->xn, m->sub, 1);
            CK(cudaStreamSynchronize(m->st));
            CK(cudaMemcpy(h_out, m->sub, (size_t)c.dim * 4, cudaMemcpyDeviceToHost));
            return 0;
        }
        CK(cudaMemcpyAsync(m->h, h_in, n * 4, cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(m->ds->pre_mix, pre_in, (size_t)c.hc * 4, cudaMemcpyHostToDevice, m->st));
        if (m->L[il].ds->engram >= 0 && stage != 2) {
            read_engram(m, 1);
            engram(m, il, 1);
        }
        if (stage != 1) block_front(m, il, 1), block_back(m, il, 1);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(h_out, m->h, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pre_out, m->ds->pre_mix, (size_t)c.hc * 4, cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_last_route(const stbl_model *m, int *ids) {
    std::copy(m->last_route.begin(), m->last_route.end(), ids);
    return (int)m->last_route.size();
}

int stbl_timing(const stbl_model *m, double *sec, int n) {
    for (int i = 0; i < n && i < T_N; i++) sec[i] = m->tsum[i];
    return T_N;
}

int stbl_vocab(const stbl_model *m) { return m->c.vocab; }
const char *stbl_error(const stbl_model *m) { return m->err.c_str(); }

void stbl_prefetch(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->pf[i];
}

void stbl_lookahead(const stbl_model *m, uint64_t *out) {
    for (int i = 0; i < 4; i++) out[i] = m->la[i];
}

void stbl_dsguess(const stbl_model *m, uint64_t *out) {
    std::copy(m->dsg.begin(), m->dsg.end(), out);
}

void stbl_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->ec.hits;
    *misses = m->ec.misses;
}

void stbl_draft_stats(const stbl_model *m, uint64_t *hits, uint64_t *misses) {
    *hits = m->ds->ds_hits;
    *misses = m->ds->ds_misses;
}

// generic: mixed
void stbl_close(stbl_model *m) {
    if (m && m->head_screen && !m->hs_counts.empty()) {
        std::vector<int> v = m->hs_counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        std::string h;
        for (int lo = 0, hi = 2; lo <= kScreenCap; lo = hi + 1, hi = hi * 2) {
            const size_t k = std::upper_bound(v.begin(), v.end(), std::min(hi, kScreenCap)) - std::lower_bound(v.begin(), v.end(), lo);
            if (k) h += " " + std::to_string(lo) + "-" + std::to_string(std::min(hi, kScreenCap)) + ":" + std::to_string(k);
        }
        const size_t over = v.end() - std::upper_bound(v.begin(), v.end(), kScreenCap);
        fprintf(stderr, "stbl: head screen%s: %zu positions, candidates median %d p90 %d p99 %d max %d; histogram%s >%d:%zu; "
                "full-head forwards %llu; mismatches %llu\n", m->head6 ? " (mx6)" : "", v.size(), q(0.5), q(0.9), q(0.99), v.back(), h.c_str(), kScreenCap,
                over, (unsigned long long)m->hs_fallback, (unsigned long long)m->hs_bad);
    }
    if (m && !m->ds->dss_counts.empty()) {  // STBL_DS_SCREEN
        std::vector<int> v = m->ds->dss_counts;
        std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        fprintf(stderr, "stbl: draft screen: %zu drafts, candidates median %d p90 %d p99 %d max %d; full-head fallbacks %llu; "
                "mismatches %llu%s\n", v.size(), q(0.5), q(0.9), q(0.99), v.back(), (unsigned long long)m->ds->dss_full,
                (unsigned long long)m->ds->dss_bad, m->ds->ds_chk ? "" : " (unchecked)");
    }
    if (m && m->dump) fclose(m->dump);
    if (m && m->dump_routes) fclose(m->dump_routes);
    if (m && m->dump_moe) fclose(m->dump_moe);
    if (m && m->dump_attn) fclose(m->dump_attn);
    if (m && m->costlog) fclose(m->costlog);
    if (m && m->draft_topk) fclose(m->draft_topk);
    if (m && m->draft_ext_log) fclose(m->draft_ext_log);
    if (m && m->conf_log) fclose(m->conf_log);
    if (m && m->guess_log) fclose(m->guess_log);
    if (m && m->conf_rounds)
        fprintf(stderr, "stbl: conf auto: draft blocks %.2f ms, first draft (output head + markov) %.2f ms, later markov step "
                "%.2f ms; rate %.2f tok/s over the last rounds; verify fit %.1f + %.1f ms x positions\n", m->dc_b * 1e3, m->dc_hm * 1e3,
                m->dc_m * 1e3, m->rt_tok / m->rt_sec, m->fit_a * 1e3, m->fit_s * 1e3);
    if (m && m->ds->ds_nowait) {  // STBL_DS_NOWAIT
        auto f = [&](int k) {
            return std::to_string(m->ds->ds_nw[0][k]) + "/" + std::to_string(m->ds->ds_nw[1][k]) + "/" + std::to_string(m->ds->ds_nw[2][k]);
        };
        fprintf(stderr, "stbl: draft no-wait (mask %d, K %d): %llu drafts; per block 1/2/3: left out %s, over K waited %s, background "
                "reads %s, misses read at once %s, waited in flight %s\n", m->ds->ds_nowait, m->ds->ds_nowait_k,
                (unsigned long long)m->ds->ds_nw_drafts, f(0).c_str(), f(1).c_str(), f(2).c_str(), f(3).c_str(), f(4).c_str());
    }
    if (m && m->spec_pf && m->spec_wait > 0) fprintf(stderr, "stbl: spec wait threshold %.2f ms\n", m->spec_wait);
    if (m && m->spec_pf)
        fprintf(stderr, "stbl: spec prefetch: guesses on time %llu, late %llu, reads issued %llu; at their layer: routed and "
                "landed %llu, routed not landed %llu, unrouted read %llu, unrouted cancelled %llu; stale cancelled %llu\n",
                (unsigned long long)m->sp_pf[0], (unsigned long long)m->sp_pf[1], (unsigned long long)m->sp_pf[2],
                (unsigned long long)m->sp_use[0], (unsigned long long)m->sp_use[1], (unsigned long long)m->sp_use[2],
                (unsigned long long)m->sp_use[3], (unsigned long long)m->sp_use[4]);
    if (m && m->wave)
        fprintf(stderr, "stbl: wave: launches %llu, experts computed %llu, pairs computed %llu, used %llu, row differed %llu, "
                "weight differed %llu, experts skipped %llu, position 0 blocked %llu\n",
                (unsigned long long)m->wave_st[0], (unsigned long long)m->wave_st[7], (unsigned long long)m->wave_st[1],
                (unsigned long long)m->wave_st[2], (unsigned long long)m->wave_st[3], (unsigned long long)m->wave_st[5],
                (unsigned long long)m->wave_st[6], (unsigned long long)m->wave_st[4]);
    if (m && m->spec_pf && m->spec_stats) {
        static const char *const gn[5] = {"last layer", "nothing to read", "under STBL_SPEC_MIN", "under STBL_SPEC_WAIT", "guessed"};
        for (int k = 0; k < 2; k++)
            for (int g = 0; g < 5; g++)
                fprintf(stderr, "stbl: spec gate: %s, %s: layers %llu, stalled %llu, wait %.1f ms\n", k ? "several positions" : "one position",
                        gn[g], (unsigned long long)m->sp_gate[k][g], (unsigned long long)m->sp_gstall[k][g], m->sp_gms[k][g]);
        fprintf(stderr, "stbl: spec guess: GPU %.3f ms each over %llu; on time: queued to issued %.3f ms each; late dropped %llu\n",
                m->sp_gpu_ms / std::max<uint64_t>(m->sp_gpu_n, 1), (unsigned long long)m->sp_gpu_n,
                m->sp_host_ms / std::max<uint64_t>(m->sp_pf[0], 1), (unsigned long long)m->sp_drop);
    }
    if (m && m->spec) {
        fprintf(stderr, "stbl: spec guesses %llu, GPU %.3f ms each\n", (unsigned long long)m->sp_runs,
                m->sp_ms / std::max<uint64_t>(m->sp_runs, 1));
        if (m->spec == 2)
            fprintf(stderr, "stbl: spec check %llu / %llu layers identical\n", (unsigned long long)m->sp_check[1],
                    (unsigned long long)m->sp_check[0]);
        if (m->spec_log) fclose(m->spec_log);
    }
    if (m && m->ev_long > 0) fprintf(stderr, "stbl: evict long: switched on %llu times\n", (unsigned long long)m->ev_long_switches);
    if (m && m->dslot)
        fprintf(stderr, "stbl: direct slot: %llu eviction candidates skipped as still read; cache check %llu pieces, %llu differ\n",
                (unsigned long long)m->ds_skip, (unsigned long long)m->cc_n.load(), (unsigned long long)m->cc_bad.load());
    if (m && m->ev_scans)
        fprintf(stderr, "stbl: evict scans %llu, %.1f ms in all (%.2f us each), %.0f slots looked at each\n",
                (unsigned long long)m->ev_scans, m->ev_scan_ms, 1e3 * m->ev_scan_ms / m->ev_scans, (double)m->ev_seen / m->ev_scans);
    if (m && m->pf_adapt) {
        fprintf(stderr, "stbl: pf value: beta %.4f ms per demand piece, gamma %.4f ms per white piece in flight at routing, bandwidth %.4f ms "
                "per white piece, over %llu read waits\n", m->pa_beta, m->pa_gamma, m->pa_bw, (unsigned long long)m->pa_waits);
        for (int f = 0; f < 4; f++) fprintf(stderr, "stbl: pf fit %d: beta %.4f gamma %.4f\n", f, m->pa_fb[f][0], m->pa_fb[f][1]);
        static const char *src[3] = {"router", "stall", "router+2"}, *band[6] = {"0", "1", "2", "3", "4-5", "6+"};
        for (int k = 0; k < stbl_model::kPaB; k++) {
            const uint64_t *c = m->pa_cnt[k];
            if (!c[0] && !c[9]) continue;
            fprintf(stderr, "stbl: pf bucket %s rank %s %s: issued %llu, on time %llu, late %llu, taken %llu, unrouted read %llu, useful pieces %llu, "
                    "white pieces %llu, white in flight at routing %llu, polluting misses %llu, held back %llu, useful in flight %llu; value now %.4f ms per guess%s\n",
                    src[k / 12], band[k / 2 % 6], k % 2 ? "several" : "one", (unsigned long long)c[0], (unsigned long long)c[1],
                    (unsigned long long)c[2], (unsigned long long)c[3], (unsigned long long)c[4], (unsigned long long)c[5],
                    (unsigned long long)c[6], (unsigned long long)c[7], (unsigned long long)c[8], (unsigned long long)c[9],
                    (unsigned long long)m->pa_fly[k], pa_value(m, k), m->pa_off[k] ? " (off)" : "");
        }
    }
    if (m && (m->pf_abandon || m->pf_refine))
        fprintf(stderr, "stbl: prefetch abandoned %llu, dropped by the next guess %llu, promoted from background %llu\n",
                (unsigned long long)m->pf_abandoned, (unsigned long long)m->pf_refined, (unsigned long long)m->pf_promoted);
    if (m && m->nur_n)
        fprintf(stderr, "stbl: nursery: demand reads %llu, prefetch reads %llu, hits %llu, promoted %llu (%llu at prefills), dropped "
                "unused %llu, dropped below %d uses %llu, reads to the cache (no free slot) %llu\n", (unsigned long long)m->nur_stat[0],
                (unsigned long long)m->nur_stat[1], (unsigned long long)m->nur_stat[2], (unsigned long long)m->nur_stat[3],
                (unsigned long long)m->nur_stat[7], (unsigned long long)m->nur_stat[4], m->nur_promote,
                (unsigned long long)m->nur_stat[5], (unsigned long long)m->nur_stat[6]);
    if (m && m->pf_defer)
        fprintf(stderr, "stbl: prefetch staging: staged pieces %llu, dropped unused %llu, copied while the GPU waited %llu\n",
                (unsigned long long)m->pf_staged, (unsigned long long)m->pf_unused, (unsigned long long)m->pf_idle_copied);
    if (m && (m->pf_prob > 0 || m->pf2_prob > 0))
        for (int src = 0; src < 2; src++) {
            fprintf(stderr, "stbl: prefetch hit rate %s (rank: 1 / 2 / 3 / 4+ positions):", src ? "after next" : "next layer");
            for (int r = 0; r < 8; r++) {
                fprintf(stderr, " r%d", r);
                for (int b = 0; b < 4; b++) fprintf(stderr, "%s%.0f%%", b ? "/" : " ", 100.0 * hit_rate(m, src, r, b + 1));
            }
            fprintf(stderr, "\n");
        }
    if (m && m->trace) {
        if (FILE *f = fopen(m->trace_path.c_str(), "w")) {
            std::lock_guard<std::mutex> lk(m->tr_mu);
            for (const auto &ev : m->tr) fprintf(f, "%.3f %c %d %d\n", ev.t, ev.k, ev.layer, ev.e);
            fclose(f);
        }
    }
    if (m) {
        {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            m->pf_stop = true;
        }
        m->pf_cv.notify_all();
        for (auto &t : m->pf_threads) t.join();
        if (m->ur) {
            {
                std::lock_guard<std::mutex> lk(m->ur->mu);
                m->ur->stop = true;
            }
            m->ur->cv.notify_all();
            m->ur->th.join();
            close(m->ur->fd);
        }
        if (m->ds->eur) close(m->ds->eur->fd);
    }
    if (m && m->direct)
        for (int d : m->rfd) close(d);
    delete m;  // device memory is released with the process
}
