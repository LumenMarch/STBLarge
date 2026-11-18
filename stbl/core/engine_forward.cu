// split_engine.py: stbl/model.cu lines 4424-4556, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// generic: mixed
// Positions pos .. pos + n - 1 with tokens[0..n): logits_out (if given) gets [n][vocab], next[j] the
// greedy token after position j.
void forward(stbl_model *m, const int *tokens, int n, float *logits_out, int *next) {
    const Cfg &c = m->c;
    if (n < 1 || n > kMaxPos) throw std::runtime_error("bad position count");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= c.vocab) throw std::runtime_error("token out of range");
    if (m->timing == 2) m->tev_n = 0, mark(m, T_HC);
    trace_ev(m, 'F', n, m->pos);
    ds_flush(m);  // the previous forward's kept positions, before mh is overwritten
    m->batch_pos0 = m->pos, m->batch_n = n;
    m->undo.clear(), m->undo_used = 0;
    for (int j = 0; j < n; j++) m->ds->history.push_back((int64_t)m->ds->token_map[tokens[j]]);
    if (!m->ds->eur && !m->ds->eng_layers.empty()) m->ds->eng_read = std::async(std::launch::async, read_engram, m, n);
    else if (m->ds->eur && m->L[0].ds->engram >= 0) read_engram(m, n);
    const size_t H = (size_t)c.hc * c.dim;
    const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) {
        stbl_embed(m->h + j * H, m->embed, m->emb_fd >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
        CK(cudaMemcpyAsync(m->ds->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
    // Early fronts (not with timing, dumps or the host candidate path, which sync the stream; STBL_IDX_BATCH has none):
    // layer il + 1's front half is queued on s2 before layer il's back half, so its launches overlap the host's waits
    // for routing and reads; the flag keeps the GPU order of the plain sequence.
    const bool host_cand = !(m->ds->idx_batch && m->ds->attn_batch) && c.ds->cand_layer >= 0 && m->pos + n > (int64_t)c.ds->cand_blocks * c.ds->cand_block;
    const bool early = m->early_on && !m->timing && !m->dump && !m->dump_attn && !host_cand;
    cudaStream_t main = m->st, front = early ? m->s2 : m->st;
    m->graph_now = m->graphs && !early && !m->timing && !m->dump_attn;
    m->fuse_xq = (m->fuse & 2) && !early && c.dim % 256 == 0;
    if (m->graph_now) CU(cuStreamWriteValue32((CUstream)m->st, m->d_pos, (uint32_t)m->pos, CU_STREAM_WRITE_VALUE_DEFAULT));
    if (early) {
        CK(cudaEventRecord(m->front_ev[1], main));
        CK(cudaStreamWaitEvent(front, m->front_ev[1]));
    }
    if (m->etrace) fprintf(stderr, "early: forward pos %d n %d early %d tick %u\n", m->pos, n, (int)early, m->tick);
    auto run_front = [&](int il) {
        if (m->etrace) fprintf(stderr, "early: front %d\n", il);
        m->st = front;
        if (early && il > 0) CU(cuStreamWaitValue32((CUstream)front, m->flag, m->tick + il, CU_STREAM_WAIT_VALUE_GEQ));
        if (m->L[il].ds->engram >= 0) engram(m, il, n);
        for (int t = 0; m->ds->dspark && t < 3; t++)  // the draft head reads the attention input of its target layers
            if (il == kDsTargets[t])
                for (int j = 0; j < n; j++) stbl_hc_mean(m->ds->mh + ((size_t)j * 3 + t) * c.dim, m->h + j * H, c.hc, c.dim, m->st);
        block_front(m, il, n);
        if (early) CK(cudaEventRecord(m->front_ev[il & 1], front));
        m->st = main;
    };
    run_front(0);
    // STBL_ENGRAM_URING: submitting the reads keeps the host busy for a while (page cache lookups, the misses sent to
    // the drive), so unless layer 0 has Engram it runs once layer 0's front half is queued
    if (m->ds->eur && m->L[0].ds->engram < 0) read_engram(m, n);
    for (int il = 0; il < c.layers; il++) {
        if (early && il + 1 < c.layers) run_front(il + 1);
        if (early) CK(cudaStreamWaitEvent(main, m->front_ev[il & 1]));
        if (m->etrace) fprintf(stderr, "early: back %d\n", il);
        block_back(m, il, n);
        if (early) CU(cuStreamWriteValue32((CUstream)main, m->flag, m->tick + il + 1, CU_STREAM_WRITE_VALUE_DEFAULT));
        else if (il + 1 < c.layers) run_front(il + 1);
        if (m->dump && n == 1) {
            std::vector<float> h = to_host(m, m->h, (int)H);
            fwrite(h.data(), 4, h.size(), m->dump);
        }
    }
    m->tick += c.layers;
    m->graph_now = false;
    m->fuse_xq = false;
    mark(m, T_HEAD);
    if (!(m->fuse & 1) || (m->ds->fuse_skip & 32) || !stbl_hc_pre_norm(m->xn, nullptr, m->t0, m->h, m->ds->pre_mix, m->out_norm, c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->t0, m->h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->xn, m->t0, m->out_norm, n, c.dim, c.eps, m->st);
    }
    const bool screen = m->head_screen == 2 || (m->head_screen == 1 && !logits_out);
    int hs[kMaxPos][4];
    bool full = !screen;
    if (screen) {  // STBL_HEAD_SCREEN
        if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, m->xn, (size_t)c.dim, c.vocab, c.dim, n, m->st);
        else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, m->xn, c.vocab, c.dim, n, kScreenCap, m->hs_scr, m->st);
        CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof(int) * 4 * n, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));  // also completes the stream (one_hot)
        for (int j = 0; j < n; j++) {
            m->hs_counts.push_back(hs[j][1]);
            if (hs[j][1] < 1 || hs[j][1] > kScreenCap) full = true;
        }
        if (full) m->hs_fallback++;
        if (m->head_screen == 2) full = true;
        if (m->hd_main) {  // STBL_HEAD_DUMP: {pos, n, (row, count) [kMaxPos]}, xn [n][dim]
            int hdr[2 + 2 * kMaxPos] = {m->pos, n};
            for (int j = 0; j < n; j++) hdr[2 + 2 * j] = hs[j][0], hdr[3 + 2 * j] = hs[j][1];
            const std::vector<float> x = to_host(m, m->xn, n * c.dim);
            fwrite(hdr, 4, 2 + 2 * kMaxPos, m->hd_main);
            fwrite(x.data(), 4, x.size(), m->hd_main);
            fflush(m->hd_main);
        }
    }
    std::vector<float> lg;
    if (full) {
        stbl_gemv_bf16_n(m->logits, m->head, m->xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, n, m->st);
        lg = to_host(m, m->logits, n * c.vocab);  // also completes the stream (one_hot)
    }
    mark(m, T_HC);
    if (m->timing == 2) {
        CK(cudaEventSynchronize(m->tev[m->tev_n - 1]));
        for (size_t i = 0; i + 1 < m->tev_n; i++) {
            float ms;
            CK(cudaEventElapsedTime(&ms, m->tev[i], m->tev[i + 1]));
            m->tsum[m->tev_cat[i]] += ms / 1000;
        }
        m->tev_n = 0;
    }
    if (m->cost_ready && n > 1) {
        for (int j = 0; j < n; j++) fprintf(m->costlog, "%d %d %.3f %d\n", j, n, m->cost_pred[j], m->cost_act[j]);
        m->cost_ready = false;
    }
    m->pos += n;
    if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
    m->top1_n = screen && m->head_screen == 1 ? n : -1;
    for (int j = 0; j < n; j++) {
        if (!full) {
            next[j] = hs[j][0];
            memcpy(&m->top1[j], &hs[j][2], 4);
            continue;
        }
        const float *row = lg.data() + (size_t)j * c.vocab;
        next[j] = (int)(std::max_element(row, row + c.vocab) - row);
        if (!screen) continue;
        if (m->head_screen == 1) m->top1[j] = row[next[j]];
        else if (hs[j][1] >= 1 && hs[j][1] <= kScreenCap && (hs[j][0] != next[j] || memcmp(&row[next[j]], &hs[j][2], 4))) m->hs_bad++;
    }
}
