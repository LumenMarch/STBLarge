// stbl_sample_gpu / stbl_sample_logits (stbl.h): the last verify forward's buffers handed to core/sample.cu (a compile unit of its
// own). Not a compile unit: stbl/model.cu includes it last, inside extern "C". Nothing in the engine calls them: a forward and its
// results are the same whether they are called or not.

// The last verify forward of n positions as core/sample.cu takes it; false when the call is not right after one. A head whose rows
// are on the drive (STBL_HEAD_ROWS) goes as it is: core/sample.cu reads the candidates' rows through core/head_rows.cpp, and a full
// head streams them (the hook of stbl_gemv_bf16_n).
static bool sample_args(stbl_model *m, int n, StblSgpu *q) {
    const Cfg &c = m->c;
    if (n < 1 || n > kMaxPos || m->batch_n != n || m->batch_pos0 + n != m->pos) return false;
    q->model = m, q->fwd = m->hs_fwd, q->logits = m->logits, q->cb = m->hs_c, q->head = m->head, q->x = m->xn;
    q->V = c.vocab, q->dim = c.dim, q->n = n, q->maxpos = kMaxPos, q->cap = kScreenCap, q->hb = stbl_hb_owns(m->head) != 0;
    q->st = m->st;
    // a screened forward left the screen's scores in m->logits, unless it fell back to the full head (a count outside 1..cap) or
    // stbl_sample_logits ran since; any other forward left the full logits
    q->full = 1;
    if (m->top1_n == n && m->hs_c && m->hs_counts.size() >= (size_t)n) {
        q->full = stbl_sgpu_marked(q);
        for (size_t j = m->hs_counts.size() - n; j < m->hs_counts.size(); j++)
            if (m->hs_counts[j] < 1 || m->hs_counts[j] > kScreenCap) q->full = 1;
    }
    return true;
}

// After a stbl_step_n of n positions, before anything else runs: each row's candidates for serve.py's Sampler (core/sample.cu)
// at T, top_k (0: none) and key (seed, choice), row j's noise at position pos[j]. cnt[j] entries at tok / y / u [j * cap ...]
// (cap: what n = 0 returns); info [4] (core/sample.h). n = 0: cap when the model can (it has an output head), else -2. Returns 0,
// -1 on error (stbl_error), -2 when it cannot.
int stbl_sample_gpu(stbl_model *m, int n, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt, int *tok,
                    float *y, double *u, int *info) {
    try {
        if (!m->head || !m->c.vocab || stbl_hb_order(m->head)) return -2;  // a head of order 1: core/sample.cu's rows are not its own
        if (n == 0) return kScreenCap;
        StblSgpu q{};
        if (!sample_args(m, n, &q)) throw std::runtime_error("stbl_sample_gpu: not right after a verify forward of n positions");
        q.pos = pos, q.seed = seed, q.choice = choice, q.T = T, q.topk = top_k;
        return stbl_sgpu_run(&q, cnt, tok, y, u, info);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

// After a stbl_step_n of n positions, before anything else runs: the full output head of its n positions on the device (as the
// forward computes it for a logits buffer), and into out [n][vocab] when out != NULL. Returns 0, -1 on error, -2 when it cannot.
int stbl_sample_logits(stbl_model *m, int n, float *out) {
    try {
        StblSgpu q{};
        if (!m->head) return -2;
        if (!sample_args(m, n, &q)) throw std::runtime_error("stbl_sample_logits: not right after a verify forward of n positions");
        stbl_sgpu_full_head(&q);
        if (out) CK(cudaMemcpyAsync(out, m->logits, sizeof(float) * n * m->c.vocab, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}
