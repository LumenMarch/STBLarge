// split_engine.py: stbl/model.cu lines 2014-2043, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- several positions --------------------------------------------------------------------------
// A forward of n <= kMaxPos consecutive positions (pos .. pos + n - 1) runs layer by layer: the weight
// products of a layer take all positions at once (each column computed as a one-position call would),
// the rest runs position by position in order. So the n positions give bit for bit the results of n
// one-position forwards. With n > 1 every overwrite of a position's window KV slot or compressor state
// slot is logged first, so that stbl_rollback can drop the later positions of the batch.

void undo_save(stbl_model *m, float *dst, size_t n, int j) {
    if (m->batch_n <= 1) return;
    if (m->undo_used + n > m->undo_cap) throw std::runtime_error("undo log full");
    float *saved = m->undo_mem + m->undo_used;
    CK(cudaMemcpyAsync(saved, dst, n * 4, cudaMemcpyDeviceToDevice, m->st));
    m->undo.push_back({dst, saved, n, j});
    m->undo_used += n;
}

// y[n][rows] = W x[n][k]; FP8 weights quantize the inputs to FP8 per 32 first (into m->xq).
void gemv_n(stbl_model *m, const Linear &l, float *y, const float *x, int n, bool round_out, bool xq_ready = false) {
    if (l.type == DT_F8_E4M3) {
        if (!xq_ready) {
            stbl_act_quant_fp8_to(m->xq, x, n * l.k, m->st);
        }
        stbl_gemv_fp8_n(y, l.w, l.s, m->xq, l.rows, l.k, round_out, n, m->st);
    } else if (l.type == DT_BF16) {
        stbl_gemv_bf16_n(y, l.w, x, (size_t)l.k, l.rows, l.k, round_out, 0, n, m->st);
    } else {
        stbl_gemv_f32_n(y, (const float *)l.w, x, l.rows, l.k, round_out, n, m->st);
    }
}
