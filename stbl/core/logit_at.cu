// stbl_logit_at (stbl.h): chosen tokens' logits at the last screened forward's positions, each the value the full output head
// would have given it (bit for bit), without the full head. Not a compile unit: stbl/model.cu includes it last, inside extern "C".
// Nothing else calls it: a forward and its results are the same whether it is called or not.

namespace {
constexpr int kLogitAtCap = 2;  // tokens per position (serve: the draft and the leaf)

float bf16_round_host(float v) {  // __float2bfloat16_rn then back (round to nearest even), as ops/common.cuh bf16r
    uint32_t b;
    memcpy(&b, &v, 4);
    if ((b & 0x7f800000u) != 0x7f800000u) b += 0x7fffu + ((b >> 16) & 1u);
    b &= 0xffff0000u;
    memcpy(&v, &b, 4);
    return v;
}
}  // namespace

// count (row, token) pairs, rows < the last forward's positions, at most kLogitAtCap tokens a row: out[i] = token tokens[i]'s logit
// at row rows[i], computed with stbl_head_screen_fin's rows (k_screen_rows, bit for bit the full head's value; rounded to BF16
// when the head is the BF16 one, ops/head_bf16.cu, as the full head then rounds; a head of order 1 there: its own rows, stbl_hb_rows;
// a head read from the drive, STBL_HEAD_ROWS: its rows from there, stbl_hr_fin, as core/sample.cu takes them).
// Needs the last forward screened (stbl_top1 >= 0)
// and nothing run since. Returns 0, or -1 (stbl_error).
int stbl_logit_at(stbl_model *m, int count, const int *rows, const int *tokens, float *out) {
    try {
        const Cfg &c = m->c;
        const int n = m->top1_n;
        if (n < 1 || !m->hs_scr) throw std::runtime_error("stbl_logit_at: the last forward was not screened (STBL_HEAD_SCREEN=1, no logits)");
        if (count < 1 || count > n * kLogitAtCap) throw std::runtime_error("stbl_logit_at: " + std::to_string(count) + " tokens");
        int cand[kMaxPos * kLogitAtCap] = {}, cnt[kMaxPos] = {}, slot[kMaxPos * kLogitAtCap];
        for (int i = 0; i < count; i++) {
            const int r = rows[i], t = tokens[i];
            if (r < 0 || r >= n || t < 0 || t >= c.vocab || cnt[r] == kLogitAtCap)
                throw std::runtime_error("stbl_logit_at: pair " + std::to_string(i) + " (row " + std::to_string(r) + ", token " + std::to_string(t) + ")");
            slot[i] = r * kLogitAtCap + cnt[r]++;
            cand[slot[i]] = t;
        }
        int *cand_d = (int *)m->hs_scr, *cnt_d = cand_d + kMaxPos * kLogitAtCap;  // the screen's scratch: free after the forward
        float *val_d = (float *)(cnt_d + kMaxPos);
        CK(cudaMemcpyAsync(cand_d, cand, sizeof(cand), cudaMemcpyHostToDevice, m->st));
        CK(cudaMemcpyAsync(cnt_d, cnt, sizeof(cnt), cudaMemcpyHostToDevice, m->st));
        const bool hb1 = stbl_hb_rows(val_d, m->head, m->xn, c.dim, cand_d, cnt_d, n, kLogitAtCap, m->st);  // a head of order 1: its logits
        if (!hb1 && !stbl_hr_fin(m->hs_dev, val_d, m->head, m->xn, cnt_d, cand_d, n, kLogitAtCap, m->st))  // STBL_HEAD_ROWS: rows from the drive
            stbl_head_screen_fin(m->hs_dev, val_d, m->head, m->xn, c.dim, cand_d, cand_d, cnt_d, n, kLogitAtCap, m->st);
        float val[kMaxPos * kLogitAtCap];
        CK(cudaMemcpyAsync(val, val_d, sizeof(float) * n * kLogitAtCap, cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        const bool hb = stbl_hb_owns(m->head);
        for (int i = 0; i < count; i++) out[i] = hb && !hb1 ? bf16_round_host(val[slot[i]]) : val[slot[i]];
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}
