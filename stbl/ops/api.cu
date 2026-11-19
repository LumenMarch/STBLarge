// split_engine.py: stbl/kernels.cu lines 2790-3305, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside extern "C".

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, x, x, n / 32);
}
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, dst, src, n / 32);
}
void stbl_act_quant_fp4(float *x, int n, int block, int e4m3_scale, cudaStream_t st) {
    launch(k_act_quant_fp4, GRID(n, 256), 256, 0, st, x, n, block, e4m3_scale);
}
void stbl_round_bf16(float *x, int n, cudaStream_t st) { launch(k_round_bf16, GRID(n, 256), 256, 0, st, x, n); }
void stbl_gemv_fp8(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out,
                   cudaStream_t st) {
    launch(k_gemv_fp8, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, rows, k, round_out);
}
void stbl_gemv_fp8_n(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out, int n,
                     cudaStream_t st) {
    if (n == 1) return stbl_gemv_fp8(y, w, scale, x, rows, k, round_out, st);
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    if (!kernels_old(2)) {
        switch (n) {
#define FP8C(c) case c: launch(k_gemv_fp8_cv<c>, GRID(rows, 16), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
            FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
        }
        return;
    }
    switch (n) {
#define FP8N(c) case c: launch(k_gemv_fp8_n<c>, GRID(rows, 8), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
        FP8N(2) FP8N(3) FP8N(4) FP8N(5) FP8N(6) FP8N(7) FP8N(8)
#undef FP8N
    }
}
void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows,
                      int n, cudaStream_t st) {
    if (n == 1) return stbl_gemv_bf16(y, w, x, rows, k, round_out, group_rows, st);
    if (wv_ok(w, nullptr, x, xs, rows, k, n))
        return gemv_wv(y, (const __nv_bfloat16 *)w, nullptr, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_wide_n<__nv_bfloat16>, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, xs, rows, k, round_out, group_rows, n);
}
int stbl_gemv_multi(int fp8, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                    const int *round_out, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || n < 1 || n > kCols) return 0;
    const bool wv = !fp8 && n > 1;
    const int threads = wv ? (rows[0] >= 4096 ? 256 : 64) : 256;
    const int per = wv ? threads / 8 : fp8 && n > 1 ? 16 : 8;  // rows per block, as in the single-matrix launch
    if (fp8 && n > 1 && kernels_old(2)) return 0;
    GemvM g = {};
    g.b0[0] = 0;
    for (int i = 0; i < nm; i++) {
        if (wv && (!wv_ok(w[i], nullptr, x, xs, rows[i], k, n) || (rows[i] >= 4096 ? 256 : 64) != threads)) return 0;
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = fp8 ? (const uint8_t *)s[i] : nullptr;
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    if (fp8 && n == 1) {
        launch(k_gemv_fp8_m, nb, 256, 0, st, g, x, k);
    } else if (fp8) {
        switch (n) {
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m<c>, nb, 256, 0, st, g, x, k); break;
            FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
        }
    } else if (n == 1) {
        launch(k_gemv_bf16_m, nb, 256, 0, st, g, x, k);
    } else {
        const int smem = wv_smem<__nv_bfloat16>(threads);
        switch (n) {
#define WVM(c) case c: launch(k_gemv_wv_m<c, __nv_bfloat16>, nb, threads, smem, st, g, x, xs, k); break;
            WVM(2) WVM(3) WVM(4) WVM(5) WVM(6) WVM(7) WVM(8)
#undef WVM
        }
    }
    return 1;
}
// STBL_HC_RIDE
int stbl_hc_ride_ok(int hc, int dim, const float *x, const float *fn, int n) {
    return !kernels_old() && hc == 4 && dim == 20 * 256 && n >= 1 && n <= 8 && !(((uintptr_t)x | (uintptr_t)fn) & 15);
}
static bool ride_ok(const StblHcRide *r, int n) {
    return stbl_hc_ride_ok(r->hc, r->dim, r->x, r->fn, n) && (n == 1 || !kernels_old(2));
}
int stbl_gemv_fp8_n_hc(const StblHcRide *r, float *y, const void *w, const void *scale, const float *x, int rows, int k,
                       int round_out, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25 + GRID(rows, 8), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
#define FP8C(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c + GRID(rows, 16), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
        FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
    }
    return 1;
}
int stbl_gemv_multi_hc(const StblHcRide *r, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                       const int *round_out, const float *x, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || !ride_ok(r, n)) return 0;
    const int per = n > 1 ? 16 : 8;  // rows per block, as in stbl_gemv_multi
    GemvM g = {};
    for (int i = 0; i < nm; i++) {
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = (const uint8_t *)s[i];
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    switch (n) {
        case 1: launch(k_gemv_fp8_m_hc, 25 + nb, 256, 0, st, *r, g, x, k); break;
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m_hc<c>, 24 + c + nb, 256, 0, st, *r, g, x, k); break;
        FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
    }
    return 1;
}
int stbl_hc_ride_alone(const StblHcRide *r, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
#define HA(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
        HA(2) HA(3) HA(4) HA(5) HA(6) HA(7) HA(8)
#undef HA
    }
    return 1;
}
void stbl_gemv_f32_n(float *y, const float *w, const float *x, int rows, int k, int round_out, int n, cudaStream_t st) {
    if (n == 1) return stbl_gemv_f32(y, w, x, rows, k, round_out, st);
    launch(k_gemv_wide_n<float>, GRID(rows, 8), 256, 0, st, y, w, x, (size_t)k, rows, k, round_out, 0, n);
}
void stbl_gemv_mxfp4(float *y, const void *w, const float *x, int rows, int k, cudaStream_t st) {
    stbl_gemv_mxfp4_batch(&y, &w, &x, 1, rows, k, st);
}
void stbl_gemv_mxfp4_batch(float *const *y, const void *const *w, const float *const *x, int n, int rows, int k,
                           cudaStream_t st) {
    MxBatch b;
    for (int j = 0; j < n; j++) b.y[j] = y[j], b.w[j] = (const uint8_t *)w[j], b.x[j] = x[j];
    launch(k_gemv_mxfp4, dim3(GRID(rows, 8), n), 256, 0, st, b, rows, k);
}
void stbl_gemv_mxfp4_cols(const void *const *w, const int *ncol, const float *const *x, float *const *y, int n,
                          int rows, int k, cudaStream_t st) {
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    bool cv = !kernels_old(2) && (size_t)rows * (k / 32) * 17 % 16 == 0;
    for (int j = 0; j < n; j++) cv = cv && !((uintptr_t)w[j] & 15);
    if (cv) {  // the fastest grouping by shape and columns per matrix (bench_kern.py)
        if (k / 32 % 32 ? sum >= 4 * n : sum > 4 * n) return mx_cv<4, 1>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0 && sum <= 2 * n) return mx_cv<1, 2>(b, n, rows, k, widest, st);
        return mx_cv<2, 1>(b, n, rows, k, widest, st);
    }
    const int smem = widest * 32 * 36 * (int)sizeof(float);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_c, cudaFuncAttributeMaxDynamicSharedMemorySize, kCols * 32 * 36 * (int)sizeof(float));
        attr = true;
    }
    launch(k_gemv_mxfp4_c, dim3(GRID(rows, 8), n), 256, smem, st, b, rows, k);
}
void stbl_gemv_mxfp4_cols_split(const void *const *w, const void *const *s, const int *ncol, const float *const *x,
                                float *const *y, int n, int rows, int k, cudaStream_t st) {
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.s[j] = (const uint8_t *)s[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    static const int force = [] {  // STBL_MX_G=41 / 21 / 12 (A/B): always that grouping (G, R); 2 (default): the mx3 table
        const char *e = getenv("STBL_MX_G");  // below; 0: the table after it
        return e && e[0] ? atoi(e) : 2;
    }();
    bool a16 = true;  // codes 16-byte aligned (else the 8-byte loads: experts in STBL_NURSERY slots)
    for (int j = 0; j < n; j++) a16 = a16 && !((uintptr_t)w[j] & 15);
    if (!a16) {
        if (k / 32 % 32 == 0) {
            if (sum <= 2 * n) return mx_cv<1, 2, true, true>(b, n, rows, k, widest, st);
            return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        }
        if (sum > n) return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        return mx_cv<2, 1, true, true>(b, n, rows, k, widest, st);
    }
    if (force == 41) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    if (force == 21) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
    if (force == 12) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
    if (force == 2 && (n > 1 || k / 32 % 32)) {  // STBL_MX_G=2: bench_mxbw disp2 (mx3) for the expert launches (not the draft
                                                 // head's one matrix); 2 groups of 2 rows from 6 columns per matrix
        if (sum >= 6 * n) return mx_cv<2, 2, true>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0) {
            if (sum > 2 * n || (n <= 2 && sum == 2 * n)) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
            return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        }
        if (2 * sum <= 3 * n || (sum <= 2 * n && n <= 4)) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    // the fastest grouping by shape and columns per matrix (mx2 scan, bench_split_g.py): chunks of 32 blocks (gate / up)
    // two rows per lane up to 2 columns per matrix, else 4 groups; otherwise (down) 4 groups once any matrix has 2 columns
    if (k / 32 % 32 == 0) {
        if (sum <= 2 * n) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    if (sum > n) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
}
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows,
                    cudaStream_t st) {
    launch(k_gemv_bf16, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, rows, k, round_out, group_rows);
}
void stbl_scale_bf16(float *x, float a, int n, cudaStream_t st) { launch(k_scale_bf16, GRID(n, 256), 256, 0, st, x, a, n); }
void stbl_engram_rows(float *out, const void *rows, int n_rows, cudaStream_t st) {
    launch(k_engram_rows, GRID(n_rows * 256, 256), 256, 0, st, out, (const uint8_t *)rows, n_rows);
}
void stbl_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                      cudaStream_t st) {
    launch(k_engram_gate, hc, 256, 0, st, h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)));
}
void stbl_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d,
                      cudaStream_t st) {
    launch(k_index_score, GRID(n, 8), 256, 0, st, score, q, k, w, n, heads, d);
}
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st) {
    launch(k_compress_pool, GRID(width, 256), 256, 0, st, out, kv, score, ratio, width);
}
void stbl_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out, cudaStream_t st) {
    launch(k_gemv_f32, GRID(rows, 8), 256, 0, st, y, w, x, rows, k, round_out);
}
void stbl_rms_norm(float *out, const float *x, const float *weight, int rows, int dim, float eps, cudaStream_t st) {
    launch(k_rms_norm, rows, 256, 0, st, out, x, weight, dim, eps);
}
void stbl_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, cudaStream_t st) {
    launch(k_rope, GRID(heads * rope / 2, 256), 256, 0, st, x, cos_sin, heads, width, rope, inverse, 0, nullptr);
}
void stbl_rope_n(float *x, size_t xstride, const float *cos_sin, int n, int heads, int width, int rope, int inverse,
                 cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, cos_sin, heads, width, rope, inverse, xstride, nullptr);
}
void stbl_rope_n_at(float *x, size_t xstride, const float *table, const int *pos0, int n, int heads, int width, int rope,
                    int inverse, cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, table, heads, width, rope, inverse, xstride, pos0);
}
// n_pos <= 8 positions, each [hc][dim] in x, [hc] / [hc][hc] in pre, post, comb (bit for bit as one at a time).
void stbl_hc_mixes_n(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                     const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;  // mix <= 64
    if (!kernels_old() && n % 4 == 0 && !(((uintptr_t)x | (uintptr_t)fn) & 15))
        switch (n_pos) {
#define HCP(c) case c: launch(k_hc_dot_pos<c>, mix + c, 256, 0, st, x, fn, n, mix); break;
            HCP(1) HCP(2) HCP(3) HCP(4) HCP(5) HCP(6) HCP(7) HCP(8)
#undef HCP
        }
    else
        launch(k_hc_dot, dim3(mix + 1, n_pos), 256, 0, st, x, fn, n, mix);
    launch(k_hc_mixes, n_pos, 96, 0, st, pre, post, comb, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
int stbl_lens_pre(float *pre, const float *x, const float *fn, const float *scale, const float *base, int hc, int dim,
                  float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim;
    if (hc > 4 || n_pos < 1 || n_pos > 8 || n % kLensCh) return 0;
    launch(k_lens_dot, dim3(kLensCh, hc + 1), 256, 0, st, x, fn, n, hc, n_pos);
    launch(k_lens_pre, 1, 32, 0, st, pre, scale, base, n, hc, n_pos, norm_eps, hc_eps);
    return 1;
}
void stbl_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                   const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, cudaStream_t st) {
    stbl_hc_mixes_n(pre, post, comb, x, fn, scale, base, hc, dim, iters, norm_eps, hc_eps, 1, st);
}
void stbl_hc_pre_n(float *out, const float *x, const float *pre, int hc, int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_pre, dim3(GRID(dim, 256), n_pos), 256, 0, st, out, x, pre, hc, dim);
}
void stbl_hc_pre(float *out, const float *x, const float *pre, int hc, int dim, cudaStream_t st) {
    stbl_hc_pre_n(out, x, pre, hc, dim, 1, st);
}
void stbl_hc_post_n(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                    int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_post, dim3(GRID(hc * dim, 256), n_pos), 256, 0, st, out, x, res, post, comb, hc, dim);
}
void stbl_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                  int dim, cudaStream_t st) {
    stbl_hc_post_n(out, x, res, post, comb, hc, dim, 1, st);
}
void stbl_sparse_attn(float *out, const float *q, const float *kv1, int n1, const float *kv2, const int *idx,
                      int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    // heads * n_idx <= kAttnMax (64 heads, at most window + index_topk + 8 picks)
    // heads % kScoreHeads == 0, d <= 512
    const AttnList rows{idx, n_idx, n1, d, kv1, kv2};
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnList, kScHB, kScPB>, dim3(heads / kScHB, GRID(n_idx, kScPB)), 256, kScSmem, st, rows, q, 0, scale);
    else
        launch(k_attn_scores<AttnList>, dim3(heads / kScoreHeads, GRID(n_idx, 16)), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, 0, d, scale);
    // heads % kAttnHeads == 0
    if (kernels_old())
        launch(k_attn_out, dim3(heads / kAttnHeads, GRID(d, 256)), 256, (size_t)(2 * kAttnHeads + 1) * n_idx * sizeof(float), st,
            out, kv1, n1, kv2, idx, n_idx, sink, d);
    else  // smem: scores [4][n_idx], then per listed pick 4 bf16(exp), a row pointer and its index
        launch(k_attn_out_list<AttnList>, dim3(heads / kAttnHeads, GRID(d, kAttnDims)), kAttnDims + 32,
                      (size_t)n_idx * (kAttnHeads * 4 + 16 + 8 + 4), st, out, 0, rows, sink, d);
}
void stbl_sparse_attn_n(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                        const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                        int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch rows{win, kv2, kvs, picks, pos_dev, w, pos0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch, kScHB, kScPB>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), n), 256, kScSmem, st,
            rows, q, qd, scale);
    else
        launch(k_attn_scores<AttnBatch>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), n), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale);
    launch(k_attn_out_list<AttnBatch>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), n), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d);
}
void stbl_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int n, int d,
                    cudaStream_t st) {
    launch(k_win_write, dim3(GRID(d, 256), n), 256, 0, st, win, w, kvs, undo, pos_dev, pos0, d);
}
void stbl_sqrt_softplus(float *s, int n, cudaStream_t st) { launch(k_sqrt_softplus, GRID(n, 256), 256, 0, st, s, n); }
void stbl_rows_eq(int *eq, const float *a, const float *b, int rows, int dim, cudaStream_t st) {
    if (rows > 0) k_rows_eq<<<rows, 256, 0, st>>>(eq, a, b, dim);
}
void stbl_rows_copy(float *dst, const float *src, const int *d, const int *s, int n, int dim, cudaStream_t st) {
    if (n <= 0) return;
    RowsMap mp;
    for (int c = 0; c < n; c++) mp.d[c] = d[c], mp.s[c] = s[c];
    k_rows_copy<<<dim3(4, n), 256, 0, st>>>(dst, src, mp, dim);
}
void stbl_sqrt_softplus_to(float *h, const float *s, int n, cudaStream_t st) {
    launch(k_sqrt_softplus_to, GRID(n, 256), 256, 0, st, h, s, n);
}
void stbl_swiglu(float *out, const float *g, const float *u, float weight, float limit, int n, cudaStream_t st) {
    stbl_swiglu_batch(out, g, u, &weight, 1, limit, n, st);
}
void stbl_swiglu_batch(float *out, const float *g, const float *u, const float *weights, int count, float limit, int n,
                       cudaStream_t st) {
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu, dim3(GRID(n, 256), count), 256, 0, st, out, g, u, ws, limit, n);
}
void stbl_gemv_fp8w_n(float *y, const void *w, const void *scale, const float *x, size_t xs, int rows, int k,
                      int round_out, int group_rows, int n, cudaStream_t st) {
    if (wv_ok(w, scale, x, xs, rows, k, n))
        return gemv_wv(y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_fp8w_n, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out,
                                                 group_rows, n);
}
unsigned stbl_f32_to_bf16(void *out, const float *in, size_t n, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_f32_to_bf16, (unsigned)((n + 255) / 256), 256, 0, st, (__nv_bfloat16 *)out, in, n, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
unsigned stbl_fp8_mismatch(const void *q, const void *scale, const void *w, int rows, int k, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_fp8_mismatch, (unsigned)(((size_t)rows * k + 255) / 256), 256, 0, st, (const uint8_t *)q, (const uint8_t *)scale,
                                                                             (const __nv_bfloat16 *)w, rows, k, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
int stbl_mxfp4_pack(void *dst, const void *w, const void *s, size_t blocks, cudaStream_t st) {
    launch(k_mxfp4_pack, (unsigned)GRID(blocks * 17, 256), 256, 0, st, (uint8_t *)dst, (const uint8_t *)w, (const uint8_t *)s,
                                                                 blocks);
    return (int)cudaGetLastError();
}
void stbl_quant_fp8_tiles(void *q, void *scale, const void *w, int rows, int k, cudaStream_t st) {
    launch(k_quant_fp8_tiles, dim3(k / 32, rows / 32), 256, 0, st, (uint8_t *)q, (uint8_t *)scale, (const __nv_bfloat16 *)w, k);
}
void stbl_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim, cudaStream_t st) {
    launch(k_moe_sum, GRID(n * dim, 256), 256, 0, st, out, eo, shared, n, K, dim);
}
void stbl_axpy(float *y, const float *x, float a, int n, cudaStream_t st) {
    launch(k_axpy, GRID(n, 256), 256, 0, st, y, x, a, n);
}
void stbl_hc_mean(float *out, const float *h, int hc, int dim, cudaStream_t st) {
    launch(k_hc_mean, GRID(dim, 256), 256, 0, st, out, h, hc, dim);
}
void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st) {
    launch(k_embed_dev, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim);
}
void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st) {
    launch(k_argmax_add, 256, 256, 0, st, row, bias, n, pv, pi);
    launch(k_argmax_final, 1, 256, 0, st, pv, pi, 256, out);
}
void stbl_argmax2_add(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2,
                      cudaStream_t st) {
    launch(k_argmax2_add, 256, 256, 0, st, row, bias, n, pv, pi, pv2);
    launch(k_argmax2_final, 1, 256, 0, st, pv, pi, pv2, 256, out, vals);
}
void stbl_index_topk(int *picks, const float *s, int n, int k, int offset, cudaStream_t st) {
    launch(k_index_topk, 1, 1024, 0, st, picks, s, n, k, offset);
}
void stbl_attn_idx(int *aidx, int nwin, const int *picks, int npick, cudaStream_t st) {
    launch(k_attn_idx, GRID(nwin + npick, 256), 256, 0, st, aidx, nwin, picks, npick);
}
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st) {
    launch(k_embed, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim, hc);
}

void stbl_head_bound(float *cb, const void *w, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    launch(k_head_bound, GRID(rows, 8), 256, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q, (const uint8_t *)scale, rows, k);
}
static constexpr int kScreenParts = 64;
size_t stbl_head_screen_scratch(int n, int cap) {
    return (size_t)n * (2 * cap * 4 + kScreenParts * 4 + 8) + 256;
}
void stbl_head_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n,
                      int cap, void *scratch, cudaStream_t st) {
    float *part = (float *)scratch;
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    launch(k_norm_ru, n, 256, 0, st, xn, x, k);
    launch(k_screen_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
    launch(k_screen_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    launch(k_screen_rows, dim3(32, n), 256, 0, st, val, (const __nv_bfloat16 *)w, x, k, cand, count, cap);
    launch(k_screen_reduce, n, 256, 0, st, out, val, cand, count, cap);
}

size_t stbl_mx6_bytes(int rows, int k) { return (size_t)rows * k * 3 / 4 + (size_t)rows * k / 32; }
void stbl_quant_mx6(void *q6, const void *w, int rows, int k, cudaStream_t st) {
    launch(k_quant_mx6, (unsigned)GRID((size_t)rows * k / 32, 8), 256, 0, st, (uint8_t *)q6, (const __nv_bfloat16 *)w, rows, k);
}
void stbl_head_bound_mx6(float *cb, const void *w, const void *q6, int rows, int k, cudaStream_t st) {
    launch(k_head_bound_mx6, GRID(rows, 8), 256, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q6, rows, k);
}
int stbl_gemv_mx6_r(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, int r, cudaStream_t st) {
    if (k % 512 || ((uintptr_t)x & 15) || xs % 4 || n < 1 || n > kCols) return 0;
    if (!r) r = 4;  // whole head: 220-231 GB/s at 1-8 columns (2 rows per warp: 173 GB/s at 8)
    if (r == 1) gemv_mx6<1>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    else if (r == 2) gemv_mx6<2>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    else gemv_mx6<4>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    return 1;
}
int stbl_gemv_mx6_n(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, cudaStream_t st) {
    return stbl_gemv_mx6_r(y, q6, x, xs, rows, k, n, 0, st);
}

void stbl_quant_mx4(void *codes, void *s4, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    if (!scale)
        return launch(k_quant_mx4_6, (unsigned)GRID((size_t)rows * (k / 32), 8), 256, 0, st, (uint8_t *)codes, (uint8_t *)s4,
                      (const uint8_t *)q, rows, k);
    launch(k_quant_mx4, (unsigned)GRID((size_t)rows * (k / 32), 8), 256, 0, st, (uint8_t *)codes, (uint8_t *)s4, (const uint8_t *)q,
                                                                         (const uint8_t *)scale, rows, k);
}
void stbl_ds_bound(float *cb, const void *q, const void *scale, const void *codes, const void *s4, int rows, int k,
                   cudaStream_t st) {
    if (!scale)
        return launch(k_ds_bound_6, GRID(rows, 8), 256, 0, st, cb, (const uint8_t *)q, (const uint8_t *)codes, (const uint8_t *)s4,
                      rows, k);
    launch(k_ds_bound, GRID(rows, 8), 256, 0, st, cb, (const uint8_t *)q, (const uint8_t *)scale, (const uint8_t *)codes,
                                              (const uint8_t *)s4, rows, k);
}
void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st) { launch(k_norm_ru, n, 256, 0, st, out, x, k); }
size_t stbl_ds_screen_scratch(int cap) { return (size_t)(2 * kScreenParts + 2 * cap) * 4 + 256; }
void stbl_ds_screen(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *w,
                    const void *scale, const float *x, const float *xnorm, float c, int rows, int k, int cap, void *scratch,
                    cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    launch(k_ds_lo, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, rows);
    launch(k_ds_select, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, cap);
    if (!scale) launch(k_ds_rows_6, 32, 256, 0, st, val, (const uint8_t *)w, rows, x, bias, k, cand, count, cap);
    else launch(k_ds_rows, 32, 256, 0, st, val, (const uint8_t *)w, (const uint8_t *)scale, x, bias, k, cand, count, cap);
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, cap);
}

// ---- fused small kernels (STBL_FUSE); each returns 0 (nothing queued) when the shape is not covered ----
int stbl_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim,
                     float eps, int n, cudaStream_t st) {
#define HPN(P) [&] { launch(k_hc_pre_norm<P, 4>, n, 256, 0, st, out, q, t0, x, pre, weight, hc, dim, eps); }
    if (hc != 4) return 0;
    return per_launch(dim, HPN(2), HPN(5), HPN(20));
#undef HPN
}
// stbl_hc_mixes_n (norm_eps = eps) then stbl_hc_pre_norm(out, q, t0, x, pre_in, weight, ...) in one launch (k_hc_fused)
int stbl_hc_fused(float *pre, float *post, float *comb, float *out, float *q, float *t0, const float *x, const float *fn,
                  const float *scale, const float *base, const float *pre_in, const float *weight, int hc, int dim, int iters,
                  float eps, float hc_eps, int n, cudaStream_t st) {
    if (kernels_old() || hc != 4 || dim != 20 * 256 || n < 1 || n > 8 || (((uintptr_t)x | (uintptr_t)fn) & 15)) return 0;
    switch (n) {
#define HF(c) case c: launch(k_hc_fused<c, 20>, 24 + 2 * c, 256, 0, st, pre, post, comb, scale, base, iters, hc_eps, out, q, t0, pre_in, weight, eps, x, fn, dim); break;
        HF(1) HF(2) HF(3) HF(4) HF(5) HF(6) HF(7) HF(8)
#undef HF
    }
    return 1;
}
int stbl_norm_q(float *out, float *q, const float *x, const float *weight, int rows, int dim, float eps, const float *cs,
                const int *pos0, int rope, cudaStream_t st) {
#define NQ(P) [&] { launch(k_norm_q<P>, rows, 256, 0, st, out, q, x, weight, dim, eps, cs, pos0, rope); }
    return per_launch(dim, NQ(2), NQ(5), NQ(20));
#undef NQ
}
int stbl_rope_quant_n(float *x, size_t xstride, const float *cs, const int *pos0, int n, int heads, int width, int rope,
                      int inverse, int fp4, cudaStream_t st) {
    if (width % 32 || rope % 2 || rope > width) return 0;
    launch(k_rope_quant, dim3(GRID(heads * width, 256), n), 256, 0, st, x, xstride, cs, pos0, heads, width, rope, inverse, fp4);
    return 1;
}
int stbl_swiglu_q_batch(float *out, float *q, const float *g, const float *u, const float *weights, int count, float limit,
                        int n, cudaStream_t st) {
    if (n % 32) return 0;
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu_q, dim3(GRID(n, 256), count), 256, 0, st, out, q, g, u, ws, limit, n);
    return 1;
}
