// split_engine.py: stbl/prefill_host.cuh lines 1-231, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill_host.cuh (included by stbl/kernels.cu) includes it in the original order, inside extern "C".
// ---- layer-wise prefill (prefill_kernels.cuh) ------------------------------------------------------------------------

// STBL_PF_TREE2 (default 1; 0: k_pf_tree): the tree GEMMs of FP8 and checkpoint-layout MXFP4 weights run as k_pf_tree2
// (pfg6: tau-bench first turn 3823 positions 24.7 -> 22.3 s, the same logits); stbl_pf_tree_mode sets it (benchmarks).
static int g_pf_tree2 = [] {
    const char *e = getenv("STBL_PF_TREE2");
    return e && e[0] ? atoi(e) : 1;
}();
void stbl_pf_tree_mode(int tree2) { g_pf_tree2 = tree2; }
// STBL_PF_SCORES2 (default 2; 0: k_attn_scores and k_pf_attn_out as decode has them): 1 the prefill's sparse-attention
// scores as k_pf_scores2, 2 also its output with 2 dims per thread (k_pf_attn_out<.., 2>), the same additions per value;
// stbl_pf_scores_mode sets it (benchmarks).
static int g_pf_scores2 = [] {
    const char *e = getenv("STBL_PF_SCORES2");
    return e && e[0] ? atoi(e) : 2;
}();
void stbl_pf_scores_mode(int v) { g_pf_scores2 = v; }

void stbl_pf_tree(const void *mats, int nmats, int max_cols, int fmt, int tr, int rows, int k, int ldx, int ldy,
                  int round_out, int out_bf16, cudaStream_t st) {
    const PfMat *m = (const PfMat *)mats;
    static const int ku = [] {  // STBL_PF_KU=0: one block per iteration (smaller code; slower in pf8, MXFP4 most)
        const char *e = getenv("STBL_PF_KU");
        return e && e[0] ? atoi(e) : 1;
    }();
    static const int occ = [] {  // STBL_PF_OCC=2: TR = 1 with registers for two blocks per SM (A/B)
        const char *e = getenv("STBL_PF_OCC");
        return e && e[0] ? atoi(e) : 1;
    }();
    const dim3 g(GRID(max_cols, kPfBC), GRID(rows, 64 * tr), nmats);
#define PFT(F, T, U) k_pf_tree<F, T, U><<<g, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16)
    if (g_pf_tree2 && fmt != 1 && occ != 2 && ku) {  // STBL_PF_TREE2: weights staged through shared memory
        static bool attr = false;
        if (!attr) {
#define PFA(F, T) cudaFuncSetAttribute(k_pf_tree2<F, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf_tree2_smem(F, T))
            PFA(0, 1), PFA(0, 2), PFA(2, 1), PFA(2, 2);
#undef PFA
            attr = true;
        }
#define PFT2(F, T) k_pf_tree2<F, T><<<g, 256, pf_tree2_smem(F, T), st>>>(m, rows, k, ldx, ldy, round_out, out_bf16)
        if (fmt == 0) tr == 1 ? PFT2(0, 1) : PFT2(0, 2);
        else tr == 1 ? PFT2(2, 1) : PFT2(2, 2);
#undef PFT2
    } else if (occ == 2) {
        const dim3 g1(GRID(max_cols, kPfBC), GRID(rows, 64), nmats);
        if (fmt == 0) k_pf_tree<0, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
        else if (fmt == 1) k_pf_tree<1, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
        else k_pf_tree<2, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
    } else if (ku) {
        if (fmt == 0) tr == 1 ? PFT(0, 1, true) : PFT(0, 2, true);
        else if (fmt == 1) tr == 1 ? PFT(1, 1, true) : PFT(1, 2, true);
        else tr == 1 ? PFT(2, 1, true) : PFT(2, 2, true);
    } else {
        if (fmt == 0) tr == 1 ? PFT(0, 1, false) : PFT(0, 2, false);
        else if (fmt == 1) tr == 1 ? PFT(1, 1, false) : PFT(1, 2, false);
        else tr == 1 ? PFT(2, 1, false) : PFT(2, 2, false);
    }
#undef PFT
}
int stbl_pf_mat_bytes(void) { return (int)sizeof(PfMat); }
void stbl_pf_strided(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                     int n, int round_out, int group_rows, cudaStream_t st) {
    static const int snc = [] {  // STBL_PF_SNC: columns per warp of the lane-strided GEMM (8 or 16; default 8 for FP8, 16 else)
        const char *e = getenv("STBL_PF_SNC");
        return e && e[0] ? atoi(e) : 0;
    }();
    const int nc = snc == 8 || snc == 16 ? snc : wtype == 2 ? 8 : 16;
    static bool carve = false;  // STBL_PF_TREE2: its large shared memory need not leave these L1-bound kernels a small L1
    if (g_pf_tree2 && !carve) {
#define PFC(W, NC) cudaFuncSetAttribute(k_pf_strided<W, NC>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1)
        PFC(float, 8), PFC(__nv_bfloat16, 8), PFC(uint8_t, 8), PFC(float, 16), PFC(__nv_bfloat16, 16), PFC(uint8_t, 16);
#undef PFC
        carve = true;
    }
#define PFS(W, NC) k_pf_strided<W, NC><<<dim3(GRID(n, NC), GRID(rows, 64)), 256, 0, st>>>(y, (const W *)w, (const uint8_t *)scale, x, ldx, ldy, rows, k, n, round_out, group_rows)
    if (nc == 8) {
        if (wtype == 0) PFS(float, 8);
        else if (wtype == 1) PFS(__nv_bfloat16, 8);
        else PFS(uint8_t, 8);
    } else {
        if (wtype == 0) PFS(float, 16);
        else if (wtype == 1) PFS(__nv_bfloat16, 16);
        else PFS(uint8_t, 16);
    }
#undef PFS
}
void stbl_pf_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                      const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, float *part,
                      cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;
    stbl_pf_strided(part, fn, 0, nullptr, x, n, 65, mix, n, n_pos, 0, 0, st);
    k_pf_hc_sq<<<n_pos, 256, 0, st>>>(part, x, n, mix);
    k_pf_hc_mixes<<<n_pos, 96, 0, st>>>(pre, post, comb, part, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
void stbl_pf_swiglu(float *out, const float *g, const float *u, const float *weights, float limit, int n, int rows,
                    cudaStream_t st) {
    k_pf_swiglu<<<dim3(GRID(n, 256), rows), 256, 0, st>>>(out, g, u, weights, limit, n);
}
void stbl_pf_moe_sum(float *out, const void *eo, const float *shared, int n, int K, int dim, cudaStream_t st) {
    k_pf_moe_sum<<<GRID(n * dim, 256), 256, 0, st>>>(out, (const __nv_bfloat16 *)eo, shared, n, K, dim);
}
void stbl_pf_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, int groups, cudaStream_t st) {
    k_pf_compress_pool<<<dim3(GRID(width, 256), groups), 256, 0, st>>>(out, kv, score, ratio, width);
}
void stbl_pf_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps, int n,
                         cudaStream_t st) {
    k_pf_engram_gate<<<dim3(hc, n), 256, 0, st>>>(h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)));
}
void stbl_pf_index_score(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                         int heads, int nq, cudaStream_t st) {
    if (max_n <= 0) return;
    k_pf_index_score<<<dim3(GRID(max_n, 256), nq), 256, (size_t)heads * 128 * sizeof(float), st>>>(score, lds, q, k, w, n, heads);
}
void stbl_pf_index_score_q(float *score, size_t lds, const float *q, const float *k, const float *w, const int *n, int max_n,
                           int heads, int nq, cudaStream_t st) {
    if (max_n <= 0) return;
    k_pf_index_score_q<<<GRID(max_n, 128), 128, (size_t)heads * 128 * sizeof(float), st>>>(score, lds, q, k, w, n, heads, nq);
}
// STBL_IDX_TOPK_MB (default 1; 0: off): with rows of more than kTopkMbMin scores possible (lds), the top-k of k_pf_index_topk
// (and of stbl_pf_cand's blocks) runs as k_pf_topk_seg (each kTopkSeg-score segment's top k in its own block) and
// k_pf_topk_merge (the top k of those); the same picks. stbl_pf_index_topk_mode sets it (tests, benchmarks).
static int g_idx_topk_mb = [] {
    const char *e = getenv("STBL_IDX_TOPK_MB");
    return e && e[0] ? atoi(e) : 1;
}();
void stbl_pf_index_topk_mode(int v) { g_idx_topk_mb = v; }
static void pf_topk(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset,
                    cudaStream_t st) {
    if (g_idx_topk_mb && lds > (size_t)kTopkMbMin + 8) {
        static int *cand = nullptr;  // the segments' picks [nq][nseg][min(k, kTopkSeg)], grown outside graph captures
        static size_t cap = 0;
        const int nseg = (int)((lds + kTopkSeg - 1) / kTopkSeg);
        const size_t need = (size_t)std::max(nq, 64) * nseg * std::min(k, kTopkSeg);
        cudaStreamCaptureStatus cs;
        if (need > cap && cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            if (cand) cudaFree(cand);  // waits for the launches that read it
            cand = nullptr, cap = 0;
            if (cudaMalloc(&cand, need * sizeof(int)) == cudaSuccess) cap = need;
            else cand = nullptr, (void)cudaGetLastError();
        }
        if (need <= cap) {
            k_pf_topk_seg<<<dim3(nseg, nq), kTopkSegThreads, 0, st>>>(cand, nseg, s, lds, n, k);
            k_pf_topk_merge<<<nq, 1024, 0, st>>>(picks, pstride, s, lds, n, k, offset, cand, nseg);
            return;
        }
    }
    k_pf_index_topk<<<nq, 1024, 0, st>>>(picks, pstride, s, lds, n, k, offset);
}
void stbl_pf_index_topk(int *picks, int pstride, const float *s, size_t lds, const int *n, int nq, int k, int offset,
                        cudaStream_t st) {
    pf_topk(picks, pstride, s, lds, n, nq, k, offset, st);
}
void stbl_pf_sparse_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                         const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                         const float *sink, int heads, int d, float scale, float *sc, cudaStream_t st) {
    const AttnPf rows{win, kv2, kvs, picks, sc, w, first, z0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    constexpr int PB = 64;  // picks per score block
    static const int hb = [] {  // STBL_PF_HB=16: 16 heads per output block (A/B only; default 8; pf9: its logits differ)
        const char *e = getenv("STBL_PF_HB");
        return e && e[0] && atoi(e) == 16 ? 16 : 8;
    }();
    if (g_pf_scores2 && d % 128 == 0 && d <= 512)  // STBL_PF_SCORES2
        k_pf_scores2<AttnPf, PB><<<dim3(heads / kScoreHeads, GRID(n_idx_max, PB), nq), 256, (size_t)kScoreHeads * d * sizeof(float), st>>>(
            rows, q + z0 * qd, qd, d, scale);
    else
        k_attn_scores<AttnPf, PB><<<dim3(heads / kScoreHeads, GRID(n_idx_max, PB), nq), 256, (size_t)kScoreHeads * d * sizeof(float), st>>>(
            rows, q + z0 * qd, qd, d, scale);
    const size_t smem = (size_t)n_idx_max * (hb * 4 * 2 + 8 + 4);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_pf_attn_out<AttnPf, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
        cudaFuncSetAttribute(k_pf_attn_out<AttnPf, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
        attr = true;
    }
    if (g_pf_scores2 >= 2 && hb == 8 && d % (2 * kAttnDims) == 0) {  // STBL_PF_SCORES2=2: the output 2 dims per thread too
        static bool attr2 = false;
        if (!attr2) {
            cudaFuncSetAttribute(k_pf_attn_out<AttnPf, 8, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024);
            attr2 = true;
        }
        k_pf_attn_out<AttnPf, 8, 2><<<dim3(heads / 8, d / (2 * kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d);
    } else if (hb == 16)
        k_pf_attn_out<AttnPf, 16><<<dim3(heads / 16, GRID(d, kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d);
    else
        k_pf_attn_out<AttnPf, 8><<<dim3(heads / 8, GRID(d, kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d);
}
void stbl_pf_cand(uint8_t *keep, size_t ldk, float *bs, size_t ldb, int *nb, int *cpicks, const float *s, size_t lds,
                  const int *n, int max_n, int nq, int block, int blocks, cudaStream_t st) {
    const int max_nb = (max_n + block - 1) / block;
    k_pf_block_max<<<dim3(GRID(max_nb, 256), nq), 256, 0, st>>>(bs, ldb, nb, s, lds, n, block);
    pf_topk(cpicks, blocks, bs, ldb, nb, nq, blocks, 0, st);
    cudaMemsetAsync(keep, 0, ldk * nq, st);
    k_pf_cand_set<<<dim3(GRID(std::min(max_nb, blocks), 256), nq), 256, 0, st>>>(keep, ldk, cpicks, blocks, bs, ldb, nb, blocks);
}
void stbl_pf_cand_mask(float *s, size_t lds, const uint8_t *keep, size_t ldk, const int *n, int max_n, int nq, int block,
                       cudaStream_t st) {
    if (max_n > 0) k_pf_cand_mask<<<dim3(GRID(max_n, 256), nq), 256, 0, st>>>(s, lds, keep, ldk, n, block);
}
void stbl_pf_index_cand(int *picks, int pstride, float *score, size_t lds, const float *q, const float *k, const float *w,
                        const int *n, const int *m, const uint8_t *keep, size_t ldk, int *blist, int *bcnt, int max_l, int nq,
                        int block, int blocks, int heads, int topk, int offset, cudaStream_t st) {
    k_pf_cand_list<<<nq, 1024, 0, st>>>(blist, bcnt, keep, ldk, n, m, block, blocks);
    if (max_l > 0)
        k_pf_index_score_list<<<dim3(GRID(max_l, 256), nq), 256, (size_t)heads * 128 * sizeof(float), st>>>(
            score, lds, q, k, w, n, m, blist, bcnt, block, blocks, heads);
    k_pf_index_topk_list<<<nq, 1024, 0, st>>>(picks, pstride, score, lds, n, m, blist, bcnt, keep, ldk, block, blocks, topk,
                                              offset);
}
size_t stbl_pf_attn_scores_per_query(void) { return kAttnMax; }
void stbl_pf_rope(float *x, size_t xstride, const float *table, int p0, int pstep, int n, int heads, int width, int rope,
                  int inverse, cudaStream_t st) {
    k_pf_rope<<<dim3(GRID(heads * rope / 2, 256), n), 256, 0, st>>>(x, xstride, table, p0, pstep, heads, width, rope, inverse);
}
void stbl_f32_to_bf16_async(void *out, const float *in, size_t n, cudaStream_t st) {
    k_pf_to_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)out, in, n);
}
void stbl_bf16_to_f32_async(float *out, const void *in, size_t n, cudaStream_t st) {
    k_pf_from_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(out, (const __nv_bfloat16 *)in, n);
}
void stbl_pf_embed(float *h, const void *table, const int *tokens, int dim, int hc, int n, cudaStream_t st) {
    k_pf_embed<<<dim3(GRID(dim, 256), n), 256, 0, st>>>(h, (const __nv_bfloat16 *)table, tokens, dim, hc);
}
void stbl_pf_mma_blocksum(float *mma, float *tree, const void *a, const void *b, int tiles, cudaStream_t st) {
    k_pf_mma_blocksum<<<GRID(tiles * 32, 256), 256, 0, st>>>(mma, (const uint8_t *)a, (const uint8_t *)b, tiles);
    k_pf_tree_blocksum<<<GRID(tiles * 128, 256), 256, 0, st>>>(tree, (const uint8_t *)a, (const uint8_t *)b, tiles);
}
void stbl_pf_rate(float *out, int mma, int blocks, int iters, cudaStream_t st) {
    if (mma) k_pf_mma_rate<<<blocks, 256, 0, st>>>(out, iters);
    else k_pf_ffma_rate<<<blocks, 256, 0, st>>>(out, iters);
}
