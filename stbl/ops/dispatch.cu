// split_engine.py: stbl/kernels.cu lines 1940-2034, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, at file scope.

// STBL_PDL=1 launches every kernel of this file with programmatic stream serialization (Programmatic Dependent Launch):
// it may start while the kernel before it on the stream is still running and waits for it in pdl_wait(); in a CUDA
// graph captured from such launches the kernel-to-kernel edges are programmatic. Default on; STBL_PDL=0: plain launches.
static bool pdl_on() {
    static const bool v = [] {
        const char *e = getenv("STBL_PDL");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return v;
}
template <typename... E, typename... A>
static void launch(void (*k)(E...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A &&...a) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = smem, cfg.stream = st;
    cfg.attrs = at, cfg.numAttrs = pdl_on() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, static_cast<A &&>(a)...);
}

// STBL_KOLD=1: the earlier kernels where a faster one with the same arithmetic replaced them (A/B runs); STBL_KOLD=2:
// only those of the latest round (k_gemv_mxfp4_cv, k_gemv_fp8_cv), which kernels_old(2) asks for.
static bool kernels_old(int round = 1) {
    static const int v = [] {
        const char *e = getenv("STBL_KOLD");
        return e ? atoi(e) : 0;
    }();
    return v >= 1 && v <= round;
}

// k_gemv_wv for n columns (4 rows per warp; 64-thread blocks for small matrices, so that every SM gets rows).
static bool wv_ok(const void *w, const void *s, const float *x, size_t xs, int rows, int k, int n) {
    return !kernels_old() && !(((uintptr_t)w | (uintptr_t)s | (uintptr_t)x) & 15) && k % (32 * kWvT) == 0 && rows % 4 == 0 &&
           xs % 4 == 0 && n >= 1 && n <= kCols;
}
template <typename W>
static void gemv_wv(float *y, const W *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int round_out,
                    int group_rows, int n, cudaStream_t st) {
    const int threads = rows >= 4096 ? 256 : 64, smem = wv_smem<W>(threads);
    switch (n) {
#define WV(c) case c: launch(k_gemv_wv<c, W>, GRID(rows, threads / 8), threads, smem, st, y, w, s, x, xs, rows, k, round_out, group_rows); break;
        WV(1) WV(2) WV(3) WV(4) WV(5) WV(6) WV(7) WV(8)
#undef WV
    }
}

// STBL_MX_FMA (default 1; 0: off): k_gemv_mxfp4_cv<..., F = true> (the same outputs for inputs of at most 22 significant bits).
static bool mx_fma() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_FMA");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}

// STBL_MX_SSM (default 1; 0: off): k_gemv_mxfp4_cv<..., SM = true> where it applies (the same outputs).
static bool mx_ssm() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_SSM");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}
constexpr int kSsmMax = 16384;  // SM: the largest scale tile (8 G R x k / 32 bytes) taken

// k_gemv_mxfp4_cv with G groups of R rows per warp (dynamic shared memory: the widest matrix's input chunks; SM: the
// block's scales before them).
template <int G, int R, bool S = false, bool A8 = false, bool F = false, bool SM = false>
static void mx_cv_f(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    static bool attr = false;
    const int extra = SM ? (8 * G * R * (k / 32) + 15) / 16 * 16 : 0;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kCols * 32 / G * 36 * (int)sizeof(float) + (SM ? kSsmMax : 0));
        attr = true;
    }
    launch(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, dim3(GRID(rows, 8 * G * R), n), 256, widest * 32 / G * 36 * (int)sizeof(float) + extra, st, b,
           rows, k);
}
template <int G, int R, bool S = false, bool A8 = false>
static void mx_cv(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    if constexpr (S && !A8) {
        const int tile = 8 * G * R * (k / 32);
        bool ok = mx_ssm() && rows % (8 * G * R) == 0 && tile % 16 == 0 && tile <= kSsmMax;
        for (int j = 0; ok && j < n; j++) ok = !((uintptr_t)b.s[j] & 15);
        if (ok) {
            if (mx_fma()) return mx_cv_f<G, R, S, A8, true, true>(b, n, rows, k, widest, st);
            return mx_cv_f<G, R, S, A8, false, true>(b, n, rows, k, widest, st);
        }
    }
    if (mx_fma()) return mx_cv_f<G, R, S, A8, true>(b, n, rows, k, widest, st);
    mx_cv_f<G, R, S, A8, false>(b, n, rows, k, widest, st);
}
