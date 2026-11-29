// STBL_F12_NCOL (default 2): the routed experts' f12 products (ops/expert_f12.cu stbl_gemv_f12_cols) by a per-column-count kernel
// in place of k_gemv_f12_cols (the same outputs, bit for bit); its value picks the kernel (stbl_gemv_f12_cols_nc's cand): 0
// k_gemv_f12_cols; 1 k_gemv_f12_n<NC>, the launch's largest column count a template constant; 2 (also when not set or empty)
// kc5_f12<NC, 1> (one decode for four values, the activations staged in shared memory, a launch of mixed counts by the NC 0
// instance); another value: off, said on stderr. Host code only,
// built into libstbl.so by the same nvcc command and flags as safetensors.cpp (stbl/Makefile's RECIPE_HOST): the switch's state
// stays out of the compile units before it. Read once a process; on (1, or 2 set or not), one line on stderr.
#include <stdio.h>
#include <stdlib.h>

extern "C" int stbl_f12_ncol(void) {
    static const int v = [] {
        const char *e = getenv("STBL_F12_NCOL");
        const int c = e && e[0] ? atoi(e) : 2;
        if (c == 1) fprintf(stderr, "stbl: STBL_F12_NCOL: on, 1 (the f12 expert products by the kernel of the launch's column count, 1 to 8)\n");
        else if (c == 2) fprintf(stderr, "stbl: STBL_F12_NCOL: on, 2 (the f12 expert products by kc5_f12: a kernel per column count, mixed counts in one launch)\n");
        else if (c) fprintf(stderr, "stbl: STBL_F12_NCOL: %s is not a kernel of this build (0, 1 or 2), off\n", e);
        return c == 1 || c == 2 ? c : 0;
    }();
    return v;
}
