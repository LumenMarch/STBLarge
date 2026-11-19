// split_engine.py: stbl/kernels.cu lines 1914-1931, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// generic: deepseek
__global__ void k_attn_idx(int *aidx, int nwin, const int *picks, int npick) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nwin) aidx[i] = i;
    else if (i < nwin + npick) aidx[i] = picks[i - nwin];
}

// Row blockIdx.y of kvs into window slot (first + y) % w (first as AttnBatch), the slot's old row to undo first.
__global__ void k_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int d) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const int s = ((pos_dev ? *pos_dev : pos0) + blockIdx.y) % w;
    float *dst = win + (size_t)s * d + i;
    if (undo) undo[(size_t)blockIdx.y * d + i] = *dst;
    *dst = kvs[(size_t)blockIdx.y * d + i];
}
