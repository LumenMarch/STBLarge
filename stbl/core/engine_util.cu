// split_engine.py: stbl/model.cu lines 915-997, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

float *dalloc(size_t n) {
    float *p;
    CK(cudaMalloc(&p, n * sizeof(float)));
    CK(cudaMemset(p, 0, n * sizeof(float)));
    // cudaMemset returns before the zeroing has run (default stream): it must not land on what a kernel of the compute
    // stream, which does not wait for it, writes next (the output-head screen's row bounds: stbl_head_bound)
    CK(cudaDeviceSynchronize());
    return p;
}

// The router's scores before the score function: its BF16 copy (gate_bf16) or F32 weights, n positions.
void router_gemv(const Layer &l, float *y, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (l.gate16) stbl_gemv_bf16_n(y, l.gate16, x, (size_t)k, rows, k, 0, 0, n, st);
    else stbl_gemv_f32_n(y, l.gate_w, x, rows, k, 0, n, st);
}

// generic: mixed
// STBL_FUSE bit 2: the ffn norm writes the experts' FP8 input moe_xq (in the front half's graph), the shared expert reads it.
bool moe_xq_early(const stbl_model *m, const Layer &l) {
    return m->fuse_xq && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3;
}

// official linear(): FP8 weights quantize their input to FP8 per 32 (power-of-two scales) first
// xq_ready: m->xq already holds the FP8 quantization of x (an FP8 gemv of the same x just ran).
void gemv(stbl_model *m, const Linear &l, float *y, const float *x, bool round_out, bool xq_ready = false) {
    if (l.type == DT_F8_E4M3) {
        if (!xq_ready) {
            stbl_act_quant_fp8_to(m->xq, x, l.k, m->st);
        }
        stbl_gemv_fp8(y, l.w, l.s, m->xq, l.rows, l.k, round_out, m->st);
    } else if (l.type == DT_BF16) {
        stbl_gemv_bf16(y, l.w, x, l.rows, l.k, round_out, 0, m->st);
    } else {
        stbl_gemv_f32(y, (const float *)l.w, x, l.rows, l.k, round_out, m->st);
    }
}

// Start timing section `cat`: the time since the previous mark goes to the previous section.
void mark(stbl_model *m, int cat) {
    if (!m->timing) return;
    if (m->timing == 2) {
        if (m->tev_n == m->tev.size()) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            m->tev.push_back(e), m->tev_cat.push_back(0);
        }
        CK(cudaEventRecord(m->tev[m->tev_n], m->st));
        m->tev_cat[m->tev_n++] = cat;
        return;
    }
    CK(cudaStreamSynchronize(m->st));
    const auto now = std::chrono::steady_clock::now();
    m->tsum[m->tcat] += std::chrono::duration<double>(now - m->tlast).count();
    m->tlast = now;
    m->tcat = cat;
}

std::vector<float> to_host(stbl_model *m, const float *d, int n) {
    std::vector<float> v(n);
    CK(cudaMemcpyAsync(v.data(), d, (size_t)n * 4, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    return v;
}
