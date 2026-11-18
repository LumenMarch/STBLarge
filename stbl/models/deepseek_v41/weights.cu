// split_engine.py: stbl/model.cu lines 858-914, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The router weights stay in their checkpoint BF16: the BF16 GEMV gives bit for bit the products of their exact F32
// widening (the GEMVs add in the same order), reading half the bytes.
void gate_bf16(Layer &l, const StDir &f, const std::string &name, int rows, int k) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.nbytes != (uint64_t)rows * k * 2) throw std::runtime_error(name + ": unexpected router");
    l.gate16 = upload(f, t);
}

void router_gemv(const Layer &l, float *y, const float *x, int rows, int k, int n, cudaStream_t st) {
    if (l.gate16) stbl_gemv_bf16_n(y, l.gate16, x, (size_t)k, rows, k, 0, 0, n, st);
    else stbl_gemv_f32_n(y, l.gate_w, x, rows, k, 0, n, st);
}

Linear load_linear(const StDir &f, const std::string &name) {
    const StTensor &t = need(f, name + ".weight");
    Linear l;
    l.type = t.type;
    l.k = (int)t.dims[0];
    l.rows = (int)t.dims[1];
    l.w = upload(f, t);
    if (t.type == DT_F8_E4M3) l.s = upload(f, need(f, name + ".scale"));
    else if (t.type != DT_BF16 && t.type != DT_F32) throw std::runtime_error(name + ": unexpected type");
    return l;
}

// wo_a is FP8 in the checkpoint (e4m3, e8m0 per 32 x 32) and is used as is (k_gemv_fp8w_n gives bit for bit the BF16
// GEMV on its exact BF16 values). STBL_WOA8=0 widens it to that BF16 copy instead (every e4m3 * 2^s fits BF16).
void load_wo_a(Layer &l, const StDir &f, const std::string &name) {
    l.ds->wo_a = load_linear(f, name);
    if (l.ds->wo_a.type != DT_F8_E4M3 || l.ds->wo_a.rows % 32 || l.ds->wo_a.k % 32)
        throw std::runtime_error(name + ": expected FP8 in 32 x 32 blocks");
    if (const char *e = getenv("STBL_WOA8"); e && e[0] && !atoi(e)) {
        const int rows = l.ds->wo_a.rows, k = l.ds->wo_a.k;
        const uint8_t *q = f.data(need(f, name + ".weight")), *s = f.data(need(f, name + ".scale"));
        std::vector<uint16_t> b((size_t)rows * k);
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < k; c++) {
                const uint8_t x = q[(size_t)r * k + c];
                const int ex = (x >> 3) & 15, man = x & 7;
                float v = ex ? ldexpf(1.f + man / 8.f, ex - 7) : ldexpf(man / 8.f, -6);
                v = ldexpf(x & 0x80 ? -v : v, (int)s[(size_t)(r / 32) * (k / 32) + c / 32] - 127);
                uint32_t u;
                memcpy(&u, &v, 4);
                b[(size_t)r * k + c] = (uint16_t)(u >> 16);
            }
        CK(cudaFree(l.ds->wo_a.w));
        CK(cudaFree(l.ds->wo_a.s));
        CK(cudaMalloc(&l.ds->wo_a.w, b.size() * 2));
        CK(cudaMemcpy(l.ds->wo_a.w, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
        l.ds->wo_a.s = nullptr;
        l.ds->wo_a.type = DT_BF16;
        return;
    }
    l.ds->wo_a8 = l.ds->wo_a.w, l.ds->wo_a8s = l.ds->wo_a.s;
    l.ds->wo_a.w = l.ds->wo_a.s = nullptr;
}
