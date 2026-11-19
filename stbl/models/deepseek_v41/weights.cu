// split_engine.py: stbl/model.cu lines 858-914, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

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
