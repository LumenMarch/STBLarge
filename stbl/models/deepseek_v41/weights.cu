// split_engine.py: stbl/model.cu lines 858-914, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// wo_a is FP8 in the checkpoint (e4m3, e8m0 per 32 x 32) and is used as is (k_gemv_fp8w_n gives bit for bit the BF16
// GEMV on its exact BF16 values). STBL_WOA8=0 widens it to that BF16 copy instead (every e4m3 * 2^s fits BF16).
void load_wo_a(Layer &l, const StDir &f, const std::string &name) {
    ds_of(l)->wo_a = load_linear(f, name);
    if (ds_of(l)->wo_a.type != DT_F8_E4M3 || ds_of(l)->wo_a.rows % 32 || ds_of(l)->wo_a.k % 32)
        throw std::runtime_error(name + ": expected FP8 in 32 x 32 blocks");
    if (const char *e = getenv("STBL_WOA8"); e && e[0] && !atoi(e)) {
        const int rows = ds_of(l)->wo_a.rows, k = ds_of(l)->wo_a.k;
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
        // load_linear's two uploads are g_up_list's last entries (STBL_BW_PROBE reads every buffer there): the freed scales
        // leave it, the weight's entry becomes the BF16 copy
        g_uploaded -= g_up_list.back().second, g_up_list.pop_back();
        CK(cudaFree(ds_of(l)->wo_a.w));
        CK(cudaFree(ds_of(l)->wo_a.s));
        CK(cudaMalloc(&ds_of(l)->wo_a.w, b.size() * 2));
        g_uploaded += b.size() * 2 - g_up_list.back().second, g_up_list.back() = {ds_of(l)->wo_a.w, b.size() * 2};
        CK(cudaMemcpy(ds_of(l)->wo_a.w, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
        ds_of(l)->wo_a.s = nullptr;
        ds_of(l)->wo_a.type = DT_BF16;
        return;
    }
    ds_of(l)->wo_a8 = ds_of(l)->wo_a.w, ds_of(l)->wo_a8s = ds_of(l)->wo_a.s;
    ds_of(l)->wo_a.w = ds_of(l)->wo_a.s = nullptr;
}
