// Decode-phase Layer-20 strictly causal CED suffix pruner (STBL_L20_PRUNE) + calibration dumper (STBL_L20_DUMP).
// Evaluates draft x_j (j = 1..lin_n-1) at the L20 boundary using ONLY h_20[j-1], e(x_j), and x_j's draft margin.
// Dropping suffix rows j..n-1 keeps row j-1 intact to verify x_j at L39 -> 100% lossless (TVD=0 / bit-identical Gumbel-Max).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace after core/engram_cache.h.
#pragma once

struct L20Pruner {
    static constexpr uint32_t kVersion = 1;
    static constexpr uint32_t kDumpVersion = 1;

    bool enabled = false;         // STBL_L20_PRUNE=1 AND valid probe weights loaded
    float thresh = 0.15f;         // STBL_L20_PRUNE_THRESH: cumulative acceptance probability cutoff
    int dim = 0;
    int rank = 0;
    float w_m = 0.f;
    float bias = 0.f;

    // Device weights (~696 KB at R=64, H=5120 -> 100% L2-resident on GB10)
    int8_t *d_A_i8 = nullptr, *d_B_i8 = nullptr;
    float *d_A_sc = nullptr, *d_B_sc = nullptr;
    float *d_wh = nullptr, *d_we = nullptr;
    float *d_scores = nullptr, *d_margins = nullptr;  // [kMaxPos]
    float *h_scores = nullptr;                        // pinned [kMaxPos]

    // Calibration data dumper (STBL_L20_DUMP=/path/to/file.bin; off unless explicitly set)
    FILE *dump_fp = nullptr;
    uint16_t *d_dump_h = nullptr, *d_dump_e = nullptr;  // [kMaxPos][dim]
    std::vector<uint16_t> h_dump_h, h_dump_e;
    float dump_margins[kMaxPos] = {};
    uint8_t dump_has_m[kMaxPos] = {};
    int dump_n_pairs = 0;
    uint64_t dump_written = 0;

    // Runtime stats
    uint64_t rounds = 0, pruned_rounds = 0, pruned_rows = 0, checked_rows = 0, safe_fallbacks = 0;

    bool active() const { return enabled || dump_fp != nullptr; }

    static float safe_sigmoid(double z) {
        if (!std::isfinite(z)) return 1.0f;
        if (z >= 40.0) return 1.0f;
        if (z <= -40.0) return 0.0f;
        return (float)(1.0 / (1.0 + std::exp(-z)));
    }

    static bool hex_to_bytes32(const std::string &hex, uint8_t out[32]) {
        if (hex.size() != 64) return false;
        auto nib = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };
        for (int i = 0; i < 32; i++) {
            int hi = nib(hex[2 * i]), lo = nib(hex[2 * i + 1]);
            if (hi < 0 || lo < 0) return false;
            out[i] = (uint8_t)((hi << 4) | lo);
        }
        return true;
    }

    bool load_weights(const std::string &path, int expect_dim, int expect_vocab, int expect_layers) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "stbl: STBL_L20_PRUNE: probe weights not found at %s (pruner disabled)\n", path.c_str());
            return false;
        }
        fseek(f, 0, SEEK_END);
        const long fsz = ftell(f);
        fseek(f, 0, SEEK_SET);
        constexpr size_t kHdr = 32;  // 4 magic + 4 ver + 4 dim + 4 vocab + 4 layers + 4 rank + 4 w_m + 4 bias
        if (fsz < (long)(kHdr + 32)) {
            fclose(f);
            fprintf(stderr, "stbl: STBL_L20_PRUNE: truncated probe file %s (disabled)\n", path.c_str());
            return false;
        }
        std::vector<uint8_t> raw((size_t)fsz);
        const size_t got = fread(raw.data(), 1, raw.size(), f);
        fclose(f);
        if (got != raw.size()) return false;

        // Fail-closed SHA-256 verification over all bytes preceding the 32-byte digest
        const size_t body_len = raw.size() - 32;
        std::vector<uint8_t> body(raw.begin(), raw.begin() + body_len);
        uint8_t digest[32];
        if (!hex_to_bytes32(sha256_hex(body), digest) || memcmp(digest, raw.data() + body_len, 32) != 0) {
            fprintf(stderr, "stbl: STBL_L20_PRUNE: SHA-256 mismatch on %s (disabled)\n", path.c_str());
            return false;
        }
        if (memcmp(body.data(), "STL2", 4) != 0) {
            fprintf(stderr, "stbl: STBL_L20_PRUNE: bad magic in %s (disabled)\n", path.c_str());
            return false;
        }
        uint32_t ver = 0, hdim = 0, voc = 0, nlay = 0, r = 0;
        float wm_v = 0.f, b_v = 0.f;
        memcpy(&ver, body.data() + 4, 4);
        memcpy(&hdim, body.data() + 8, 4);
        memcpy(&voc, body.data() + 12, 4);
        memcpy(&nlay, body.data() + 16, 4);
        memcpy(&r, body.data() + 20, 4);
        memcpy(&wm_v, body.data() + 24, 4);
        memcpy(&b_v, body.data() + 28, 4);
        if (ver != kVersion || (int)hdim != expect_dim || (int)voc != expect_vocab || (int)nlay != expect_layers ||
            r == 0 || r > 256 || !std::isfinite(wm_v) || !std::isfinite(b_v)) {
            fprintf(stderr, "stbl: STBL_L20_PRUNE: header mismatch in %s (got dim=%u vocab=%u layers=%u rank=%u; disabled)\n",
                    path.c_str(), hdim, voc, nlay, r);
            return false;
        }
        const size_t sz_sc = (size_t)r * 4;
        const size_t sz_ab = (size_t)r * hdim;
        const size_t sz_w = (size_t)hdim * 4;
        const size_t expect_body = kHdr + 2 * sz_sc + 2 * sz_ab + 2 * sz_w;
        if (body_len != expect_body) {
            fprintf(stderr, "stbl: STBL_L20_PRUNE: size mismatch in %s (%zu != %zu; disabled)\n", path.c_str(), body_len, expect_body);
            return false;
        }
        const uint8_t *p = body.data() + kHdr;
        const uint8_t *p_Asc = p; p += sz_sc;
        const uint8_t *p_Bsc = p; p += sz_sc;
        const uint8_t *p_A   = p; p += sz_ab;
        const uint8_t *p_B   = p; p += sz_ab;
        const uint8_t *p_wh  = p; p += sz_w;
        const uint8_t *p_we  = p; p += sz_w;

        dim = (int)hdim;
        rank = (int)r;
        w_m = wm_v;
        bias = b_v;

        CK(cudaMalloc(&d_A_sc, sz_sc));
        CK(cudaMalloc(&d_B_sc, sz_sc));
        CK(cudaMalloc(&d_A_i8, sz_ab));
        CK(cudaMalloc(&d_B_i8, sz_ab));
        CK(cudaMalloc(&d_wh, sz_w));
        CK(cudaMalloc(&d_we, sz_w));
        CK(cudaMalloc(&d_scores, kMaxPos * sizeof(float)));
        CK(cudaMalloc(&d_margins, kMaxPos * sizeof(float)));
        CK(cudaMallocHost(&h_scores, kMaxPos * sizeof(float)));

        CK(cudaMemcpy(d_A_sc, p_Asc, sz_sc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_B_sc, p_Bsc, sz_sc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_A_i8, p_A, sz_ab, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_B_i8, p_B, sz_ab, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wh, p_wh, sz_w, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_we, p_we, sz_w, cudaMemcpyHostToDevice));
        enabled = true;
        fprintf(stderr, "stbl: STBL_L20_PRUNE=1 active (rank=%d, dim=%d, %.1f KiB L2-resident, thresh=%.3f, path=%s)\n",
                rank, dim, (double)(2 * sz_sc + 2 * sz_ab + 2 * sz_w) / 1024.0, thresh, path.c_str());
        return true;
    }

    void open(int expect_dim, int expect_vocab, int expect_layers) {
        dim = expect_dim;
        if (const char *th = getenv("STBL_L20_PRUNE_THRESH"); th && th[0]) {
            const double v = atof(th);
            if (std::isfinite(v) && v > 0.0 && v < 1.0) thresh = (float)v;
        }
        if (const char *dm = getenv("STBL_L20_DUMP"); dm && dm[0]) {
            dump_fp = fopen(dm, "wb");
            if (dump_fp) {
                uint32_t hdr[5];
                memcpy(&hdr[0], "SL2D", 4);
                hdr[1] = kDumpVersion;
                hdr[2] = (uint32_t)expect_dim;
                hdr[3] = (uint32_t)expect_vocab;
                hdr[4] = (uint32_t)expect_layers;
                fwrite(hdr, 4, 5, dump_fp);
                fflush(dump_fp);
                CK(cudaMalloc(&d_dump_h, (size_t)kMaxPos * expect_dim * sizeof(uint16_t)));
                CK(cudaMalloc(&d_dump_e, (size_t)kMaxPos * expect_dim * sizeof(uint16_t)));
                h_dump_h.resize((size_t)kMaxPos * expect_dim);
                h_dump_e.resize((size_t)kMaxPos * expect_dim);
                fprintf(stderr, "stbl: STBL_L20_DUMP active -> %s\n", dm);
            }
        }
        const char *en = getenv("STBL_L20_PRUNE");
        if (en && en[0] && atoi(en) != 0) {
            std::string path;
            if (const char *pp = getenv("STBL_L20_PRUNE_PATH"); pp && pp[0]) {
                path = pp;
            } else if (const char *sd = getenv("STBL_STATE_DIR"); sd && sd[0]) {
                path = std::string(sd) + "/l20-pruner.bin";
            } else {
                path = "l20-pruner.bin";
            }
            load_weights(path, expect_dim, expect_vocab, expect_layers);
        }
    }

    void close() {
        if (enabled && rounds > 0) {
            fprintf(stderr, "stbl: l20 pruner: rounds=%llu pruned_rounds=%llu (%.1f%%) pruned_rows=%llu / %llu checked (%.1f%%) fallbacks=%llu\n",
                    (unsigned long long)rounds, (unsigned long long)pruned_rounds,
                    100.0 * (double)pruned_rounds / (double)rounds,
                    (unsigned long long)pruned_rows, (unsigned long long)checked_rows,
                    checked_rows ? 100.0 * (double)pruned_rows / (double)checked_rows : 0.0,
                    (unsigned long long)safe_fallbacks);
        }
        if (dump_fp) {
            fclose(dump_fp);
            dump_fp = nullptr;
            fprintf(stderr, "stbl: STBL_L20_DUMP wrote %llu labeled draft records\n", (unsigned long long)dump_written);
        }
        if (d_A_i8) cudaFree(d_A_i8), d_A_i8 = nullptr;
        if (d_B_i8) cudaFree(d_B_i8), d_B_i8 = nullptr;
        if (d_A_sc) cudaFree(d_A_sc), d_A_sc = nullptr;
        if (d_B_sc) cudaFree(d_B_sc), d_B_sc = nullptr;
        if (d_wh) cudaFree(d_wh), d_wh = nullptr;
        if (d_we) cudaFree(d_we), d_we = nullptr;
        if (d_scores) cudaFree(d_scores), d_scores = nullptr;
        if (d_margins) cudaFree(d_margins), d_margins = nullptr;
        if (h_scores) cudaFreeHost(h_scores), h_scores = nullptr;
        if (d_dump_h) cudaFree(d_dump_h), d_dump_h = nullptr;
        if (d_dump_e) cudaFree(d_dump_e), d_dump_e = nullptr;
        enabled = false;
    }
};
