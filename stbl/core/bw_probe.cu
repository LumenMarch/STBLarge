// STBL_BW_PROBE=1 (default off; a measurement, nothing else changes): at the end of the load, the GPU's cold read rate of
// every resident tensor upload / upload_f32 put on the device, in allocation order, and of STBL_BW_PROBE_SLOTS (default 64)
// expert cache slots picked at random (fixed seed), each read alone right after an L2 flush, the median of 5 (ops/bw_probe.cu).
// One line per buffer to stderr, "stbl: bw probe dense|slot ORDER BYTES US GB/s", the GB/s with the launch's own cost (a
// 4 KiB read's time) taken out, then a summary. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

void bw_probe(stbl_model *m) {
    const char *v = getenv("STBL_BW_PROBE");
    if (!v || !v[0] || !atoi(v)) return;
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const int blocks = 4 * sms, reps = 5;
    const size_t fb = (size_t)96 << 20;  // flush: four times the L2
    void *flush;
    CK(cudaMalloc(&flush, fb + 4096));
    const double base = stbl_bw_read_us((uint8_t *)flush + fb, 4096, flush, fb, blocks, reps, m->st);  // the launch's own cost
    struct Row {
        size_t bytes;
        double us, gbps;
    };
    auto one = [&](const void *p, size_t bytes) {
        const double us = stbl_bw_read_us(p, bytes, flush, fb, blocks, reps, m->st);
        return Row{bytes, us, us - base > 0 ? bytes / (us - base) / 1e3 : 0.0};
    };
    auto summary = [&](const char *what, const std::vector<Row> &rows, size_t min_bytes) {
        std::vector<double> g;
        double b = 0, t = 0;
        for (const Row &r : rows)
            if (r.bytes >= min_bytes && r.gbps > 0) g.push_back(r.gbps), b += r.bytes, t += r.us - base;
        if (g.empty()) return;
        std::sort(g.begin(), g.end());
        fprintf(stderr, "stbl: bw probe %s summary: %zu buffers >= %zu MiB, %.2f GB, bytes / time %.1f GB/s, min %.1f p10 %.1f "
                "median %.1f p90 %.1f max %.1f GB/s\n", what, g.size(), min_bytes >> 20, b / 1e9, b / t / 1e3, g.front(),
                g[g.size() / 10], g[g.size() / 2], g[g.size() * 9 / 10], g.back());
    };
    fprintf(stderr, "stbl: bw probe: %d blocks x 256 threads, L2 flush %zu MiB, median of %d, launch cost %.2f us\n", blocks,
            fb >> 20, reps, base);
    std::vector<Row> dense, slots;
    for (size_t i = 0; i < g_up_list.size(); i++) {
        const size_t bytes = g_up_list[i].second / 16 * 16;
        if (!bytes) continue;
        dense.push_back(one(g_up_list[i].first, bytes));
        fprintf(stderr, "stbl: bw probe dense %zu %zu %.2f %.1f\n", i, bytes, dense.back().us, dense.back().gbps);
    }
    const char *ns = getenv("STBL_BW_PROBE_SLOTS");
    const int n = std::min(m->ec.slots, ns && ns[0] ? atoi(ns) : 64);
    std::mt19937 rng(1);
    for (int i = 0; i < n && m->ec.mem; i++) {
        const int s = (int)(rng() % (uint32_t)m->ec.slots);
        slots.push_back(one(m->ec.mem + (size_t)s * m->ec.slot_bytes, m->ec.slot_bytes / 16 * 16));
        fprintf(stderr, "stbl: bw probe slot %d %zu %.2f %.1f\n", s, slots.back().bytes, slots.back().us, slots.back().gbps);
    }
    summary("dense", dense, (size_t)1 << 20);
    summary("dense", dense, (size_t)16 << 20);
    summary("slot", slots, 0);
    CK(cudaFree(flush));
}
