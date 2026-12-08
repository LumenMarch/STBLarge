// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, before core/engine_load.cu (its caller).

// STBL_GRAPH_WARM (unset or 0: off; a recipe may turn it on for its own load): at the end
// of the load, the forward's graph segments of every width 1 .. kMaxPos recorded (graph_part: a plain run, then the capture),
// so that no width pays for its first plain launch and its capture in a run. Two forwards of each width at position 0 on token
// 0, each after stbl_reset, and stbl_reset after them: every state those forwards wrote stands for positions a sequence writes
// before it reads them. Skipped while a dump file is open (the forwards would write records into it). One line with its time and
// the change of /proc/meminfo's MemAvailable across it (-1 where that file is not there).
long graph_warm_avail_kb() {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb;
}

void graph_warm(stbl_model *m) {
    const char *v = getenv("STBL_GRAPH_WARM");
    if (!v || !v[0] || !atoi(v) || !m->graphs || m->timing) return;
    if (m->dump || m->dump_routes || m->dump_moe) {
        fprintf(stderr, "stbl: graph warm: skipped (a dump file is open)\n");
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const long kb0 = graph_warm_avail_kb();
    const size_t had = m->gexec.size();
    int tok[kMaxPos] = {}, next[kMaxPos];
    const int top = std::min(kMaxPos, m->ctx);
    for (int n = 1; n <= top; n++)
        for (int r = 0; r < 2; r++) {
            stbl_reset(m);
            forward(m, tok, n, nullptr, next);
        }
    stbl_reset(m);
    CK(cudaStreamSynchronize(m->st));
    const long kb1 = graph_warm_avail_kb();
    fprintf(stderr, "stbl: graph warm: widths 1..%d, %zu graph segments recorded in %.0f ms, MemAvailable %+ld MiB (STBL_GRAPH_WARM=0: off)\n",
            top, m->gexec.size() - had, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
            kb0 >= 0 && kb1 >= 0 ? (kb1 - kb0) / 1024 : -1L);
}
