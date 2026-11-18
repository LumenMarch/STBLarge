// split_engine.py: stbl/model.cu lines 4312-4345, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- block / forward ---------------------------------------------------------------------------------

// The front half of a layer, up to the router scores and the shared expert; it leaves h / pre_mix as the next
// layer reads them (the back half's hc_post writes the buffer that becomes h).
// STBL_GRAPH: queues f's work on m->st as a CUDA graph, captured from f on the second call with this key (the first
// runs f plainly, so its kernels are loaded before any capture; f may only queue work on m->st). Plain forwards run f.
template <class F>
void graph_part(stbl_model *m, uint64_t key, F &&f) {
    if (!m->graph_now) return f();
    auto it = m->gexec.find(key);
    if (it == m->gexec.end()) {
        m->gexec.emplace(key, nullptr);
        return f();
    }
    if (!it->second) {
        cudaGraph_t g;
        cudaGraphExec_t e;
        CK(cudaStreamBeginCapture(m->st, cudaStreamCaptureModeThreadLocal));
        m->capturing = true;
        f();
        m->capturing = false;
        CK(cudaStreamEndCapture(m->st, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
        it->second = e;
    }
    CK(cudaGraphLaunch(it->second, m->st));
}

// A layer's stretch `part` for n positions under the current buffer assignment (pre_mix / pre_ffn alternate).
uint64_t gkey(const stbl_model *m, int il, int n, int part) {
    return (((uint64_t)il * 16 + n) * 2 + part) * 4 + (m->ds->pre_mix == m->ds->pre_mix0) * 2 + (m->h == m->ds->h0);
}
