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

// A layer's stretch `part` for n positions under the current buffer assignment (the recipe's graph_variant).
uint64_t gkey(const stbl_model *m, int il, int n, int part) {
    return (((uint64_t)il * 16 + n) * 2 + part) * 4 + m->recipe->graph_variant(m, il);
}

// The front half of a layer (core/recipe.h): the recipe's parts 0 and 2 in graph segments around its host part 1, the
// routers and the shared expert (moe_front) at the end of the second segment; a dense layer's FFN there instead.
void block_front(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Recipe &r = *m->recipe;
    const bool moe_layer = m->L[il].kind == LayerKind::kMoE;
    graph_part(m, gkey(m, il, n, 0), [&] { r.front(m, il, n, 0); });
    r.front(m, il, n, 1);
    // the new stream goes into res (the back half's input), the back half's output into h
    m->lens_now[il & 1] = moe_layer && r.lookahead(m) && m->ahead > 0 && il + 1 < c.layers;  // STBL_LENS: moe_front queues the lens
    graph_part(m, gkey(m, il, n, 1), [&] {
        r.front(m, il, n, 2);
        if (moe_layer) moe_front(m, il, m->xn, n, m->res);
        else r.dense_ffn(m, il, m->xn, n);
    });
    r.front_end(m, il, n);
}

// The back half: the MoE (routing, the routed experts, their sum into sub; a dense layer's output is there already), then
// the recipe's merge into the stream.
void block_back(stbl_model *m, int il, int n) {
    if (m->L[il].kind == LayerKind::kMoE) moe(m, il, m->xn, m->sub, n);
    m->recipe->back(m, il, n);
}
