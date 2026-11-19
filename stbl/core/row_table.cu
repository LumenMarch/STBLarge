// split_engine.py: stbl/model.cu lines 3319-3330, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// With the embedding table on SSD, reads the rows of tokens[0..n) into embed[0..n), so that token j is row j there
// (the same kernel then reads the same bytes).
void embed_rows(stbl_model *m, const int *tokens, int n) {
    if (m->emb_fd < 0) return;
    const size_t row = (size_t)m->c.dim * 2;
    for (int j = 0; j < n; j++)
        if (pread(m->emb_fd, m->emb_stage + j * row, row, (off_t)(m->emb_off + (uint64_t)tokens[j] * row)) != (ssize_t)row)
            throw std::runtime_error("embedding row read failed");
    // the stage is rewritten only by the next forward or draft, after this one's final sync
    CK(cudaMemcpyAsync(m->embed, m->emb_stage, n * row, cudaMemcpyHostToDevice, m->st));
}
