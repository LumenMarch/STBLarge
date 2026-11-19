// split_engine.py: stbl/model.cu lines 820-857, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

const StTensor &need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return *t;
}

// Bytes upload / upload_f32 put on the device in this process (load counts its own: stbl_model::resident).
size_t g_uploaded = 0;

void *upload(const StDir &f, const StTensor &t) {
    g_uploaded += t.nbytes;
    void *d;
    CK(cudaMalloc(&d, t.nbytes));
    CK(cudaMemcpy(d, f.data(t), t.nbytes, cudaMemcpyHostToDevice));
    return d;
}

// An F32 tensor, or a BF16 one widened to F32 (exact), on the host.
std::vector<float> host_f32(const StDir &f, const std::string &name) {
    const StTensor &t = need(f, name);
    if (t.type == DT_F32) {
        const float *p = (const float *)f.data(t);
        return std::vector<float>(p, p + t.nbytes / 4);
    }
    if (t.type != DT_BF16) throw std::runtime_error(name + " is not F32 or BF16");
    const uint16_t *p = (const uint16_t *)f.data(t);
    std::vector<float> v(t.nbytes / 2);
    for (size_t i = 0; i < v.size(); i++) {
        const uint32_t u = (uint32_t)p[i] << 16;
        memcpy(&v[i], &u, 4);
    }
    return v;
}

float *upload_f32(const StDir &f, const std::string &name) {
    const std::vector<float> v = host_f32(f, name);
    g_uploaded += v.size() * 4;
    float *d;
    CK(cudaMalloc(&d, v.size() * 4));
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}
