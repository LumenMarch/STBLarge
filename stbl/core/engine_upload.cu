// split_engine.py: stbl/model.cu lines 820-857, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

const StTensor &need(const StDir &f, const std::string &name) {
    const StTensor *t = f.tensor(name);
    if (!t) throw std::runtime_error("missing tensor " + name);
    return *t;
}

// Bytes upload / upload_f32 put on the device in this process (load counts its own: stbl_model::resident).
size_t g_uploaded = 0;
std::vector<std::pair<const void *, size_t>> g_up_list;  // what they put there, in order (STBL_BW_PROBE: core/bw_probe.cu)

void *upload(const StDir &f, const StTensor &t) {
    g_uploaded += t.nbytes;
    void *d;
    CK(cudaMalloc(&d, t.nbytes));
    g_up_list.emplace_back(d, t.nbytes);
    stbl_upload_tensor(d, f, t);  // through a pinned stage, or from the mapping (STBL_UPLOAD_STAGE=0): core/upload_stage.h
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
    g_up_list.emplace_back(d, v.size() * 4);
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// A linear layer's weight NAME.weight: FP8 (E4M3, with its E8M0 block scales NAME.scale), BF16 or F32, uploaded as is.
Linear load_linear(const StDir &f, const std::string &name) {
    const StTensor &t = need(f, name + ".weight");
    Linear l;
    l.type = t.type;
    l.k = (int)t.dims[0];
    l.rows = (int)t.dims[1];
    if (t.type == DT_F8_E4M3) {  // the FP8 GEMVs (ops/gemv_fp8_block) read one E8M0 scale per 32 x 32 block
        const StTensor *s = f.tensor(name + ".scale");
        if (!s && f.tensor(name + ".weight_scale_inv"))
            throw std::runtime_error(name + ": FP8 with weight_scale_inv block scales: no FP8 GEMV for them yet");
        if (s && (s->type != DT_F8_E8M0 || s->dims.size() != 2 || s->dims[0] != (uint64_t)(l.k + 31) / 32 ||
                  s->dims[1] != (uint64_t)(l.rows + 31) / 32))
            throw std::runtime_error(name + ".scale: not E8M0 per 32 x 32 block");
    }
    l.w = upload(f, t);
    if (t.type == DT_F8_E4M3) l.s = upload(f, need(f, name + ".scale"));
    else if (t.type != DT_BF16 && t.type != DT_F32) throw std::runtime_error(name + ": unexpected type");
    return l;
}

// The router weights stay in their checkpoint BF16: the BF16 GEMV gives bit for bit the products of their exact F32
// widening (the GEMVs add in the same order), reading half the bytes.
void gate_bf16(Layer &l, const StDir &f, const std::string &name, int rows, int k) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.nbytes != (uint64_t)rows * k * 2) throw std::runtime_error(name + ": unexpected router");
    l.gate16 = upload(f, t);
}
