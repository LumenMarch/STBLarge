// Inkling 2's draft head (core/drafter.h; STBL_DSPARK): the DSpark block of the checkpoint's mtp.safetensors with its recurrent
// (rnn_hidden) Markov head, after vLLM main a5fa251's vllm/models/inkling2/nvidia/dspark.py, ops/dspark.py and speculator.py
// (Apache-2.0; read, not copied). Its shape is config.json's mtp_config (block 8, 5 layers, target_layer_ids, markov rank 256).
// Every committed position p leaves 8 features: the inputs of the main layers target_layer_ids[0 .. 6] (the stream m->h before the
// layer's front half) and the final norm's output (m->xn). Draft layer i mixes them with row i of softmax(fuse_weight), normalizes
// with its dflare_norm (rounded to BF16) and keeps the context's keys (k_proj_ctx, k_norm_ctx, RoPE at p) and values (v_proj_ctx),
// BF16, per position: a ring of the sliding window for the local layers, every position for the others. The rows are written at
// the flush (Drafter::flush) for the positions the last forward kept, so a rollback leaves them as they are; they are in the session
// (state()). A draft: the anchor (the token after the last kept position) normed by the main model's embed_norm, then 7 mask_embed
// rows, at positions pos .. pos + 7, through 5 pre-norm layers (attention over the context rows -- the local layers the window
// before the block -- and the block's own 8 rows both ways, SwiGLU) and the final norm. Draft k comes from block row k + 1: its
// Markov step (state from 0, the context's markov_w1 row of the token before the draft) gives the latent, and hidden_out of the
// latent added to the row is the output head's input (the reference adds W_head (hidden_out latent) to W_head row; the core's draft
// output head scores the sum; the softcap is monotonic), one draft after the other (serial_head). f_rnn: the last kept position's
// features mixed with fuse_weight's last row and the head's dflare_norm. Drafts only steer the verification: fp32 with the
// reference's BF16 roundings, not bit for bit. Not a compile unit: models/inkling2/model.cuh includes it after load.cu.

#include "../../core/accept_heat.h"

struct IkDraftLayer {
    bool local = false;
    float *in_norm = nullptr, *post_norm = nullptr, *dflare = nullptr, *q_norm = nullptr, *k_norm = nullptr, *k_norm_ctx = nullptr;
    Linear q, k, v, kc, vc, o, g, u, d;
    uint16_t *kst = nullptr, *vst = nullptr;  // the context's keys and values [rows][kvh hd] BF16
    int rows = 0;                             // the ring's rows (local), else 0 (row = position)
};

class IkDrafter final : public Drafter {
   public:
    std::vector<IkDraftLayer> L;
    std::vector<int> targets;  // the main layers whose input is a feature (target_layer_ids but the last, the final norm's)
    int nf = 0, B = 0, heads = 0, kvh = 0, hd = 0, inter = 0, rank = 0, window = 0;
    double theta = 0;
    float eps = 0;
    float *alpha = nullptr;    // softmax(fuse_weight) [layers + 1][nf], device
    float *mask = nullptr, *mk_norm = nullptr, *fin_norm = nullptr, *rnn_b = nullptr, *hout_b = nullptr;
    Linear wa, wb, hout;       // rnn_proj's [state, w1] columns, its [hidden, f_rnn] columns; hidden_out
    const void *w1 = nullptr;  // markov_w1 [padded vocab][rank] BF16
    // buffers: features [kMaxPos][nf][dim]; the block's stream, residual, sublayer input / output [B][dim]; q [B][heads hd], k, v
    // [B][kvh hd]; attention out [B][heads hd]; MLP [B][inter] x 2; the block's hidden [B][dim]; the context's rows [kMaxPos][dim],
    // keys, values [kMaxPos][kvh hd]; f_rnn [dim]; the Markov inputs [B - 1][2 dim], their context [B - 1][3 rank], step out
    // [3 rank], state and the token's markov_w1 row [2 rank] (state first), latent [rank], hidden_out [dim]; a zero bias [vocab]
    float *feat = nullptr, *x = nullptr, *res = nullptr, *xb = nullptr, *ob = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr;
    float *mg = nullptr, *mu = nullptr, *hid = nullptr, *cx = nullptr, *ck = nullptr, *cv = nullptr, *frnn = nullptr, *mcat = nullptr;
    float *mctx = nullptr, *mraw = nullptr, *sa = nullptr, *lat = nullptr, *ho = nullptr, *zero = nullptr, *emb0 = nullptr;
    float *pfin = nullptr, *one = nullptr;  // the layer-wise prefill's: the final norm's rows [kMaxPos][dim]; 1.0f
    // The layer-wise prefill's sums (IkPf::dacc): draft layer i's rows at pf_at(i) of a pass of cap positions (a local layer the
    // window's last rows, another every row), the Markov head's last row after them.
    size_t pf_at(int i, int cap, int dim) const {
        size_t a = 0;
        for (int k = 0; k < i && k < (int)L.size(); k++) a += (size_t)(L[k].local ? std::min(cap, window) : cap) * dim;
        return a;
    }
    // A pass of n's rows of draft layer i (i = layers: the Markov head's): the first and how many.
    void pf_rows(int i, int n, int *r0, int *cnt) const {
        const int c = i == (int)L.size() ? 1 : L[i].local ? std::min(n, window) : n;
        *r0 = n - c, *cnt = c;
    }
    int d_pos = 0;       // the positions before it have their context rows and f_rnn
    int anchor_pos = -1;  // the last block's position (head_input reads it)
    AcceptHeat heat;      // STBL_ACCEPT_HEAT (core/accept_heat.h)
    // STBL_IK_DRAFT_DUMP=FILE (a check against the reference, not for timing): int32 records -- {1, pos} + the position's nf features
    // [nf][dim] at its flush; {2, pos, token} + the normed anchor [dim] at a block; {3, k, the token before draft k} + draft k's
    // output-head input [dim] at its head_input. (Positions a layer-wise prefill writes leave no features: dump with forwards.)
    FILE *dump = nullptr;
    void dump_rec(stbl_model *m, int a, int b, int c, const float *dev, size_t floats) {
        const std::vector<float> h = to_host(m, dev, (int)floats);
        const int hdr[3] = {a, b, c};
        fwrite(hdr, 4, a == 1 ? 2 : 3, dump);
        fwrite(h.data(), 4, h.size(), dump);
        fflush(dump);
    }

    ~IkDrafter() override {
        if (dump) fclose(dump);
    }
    const char *name() const override { return "dspark-inkling2"; }
    int block() const override { return B - 1; }
    int ctx_dim() const override { return 0; }
    const float *ctx_dev() const override { return sa + rank; }
    bool serial_head() const override { return true; }

    void state(stbl_model *m, StateList &s) const override {
        const Cfg &c = m->c;
        const size_t row = (size_t)kvh * hd / 2;  // BF16 pairs as floats
        for (size_t i = 0; i < L.size(); i++) {
            const IkDraftLayer &y = L[i];
            const StateKind kd = y.rows ? StateKind::kRing : StateKind::kAppend;
            const int rows = y.rows ? y.rows : m->ctx;
            s.e.push_back({kd, c.layers + (int)i, (float *)y.kst, row, rows, 1, false});
            s.e.push_back({kd, c.layers + (int)i, (float *)y.vst, row, rows, 1, false});
        }
        s.e.push_back({StateKind::kRing, c.layers, frnn, (size_t)c.dim, 1, 1, false});  // f_rnn: the last kept position's
    }
    void layer_input(stbl_model *m, int il, int n) override {
        if (il > 0) heat.note(m, il - 1, n);
        for (int t = 0; t < (int)targets.size(); t++)
            if (il == targets[t])
                CK(cudaMemcpy2DAsync(feat + (size_t)t * m->c.dim, (size_t)nf * m->c.dim * 4, m->h, (size_t)m->c.dim * 4, (size_t)m->c.dim * 4,
                                     n, cudaMemcpyDeviceToDevice, m->st));
    }
    void on_final_hidden(stbl_model *m, int n) override {
        heat.note(m, m->c.layers - 1, n);
        CK(cudaMemcpy2DAsync(feat + (size_t)(nf - 1) * m->c.dim, (size_t)nf * m->c.dim * 4, m->xn, (size_t)m->c.dim * 4, (size_t)m->c.dim * 4,
                             n, cudaMemcpyDeviceToDevice, m->st));
    }
    // The context rows of cnt positions p0 .. from their features f [cnt][nf][dim] (cnt <= kMaxPos), draft layer i's.
    void ctx_rows(stbl_model *m, int i, const float *f, int cnt, int p0) {
        stbl_ik_draft_mix_rms(cx, f, alpha + (size_t)i * nf, L[i].dflare, nf, m->c.dim, cnt, eps, 1, m->st);
        ctx_kv(m, i, cnt, p0);
    }
    // ... from their mixed and normed context cx [cnt][dim]
    void ctx_kv(stbl_model *m, int i, int cnt, int p0) {
        const IkDraftLayer &y = L[i];
        gemv_n(m, y.kc, ck, cx, cnt, true);
        stbl_ik_draft_head_norm_rope(ck, y.k_norm_ctx, cnt, kvh, hd, p0, theta, eps, m->st);
        gemv_n(m, y.vc, cv, cx, cnt, true);
        stbl_ik_draft_rows_bf16(y.kst, ck, cnt, kvh * hd, p0, y.rows, m->st);
        stbl_ik_draft_rows_bf16(y.vst, cv, cnt, kvh * hd, p0, y.rows, m->st);
    }
    // The last forward's kept positions d_pos .. pos - 1 into the context rows, and f_rnn of pos - 1.
    void flush(stbl_model *m) override {
        heat.fix(m);
        if (d_pos >= m->pos) return;
        const int j0 = d_pos - m->batch_pos0, cnt = m->pos - d_pos;
        if (j0 < 0 || j0 + cnt > kMaxPos) throw std::runtime_error("inkling2 draft head: its context has a gap");
        const float *f = feat + (size_t)j0 * nf * m->c.dim;
        if (dump)
            for (int j = 0; j < cnt; j++) dump_rec(m, 1, d_pos + j, 0, f + (size_t)j * nf * m->c.dim, (size_t)nf * m->c.dim);
        for (int i = 0; i < (int)L.size(); i++) ctx_rows(m, i, f, cnt, d_pos);
        stbl_ik_draft_mix_rms(frnn, f + (size_t)(cnt - 1) * nf * m->c.dim, alpha + (size_t)L.size() * nf, mk_norm, nf, m->c.dim, 1, eps, 1,
                              m->st);
        d_pos = m->pos;
    }
    void sync(stbl_model *m) override { d_pos = m->pos, heat.n = 0; }  // a loaded state carries its rows and f_rnn; a reset starts over
    void pf_layer_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;  // models/inkling2/prefill.cu
    void pf_end(stbl_model *m, PfState &p, int n) override;                                // models/inkling2/prefill.cu

    void blocks(stbl_model *m, int token, int n, int shift) override;
    void features(stbl_model *m, int n) override { CK(cudaStreamSynchronize(m->st)); }
    void ctx_token(stbl_model *m, int token) override { stbl_embed(sa + rank, w1, token, rank, 1, m->st); }
    void ctx_draft(stbl_model *m, const int *dev_id) override { stbl_embed_dev(sa + rank, w1, dev_id, rank, m->st); }
    const float *bias(stbl_model *m) override { return zero; }
    float confidence(int k, const float *ctx) const override { return 0.f; }
    void head_input(stbl_model *m, int k) override;
    void close(stbl_model *m) override {
        if (dump) fclose(dump), dump = nullptr;
        if (heat.on)
            fprintf(stderr, "stbl: STBL_ACCEPT_HEAT: %llu verifies fixed, %llu use counts taken back\n", (unsigned long long)heat.fixes,
                    (unsigned long long)heat.taken);
    }
};

// The block of B positions after `token` (anchor at pos) through the layers into hid [B][dim]; then the Markov head's context of the
// B - 1 drafts: rnn_proj's bias plus its [hidden, f_rnn] columns times [hid row k + 1, f_rnn] (fp32, Inkling2MarkovHead.context).
void IkDrafter::blocks(stbl_model *m, int token, int n, int shift) {
    const Cfg &c = m->c;
    IkState &s = *ik_of(m);
    const size_t D = c.dim;
    if (shift || n != block()) throw std::runtime_error("inkling2 draft head: drafts come from its block only");
    if (d_pos != m->pos) throw std::runtime_error("inkling2 draft head: the context is not at the position (no flush)");
    const int P = m->pos;
    anchor_pos = P;
    embed_rows(m, &token, 1);
    stbl_embed(emb0, m->embed, m->emb.fd[0] >= 0 ? 0 : token, c.dim, 1, m->st);
    stbl_ik_embed_norm(x, emb0, s.embed_norm, &s.c.d, 1, m->st);
    if (dump) dump_rec(m, 2, P, token, x, D);
    for (int j = 1; j < B; j++) CK(cudaMemcpyAsync(x + j * D, mask, D * 4, cudaMemcpyDeviceToDevice, m->st));
    CK(cudaMemcpyAsync(res, x, (size_t)B * D * 4, cudaMemcpyDeviceToDevice, m->st));
    for (size_t i = 0; i < L.size(); i++) {
        const IkDraftLayer &y = L[i];
        if (i == 0) stbl_ik_draft_add_rms(xb, nullptr, res, y.in_norm, B, c.dim, eps, m->st);
        else stbl_ik_draft_add_rms(xb, res, ob, y.in_norm, B, c.dim, eps, m->st);
        gemv_n(m, y.q, q, xb, B, true);
        gemv_n(m, y.k, k, xb, B, true);
        gemv_n(m, y.v, v, xb, B, true);
        stbl_ik_draft_head_norm_rope(q, y.q_norm, B, heads, hd, P, theta, eps, m->st);
        stbl_ik_draft_head_norm_rope(k, y.k_norm, B, kvh, hd, P, theta, eps, m->st);
        const int p0 = y.local ? std::max(0, P - window) : 0;
        stbl_ik_draft_attn(ao, q, y.kst, y.vst, p0, P, y.rows, k, v, B, B, heads, kvh, hd, m->st);
        gemv_n(m, y.o, ob, ao, B, true);
        stbl_ik_draft_add_rms(xb, res, ob, y.post_norm, B, c.dim, eps, m->st);
        gemv_n(m, y.g, mg, xb, B, true);
        gemv_n(m, y.u, mu, xb, B, true);
        stbl_ik_draft_silu_mul(mg, mg, mu, (size_t)B * inter, m->st);
        gemv_n(m, y.d, ob, mg, B, true);
    }
    stbl_ik_draft_add_rms(hid, res, ob, fin_norm, B, c.dim, eps, m->st);
    for (int j = 0; j < B - 1; j++) {
        CK(cudaMemcpyAsync(mcat + (size_t)j * 2 * D, hid + (size_t)(j + 1) * D, D * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(mcat + (size_t)j * 2 * D + D, frnn, D * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    gemv_n(m, wb, mctx, mcat, B - 1, false);
    for (int j = 0; j < B - 1; j++) stbl_ik_draft_add3(mctx + (size_t)j * 3 * rank, mctx + (size_t)j * 3 * rank, rnn_b, nullptr, 3 * rank, m->st);
}

// Draft k's output-head input into row k of m->xn: the Markov step (Inkling2MarkovHead.step: raw = context_k + [state, w1 row of
// the token before draft k] rnn_proj's first columns; the gate) and hid row k + 1 + hidden_out(latent) + its bias.
void IkDrafter::head_input(stbl_model *m, int k) {
    const size_t D = m->c.dim;
    if (k == 0) CK(cudaMemsetAsync(sa, 0, (size_t)rank * 4, m->st));
    gemv_n(m, wa, mraw, sa, 1, false);
    stbl_ik_draft_markov_gate(sa, lat, mraw, mctx + (size_t)k * 3 * rank, rank, m->st);
    gemv_n(m, hout, ho, lat, 1, false);
    stbl_ik_draft_add3(m->xn + (size_t)k * D, hid + (size_t)(k + 1) * D, ho, hout_b, D, m->st);
    if (dump) {
        int prev = -1;
        CK(cudaStreamSynchronize(m->st));
        if (k) CK(cudaMemcpy(&prev, m->dh.ids + k - 1, 4, cudaMemcpyDeviceToHost));
        dump_rec(m, 3, k, prev, m->xn + (size_t)k * D, D);
    }
}

// A BF16 matrix of the draft head as a Linear (shape checked: rows x k).
Linear ik_draft_linear(const StDir &f, const std::string &name, int rows, int k) {
    const StTensor &t = need(f, name + ".weight");
    if (t.type != DT_BF16 || t.dims.size() != 2 || (int)t.dims[0] != k || (int)t.dims[1] != rows)
        throw std::runtime_error("inkling2 draft head: " + name + " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(k) + "]");
    return load_linear(f, name);
}

// Columns [c0, c0 + kk) of a BF16 matrix [rows][k] as a BF16 Linear [rows][kk] on the device.
Linear ik_draft_cols(const StDir &f, const std::string &name, int rows, int k, int c0, int kk) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.dims.size() != 2 || (int)t.dims[0] != k || (int)t.dims[1] != rows || c0 + kk > k)
        throw std::runtime_error("inkling2 draft head: " + name + ": unexpected shape");
    const uint16_t *src = (const uint16_t *)f.data(t);
    std::vector<uint16_t> h((size_t)rows * kk);
    for (int r = 0; r < rows; r++) memcpy(h.data() + (size_t)r * kk, src + (size_t)r * k + c0, (size_t)kk * 2);
    Linear l;
    l.type = DT_BF16, l.rows = rows, l.k = kk;
    CK(cudaMalloc(&l.w, h.size() * 2));
    CK(cudaMemcpy(l.w, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    g_uploaded += h.size() * 2;
    g_up_list.emplace_back(l.w, h.size() * 2);
    return l;
}

// The draft head's weights (mtp.safetensors, opened beside the shards at LoadStep::kWeights: ik_mtp_open) and buffers, resident
// (about 3.4 GB, before the expert cache is sized).
std::unique_ptr<Drafter> IkRecipe::drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    if (!f.tensor("fuse_weight")) throw std::runtime_error("inkling2 draft head: mtp.safetensors not opened (no fuse_weight)");
    CkptMeta mc;  // config.json's mtp_config
    mc.add_json(f.paths[0].substr(0, f.paths[0].rfind('/')) + "/config.json", "mtp_config", "");
    auto d = std::make_unique<IkDrafter>();
    const int layers = (int)mc.u32("num_hidden_layers");
    d->B = (int)mc.u32("block_size"), d->heads = (int)mc.u32("num_attention_heads"), d->kvh = (int)mc.u32("num_key_value_heads");
    d->hd = (int)mc.u32("head_dim"), d->inter = (int)mc.u32("intermediate_size"), d->rank = (int)mc.u32("markov_rank");
    d->window = (int)mc.u32("sliding_window_size"), d->theta = (double)std::stod(mc.strs("rope_theta").at(0)), d->eps = mc.f32("rms_norm_eps");
    if ((int)mc.u32("hidden_size") != c.dim || mc.strs("markov_head_type") != std::vector<std::string>{"rnn_hidden"} || mc.u32("q_bias") ||
        mc.u32("o_bias") || d->B < 2 || d->B > kMaxPos || d->heads % d->kvh || d->hd % 32 || d->hd > 128 || d->rank < 1 || d->window < 1)
        throw std::runtime_error("inkling2 draft head: unexpected mtp_config");
    const std::vector<uint64_t> tl = mc.uints("target_layer_ids");
    d->nf = (int)tl.size();
    if (d->nf < 2 || (int)tl.back() != c.layers) throw std::runtime_error("inkling2 draft head: target_layer_ids must end with the layer count");
    for (int t = 0; t + 1 < d->nf; t++) {
        if ((int)tl[t] >= c.layers || (t && tl[t] <= tl[t - 1])) throw std::runtime_error("inkling2 draft head: target_layer_ids");
        d->targets.push_back((int)tl[t]);
    }
    std::vector<char> local(layers, 0);
    for (const std::string &v : mc.strs("local_layer_ids")) local.at(std::stoi(v)) = 1;
    {  // softmax(fuse_weight) by row (fp32: refresh_derived_weights)
        const std::vector<float> fw = host_f32(f, "fuse_weight");
        if ((int)fw.size() != (layers + 1) * d->nf) throw std::runtime_error("inkling2 draft head: fuse_weight");
        std::vector<float> a(fw.size());
        for (int r = 0; r <= layers; r++) {
            float mx = -INFINITY, z = 0.f;
            for (int t = 0; t < d->nf; t++) mx = std::max(mx, fw[r * d->nf + t]);
            for (int t = 0; t < d->nf; t++) z += a[r * d->nf + t] = expf(fw[r * d->nf + t] - mx);
            for (int t = 0; t < d->nf; t++) a[r * d->nf + t] /= z;
        }
        d->alpha = dalloc(a.size());
        CK(cudaMemcpy(d->alpha, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
    }
    const int D = c.dim, QD = d->heads * d->hd, KV = d->kvh * d->hd, I = d->inter, R = d->rank;
    d->L.resize(layers);
    for (int i = 0; i < layers; i++) {
        IkDraftLayer &y = d->L[i];
        const std::string b = "layers." + std::to_string(i) + ".", a = b + "self_attn.";
        y.local = local[i];
        y.in_norm = ik_f32(f, b + "input_layernorm.weight", D);
        y.post_norm = ik_f32(f, b + "post_attention_layernorm.weight", D);
        y.dflare = ik_f32(f, b + "dflare_norm.weight", D);
        y.q_norm = ik_f32(f, a + "q_norm.weight", d->hd);
        y.k_norm = ik_f32(f, a + "k_norm.weight", d->hd);
        y.k_norm_ctx = ik_f32(f, a + "k_norm_ctx.weight", d->hd);
        y.q = ik_draft_linear(f, a + "q_proj", QD, D);
        y.k = ik_draft_linear(f, a + "k_proj", KV, D);
        y.v = ik_draft_linear(f, a + "v_proj", KV, D);
        y.kc = ik_draft_linear(f, a + "k_proj_ctx", KV, D);
        y.vc = ik_draft_linear(f, a + "v_proj_ctx", KV, D);
        y.o = ik_draft_linear(f, a + "o_proj", D, QD);
        y.g = ik_draft_linear(f, b + "mlp.gate_proj", I, D);
        y.u = ik_draft_linear(f, b + "mlp.up_proj", I, D);
        y.d = ik_draft_linear(f, b + "mlp.down_proj", D, I);
        y.rows = y.local ? d->window : 0;
        const size_t rows = y.local ? (size_t)d->window : (size_t)m->ctx;
        CK(cudaMalloc(&y.kst, rows * KV * 2));
        CK(cudaMalloc(&y.vst, rows * KV * 2));
    }
    d->mask = ik_f32(f, "mask_embed", D);
    d->fin_norm = ik_f32(f, "norm.weight", D);
    d->mk_norm = ik_f32(f, "markov_head.dflare_norm.weight", D);
    d->rnn_b = ik_f32(f, "markov_head.rnn_proj.bias", 3 * R);
    d->hout_b = ik_f32(f, "markov_head.hidden_out.bias", D);
    d->wa = ik_draft_cols(f, "markov_head.rnn_proj.weight", 3 * R, 2 * R + 2 * D, 0, 2 * R);
    d->wb = ik_draft_cols(f, "markov_head.rnn_proj.weight", 3 * R, 2 * R + 2 * D, 2 * R, 2 * D);
    d->hout = ik_draft_linear(f, "markov_head.hidden_out", D, R);
    {
        const StTensor &t = need(f, "markov_head.markov_w1.weight");
        if (t.type != DT_BF16 || t.dims.size() != 2 || (int)t.dims[0] != R || t.dims[1] < (uint64_t)c.vocab)
            throw std::runtime_error("inkling2 draft head: markov_w1");
        d->w1 = upload(f, t);
    }
    const size_t NP = kMaxPos, Bn = d->B;
    d->feat = dalloc(NP * d->nf * D);
    d->x = dalloc(Bn * D), d->res = dalloc(Bn * D), d->xb = dalloc(Bn * D), d->ob = dalloc(Bn * D), d->hid = dalloc(Bn * D);
    d->q = dalloc(Bn * QD), d->k = dalloc(Bn * KV), d->v = dalloc(Bn * KV), d->ao = dalloc(Bn * QD);
    d->mg = dalloc(Bn * I), d->mu = dalloc(Bn * I);
    d->cx = dalloc(NP * D), d->ck = dalloc(NP * KV), d->cv = dalloc(NP * KV), d->frnn = dalloc(D);
    d->mcat = dalloc((Bn - 1) * 2 * D), d->mctx = dalloc((Bn - 1) * 3 * R), d->mraw = dalloc(3 * R);
    d->sa = dalloc(2 * R), d->lat = dalloc(R), d->ho = dalloc(D), d->zero = dalloc(c.vocab), d->emb0 = dalloc(D);
    d->pfin = dalloc(NP * D), d->one = dalloc(1);
    const float one = 1.f;
    CK(cudaMemcpy(d->one, &one, 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d->zero, 0, (size_t)c.vocab * 4));
    CK(cudaMemset(d->frnn, 0, (size_t)D * 4));
    d->cal.ext = d->block();  // no longer block than the one it was trained on (STBL_DRAFT_EXT)
    // conf auto's acceptance curve sigmoid(mg_w[1] + mg_w[2] margin): no confidence output (vLLM's speculator has none for it); the
    // curve's start is the core's default (DraftCalib), which this request's own verified drafts move (STBL_DRAFT_CAL, on by default
    // with this head: IkRecipe::load, kLate2)
    d->cal.mg_w[0] = 0.0;
    d->heat.open(m);
    if (const char *dp = getenv("STBL_IK_DRAFT_DUMP"); dp && dp[0] && !(d->dump = fopen(dp, "wb")))
        throw std::runtime_error("cannot open STBL_IK_DRAFT_DUMP");
    fprintf(stderr, "stbl: inkling2 draft head: %d layers (%d local, window %d), block %d, %d features (layers", layers,
            (int)std::count(local.begin(), local.end(), 1), d->window, d->B, d->nf);
    for (int t : d->targets) fprintf(stderr, " %d", t);
    fprintf(stderr, " and the final norm), markov rank %d\n", R);
    return d;
}

// The floats of IkPf::dacc for a pass of up to cap positions.
size_t ik_draft_pf_floats(const stbl_model *m, size_t cap) {
    const IkDrafter &d = *static_cast<const IkDrafter *>(m->drafter.get());
    return d.pf_at((int)d.L.size(), (int)cap, m->c.dim) + m->c.dim;
}

// STBL_DSPARK set (the core reads it at the same step to make the draft head): mtp.safetensors beside the shards joins the
// checkpoint's tensors (its names carry no "model." prefix, apart from the main model's).
void ik_mtp_open(stbl_model *m) {
    const char *dsp = getenv("STBL_DSPARK");
    if (!dsp || !dsp[0] || !strcmp(dsp, "0")) return;
    const std::string &p0 = m->f.paths.at(0);
    m->f.add_file(p0.substr(0, p0.rfind('/')) + "/mtp.safetensors");
}

// The rule's draft prices (core/spec.cu moving averages) from this head's bytes over the calibrated read rate: the blocks (the 5
// layers' and rnn_proj's [hidden, f_rnn] columns), a draft step (the output head's screened copy and the Markov step). STBL_DRAFT_CAL
// on unless set (the curve from this request's verified drafts).
void ik_draft_defaults(stbl_model *m) {
    if (!m->drafter) return;
    const IkDrafter &d = *static_cast<const IkDrafter *>(m->drafter.get());
    const double bw = m->calib.b_dev_gbps * 1e9;
    auto lb = [](const Linear &l) { return 2.0 * l.rows * l.k; };
    double blk = lb(d.wb), step = lb(d.wa) + lb(d.hout) + (double)m->c.vocab * m->c.dim * (17.0 / 32);  // MXFP4 copy: 4.25 bits a value
    for (const IkDraftLayer &y : d.L)
        for (const Linear *l : {&y.q, &y.k, &y.v, &y.o, &y.g, &y.u, &y.d}) blk += lb(*l);
    if (bw > 0) {
        m->dc_b = blk / bw, m->dc_hm = m->dc_m = step / bw;
        fprintf(stderr, "stbl: inkling2 draft head: the rule's draft prices from its reads: blocks %.2f ms, a draft %.2f ms (%.0f GB/s)\n",
                m->dc_b * 1e3, m->dc_m * 1e3, bw / 1e9);
    }
    if (const char *v = getenv("STBL_DRAFT_CAL"); !v || !v[0]) {
        setenv("STBL_DRAFT_CAL", "1", 1);
        fprintf(stderr, "stbl: STBL_DRAFT_CAL: 1 (inkling2's default with the draft head, not set; =0 turns it off)\n");
    }
}
