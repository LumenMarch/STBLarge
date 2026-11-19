// V1 (generic-engine migration, design 3.5 / 6): every routed expert's read pieces, old tree against new, without a GPU.
// Compiles the engine's compile unit stbl/model.cu host-only (scripts/hostcheck stubs; no CUDA call is made), builds each
// layer's expert sources with the tree's own expert_srcs and prints, for every (layer, expert) of the 40 main layers x 384
// experts and the 3 draft blocks x 128, the pieces expert_pieces appends: slot offset, descriptor, file offset, bytes,
// scale bytes, scale offset, layer, expert, scale slot offset, nursery, matrix, direct. Three passes: a cache slot read
// whole (kPiece pieces, STBL_DIRECT_SLOT on), a prefetch with STBL_PF_PIECE=512 (direct off) and a nursery slot (its own
// scale areas). Built once against each tree (run_v1.sh), the two outputs must be byte for byte equal.
//
// The checkpoint: by default a synthetic one with DeepSeek-V4.1-Flash's names, dtypes and sizes (dim 5120, moe_intermediate
// 2304: 18,800,640 bytes per expert) packed into shards of about 4 GiB whose data start at an offset that is not 4 KiB
// aligned; with an argument, the real checkpoint directory (only its shard headers are read: StDir maps the files).
#include "model.cu"

#if __has_include("models/deepseek_v41/state.h")
#include "ds_compat.h"
#define DRAFTS V1_DS(m)->D
#else
#define DRAFTS m->D
#endif

// A piece's scale bytes: its own field where the tree has one, else the codes / 16 every reader used.
template <class P>
auto sbytes_of(const P &p, int) -> decltype((uint64_t)p.sbytes) {
    return p.sbytes;
}
template <class P>
uint64_t sbytes_of(const P &p, long) {
    return p.bytes / 16;
}

static uint8_t *const kSlot = (uint8_t *)(uintptr_t)0x40000000000ull;  // fake slot / nursery addresses
static uint8_t *const kNur = (uint8_t *)(uintptr_t)0x50000000000ull;

static long rel(const uint8_t *p) {
    if (!p) return -1;
    return p >= kNur ? (long)(p - kNur) + (1L << 40) : (long)(p - kSlot);
}

static void put(std::string &out, const Piece &p) {
    char b[256];
    snprintf(b, sizeof b, "%ld %d %llu %llu %llu %llu %d %d %ld %d %d %d\n", rel(p.dst), p.fd, (unsigned long long)p.off,
             (unsigned long long)p.bytes, (unsigned long long)sbytes_of(p, 0), (unsigned long long)p.soff, p.layer, p.e,
             rel(p.sdst), (int)p.nur, (int)p.mat, (int)p.dir);
    out += b;
}

int main(int argc, char **argv) {
    stbl_model *m = new stbl_model();
#if __has_include("models/deepseek_v41/state.h")
    V1_DS_MAKE(m);
#endif
    StDir &f = m->f;
    int layers = 40, experts = 384, drafts = 3, dexperts = 128;
    if (argc > 1) {
        std::string err;
        if (!f.open(argv[1], err)) return fprintf(stderr, "%s\n", err.c_str()), 2;
        for (layers = 0; f.tensor("layers." + std::to_string(layers) + ".ffn.experts.0.w1.weight"); layers++) {
        }
        for (experts = 0; f.tensor("layers.0.ffn.experts." + std::to_string(experts) + ".w1.weight"); experts++) {
        }
        for (drafts = 0; f.tensor("mtp." + std::to_string(drafts) + ".ffn.experts.0.w1.weight"); drafts++) {
        }
        for (dexperts = 0; drafts && f.tensor("mtp.0.ffn.experts." + std::to_string(dexperts) + ".w1.weight"); dexperts++) {
        }
    } else {
        const uint64_t dim = 5120, inter = 2304, data0 = 8 + 1234568, shard_cap = 4ull << 30;
        int shard = 0;
        uint64_t at = data0;
        auto add = [&](const std::string &pre, int ne) {
            for (int e = 0; e < ne; e++)
                for (const char *w : {"w1", "w2", "w3"}) {
                    const std::string n = pre + "ffn.experts." + std::to_string(e) + "." + w;
                    const uint64_t rows = w[1] == '2' ? dim : inter, k = w[1] == '2' ? inter : dim;
                    if (at + rows * k > shard_cap) shard++, at = data0 + 8 * (uint64_t)shard;  // headers differ in length
                    StTensor s, t;
                    s.type = DT_F8_E8M0, s.dims = {k / 32, rows}, s.shard = shard, s.offset = at, s.nbytes = rows * k / 32;
                    at += s.nbytes;
                    t.type = DT_I8, t.dims = {k / 2, rows}, t.shard = shard, t.offset = at, t.nbytes = rows * k / 2;
                    at += t.nbytes;
                    f.tensors[n + ".scale"] = s, f.tensors[n + ".weight"] = t;
                }
        };
        for (int il = 0; il < layers; il++) add("layers." + std::to_string(il) + ".", experts);
        for (int s = 0; s < drafts; s++) add("mtp." + std::to_string(s) + ".", dexperts);
        f.fd.resize(shard + 1);
    }
    Cfg &c = m->c;
    c.layers = layers, c.experts = experts;
    m->L.resize(layers);
#if __has_include("models/deepseek_v41/state.h")
    V1_DS(m)->layer_ds.resize(layers);
    for (int il = 0; il < layers; il++) V1_DS_LAYER(m->L[il], &V1_DS(m)->layer_ds[il]);
    V1_DS(m)->D.resize(drafts);
    V1_DS(m)->draft_ds.resize(drafts);
    for (int s = 0; s < drafts; s++) V1_DS_LAYER(V1_DS(m)->D[s], &V1_DS(m)->draft_ds[s]);
#else
    m->D.resize(drafts);
#endif
    uint64_t slot = 0;
    for (int il = 0; il < layers; il++) slot = std::max(slot, expert_srcs(f, m->L[il], "layers." + std::to_string(il) + ".", experts));
    for (int s = 0; s < drafts; s++) expert_srcs(f, DRAFTS[s], "mtp." + std::to_string(s) + ".", dexperts);
#ifdef STBL_EXPERT_GROUPS  // S8 on: expert_pieces finds a group's segment table in the core's group table
    for (Layer &l : m->L) m->xg.push_back({&l.xs, experts, false});
    for (int s = 0; s < drafts; s++) m->xg.push_back({&DRAFTS[s].xs, dexperts, false});
#endif
    for (size_t i = 0; i < f.fd.size(); i++) m->rfd.push_back(1000 + (int)i);
    m->ec.mem = kSlot, m->ec.slots = 64, m->ec.slot_bytes = slot;
    printf("slot %llu layers %d experts %d drafts %d draft experts %d\n", (unsigned long long)slot, layers, experts, drafts, dexperts);
    std::string out;
    size_t pieces = 0;
    for (int pass = 0; pass < 3; pass++) {
        m->dslot = pass == 0;
        for (int il = 0; il < layers + drafts; il++)
            for (int e = 0; e < (il < layers ? experts : dexperts); e++) {
                std::vector<Piece> ps;
                uint8_t *dst = kSlot + (uint64_t)((il * 7 + e) % m->ec.slots) * slot;
                if (pass == 0) {
                    expert_pieces(m, il, e, dst, ps);
                } else if (pass == 1) {
                    expert_pieces(m, il, e, dst, ps, 512 << 10);
                } else {
                    NurSlot x;
                    x.base = kNur + 4096 + (e & 7) * 16;
                    for (int p = 0; p < 3; p++) x.scale[p] = kNur + (p + 1) * (64ull << 20) + (e & 7) * 8;
                    expert_pieces(m, il, e, x.base, ps, kPiece, &x);
                }
                out += "x " + std::to_string(pass) + " " + std::to_string(il) + " " + std::to_string(e) + "\n";
                for (const Piece &p : ps) put(out, p);
                pieces += ps.size();
            }
    }
    fwrite(out.data(), 1, out.size(), stdout);
    fprintf(stderr, "expert_pieces: %zu pieces\n", pieces);
    return 0;
}
