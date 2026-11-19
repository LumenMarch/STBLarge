// V1 (generic-engine migration): what stbl_open allocates, in order and size, old tree against new, without a GPU.
// Compiles the engine's compile unit stbl/model.cu host-only against the recording CUDA stubs of inc-rec/ (every
// cudaMalloc / cudaMallocHost / cudaHostAlloc / cuMemAlloc / cudaFree, stream and event in order, with its bytes), opens the
// tiny synthetic checkpoint of tiny_ckpt.py and prints the record, then the resident bytes (stbl_model::resident: the
// memory account), the expert cache's slots and slot bytes, and the prefill's borrowed bytes; stbl_close follows. The
// config's records come from DIR/meta.txt through a stand-in for the Python call of CkptMeta::open.
//   load_order DIR [SLOTS]
// Built once against each tree (run_v1.sh), the two outputs must be byte for byte equal: moving load's steps into the
// recipe must not move or resize any buffer (their addresses, CUDA Graph's captured pointers and the memory account).
#include "model.cu"

#include <fstream>
#include <sstream>

// CkptMeta::open runs ckpt_meta.py's give() in the calling Python process: here the records of $V1_META
extern "C" int PyGILState_Ensure() { return 0; }
extern "C" void PyGILState_Release(int) {}
extern "C" int PyRun_SimpleString(const char *code) {
    const char *a = strrchr(code, '\'');  // ...('DIR', FN, OUT)
    unsigned long long fn = 0, out = 0;
    if (!a || sscanf(a, "', %llu, %llu)", &fn, &out) != 2) return 1;
    std::ifstream in(getenv("V1_META"));
    std::stringstream s;
    s << in.rdbuf();
    const std::string text = s.str();
    ((void (*)(const char *, size_t, void *))(uintptr_t)fn)(text.data(), text.size(), (void *)(uintptr_t)out);
    return 0;
}

// the kernel library's size queries load calls (the layer-wise prefill's buffers): sizeof(PfMat) (core/prefill.cu's PfMatH
// has its layout) and kAttnMax (ops/attn_mqa.cu: 64 * 1024)
extern "C" int stbl_pf_mat_bytes(void) { return (int)sizeof(PfMatH); }
extern "C" size_t stbl_pf_attn_scores_per_query(void) { return 64 * 1024; }

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const std::string meta = std::string(argv[1]) + "/meta.txt";
    setenv("V1_META", meta.c_str(), 1);
    // no measuring (the reference numbers), no NUMA slots, no io_uring (Linux only) and so no prefetch threads either (they
    // would run on the fake device memory)
    setenv("STBL_CALIB", "0", 1);
    setenv("STBL_PREFETCH", "0", 1);
    setenv("STBL_DIRECT_SLOT", "0", 1);
    setenv("STBL_URING", "0", 1);
    setenv("STBL_ENGRAM_URING", "0", 1);
    // pass 0: the defaults; pass 1: the other side of the switches that decide what load allocates
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1)
            for (const char *k : {"STBL_EMBED_RESIDENT=1", "STBL_WAVE=0", "STBL_LENS=0", "STBL_SPEC_PF=0", "STBL_PREFILL_LAYERWISE=0",
                                  "STBL_IDX_BATCH=0"})
                putenv((char *)k);
        v1_allocs().clear();
        char err[512] = {};
        stbl_model *m = stbl_open(argv[1], 4096, argc > 2 ? atoi(argv[2]) : 64, err, sizeof err);
        if (!m) return fprintf(stderr, "stbl_open: %s\n", err), 1;
        size_t i = 0, dev = 0, host = 0;
        for (const V1Alloc &a : v1_allocs()) {
            printf("alloc %d %zu %c %zu\n", pass, i++, a.kind, a.bytes);
            (a.kind == 'h' ? host : dev) += a.bytes;
        }
        printf("pass %d total device %zu host %zu\n", pass, dev, host);
        printf("pass %d resident %.0f\n", pass, m->resident);
        printf("pass %d cache %d slots of %llu bytes\n", pass, m->ec.slots, (unsigned long long)m->ec.slot_bytes);
        printf("pass %d prefill borrows %llu bytes\n", pass, m->lwp ? (unsigned long long)m->lwp->bytes : 0ull);
        fflush(stdout);
        stbl_close(m);
        fprintf(stderr, "load_order: pass %d: %zu allocations\n", pass, i);
    }
    return 0;
}
