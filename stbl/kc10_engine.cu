// Host implementation for STBL_P7C_LAYOUT=10. This object never defines the native engine classes.
#include "core/kc10_reader_view.h"
#include <deque>
#include <cmath>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "core/kc10_layout.h"
#include "core/gdec_api.h"
#include "core/ent_format.h"
#include "kernels.h"
#include "models/glm5_next/kernels.h"
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>

extern "C" __attribute__((visibility("hidden"))) void stbl_kc14_make_tables(const void *, int, uint32_t *);
extern "C" int stbl_kc14_fused(const uint8_t *, const uint32_t *, uint8_t *, const uint8_t *,
                               int, int, int, unsigned, unsigned, unsigned, int, cudaStream_t);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
namespace { int requested_layout10; }  // 1: STBL_P7C_LAYOUT=10; 2: unset, layout 10 where the store takes it (require_store), else as before
extern "C" void stbl_kc10_decide_layout() {
    const char *layout = getenv("STBL_P7C_LAYOUT");
    if (layout && strcmp(layout,"0") && strcmp(layout,"10"))
        throw std::runtime_error("STBL_P7C_LAYOUT must be unset, 0 or 10");
    requested_layout10 = !layout ? 2 : !strcmp(layout, "10");
}

extern "C" int stbl_p7c_layout10() { return requested_layout10; }

namespace kc13 {
namespace {
std::string kc10_base_name(const std::string &p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

bool kc10_slurp(const std::string &path, std::vector<uint8_t> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    uint8_t buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}

[[noreturn]] void kc10_fail(const char *fmt, ...) {  // (a message of its own: no std::string operators beside the originals' callers)
    char b[700];
    va_list ap;
    va_start(ap, fmt);
    int k = snprintf(b, sizeof b, "STBL_GDEC: ");
    vsnprintf(b + k, sizeof b - k, fmt, ap);
    va_end(ap);
    throw std::runtime_error(b);
}

}

namespace { struct Reader; }
struct Landing {
    const stbl_model *model = nullptr;
    Landing *next = nullptr;
    uint8_t *index = nullptr;
    uint64_t bytes = 0, per_file = 0, at[6]{}, stride[6]{};
    bool want_fused = false;
    Reader *reader = nullptr;  // retained until gdec_close joins all decode workers
    ~Landing() { if (index) cudaFree(index); }
};

// Only open, startup lookup and close touch this list. A reader pins its entry until the native thread joins.
namespace {
std::mutex models_lock;
Landing *models;
}
Landing *find(const stbl_model *model) {
    std::lock_guard<std::mutex> lock(models_lock);
    for (auto *s = models; s; s = s->next) if (s->model == model) return s;
    return nullptr;
}

uint64_t index_bytes(const Landing *s) { return s ? s->bytes : 0; }

void require_store(bool eligible) {
    if (requested_layout10 == 2) {  // unset: a store layout 10 cannot take, or STBL_PF_PIECE other than 2048, keeps what it had (no line);
        const char *piece = getenv("STBL_PF_PIECE");  // a missing index falls back to P7 in open, as with =10
        if (!eligible || (piece && *piece && strcmp(piece,"2048"))) requested_layout10 = 0;
        return;
    }
    if (!eligible) kc10_fail("STBL_P7C_LAYOUT=10 requires a GLM x64 store with STBL_GDEC=1 and P7 enabled");
}

Landing *open(stbl_model *model, const Load &s, uint64_t *capacities, uint64_t *offsets, uint64_t &slot, uint64_t fp8_slot) {
    const char *land = getenv("STBL_KC10_LAND");
    if (land && strcmp(land,"1") && strcmp(land,"2"))
        kc10_fail("STBL_KC10_LAND must be 1 (fused) or 2 (two-stage)");
    const char *piece = getenv("STBL_PF_PIECE");
    if (piece && *piece && strcmp(piece,"2048")) kc10_fail("kc10 requires STBL_PF_PIECE=2048 (KiB)");
    std::unique_ptr<Landing> pending(new Landing);
    auto &ix = *pending;
    ix.want_fused = !land || !strcmp(land,"1");  // unset: fused
    if (s.dseg_at.size() > 6) kc10_fail("kc10: too many segments");
    const char *dir = getenv("STBL_P7C_INDEX_DIR");
    const int ns = int(s.dseg_at.size());
    std::vector<uint8_t> manifest;
    if (!kc10_slurp(s.dir+"/entx.manifest",manifest)) kc10_fail("kc10: cannot read entx.manifest");
    const unsigned id = stbl_entx_crc32c(manifest.data(),manifest.size());
    for (int p = 0; p < ns; ++p) {
        int k = 1 << s.seg_lgk[p], rows = s.rows[p];
        auto l = kc10::layout(rows,k,false);
        if (s.dseg_bytes[p] > UINT32_MAX || l.scales_bytes != s.scales[p] || ent::kPiece%(8*k))
            kc10_fail("kc10: incompatible segment %d",p);
        ix.at[p] = ix.per_file;
        ix.stride[p] = rows+4*(l.tiles/8+1);
        ix.per_file += s.experts*ix.stride[p];
    }
    for (size_t f = 0; f < s.paths.size(); ++f) {
        const std::string name = kc10_base_name(s.paths[f]);
        const std::string path = (dir && *dir ? std::string(dir)+"/"+name : s.paths[f]) + ".kc10";
        std::unique_ptr<FILE, decltype(&fclose)> in(fopen(path.c_str(),"rb"), fclose);
        if (!in) {
            const int err = errno;
            if (err != ENOENT) kc10_fail("kc10: open %s: %s",path.c_str(),strerror(err));
            fprintf(stderr,"kc10: missing %s; falling back to P7 for this model\n",path.c_str());
            return 0;
        }
        struct stat statbuf{};
        if (fstat(fileno(in.get()),&statbuf)) kc10_fail("kc10: stat %s: %s",path.c_str(),strerror(errno));
        if (uint64_t(statbuf.st_size) != 20+ix.per_file)
            kc10_fail("kc10: size %s: got %lld expected %llu",path.c_str(),(long long)statbuf.st_size,(unsigned long long)(20+ix.per_file));
        std::vector<uint8_t> bytes(20+ix.per_file);
        if (fread(bytes.data(),1,bytes.size(),in.get()) != bytes.size())
            kc10_fail("kc10: read %s: %s",path.c_str(),ferror(in.get()) ? strerror(errno) : "unexpected EOF");
        uint32_t hdr[3];
        memcpy(hdr,bytes.data()+8,12);
        const uint8_t *data = bytes.data()+20;
        if (memcmp(bytes.data(),"KC10IDX1",8) || hdr[0] != id || hdr[1] != stbl_entx_crc32c(name.data(),name.size()) ||
            hdr[2] != stbl_entx_crc32c(data,ix.per_file)) kc10_fail("kc10: index identity/CRC: %s",name.c_str());
        for (int p = 0; p < ns; ++p) {
            int rows = s.rows[p];
            for (uint64_t e = 0; e < s.experts; ++e) {
                const uint8_t *rec = data+ix.at[p]+e*ix.stride[p];
                for (int r = 0; r < rows; ++r)
                    if (rec[r] > 64 || rec[r]%8) kc10_fail("kc10: %s segment %d expert %llu row %d base %u",name.c_str(),p,(unsigned long long)e,r,rec[r]);
                uint32_t prev = 0;
                for (uint64_t off = rows; off < ix.stride[p]; off+=4) {
                    uint32_t cur;
                    memcpy(&cur,rec+off,4);
                    if ((off == unsigned(rows) && cur) || cur < prev || cur-prev > 1024)
                        kc10_fail("kc10: bad group offset in %s segment %d expert %llu",name.c_str(),p,(unsigned long long)e);
                    prev = cur;
                }
                capacities[p] = std::max<uint64_t>(capacities[p],prev);
            }
        }
        if (!ix.index) CK(cudaMalloc(&ix.index,s.paths.size()*ix.per_file));
        CK(cudaMemcpy(ix.index+f*ix.per_file,data,ix.per_file,cudaMemcpyHostToDevice));
    }
    uint64_t at = 0;
    for (int p = 0; p < ns; ++p) {
        offsets[p] = at;
        auto l = kc10::layout(s.rows[p], 1 << s.seg_lgk[p], false);
        at += (l.side + capacities[p] + 8 + 255) & ~uint64_t(255);
    }
    slot = (at + 4095) & ~uint64_t(4095);
    ix.bytes = ix.per_file * s.paths.size();
    fprintf(stderr,"STBL_P7C_LAYOUT=10 slot %llu FP8 %llu landing index %llu bytes\n",
            (unsigned long long)slot,(unsigned long long)fp8_slot,(unsigned long long)ix.bytes);
    for (int p = 0; p < ns; ++p) fprintf(stderr,"kc10 segment %d max side %llu bytes\n",p,(unsigned long long)capacities[p]);
    std::lock_guard<std::mutex> lock(models_lock);
    ix.model = model;
    ix.next = models;
    models = pending.release();
    return models;
}

int budget(int slots, bool fixed, int topk, uint64_t expert_bytes, uint64_t index) {
    if (!index) return slots;
    // MemAvailable already sees the allocation. Only explicit budgets need subtraction.
    const char *mx = getenv("STBL_CACHE_MAX_GIB");
    if (fixed) slots -= int((index + expert_bytes - 1) / expert_bytes);
    else if (mx && atof(mx) > 0) {
        const int64_t net = int64_t(atof(mx)*(1LL<<30)) - int64_t(index);
        slots = std::min(slots,int(std::max<int64_t>(0,net)/expert_bytes));
    }
    if (slots < topk) throw std::runtime_error("kc10: index and top-k slots exceed cache budget");
    fprintf(stderr,"kc10 budget: slots %d slot %llu index %llu total %llu bytes\n",slots,
            (unsigned long long)expert_bytes,(unsigned long long)index,(unsigned long long)(slots*expert_bytes+index));
    return slots;
}

void gemv(const void *const *w, const int *nc, const float *const *x, float *const *y,
          int n, int rows, int k, cudaStream_t stream) {
    if (!stbl_gemv_fp8b_cols_kc10(w,nc,x,y,n,rows,k,1,stream))
        throw std::runtime_error("kc10: GEMV shape or column count");
}
#include "models/glm5_next/batch_p7.cuh"
} // namespace kc13

namespace kc13 {
namespace {
constexpr uint64_t kAlign = ent::kAlign, kScaleAt = ent::kPiece + 2*kAlign, entx_kSub = 1u << 16;
int64_t ent_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct EntBuf {  // the decode of one reader buffer's piece
    uint8_t *dec = nullptr;  // pinned, the decoded piece
    const uint8_t *src = nullptr;
    ent::PieceHdr h{};
    std::atomic<int> left{0};  // work items not done
    bool bad = false;
    bool demand = false;                         // STBL_ENT_STATS: a demand read's piece
    int64_t t_read = 0;                          // STBL_ENT_STATS: ns, steady clock: read done (the reader)
    std::atomic<int64_t> t_start{0}, t_end{0};  // STBL_ENT_STATS: first work item taken, last one done (the decode threads)
    const std::atomic<int> *job = nullptr;                  // a prefetch piece's job (the decode order: its layer routed it), else none
};

struct GdecWork {  // a work item of the copied decode threads (EntWork's twin, a type of its own)
    EntBuf *b;
    int sb0, sb1;
    uint32_t nr;  // the x64 piece's rows a sub-block
};

struct GdecBuf {  // per reader buffer
    bool gpu = false, dem = false;  // taken by the GPU (state 6, then 2); a demand piece
    int64_t t_read = 0, t_launch = 0, t_need = 0;  // steady-clock ns: read done, launched, its layer seen to have routed it (prefetch)
    const uint8_t *din = nullptr;                  // the stage as the GPU addresses it
    const std::atomic<int> *left = nullptr;        // a demand read's batch (its UrWait::left)
    const std::atomic<int> *job = nullptr;                    // a prefetch piece's job (the slack histogram)
    uint32_t nr = 0, lgk = 0, table = 0;
    // the third version's
    int cls = -1, dest = 0;            // stbl_gdec_route's class (-1: not routed) and side
    double base = 0, qms = 0, pen = 0;  // its estimates (ms): the GPU's before the ratio, the CPU's queue part, the overlap's cost
    const uint8_t *ddec = nullptr;      // STBL_GDEC_P7: the decode buffer (EntBuf::dec) as the GPU addresses it
};

struct GdecBatch {  // a batch of demand pieces (one UrWait): its reads and landings
    const std::atomic<int> *left = nullptr;
    int64_t t_first = 0, t_last = 0;
    int ngpu = 0, ncpu = 0;
};


struct GdecEnt : EntFields { stbl_model *native; };
struct GdecStore : StoreFields {
    GdecEnt *ent;
    Landing *landing;
    std::deque<GdecWork> q, qd;
    GdecBatch bat[64]{};
    // The baseline entropy context is opaque. Borrow only its public stream count;
    // the fused path owns its augmented tables and equally low priority streams.
    uint32_t *fused_gt = nullptr;
    cudaStream_t fused_streams[32]{};
    int fused_count = 0, fused_next = 0;
    EntBuf *buf = nullptr;
    GdecBuf *gb = nullptr;
    int nbuf = 0;
    void release_fused() {
        for (auto &st : fused_streams) if (st) { cudaStreamDestroy(st); st = nullptr; }
        if (fused_gt) cudaFree(fused_gt);
        fused_gt = nullptr;
        fused_count = 0;
    }
    ~GdecStore() {
        release_fused();
        for (int i = 0; i < nbuf; ++i) if (buf[i].dec) cudaFreeHost(buf[i].dec);
        delete[] buf;
        delete[] gb;
    }
};
struct Uring : RingFields {
    struct Buf {
        uint8_t *stage = nullptr;
        cudaStream_t st = nullptr;
        cudaEvent_t ev = nullptr;
        int state = 0, reads = 0;  // reads still in flight
        uint64_t got = 0;          // bytes its reads returned (stbl_io_bytes)
        bool bad = false;
        uint64_t need[6] = {};  // bytes each read must return (STBL_DIRECT_SLOT: up to 6 reads per piece)
        uint8_t *fdst[4] = {};  // STBL_DIRECT_SLOT: the unaligned head / tail bytes, read into the stage and copied by the CPU
        const uint8_t *fsrc[4] = {};
        uint32_t flen[4] = {};
        int nf = 0;
        const uint8_t *src[2] = {};
        UrReq rq;
    };
    std::vector<Buf> b;
};
struct Reader : ModelFields {
    stbl_model *native;
    GdecEnt metadata;
    GdecStore store;
    Uring ring;
    GdecStore *gdec = &store;
    Uring *ur = &ring;
    Reader(stbl_model *m, Landing &landing, EntFields e, StoreFields g, RingFields u, ModelFields p)
        : ModelFields(p), native(m), metadata{e,m}, store{g,&metadata,&landing}, ring{u} {}
};
#include "core/kc11_reader.cuh"
} // namespace

// All allocation is before the reader accepts its first piece. A setup error
// leaves the already-initialized two-stage route available for the whole model.
static void prepare_fused(GdecStore &g) {
    if (!g.landing->want_fused || !g.mode || !g.dev || g.ent->S != 64) return;
    for (auto lgk : g.ent->seg_lgk) if (lgk != 11 && lgk != 12) {
        fputs("kc10: unsupported x64 segment width; using two-stage landing\n",stderr);
        return;
    }
    int nsm, tpb, sms, ns, lo = 0, hi = 0;
    stbl_gdec_info(g.dev,&nsm,&tpb,&sms,&ns);
    if (ns < 1 || ns > 32 || g.ent->ntab <= 0) return;
    const size_t words = size_t(g.ent->ntab)*2048;
    std::unique_ptr<uint32_t[]> host(new (std::nothrow) uint32_t[words]);
    if (!host) { fputs("kc10: fused table allocation failed; using two-stage landing\n",stderr); return; }
    stbl_kc14_make_tables(g.ent->tables,g.ent->ntab,host.get());
    cudaError_t e = cudaDeviceGetStreamPriorityRange(&lo,&hi);
    for (int i = 0; !e && i < ns; ++i) e = cudaStreamCreateWithPriority(&g.fused_streams[i],cudaStreamNonBlocking,lo);
    if (!e) e = cudaMalloc(&g.fused_gt,words*sizeof(uint32_t));
    if (!e) e = cudaMemcpy(g.fused_gt,host.get(),words*sizeof(uint32_t),cudaMemcpyHostToDevice);
    if (e) {
        fprintf(stderr,"kc10: fused setup failed (%s); using two-stage landing\n",cudaGetErrorString(e));
        g.release_fused();
        return;
    }
    g.fused_count = ns;
    fprintf(stderr,"kc10: fused x64 landing ready, %d low-priority streams, %zu table bytes\n",ns,words*sizeof(uint32_t));
}

void run(stbl_model *m, Landing &landing, EntFields e, StoreFields g, RingFields u, ModelFields p, size_t n) {
    auto *r = new Reader(m,landing,e,g,u,p);
    landing.reader = r;  // gdec_close joins the workers before reclaiming this context
    r->ring.b.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto &b = r->ring.b[i];
        bind_buffer(m,i,b.stage,b.st,b.ev,b.rq.native);
    }
    prepare_fused(r->store);
    kc11_uring_loop(r);
}
void close(const stbl_model *model) {
    Landing *s;
    {
        std::lock_guard<std::mutex> lock(models_lock);
        Landing **link = &models;
        while (*link && (*link)->model != model) link = &(*link)->next;
        if (!(s = *link)) return;
        *link = s->next;
    }
    delete s->reader;
    delete s;
}
} // namespace kc13
