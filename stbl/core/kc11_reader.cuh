// Only the x64 reader selected at thread creation for kc10 calls these hooks.
int gdec_kc11_pack(GdecStore &g, const Piece &pc, const uint8_t *src, int max_blocks, cudaStream_t st) {
    uint8_t *mb;
    uint32_t first;
    const int p = gdec_p7_place(g,pc,mb,first);
    const auto &s = *g.ent;
    const auto &ix = *static_cast<const GdecAllocation &>(g).landing;
    const int f = pc.fd >= 0 && size_t(pc.fd) < s.fd2file.size() ? s.fd2file[pc.fd] : -1;
    uint64_t e = pc.off/s.stride;
    if (f < 0 || size_t(f) >= s.paths.size() || e >= s.experts) gdec_fail("kc10: piece outside index");
    return stbl_kc11_pack(src,mb,ix.index+f*ix.per_file+ix.at[p]+e*ix.stride[p],g.p7_rows[p],1<<s.seg_lgk[p],
                          first,pc.bytes,g.p7_ecap[p],max_blocks,st);
}

int kc11_land(stbl_model *m, const Uring::Buf &bf) {
    auto &g = *m->gdec;
    const int i = int(&bf-m->ur->b.data());
    const Piece &pc = bf.rq.pc;
    bool raw = bf.src[0] != g.buf[i].dec;
    const uint8_t *src = raw ? stbl_gdec_devptr(bf.stage) : g.gb[i].ddec;
    if (raw && src) src += bf.src[0]-bf.stage;
    int e = gdec_kc11_pack(g,pc,src,g.sms,bf.st);
    if (!e && pc.sbytes) e = cudaMemcpyAsync(pc.sdst,bf.src[1],pc.sbytes,cudaMemcpyHostToDevice,bf.st);
    if (e) gdec_fail("kc10: CPU landing: %s",cudaGetErrorString((cudaError_t)e));
    if (raw) ++g.n_p7_raw; else ++g.n_p7_pack;
    return 0;
}

void kc11_launch(stbl_model *m, GdecStore &g, int64_t now, int ov) {
    Uring &u = *m->ur;
    int idx[64], n = 0;
    for (int i = 0; i < (int)u.b.size() && n < 64; i++)
        if (u.b[i].state == 6 && g.gb[i].gpu && !g.gb[i].t_launch && (g.gb[i].dest == 2) == !!ov) idx[n++] = i;
    if (!n) return;
    const uint8_t *in[64];
    uint8_t *out[64], lgk[64];
    uint32_t tab[64];
    for (int k = 0; k < n; k++) {
        const Uring::Buf &bf = u.b[idx[k]];
        const GdecBuf &x = g.gb[idx[k]];
        in[k] = x.din + (bf.src[0] - bf.stage), out[k] = const_cast<uint8_t *>(x.ddec), tab[k] = x.table, lgk[k] = (uint8_t)x.lgk;
        if (!out[k]) gdec_fail("kc10: unmapped GPU decode buffer %d",idx[k]);
    }
    void *st = nullptr;
    int e;
    // Each reader buffer owns its mapped decode scratch until its landing event.
    e = stbl_gdec_launch(g.dev,n,in,out,tab,lgk,ov,&st);
    const int cap = ov && g.ov.sms[g.ov.pick] > 0 ? g.ov.sms[g.ov.pick] : g.sms;
    for (int j = 0; !e && j < n; ++j) e = gdec_kc11_pack(g,u.b[idx[j]].rq.pc,out[j],cap,(cudaStream_t)st);
    if (!e) g.n_p7_gpu += n;
    for (int k = 0; k < n && !e; k++) {
        const Piece &pc = u.b[idx[k]].rq.pc;
        if (pc.sbytes) e = cudaMemcpyAsync(pc.sdst, pc.shost, pc.sbytes, cudaMemcpyHostToDevice, (cudaStream_t)st);  // resident companion scales
        if (!e) e = cudaEventRecord(u.b[idx[k]].ev, (cudaStream_t)st);
    }
    if (e) gdec_fail("kc10: GPU landing: %s",cudaGetErrorString((cudaError_t)e));
    for (int k = 0; k < n; k++) u.b[idx[k]].state = 2, g.gb[idx[k]].t_launch = now, gdec_h(g, 0, now - g.gb[idx[k]].t_read);
    g.n_launches++, g.n_launched += n;
}

bool kc11_back(stbl_model *m, const Piece &pc, uint8_t *out) {
    auto &g = *m->gdec;
    uint8_t *mb;
    uint32_t first;
    int p = gdec_p7_place(g,pc,mb,first);
    return !stbl_kc11_back(mb,out,g.p7_rows[p],1<<g.ent->seg_lgk[p],first,pc.bytes);
}

void kc11_cache_check(stbl_model *, const Piece &, const uint8_t *, const EntBuf *);
#define gdec_take kc11_take
#define gdec_take3 kc11_take3
#define gdec_versus_cpu kc11_versus_cpu
#define gdec_pump kc11_pump
#define gdec_launch kc11_launch
#define gdec_uring_loop kc11_uring_loop
// A distinct callable keeps the kc10 worker-thread constructor from changing
// the inlining decision for the original reader's std::thread specialization.
#define gdec_worker [](GdecStore *store, int cpu) { gdec_worker(store, cpu); }
#define gdec_bufs kc11_bufs
#define gdec_land kc11_land
#define gdec_cache_check kc11_cache_check
#define gdec_p7_back kc11_back
#define gdec_done kc11_done
#define STBL_KC11_READER
#include "gdec_reader.cuh"
#undef STBL_KC11_READER
#undef gdec_done
#undef gdec_p7_back
#undef gdec_cache_check
#undef gdec_land
#undef gdec_bufs
#undef gdec_worker
#undef gdec_uring_loop
#undef gdec_launch
#undef gdec_pump
#undef gdec_versus_cpu
#undef gdec_take3
#undef gdec_take
