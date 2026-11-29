// STBL_GDEC, second version: STBL_ENT's x64 layout (an interleaved dense-cursor form, core/entx_format.h: 64 code streams a
// sub-block, 2048 a piece) read from a directory of its own, decoded by the CPU decode threads, and with STBL_GDEC=1 the demand
// pieces that arrive while the main stream is idle decoded on the GPU (stbl/gdec.cu) straight into their cache slots (design:
// notes scripts/glm/gdec-1127/计划-第二版-2026-11-27.md). Default off: a directory with ent.manifest (the drive's format as
// written by stbl/entconv.cpp) loads through ent_open as before and none of this runs; STBL_GDEC=1 on it prints that it needs an
// x64 directory and stays off.
//   STBL_ENT=DIR          DIR holds entx.manifest (first line "stbl-entx 1", "layout x64"; stblarge's entxconv writes it) and no
//                         ent.manifest: the x64 layout (the format comes from the directory, not from a switch)
//   STBL_GDEC=1           the GPU decodes demand pieces (a demand read's, a promoted prefetch's) while the main stream is idle
//   STBL_GDEC_TPB=N       threads a block, 256 / 512 / 1024 (default: the load's self-test)
//   STBL_GDEC_SMS=N       blocks (SMs) a launch at most (default: the load's self-test among SMs / 4, / 2, all)
//   STBL_GDEC_STREAMS=N   decode streams, launches go round them (default 8)
//   STBL_GDEC_HOLD=N      pieces the GPU holds at most (default 32): further ones go to the CPU; the reader gets N more buffers
//   STBL_GDEC_BIAS=F      a demand piece goes to the GPU when its estimated landing there <= F x the CPU's (default 1; <= 0: always
//                         while the main stream is idle). The estimates come from the load's self-tests (the GPU's launch of 1 and
//                         of kL pieces, the CPU decode of a piece on the decode CPUs), not from constants of a machine.
// Third version (STBL_GDEC=1; notes scripts/glm/gdec-1127/计划-第三版-2026-11-27.md): prefetch pieces too, every coded piece read to the
// CPU, to the GPU while the main stream is idle or to the GPU beside the compute by stbl_gdec_route (stbl/gdec.cu): the least lateness
// (its landing against when it is needed) plus the overlap's cost to the compute, from the self-tests and online estimates.
//   STBL_GDEC_PF=0        the second version's split instead (demand pieces only, its estimate, no spin)
//   STBL_GDEC_OV_SMS=N    SMs a launch beside the compute (default: the load's overlap self-test among SMs / 8, / 4, / 2)
//   STBL_GDEC_SPIN_US=N   a decode thread spins this long for work before it sleeps (default: 4 x the load's wake-up median, at
//                         most 500; 0: never)
// Fourth version (STBL_GDEC=1; notes scripts/glm/gdec-1127/计划-第四版-2026-11-27.md): stbl_gdec_route4's split by online quantiles,
// pieces read while the main stream is busy to the CPU, some decode threads waiting awake.
//   STBL_GDEC_SPLIT=3     the third version's split, estimates and spin instead (the GPU beside the compute as it chose)
//   STBL_GDEC_AWAKE=N     N decode threads wait awake (ldaxr + wfe on the queue count, stbl/gdec_cpu.cpp); 0: none; default: the
//                         reader keeps it at ceil(p90 of the decode threads busy at once) + 1, at most the decode threads
//   STBL_GDEC_AWAKE_WFE=0 they poll with yield instead of wfe
//   STBL_GDEC_OV=1        the GPU beside the compute may take pieces (default: the CPU takes them; no overlap self-test)
//   STBL_GDEC_CPU_MIN=F   the CPU takes the piece while its sliding share of the pieces the GPU could take is below F (default 0)
//   STBL_GDEC_XDEC=1      the decode threads use core/entx_fast.h's variant x64 decoder (the same bytes; default the original)
// The x64 directory's store is GdecEnt, EntStore's members as is (and its own after them): m->ent stays nullptr, so ent_open,
// ent_fds, ent_late, ent_close and what they use get no new caller (notes 机理与数据 第七节). The reader (gdec_uring_loop) and
// its helpers are copies of uring_loop_ent's (scripts/gdec/check_gdec_copy.py checks them line for line outside the hooks
// marked GDEC; "//G " lines are the original lines a hook replaces), chosen by uring_open when m->gdec is set. ent's inline
// functions (headers, decode, tables, CRC32C) are reached through stbl/gdec_cpu.cpp's C functions.
// When the GPU may be asked whether the main stream is idle: only while a demand piece is in the reader (the host waits for it
// in moe(), the drafter or the prefill, none of which captures a CUDA graph: graph_part runs in block_front only) and
// m->capturing is false; querying a stream in capture would invalidate the capture.
// With STBL_CACHE_CHECK=1 every landed piece is compared with the checkpoint, and every GPU piece is also decoded by the CPU
// decoder and compared byte for byte (a difference throws).
// Not a compile unit: stbl/model.cu includes it at its end, after core/ent_store.cu, inside the anonymous namespace.

constexpr uint32_t entx_kSub = 1u << 16;  // entx::kSub (core/entx_format.h): values a decode unit (an x64 sub-block)

struct GdecOrig {  // a segment's codes in the checkpoint (ExpSrc's shard and w; a type of its own: ExpertLayout's copy assignment
    int shard;      // keeps f12_open its one caller, notes 结果-第二版 §2)
    uint64_t w;
};

// Per-store immutable landing index; no per-request or per-slot descriptors.
struct Kc11Store {
    uint8_t *index = nullptr;
    uint64_t per_file = 0, at[kExpSegs] = {}, stride[kExpSegs] = {};
    ~Kc11Store() { if (index) cudaFree(index); }
};

struct GdecEnt {  // EntStore's members as is (those the copies use), then the x64 layout's
    std::string dir, tag;
    int shard0 = 0;
    std::vector<std::string> paths;
    std::vector<int16_t> fd2file;  // (int16_t: a type of its own beside ent_fds's std::vector<int>)
    std::unique_ptr<std::vector<uint32_t>[]> len;  // per derived file (an array: no member of vector<vector<u32>>, which ent_open uses)
    std::unique_ptr<GdecOrig[]> orig;              // [derived file][segment][expert] (gdec_orig)
    std::vector<uint64_t> dseg_at, dseg_bytes;
    uint64_t stride = 0, disk_bytes = 0, experts = 0;
    std::vector<int16_t> cpus;  // (int16_t: as fd2file)
    int items = 6;
    std::atomic<uint64_t> n_dec{0}, n_raw{0}, busy_ns{0}, n_bad{0};
    bool stats = false;
    uint64_t hist[2][4][24] = {}, qlen[64] = {}, full_wait = 0, full_polls = 0, full_polls_all = 0;
    bool prio = true;
    std::atomic<uint64_t> n_late{0};
    double need_gbps = 0, core_gbps = 0, test_ms = 0;
    // the x64 layout's
    ent::Table *tables = nullptr;  // ntab (stbl_entx_build_table)
    int ntab = 0, sample = 0;
    uint32_t S = 64;
    std::vector<uint32_t> seg_nr, seg_lgk;  // per segment: rows a sub-block (the decoder's nr), log2 of the row length
    std::string picks;
    std::unique_ptr<Kc11Store> kc11;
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
    const PfJob *job = nullptr;                    // a prefetch piece's job (the slack histogram)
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

struct GdecStore {
    GdecEnt *ent = nullptr;
    void *dev = nullptr;  // stbl/gdec.cu's context
    int mode = 0, tpb = 0, sms = 0, nsm = 0, nstreams = 0, hold = 0, kl = 0;
    double bias = 1, tg1 = 0, tgp = 0, tc = 0, load_ms = 0;  // ms: the GPU's 1-piece launch, a piece more; a piece on a decode CPU
    GdecTest test{};
    bool off = false;  // the GPU path stopped (no device address of a stage, a failed launch): every piece to the CPU
    // the copied decode threads (gdec_worker), their queues and the reader's buffers' decode state
    EntBuf *buf = nullptr;
    int nbuf = 0;
    GdecBuf *gb = nullptr;
    std::thread *th = nullptr;
    int nth = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<GdecWork> q, qd;
    bool stop = false;
    // the reader thread's
    int held = 0, held_max = 0, cpu_busy = 0;
    uint64_t n_dem_gpu = 0, n_dem_cpu = 0, n_pf_cpu = 0, n_launches = 0, n_launched = 0, n_fail = 0, n_late = 0;
    uint64_t rej[7] = {};  // demand pieces not to the GPU: main stream busy, capture, the CPU first, held full, scales, shape, off
    uint64_t hist[9][24] = {};  // log2 us (gdec_close names them)
    GdecBatch bat[64];
    uint64_t n_bat = 0, n_bat_untracked = 0, bat_gpu = 0, bat_all = 0;
    uint64_t pf_need0 = 0, pf_unneeded = 0;  // prefetch pieces: already routed when read; landed before their layer routed them
    int64_t t_ov = 0, ov_busy = 0, ov_idle = 0, ov_unknown = 0;  // the GPU's pieces in flight: the main stream busy / idle / not asked
    uint64_t cc_n = 0;
    // the third version's (pf: STBL_GDEC=1 without STBL_GDEC_PF=0)
    bool pf = false;
    GdecRoute rt{};
    GdecOvTest ov{};
    int64_t spin_ns = 0;
    double wake_us = 0;
    std::atomic<int> nq{0};  // the copied decode threads' queued work items (their spin watches it)
    std::atomic<uint64_t> n_spin_hit{0}, n_spin_sleep{0};
    uint64_t n_pf_gpu = 0, n_route[3][3] = {}, pf_late[3] = {}, pf_early[3] = {};  // [side][class]; per side: routed before / after landing
    uint64_t h3[7][24] = {};                                                     // log2 us (gdec_close names them)
    double ov_kernel_ms = 0, ov_pen_ms = 0;  // the GPU's pieces beside the compute: launch -> landed; their estimated cost
    // the fourth version's (v4: pf without STBL_GDEC_SPLIT=3)
    bool v4 = false, aw_on = false, aw_auto = false, xdec = false;
    GdecRoute4 r4{};
    GdecAwake aw{};
    GdecQ busy{};                                // decode threads busy at once, sampled by the reader (aw_auto)
    int64_t t_busy = 0, t_want = 0;              // the last sample; the last update of aw.want
    uint64_t n_want = 0, sum_want = 0;           // updates of aw.want and their sum (its mean)
    double awake_us = 0;                         // the load's awake reaction (stbl_gdec_awake_us)
    int aw_max = 0;                              // awake threads at most: the decode threads pinned to the decode group's CPUs
    // STBL_GDEC_P7's (gdec_p7_open): per segment its rows, companion scale bytes and escape capacity; the landings' counts
    bool p7 = false;
    uint32_t p7_rows[kExpSegs] = {};
    uint64_t p7_cs[kExpSegs] = {}, p7_ecap[kExpSegs] = {}, p7_slot = 0, p7_fp8_slot = 0;
    double p7_scan_s = 0;
    uint64_t n_p7_pack = 0, n_p7_gpu = 0, n_p7_fail = 0;
    int p7_nraw = 0;                                         // pieces stored as is (no x64 headers): file, piece, escapes before
    std::unique_ptr<int[]> p7_raw_f;
    std::unique_ptr<uint32_t[]> p7_raw_idx, p7_raw_esc0;
    uint64_t n_p7_raw = 0;
};

bool gdec_start(stbl_model *m, GdecStore &g, int i, const Uring::Buf &bf);
void gdec_cache_check(stbl_model *m, const Piece &pc, const uint8_t *coded, const EntBuf *x);

[[noreturn]] void gdec_fail(const char *fmt, ...) {  // (a message of its own: no std::string operators beside the originals' callers)
    char b[700];
    va_list ap;
    va_start(ap, fmt);
    int k = snprintf(b, sizeof b, "STBL_GDEC: ");
    vsnprintf(b + k, sizeof b - k, fmt, ap);
    va_end(ap);
    throw std::runtime_error(b);
}

void gdec_h(GdecStore &g, int k, int64_t ns) {
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    g.hist[k][b]++;
}

void gdec_h3(GdecStore &g, int k, int64_t ns) {  // (the third version's rows)
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    g.h3[k][b]++;
}

// The segment of a piece of a derived file (its offset in the expert) and its rows a sub-block.
int gdec_seg(const GdecEnt &s, uint64_t off) {
    const uint64_t rem = off % s.stride;
    int p = 0;
    while (p + 1 < (int)s.dseg_at.size() && s.dseg_at[p + 1] <= rem) p++;
    return p;
}

// Derived file fi's segment p of expert e in the checkpoint.
const GdecOrig &gdec_orig(const GdecEnt &s, int fi, int p, uint64_t e) { return s.orig[((size_t)fi * s.dseg_at.size() + p) * s.experts + e]; }

// ---- the x64 directory: open, read descriptors, the decode threads' rule ------------------------------------------------------

// STBL_ENT's directory when it is an x64 one (entx.manifest and no ent.manifest), else "" (ent_open then runs as before).
std::string gdec_xdir(const std::string &ckpt) {
    const char *v = getenv("STBL_ENT");
    if (!v || !v[0] || !strcmp(v, "0")) return std::string();
    char d[4096], p[4200];
    if (strcmp(v, "1")) snprintf(d, sizeof d, "%s", v);
    else snprintf(d, sizeof d, "%s.ent", ckpt.c_str());
    struct stat st;
    snprintf(p, sizeof p, "%s/entx.manifest", d);
    const bool x = !stat(p, &st);
    snprintf(p, sizeof p, "%s/ent.manifest", d);
    return x && stat(p, &st) ? std::string(d) : std::string();
}

struct GdecLay {
    int L = 0, ord = 0;
    std::string file;
};
struct GdecSrc {
    int L = 0, p = 0, e = 0;
    std::string shard;
    uint64_t off = 0;
};

// The load's first step for an x64 directory (where ent_open runs otherwise): the manifest checked as ent_open checks
// ent.manifest (the same lines, plus "layout x64" and "source_manifest_crc32c"), the groups' segment tables pointed at the
// derived files, a sample of experts decoded and compared with the checkpoint. Sets m->gdec; false when STBL_ENT does not name an
// x64 directory.
bool gdec_xopen(stbl_model *m, const std::string &ckpt) {
    const std::string dir = gdec_xdir(ckpt);
    if (dir.empty()) return false;
    const char *f12 = getenv("STBL_F12");
    if (f12 && f12[0] && strcmp(f12, "0")) gdec_fail("STBL_ENT and STBL_F12 are both set: one derived expert store a load");
    const char *dc = dir.c_str();
    const StDir &f = m->f;
    std::unique_ptr<GdecEnt> s(new GdecEnt);
    s->dir = dir, s->shard0 = (int)f.paths.size();
    std::vector<GdecLay> lay;
    std::vector<GdecSrc> src;
    uint64_t PE = 0, raw_total = 0, coded_total = 0, disk_total = 0;
    int ns = 0, n_exp = 0, n_str = 0, n_pe = 0, n_segs = 0, n_idx = 0, n_tab = 0, n_tot = 0, n_lay = 0, n_smc = 0;
    std::string idx_crc, tab_crc, layout;
    std::vector<uint64_t> seg_at, seg_b, seg_k;
    for (const std::string &line : derived_identity(m, ckpt, dir, "STBL_ENT", "entx.manifest", "stbl-entx", 1, &s->tag)) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        bool ok = true;
        if (key == "experts") {
            ok = !!(ls >> s->experts) && !n_exp++;
        } else if (key == "expert_stride") {
            ok = !!(ls >> s->stride) && !n_str++;
        } else if (key == "pieces") {
            ok = !!(ls >> PE) && !n_pe++;
        } else if (key == "segs") {
            ok = !!(ls >> ns) && !n_segs++;
        } else if (key == "index_crc32c") {
            ok = !!(ls >> idx_crc) && !n_idx++;
        } else if (key == "tables_crc32c") {
            ok = !!(ls >> tab_crc) && !n_tab++;
        } else if (key == "layout") {
            ok = !!(ls >> layout) && !n_lay++;
        } else if (key == "source_manifest_crc32c") {
            std::string x;
            ok = !!(ls >> x) && !n_smc++;
        } else if (key == "seg") {
            int p;
            std::string pat;
            uint64_t b, r, c, at;
            ok = !!(ls >> p >> pat >> b >> r >> c >> at) && p == (int)seg_at.size() && (c == 2048 || c == 4096) && r * c == b;
            if (ok) seg_at.resize(p + 1), seg_b.resize(p + 1), seg_k.resize(p + 1), seg_at[p] = at, seg_b[p] = b, seg_k[p] = c;
        } else if (key == "layer") {
            GdecLay x;
            ok = !!(ls >> x.L >> x.file >> x.ord) && !x.file.empty() && x.file.find('/') == std::string::npos;
            for (const GdecLay &y : lay) ok = ok && y.L != x.L;
            if (ok) lay.resize(lay.size() + 1), lay.back() = x;
        } else if (key == "src") {
            GdecSrc x;
            ok = !!(ls >> x.L >> x.p >> x.e >> x.shard >> x.off);
            bool known = false;
            for (const GdecLay &y : lay) known |= y.L == x.L;
            ok = ok && known;  // (after its layer)
            if (ok) src.resize(src.size() + 1), src.back() = x;
        } else if (key == "total") {
            ok = !!(ls >> raw_total >> coded_total >> disk_total) && !n_tot++;
        } else {
            gdec_fail("%s: entx.manifest: an unknown line: %.200s", dc, line.c_str());
        }
        if (!ok) gdec_fail("%s: entx.manifest: a bad line (or one twice, or out of order): %.200s", dc, line.c_str());
    }
    if (layout != "x64") gdec_fail("%s: entx.manifest: layout %s (this engine reads x64)", dc, layout.c_str());
    if (!s->experts || !s->stride || !PE || ns <= 0 || (int)seg_at.size() != ns || s->stride != PE * ent::kPiece || !n_tot || idx_crc.empty() ||
        tab_crc.empty() || lay.empty() || !n_smc)
        gdec_fail("%s: entx.manifest incomplete (experts, expert_stride = pieces x 2 MiB, segs and its seg lines, index_crc32c, tables_crc32c, "
                  "source_manifest_crc32c, layers, total)", dc);
    {  // the segments back to back from 0, each whole 2 MiB pieces, filling the stride
        uint64_t at = 0;
        for (int p = 0; p < ns; p++) {
            if (seg_at[p] != at || !seg_b[p] || seg_b[p] % ent::kPiece) gdec_fail("%s: entx.manifest: seg %d does not follow the previous one in whole 2 MiB pieces", dc, p);
            at += seg_b[p];
        }
        if (at != s->stride) gdec_fail("%s: entx.manifest: the segs end at %llu, not at expert_stride %llu", dc, (unsigned long long)at, (unsigned long long)s->stride);
    }
    const int nl = (int)lay.size(), E = (int)s->experts;
    // (int arrays, not std::vector<int>(n, -1): no fill helper of vector<int>, which DsRecipe::load uses)
    std::unique_ptr<int[]> place(new int[nl]);  // layer place -> lay index
    for (int i = 0; i < nl; i++) place[i] = -1;
    for (int i = 0; i < nl; i++) {
        if (lay[i].ord < 0 || lay[i].ord >= nl || place[lay[i].ord] >= 0) gdec_fail("%s: entx.manifest: layer %d's place is another layer's, or out of range", dc, lay[i].L);
        for (int j = 0; j < i; j++)
            if (lay[j].file == lay[i].file) gdec_fail("%s: entx.manifest: layer %d's file is layer %d's", dc, lay[i].L, lay[j].L);
        place[lay[i].ord] = i;
    }
    // every (layer, seg, expert) one src: dense by (place, seg, expert)
    std::unique_ptr<int[]> sat(new int[(size_t)nl * ns * E]);
    for (size_t k = 0; k < (size_t)nl * ns * E; k++) sat[k] = -1;
    for (size_t k = 0; k < src.size(); k++) {
        const GdecSrc &x = src[k];
        int li = 0;
        while (lay[li].L != x.L) li++;
        if (x.p < 0 || x.p >= ns || x.e < 0 || x.e >= E) gdec_fail("%s: entx.manifest: a src out of range (segment or expert)", dc);
        int &at = sat[((size_t)lay[li].ord * ns + x.p) * E + x.e];
        if (at >= 0) gdec_fail("%s: entx.manifest: src %d %d %d twice", dc, x.L, x.p, x.e);
        at = (int)k;
    }
    if (src.size() != (size_t)nl * ns * E) gdec_fail("%s: entx.manifest: %zu src lines, not one for each of %d layers x %d segs x %d experts", dc, src.size(), nl, ns, E);
    // the code tables and the index: their CRC32C the manifest's, every table a code, every index entry a piece as is or a coded
    // piece, and the total line their sums
    std::vector<uint8_t> lens, idx;
    char path[4200];
    snprintf(path, sizeof path, "%s/tables.bin", dc);
    if (!dvs::slurp(std::string(path), lens) || lens.size() != (size_t)nl * ns * 16) gdec_fail("%s: tables.bin missing or of another size", dc);
    char crc[16];
    snprintf(crc, sizeof crc, "%08x", stbl_entx_crc32c(lens.data(), lens.size()));
    if (tab_crc != crc) gdec_fail("%s: tables.bin is not the one entx.manifest names (CRC32C)", dc);
    s->ntab = (int)(lens.size() / 16);
    s->tables = new ent::Table[s->ntab];
    for (int i = 0; i < s->ntab; i++)
        if (!stbl_entx_build_table(lens.data() + 16 * i, &s->tables[i])) gdec_fail("%s: code table %d is not a code", dc, i);
    snprintf(path, sizeof path, "%s/index.bin", dc);
    if (!dvs::slurp(std::string(path), idx) || idx.size() != (size_t)nl * E * PE * 16) gdec_fail("%s: index.bin missing or of another size", dc);
    snprintf(crc, sizeof crc, "%08x", stbl_entx_crc32c(idx.data(), idx.size()));
    if (idx_crc != crc) gdec_fail("%s: index.bin is not the one entx.manifest names (CRC32C)", dc);
    {
        uint64_t coded = 0, disk = 0;
        for (uint64_t k = 0; k < idx.size() / 16; k++) {
            uint32_t e4[4];
            memcpy(e4, idx.data() + k * 16, 16);
            if (e4[1] > 1 || (e4[1] ? e4[0] != ent::kPiece : e4[0] < sizeof(ent::PieceHdr) || e4[0] > ent::kPiece - 4096))
                gdec_fail("%s: index.bin: entry %llu is neither a piece as is (2 MiB) nor a coded piece (below 2 MiB - 4 KiB)", dc, (unsigned long long)k);
            coded += e4[0], disk += ((uint64_t)e4[0] + 4095) / 4096 * 4096;
        }
        if (raw_total != s->stride * s->experts * nl || coded_total != coded || disk_total != disk)
            gdec_fail("%s: the total line (%llu / %llu / %llu) is not the layers' %llu / %llu / %llu", dc, (unsigned long long)raw_total,
                      (unsigned long long)coded_total, (unsigned long long)disk_total, (unsigned long long)(s->stride * s->experts * nl),
                      (unsigned long long)coded, (unsigned long long)disk);
    }
    s->S = 64;
    s->dseg_at.resize(ns), s->dseg_bytes.resize(ns), s->seg_nr.resize(ns), s->seg_lgk.resize(ns);
    for (int p = 0; p < ns; p++)
        s->dseg_at[p] = seg_at[p], s->dseg_bytes[p] = seg_b[p], s->seg_nr[p] = (uint32_t)(entx_kSub / seg_k[p]), s->seg_lgk[p] = seg_k[p] == 4096 ? 12 : 11;
    // every expert group read from the drive: the manifest layer whose sources are its segment table's, then the derived file
    std::unique_ptr<int[]> used(new int[nl]);  // manifest layer -> expert group
    for (int i = 0; i < nl; i++) used[i] = -1;
    int groups = 0;
    for (size_t gi = 0; gi < m->xg.size(); gi++) {
        const ExpertGroup &xg = m->xg[gi];
        if (xg.resident || !xg.xs || !xg.xs->nseg) continue;
        if (xg.xs->nseg != ns || xg.experts != E) gdec_fail("%s: expert group %zu: another number of segments or experts than the manifest's", dc, gi);
        groups++;
    }
    s->len.reset(new std::vector<uint32_t>[groups]), s->paths.resize(groups), s->orig.reset(new GdecOrig[(size_t)groups * ns * E]);
    std::unique_ptr<int[]> ford(new int[groups]);  // per derived file: its layer's place in index.bin
    groups = 0;
    for (size_t gi = 0; gi < m->xg.size(); gi++) {
        const ExpertGroup &xg = m->xg[gi];
        if (xg.resident || !xg.xs || !xg.xs->nseg) continue;
        ExpertLayout &xs = const_cast<ExpertLayout &>(*xg.xs);  // the layer's (or the drafter's) own table, rewritten in place
        int found = -1;
        for (int li = 0; li < nl; li++) {
            const GdecSrc &x = src[sat[((size_t)lay[li].ord * ns) * E]];
            if (x.shard == dvs::base_name(f.paths[xs.src[0][0].shard]) && x.off == xs.src[0][0].w) found = li;
        }
        if (found < 0) gdec_fail("%s: expert group %zu: its experts are not in entx.manifest", dc, gi);
        if (used[found] >= 0) gdec_fail("%s: expert group %zu: a manifest layer read by two expert groups", dc, gi);
        used[found] = (int)gi;
        const int ord = lay[found].ord;
        for (int p = 0; p < ns; p++) {
            const ExpSeg &sg = xs.seg[p];
            if (sg.sdiv || sg.bytes != seg_b[p]) gdec_fail("%s: expert group %zu: segment %d is not the manifest's (bytes, or scales read with the codes)", dc, gi, p);
            for (int e = 0; e < E; e++) {
                const GdecSrc &x = src[sat[((size_t)ord * ns + p) * E + e]];
                if (x.shard != dvs::base_name(f.paths[xs.src[p][e].shard]) || x.off != xs.src[p][e].w)
                    gdec_fail("%s: expert group %zu: expert %d segment %d is not at the manifest's source", dc, gi, e, p);
            }
        }
        snprintf(path, sizeof path, "%s/%s", dc, lay[found].file.c_str());
        struct stat st;
        if (stat(path, &st) || (uint64_t)st.st_size != s->experts * s->stride) gdec_fail("%s: expert group %zu: %s missing or not %llu bytes", dc, gi, path, (unsigned long long)(s->experts * s->stride));
        std::vector<uint32_t> &ln = s->len[groups];
        ln.resize(s->experts * PE);
        uint64_t sum = 0;
        for (uint64_t k = 0; k < ln.size(); k++) {
            uint32_t e4[4];
            memcpy(e4, idx.data() + ((uint64_t)ord * s->experts * PE + k) * 16, 16);
            ln[k] = e4[0] | (e4[1] & 1 ? 0x80000000u : 0u);
            sum += ((uint64_t)e4[0] + 4095) / 4096 * 4096;
        }
        ford[groups] = ord;
        s->paths[groups] = path;
        for (int p = 0; p < ns; p++)  // (before derived_relayout rewrites xs)
            for (int e = 0; e < E; e++) s->orig[((size_t)groups * ns + p) * E + e] = GdecOrig{xs.src[p][e].shard, xs.src[p][e].w};
        s->disk_bytes += sum;
        derived_relayout(xs, s->shard0 + groups, s->stride, s->dseg_at.data(), E);
        xs.piece_read = sum / (s->experts * PE);
        groups++;
    }
    if (!groups) gdec_fail("%s: no expert group read from the drive", dc);
    // the sample check: experts spread over the derived files, read and decoded, against the checkpoint's bytes
    {
        const char *sv = getenv("STBL_ENT_SAMPLE");
        s->sample = sv && sv[0] ? std::max(0, atoi(sv)) : 4;
        std::vector<uint8_t> blob(ent::kPiece + 4096), dec(ent::kPiece), tmp(entx_kSub + 16);
        for (int i = 0; i < s->sample; i++) {
            const int fi = (int)((uint64_t)i * 7919 % groups);
            const uint64_t e = ((uint64_t)i * 104729 + 17) % s->experts;
            const int fd = ::open(s->paths[fi].c_str(), O_RDONLY);
            for (int p = 0; p < ns; p++)
                for (uint64_t o = 0; o < s->dseg_bytes[p]; o += ent::kPiece) {
                    const uint64_t doff = e * s->stride + s->dseg_at[p] + o;
                    const uint32_t lv = s->len[fi][doff / ent::kPiece], nb = lv & 0x7fffffffu;
                    const GdecOrig &os = gdec_orig(*s, fi, p, e);
                    const uint8_t *orig = f.map[os.shard] + os.w + o;
                    const bool rd = fd >= 0 && pread(fd, blob.data(), nb, (off_t)doff) == (ssize_t)nb;
                    uint32_t crc_blob;
                    memcpy(&crc_blob, idx.data() + (((uint64_t)ford[fi] * s->experts + e) * PE + doff % s->stride / ent::kPiece) * 16 + 8, 4);
                    bool ok = rd && stbl_entx_crc32c(blob.data(), nb) == crc_blob;
                    if (ok && (lv & 0x80000000u)) ok = !memcmp(blob.data(), orig, ent::kPiece);
                    else if (ok) ok = stbl_entx_decode(blob.data(), nb, s->S, s->seg_nr[p], s->tables, s->ntab, dec.data(), tmp.data()) && !memcmp(dec.data(), orig, ent::kPiece);
                    if (!ok) gdec_fail("%s: %s expert %llu at %llu: %s", dc, s->paths[fi].c_str(), (unsigned long long)e, (unsigned long long)doff,
                                       rd ? "decoded, not the checkpoint's bytes" : "cannot be read");
                }
            if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
            char pk[64];
            snprintf(pk, sizeof pk, "%s%s/%llu", i ? ", " : "", dvs::base_name(s->paths[fi]).c_str(), (unsigned long long)e);
            s->picks.append(pk);
        }
    }
    if (const char *sv = getenv("STBL_ENT_STATS"); sv && sv[0] && atoi(sv)) s->stats = true;
    fprintf(stderr, "stbl: STBL_ENT: %s (format x64, converter %s): %d expert groups, an expert %.2f MB on the drive (%.4f of %llu); "
            "sample check %d experts decoded identical to the checkpoint%s%s%s\n", dc, s->tag.c_str(), groups,
            (double)s->disk_bytes / ((double)groups * s->experts) / 1e6, (double)s->disk_bytes / ((double)groups * s->experts * s->stride),
            (unsigned long long)s->stride, s->sample, s->sample ? " (" : "", s->picks.c_str(), s->sample ? ")" : "");
    GdecStore *g = new GdecStore;
    g->ent = s.release();
    m->gdec = g;
    return true;
}

// STBL_GDEC_P7 (on by default with an x64 directory, STBL_GDEC_AUTO; notes 设计-7位缓存-修订-2026-11-28.md): the cache slots in the 7-bit form (core/p7c_core.h), after
// gdec_xopen. STBL_GDEC_P7=1 with STBL_GDEC=1 on an x64 directory (stbl_p7c_want: the draft head chose its arithmetic by it) takes
// them or fails; with another STBL_GDEC, or a directory that is not an x64 one, a line says off and the slots stay as they were. Scans every matrix's last piece for its escapes (stbl_p7c_scan), gives each segment shape the
// most of any matrix as its capacity, rewrites every expert group's segment table (each matrix's region back to back: its codes at
// seg.at, its companion scales at seg.cs_at; the pieces keep their FP8 offsets within the segment, the landing maps them), sets the
// layers' arithmetic to the recipe's 7-bit form and returns the slot's bytes (expert_bytes when off).
uint64_t gdec_kc11_open(stbl_model *m, uint64_t fp8_slot) {
    auto &g = *m->gdec;
    auto &s = *g.ent;
    s.kc11.reset(new Kc11Store);
    auto &ix = *s.kc11;
    const int ns = int(s.dseg_at.size());
    std::vector<uint8_t> manifest;
    if (!dvs::slurp(s.dir+"/entx.manifest",manifest)) gdec_fail("kc10: cannot read entx.manifest");
    const unsigned id = stbl_entx_crc32c(manifest.data(),manifest.size());
    for (int p = 0; p < ns; ++p) {
        int k = 1 << s.seg_lgk[p], rows = g.p7_rows[p];
        auto l = kc10::layout(rows,k,false);
        if (s.dseg_bytes[p] > UINT32_MAX || l.scales_bytes != g.p7_cs[p] || ent::kPiece%(8*k))
            gdec_fail("kc10: incompatible segment %d",p);
        ix.at[p] = ix.per_file;
        ix.stride[p] = rows+4*(l.tiles/8+1);
        ix.per_file += s.experts*ix.stride[p];
    }
    CK(cudaMalloc(&ix.index,s.paths.size()*ix.per_file));
    for (size_t f = 0; f < s.paths.size(); ++f) {
        std::vector<uint8_t> bytes;
        const std::string name = dvs::base_name(s.paths[f]);
        if (!dvs::slurp(s.paths[f]+".kc10",bytes) || bytes.size() != 20+ix.per_file)
            gdec_fail("kc10: missing or wrong size: %s.kc10 (run kc10_index.py)",s.paths[f].c_str());
        uint32_t hdr[3];
        memcpy(hdr,bytes.data()+8,12);
        const uint8_t *data = bytes.data()+20;
        if (memcmp(bytes.data(),"KC10IDX1",8) || hdr[0] != id || hdr[1] != stbl_entx_crc32c(name.data(),name.size()) ||
            hdr[2] != stbl_entx_crc32c(data,ix.per_file)) gdec_fail("kc10: index identity/CRC: %s",name.c_str());
        for (int p = 0; p < ns; ++p) {
            int rows = g.p7_rows[p];
            for (uint64_t e = 0; e < s.experts; ++e) {
                const uint8_t *rec = data+ix.at[p]+e*ix.stride[p];
                for (int r = 0; r < rows; ++r)
                    if (rec[r] > 64 || rec[r]%8) gdec_fail("kc10: %s segment %d expert %llu row %d base %u",name.c_str(),p,(unsigned long long)e,r,rec[r]);
                uint32_t prev = 0;
                for (uint64_t off = rows; off < ix.stride[p]; off+=4) {
                    uint32_t cur;
                    memcpy(&cur,rec+off,4);
                    if ((off == unsigned(rows) && cur) || cur < prev || cur-prev > 1024)
                        gdec_fail("kc10: bad group offset in %s segment %d expert %llu",name.c_str(),p,(unsigned long long)e);
                    prev = cur;
                }
                g.p7_ecap[p] = std::max<uint64_t>(g.p7_ecap[p],prev);
            }
        }
        CK(cudaMemcpy(ix.index+f*ix.per_file,data,ix.per_file,cudaMemcpyHostToDevice));
    }
    uint64_t slot = 0;
    for (const ExpertGroup &xg : m->xg) {
        if (xg.resident || !xg.xs || !xg.xs->nseg) continue;
        auto &xs = const_cast<ExpertLayout &>(*xg.xs);
        uint64_t at = 0;
        for (int p = 0; p < ns; ++p) {
            auto &sg = xs.seg[p];
            auto l = kc10::layout(g.p7_rows[p],1 << s.seg_lgk[p],false);
            sg.at = sg.cs_at = xs.mat_at[sg.mat] = at;
            at += (l.side+g.p7_ecap[p]+8+255) & ~uint64_t(255);
        }
        xs.slot = (at+4095) & ~uint64_t(4095);
        slot = std::max(slot,xs.slot);
    }
    for (Layer &l : m->L) {
        if (l.kind == LayerKind::kDense) continue;
        if (!m->p7_xop || l.xop != m->p7_of) gdec_fail("kc10: missing recipe GEMV");
        l.xop = m->p7_xop;
    }
    g.p7 = true; g.p7_slot = slot; g.p7_fp8_slot = fp8_slot;
    stbl_p7c_set_on(1);
    fprintf(stderr,"STBL_P7C_LAYOUT=10 slot %llu FP8 %llu landing index %llu bytes\n",
            (unsigned long long)slot,(unsigned long long)fp8_slot,(unsigned long long)(ix.per_file*s.paths.size()));
    for (int p = 0; p < ns; ++p) fprintf(stderr,"kc10 segment %d max side %llu bytes\n",p,(unsigned long long)g.p7_ecap[p]);
    return slot;
}

uint64_t gdec_p7_open(stbl_model *m, uint64_t expert_bytes) {
    // (every string of STBL_GDEC_P7 from stbl/p7c.cu: model.cu's constants stay put)
    if (stbl_p7c_layout10() && (!stbl_p7c_want() || !m->p7_xop))
        gdec_fail("STBL_P7C_LAYOUT=10 requires a GLM x64 store with STBL_GDEC=1 and P7 enabled");
    if (!stbl_p7c_ask()) return expert_bytes;  // (stbl_p7c_decide: the load read the switches before the recipe's weights)
    const int auto_on = stbl_p7c_ask() == 2;  // STBL_GDEC_AUTO: off (a line) where STBL_GDEC_P7=1 would fail on the recipe
    if (!stbl_p7c_want() || (auto_on && !m->p7_xop)) {
        fputs(stbl_p7c_str(!m->gdec ? kP7OffX64 : stbl_p7c_want() ? kP7OffForm : kP7Off), stderr), fputs(stbl_p7c_str(kP7Nl), stderr);
        return expert_bytes;
    }
    if (!m->gdec) gdec_fail(stbl_p7c_str(kP7NoX64));
    const char *nu = getenv(stbl_p7c_str(kP7EnvNur)), *ds = getenv(stbl_p7c_str(kP7EnvDs)), *ur = getenv(stbl_p7c_str(kP7EnvUr));
    if ((nu && nu[0] && atoi(nu)) || (ds && ds[0] && atoi(ds)) || (ur && ur[0] && !atoi(ur)))  // (every landing through the reader's copy)
        gdec_fail(stbl_p7c_str(kP7Refuse));
    GdecStore &g = *m->gdec;
    GdecEnt &s = *g.ent;
    const int ns = (int)s.dseg_at.size(), nf = (int)s.paths.size();
    const uint64_t E = s.experts;
    if (ns > kExpSegs || s.S < 32) gdec_fail(stbl_p7c_str(kP7Segs), ns, s.S);
    const ExpertLayout *x0 = nullptr;
    for (const ExpertGroup &xg : m->xg)
        if (!xg.resident && xg.xs && xg.xs->nseg && !x0) x0 = xg.xs;
    if (!x0) gdec_fail(stbl_p7c_str(kP7NoGroup));
    for (int p = 0; p < ns; p++) {  // every group's segment p is the manifest's (gdec_xopen): the first group's stand for all
        const ExpSeg &sg = x0->seg[p];
        const uint64_t k = 1ull << s.seg_lgk[p];
        g.p7_rows[p] = (uint32_t)(sg.bytes / k), g.p7_cs[p] = sg.cs_bytes;
        if (sg.sdiv || !sg.cs_bytes || sg.bytes % ent::kPiece || ent::kPiece % k || k % 128 || g.p7_rows[p] % 128 || s.seg_nr[p] != entx_kSub / k ||
            x0->mat_at[sg.mat] != sg.at)
            gdec_fail(stbl_p7c_str(kP7Seg), p);
    }
    if (stbl_p7c_layout10()) return gdec_kc11_open(m,expert_bytes);
    // pieces stored as is (the converter's rule: an X piece above 2 MiB - 4 KiB): no headers, so their escapes before them are found
    // here (the piece before: its last sub-block's count, or, stored as is too, counted from its bytes) and their landing encodes
    // them on the CPU (gdec_land)
    const uint64_t PE = s.stride / ent::kPiece;
    auto piece_seg = [&](uint64_t idx, uint64_t &e, int &p, uint64_t &q) {  // derived piece idx -> expert, segment, piece within it
        e = idx / PE;
        const uint64_t rem = idx % PE * ent::kPiece;
        p = gdec_seg(s, rem);
        q = (rem - s.dseg_at[p]) / ent::kPiece;
    };
    // the matrix's escapes through the end of derived piece idx of file f (stbl/gdec_cpu.cpp)
    auto through = [&](int f, uint64_t idx) {
        const uint32_t n = stbl_p7c_through(s.paths[f].c_str(), s.len[f].data(), idx, s.stride, s.dseg_at.data(), ns, s.seg_lgk.data(), s.S,
                                            s.tables, s.ntab);
        if (n == ~0u) gdec_fail(stbl_p7c_str(kP7Read), s.paths[f].c_str(), (unsigned long long)idx);
        return n;
    };
    int nraw = 0;  // (as many as the directory has)
    for (int f = 0; f < nf; f++)
        for (uint64_t idx = 0; idx < s.len[f].size(); idx++) nraw += s.len[f][idx] & 0x80000000u ? 1 : 0;
    g.p7_raw_f.reset(new int[nraw + 1]), g.p7_raw_idx.reset(new uint32_t[nraw + 1]), g.p7_raw_esc0.reset(new uint32_t[nraw + 1]);
    for (int f = 0; f < nf; f++)
        for (uint64_t idx = 0; idx < s.len[f].size(); idx++)
            if (s.len[f][idx] & 0x80000000u) {
                uint64_t e, q;
                int p;
                piece_seg(idx, e, p, q);
                const int j = g.p7_nraw++;
                g.p7_raw_f[j] = f, g.p7_raw_idx[j] = (uint32_t)idx, g.p7_raw_esc0[j] = q ? through(f, idx - 1) : 0;
            }
    // the scan: matrix (f, p, e)'s last piece
    const int n = (int)(nf * ns * E);
    int *fi = new int[n];
    uint64_t *off = new uint64_t[n];
    uint32_t *len = new uint32_t[n], *esc = new uint32_t[n];
    uint8_t *lgk = new uint8_t[n];
    const char **paths = new const char *[nf];
    for (int f = 0; f < nf; f++) paths[f] = s.paths[f].c_str();
    for (int f = 0, i = 0; f < nf; f++)
        for (int p = 0; p < ns; p++)
            for (uint64_t e = 0; e < E; e++, i++) {
                fi[i] = f, lgk[i] = (uint8_t)s.seg_lgk[p];
                off[i] = e * s.stride + s.dseg_at[p] + (x0->seg[p].bytes / ent::kPiece - 1) * ent::kPiece;
                len[i] = s.len[f][off[i] / ent::kPiece] & 0x7fffffffu;
            }
    int nscan = 0;  // the matrices whose last piece is coded go to the scan (in place, in order); the others: `through`
    uint32_t *esc_raw = new uint32_t[n];
    int *raw_at = new int[n];
    for (int i = 0; i < n; i++) {
        raw_at[i] = -1;
        if (s.len[fi[i]][off[i] / ent::kPiece] & 0x80000000u) {
            esc_raw[i] = through(fi[i], off[i] / ent::kPiece), raw_at[i] = i;
            continue;
        }
        fi[nscan] = fi[i], off[nscan] = off[i], len[nscan] = len[i], lgk[nscan] = lgk[i], raw_at[i] = -2 - nscan, nscan++;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const char *th = getenv(stbl_p7c_str(kP7EnvThreads));
    const int r = stbl_p7c_scan(nf, paths, nscan, fi, off, len, lgk, s.S, s.tables, s.ntab, th && th[0] ? std::max(1, atoi(th)) : 0, esc);
    g.p7_scan_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (r) gdec_fail(stbl_p7c_str(kP7Scan), r < -nscan ? stbl_p7c_str(kP7OpenFiles) : paths[fi[-1 - r]],
                     r < -nscan ? 0ull : (unsigned long long)off[-1 - r]);
    for (int i = n - 1; i >= 0; i--) esc[i] = raw_at[i] >= 0 ? esc_raw[i] : esc[-2 - raw_at[i]];  // back to matrix order (scan slot j <= i)
    uint64_t esum = 0;
    for (int f = 0, i = 0; f < nf; f++)
        for (int p = 0; p < ns; p++)
            for (uint64_t e = 0; e < E; e++, i++) g.p7_ecap[p] = std::max<uint64_t>(g.p7_ecap[p], esc[i]), esum += esc[i];
    for (int p = 0; p < ns; p++)  // a shape's capacity: the most of its segments'
        for (int q = 0; q < ns; q++)
            if (g.p7_rows[q] == g.p7_rows[p] && s.seg_lgk[q] == s.seg_lgk[p]) g.p7_ecap[p] = std::max(g.p7_ecap[p], g.p7_ecap[q]);
    delete[] fi, delete[] off, delete[] len, delete[] esc, delete[] lgk, delete[] paths, delete[] esc_raw, delete[] raw_at;
    stbl_p7c_begin();  // (a load after another's close: its shapes from an empty table)
    for (int p = 0; p < ns; p++)
        if (!stbl_p7c_shape((int)g.p7_rows[p], 1 << s.seg_lgk[p], g.p7_ecap[p], g.p7_cs[p]))
            gdec_fail(stbl_p7c_str(kP7Shape), p);
    // the segment tables: each matrix's region back to back
    uint64_t slot = 0;
    for (const ExpertGroup &xg : m->xg) {
        if (xg.resident || !xg.xs || !xg.xs->nseg) continue;
        ExpertLayout &xs = const_cast<ExpertLayout &>(*xg.xs);
        uint64_t at = 0;
        for (int p = 0; p < ns; p++) {
            ExpSeg &sg = xs.seg[p];
            uint64_t L[5];  // base, rowoff, exc, cs, end (core/p7c_core.h p7c::lay)
            stbl_p7c_lay(g.p7_rows[p], 1ull << s.seg_lgk[p], g.p7_ecap[p], g.p7_cs[p], L);
            sg.at = at, sg.cs_at = at + L[3], xs.mat_at[sg.mat] = at;
            at += L[4];
        }
        xs.slot = (at + 4095) / 4096 * 4096;
        slot = std::max(slot, xs.slot);
    }
    for (Layer &l : m->L) {
        if (l.kind == LayerKind::kDense) continue;
        if (!m->p7_xop || l.xop != m->p7_of) gdec_fail(stbl_p7c_str(kP7NoForm), m->recipe->name());
        l.xop = m->p7_xop;
    }
    g.p7 = true, g.p7_slot = slot, g.p7_fp8_slot = expert_bytes;
    stbl_p7c_set_on(1);
    fprintf(stderr, stbl_p7c_str(kP7On), (unsigned long long)slot, (unsigned long long)expert_bytes,
            (double)slot / (double)expert_bytes, (double)expert_bytes / (double)slot, n, g.p7_scan_s, g.p7_nraw, (double)esum / ((double)n * (double)x0->seg[0].bytes));
    for (int p = 0; p < ns; p++)
        fprintf(stderr, stbl_p7c_str(kP7OnSeg), p, g.p7_rows[p], 1u << s.seg_lgk[p], (unsigned long long)g.p7_ecap[p]);
    fputs(stbl_p7c_str(kP7Nl), stderr);
    return slot;
}

// The load's switches that the recipe's weights follow (before them): STBL_GDEC_P7 on an x64 directory only, STBL_GDEC_AUTO (stbl/p7c.cu).
void gdec_decide(const std::string &ckpt) { stbl_p7c_decide(!gdec_xdir(ckpt).empty()); }

// The derived files' read descriptors (ent_fds's work), after the shards'.
void gdec_xfds(stbl_model *m) {
    GdecEnt &s = *m->gdec->ent;
    derived_fds(m, s.shard0, s.paths, "STBL_ENT");
    for (size_t i = 0; i < s.paths.size(); i++) {
        const int d = m->rfd[s.shard0 + i];
        if ((size_t)d >= s.fd2file.size()) s.fd2file.resize(d + 1, (int16_t)-1);
        s.fd2file[d] = (int16_t)i;
    }
}

// core/ent_rule.h's capacity and pick_group with types of their own (int16_t CPUs, GdecCap): the decode CPUs among `allowed`.
struct GdecCap {
    int first, second;
    bool operator<(const GdecCap &o) const { return first != o.first ? first < o.first : second < o.second; }
};
int gdec_capacity(int cpu) {
    char p[96];
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    int k = -1;
    if (fscanf(f, "%d", &k) != 1) k = -1;
    fclose(f);
    return k > 0 ? k : -1;
}
void gdec_pick_group(std::vector<int16_t> allowed, std::vector<int16_t> &cpus, char *why, int whyn) {
    std::sort(allowed.begin(), allowed.end());
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    const int n = (int)allowed.size();
    if (n <= entrule::kEngineCpus) {
        cpus = allowed;
        snprintf(why, whyn, "%d CPUs, shared with the engine", n);
        return;
    }
    std::vector<GdecCap> cap(n);
    bool all = true;
    for (int i = 0; i < n; i++) {
        const int k = gdec_capacity(allowed[i]);
        all &= k > 0;
        cap[i] = {k, allowed[i]};
    }
    int kinds = 1, low = n;
    if (!all)
        for (auto &x : cap) x.first = 0;
    else {
        std::sort(cap.begin(), cap.end());
        for (int i = 1; i < n; i++)
            if (cap[i].first > cap[i - 1].first * entrule::kCapGap) {
                if (kinds++ == 1) low = i;
            }
    }
    if (!all) snprintf(why, whyn, "no cpu_capacity for every CPU: one kind");
    else if (kinds == 1) snprintf(why, whyn, "cpu_capacity %d..%d: one kind", cap[0].first, cap[n - 1].first);
    else snprintf(why, whyn, "cpu_capacity: the lowest of %d kinds (%d..%d)", kinds, cap[0].first, cap[low - 1].first);
    std::vector<GdecCap> cand(cap.begin(), cap.begin() + low);
    std::sort(cand.begin(), cand.end(), [](const GdecCap &x, const GdecCap &y) { return x.first != y.first ? x.first < y.first : x.second > y.second; });
    const int drop = std::max(0, entrule::kEngineCpus - (n - low));
    cpus.resize(low - drop);
    for (int i = 0; i < low - drop; i++) cpus[i] = (int16_t)cand[i].second;
    std::sort(cpus.begin(), cpus.end());
    if (drop) {
        const int k = (int)strlen(why);
        snprintf(why + k, whyn - k, ", %d of them left to the engine", drop);
    }
}

// The x64 decode threads (ent_late's work for this layout): the switches it does not run with refused, the CPUs and the count by
// core/ent_rule.h's rule, with a self-test of the x64 decode (stbl_entx_decode_units) on every CPU of the group at once.
void gdec_xlate(stbl_model *m) {
    GdecEnt &s = *m->gdec->ent;
    const char *ur = getenv("STBL_URING");
    if (ur && ur[0] && !atoi(ur)) gdec_fail("STBL_ENT (x64): needs STBL_URING (the io_uring reader decodes the pieces)");
    if (m->nur_n) gdec_fail("STBL_ENT (x64): not with STBL_NURSERY");
    if (m->dslot) gdec_fail("STBL_ENT (x64): not with STBL_DIRECT_SLOT (the decoded pieces land by copy)");
    if (m->pf_piece && m->pf_piece != kPiece) gdec_fail("STBL_ENT (x64): not with STBL_PF_PIECE (the coded pieces are 2 MiB)");
    const char *pd = getenv("STBL_PF_DEFER");
    if (pd && pd[0] && atoi(pd) > 0) gdec_fail("STBL_ENT (x64): not with STBL_PF_DEFER (the decoded pieces' staging is not verified)");
    const auto t0 = std::chrono::steady_clock::now();
    char why[200] = "";
    const char *cv = getenv("STBL_ENT_CPUS"), *tv = getenv("STBL_ENT_THREADS"), *pv = getenv("STBL_ENT_PRIO");
    if (cv && cv[0]) {
        for (const char *q = cv; *q;) {
            s.cpus.resize(s.cpus.size() + 1), s.cpus.back() = (int16_t)strtol(q, (char **)&q, 10);
            while (*q == ',' || *q == ' ') q++;
        }
        snprintf(why, sizeof why, "STBL_ENT_CPUS");
    } else {
        std::vector<int16_t> allowed;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        if (!sched_getaffinity(0, sizeof cs, &cs))
            for (int c = 0; c < CPU_SETSIZE && c < 32767; c++)
                if (CPU_ISSET(c, &cs)) allowed.resize(allowed.size() + 1), allowed.back() = (int16_t)c;
        if (allowed.empty())
            for (int c = 0; c < (int)std::thread::hardware_concurrency(); c++) allowed.resize(allowed.size() + 1), allowed.back() = (int16_t)c;
        gdec_pick_group(allowed, s.cpus, why, (int)sizeof why);
    }
    // the self-test's pieces: coded pieces spread over the derived files, read once (and dropped from the page cache)
    struct TestPiece {
        std::vector<uint8_t> b;
        ent::PieceHdr h{};
        uint32_t nr = 0;
    };
    std::vector<TestPiece> tp(entrule::kTestPieces);
    int ntp = 0;
    for (int i = 0; i < entrule::kTestPieces; i++) {
        const int fi = (int)((uint64_t)i * s.paths.size() / entrule::kTestPieces);
        const std::vector<uint32_t> &ln = s.len[fi];
        uint64_t k = (uint64_t)i * ln.size() / entrule::kTestPieces;
        while (k < ln.size() && (ln[k] & 0x80000000u || !ln[k])) k++;
        if (k == ln.size()) continue;
        TestPiece &t = tp[ntp];
        t.b.assign(ln[k] + 4096, 0);
        t.nr = s.seg_nr[gdec_seg(s, k * ent::kPiece)];
        const int fd = ::open(s.paths[fi].c_str(), O_RDONLY);
        const bool rd = fd >= 0 && pread(fd, t.b.data(), ln[k], (off_t)(k * ent::kPiece)) == (ssize_t)ln[k];
        if (fd >= 0) posix_fadvise(fd, (off_t)(k * ent::kPiece), ((off_t)ln[k] + 4095) / 4096 * 4096, POSIX_FADV_DONTNEED), close(fd);
        if (rd && stbl_entx_header(t.b.data(), ln[k], s.S, t.nr, &t.h) && t.h.table < (uint32_t)s.ntab) ntp++;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const int nc = std::max(1, std::min((int)s.cpus.size(), 32));
    std::vector<uint64_t> bytes(nc, 0), ns(nc, 0);
    if (ntp) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::thread *th = new std::thread[nc];
        for (int t = 0; t < nc; t++)
            th[t] = std::thread([&, t] {
                if (t < (int)s.cpus.size()) {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(s.cpus[t], &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                }
                std::vector<uint8_t> out(ent::kPiece + 16), tmp(entx_kSub + 16);
                ready++;
                while (!go.load()) std::this_thread::yield();
                std::chrono::steady_clock::time_point a;
                for (int r = 0; r <= entrule::kTestPasses; r++) {
                    if (r == 1) a = std::chrono::steady_clock::now();
                    for (int i = 0; i < ntp; i++) {
                        stbl_entx_decode_units(tp[i].b.data(), &tp[i].h, &s.tables[tp[i].h.table], s.S, tp[i].nr, 0, 32, out.data(), tmp.data());
                        if (r) bytes[t] += tp[i].h.n;
                    }
                }
                ns[t] = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
            });
        while (ready.load() < nc) std::this_thread::yield();
        go = true;
        for (int t = 0; t < nc; t++) th[t].join();
        delete[] th;
    }
    uint64_t sb = 0, sn = 0;
    for (int t = 0; t < nc; t++) sb += bytes[t], sn += ns[t];
    s.core_gbps = sn ? (double)sb / sn : 0;
    const double ratio = (double)s.disk_bytes / ((double)s.paths.size() * s.experts * s.stride);
    s.need_gbps = m->calib.disk_gbps / ratio;
    int nt = (int)s.cpus.size();  // core/ent_rule.h's threads(): ceil(needed / (a core x kUtilTarget)), 1 .. the group
    if (s.need_gbps > 0 && s.core_gbps > 0) nt = std::max(1, std::min((int)ceil(s.need_gbps / (s.core_gbps * entrule::kUtilTarget)), (int)s.cpus.size()));
    if (!(s.need_gbps > 0)) nt = 1;
    nt = std::max(nt, 1);
    if (tv && tv[0]) nt = std::max(1, std::min(atoi(tv), 32));
    s.items = nt;
    s.prio = !(pv && pv[0] && !atoi(pv));
    const auto t2 = std::chrono::steady_clock::now();
    s.test_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    char cl[400] = "";
    for (int t = 0, at = 0; t < nt && t < (int)s.cpus.size() && at < (int)sizeof cl - 8; t++) at += snprintf(cl + at, sizeof cl - at, "%s%d", t ? "," : "", s.cpus[t]);
    fprintf(stderr, "stbl: STBL_ENT decode: %d threads%s on CPUs %s; group %d CPUs (%s); needed %.2f GB/s decoded (drive %.3f GB/s / "
            "%.4f on the drive), a core %.3f GB/s by the self-test (x64: %d pieces x %d passes on %d CPUs at once), utilisation target %.2f; "
            "%s; self-test %.1f ms at load (the group and the pieces read %.1f ms, the decode threads %.1f ms)\n", nt,
            tv && tv[0] ? " (STBL_ENT_THREADS)" : "", cl[0] ? cl : "(not pinned)", (int)s.cpus.size(), why, s.need_gbps, m->calib.disk_gbps, ratio,
            s.core_gbps, ntp, entrule::kTestPasses, nc, entrule::kUtilTarget, s.prio ? "pieces the engine waits for decoded first" : "one queue (STBL_ENT_PRIO=0)",
            s.test_ms, std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
}

// ---- the GPU's side of the reader ---------------------------------------------------------------------------------------------

// Buffers busy with a piece the GPU does not hold (the reads in flight are held to the reader's depth by these).
int gdec_cpu_busy(const GdecStore &g, const Uring &u) {
    int n = 0;
    for (int i = 0; i < (int)u.b.size(); i++) n += u.b[i].state != 0 && !g.gb[i].gpu;
    return n;
}

// The main stream idle, asked only while a demand piece is in the reader (the host waits in moe() / the drafter / the prefill: no
// graph capture) and m->capturing is false. 1 idle, 0 busy, -1 not asked.
int gdec_idle(const stbl_model *m, const Uring &u) {
    bool dem = false;
    for (const Uring::Buf &bf : u.b) dem |= bf.state != 0 && (bf.rq.left || bf.rq.dem);
    if (!dem || __atomic_load_n(&m->capturing, __ATOMIC_ACQUIRE)) return -1;
    return cudaStreamQuery(m->st) == cudaSuccess ? 1 : 0;
}

// The third version's split of a coded piece read in buffer i (gdec_take's part for STBL_GDEC=1): the GPU may take it when it is
// held below the cap, its scales resident or none and its header a 2 MiB x64 piece; stbl_gdec_route picks the side from what the
// reader sees (the class, the main stream if it may be asked, the CPU's work items ahead, the GPU's pieces held).
bool gdec_take3(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf, uint32_t v) {
    const GdecEnt &s = *g.ent;
    const Piece &pc = bf.rq.pc;
    const Uring &u = *m->ur;
    GdecBuf &x = g.gb[i];
    GdecAsk a{};
    a.cls = x.dem ? 0 : x.t_need ? 1 : 2;
    int why = -1;
    if (g.off) why = 6;
    else if (pc.sbytes && !pc.shost) why = 4;
    else if (g.held >= g.hold) why = 3;
    else {
        const int p = gdec_seg(s, pc.off);
        x.nr = s.seg_nr[p], x.lgk = s.seg_lgk[p];
        if (!stbl_entx_header(bf.src[0], v, s.S, x.nr, &g.buf[i].h) || g.buf[i].h.n != ent::kPiece || g.buf[i].h.n != pc.bytes || g.buf[i].h.table >= (uint32_t)s.ntab)
            why = 5;
    }
    a.gpu_ok = why < 0, a.idle = gdec_idle(m, u), a.held = g.held;
    for (int j = 0; j < (int)u.b.size(); j++)  // the CPU's work items ahead: as the decode threads take them (demand, routed, the rest)
        if (u.b[j].state == 5 && !g.buf[j].bad && (a.cls == 2 || g.gb[j].dem || (a.cls == 1 && g.gb[j].t_need)))
            a.ahead += g.buf[j].left.load(std::memory_order_relaxed);
    const uint64_t items = s.n_dec.load(std::memory_order_relaxed) * (uint64_t)std::max(1, s.items);
    g.rt.t_item = items ? s.busy_ns.load(std::memory_order_relaxed) / 1e6 / items : g.tc / std::max(1, s.items);
    GdecPick p{};
    if (g.v4) g.r4.t_item = g.rt.t_item, stbl_gdec_route4(&g.r4, &a, &p);  // stbl/gdec.cu
    else stbl_gdec_route(&g.rt, &a, &p);
    x.cls = a.cls, x.dest = p.dest, x.base = p.base, x.qms = p.qms, x.pen = p.pen;
    g.n_route[p.dest][a.cls]++;
    if (!p.dest) {
        if (x.dem) g.rej[why >= 0 ? why : 2]++, g.n_dem_cpu++;
        else g.n_pf_cpu++;
        return false;
    }
    x.gpu = true, x.table = g.buf[i].h.table;
    (x.dem ? g.n_dem_gpu : g.n_pf_gpu)++;
    if (p.dest == 2) g.ov_pen_ms += p.pen;
    g.held_max = std::max(g.held_max, ++g.held);
    return true;
}

// A read piece in buffer i (every piece read passes here): noted (read time, demand, batch, slack); the
// GPU takes it (true: the caller puts it in state 6) or not (the decode threads, as ent_start).
bool gdec_take(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf) {
    const GdecEnt &s = *g.ent;
    const Piece &pc = bf.rq.pc;
    const int64_t now = ent_now();
    GdecBuf &x = g.gb[i];
    x.gpu = false, x.dem = bf.rq.left || bf.rq.dem, x.t_read = now, x.t_launch = x.t_need = 0, x.left = bf.rq.left, x.job = bf.rq.job.get();
    x.cls = -1, x.dest = 0;
    if (bf.rq.left) {  // the batch: found or begun
        int k = -1, fr = -1;
        for (int j = 0; j < 64 && k < 0; j++) {
            if (g.bat[j].left == bf.rq.left) k = j;
            else if (!g.bat[j].left && fr < 0) fr = j;
        }
        if (k < 0 && fr >= 0) k = fr, g.bat[k] = GdecBatch{bf.rq.left, now, now, 0, 0};
        if (k >= 0) g.bat[k].t_last = now;
        else g.n_bat_untracked++;
    } else if (x.job) {  // a prefetch piece: its slack (its layer routed it already: <= 0)
        if (x.job->fate.load(std::memory_order_relaxed) == 1) g.pf_need0++, x.t_need = now;
    }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return false;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece];
    if (v & 0x80000000u) return false;  // as is (gdec_start counts it)
    if (g.pf) return gdec_take3(m, g, i, bf, v);
    if (!x.dem) {
        g.n_pf_cpu++;
        return false;
    }
    int why = -1;
    if (!g.mode || g.off) why = 6;
    else if (pc.sbytes && !pc.shost) why = 4;
    else if (g.held >= g.hold) why = 3;
    else {
        const int p = gdec_seg(s, pc.off);
        x.nr = s.seg_nr[p], x.lgk = s.seg_lgk[p];
        if (!stbl_entx_header(bf.src[0], v, s.S, x.nr, &g.buf[i].h) || g.buf[i].h.n != ent::kPiece || g.buf[i].h.n != pc.bytes || g.buf[i].h.table >= (uint32_t)s.ntab)
            why = 5;
    }
    if (why < 0) {
        const int idle = gdec_idle(m, *m->ur);
        if (idle < 0) why = 1;
        else if (!idle) why = 0;
    }
    if (why < 0 && g.bias > 0) {  // the earliest landing: the GPU's queue against the CPU's demand queue
        int cdem = 0;
        for (int j = 0; j < (int)m->ur->b.size(); j++) cdem += m->ur->b[j].state == 5 && g.gb[j].dem;
        const int nth = std::max(1, s.items);
        const double cpu = std::max(g.tc / std::min(nth, 32), (cdem + 1) * g.tc / nth), gpu = g.tg1 + g.held * g.tgp;
        if (gpu > g.bias * cpu) why = 2;
    }
    if (why >= 0) {
        g.rej[why]++;
        g.n_dem_cpu++;
        return false;
    }
    x.gpu = true, x.table = g.buf[i].h.table;
    g.n_dem_gpu++;
    g.held_max = std::max(g.held_max, ++g.held);
    return true;
}

// Launches the waiting pieces (state 6; at most 64) of one kind (ov: those beside the compute, at the overlap's SM count): the
// kernel, their resident scales and their events on one decode stream.
// STBL_GDEC_P7: where piece pc lands in its matrix's 7-bit region: the segment p, the region (mb) and the piece's first value in it
// (its FP8 offset within the segment: the pieces keep the FP8 offsets, gdec_p7_open moved only the segments' starts).
int gdec_p7_place(const GdecStore &g, const Piece &pc, uint8_t *&mb, uint32_t &v0) {
    const GdecEnt &s = *g.ent;
    const int p = gdec_seg(s, pc.off);
    const uint64_t b = pc.off % s.stride - s.dseg_at[p];
    mb = pc.dst - b, v0 = (uint32_t)b;
    return p;
}

int gdec_kc11_pack(GdecStore &g, const Piece &pc, const uint8_t *src, int max_blocks, cudaStream_t st) {
    uint8_t *mb;
    uint32_t first;
    const int p = gdec_p7_place(g,pc,mb,first);
    const auto &s = *g.ent;
    const auto &ix = *s.kc11;
    const int f = pc.fd >= 0 && size_t(pc.fd) < s.fd2file.size() ? s.fd2file[pc.fd] : -1;
    uint64_t e = pc.off/s.stride;
    if (f < 0 || size_t(f) >= s.paths.size() || e >= s.experts) gdec_fail("kc10: piece outside index");
    return stbl_kc11_pack(src,mb,ix.index+f*ix.per_file+ix.at[p]+e*ix.stride[p],g.p7_rows[p],1<<s.seg_lgk[p],
                          first,pc.bytes,g.p7_ecap[p],max_blocks,st);
}

// The reader's landing of a CPU-decoded piece (the copies' land_copy call sites): land_copy, or with STBL_GDEC_P7 its transcode
// into the 7-bit region (stbl_gdec_launch7 from the decode buffer and the coded stage's headers) and its companion scales, on bf.st.
int gdec_land(stbl_model *m, const Uring::Buf &bf) {
    GdecStore &g = *m->gdec;
    if (!g.p7) return land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st);
    const int i = (int)(&bf - m->ur->b.data());
    const Piece &pc = bf.rq.pc;
    if (g.ent->kc11) {
        bool raw = bf.src[0] != g.buf[i].dec;
        const uint8_t *src = raw ? stbl_gdec_devptr(bf.stage) : g.gb[i].ddec;
        if (raw && src) src += bf.src[0]-bf.stage;
        int e = gdec_kc11_pack(g,pc,src,g.sms,bf.st);
        if (!e && pc.sbytes) e = cudaMemcpyAsync(pc.sdst,bf.src[1],pc.sbytes,cudaMemcpyHostToDevice,bf.st);
        if (e) gdec_fail("kc10: CPU landing: %s",cudaGetErrorString((cudaError_t)e));
        if (raw) ++g.n_p7_raw; else ++g.n_p7_pack;
        return 0;
    }
    uint8_t *mb = nullptr;
    uint32_t v0 = 0, tab = 0;
    const int p = gdec_p7_place(g, pc, mb, v0);
    if (bf.src[0] != g.buf[i].dec) {  // a piece stored as is (FP8 in the stage): encoded on the CPU, copied in (a few a model)
        const GdecEnt &s = *g.ent;
        const int f = pc.fd >= 0 && (size_t)pc.fd < s.fd2file.size() ? s.fd2file[pc.fd] : -1;
        const uint32_t idx = (uint32_t)(pc.off / ent::kPiece);
        int j = 0;
        while (j < g.p7_nraw && (g.p7_raw_f[j] != f || g.p7_raw_idx[j] != idx)) j++;
        if (j == g.p7_nraw) return g.n_p7_fail++, 1;
        const uint64_t k = 1ull << s.seg_lgk[p], nr = pc.bytes / k, rowb = k / 128 * 112, r0 = v0 / k;
        uint64_t L[5];
        stbl_p7c_lay(g.p7_rows[p], k, g.p7_ecap[p], g.p7_cs[p], L);
        uint8_t *codes = new uint8_t[nr * rowb], *base = new uint8_t[nr], *exc = new uint8_t[pc.bytes + 16];
        uint32_t *roff = new uint32_t[nr + 1];  // (p7::encode_rows also writes rowoff[nr])
        const uint32_t e0 = g.p7_raw_esc0[j], ne = stbl_p7c_encode_piece(bf.src[0], (int)k, (int)nr, e0, codes, base, roff, exc);
        int e = e0 + ne > g.p7_ecap[p] ? 1 : 0;
        if (!e) e = (int)cudaMemcpy(mb + r0 * rowb, codes, nr * rowb, cudaMemcpyHostToDevice);
        if (!e) e = (int)cudaMemcpy(mb + L[0] + r0, base, nr, cudaMemcpyHostToDevice);
        if (!e) e = (int)cudaMemcpy(mb + L[1] + 4 * r0, roff, 4 * nr, cudaMemcpyHostToDevice);
        if (!e && ne) e = (int)cudaMemcpy(mb + L[2] + e0, exc, ne, cudaMemcpyHostToDevice);
        if (!e && r0 + nr == g.p7_rows[p]) {  // the matrix's last rows: its total (rowoff[rows]), as the decode writes it
            const uint32_t tot = e0 + ne;
            e = (int)cudaMemcpy(mb + L[1] + 4 * (r0 + nr), &tot, 4, cudaMemcpyHostToDevice);
        }
        if (!e && pc.sbytes) e = (int)cudaMemcpyAsync(pc.sdst, bf.src[1], pc.sbytes, cudaMemcpyHostToDevice, bf.st);
        delete[] codes, delete[] base, delete[] exc, delete[] roff;
        if (e) g.n_p7_fail++;
        else g.n_p7_raw++;
        return e;
    }
    if (!g.gb[i].ddec || !g.gb[i].din) return g.n_p7_fail++, 1;
    const uint32_t rows = g.p7_rows[p];
    const uint8_t lg = (uint8_t)g.ent->seg_lgk[p], *in = g.gb[i].din + (g.buf[i].src - bf.stage), *fp8 = g.gb[i].ddec;
    void *st = nullptr;
    int e = stbl_gdec_launch7(g.dev, 1, &in, &fp8, &mb, &tab, &lg, &v0, &rows, 0, (void *)bf.st, 0, &st);
    if (!e && pc.sbytes) e = (int)cudaMemcpyAsync(pc.sdst, bf.src[1], pc.sbytes, cudaMemcpyHostToDevice, bf.st);
    if (e) g.n_p7_fail++;
    else g.n_p7_pack++;
    return e;
}

// STBL_CACHE_CHECK with STBL_GDEC_P7: a landed piece's rows read back from its 7-bit region and decoded (core/p7_format.h) into out.
bool gdec_p7_back(stbl_model *m, const Piece &pc, uint8_t *out) {
    const GdecStore &g = *m->gdec;
    uint8_t *mb = nullptr;
    uint32_t v0 = 0;
    const int p = gdec_p7_place(g, pc, mb, v0);
    const uint64_t k = 1ull << g.ent->seg_lgk[p], rows = g.p7_rows[p], r0 = v0 / k, nr = pc.bytes / k, rowb = k / 128 * 112, cap = g.p7_ecap[p];
    if (g.ent->kc11) return !stbl_kc11_back(mb,out,rows,k,v0,pc.bytes);
    uint64_t L[5];
    stbl_p7c_lay(rows, k, cap, g.p7_cs[p], L);
    uint8_t *codes = new uint8_t[nr * rowb], *base = new uint8_t[nr], *exc = new uint8_t[cap + 64];
    uint32_t *roff = new uint32_t[nr];
    bool ok = cudaMemcpy(codes, mb + r0 * rowb, nr * rowb, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(base, mb + L[0] + r0, nr, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(roff, mb + L[1] + 4 * r0, 4 * nr, cudaMemcpyDeviceToHost) == cudaSuccess && roff[0] <= cap &&
              cudaMemcpy(exc + roff[0], mb + L[2] + roff[0], cap - roff[0], cudaMemcpyDeviceToHost) == cudaSuccess;
    for (uint64_t r = 0; ok && r < nr; r++) ok = roff[r] <= cap && base[r] <= 9;
    if (ok) stbl_p7c_decode_rows(codes, base, roff, exc, (int)k, (int)nr, out);  // stbl/gdec_cpu.cpp
    delete[] codes, delete[] base, delete[] exc, delete[] roff;
    return ok;
}

void gdec_launch(stbl_model *m, GdecStore &g, int64_t now, int ov) {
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
        in[k] = x.din + (bf.src[0] - bf.stage), out[k] = bf.rq.pc.dst, tab[k] = x.table, lgk[k] = (uint8_t)x.lgk;
    }
    void *st = nullptr;
    int e;
    if (g.ent->kc11) {
        // Each reader buffer owns its mapped decode scratch until its landing event.
        for (int j = 0; j < n; ++j) out[j] = const_cast<uint8_t *>(g.gb[idx[j]].ddec);
        e = stbl_gdec_launch(g.dev,n,in,out,tab,lgk,ov,&st);
        const int cap = ov && g.ov.sms[g.ov.pick] > 0 ? g.ov.sms[g.ov.pick] : g.sms;
        for (int j = 0; !e && j < n; ++j) e = gdec_kc11_pack(g,u.b[idx[j]].rq.pc,out[j],cap,(cudaStream_t)st);
        if (!e) g.n_p7_gpu += n;
    } else if (g.p7) {  // STBL_GDEC_P7: straight into the 7-bit regions
        uint8_t *mb[64];
        uint32_t v0[64], rows[64];
        for (int k = 0; k < n; k++) rows[k] = g.p7_rows[gdec_p7_place(g, u.b[idx[k]].rq.pc, mb[k], v0[k])];
        e = stbl_gdec_launch7(g.dev, n, in, nullptr, mb, tab, lgk, v0, rows, ov, nullptr, 0, &st);
        if (!e) g.n_p7_gpu += n;
    } else
        e = stbl_gdec_launch(g.dev, n, in, out, tab, lgk, ov, &st);
    for (int k = 0; k < n && !e; k++) {
        const Piece &pc = u.b[idx[k]].rq.pc;
        if (pc.sbytes) e = cudaMemcpyAsync(pc.sdst, pc.shost, pc.sbytes, cudaMemcpyHostToDevice, (cudaStream_t)st);  // resident companion scales
        if (!e) e = cudaEventRecord(u.b[idx[k]].ev, (cudaStream_t)st);
    }
    if (e) {
        if (g.ent->kc11) gdec_fail("kc10: GPU landing: %s",cudaGetErrorString((cudaError_t)e));
        fprintf(stderr, "stbl: STBL_GDEC: a launch failed (%s): the GPU path off, its pieces to the CPU\n", cudaGetErrorString((cudaError_t)e));
        g.off = true;
        for (int k = 0; k < n; k++) {
            GdecBuf &x = g.gb[idx[k]];
            x.gpu = false, g.held--, g.n_fail++;
            if (gdec_start(m, g, idx[k], u.b[idx[k]])) {
                u.b[idx[k]].state = 5;
            } else {  // (not reached: gdec_take took coded pieces only)
                uring_done(m, u.b[idx[k]].rq, false);
                u.b[idx[k]].state = 0;
            }
        }
        return;
    }
    for (int k = 0; k < n; k++) u.b[idx[k]].state = 2, g.gb[idx[k]].t_launch = now, gdec_h(g, 0, now - g.gb[idx[k]].t_read);
    g.n_launches++, g.n_launched += n;
}

// The reader loop's first step: the waiting pieces launched; the prefetch pieces whose layer has routed them noted (slack); the
// main stream sampled while the GPU's pieces are in flight. True while pieces wait (the loop polls).
bool gdec_pump(stbl_model *m, GdecStore &g) {
    Uring &u = *m->ur;
    const int64_t now = ent_now();
    int wait = 0, fly = 0;
    for (int i = 0; i < (int)u.b.size(); i++) {
        Uring::Buf &bf = u.b[i];
        GdecBuf &x = g.gb[i];
        if (!bf.state) continue;
        if (x.gpu) (bf.state == 6 ? wait : fly)++;
        if (x.t_read && !x.dem && x.job && !x.t_need && x.job->fate.load(std::memory_order_relaxed) == 1) {
            x.t_need = now, gdec_h(g, 6, now - x.t_read);
            if (x.cls == 2) {  // (third version) a prefetch piece's slack
                if (g.v4) stbl_gdec_q(&g.r4.slack, (now - x.t_read) / 1e6);
                else stbl_gdec_est(&g.rt.slack, (now - x.t_read) / 1e6);
            }
        }
    }
    if (g.aw_auto && now - g.t_busy >= 50000) {  // (fourth version) the decode threads busy at once; the awake ones wanted
        g.t_busy = now;
        stbl_gdec_q(&g.busy, g.nth - g.aw.nwait.load(std::memory_order_relaxed));
        if (now - g.t_want >= 10000000) {
            const int w = std::max(1, std::min(g.aw_max, (int)ceil(g.busy.q90) + 1));
            g.aw.want.store(w, std::memory_order_relaxed);
            g.t_want = now, g.n_want++, g.sum_want += w;
        }
    }
    if (fly && g.t_ov && now - g.t_ov >= 100000) {  // a sample every 100 us at most
        const int idle = gdec_idle(m, u);
        (idle < 0 ? g.ov_unknown : idle ? g.ov_idle : g.ov_busy) += now - g.t_ov;
        g.t_ov = now;
    } else if (fly && !g.t_ov) {
        g.t_ov = now;
    } else if (!fly) {
        g.t_ov = 0;
    }
    if (wait) gdec_launch(m, g, now, 0), gdec_launch(m, g, now, 1);
    return false;
}

// STBL_CACHE_CHECK: a GPU-decoded piece's slot bytes (got; nullptr: not read back) against the CPU decoder on the same coded bytes.
void gdec_versus_cpu(stbl_model *m, const Piece &pc, const uint8_t *coded, const EntBuf &x, const GdecBuf &y, const uint8_t *got) {
    const GdecEnt &s = *m->gdec->ent;
    uint8_t *cpu = new uint8_t[ent::kPiece + 16], *tmp = new uint8_t[entx_kSub + 16];
    stbl_entx_decode_units(coded, &x.h, &s.tables[x.h.table], s.S, y.nr, 0, 32, cpu, tmp);  // stbl/gdec_cpu.cpp
    const bool same = got && !memcmp(cpu, got, pc.bytes);
    delete[] cpu;
    delete[] tmp;
    m->gdec->cc_n++;
    if (!same) {
        fprintf(stderr, "stbl: STBL_GDEC cache check: layer %d expert %d piece at %llu: the GPU decode differs from the CPU decode\n", pc.layer,
                pc.e, (unsigned long long)pc.off);
        throw std::runtime_error("STBL_GDEC: the GPU decode differs from the CPU decode");
    }
}

// A landed piece (state 2 done; ok: its event passed), before uring_done: the cache check, the counts, its batch (the last piece
// of a batch when its UrWait still waits for one: uring_done is what lets the host go on).
void gdec_done(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf, bool ok) {
    GdecBuf &x = g.gb[i];
    if (!ok && g.ent->kc11)
        gdec_fail("kc10: failed landing event, layer %d expert %d offset %llu (check index and CUDA errors)",
                  bf.rq.pc.layer,bf.rq.pc.e,(unsigned long long)bf.rq.pc.off);
    if (ok && !m->cc_fd.empty()) gdec_cache_check(m, bf.rq.pc, x.gpu ? bf.src[0] : nullptr, &g.buf[i]);
    const int64_t now = ent_now();
    if (x.gpu) {
        g.held--;
        gdec_h(g, 1, now - x.t_launch);
        if (x.t_need) g.n_late++;
    }
    if (x.cls >= 0 && x.t_read) {  // (third version) the estimators, the landings by side and class
        const int side = x.gpu ? x.dest : 0;
        const double got = (now - x.t_read) / 1e6;
        if (ok && g.v4) stbl_gdec_q(side == 2 ? &g.r4.ro : side ? &g.r4.ri : &g.r4.wc, side ? got / std::max(x.base, 1e-3) : got - x.qms);
        else if (ok && side) stbl_gdec_est(side == 2 ? &g.rt.ro : &g.rt.ri, got / std::max(x.base, 1e-3));
        else if (ok) stbl_gdec_est(&g.rt.wc, got - x.qms);
        gdec_h3(g, (x.cls ? 3 : 0) + side, now - x.t_read);
        if (side == 2) g.ov_kernel_ms += (now - x.t_launch) / 1e6, gdec_h3(g, 6, now - x.t_launch);
        if (x.cls) (x.t_need ? g.pf_late : g.pf_early)[side]++;
    }
    if (x.t_read && x.dem) gdec_h(g, x.gpu ? 2 : 3, now - x.t_read);
    if (x.t_read && !x.dem && x.job && !x.t_need) g.pf_unneeded++;
    if (ok && bf.rq.left && x.left == bf.rq.left) {
        for (int j = 0; j < 64; j++) {
            GdecBatch &b = g.bat[j];
            if (b.left != bf.rq.left) continue;
            (x.gpu ? b.ngpu : b.ncpu)++;
            if (bf.rq.left->load() == 1) {  // the batch's last piece
                gdec_h(g, 4, now - b.t_last), gdec_h(g, 5, now - b.t_first);
                g.n_bat++, g.bat_gpu += b.ngpu, g.bat_all += b.ngpu + b.ncpu;
                b = GdecBatch{};
            }
            break;
        }
    }
    x.gpu = x.dem = false, x.t_read = x.t_launch = x.t_need = 0, x.left = nullptr, x.job = nullptr;
}

// GDEC copy of ent_hist
// GDEC {
//G void ent_hist(EntStore &s, bool dem, int stage, int64_t ns) {  // the reader thread only
void gdec_hist(GdecEnt &s, bool dem, int stage, int64_t ns) {  // the reader thread only
// GDEC }
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    s.hist[dem][stage][b]++;
}

// (third version) STBL_GDEC_SPIN_US: before a decode thread waits on the queue, it spins up to g->spin_ns while no work item is
// queued, so that work arriving soon is taken without a wake-up. Counts the spins that got work and those that went to sleep.
void gdec_spin(GdecStore *g, int cpu) {  // cpu: the thread's (-1: not pinned, never awake)
    if (g->v4) {  // (fourth version) waiting from here to gdec_wait's end; the awake ones do not spin
        g->aw.nwait.fetch_add(1, std::memory_order_relaxed);
        if (g->aw_on && cpu >= 0 && stbl_gdec_awake_role(&g->aw)) return;
    }
    if (!g->spin_ns || g->nq.load(std::memory_order_acquire)) return;
    const int64_t t0 = ent_now();
    while (!g->nq.load(std::memory_order_acquire)) {
        if (ent_now() - t0 > g->spin_ns) {
            g->n_spin_sleep.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    g->n_spin_hit.fetch_add(1, std::memory_order_relaxed);
}

// The copied decode threads' wait for work (the condition variable's, as ents::worker waits); fourth version: an awake thread waits
// in stbl_gdec_awake_wait with the mutex released (lk owns it again on return), the others on the condition variable; the count of threads waiting goes down.
void gdec_wait(GdecStore *g, std::unique_lock<std::mutex> &lk, int cpu) {
    const auto ready = [&] { return g->stop || !g->q.empty() || !g->qd.empty(); };
    if (!g->v4) return g->cv.wait(lk, ready);
    while (!ready()) {
        if (g->aw_on && cpu >= 0 && stbl_gdec_awake_role(&g->aw)) {  // the mutex itself, not lk's unlock / lock: no new caller of those instances
            g->mu.unlock();
            stbl_gdec_awake_wait(&g->aw);  // stbl/gdec_cpu.cpp
            g->mu.lock();
        } else {
            g->cv.wait(lk);
        }
    }
    g->aw.nwait.fetch_sub(1, std::memory_order_relaxed);
}

// GDEC copy of ents::worker
// GDEC {
//G void worker(EntStore *s, int cpu) {
void gdec_worker(GdecStore *g, int cpu) {
    GdecEnt *s = g->ent;
// GDEC }
    if (cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    std::vector<uint8_t> tmp(ent::kSubVals + 16);
    for (;;) {
        // GDEC {
        //G EntWork w;
        GdecWork w;
        // GDEC }
        // GDEC {
        gdec_spin(g, cpu);
        // GDEC }
        {
            // GDEC {
            //G std::unique_lock<std::mutex> lk(s->mu);
            std::unique_lock<std::mutex> lk(g->mu);
            // GDEC }
            // GDEC {
            //G s->cv.wait(lk, [&] { return s->stop || !s->q.empty() || !s->qd.empty(); });
            gdec_wait(g, lk, cpu);
            // GDEC }
            // GDEC {
            //G if (!s->qd.empty()) {  // a piece the engine waits for
            if (!g->qd.empty()) {  // a piece the engine waits for
            // GDEC }
                // GDEC {
                //G w = s->qd.front();
                w = g->qd.front();
                // GDEC }
                // GDEC {
                //G s->qd.pop_front();
                g->qd.pop_front();
                // GDEC }
            // GDEC {
            //G } else if (s->q.empty()) {
            } else if (g->q.empty()) {
            // GDEC }
                return;  // stop
            } else {
                // GDEC {
                //G auto it = s->q.begin();
                auto it = g->q.begin();
                // GDEC }
                if (s->prio)  // a prefetch piece whose layer has routed it: the layer waits for it now
                    // GDEC {
                    //G for (auto j = s->q.begin(); j != s->q.end(); ++j)
                    for (auto j = g->q.begin(); j != g->q.end(); ++j)
                    // GDEC }
                        if (j->b->job && j->b->job->fate.load(std::memory_order_relaxed) == 1) {
                            if (j != it) s->n_late.fetch_add(1, std::memory_order_relaxed);
                            it = j;
                            break;
                        }
                w = *it;
                // GDEC {
                //G s->q.erase(it);
                g->q.erase(it);
                // GDEC }
            }
        }
        // GDEC {
        g->nq.fetch_sub(1, std::memory_order_relaxed);
        // GDEC }
        const auto t0 = std::chrono::steady_clock::now();
        if (s->stats) {
            int64_t z = 0;
            w.b->t_start.compare_exchange_strong(z, ent_now());
        }
        // GDEC {
        //G stbl_ent_decode_subs(w.b->src, &w.b->h, &s->tables[w.b->h.table], w.sb0, w.sb1, w.b->dec, tmp.data());  // stbl/ent_decode.cpp
        stbl_entx_decode_units(w.b->src, &w.b->h, &s->tables[w.b->h.table], s->S, w.nr, w.sb0, w.sb1, w.b->dec, tmp.data());  // stbl/gdec_cpu.cpp
        // GDEC }
        s->busy_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                             std::memory_order_relaxed);
        if (s->stats && w.b->left.load(std::memory_order_relaxed) == 1) w.b->t_end.store(ent_now(), std::memory_order_relaxed);  // likely the last
        w.b->left.fetch_sub(1, std::memory_order_release);
    }
}

// GDEC copy of ent_read_bytes
// GDEC {
//G uint64_t ent_read_bytes(const stbl_model *m, const Piece &pc) {
uint64_t gdec_read_bytes(const stbl_model *m, const Piece &pc) {
// GDEC }
    // GDEC {
    //G const EntStore &s = *m->ent;
    const GdecEnt &s = *m->gdec->ent;
    // GDEC }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return pc.bytes;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece] & 0x7fffffffu;
    return ((uint64_t)v + 4095) / 4096 * 4096;
}

// GDEC copy of ent_start
// GDEC {
//G bool ent_start(stbl_model *m, int i, const Uring::Buf &bf) {
bool gdec_start(stbl_model *m, GdecStore &g, int i, const Uring::Buf &bf) {
// GDEC }
    // GDEC {
    //G EntStore &s = *m->ent;
    GdecEnt &s = *g.ent;
    // GDEC }
    const Piece &pc = bf.rq.pc;
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return false;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece];
    if (v & 0x80000000u) {
        s.n_raw.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // GDEC {
    //G EntBuf &b = s.buf[i];
    EntBuf &b = g.buf[i];
    const uint32_t nr = s.seg_nr[gdec_seg(s, pc.off)];
    // GDEC }
    // GDEC {
    //G b.src = bf.src[0], b.bad = !ent::header(b.src, v, b.h) || b.h.n != pc.bytes || b.h.table >= s.tables.size();
    b.src = bf.src[0], b.bad = !stbl_entx_header(b.src, v, s.S, nr, &b.h) || b.h.n != pc.bytes || b.h.table >= (uint32_t)s.ntab;
    // GDEC }
    if (b.bad) {
        s.n_bad.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr, "stbl: STBL_ENT: layer %d expert %d at %llu: not a coded piece\n", pc.layer, pc.e, (unsigned long long)pc.off);
        b.left.store(0);
        return true;
    }
    const int n = std::min<int>(s.items, b.h.nsub);
    b.left.store(n, std::memory_order_relaxed);
    if (s.stats) b.demand = bf.rq.left || bf.rq.dem, b.t_read = ent_now(), b.t_start.store(0), b.t_end.store(0);
    b.job = bf.rq.job.get();
    const bool dem = s.prio && (bf.rq.left || bf.rq.dem);  // the engine waits for it: a demand read, a promoted prefetch
    {
        // GDEC {
        //G std::lock_guard<std::mutex> lk(s.mu);
        std::lock_guard<std::mutex> lk(g.mu);
        // GDEC }
        // GDEC {
        //G if (s.stats) s.qlen[std::min<size_t>((s.qd.size() + (dem ? 0 : s.q.size())) / std::max(n, 1), 63)]++;  // pieces waiting ahead of this one
        if (s.stats) s.qlen[std::min<size_t>((g.qd.size() + (dem ? 0 : g.q.size())) / std::max(n, 1), 63)]++;  // pieces waiting ahead of this one
        // GDEC }
        // GDEC {
        //G std::deque<EntWork> &q = dem ? s.qd : s.q;
        std::deque<GdecWork> &q = dem ? g.qd : g.q;
        // GDEC }
        // GDEC {
        //G for (int k = 0; k < n; k++) q.push_back({&b, b.h.nsub * k / n, b.h.nsub * (k + 1) / n});
        for (int k = 0; k < n; k++) q.push_back({&b, b.h.nsub * k / n, b.h.nsub * (k + 1) / n, nr});
        g.nq.fetch_add(n, std::memory_order_release);
        // GDEC }
    }
    // GDEC {
    //G s.cv.notify_all();
    g.cv.notify_all();
    // GDEC }
    s.n_dec.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// GDEC copy of ent_cache_check
// GDEC {
//G void ent_cache_check(stbl_model *m, const Piece &pc) {
void gdec_cache_check(stbl_model *m, const Piece &pc, const uint8_t *coded, const EntBuf *x) {  // coded: a GPU decode's piece
// GDEC }
    if (m->cc_fd.empty()) return;
    // GDEC {
    //G const EntStore &s = *m->ent;
    const GdecEnt &s = *m->gdec->ent;
    // GDEC }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return cache_check(m, pc);
    const int fi = s.fd2file[pc.fd];
    const uint64_t e = pc.off / s.stride, rem = pc.off % s.stride;
    int p = 0;
    while (p + 1 < (int)s.dseg_at.size() && s.dseg_at[p + 1] <= rem) p++;
    // GDEC {
    //G const ExpSrc &os = s.orig[fi].src[p][e];
    const GdecOrig &os = gdec_orig(s, fi, p, e);
    // GDEC }
    // the buffered descriptor by a scan, not cc_fd.find: a second caller of that template stops GCC inlining it into cache_check,
    // a protected function (fncmp 11-25); STBL_CACHE_CHECK only, a few dozen descriptors
    const std::pair<const int, int> *it = nullptr;
    for (const auto &kv : m->cc_fd)
        if (kv.first == m->rfd[os.shard]) it = &kv;
    if (!it) return;
    std::vector<uint8_t> want(pc.bytes), got(pc.bytes + pc.sbytes);
    const bool rd = pread(it->second, want.data(), pc.bytes, (off_t)(os.w + rem - s.dseg_at[p])) == (ssize_t)pc.bytes;
    // GDEC {
    //G bool same = rd && cudaMemcpy(got.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) == cudaSuccess && !memcmp(got.data(), want.data(), pc.bytes);
    const bool back = m->gdec->p7 ? gdec_p7_back(m, pc, got.data()) : cudaMemcpy(got.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    bool same = rd && back && !memcmp(got.data(), want.data(), pc.bytes);
    if (coded) gdec_versus_cpu(m, pc, coded, *x, m->gdec->gb[x - m->gdec->buf], back ? got.data() : nullptr);  // the GPU's bytes against the CPU decoder's
    // GDEC }
    if (same && pc.sbytes)
        same = cudaMemcpy(got.data() + pc.bytes, pc.sdst, pc.sbytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
               (!pc.shost || !memcmp(got.data() + pc.bytes, pc.shost, pc.sbytes));
    m->cc_n++;
    if (!same && m->cc_bad++ < 8)
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: layer %d expert %d piece at %llu (decoded) differs from the checkpoint\n", pc.layer, pc.e,
                (unsigned long long)pc.off);
}

// GDEC copy of ent_bufs
// GDEC {
//G void ent_bufs(stbl_model *m, int n) {
void gdec_bufs(stbl_model *m, int n) {
    GdecStore &g = *m->gdec;
// GDEC }
    // GDEC {
    //G EntStore &s = *m->ent;
    GdecEnt &s = *g.ent;
    // GDEC }
    // GDEC {
    //G s.buf.reset(new EntBuf[n]);
    g.buf = new EntBuf[n], g.gb = new GdecBuf[n];
    // GDEC }
    // GDEC {
    //G s.nbuf = n;
    g.nbuf = n;
    // GDEC }
    // GDEC {
    //G for (int i = 0; i < n; i++) CK(cudaMallocHost(&s.buf[i].dec, ent::kPiece + 16));
    for (int i = 0; i < n; i++) CK(cudaMallocHost(&g.buf[i].dec, ent::kPiece + 16));
    for (int i = 0; i < n && g.mode; i++)  // the stages as the GPU reads them; none: every piece to the CPU
        if (!(g.gb[i].din = stbl_gdec_devptr(m->ur->b[i].stage))) g.off = true;
    for (int i = 0; i < n && g.p7; i++) g.gb[i].ddec = stbl_gdec_devptr(g.buf[i].dec);  // STBL_GDEC_P7: the transcode reads them
    if (s.kc11) for (int i = 0; i < n; ++i)
        if (!g.gb[i].ddec) gdec_fail("kc10: unmapped reader decode buffer %d",i);
    // GDEC }
    // GDEC {
    //G for (int t = 0; t < s.items; t++) s.th.emplace_back(ents::worker, &s, t < (int)s.cpus.size() ? s.cpus[t] : -1);  // the decode threads
    g.th = new std::thread[s.items], g.nth = s.items;
    for (int t = 0; t < s.items; t++) g.th[t] = std::thread(gdec_worker, &g, t < (int)s.cpus.size() ? s.cpus[t] : -1);  // the decode threads
    // GDEC }
}

// GDEC copy of uring_loop_ent
// GDEC {
//G void uring_loop_ent(stbl_model *m) {
void gdec_uring_loop(stbl_model *m) {
// GDEC }
// ENT }
    Uring &u = *m->ur;
    int reading = 0, extra = 0;  // reads in flight; of them, STBL_DIRECT_SLOT reads past a piece's first two
    const char *dd = getenv("STBL_DS_DEBUG");  // STBL_DS_DEBUG=1: log submissions, completions and stalls
    const bool dbg = dd && dd[0] && atoi(dd);
    long dbg_n = 0;
    auto dbg_t = std::chrono::steady_clock::now();
    if (u.cpu >= 0) {  // STBL_IO_CPU
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(u.cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    // ENT {
    // GDEC {
    //G ent_bufs(m, (int)u.b.size());
    gdec_bufs(m, (int)u.b.size());
    // GDEC }
    // GDEC {
    //G EntStore &es = *m->ent;
    GdecEnt &es = *m->gdec->ent;
    // GDEC }
    // GDEC {
    GdecStore &gs = *m->gdec;
    // GDEC }
    // STBL_PF_DEFER's staged reader buffers, as u.staged in uring_loop but of a type of its own: a second user of std::deque<int>'s
    // push (emplace_back<int>, _M_reallocate_map) stops GCC inlining them into uring_loop, a protected function (fncmp 11-25).
    // GDEC {
    //G std::deque<unsigned> staged;
    std::deque<uint16_t> staged;  // (a type of its own: uring_loop_ent's std::deque<unsigned> keeps its one user)
    // GDEC }
    // ENT }
    for (;;) {
        bool copying = false;
        // GDEC {
        copying |= gdec_pump(m, gs);  // the GPU's pieces: launched
        // GDEC }
        // ENT {
        for (int i = 0; i < (int)u.b.size(); i++) {  // decode done: land as uring_loop lands a read piece (below)
            Uring::Buf &bf = u.b[i];
            if (bf.state != 5) continue;
            // GDEC {
            //G EntBuf &x = es.buf[i];
            EntBuf &x = gs.buf[i];
            // GDEC }
            if (x.left.load(std::memory_order_acquire)) {
                copying = true;  // polled, not slept on
                continue;
            }
            if (x.bad) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.src[0] = x.dec;
            if (es.stats) {  // STBL_ENT_STATS
                const int64_t now = ent_now(), t1 = x.t_start.load(), t2 = x.t_end.load() ? x.t_end.load() : now;
                // GDEC {
                //G ent_hist(es, x.demand, 0, (t1 ? t1 : now) - x.t_read), ent_hist(es, x.demand, 1, t2 - (t1 ? t1 : t2));
                gdec_hist(es, x.demand, 0, (t1 ? t1 : now) - x.t_read), gdec_hist(es, x.demand, 1, t2 - (t1 ? t1 : t2));
                // GDEC }
                // GDEC {
                //G ent_hist(es, x.demand, 2, now - t2), ent_hist(es, x.demand, 3, now - x.t_read);
                gdec_hist(es, x.demand, 2, now - t2), gdec_hist(es, x.demand, 3, now - x.t_read);
                // GDEC }
            }
            if (!bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged (decoded)
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                // GDEC {
                //G staged.push_back((unsigned)i);
                staged.push_back((uint16_t)i);
                // GDEC }
                m->pf_staged++;
                continue;
            }
            // GDEC {
            //G if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
            if (gdec_land(m, bf) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
            // GDEC }
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
            copying = true;
        }
        // ENT }
        for (Uring::Buf &bf : u.b) {
            if (bf.state != 2) continue;
            const cudaError_t q = cudaEventQuery(bf.ev);
            if (q == cudaErrorNotReady) {
                copying = true;
                continue;
            }
            // ENT {
            //O if (q == cudaSuccess && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);  // STBL_CACHE_CHECK: the staged piece in its slot
            // GDEC {
            //G if (q == cudaSuccess && !m->cc_fd.empty()) ent_cache_check(m, bf.rq.pc);  // decoded pieces against the checkpoint
            gdec_done(m, gs, (int)(&bf - u.b.data()), bf, q == cudaSuccess);  // the cache check (a GPU piece also against the CPU decode), counts
            // GDEC }
            // ENT }
            uring_done(m, bf.rq, q == cudaSuccess);
            bf.state = 0;
        }
        // ENT {
        //O if (!u.staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
        if (!staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
        // ENT }
            const bool idle = m->gpu_wait.load() && cudaEventQuery(m->idle_ev) == cudaSuccess;
            int short_ = u.depth;
            for (const Uring::Buf &bf : u.b) short_ -= bf.state == 0;
            // ENT {
            //O for (auto it = u.staged.begin(); it != u.staged.end();) {
            for (auto it = staged.begin(); it != staged.end();) {
            // ENT }
                Uring::Buf &bf = u.b[*it];
                const int st = bf.rq.job->state.load();
                if (st == 6 || st == 3) {
                    if (m->pf_abandon) {
                        std::lock_guard<std::mutex> lk(m->pf_mu);
                        if (--bf.rq.job->inflight == 0 && st == 6) (bf.rq.job->nur ? m->nur_freed : m->pf_free).push_back(bf.rq.job->slot);
                    }
                    trace_ev(m, 'U', bf.rq.pc.layer, bf.rq.pc.e);
                    m->pf_unused++;
                    bf.rq = UrReq();
                    bf.state = 0;
                    // ENT {
                    //O it = u.staged.erase(it);
                    it = staged.erase(it);
                    // ENT }
                    continue;
                }
                const bool urgent = bf.rq.job->urgent.load();
                if (!urgent && !idle && short_ <= 0) {
                    ++it;
                    continue;
                }
                if (!urgent && idle) m->pf_idle_copied++;
                short_--;
                trace_ev(m, 'C', bf.rq.pc.layer, bf.rq.pc.e);
                // GDEC {
                //G if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                if (gdec_land(m, bf) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                // GDEC }
                    uring_done(m, bf.rq, false);
                    bf.state = 0;
                } else {
                    bf.state = 2;
                    copying = true;
                }
                // ENT {
                //O it = u.staged.erase(it);
                it = staged.erase(it);
                // ENT }
            }
        }
        // ENT {
        if (es.stats) {  // STBL_ENT_STATS: every reader buffer taken, and a demand read waiting for one
            es.full_polls_all++;
            bool full = true;
            for (const Uring::Buf &b2 : u.b) full &= b2.state != 0;
            if (full) {
                es.full_polls++;
                std::lock_guard<std::mutex> lk(u.mu);
                es.full_wait += !u.demand.empty();
            }
        }
        // ENT }
        // GDEC {
        gs.cpu_busy = gdec_cpu_busy(gs, u);  // reads start while the buffers not the GPU's are below the depth, as without it
        // GDEC }
        unsigned tail = *u.sq_tail, queued = 0, qextra = 0;
        for (int i = 0; i < (int)u.b.size(); i++) {
            Uring::Buf &bf = u.b[i];
            // GDEC {
            if (!bf.state && gs.cpu_busy >= u.depth) continue;
            // GDEC }
            if (bf.state || reading - extra + (int)(queued - qextra) >= 2 * u.depth || !uring_next(m, bf.rq)) continue;
            const Piece &pc = bf.rq.pc;
            int nr = 0;
            auto sub = [&](uint8_t *buf, uint64_t start, uint64_t len, uint64_t need, int bi) {
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = u.fixed && bi >= 0 ? IORING_OP_READ_FIXED : IORING_OP_READ;
                e->fd = pc.fd, e->off = start, e->addr = (uint64_t)buf, e->len = (unsigned)len;
                e->buf_index = (uint16_t)std::max(bi, 0), e->user_data = (uint64_t)i * 8 + nr;
                bf.need[nr] = need;
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, queued++, qextra += nr >= 2, nr++;
            };
            bf.nf = 0;
            bf.src[1] = pc.shost;  // resident companion scales: copied, not read
            for (int r = 0; r < (pc.sbytes && !pc.shost ? 2 : 1); r++) {  // codes, scales
                // ENT {
                //O const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : pc.bytes;
                // GDEC {
                //G const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : ent_read_bytes(m, pc);  // coded bytes
                const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : gdec_read_bytes(m, pc);  // coded bytes
                // GDEC }
                // ENT }
                if (pc.dir) {  // STBL_DIRECT_SLOT: the aligned middle into the slot, the head / tail blocks into the stage
                    uint8_t *dst = r ? pc.sdst : pc.dst;
                    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
                    auto frag = [&](uint64_t s, uint64_t e2, uint64_t from, uint8_t *to, uint64_t n) {  // blocks [s, e2)
                        uint8_t *fb = bf.stage + (uint64_t)bf.nf * 2 * A;
                        bf.fsrc[bf.nf] = fb + (from - s), bf.fdst[bf.nf] = to, bf.flen[bf.nf] = (uint32_t)n, bf.nf++;
                        sub(fb, s, e2 - s, from + n - s, i);
                    };
                    if (a1 <= a0) frag(off / A * A, (end + A - 1) / A * A, off, dst, bytes);
                    else {
                        sub(dst + (a0 - off), a0, a1 - a0, a1 - a0, -1);
                        if (off < a0) frag(a0 - A, a0, off, dst, a0 - off);
                        if (a1 < end) frag(a1, a1 + A, a1, dst + (a1 - off), end - a1);
                    }
                    continue;
                }
                const uint64_t start = m->direct ? off & ~(kAlign - 1) : off;
                uint8_t *buf = pc.nur ? (r ? pc.sdst : pc.dst) - (off - start) : bf.stage + (r ? kScaleAt : 0);  // STBL_NURSERY: in place
                const uint64_t need = off - start + bytes;
                bf.src[r] = buf + (off - start);
                int bi = i;  // STBL_NURSERY: the registered chunk holding buf, or a plain read
                if (pc.nur) {
                    bi = -1;
                    for (int c = 0; u.nur_buf >= 0 && c < (int)m->nur_chunk.size(); c++)
                        if (buf >= m->nur_chunk[c].first && buf < m->nur_chunk[c].first + m->nur_chunk[c].second) bi = u.nur_buf + c;
                }
                sub(buf, start, m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need, need, bi);
            }
            bf.state = 1, bf.reads = nr, bf.bad = false, bf.got = 0;
            // GDEC {
            gs.cpu_busy++;
            // GDEC }
            if (dbg && dbg_n++ < 400)
                fprintf(stderr, "stbl: ds-debug piece buf %d layer %d e %d dir %d reads %d nf %d\n", i, pc.layer, pc.e, (int)pc.dir, nr, bf.nf);
            trace_ev(m, bf.rq.left ? 'D' : bf.rq.bg ? 'B' : 'Q', pc.layer, pc.e);
        }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        reading += (int)queued, extra += (int)qextra;
        if (dbg && queued && (queued > u.sq_n || dbg_n++ < 400))
            fprintf(stderr, "stbl: ds-debug submit %u (extra %u) reading %d extra %d sq %u%s\n", queued, qextra, reading, extra,
                    u.sq_n, queued > u.sq_n ? " SQ OVERFLOW" : "");
        if (dbg && reading && std::chrono::steady_clock::now() - dbg_t > std::chrono::seconds(2)) {
            dbg_t = std::chrono::steady_clock::now();
            fprintf(stderr, "stbl: ds-debug stall? reading %d extra %d copying %d staged %zu bufs:", reading, extra, (int)copying,
                    // ENT {
                    //O u.staged.size());
                    staged.size());
                    // ENT }
            for (int i = 0; i < (int)u.b.size(); i++)
                if (u.b[i].state) fprintf(stderr, " %d:s%d/r%d", i, u.b[i].state, u.b[i].reads);
            fprintf(stderr, "\n");
        }
        // ENT {
        //O if (!reading && !copying && !(m->gpu_wait.load() && !u.staged.empty())) {
        if (!reading && !copying && !(m->gpu_wait.load() && !staged.empty())) {
        // ENT }
            std::unique_lock<std::mutex> lk(u.mu);
            if (u.stop) break;
            if (u.demand.empty()) u.cv.wait_for(lk, std::chrono::milliseconds(1));
            continue;
        }
        bool spin = u.spin == 2 && reading;  // STBL_IO_SPIN: poll the completion queue instead of sleeping in it
        for (const Uring::Buf &bf : u.b)
            if (u.spin == 1 && bf.state == 1 && (bf.rq.left || bf.rq.dem)) spin = true;
        const unsigned wait = reading && !copying && !spin ? 1 : 0;  // pending copies are polled
        if (syscall(__NR_io_uring_enter, u.fd, queued, wait, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
        unsigned head = *u.cq_head, reaped = 0;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];
            Uring::Buf &bf = u.b[c.user_data / 8];
            head++, reaped++, reading--, extra -= c.user_data % 8 >= 2;
            if (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8]) bf.bad = true;
            if (c.res > 0) bf.got += (uint64_t)c.res;
            if (dbg && (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8] || dbg_n++ < 400))
                fprintf(stderr, "stbl: ds-debug cqe buf %llu read %llu res %d need %llu reads left %d reading %d\n",
                        (unsigned long long)(c.user_data / 8), (unsigned long long)(c.user_data % 8), c.res,
                        (unsigned long long)bf.need[c.user_data % 8], bf.reads - 1, reading);
            if (--bf.reads) continue;
            io_piece(m, bf.rq, bf.got);
            trace_ev(m, bf.rq.left ? 'Y' : bf.rq.bg ? 'b' : 'Z', bf.rq.pc.layer, bf.rq.pc.e);
            // ENT {
            // GDEC {
            //G if (!bf.bad && ent_start(m, (int)(c.user_data / 8), bf)) {
            if (!bf.bad && gdec_take(m, gs, (int)(c.user_data / 8), bf)) {
                bf.state = 6;  // to the GPU: gdec_pump launches it
                continue;
            }
            if (!bf.bad && gdec_start(m, gs, (int)(c.user_data / 8), bf)) {
            // GDEC }
                bf.state = 5;  // decoding (the loop's first step lands it)
                continue;
            }
            // ENT }
            if (bf.rq.pc.dir && !bf.bad) {  // STBL_DIRECT_SLOT: the head / tail bytes from the stage
                for (int k = 0; k < bf.nf; k++) memcpy(bf.fdst[k], bf.fsrc[k], bf.flen[k]);
                if (bf.rq.pc.shost) memcpy(bf.rq.pc.sdst, bf.rq.pc.shost, bf.rq.pc.sbytes);  // resident companion scales
            }
            if (bf.rq.pc.dir && !bf.bad && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);
            if (bf.rq.pc.nur || bf.rq.pc.dir) {  // STBL_NURSERY / STBL_DIRECT_SLOT: read in place, nothing to copy
                uring_done(m, bf.rq, !bf.bad);
                bf.state = 0;
                continue;
            }
            if (!bf.bad && !bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                // ENT {
                //O u.staged.push_back((int)(c.user_data / 8));
                // GDEC {
                //G staged.push_back((unsigned)(c.user_data / 8));
                staged.push_back((uint16_t)(c.user_data / 8));
                // GDEC }
                // ENT }
                m->pf_staged++;
                continue;
            }
            // GDEC {
            //G if (bf.bad || land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 ||
            if (bf.bad || gdec_land(m, bf) != 0 ||
            // GDEC }
                cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        // ENT {
        //O if (!reaped && (copying || !u.staged.empty() || spin)) std::this_thread::yield();
        if (!reaped && (copying || !staged.empty() || spin)) std::this_thread::yield();
        // ENT }
    }
}

// The load (after the reader's switches, where ent_late runs for ent's directories): with an x64 directory the decode threads'
// rule (gdec_xlate), STBL_GDEC read once, the GPU side set up and its self-test on real pieces (every block shape decoded on the
// GPU and compared with the CPU decode byte for byte: any difference refuses the load). Without an x64 directory nothing is set
// up (STBL_GDEC=1 says it is off).
void gdec_open(stbl_model *m) {
    const int mode = stbl_p7c_gdec();  // STBL_GDEC (with STBL_GDEC_AUTO: 1 unless set; stbl_p7c_decide)
    if (!m->gdec) {
        if (mode > 0) fprintf(stderr, "stbl: STBL_GDEC: needs an x64 directory (STBL_ENT=DIR with entx.manifest); off\n");
        return;
    }
    if (mode < 0 || mode > 1) gdec_fail("0 (the CPU decodes the x64 layout) or 1 (the GPU decodes demand pieces while the main stream is idle)");
    gdec_xlate(m);
    GdecStore &g = *m->gdec;
    GdecEnt &s = *g.ent;
    g.mode = mode;
    g.xdec = stbl_p7c_xdec();  // STBL_GDEC_XDEC (fourth version; with STBL_GDEC_AUTO: 1 unless set) before the decode threads start
    stbl_gdec_set_xdec(g.xdec);  // stbl/gdec_cpu.cpp (each load sets it: a load after another's)
    if (g.xdec) fprintf(stderr, "stbl: STBL_GDEC_XDEC: the decode threads use the variant x64 decoder (core/entx_fast.h)\n");
    g.tc = s.core_gbps > 0 ? ent::kPiece / (s.core_gbps * 1e9) * 1e3 : 1.0;  // ms: a piece on one decode CPU (the self-test)
    if (!mode) {
        fprintf(stderr, "stbl: STBL_GDEC: off (the x64 layout decoded on the CPU; a piece %.3f ms on a decode CPU)\n", g.tc);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto env = [](const char *k, int d) {
        const char *x = getenv(k);
        return x && x[0] ? atoi(x) : d;
    };
    g.nstreams = std::max(1, std::min(env("STBL_GDEC_STREAMS", 8), 32));
    g.hold = std::max(1, env("STBL_GDEC_HOLD", 32));
    if (const char *b = getenv("STBL_GDEC_BIAS"); b && b[0]) g.bias = atof(b);
    char err[512] = "";
    g.dev = stbl_gdec_open(s.tables, s.ntab, g.nstreams, err, (int)sizeof err);
    if (!g.dev) gdec_fail("%s", err);
    // the self-test's pieces: coded pieces spread over the derived files, as gdec_xlate picks its
    const char *paths[16];
    uint64_t offs[16];
    uint32_t lens[16], nrs[16], lgks[16];
    int n = 0;
    for (int i = 0; i < 16; i++) {
        const int fi = (int)((uint64_t)i * s.paths.size() / 16);
        const std::vector<uint32_t> &ln = s.len[fi];
        uint64_t k = (uint64_t)i * ln.size() / 16;
        while (k < ln.size() && (ln[k] & 0x80000000u || !ln[k])) k++;
        if (k == ln.size()) continue;
        const int p = gdec_seg(s, k * ent::kPiece);
        paths[n] = s.paths[fi].c_str(), offs[n] = k * ent::kPiece, lens[n] = ln[k], nrs[n] = s.seg_nr[p], lgks[n] = s.seg_lgk[p], n++;
    }
    g.kl = std::max(1, std::min(64, m->c.topk * (int)(s.stride / ent::kPiece)));  // a layer's demand at most: every routed expert missing
    const char *pv = getenv("STBL_GDEC_PF");
    g.pf = !(pv && pv[0] && !atoi(pv));  // the third version unless STBL_GDEC_PF=0
    g.v4 = g.pf && env("STBL_GDEC_SPLIT", 4) != 3;  // the fourth version unless STBL_GDEC_SPLIT=3
    g.r4.ov = g.v4 && env("STBL_GDEC_OV", 0) > 0;
    if (!stbl_gdec_selftest(g.dev, n, paths, offs, lens, nrs, lgks, g.kl, env("STBL_GDEC_TPB", 0), env("STBL_GDEC_SMS", 0), &g.test, g.pf && (!g.v4 || g.r4.ov),
                            env("STBL_GDEC_OV_SMS", 0), &g.ov, err, (int)sizeof err)) {
        stbl_gdec_close(g.dev);
        g.dev = nullptr;
        gdec_fail("%s", err);
    }
    stbl_gdec_info(g.dev, &g.nsm, &g.tpb, &g.sms, &g.nstreams);
    if (g.p7 && !s.kc11) {  // STBL_GDEC_P7: its GPU decode's block (stbl_gdec_open chose it from the kernel builds' attributes)
        int regs = 0;
        const int tpb7 = stbl_gdec_k7(g.dev, &regs);
        fprintf(stderr, stbl_p7c_str(kP7Tpb), tpb7, regs), fputs(stbl_p7c_str(kP7Nl), stderr);
    }
    g.tg1 = g.test.t1[g.test.pick], g.tgp = g.test.tl[g.test.pick] / g.kl;
    if (g.pf) {  // the third version: the split's numbers, the decode threads' spin
        GdecRoute &r = g.rt;
        const int op = g.ov.pick;
        r.tg1 = g.tg1, r.tgp = g.tgp, r.to1 = g.ov.to1[op], r.top = g.ov.top[op], r.dov = g.ov.d[op], r.bias = g.bias;
        r.nth = std::max(1, s.items), r.t_item = g.tc / r.nth;
        r.ri = GdecEst{1, 0.25, 0}, r.ro = GdecEst{1, 0.25, 0}, r.wc = GdecEst{r.t_item, r.t_item / 2, 0}, r.slack = GdecEst{0, 0, 0};
        g.wake_us = stbl_gdec_wake_us(s.cpus.empty() ? -1 : s.cpus[0], 50);  // stbl/gdec_cpu.cpp
        const char *sp = getenv("STBL_GDEC_SPIN_US");
        g.spin_ns = sp && sp[0] ? std::max(0, atoi(sp)) * 1000LL : (int64_t)(std::min(500.0, 4 * g.wake_us) * 1000);
    }
    if (g.v4) {  // the fourth version: the quantiles' starting values, the awake decode threads
        GdecRoute4 &q = g.r4;
        q.tg1 = g.rt.tg1, q.tgp = g.rt.tgp, q.to1 = g.rt.to1, q.top = g.rt.top, q.dov = g.rt.dov, q.bias = g.bias;
        q.nth = g.rt.nth, q.t_item = g.rt.t_item, q.share = 1;
        if (const char *cm = getenv("STBL_GDEC_CPU_MIN"); cm && cm[0]) q.cpu_min = atof(cm);
        q.wc = GdecQ{q.t_item, q.t_item, 2 * q.t_item, q.t_item / 2, 0};
        q.ri = q.ro = GdecQ{1, 1, 1, 0.25, 0};
        q.slack = GdecQ{0, 0, 0, 0, 0};
        g.nth = std::max(1, s.items);  // (gdec_bufs sets it again when it starts them)
        g.aw_max = std::max(1, std::min(g.nth, (int)s.cpus.size()));  // awake only pinned to the decode group's CPUs
        const int aw = env("STBL_GDEC_AWAKE", -1);
        g.aw.nq = &g.nq, g.aw.wfe = env("STBL_GDEC_AWAKE_WFE", 1) > 0 ? 1 : 0;
        g.aw_on = aw != 0, g.aw_auto = aw < 0;
        g.aw.want.store(aw < 0 ? g.aw_max : std::min(aw, g.aw_max));
        if (g.aw_on) g.awake_us = stbl_gdec_awake_us(s.cpus.empty() ? -1 : s.cpus[0], g.aw.wfe, 50);  // stbl/gdec_cpu.cpp
    }
    g.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    char sh[9 * 40 + 1] = "";
    for (int k = 0, at = 0; k < g.test.nshape; k++)
        at += snprintf(sh + at, sizeof sh - at, " %d/%d %.3f/%.3f%s", g.test.tpb[k], g.test.sms[k], g.test.t1[k], g.test.tl[k], k == g.test.pick ? "*" : "");
    fprintf(stderr, "stbl: STBL_GDEC: on, demand pieces while the main stream is idle: %d threads a block, %d SMs a launch of %d, %d streams, "
            "up to %d held, bias %.2f; self-test %d pieces (kL %d), identical to the CPU decode; t_g1 %.4f ms, t_gp %.4f ms, t_c %.4f ms; "
            "shapes (threads/SMs 1 piece/kL pieces ms):%s; %.1f ms at load\n", g.tpb, g.sms, g.nsm, g.nstreams, g.hold, g.bias, g.test.pieces,
            g.kl, g.tg1, g.tgp, g.tc, sh, g.load_ms);
    if (!g.pf) {
        fprintf(stderr, "stbl: STBL_GDEC v3: pf 0 (STBL_GDEC_PF=0: the second version's split, demand pieces only)\n");
        return;
    }
    char ov[4 * 60 + 1] = "";
    for (int k = 0, at = 0; k < g.ov.n; k++)
        at += snprintf(ov + at, sizeof ov - at, " %d/%.4f/%.4f/%.4f/%.3f%s", g.ov.sms[k], g.ov.to1[k], g.ov.top[k], g.ov.d[k], g.ov.tail[k],
                       k == g.ov.pick ? "*" : "");
    const char *sp = getenv("STBL_GDEC_SPIN_US");
    fprintf(stderr, "stbl: STBL_GDEC v3: pf 1 ov_sms %d ov_from %s probe_ms %.3f spin_us %lld spin_from %s wake_us %.1f t_item_ms %.4f "
            "threads %d bias %.2f overlap (SMs/t_o1/t_op/d/tail):%s\n", g.ov.sms[g.ov.pick], getenv("STBL_GDEC_OV_SMS") && getenv("STBL_GDEC_OV_SMS")[0] ? "env" : "self-test",
            g.ov.probe_ms, (long long)(g.spin_ns / 1000), sp && sp[0] ? "env" : "wake", g.wake_us, g.rt.t_item, g.rt.nth, g.bias, ov);
    if (!g.v4) {
        fprintf(stderr, "stbl: STBL_GDEC v4: split 3 (STBL_GDEC_SPLIT=3: the third version's split) xdec %d\n", (int)g.xdec);
        return;
    }
    fprintf(stderr, "stbl: STBL_GDEC v4: split 4 awake %s want %d of %d (max %d) wfe %d awake_us %.2f ov %d cpu_min %.3f xdec %d\n",
            !g.aw_on ? "off" : g.aw_auto ? "auto" : "env", g.aw.want.load(), g.nth, g.aw_max, g.aw.wfe, g.awake_us, g.r4.ov, g.r4.cpu_min, (int)g.xdec);
}

int gdec_extra(const stbl_model *m) { return m->gdec && m->gdec->mode ? m->gdec->hold : 0; }

void gdec_row(const char *name, const uint64_t *h) {
    uint64_t n = 0;
    char row[24 * 21 + 1];
    int at = 0;
    for (int b = 0; b < 24; b++) n += h[b], at += snprintf(row + at, sizeof row - at, " %llu", (unsigned long long)h[b]);
    fprintf(stderr, "stbl: STBL_GDEC_HIST %s n %llu log2us:%s\n", name, (unsigned long long)n, row);
}

// After the reader has stopped (in place of ent_close for an x64 directory): the copied decode threads joined, the counts printed
// (the GPU's, then STBL_ENT's lines as ent_close prints them, counting the CPU's pieces), the GPU side and the buffers freed.
void gdec_close(stbl_model *m) {
    GdecStore &g = *m->gdec;
    GdecEnt &s = *g.ent;
    if (g.p7) stbl_p7c_set_on(0);  // (the next load's shapes from an empty table)
    if (g.p7)
        fprintf(stderr, stbl_p7c_str(kP7Close),
                (unsigned long long)g.n_p7_gpu, (unsigned long long)g.n_p7_pack, (unsigned long long)g.n_p7_fail, (unsigned long long)g.n_p7_raw,
                g.p7_nraw, (unsigned long long)g.p7_slot,
                (unsigned long long)g.p7_fp8_slot, g.p7_scan_s);
    {
        std::lock_guard<std::mutex> lk(g.mu);
        g.stop = true;
    }
    if (g.v4) g.aw.stop.store(1), g.nq.fetch_add(0);  // (fourth version) the awake ones: a store to the line ends their wfe
    g.cv.notify_all();
    for (int t = 0; t < g.nth; t++) g.th[t].join();
    fprintf(stderr, "stbl: STBL_GDEC v2: mode %d; demand pieces GPU %llu, CPU %llu (not to the GPU: busy %llu, not asked %llu, the CPU first %llu, "
            "held full %llu, scales %llu, shape %llu, off %llu); prefetch pieces CPU %llu; GPU decoded %.3f GB; launches %llu (%llu pieces), "
            "launch failed %llu, held at most %d; batches %llu (their pieces %llu, on the GPU %llu), untracked %llu; prefetch slack: routed when "
            "read %llu, landed before routed %llu; GPU pieces in flight: main stream busy %.3f s, idle %.3f s, not asked %.3f s\n", g.mode,
            (unsigned long long)g.n_dem_gpu, (unsigned long long)g.n_dem_cpu, (unsigned long long)g.rej[0], (unsigned long long)g.rej[1],
            (unsigned long long)g.rej[2], (unsigned long long)g.rej[3], (unsigned long long)g.rej[4], (unsigned long long)g.rej[5],
            (unsigned long long)g.rej[6], (unsigned long long)g.n_pf_cpu, g.n_launched * (double)ent::kPiece / 1e9, (unsigned long long)g.n_launches,
            (unsigned long long)g.n_launched, (unsigned long long)g.n_fail, g.held_max, (unsigned long long)g.n_bat, (unsigned long long)g.bat_all,
            (unsigned long long)g.bat_gpu, (unsigned long long)g.n_bat_untracked, (unsigned long long)g.pf_need0, (unsigned long long)g.pf_unneeded,
            g.ov_busy / 1e9, g.ov_idle / 1e9, g.ov_unknown / 1e9);
    gdec_row("gpu_read->launch", g.hist[0]);
    gdec_row("gpu_launch->landed", g.hist[1]);
    gdec_row("demand_read->landed_gpu", g.hist[2]);
    gdec_row("demand_read->landed_cpu", g.hist[3]);
    gdec_row("batch_last_read->landed", g.hist[4]);
    gdec_row("batch_first_read->landed", g.hist[5]);
    gdec_row("prefetch_read->routed", g.hist[6]);
    if (g.pf) {  // the third version: sides x classes, the overlap, the estimators' end values, the spin
        const GdecRoute &r = g.rt;
        auto u = [](uint64_t x) { return (unsigned long long)x; };
        fprintf(stderr, "stbl: STBL_GDEC v3 route: cpu_dem %llu cpu_rpf %llu cpu_pf %llu gi_dem %llu gi_rpf %llu gi_pf %llu go_dem %llu go_rpf %llu "
                "go_pf %llu pf_gpu_gb %.3f ov_kernel_s %.3f ov_cost_s %.4f pf_late_cpu %llu pf_late_gi %llu pf_late_go %llu pf_early_cpu %llu "
                "pf_early_gi %llu pf_early_go %llu t_item_ms %.4f wc_ms %.4f wc_dev %.4f wc_n %llu ri %.3f ri_dev %.3f ri_n %llu ro %.3f "
                "ro_dev %.3f ro_n %llu slack_ms %.4f slack_dev %.4f slack_n %llu spin_us %lld spin_hit %llu spin_sleep %llu\n",
                u(g.n_route[0][0]), u(g.n_route[0][1]), u(g.n_route[0][2]), u(g.n_route[1][0]), u(g.n_route[1][1]), u(g.n_route[1][2]),
                u(g.n_route[2][0]), u(g.n_route[2][1]), u(g.n_route[2][2]), g.n_pf_gpu * (double)ent::kPiece / 1e9, g.ov_kernel_ms / 1e3,
                g.ov_pen_ms / 1e3, u(g.pf_late[0]), u(g.pf_late[1]), u(g.pf_late[2]), u(g.pf_early[0]), u(g.pf_early[1]), u(g.pf_early[2]),
                r.t_item, r.wc.m, r.wc.d, u(r.wc.n), r.ri.m, r.ri.d, u(r.ri.n), r.ro.m, r.ro.d, u(r.ro.n), r.slack.m, r.slack.d, u(r.slack.n),
                (long long)(g.spin_ns / 1000), u(g.n_spin_hit.load()), u(g.n_spin_sleep.load()));
        gdec_row("v3_dem_read->landed_cpu", g.h3[0]);
        gdec_row("v3_dem_read->landed_gpu_idle", g.h3[1]);
        gdec_row("v3_dem_read->landed_gpu_ovl", g.h3[2]);
        gdec_row("v3_pf_read->landed_cpu", g.h3[3]);
        gdec_row("v3_pf_read->landed_gpu_idle", g.h3[4]);
        gdec_row("v3_pf_read->landed_gpu_ovl", g.h3[5]);
        gdec_row("v3_ovl_launch->landed", g.h3[6]);
    }
    if (g.v4) {  // the fourth version: the quantiles' end values, the awake threads' time apart from the decode's
        const GdecRoute4 &q = g.r4;
        fprintf(stderr, "stbl: STBL_GDEC v4 route: ov %d cpu_min %.3f share %.4f wc_p10 %.4f wc_p50 %.4f wc_p90 %.4f wc_n %llu ri_p50 %.3f "
                "ri_p90 %.3f ri_n %llu ro_p50 %.3f ro_p90 %.3f ro_n %llu slack_p10 %.4f slack_p50 %.4f slack_p90 %.4f slack_n %llu awake %s "
                "wfe %d awake_us %.2f want_end %d want_mean %.2f want_n %llu busy_p50 %.2f busy_p90 %.2f busy_n %llu awake_s %.3f awake_hit %llu "
                "awake_back %llu decode_s %.3f threads %d xdec %d\n",
                q.ov, q.cpu_min, q.share, q.wc.q10, q.wc.q50, q.wc.q90, (unsigned long long)q.wc.n, q.ri.q50, q.ri.q90, (unsigned long long)q.ri.n,
                q.ro.q50, q.ro.q90, (unsigned long long)q.ro.n, q.slack.q10, q.slack.q50, q.slack.q90, (unsigned long long)q.slack.n,
                !g.aw_on ? "off" : g.aw_auto ? "auto" : "env", g.aw.wfe, g.awake_us, g.aw.want.load(), g.n_want ? (double)g.sum_want / g.n_want : (double)g.aw.want.load(),
                (unsigned long long)g.n_want, g.busy.q50, g.busy.q90, (unsigned long long)g.busy.n, g.aw.ns.load() / 1e9, (unsigned long long)g.aw.hit.load(),
                (unsigned long long)g.aw.back.load(), s.busy_ns.load() / 1e9, g.nth, (int)g.xdec);
    }
    if (!m->cc_fd.empty())
        fprintf(stderr, "stbl: STBL_GDEC cache check: %llu GPU pieces decoded again on the CPU, 0 differ\n", (unsigned long long)g.cc_n);
    if (s.stats) {  // STBL_ENT_STATS, as ent_close prints them
        for (int d = 0; d < 2; d++)  // (the stage names as literals: no table of pointers in stbl/model.cu's data)
            for (int st = 0; st < 4; st++) {
                const char *stage = st == 0 ? "read->start" : st == 1 ? "start->end" : st == 2 ? "end->landed" : "read->landed";
                uint64_t n = 0;
                char row[24 * 21 + 1];
                int at = 0;
                for (int b = 0; b < 24; b++) n += s.hist[d][st][b], at += snprintf(row + at, sizeof row - at, " %llu", (unsigned long long)s.hist[d][st][b]);
                fprintf(stderr, "stbl: STBL_ENT_STATS %s %s n %llu log2us:%s\n", d ? "demand" : "prefetch", stage, (unsigned long long)n, row);
            }
        char q[64 * 21 + 1];
        for (int i = 0, at = 0; i < 64; i++) at += snprintf(q + at, sizeof q - at, " %llu", (unsigned long long)s.qlen[i]);
        fprintf(stderr, "stbl: STBL_ENT_STATS queue_ahead_pieces:%s\n", q);
        fprintf(stderr, "stbl: STBL_ENT_STATS all_buffers_taken %llu of %llu reader polls, with a demand read waiting %llu\n",
                (unsigned long long)s.full_polls, (unsigned long long)s.full_polls_all, (unsigned long long)s.full_wait);
    }
    fprintf(stderr, "stbl: STBL_ENT: %llu pieces decoded (%.2f GB), %llu read as is, %llu not coded pieces; decode threads busy %.2f "
            "core-seconds\n", (unsigned long long)s.n_dec.load(), s.n_dec.load() * (double)ent::kPiece / 1e9, (unsigned long long)s.n_raw.load(),
            (unsigned long long)s.n_bad.load(), s.busy_ns.load() / 1e9);
    if (s.prio) fprintf(stderr, "stbl: STBL_ENT: %llu work items of prefetch pieces decoded ahead of others (their layer had routed them)\n",
                        (unsigned long long)s.n_late.load());
    if (g.dev) stbl_gdec_close(g.dev);
    for (int i = 0; i < g.nbuf; i++) cudaFreeHost(g.buf[i].dec);
    delete[] g.buf;
    delete[] g.gb;
    delete[] g.th;
    delete[] s.tables;
    delete g.ent;
    delete m->gdec;
    m->gdec = nullptr;
}
