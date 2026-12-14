// STBL_ENT: the routed experts read in their entropy-coded form and decoded by CPU threads as they land (core/ent_format.h, whose header gives the
// design). A directory written by the converter (stbl/entconv.cpp, `stblarge ent-convert`) holds, per
// expert group, a file with every expert at its offset as is and every 2 MiB piece at its own offset as is, coded (the rest of
// the 2 MiB a hole). The load points the expert groups' segment tables at those files: the pieces, the cache slots and the
// expert kernels are as without it. The io_uring reader (uring_loop_ent, a copy of uring_loop with the hooks marked ENT) reads
// a piece's coded bytes only, hands its sub-blocks to the decode threads, and lands the decoded piece from a pinned buffer of its
// own with the usual copy. The cache holds the checkpoint's bytes. Default off: STBL_ENT unset or 0 leaves everything as it was.
//   STBL_ENT=1          the directory beside the checkpoint: its path + ".ent"
//   STBL_ENT=DIR        that directory
//   STBL_ENT_SAMPLE=N   experts decoded at load and compared with the checkpoint's bytes (default 4; 0: none)
//   STBL_ENT_THREADS=N  decode threads (default: the rule, core/ent_rule.h; measuring)
//   STBL_ENT_STATS=1    measuring (default off): each coded piece's read-done / decode-start / decode-end / landing times (demand and
//                       prefetch pieces apart), the decode queue's length, and how often every reader buffer was taken while a
//                       demand read waited; printed at the close
//   STBL_ENT_CPUS=a,b,. their CPUs (default: the rule's group, core/ent_rule.h; measuring)
//   STBL_ENT_PRIO=0     one decode queue in arrival order (default: the pieces the engine waits for decoded first; measuring)
// The decode threads' CPUs and count come from the rule in core/ent_rule.h, at the load (ent_threads): the lowest kind of core by
// cpu_capacity, and as many as the drive's calibrated speed needs by a self-test of the decode on those CPUs (tens of ms, printed;
// part of the load, run only with STBL_ENT).
// The manifest (ent.manifest) must name this checkpoint (model_type, config.json's CRC32C, every source shard's size and header
// CRC32C) and give, for every expert of every group read from the drive, the very source offsets of the recipe's segment table;
// each line once (a layer, a src: once each), the segments back to back in whole pieces, index.bin's and tables.bin's CRC32C (both
// checked whole, every index entry and every table) and a total line that is their sums. Anything else is an error (no quiet fall
// back). With STBL_CACHE_CHECK=1 every decoded piece in its slot is compared with the
// checkpoint's bytes. Needs STBL_URING (default), refuses STBL_NURSERY, STBL_DIRECT_SLOT, STBL_PF_PIECE and STBL_PF_DEFER.
// Not a compile unit: stbl/model.cu includes it at its end, inside an anonymous namespace (core/ent_format.h and
// core/derived_store.cu before it).

struct EntBuf {  // the decode of one reader buffer's piece
    uint8_t *dec = nullptr;  // pinned, the decoded piece
    const uint8_t *src = nullptr;
    ent::PieceHdr h{};
    std::atomic<int> left{0};  // work items not done
    bool bad = false;
    bool demand = false;                         // STBL_ENT_STATS: a demand read's piece
    int64_t t_read = 0;                          // STBL_ENT_STATS: ns, steady clock: read done (the reader)
    std::atomic<int64_t> t_start{0}, t_end{0};  // STBL_ENT_STATS: first work item taken, last one done (the decode threads)
    const PfJob *job = nullptr;                  // a prefetch piece's job (the decode order: its layer routed it), else none
};

struct EntWork {
    EntBuf *b;
    int sb0, sb1;
};

struct EntStore {
    std::string dir, tag;
    int shard0 = 0;                          // the derived files' first index in m->rfd (ExpSrc::shard)
    std::vector<std::string> paths;          // per derived file
    std::vector<int> fd2file;                // read descriptor -> derived file, -1
    std::vector<std::vector<uint32_t>> len;  // per derived file, per 2 MiB of it: coded bytes, bit 31 set: as is
    std::vector<ExpertLayout> orig;          // per derived file: its group's segment table as the recipe made it (the checks)
    std::vector<uint64_t> dseg_at, dseg_bytes;  // a segment's offset and bytes in an expert of a derived file
    uint64_t stride = 0, disk_bytes = 0, experts = 0;  // disk_bytes: the files' coded bytes padded to 4 KiB
    std::vector<ent::Table> tables;
    // decode threads
    std::vector<std::thread> th;
    std::vector<int> cpus;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<EntWork> q;
    bool stop = false;
    int items = 6;  // work items a piece is cut into
    std::unique_ptr<EntBuf[]> buf;
    int nbuf = 0;
    std::atomic<uint64_t> n_dec{0}, n_raw{0}, busy_ns{0}, n_bad{0};
    // STBL_ENT_STATS: log2-microsecond histograms [demand][stage][bucket] (stage 0 read done -> decode start, 1 decode start -> end,
    // 2 decode end -> landed, 3 read done -> landed), the decode queue's length at each push, reader buffers all taken with a demand waiting
    bool stats = false;
    uint64_t hist[2][4][24] = {}, qlen[64] = {}, full_wait = 0, full_polls = 0, full_polls_all = 0;
    // the decode order (ent_start, the workers): the work items of pieces the engine waits for (a demand read's, a prefetch promoted
    // to the demand class) in qd, taken before q's; of q's, a prefetch piece whose layer has routed it (its job's fate 1) first
    std::deque<EntWork> qd;
    bool prio = true;                  // STBL_ENT_PRIO=0: q alone, in arrival order
    std::atomic<uint64_t> n_late{0};   // q's work items taken ahead of others because their layer had routed them
    double need_gbps = 0, core_gbps = 0, test_ms = 0;  // the rule (ent_threads): decoded GB/s needed, a core's by the self-test, its ms
};

// STBL_ENT_STATS: a steady-clock time in ns; a log2-microsecond histogram entry
int64_t ent_now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void ent_hist(EntStore &s, bool dem, int stage, int64_t ns) {  // the reader thread only
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    s.hist[dem][stage][b]++;
}

namespace ents {

std::runtime_error bad(const std::string &dir, const std::string &why) { return dvs::bad("STBL_ENT", dir, why); }

void worker(EntStore *s, int cpu) {
    if (cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    std::vector<uint8_t> tmp(ent::kSubVals + 16);
    for (;;) {
        EntWork w;
        {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv.wait(lk, [&] { return s->stop || !s->q.empty() || !s->qd.empty(); });
            if (!s->qd.empty()) {  // a piece the engine waits for
                w = s->qd.front();
                s->qd.pop_front();
            } else if (s->q.empty()) {
                return;  // stop
            } else {
                auto it = s->q.begin();
                if (s->prio)  // a prefetch piece whose layer has routed it: the layer waits for it now
                    for (auto j = s->q.begin(); j != s->q.end(); ++j)
                        if (j->b->job && j->b->job->fate.load(std::memory_order_relaxed) == 1) {
                            if (j != it) s->n_late.fetch_add(1, std::memory_order_relaxed);
                            it = j;
                            break;
                        }
                w = *it;
                s->q.erase(it);
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (s->stats) {
            int64_t z = 0;
            w.b->t_start.compare_exchange_strong(z, ent_now());
        }
        stbl_ent_decode_subs(w.b->src, &w.b->h, &s->tables[w.b->h.table], w.sb0, w.sb1, w.b->dec, tmp.data());  // stbl/ent_decode.cpp
        s->busy_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                             std::memory_order_relaxed);
        if (s->stats && w.b->left.load(std::memory_order_relaxed) == 1) w.b->t_end.store(ent_now(), std::memory_order_relaxed);  // likely the last
        w.b->left.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace ents

EntStore *ent_open(stbl_model *m, const std::string &ckpt) {
    using namespace ents;
    using namespace dvs;
    const std::string dir = derived_dir("STBL_ENT", ".ent", ckpt);
    if (dir.empty()) return nullptr;
    const StDir &f = m->f;
    std::unique_ptr<EntStore> s(new EntStore);
    s->dir = dir, s->shard0 = (int)f.paths.size();
    struct Lay {
        std::string file;
        int ord = 0;
    };
    std::map<int, Lay> lay;
    std::map<std::tuple<int, int, int>, std::pair<std::string, uint64_t>> src;  // (layer, segment, expert) -> shard, offset
    std::map<std::string, int> once;  // the lines a manifest has one of
    uint64_t PE = 0, raw_total = 0, coded_total = 0, disk_total = 0;
    int ns = 0;
    std::string idx_crc, tab_crc;
    for (const std::string &line : derived_identity(m, ckpt, dir, "STBL_ENT", "ent.manifest", "stbl-ent", ent::kVersion, &s->tag)) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        bool ok = true;
        if (key != "seg" && key != "layer" && key != "src" && once[key]++) throw bad(dir, key + " twice: " + line);
        if (key == "experts") {
            ok = !!(ls >> s->experts);
        } else if (key == "expert_stride") {
            ok = !!(ls >> s->stride);
        } else if (key == "pieces") {
            ok = !!(ls >> PE);
        } else if (key == "segs") {
            ok = !!(ls >> ns);
        } else if (key == "index_crc32c") {
            ok = !!(ls >> idx_crc);
        } else if (key == "tables_crc32c") {
            ok = !!(ls >> tab_crc);
        } else if (key == "seg") {
            int p;
            std::string pat;
            uint64_t b, r, c, at;
            ok = !!(ls >> p >> pat >> b >> r >> c >> at);
            if (ok && p != (int)s->dseg_at.size()) throw bad(dir, "seg lines out of order or twice: " + line);
            s->dseg_at.push_back(at), s->dseg_bytes.push_back(b);
        } else if (key == "layer") {
            int L;
            Lay x;
            ok = !!(ls >> L >> x.file >> x.ord);
            if (ok && (x.file.empty() || x.file.find('/') != std::string::npos)) throw bad(dir, "a layer file outside the directory: " + line);
            if (ok && !lay.emplace(L, x).second) throw bad(dir, "layer " + std::to_string(L) + " twice: " + line);
        } else if (key == "src") {
            int L, p, e;
            std::string sh;
            uint64_t off;
            ok = !!(ls >> L >> p >> e >> sh >> off);
            if (ok && !lay.count(L)) throw bad(dir, "src before its layer: " + line);
            if (ok && !src.emplace(std::make_tuple(L, p, e), std::make_pair(sh, off)).second) throw bad(dir, "src twice: " + line);
        } else if (key == "total") {
            ok = !!(ls >> raw_total >> coded_total >> disk_total);
        } else {
            throw bad(dir, "ent.manifest: an unknown line: " + line);
        }
        if (!ok) throw bad(dir, "ent.manifest: a bad line: " + line);
    }
    if (!s->experts || !s->stride || !PE || ns <= 0 || (int)s->dseg_at.size() != ns || s->stride != PE * ent::kPiece || !once.count("total") ||
        idx_crc.empty() || tab_crc.empty() || lay.empty())
        throw bad(dir, "ent.manifest incomplete (experts, expert_stride = pieces x 2 MiB, segs and its seg lines, index_crc32c, tables_crc32c, "
                       "layers, total)");
    {  // the segments back to back from 0, each whole 2 MiB pieces, filling the stride
        uint64_t at = 0;
        for (int p = 0; p < ns; p++) {
            if (s->dseg_at[p] != at || !s->dseg_bytes[p] || s->dseg_bytes[p] % ent::kPiece)
                throw bad(dir, "ent.manifest: seg " + std::to_string(p) + " does not follow the previous one in whole 2 MiB pieces");
            at += s->dseg_bytes[p];
        }
        if (at != s->stride) throw bad(dir, "ent.manifest: the segs end at " + std::to_string(at) + ", not at expert_stride " + std::to_string(s->stride));
    }
    {  // the layers' places 0..n-1, each once, each its own file; every (layer, seg, expert) one src
        std::vector<int> seen(lay.size(), 0);
        std::map<std::string, int> files;
        for (const auto &kv : lay)
            if (kv.second.ord < 0 || kv.second.ord >= (int)lay.size() || seen[kv.second.ord]++ || files[kv.second.file]++)
                throw bad(dir, "ent.manifest: layer " + std::to_string(kv.first) + "'s place or file is another layer's, or out of range");
        for (const auto &kv : src)
            if (std::get<1>(kv.first) < 0 || std::get<1>(kv.first) >= ns || std::get<2>(kv.first) < 0 || (uint64_t)std::get<2>(kv.first) >= s->experts)
                throw bad(dir, "ent.manifest: a src out of range (segment or expert)");
        if (src.size() != lay.size() * ns * s->experts)
            throw bad(dir, "ent.manifest: " + std::to_string(src.size()) + " src lines, not one for each of " + std::to_string(lay.size()) +
                               " layers x " + std::to_string(ns) + " segs x " + std::to_string(s->experts) + " experts");
    }
    // the code tables and the index: their CRC32C the manifest's, every table a code, every index entry a piece as is or coded,
    // and the total line their sums
    std::vector<uint8_t> lens, idx;
    if (!slurp(dir + "/tables.bin", lens) || lens.size() != lay.size() * ns * 16) throw bad(dir, "tables.bin missing or of another size");
    if (hex8(stblcrc::crc32c(0, lens.data(), lens.size())) != tab_crc) throw bad(dir, "tables.bin is not the one ent.manifest names (CRC32C)");
    s->tables.resize(lens.size() / 16);
    for (size_t i = 0; i < s->tables.size(); i++)
        if (!ent::build_table(lens.data() + 16 * i, s->tables[i])) throw bad(dir, "code table " + std::to_string(i) + " is not a code");
    if (!slurp(dir + "/index.bin", idx) || idx.size() != lay.size() * s->experts * PE * 16) throw bad(dir, "index.bin missing or of another size");
    if (hex8(stblcrc::crc32c(0, idx.data(), idx.size())) != idx_crc) throw bad(dir, "index.bin is not the one ent.manifest names (CRC32C)");
    {
        uint64_t coded = 0, disk = 0;
        for (uint64_t k = 0; k < idx.size() / 16; k++) {
            uint32_t ent4[4];
            memcpy(ent4, idx.data() + k * 16, 16);
            if (ent4[1] > 1 || (ent4[1] ? ent4[0] != ent::kPiece : ent4[0] < sizeof(ent::PieceHdr) || ent4[0] > ent::kPiece - 4096))
                throw bad(dir, "index.bin: entry " + std::to_string(k) + " is neither a piece as is (2 MiB) nor a coded piece (below 2 MiB - 4 KiB)");
            coded += ent4[0], disk += ((uint64_t)ent4[0] + 4095) / 4096 * 4096;
        }
        if (raw_total != s->stride * s->experts * lay.size() || coded_total != coded || disk_total != disk)
            throw bad(dir, "the total line (" + std::to_string(raw_total) + " / " + std::to_string(coded_total) + " / " + std::to_string(disk_total) +
                               ") is not the layers' " + std::to_string(s->stride * s->experts * lay.size()) + " / " + std::to_string(coded) + " / " +
                               std::to_string(disk));
    }
    // every expert group read from the drive: the manifest layer whose sources are its segment table's, then the derived file
    std::map<int, int> used;  // manifest layer -> expert group
    std::vector<int> ford;    // per derived file: its layer's place in index.bin
    int groups = 0;
    for (size_t gi = 0; gi < m->xg.size(); gi++) {
        const ExpertGroup &xg = m->xg[gi];
        if (xg.resident || !xg.xs || !xg.xs->nseg) continue;
        ExpertLayout &xs = const_cast<ExpertLayout &>(*xg.xs);  // the layer's (or the drafter's) own table, rewritten in place
        const std::string at = "expert group " + std::to_string(gi) + ": ";
        if (xs.nseg != ns || (uint64_t)xg.experts != s->experts) throw bad(dir, at + "another number of segments or experts than the manifest's");
        int found = -1;
        for (const auto &kv : lay) {
            auto it = src.find({kv.first, 0, 0});
            if (it != src.end() && it->second.first == base_name(f.paths[xs.src[0][0].shard]) && it->second.second == xs.src[0][0].w) found = kv.first;
        }
        if (found < 0) throw bad(dir, at + "its experts are not in ent.manifest");
        if (!used.emplace(found, (int)gi).second) throw bad(dir, at + "a manifest layer read by two expert groups");
        for (int p = 0; p < ns; p++) {
            const ExpSeg &g = xs.seg[p];
            if (g.sdiv || g.bytes != s->dseg_bytes[p]) throw bad(dir, at + "segment " + std::to_string(p) + " is not the manifest's (bytes, or scales read with the codes)");
            for (uint64_t e = 0; e < s->experts; e++) {
                auto it = src.find({found, p, (int)e});
                if (it == src.end() || it->second.first != base_name(f.paths[xs.src[p][e].shard]) || it->second.second != xs.src[p][e].w)
                    throw bad(dir, at + "expert " + std::to_string(e) + " segment " + std::to_string(p) + " is not at the manifest's source");
            }
        }
        const Lay &ly = lay[found];
        const std::string path = dir + "/" + ly.file;
        struct stat st;
        if (stat(path.c_str(), &st) || (uint64_t)st.st_size != s->experts * s->stride) throw bad(dir, at + ly.file + " missing or not " + std::to_string(s->experts * s->stride) + " bytes");
        const int fi = (int)s->paths.size();
        std::vector<uint32_t> ln(s->experts * PE);
        uint64_t sum = 0;
        for (uint64_t k = 0; k < ln.size(); k++) {
            uint32_t ent4[4];
            memcpy(ent4, idx.data() + ((uint64_t)ly.ord * s->experts * PE + k) * 16, 16);
            ln[k] = ent4[0] | (ent4[1] & 1 ? 0x80000000u : 0u);
            sum += ((uint64_t)ent4[0] + 4095) / 4096 * 4096;
        }
        s->len.push_back(std::move(ln));
        ford.push_back(ly.ord);
        s->paths.push_back(path);
        s->orig.push_back(xs);
        s->disk_bytes += sum;
        derived_relayout(xs, s->shard0 + fi, s->stride, s->dseg_at.data(), (int)s->experts);
        xs.piece_read = sum / (s->experts * PE);
        groups++;
    }
    if (!groups) throw bad(dir, "no expert group read from the drive");
    // the sample check: experts read from the derived files and decoded, against the checkpoint's bytes
    std::vector<uint8_t> blob(ent::kPiece + 4096), dec(ent::kPiece), tmp(ent::kSubVals + 16);
    const auto [sample, picks] = derived_sample("STBL_ENT_SAMPLE", 4, [&](std::mt19937_64 &rng) {
        const int fi = (int)(rng() % s->paths.size());
        const uint64_t e = rng() % s->experts;
        const int fd = ::open(s->paths[fi].c_str(), O_RDONLY);
        for (int p = 0; p < ns; p++)
            for (uint64_t o = 0; o < s->dseg_bytes[p]; o += ent::kPiece) {
                const uint64_t doff = e * s->stride + s->dseg_at[p] + o;
                const uint32_t lv = s->len[fi][doff / ent::kPiece], nb = lv & 0x7fffffffu;
                const ExpSrc &os = s->orig[fi].src[p][e];
                const uint8_t *orig = f.map[os.shard] + os.w + o;
                const bool rd = fd >= 0 && pread(fd, blob.data(), nb, (off_t)doff) == (ssize_t)nb;
                uint32_t crc_blob;  // the written bytes' CRC32C (index.bin)
                memcpy(&crc_blob, idx.data() + (((uint64_t)ford[fi] * s->experts + e) * PE + doff % s->stride / ent::kPiece) * 16 + 8, 4);
                bool ok = rd && stblcrc::crc32c(0, blob.data(), nb) == crc_blob;
                if (ok && (lv & 0x80000000u)) ok = !memcmp(blob.data(), orig, ent::kPiece);
                else if (ok) ok = ent::decode(blob.data(), nb, s->tables.data(), (int)s->tables.size(), dec.data(), tmp.data()) &&
                                  !memcmp(dec.data(), orig, ent::kPiece);
                if (!ok)
                    throw bad(dir, s->paths[fi] + " expert " + std::to_string(e) + " at " + std::to_string(doff) + ": " +
                                       (rd ? "decoded, not the checkpoint's bytes" : "cannot be read"));
            }
        if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
        return base_name(s->paths[fi]) + "/" + std::to_string(e);
    });
    // the cover check: every layer file, one piece's official bytes now against index.bin's CRC32C of the bytes it was made from
    // (a checkpoint whose contents changed with its shards' names, sizes and headers: core/derived_store.cu)
    derived_cover((int)s->paths.size(), [&](int fi, std::mt19937_64 &rng) {
        const uint64_t e = rng() % s->experts;
        const int p = (int)(rng() % ns);
        const uint64_t o = rng() % (s->dseg_bytes[p] / ent::kPiece) * ent::kPiece, doff = e * s->stride + s->dseg_at[p] + o;
        const ExpSrc &os = s->orig[fi].src[p][e];
        uint32_t was;  // index.bin: the official bytes' CRC32C
        memcpy(&was, idx.data() + (((uint64_t)ford[fi] * s->experts + e) * PE + doff % s->stride / ent::kPiece) * 16 + 12, 4);
        const uint32_t now = stblcrc::crc32c(0, f.map[os.shard] + os.w + o, ent::kPiece);
        if (now != was)
            throw bad(dir, base_name(s->paths[fi]) + " expert " + std::to_string(e) + " at " + std::to_string(doff) +
                               ": the checkpoint's bytes are not those the copy was made from (CRC32C " + dvs::hex8(now) + " / " + dvs::hex8(was) +
                               "): " + dvs::again(dir, ckpt));
    });
    if (const char *sv = getenv("STBL_ENT_STATS"); sv && sv[0] && atoi(sv)) s->stats = true;
    fprintf(stderr, "stbl: STBL_ENT: %s (format %u, converter %s): %d expert groups, an expert %.2f MB on the drive (%.4f of %llu); "
            "sample check %d experts decoded identical to the checkpoint%s%s%s\n", dir.c_str(), ent::kVersion, s->tag.c_str(), groups,
            (double)s->disk_bytes / (groups * s->experts) / 1e6, (double)s->disk_bytes / (groups * s->experts * s->stride),
            (unsigned long long)s->stride, sample, sample ? " (" : "", picks.c_str(), sample ? ")" : "");
    return s.release();
}

void ent_fds(stbl_model *m) {
    EntStore &s = *m->ent;
    derived_fds(m, s.shard0, s.paths, "STBL_ENT");
    for (size_t i = 0; i < s.paths.size(); i++) {
        const int d = m->rfd[s.shard0 + i];
        if ((size_t)d >= s.fd2file.size()) s.fd2file.resize(d + 1, -1);
        s.fd2file[d] = (int)i;
    }
}

// The decode threads' CPUs and count (core/ent_rule.h), at the load after the calibration: the group, a self-test of the engine's
// decode (stbl_ent_decode_subs) on every CPU of it at once, the count. Only sets the threads up; its time is the load's, printed.
void ent_threads(stbl_model *m) {
    EntStore &s = *m->ent;
    const auto t0 = std::chrono::steady_clock::now();
    entrule::Group g;
    const char *cv = getenv("STBL_ENT_CPUS"), *tv = getenv("STBL_ENT_THREADS"), *pv = getenv("STBL_ENT_PRIO");
    if (cv && cv[0]) {
        for (const char *q = cv; *q;) {
            g.cpus.push_back((int)strtol(q, (char **)&q, 10));
            while (*q == ',' || *q == ' ') q++;
        }
        g.why = "STBL_ENT_CPUS";
    } else {
        std::vector<int> allowed;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        if (!sched_getaffinity(0, sizeof cs, &cs))
            for (int c = 0; c < CPU_SETSIZE; c++)
                if (CPU_ISSET(c, &cs)) allowed.push_back(c);
        if (allowed.empty())
            for (int c = 0; c < (int)std::thread::hardware_concurrency(); c++) allowed.push_back(c);
        g = entrule::pick_group("/sys/devices/system/cpu", allowed);
    }
    // the self-test's pieces: coded pieces spread over the derived files, read once (and dropped from the page cache)
    struct TestPiece {
        std::vector<uint8_t> b;
        ent::PieceHdr h{};
    };
    std::vector<TestPiece> tp;
    for (int i = 0; i < entrule::kTestPieces; i++) {
        const int fi = (int)((uint64_t)i * s.paths.size() / entrule::kTestPieces);
        const std::vector<uint32_t> &ln = s.len[fi];
        uint64_t k = (uint64_t)i * ln.size() / entrule::kTestPieces;
        while (k < ln.size() && (ln[k] & 0x80000000u || !ln[k])) k++;
        if (k == ln.size()) continue;
        TestPiece t;
        t.b.assign(ln[k] + 4096, 0);
        const int fd = ::open(s.paths[fi].c_str(), O_RDONLY);
        const bool rd = fd >= 0 && pread(fd, t.b.data(), ln[k], (off_t)(k * ent::kPiece)) == (ssize_t)ln[k];
        if (fd >= 0) posix_fadvise(fd, (off_t)(k * ent::kPiece), ((off_t)ln[k] + 4095) / 4096 * 4096, POSIX_FADV_DONTNEED), close(fd);
        if (rd && ent::header(t.b.data(), ln[k], t.h) && t.h.table < s.tables.size()) tp.push_back(std::move(t));
    }
    // every CPU of the group decodes them all, one pass to warm, then kTestPasses timed; a core's GB/s = bytes / thread time
    const auto t1 = std::chrono::steady_clock::now();  // the pieces read; the decode threads from here
    const int nc = std::max(1, std::min((int)g.cpus.size(), 32));
    std::vector<uint64_t> bytes(nc, 0), ns(nc, 0);
    if (!tp.empty()) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        for (int t = 0; t < nc; t++)
            th.emplace_back([&, t] {
                if (t < (int)g.cpus.size()) {
                    cpu_set_t cs;
                    CPU_ZERO(&cs);
                    CPU_SET(g.cpus[t], &cs);
                    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                }
                std::vector<uint8_t> out(ent::kPiece + 16), tmp(ent::kSubVals + 16);
                ready++;
                while (!go.load()) std::this_thread::yield();
                std::chrono::steady_clock::time_point a;
                for (int r = 0; r <= entrule::kTestPasses; r++) {
                    if (r == 1) a = std::chrono::steady_clock::now();
                    for (const TestPiece &p : tp) {
                        stbl_ent_decode_subs(p.b.data(), &p.h, &s.tables[p.h.table], 0, p.h.nsub, out.data(), tmp.data());  // stbl/ent_decode.cpp
                        if (r) bytes[t] += p.h.n;
                    }
                }
                ns[t] = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
            });
        while (ready.load() < nc) std::this_thread::yield();
        go = true;
        for (auto &x : th) x.join();
    }
    uint64_t sb = 0, sn = 0;
    for (int t = 0; t < nc; t++) sb += bytes[t], sn += ns[t];
    s.core_gbps = sn ? (double)sb / sn : 0;
    const double ratio = (double)s.disk_bytes / ((double)s.paths.size() * s.experts * s.stride);  // the derived files' bytes on the drive
    s.need_gbps = m->calib.disk_gbps / ratio;
    int nt = entrule::threads(s.need_gbps, s.core_gbps, (int)g.cpus.size());
    if (tv && tv[0]) nt = std::max(1, std::min(atoi(tv), 32));
    s.cpus = g.cpus;
    s.items = nt;
    s.prio = !(pv && pv[0] && !atoi(pv));
    const auto t2 = std::chrono::steady_clock::now();
    s.test_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    std::string cl;
    for (int t = 0; t < nt && t < (int)s.cpus.size(); t++) cl += (cl.empty() ? "" : ",") + std::to_string(s.cpus[t]);
    fprintf(stderr, "stbl: STBL_ENT decode: %d threads%s on CPUs %s; group %d CPUs (%s); needed %.2f GB/s decoded (drive %.3f GB/s / "
            "%.4f on the drive), a core %.3f GB/s by the self-test (%d pieces x %d passes on %d CPUs at once), utilisation target %.2f; "
            "%s; self-test %.1f ms at load (the group and the pieces read %.1f ms, the decode threads %.1f ms)\n", nt,
            tv && tv[0] ? " (STBL_ENT_THREADS)" : "", cl.empty() ? "(not pinned)" : cl.c_str(),
            (int)g.cpus.size(), g.why.c_str(), s.need_gbps, m->calib.disk_gbps, ratio, s.core_gbps, (int)tp.size(), entrule::kTestPasses,
            nc, entrule::kUtilTarget, s.prio ? "pieces the engine waits for decoded first" : "one queue (STBL_ENT_PRIO=0)", s.test_ms,
            std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
}

void ent_late(stbl_model *m) {
    const char *ur = getenv("STBL_URING");
    if (ur && ur[0] && !atoi(ur)) throw std::runtime_error("STBL_ENT: needs STBL_URING (the io_uring reader decodes the pieces)");
    if (m->nur_n) throw std::runtime_error("STBL_ENT: not with STBL_NURSERY");
    if (m->dslot) throw std::runtime_error("STBL_ENT: not with STBL_DIRECT_SLOT (the decoded pieces land by copy)");
    if (m->pf_piece && m->pf_piece != kPiece) throw std::runtime_error("STBL_ENT: not with STBL_PF_PIECE (the coded pieces are 2 MiB)");
    const char *pd = getenv("STBL_PF_DEFER");  // (parsed after this, as the reader opens)
    if (pd && pd[0] && atoi(pd) > 0) throw std::runtime_error("STBL_ENT: not with STBL_PF_DEFER (the decoded pieces' staging is not verified)");
    ent_threads(m);
}

// A piece's bytes to read: its coded bytes padded to 4 KiB in a derived file, else its bytes.
uint64_t ent_read_bytes(const stbl_model *m, const Piece &pc) {
    const EntStore &s = *m->ent;
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return pc.bytes;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece] & 0x7fffffffu;
    return ((uint64_t)v + 4095) / 4096 * 4096;
}

// A read piece in buffer i: a coded piece of a derived file goes to the decode threads (true; the buffer waits in state 5);
// a piece as is, or of the checkpoint, lands as read (false).
bool ent_start(stbl_model *m, int i, const Uring::Buf &bf) {
    EntStore &s = *m->ent;
    const Piece &pc = bf.rq.pc;
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return false;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece];
    if (v & 0x80000000u) {
        s.n_raw.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    EntBuf &b = s.buf[i];
    b.src = bf.src[0], b.bad = !ent::header(b.src, v, b.h) || b.h.n != pc.bytes || b.h.table >= s.tables.size();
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
        std::lock_guard<std::mutex> lk(s.mu);
        if (s.stats) s.qlen[std::min<size_t>((s.qd.size() + (dem ? 0 : s.q.size())) / std::max(n, 1), 63)]++;  // pieces waiting ahead of this one
        std::deque<EntWork> &q = dem ? s.qd : s.q;
        for (int k = 0; k < n; k++) q.push_back({&b, b.h.nsub * k / n, b.h.nsub * (k + 1) / n});
    }
    s.cv.notify_all();
    s.n_dec.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// STBL_CACHE_CHECK: a landed piece of a derived file against the checkpoint's bytes (and its resident scales); any other as cache_check.
void ent_cache_check(stbl_model *m, const Piece &pc) {
    if (m->cc_fd.empty()) return;
    const EntStore &s = *m->ent;
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return cache_check(m, pc);
    const int fi = s.fd2file[pc.fd];
    const uint64_t e = pc.off / s.stride, rem = pc.off % s.stride;
    int p = 0;
    while (p + 1 < (int)s.dseg_at.size() && s.dseg_at[p + 1] <= rem) p++;
    const ExpSrc &os = s.orig[fi].src[p][e];
    // the buffered descriptor by a scan, not cc_fd.find: a second caller of that template stops GCC inlining it into cache_check,
    // a protected function (fncmp 11-25); STBL_CACHE_CHECK only, a few dozen descriptors
    const std::pair<const int, int> *it = nullptr;
    for (const auto &kv : m->cc_fd)
        if (kv.first == m->rfd[os.shard]) it = &kv;
    if (!it) return;
    std::vector<uint8_t> want(pc.bytes), got(pc.bytes + pc.sbytes);
    const bool rd = pread(it->second, want.data(), pc.bytes, (off_t)(os.w + rem - s.dseg_at[p])) == (ssize_t)pc.bytes;
    bool same = rd && cudaMemcpy(got.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) == cudaSuccess && !memcmp(got.data(), want.data(), pc.bytes);
    if (same && pc.sbytes)
        same = cudaMemcpy(got.data() + pc.bytes, pc.sdst, pc.sbytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
               (!pc.shost || !memcmp(got.data() + pc.bytes, pc.shost, pc.sbytes));
    m->cc_n++;
    if (!same && m->cc_bad++ < 8)
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: layer %d expert %d piece at %llu (decoded) differs from the checkpoint\n", pc.layer, pc.e,
                (unsigned long long)pc.off);
}

// The reader buffers' decode state and the decode threads (uring_loop_ent's first step; n buffers).
void ent_bufs(stbl_model *m, int n) {
    EntStore &s = *m->ent;
    s.buf.reset(new EntBuf[n]);
    s.nbuf = n;
    for (int i = 0; i < n; i++) CK(cudaMallocHost(&s.buf[i].dec, ent::kPiece + 16));
    for (int t = 0; t < s.items; t++) s.th.emplace_back(ents::worker, &s, t < (int)s.cpus.size() ? s.cpus[t] : -1);  // the decode threads
}

void ent_close(stbl_model *m) {
    EntStore &s = *m->ent;
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.stop = true;
    }
    s.cv.notify_all();
    for (auto &t : s.th)
        if (t.joinable()) t.join();
    if (s.stats) {  // STBL_ENT_STATS
        static const char *const stage[4] = {"read->start", "start->end", "end->landed", "read->landed"};
        for (int d = 0; d < 2; d++)
            for (int st = 0; st < 4; st++) {
                uint64_t n = 0;
                std::string row;
                for (int b = 0; b < 24; b++) n += s.hist[d][st][b], row += " " + std::to_string(s.hist[d][st][b]);
                fprintf(stderr, "stbl: STBL_ENT_STATS %s %s n %llu log2us:%s\n", d ? "demand" : "prefetch", stage[st], (unsigned long long)n, row.c_str());
            }
        std::string q;
        for (int i = 0; i < 64; i++) q += " " + std::to_string(s.qlen[i]);
        fprintf(stderr, "stbl: STBL_ENT_STATS queue_ahead_pieces:%s\n", q.c_str());
        fprintf(stderr, "stbl: STBL_ENT_STATS all_buffers_taken %llu of %llu reader polls, with a demand read waiting %llu\n",
                (unsigned long long)s.full_polls, (unsigned long long)s.full_polls_all, (unsigned long long)s.full_wait);
    }
    fprintf(stderr, "stbl: STBL_ENT: %llu pieces decoded (%.2f GB), %llu read as is, %llu not coded pieces; decode threads busy %.2f "
            "core-seconds\n", (unsigned long long)s.n_dec.load(), s.n_dec.load() * (double)ent::kPiece / 1e9, (unsigned long long)s.n_raw.load(),
            (unsigned long long)s.n_bad.load(), s.busy_ns.load() / 1e9);
    if (s.prio) fprintf(stderr, "stbl: STBL_ENT: %llu work items of prefetch pieces decoded ahead of others (their layer had routed them)\n",
                        (unsigned long long)s.n_late.load());
    for (int i = 0; i < s.nbuf; i++) cudaFreeHost(s.buf[i].dec);
    delete m->ent;
    m->ent = nullptr;
}

// ENT {
//O // STBL_URING: the reader thread.
//O void uring_loop(stbl_model *m) {
// STBL_ENT: the io_uring reader with the decode: uring_loop with the hooks marked ENT (a line-by-line check confirms that
// the rest is uring_loop line for line).
void uring_loop_ent(stbl_model *m) {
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
    ent_bufs(m, (int)u.b.size());
    EntStore &es = *m->ent;
    // STBL_PF_DEFER's staged reader buffers, as u.staged in uring_loop but of a type of its own: a second user of std::deque<int>'s
    // push (emplace_back<int>, _M_reallocate_map) stops GCC inlining them into uring_loop, a protected function (fncmp 11-25).
    std::deque<unsigned> staged;
    // ENT }
    for (;;) {
        bool copying = false;
        // ENT {
        for (int i = 0; i < (int)u.b.size(); i++) {  // decode done: land as uring_loop lands a read piece (below)
            Uring::Buf &bf = u.b[i];
            if (bf.state != 5) continue;
            EntBuf &x = es.buf[i];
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
                ent_hist(es, x.demand, 0, (t1 ? t1 : now) - x.t_read), ent_hist(es, x.demand, 1, t2 - (t1 ? t1 : t2));
                ent_hist(es, x.demand, 2, now - t2), ent_hist(es, x.demand, 3, now - x.t_read);
            }
            if (!bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged (decoded)
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                staged.push_back((unsigned)i);
                m->pf_staged++;
                continue;
            }
            if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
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
            if (q == cudaSuccess && !m->cc_fd.empty()) ent_cache_check(m, bf.rq.pc);  // decoded pieces against the checkpoint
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
                if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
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
        unsigned tail = *u.sq_tail, queued = 0, qextra = 0;
        for (int i = 0; i < (int)u.b.size(); i++) {
            Uring::Buf &bf = u.b[i];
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
                const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : ent_read_bytes(m, pc);  // coded bytes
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
            if (!bf.bad && ent_start(m, (int)(c.user_data / 8), bf)) {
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
                staged.push_back((unsigned)(c.user_data / 8));
                // ENT }
                m->pf_staged++;
                continue;
            }
            if (bf.bad || land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 ||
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
