// STBL_F12: the routed experts in their f12 form (core/f12_format.h; design: notes 设计-Hy4核内12位打包-2026-11-23.md). A
// directory written by the converter (stbl/f12conv.cpp, `stblarge f12-convert`) holds, per MoE layer, every expert's matrices as
// f12 blocks back to back, and the escape list; the load (core/engine_load.cu) then reads the experts from there into slots of
// that size and the recipe's ExpertOp::f12 computes on them. Default off: STBL_F12 unset or 0 leaves the load as it was.
//   STBL_F12=1        the directory beside the checkpoint: its path + ".f12"
//   STBL_F12=DIR      that directory
//   STBL_F12_SAMPLE=N blocks decoded at load and compared with the checkpoint's bytes (default 4; 0: none)
// The manifest (f12.manifest) must name this checkpoint: its model_type, config.json's CRC32C, the size and header CRC32C of
// every shard the experts come from, and per layer and segment the very tensor offset and shape the recipe's segment table
// reads; every MoE layer must be in it. Anything else is an error (no quiet fall back to the checkpoint's form).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, before core/engine_load.cu.

namespace f12s {

std::runtime_error bad(const std::string &dir, const std::string &why) { return std::runtime_error("STBL_F12: " + dir + ": " + why); }

std::string base_name(const std::string &p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

bool slurp(const std::string &path, std::vector<uint8_t> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    uint8_t buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}

struct SrcLine {
    std::string tensor, shard;
    uint64_t off = 0, at = 0, bytes = 0;
    int rows = 0, k = 0;
};
struct LayerLine {
    std::string file;
    uint64_t esc_first = 0, esc_n = 0;
    std::map<int, SrcLine> src;  // by segment
    int ordinal = 0;             // its place among the manifest's layers (index.bin)
};

}  // namespace f12s

// The f12 directory STBL_F12 names, checked against the checkpoint (m->f) and the recipe's segment tables, and the MoE layers'
// tables turned to its blocks; nullptr when STBL_F12 is off. Called after LoadStep::kWeights, before the cache is sized.
F12Store *f12_open(stbl_model *m, const std::string &ckpt) {
    using namespace f12s;
    const char *v = getenv("STBL_F12");
    if (!v || !v[0] || !strcmp(v, "0")) return nullptr;
    const std::string dir = strcmp(v, "1") ? std::string(v) : ckpt + ".f12";
    const StDir &f = m->f;
    const Cfg &c = m->c;
    std::vector<uint8_t> raw;
    if (!slurp(dir + "/f12.manifest", raw))
        throw bad(dir, "no f12.manifest (the converter writes it last: `stblarge f12-convert` on the checkpoint, or a finished run)");
    std::istringstream in(std::string(raw.begin(), raw.end()));
    std::string line, tag;
    std::map<int, LayerLine> lay;
    std::map<std::string, std::pair<uint64_t, std::string>> shards;  // name -> size, header CRC32C
    uint64_t experts = 0, xbytes = 0, esc_total = 0;
    int nblocks = 0;
    bool head = false, end = false;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key.empty()) continue;
        if (!head) {
            int ver = 0;
            if (key != "stbl-f12" || !(ls >> ver) || ver != (int)f12::kVersion)
                throw bad(dir, "f12.manifest is not format " + std::to_string(f12::kVersion) + " (first line: " + line + ")");
            head = true;
        } else if (key == "tag") {
            ls >> tag;
        } else if (key == "model_type") {
            std::string t;
            ls >> t;
            if (t != m->recipe->name()) throw bad(dir, "made for model_type " + t + ", the checkpoint is " + m->recipe->name());
        } else if (key == "config_crc32c") {
            std::string want;
            ls >> want;
            std::vector<uint8_t> cfg;
            char got[16];
            if (!slurp(ckpt + "/config.json", cfg)) throw bad(dir, "cannot read " + ckpt + "/config.json");
            snprintf(got, sizeof got, "%08x", f12::crc32c(0, cfg.data(), cfg.size()));
            if (want != got) throw bad(dir, "made from another config.json (CRC32C " + want + ", this checkpoint's " + got + ")");
        } else if (key == "experts") {
            ls >> experts;
        } else if (key == "expert_bytes") {
            ls >> xbytes;
        } else if (key == "blocks") {
            ls >> nblocks;
        } else if (key == "shard") {
            std::string name, crc;
            uint64_t size = 0;
            ls >> name >> size >> crc;
            shards[name] = {size, crc};
        } else if (key == "layer") {
            int L;
            LayerLine x;
            ls >> L >> x.file >> x.esc_first >> x.esc_n;
            x.ordinal = (int)lay.size();
            lay[L] = x;
        } else if (key == "src") {
            int L, p;
            SrcLine s;
            ls >> L >> p >> s.tensor >> s.shard >> s.off >> s.rows >> s.k >> s.at >> s.bytes;
            if (!lay.count(L)) throw bad(dir, "src before its layer: " + line);
            lay[L].src[p] = s;
        } else if (key == "total") {
            uint64_t a, b;
            ls >> a >> b >> esc_total;
        } else if (key == "end") {
            end = true;
        }
    }
    if (!head || !end) throw bad(dir, "f12.manifest incomplete");
    if (experts != (uint64_t)c.experts) throw bad(dir, "made for " + std::to_string(experts) + " experts a layer, the checkpoint has " + std::to_string(c.experts));
    // the shards the experts come from: the same files (name, size, header)
    std::map<std::string, int> sidx;
    for (size_t i = 0; i < f.paths.size(); i++) sidx[base_name(f.paths[i])] = (int)i;
    for (const auto &kv : shards) {
        auto it = sidx.find(kv.first);
        if (it == sidx.end()) throw bad(dir, "the checkpoint has no shard " + kv.first);
        const int i = it->second;
        uint64_t hlen;
        memcpy(&hlen, f.map[i], 8);
        char crc[16];
        snprintf(crc, sizeof crc, "%08x", f12::crc32c(0, f.map[i], 8 + hlen));
        if (f.size[i] != kv.second.first || kv.second.second != crc)
            throw bad(dir, kv.first + " differs from the shard it was made from (size " + std::to_string(f.size[i]) + " / " +
                               std::to_string(kv.second.first) + ", header CRC32C " + crc + " / " + kv.second.second + ")");
    }
    // every MoE layer's segments: the tensors the manifest names, at the recipe's offsets; then the f12 blocks instead
    std::unique_ptr<F12Store> s(new F12Store);
    s->dir = dir, s->shard0 = (int)f.paths.size();
    int moe = 0;
    uint64_t raw_slot = 0;
    for (int il = 0; il < c.layers; il++) {
        if (m->recipe->layer_kind(m, il) != LayerKind::kMoE) continue;
        moe++;
        ExpertLayout &xs = m->L[il].xs;
        const std::string at = "layer " + std::to_string(il) + ": ";
        auto lt = lay.find(il);
        if (lt == lay.end()) throw bad(dir, at + "not in f12.manifest");
        const LayerLine &ly = lt->second;
        if (xs.nseg != nblocks || (int)ly.src.size() != nblocks) throw bad(dir, at + "the recipe reads " + std::to_string(xs.nseg) + " segments, the manifest has " + std::to_string(ly.src.size()));
        const uint64_t fsz = [&] {
            struct stat st;
            return stat((dir + "/" + ly.file).c_str(), &st) ? ~0ull : (uint64_t)st.st_size;
        }();
        if (fsz != experts * xbytes) throw bad(dir, at + ly.file + " missing or not " + std::to_string(experts * xbytes) + " bytes");
        ExpertLayout nx;
        nx.nseg = xs.nseg, nx.matrices = xs.matrices, nx.slot = xbytes, nx.piece_read = kPiece, nx.enc = 1;
        for (int p = 0; p < xs.nseg; p++) {
            const ExpSeg &g = xs.seg[p];
            auto st = ly.src.find(p);
            if (st == ly.src.end()) throw bad(dir, at + "no block for segment " + std::to_string(p));
            const SrcLine &q = st->second;
            const StTensor *t = f.tensor(q.tensor);
            if (g.sdiv || g.cs_bytes) throw bad(dir, at + "segment " + std::to_string(p) + " has scales: not a BF16 matrix");
            if (!t || t->type != DT_BF16 || base_name(f.paths[t->shard]) != q.shard || t->offset != q.off ||
                g.bytes != (uint64_t)q.rows * q.k * 2 || q.bytes != f12::block_bytes(q.rows, q.k) || q.at + q.bytes > xbytes)
                throw bad(dir, at + "segment " + std::to_string(p) + " is not the manifest's " + q.tensor + " (" + std::to_string(q.rows) + " x " + std::to_string(q.k) + ")");
            for (int e = 0; e < c.experts; e++)
                if (xs.src[p][e].shard != t->shard || xs.src[p][e].w != q.off + (uint64_t)e * g.bytes)
                    throw bad(dir, at + "the recipe's expert " + std::to_string(e) + " is not at " + q.tensor + "'s slice " + std::to_string(e));
            nx.seg[p].at = q.at, nx.seg[p].bytes = q.bytes, nx.seg[p].mat = g.mat;
            nx.src[p].resize(c.experts);
            for (int e = 0; e < c.experts; e++) nx.src[p][e] = {s->shard0 + (int)s->paths.size(), (uint64_t)e * xbytes + q.at, 0};
        }
        for (int k = 0; k < xs.matrices; k++) {  // a matrix starts where a segment of it starts
            int p = 0;
            while (p < xs.nseg && xs.seg[p].at != xs.mat_at[k]) p++;
            if (p == xs.nseg) throw bad(dir, at + "matrix " + std::to_string(k) + " does not start a segment");
            nx.mat_at[k] = nx.seg[p].at;
        }
        raw_slot = std::max(raw_slot, xs.slot);
        s->paths.push_back(dir + "/" + ly.file);
        xs = nx;
    }
    if ((size_t)moe != lay.size()) throw bad(dir, "f12.manifest has " + std::to_string(lay.size()) + " layers, the model " + std::to_string(moe) + " MoE layers");
    // the escape list: on the device for the kernels; its host copy for the sample check
    std::vector<uint8_t> esc;
    if (!slurp(dir + "/exc.bin", esc) || esc.size() != esc_total * 2) throw bad(dir, "exc.bin missing or not " + std::to_string(esc_total * 2) + " bytes");
    s->esc_n = esc_total;
    CK(cudaMalloc(&s->esc, std::max<size_t>(esc.size(), 16)));
    if (!esc.empty()) CK(cudaMemcpy(s->esc, esc.data(), esc.size(), cudaMemcpyHostToDevice));
    // the sample check: blocks read from the f12 files, decoded, against the checkpoint's bytes
    int sample = 4;
    if (const char *sv = getenv("STBL_F12_SAMPLE"); sv && sv[0]) sample = std::max(0, atoi(sv));
    std::vector<int> moes;
    for (const auto &kv : lay) moes.push_back(kv.first);
    std::mt19937_64 rng(std::random_device{}());
    std::string picks;
    for (int i = 0; i < sample; i++) {
        const int L = moes[rng() % moes.size()], e = (int)(rng() % experts), p = (int)(rng() % nblocks);
        const LayerLine &ly = lay[L];
        const SrcLine &q = ly.src.at(p);
        const StTensor *t = f.tensor(q.tensor);
        std::vector<uint8_t> blk(q.bytes);
        uint32_t ix[4] = {};  // index.bin: CRC32C of the block, of the official bytes, escapes, first escape
        const int fd = ::open((dir + "/" + ly.file).c_str(), O_RDONLY), xd = ::open((dir + "/index.bin").c_str(), O_RDONLY);
        const uint64_t ioff = (((uint64_t)ly.ordinal * experts + e) * nblocks + p) * sizeof ix;
        const bool rd = fd >= 0 && xd >= 0 && pread(fd, blk.data(), q.bytes, (off_t)((uint64_t)e * xbytes + q.at)) == (ssize_t)q.bytes &&
                        pread(xd, ix, sizeof ix, (off_t)ioff) == (ssize_t)sizeof ix;
        if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), close(fd);
        if (xd >= 0) close(xd);
        const uint8_t *orig = f.map[t->shard] + q.off + (uint64_t)e * q.rows * q.k * 2;
        std::vector<uint16_t> dec((size_t)q.rows * q.k);
        const bool ok = rd && f12::crc32c(0, blk.data(), q.bytes) == ix[0] &&
                        f12::decode(blk.data(), q.rows, q.k, (const uint16_t *)esc.data(), 0, esc_total, dec.data()) &&
                        !memcmp(dec.data(), orig, dec.size() * 2) && f12::crc32c(0, orig, dec.size() * 2) == ix[1];
        picks += (picks.empty() ? "" : ", ") + std::to_string(L) + "/" + std::to_string(e) + "/" + std::to_string(p);
        if (!ok)
            throw bad(dir, "layer " + std::to_string(L) + " expert " + std::to_string(e) + " block " + std::to_string(p) + ": " +
                               (rd ? "decoded, not the checkpoint's bytes (or not its index entry)" : "cannot be read"));
    }
    fprintf(stderr, "stbl: STBL_F12: %s (format %u, converter %s): %d layers, an expert %llu bytes in the slot (the checkpoint's %llu), "
            "escape list %.1f MB on the device; sample check %d blocks decoded identical to the checkpoint%s%s%s\n", dir.c_str(), f12::kVersion,
            tag.c_str(), moe, (unsigned long long)xbytes, (unsigned long long)raw_slot, 2e-6 * esc_total, sample, sample ? " (layer/expert/block " : "",
            picks.c_str(), sample ? ")" : "");
    return s.release();
}

// The f12 files' read descriptors, after the checkpoint's in m->rfd (ExpSrc::shard s->shard0 + i): O_DIRECT when the shards'
// are, else buffered.
void f12_fds(stbl_model *m) {
    F12Store &s = *m->f12;
    if ((int)m->rfd.size() != s.shard0) throw std::runtime_error("STBL_F12: read descriptors out of order");
    for (const std::string &p : s.paths) {
        const int d = ::open(p.c_str(), O_RDONLY | (m->direct ? O_DIRECT : 0));
        if (d < 0) throw std::runtime_error("STBL_F12: cannot open " + p);
        m->rfd.push_back(d);
    }
}
