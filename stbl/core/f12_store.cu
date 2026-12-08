// STBL_F12: the routed experts in their f12 form (core/f12_format.h, whose header gives the design). A
// directory written by the converter (stbl/f12conv.cpp, `stblarge f12-convert`) holds, per MoE layer, every expert's matrices as
// f12 blocks back to back, and the escape list; the load (core/engine_load.cu) then reads the experts from there into slots of
// that size and the recipe's ExpertOp::f12 computes on them. Default off: STBL_F12 unset or 0 leaves the load as it was.
//   STBL_F12=1        the directory beside the checkpoint: its path + ".f12"
//   STBL_F12=DIR      that directory
//   STBL_F12_SAMPLE=N blocks decoded at load and compared with the checkpoint's bytes (default 4; 0: none)
// The manifest (f12.manifest) must name this checkpoint: its model_type, config.json's CRC32C, the size and header CRC32C of
// every shard the experts come from, and per layer and segment the very tensor offset and shape the recipe's segment table
// reads; every MoE layer must be in it. Anything else is an error (no quiet fall back to the checkpoint's form).
// Format 1 or 2 (core/f12_format.h; the manifest's first line), each block of a shape its format takes. Layers numbered past the
// model's (a draft head's experts, f12conv's later pattern groups) are checked the same way against their tensors, their files
// opened after the MoE layers', and left to the recipe that reads them (Qwen3.8-Flash-Next's draft head).
// Not a compile unit: stbl/model.cu includes it at its end inside the anonymous namespace, after core/derived_store.cu (the
// declarations are in core/derived_decl.h).

namespace f12s {

std::runtime_error bad(const std::string &dir, const std::string &why) { return dvs::bad("STBL_F12", dir, why); }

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
    using namespace dvs;
    const std::string dir = derived_dir("STBL_F12", ".f12", ckpt);
    if (dir.empty()) return nullptr;
    const StDir &f = m->f;
    const Cfg &c = m->c;
    std::string tag;
    uint32_t ver = f12::kVersion;  // the manifest's format, 1 or 2 (derived_identity refuses any other)
    {
        // Its first two words, read from the bytes in place: no std::string built from the vector's iterators, a template
        // instance derived_identity has to itself.
        std::vector<uint8_t> man;
        if (slurp(dir + "/f12.manifest", man)) {
            char head[64] = {};
            if (!man.empty()) memcpy(head, man.data(), man.size() < sizeof head - 1 ? man.size() : sizeof head - 1);
            char magic[16] = {};
            unsigned v = 0;
            if (sscanf(head, "%15s %u", magic, &v) == 2 && !strcmp(magic, "stbl-f12") && (v == 1 || v == 2)) ver = v;
        }
    }
    std::map<int, LayerLine> lay;
    uint64_t experts = 0, xbytes = 0, esc_total = 0, raw_total = 0, f12_total = 0;
    int nblocks = 0;
    bool total = false;
    for (const std::string &line : derived_identity(m, ckpt, dir, "STBL_F12", "f12.manifest", "stbl-f12", ver, &tag)) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "experts") {
            ls >> experts;
        } else if (key == "expert_bytes") {
            ls >> xbytes;
        } else if (key == "blocks") {
            ls >> nblocks;
        } else if (key == "layer") {
            int L;
            LayerLine x;
            ls >> L >> x.file >> x.esc_first >> x.esc_n;
            x.ordinal = (int)lay.size();
            if (!lay.emplace(L, x).second) throw bad(dir, "layer " + std::to_string(L) + " twice: " + line);
        } else if (key == "src") {
            int L, p;
            SrcLine s;
            ls >> L >> p >> s.tensor >> s.shard >> s.off >> s.rows >> s.k >> s.at >> s.bytes;
            if (!lay.count(L)) throw bad(dir, "src before its layer: " + line);
            if (!lay[L].src.emplace(p, s).second) throw bad(dir, "layer " + std::to_string(L) + " block " + std::to_string(p) + " twice: " + line);
        } else if (key == "total") {
            if (total) throw bad(dir, "total twice: " + line);
            ls >> raw_total >> f12_total >> esc_total;
            total = true;
        }
    }
    if (!total || !experts || !xbytes || !nblocks || xbytes % 4096)
        throw bad(dir, "f12.manifest lacks its total line, or experts / expert_bytes / blocks (expert_bytes a multiple of 4 KiB)");
    {  // each layer's escapes follow the previous layer's; together the escape list
        uint64_t at = 0;
        for (const auto &kv : lay) {
            if (kv.second.esc_first != at) throw bad(dir, "layer " + std::to_string(kv.first) + "'s escapes do not follow the previous layer's");
            at += kv.second.esc_n;
        }
        if (at != esc_total) throw bad(dir, "the layers' escapes (" + std::to_string(at) + ") are not the total's " + std::to_string(esc_total));
    }
    if (experts != (uint64_t)c.experts) throw bad(dir, "made for " + std::to_string(experts) + " experts a layer, the checkpoint has " + std::to_string(c.experts));
    // every MoE layer's segments: the tensors the manifest names, at the recipe's offsets; then the f12 blocks instead
    std::unique_ptr<F12Store> s(new F12Store);
    s->dir = dir, s->shard0 = (int)f.paths.size();
    int moe = 0;
    uint64_t raw_slot = 0, raw_sum = 0;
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
        nx.nseg = xs.nseg, nx.matrices = xs.matrices, nx.slot = xbytes, nx.piece_read = kPiece;
        uint64_t seg_at[kExpSegs] = {}, blk_end = 0;  // the blocks back to back from 0, 4 KiB aligned, filling expert_bytes
        for (int p = 0; p < xs.nseg; p++) {
            const ExpSeg &g = xs.seg[p];
            auto st = ly.src.find(p);
            if (st == ly.src.end()) throw bad(dir, at + "no block for segment " + std::to_string(p));
            const SrcLine &q = st->second;
            const StTensor *t = f.tensor(q.tensor);
            if (g.sdiv || g.cs_bytes) throw bad(dir, at + "segment " + std::to_string(p) + " has scales: not a BF16 matrix");
            if (!t || t->type != DT_BF16 || base_name(f.paths[t->shard]) != q.shard || t->offset != q.off || !f12::shape_ok_v(ver, q.rows, q.k) ||
                g.bytes != (uint64_t)q.rows * q.k * 2 || q.bytes != f12::block_bytes(q.rows, q.k) || q.at != blk_end || q.at % 4096)
                throw bad(dir, at + "segment " + std::to_string(p) + " is not the manifest's " + q.tensor + " (" + std::to_string(q.rows) + " x " + std::to_string(q.k) + ")");
            for (int e = 0; e < c.experts; e++)
                if (xs.src[p][e].shard != t->shard || xs.src[p][e].w != q.off + (uint64_t)e * g.bytes)
                    throw bad(dir, at + "the recipe's expert " + std::to_string(e) + " is not at " + q.tensor + "'s slice " + std::to_string(e));
            nx.seg[p].at = q.at, nx.seg[p].bytes = q.bytes, nx.seg[p].mat = g.mat;
            seg_at[p] = q.at, blk_end = q.at + q.bytes;
        }
        if (blk_end != xbytes) throw bad(dir, at + "the blocks end at " + std::to_string(blk_end) + ", not at expert_bytes " + std::to_string(xbytes));
        derived_relayout(nx, s->shard0 + (int)s->paths.size(), xbytes, seg_at, c.experts);
        for (int k = 0; k < xs.matrices; k++) {  // a matrix starts where a segment of it starts
            int p = 0;
            while (p < xs.nseg && xs.seg[p].at != xs.mat_at[k]) p++;
            if (p == xs.nseg) throw bad(dir, at + "matrix " + std::to_string(k) + " does not start a segment");
            nx.mat_at[k] = nx.seg[p].at;
        }
        raw_slot = std::max(raw_slot, xs.slot);
        raw_sum += xs.slot * experts;
        s->paths.push_back(dir + "/" + ly.file);
        xs = nx;
    }
    int past = 0;  // layers numbered past the model's: their blocks' tensors and file checked here, the recipe reads them
    for (const auto &kv : lay) {
        if (kv.first < c.layers) continue;
        const LayerLine &ly = kv.second;
        const std::string at = "layer " + std::to_string(kv.first) + " (past the model's layers): ";
        if ((int)ly.src.size() != nblocks) throw bad(dir, at + std::to_string(ly.src.size()) + " blocks, the manifest's blocks line " + std::to_string(nblocks));
        uint64_t blk_end = 0;
        int p = 0;
        for (const auto &pq : ly.src) {
            const SrcLine &q = pq.second;
            const StTensor *t = f.tensor(q.tensor);
            if (pq.first != p++ || !t || t->type != DT_BF16 || base_name(f.paths[t->shard]) != q.shard || t->offset != q.off || !f12::shape_ok_v(ver, q.rows, q.k) ||
                t->nbytes != (uint64_t)q.rows * q.k * 2 * experts || q.bytes != f12::block_bytes(q.rows, q.k) || q.at != blk_end || q.at % 4096)
                throw bad(dir, at + "block " + std::to_string(pq.first) + " is not the manifest's " + q.tensor + " (" + std::to_string(q.rows) + " x " + std::to_string(q.k) + ")");
            blk_end = q.at + q.bytes;
            raw_sum += (uint64_t)q.rows * q.k * 2 * experts;
        }
        if (blk_end != xbytes) throw bad(dir, at + "the blocks end at " + std::to_string(blk_end) + ", not at expert_bytes " + std::to_string(xbytes));
        struct stat st;
        if (stat((dir + "/" + ly.file).c_str(), &st) || (uint64_t)st.st_size != experts * xbytes)
            throw bad(dir, at + ly.file + " missing or not " + std::to_string(experts * xbytes) + " bytes");
        s->paths.push_back(dir + "/" + ly.file);
        past++;
    }
    if ((size_t)(moe + past) != lay.size()) throw bad(dir, "f12.manifest has " + std::to_string(lay.size()) + " layers, the model " + std::to_string(moe) + " MoE layers");
    if (raw_total != raw_sum || f12_total != xbytes * experts * (moe + past))
        throw bad(dir, "the total line (" + std::to_string(raw_total) + " / " + std::to_string(f12_total) + ") is not these layers' " +
                           std::to_string(raw_sum) + " / " + std::to_string(xbytes * experts * (moe + past)));
    // the escape list: on the device for the kernels; its host copy for the sample check
    std::vector<uint8_t> esc;
    if (!slurp(dir + "/exc.bin", esc) || esc.size() != esc_total * 2) throw bad(dir, "exc.bin missing or not " + std::to_string(esc_total * 2) + " bytes");
    s->esc_n = esc_total;
    CK(cudaMalloc(&s->esc, std::max<size_t>(esc.size(), 16)));
    if (!esc.empty()) CK(cudaMemcpy(s->esc, esc.data(), esc.size(), cudaMemcpyHostToDevice));
    // the sample check: blocks read from the f12 files, decoded, against the checkpoint's bytes
    std::vector<int> moes;
    for (const auto &kv : lay) moes.push_back(kv.first);
    const auto [sample, picks] = derived_sample("STBL_F12_SAMPLE", 4, [&](std::mt19937_64 &rng) {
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
        if (!ok)
            throw bad(dir, "layer " + std::to_string(L) + " expert " + std::to_string(e) + " block " + std::to_string(p) + ": " +
                               (rd ? "decoded, not the checkpoint's bytes (or not its index entry)" : "cannot be read"));
        return std::to_string(L) + "/" + std::to_string(e) + "/" + std::to_string(p);
    });
    // the cover check: every layer file, one block's official bytes now against index.bin's CRC32C of the bytes it was made from
    // (a checkpoint whose contents changed with its shards' names, sizes and headers: core/derived_store.cu)
    derived_cover((int)moes.size(), [&](int i, std::mt19937_64 &rng) {
        const int L = moes[i], e = (int)(rng() % experts), p = (int)(rng() % nblocks);
        const auto &ly = lay[L];
        const auto &q = ly.src.at(p);
        const StTensor *t = f.tensor(q.tensor);
        uint32_t ix[4] = {};
        const int xd = ::open((dir + "/index.bin").c_str(), O_RDONLY);
        const uint64_t ioff = (((uint64_t)ly.ordinal * experts + e) * nblocks + p) * sizeof ix;
        const bool rd = xd >= 0 && pread(xd, ix, sizeof ix, (off_t)ioff) == (ssize_t)sizeof ix;
        if (xd >= 0) close(xd);
        if (!rd) throw bad(dir, "index.bin cannot be read");
        const uint8_t *orig = f.map[t->shard] + q.off + (uint64_t)e * q.rows * q.k * 2;
        const uint32_t now = f12::crc32c(0, orig, (size_t)q.rows * q.k * 2);
        if (now != ix[1])
            throw bad(dir, "layer " + std::to_string(L) + " (expert " + std::to_string(e) + " block " + std::to_string(p) + ", from " + q.tensor +
                               "): the checkpoint's bytes are not those the copy was made from (CRC32C " + dvs::hex8(now) + " / " +
                               dvs::hex8(ix[1]) + "): " + dvs::again(dir, ckpt));
    });
    fprintf(stderr, "stbl: STBL_F12: %s (format %u, converter %s): %d layers, an expert %llu bytes in the slot (the checkpoint's %llu), "
            "escape list %.1f MB on the device; sample check %d blocks decoded identical to the checkpoint%s%s%s\n", dir.c_str(), ver,
            tag.c_str(), moe, (unsigned long long)xbytes, (unsigned long long)raw_slot, 2e-6 * esc_total, sample, sample ? " (layer/expert/block " : "",
            picks.c_str(), sample ? ")" : "");
    if (past) fprintf(stderr, "stbl: STBL_F12: %d layer(s) past the model's (a draft head's experts), left to the recipe\n", past);
    return s.release();
}

// The f12 files' read descriptors, after the checkpoint's in m->rfd (ExpSrc::shard s->shard0 + i).
void f12_fds(stbl_model *m) { derived_fds(m, m->f12->shard0, m->f12->paths, "STBL_F12"); }
