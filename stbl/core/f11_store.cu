// STBL_F11: the routed experts in their F11 form (core/f11_format.h K layout, 11 bits a value), the STBL_F12 store's shape: a
// directory written by `f12conv --format f11` holds, per MoE layer, every expert's blocks back to back (Lxx.f11) and the exception
// list exc.bin (one byte an exception, all the experts', the row records' starts global); the load reads the experts from there into
// slots of that size and the recipe's expert kernel reads F11 blocks (stbl_f11_cols). Default off:
//   STBL_F11=1        the directory beside the checkpoint: its path + ".f11"
//   STBL_F11=DIR      that directory
//   STBL_F11_SAMPLE=N blocks decoded at load and compared with the checkpoint's bytes (default 4; 0: none)
// Opened by a recipe whose expert kernels read F11 blocks, at the end of its LoadStep::kWeights (qwen4_exp's BF16 checkpoint); the
// core then leaves STBL_F12 closed (engine_load: m->f12 already set). The result is an F12Store with f11 set: the layers' segment
// tables point at the F11 files as f12_open points them at the f12 ones, esc is the exception bytes on the device (8 zero bytes
// after the last: a kernel reads the two words from its cursor's word on). The checks are f12_open's: the manifest (f11.manifest,
// first line "stbl-f11 1") names this checkpoint and every MoE layer, each block the very tensor, offset and shape the recipe's
// segment table reads; anything else is an error (no quiet fall back). STBL_F12 or STBL_ENT set with it: an error.
// Not a compile unit: stbl/model.cu includes it at its end inside the anonymous namespace, after core/f12_store.cu (the declaration
// is in core/derived_decl.h).

namespace f11s {

std::runtime_error bad(const std::string &dir, const std::string &why) { return dvs::bad("STBL_F11", dir, why); }

struct Src {
    std::string tensor, shard;
    uint64_t off = 0, at = 0, bytes = 0;
    int rows = 0, k = 0;
};
struct Lay {
    std::string file;
    uint64_t esc_first = 0, esc_n = 0;
    std::vector<Src> src;  // by block, in order
    int ordinal = 0;       // its place among the manifest's layers (index.bin)
};

}  // namespace f11s

F12Store *f11_open(stbl_model *m, const std::string &ckpt) {
    using namespace f11s;
    using namespace dvs;
    if (!on("STBL_F11")) return nullptr;
    const char *v = getenv("STBL_F11");
    const std::string dir = strcmp(v, "1") ? std::string(v) : ckpt + ".f11";
    for (const char *o : kSwitches)
        if (on(o)) throw std::runtime_error(std::string("STBL_F11 and ") + o + " are both set: one derived expert store a load");
    const StDir &f = m->f;
    const Cfg &c = m->c;
    std::string tag;
    std::vector<std::pair<int, Lay>> lay;  // by layer number, in the manifest's order
    uint64_t experts = 0, xbytes = 0, esc_total = 0, raw_total = 0, f11_total = 0;
    int nblocks = 0;
    bool total = false;
    auto find = [&](int L) -> Lay * {
        for (auto &x : lay)
            if (x.first == L) return &x.second;
        return nullptr;
    };
    for (const std::string &line : derived_identity(m, ckpt, dir, "STBL_F11", "f11.manifest", "stbl-f11", f11::kVersion, &tag)) {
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
            Lay x;
            ls >> L >> x.file >> x.esc_first >> x.esc_n;
            x.ordinal = (int)lay.size();
            if (find(L)) throw bad(dir, "layer " + std::to_string(L) + " twice: " + line);
            lay.push_back({L, x});
        } else if (key == "src") {
            int L, p;
            Src s;
            ls >> L >> p >> s.tensor >> s.shard >> s.off >> s.rows >> s.k >> s.at >> s.bytes;
            Lay *x = find(L);
            if (!x) throw bad(dir, "src before its layer: " + line);
            if (p != (int)x->src.size()) throw bad(dir, "layer " + std::to_string(L) + " block " + std::to_string(p) + " out of order: " + line);
            x->src.push_back(s);
        } else if (key == "total") {
            if (total) throw bad(dir, "total twice: " + line);
            ls >> raw_total >> f11_total >> esc_total;
            total = true;
        }
    }
    if (!total || !experts || !xbytes || !nblocks || xbytes % 4096)
        throw bad(dir, "f11.manifest lacks its total line, or experts / expert_bytes / blocks (expert_bytes a multiple of 4 KiB)");
    {  // each layer's exceptions follow the previous layer's; together the exception list
        uint64_t at = 0;
        for (const auto &kv : lay) {
            if (kv.second.esc_first != at) throw bad(dir, "layer " + std::to_string(kv.first) + "'s exceptions do not follow the previous layer's");
            at += kv.second.esc_n;
        }
        if (at != esc_total) throw bad(dir, "the layers' exceptions (" + std::to_string(at) + ") are not the total's " + std::to_string(esc_total));
        if (esc_total > 0xffffffffull) throw bad(dir, "more than 2^32 exceptions");
    }
    if (experts != (uint64_t)c.experts) throw bad(dir, "made for " + std::to_string(experts) + " experts a layer, the checkpoint has " + std::to_string(c.experts));
    // a block as the manifest names it: the checkpoint's tensor of that shard, offset and shape, the F11 bytes of that shape, back to
    // back from 0, 4 KiB aligned
    auto block_ok = [&](const Src &q, uint64_t at, uint64_t slice) {
        const StTensor *t = f.tensor(q.tensor);
        return t && t->type == DT_BF16 && base_name(f.paths[t->shard]) == q.shard && t->offset == q.off && f11::shape_k(q.rows, q.k) &&
               slice == (uint64_t)q.rows * q.k * 2 && t->nbytes == slice * experts && q.bytes == f11::expert_block_bytes(q.rows, q.k) &&
               q.at == at && q.at % 4096 == 0;
    };
    std::unique_ptr<F12Store> s(new F12Store);
    s->dir = dir, s->shard0 = (int)f.paths.size(), s->f11 = 1;
    int moe = 0;
    uint64_t raw_slot = 0, raw_sum = 0;
    auto file_ok = [&](const std::string &fn) {
        struct stat st;
        return !stat((dir + "/" + fn).c_str(), &st) && (uint64_t)st.st_size == experts * xbytes;
    };
    for (int il = 0; il < c.layers; il++) {
        if (m->recipe->layer_kind(m, il) != LayerKind::kMoE) continue;
        moe++;
        ExpertLayout &xs = m->L[il].xs;
        const std::string at = "layer " + std::to_string(il) + ": ";
        const Lay *ly = find(il);
        if (!ly) throw bad(dir, at + "not in f11.manifest");
        if (xs.nseg != nblocks || (int)ly->src.size() != nblocks) throw bad(dir, at + "the recipe reads " + std::to_string(xs.nseg) + " segments, the manifest has " + std::to_string(ly->src.size()));
        if (!file_ok(ly->file)) throw bad(dir, at + ly->file + " missing or not " + std::to_string(experts * xbytes) + " bytes");
        ExpertLayout nx;
        nx.nseg = xs.nseg, nx.matrices = xs.matrices, nx.slot = xbytes, nx.piece_read = kPiece;
        uint64_t seg_at[kExpSegs] = {}, blk_end = 0;
        for (int p = 0; p < xs.nseg; p++) {
            const ExpSeg &g = xs.seg[p];
            const Src &q = ly->src[p];
            if (g.sdiv || g.cs_bytes) throw bad(dir, at + "segment " + std::to_string(p) + " has scales: not a BF16 matrix");
            if (!block_ok(q, blk_end, g.bytes))
                throw bad(dir, at + "segment " + std::to_string(p) + " is not the manifest's " + q.tensor + " (" + std::to_string(q.rows) + " x " + std::to_string(q.k) + ")");
            const StTensor *t = f.tensor(q.tensor);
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
        s->paths.push_back(dir + "/" + ly->file);
        xs = nx;
    }
    int past = 0;  // layers numbered past the model's (a draft head's experts): checked here, the recipe reads them
    for (const auto &kv : lay) {
        if (kv.first < c.layers) continue;
        const Lay &ly = kv.second;
        const std::string at = "layer " + std::to_string(kv.first) + " (past the model's layers): ";
        if ((int)ly.src.size() != nblocks) throw bad(dir, at + std::to_string(ly.src.size()) + " blocks, the manifest's blocks line " + std::to_string(nblocks));
        uint64_t blk_end = 0;
        for (int p = 0; p < nblocks; p++) {
            const Src &q = ly.src[p];
            if (!block_ok(q, blk_end, (uint64_t)q.rows * q.k * 2))
                throw bad(dir, at + "block " + std::to_string(p) + " is not the manifest's " + q.tensor + " (" + std::to_string(q.rows) + " x " + std::to_string(q.k) + ")");
            blk_end = q.at + q.bytes;
            raw_sum += (uint64_t)q.rows * q.k * 2 * experts;
        }
        if (blk_end != xbytes) throw bad(dir, at + "the blocks end at " + std::to_string(blk_end) + ", not at expert_bytes " + std::to_string(xbytes));
        if (!file_ok(ly.file)) throw bad(dir, at + ly.file + " missing or not " + std::to_string(experts * xbytes) + " bytes");
        s->paths.push_back(dir + "/" + ly.file);
        past++;
    }
    if ((size_t)(moe + past) != lay.size()) throw bad(dir, "f11.manifest has " + std::to_string(lay.size()) + " layers, the model " + std::to_string(moe) + " MoE layers");
    if (raw_total != raw_sum || f11_total != xbytes * experts * (moe + past))
        throw bad(dir, "the total line (" + std::to_string(raw_total) + " / " + std::to_string(f11_total) + ") is not these layers' " +
                           std::to_string(raw_sum) + " / " + std::to_string(xbytes * experts * (moe + past)));
    // the exception list onto the device in pieces through one host buffer (no host copy of the whole list), 8 zero bytes after it;
    // then out of the page cache (the cache is sized from MemAvailable next)
    {
        const std::string ep = dir + "/exc.bin";
        const int fd = ::open(ep.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || (uint64_t)st.st_size != esc_total) {
            if (fd >= 0) close(fd);
            throw bad(dir, "exc.bin missing or not " + std::to_string(esc_total) + " bytes");
        }
        const size_t dev = (esc_total + f11::kSlack + 15) / 16 * 16;
        uint8_t *d = nullptr;
        CK(cudaMalloc(&d, dev));
        CK(cudaMemset(d, 0, dev));
        std::vector<uint8_t> buf((size_t)64 << 20);
        for (uint64_t at = 0; at < esc_total;) {
            const size_t want = (size_t)std::min<uint64_t>(buf.size(), esc_total - at);
            const ssize_t n = pread(fd, buf.data(), want, (off_t)at);
            if (n <= 0) {
                close(fd);
                throw bad(dir, "exc.bin: a read failed at " + std::to_string(at));
            }
            CK(cudaMemcpy(d + at, buf.data(), (size_t)n, cudaMemcpyHostToDevice));
            at += (uint64_t)n;
        }
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
        s->esc = reinterpret_cast<uint16_t *>(d), s->esc_n = esc_total;
    }
    // the sample check: blocks read from the F11 files with their exceptions, decoded, against the checkpoint's bytes
    std::vector<int> ls;
    for (const auto &kv : lay) ls.push_back(kv.first);
    const auto [sample, picks] = derived_sample("STBL_F11_SAMPLE", 4, [&](std::mt19937_64 &rng) {
        const int L = ls[rng() % ls.size()], e = (int)(rng() % experts), p = (int)(rng() % nblocks);
        const Lay &ly = *find(L);
        const Src &q = ly.src[p];
        const StTensor *t = f.tensor(q.tensor);
        std::vector<uint8_t> blk(q.bytes);
        uint32_t ix[4] = {};  // index.bin: CRC32C of the block, of the official bytes, exceptions, first exception
        const int fd = ::open((dir + "/" + ly.file).c_str(), O_RDONLY), xd = ::open((dir + "/index.bin").c_str(), O_RDONLY),
                  ed = ::open((dir + "/exc.bin").c_str(), O_RDONLY);
        const uint64_t ioff = (((uint64_t)ly.ordinal * experts + e) * nblocks + p) * sizeof ix;
        bool rd = fd >= 0 && xd >= 0 && ed >= 0 && pread(fd, blk.data(), q.bytes, (off_t)((uint64_t)e * xbytes + q.at)) == (ssize_t)q.bytes &&
                  pread(xd, ix, sizeof ix, (off_t)ioff) == (ssize_t)sizeof ix && (uint64_t)ix[3] + ix[2] <= esc_total;
        std::vector<uint8_t> ex(rd ? ix[2] : 0);
        rd = rd && (ex.empty() || pread(ed, ex.data(), ex.size(), (off_t)ix[3]) == (ssize_t)ex.size());
        for (int d : {fd, xd, ed})
            if (d >= 0) posix_fadvise(d, 0, 0, POSIX_FADV_DONTNEED), close(d);
        const uint8_t *orig = f.map[t->shard] + q.off + (uint64_t)e * q.rows * q.k * 2;
        std::vector<uint16_t> dec((size_t)q.rows * q.k);
        const bool ok = rd && f12::crc32c(0, blk.data(), q.bytes) == ix[0] && f11::records_ok_k(blk.data(), q.rows, q.k, ix[3], ix[2]) &&
                        f11::decode_k(blk.data(), q.rows, q.k, ex.data(), ix[3], ix[2], dec.data()) && !memcmp(dec.data(), orig, dec.size() * 2) &&
                        f12::crc32c(0, orig, dec.size() * 2) == ix[1];
        if (!ok)
            throw bad(dir, "layer " + std::to_string(L) + " expert " + std::to_string(e) + " block " + std::to_string(p) + ": " +
                               (rd ? "decoded, not the checkpoint's bytes (or not its index entry)" : "cannot be read"));
        return std::to_string(L) + "/" + std::to_string(e) + "/" + std::to_string(p);
    });
    // the cover check: every layer file, one block's official bytes now against index.bin's CRC32C of the bytes it was made from
    // (a checkpoint whose contents changed with its shards' names, sizes and headers: core/derived_store.cu)
    derived_cover((int)ls.size(), [&](int i, std::mt19937_64 &rng) {
        const int L = ls[i], e = (int)(rng() % experts), p = (int)(rng() % nblocks);
        const auto &ly = *find(L);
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
    fprintf(stderr, "stbl: STBL_F11: %s (format %u, converter %s): %d layers, an expert %llu bytes in the slot (the checkpoint's %llu), "
            "exception list %.1f MB on the device; sample check %d blocks decoded identical to the checkpoint%s%s%s\n", dir.c_str(), f11::kVersion,
            tag.c_str(), moe, (unsigned long long)xbytes, (unsigned long long)raw_slot, 1e-6 * esc_total, sample, sample ? " (layer/expert/block " : "",
            picks.c_str(), sample ? ")" : "");
    if (past) fprintf(stderr, "stbl: STBL_F11: %d layer(s) past the model's (a draft head's experts), left to the recipe\n", past);
    return s.release();
}
