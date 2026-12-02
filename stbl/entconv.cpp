// entconv: the STBL_ENT converter (core/ent_format.h; design: notes 设计-GLM无损熵编码-2026-11-23.md). Reads a checkpoint's
// routed-expert FP8 matrices and writes their entropy-coded form into a directory of its own (the checkpoint is only read):
//   Lnnn.ent     per MoE layer nnn: expert e at e x stride (stride = an expert's bytes as is), its matrices in the order of the
//                PATTERNs at their offsets as is, and each 2 MiB piece of a matrix at its own offset as is: the coded piece
//                (core/ent_format.h) at the start of that 2 MiB, padded to 4 KiB; the rest of the 2 MiB a hole (never written).
//                A piece that does not code below 2 MiB - 4 KiB is written as is (its index entry says so).
//   tables.bin   per layer and matrix kind the 16 code lengths (table number = layer's place x kinds + kind)
//   index.bin    per layer, expert and piece: coded bytes (2 MiB as is), flags (1: as is), CRC32C of the written bytes, CRC32C
//                of the official bytes (16 bytes; entry = (layer's place x experts + e) x pieces an expert + offset / 2 MiB)
//   stats.tsv    per matrix: layer, expert, kind, coded bytes, bytes as is, ratio, pieces stored as is
//   ent.manifest written last: the checkpoint's identity, index.bin's and tables.bin's CRC32C, the layers, every expert's source
//                offsets, totals
// Each layer: pass 1 counts the exponents of every matrix kind over all experts (the layer's tables), pass 2 codes and writes,
// 32 experts at a time, then reads them back from the drive (O_DIRECT), decodes and compares with the official bytes; only
// then is Lnnn.ent.part renamed. The coding threads only code; one writer thread writes the coded pieces in file order
// (ordered_writer.h), so a layer file lies on the drive in order (--write par: every coding thread writes its own pieces at once,
// the old way, kept for comparisons only; the files' bytes are the same either way). A rerun resumes after progress.tsv's last layer
// (its complete lines are the record of the layers done; their files and the part files up to the recorded ends are never written
// again). What a run of this converter cut short leaves past that record is redone over: the first layer not in progress.tsv (its
// Lnnn.ent.part, or its Lnnn.ent when the run stopped between the rename and the progress line; the file is made anew, holes and
// all), the index / tables / stats part files' bytes past the recorded ends (cut back), a last progress line without its newline
// (cut off), and, once every layer is recorded, the final names the part files already had or a manifest's .part. Anything else
// stops the rerun (a file of a later layer, a part file shorter than recorded, part files without progress.tsv). The bytes are
// those of one run that never stopped.
// The model-level gate: the bytes on the drive (padded) at most 0.95 of the bytes as is; otherwise no manifest (exit 4).
//   build: make entconv (stbl/Makefile)
//   entconv [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] [--write seq|par] CKPT OUT PATTERN...
// PATTERN: one matrix kind of a MoE layer, in the engine's slot order: {L} the layer; with {E} a 2-D FP8 tensor per expert
// (GLM-5.3-Flash), without it a 3-D FP8 tensor [experts][rows][k]. Every matrix a multiple of 2 MiB.
// Exit: 0 done (or already done), 2 usage / input, 3 not enough free space, 4 gate not met, 5 a check failed or a rerun cannot resume,
// 6 stopped after ENTCONV_STOP_AFTER=N layers of this run (tests), 7 stopped in this run's first layer by ENTCONV_STOP_MID=S (tests:
// S 1 after its first group is written, 2 after the part files took its data, 3 after its rename; 4 between the final renames),
// 8 another run is converting into OUT.
#include <chrono>

#include "convert_common.h"
#include "core/ent_format.h"
#include "ordered_writer.h"

using namespace conv;

namespace {

struct Seg {  // one matrix kind of every expert of a layer
    std::vector<std::string> tensor;  // per expert (one name repeated for a 3-D tensor)
    std::vector<int> shard;
    std::vector<uint64_t> off;  // per expert: the official bytes' offset in its shard
    uint64_t bytes = 0, at = 0;  // a matrix's bytes; its offset in an expert
    int rows = 0, k = 0;
};
struct Layer {
    int L = 0;
    std::vector<Seg> seg;
};
struct IndexEntry {
    uint32_t bytes, flags, crc_blob, crc_orig;
};
static_assert(sizeof(IndexEntry) == 16, "index entry");

std::string subst(std::string s, const char *key, int v) {
    const size_t q = s.find(key);
    if (q != std::string::npos) s.replace(q, strlen(key), std::to_string(v));
    return s;
}

std::string layer_file(int L) {
    char fn[32];
    snprintf(fn, sizeof fn, "L%03d.ent", L);
    return fn;
}

}  // namespace

int main(int argc, char **argv) {
    g_prog = "entconv";
    int group = 32;
    double min_free_gb = 100;
    std::string tag = "unknown", model_type = "unknown";
    bool seq = true;  // --write seq (default): one writer thread in file order; par: the coding threads write at once
    int a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a += 2) {
        if (a + 1 >= argc) die(2, "usage");
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--threads") g_threads = std::max(1, atoi(v.c_str()));
        else if (k == "--group") group = std::max(1, atoi(v.c_str()));
        else if (k == "--min-free-gb") min_free_gb = atof(v.c_str());
        else if (k == "--tag") tag = v;
        else if (k == "--model-type") model_type = v;
        else if (k == "--write" && (v == "seq" || v == "par")) seq = v == "seq";
        else die(2, "unknown option " + k);
    }
    if (argc - a < 3) die(2, "usage: entconv [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] [--write seq|par] CKPT OUT PATTERN...");
    const std::string ckpt = argv[a], out = argv[a + 1];
    const std::vector<std::string> pats(argv + a + 2, argv + argc);
    const int ns = (int)pats.size();
    const auto t_start = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
    if (exists(out + "/ent.manifest")) {
        printf("entconv: %s/ent.manifest exists: already converted\n", out.c_str());
        return 0;
    }
    StDir f;
    std::string err;
    if (!f.open(ckpt, err)) die(2, err);

    // the layers: every L whose names exist for all patterns; the experts: {E} = 0, 1, ... while they exist (or the 3-D dim)
    std::vector<Layer> layers;
    int E = -1;
    for (int L = 0; L < 4096; L++) {
        Layer ly;
        ly.L = L;
        int found = 0;
        uint64_t at = 0;
        for (const std::string &p : pats) {
            if (p.find("{L}") == std::string::npos) die(2, "pattern without {L}: " + p);
            const bool per = p.find("{E}") != std::string::npos;
            const std::string n0 = subst(subst(p, "{L}", L), "{E}", 0);
            const StTensor *t = f.tensor(n0);
            if (!t) continue;
            found++;
            Seg s;
            if (t->type != DT_F8_E4M3) die(2, n0 + ": not FP8 e4m3 (entconv codes FP8 e4m3 only)");
            int e = 0;
            if (per) {
                if (t->dims.size() != 2) die(2, n0 + ": not a 2-D tensor");
                for (;; e++) {
                    const std::string ne = subst(subst(p, "{L}", L), "{E}", e);
                    const StTensor *u = f.tensor(ne);
                    if (!u) break;
                    if (u->type != DT_F8_E4M3 || u->dims != t->dims) die(2, ne + ": another dtype or shape than expert 0");
                    s.tensor.push_back(ne), s.shard.push_back(u->shard), s.off.push_back(u->offset);
                }
                s.rows = (int)t->dims[1], s.k = (int)t->dims[0], s.bytes = t->nbytes;
            } else {
                if (t->dims.size() != 3) die(2, n0 + ": not a 3-D tensor");
                e = (int)t->dims[2], s.rows = (int)t->dims[1], s.k = (int)t->dims[0], s.bytes = t->nbytes / (uint64_t)e;
                for (int x = 0; x < e; x++) s.tensor.push_back(n0), s.shard.push_back(t->shard), s.off.push_back(t->offset + (uint64_t)x * s.bytes);
            }
            if (E < 0) E = e;
            if (e != E) die(2, n0 + ": another expert count");
            if (s.bytes % ent::kPiece) die(2, n0 + ": a matrix of " + std::to_string(s.bytes) + " bytes, not a multiple of 2 MiB");
            s.at = at, at += s.bytes;
            ly.seg.push_back(s);
        }
        if (found && found != ns) die(2, "layer " + std::to_string(L) + " has only some of the patterns");
        if (found) layers.push_back(ly);
    }
    if (layers.empty() || E <= 0) die(2, "no tensor matches the patterns");
    uint64_t stride = 0;
    for (const Seg &s : layers[0].seg) stride += s.bytes;
    for (const Layer &ly : layers)
        for (int p = 0; p < ns; p++)
            if (ly.seg[p].bytes != layers[0].seg[p].bytes) die(2, "layers with experts of other shapes");
    const uint64_t PE = stride / ent::kPiece, raw_total = stride * E * layers.size();
    printf("entconv: %zu layers x %d experts, %d matrices an expert, %llu bytes an expert (%llu pieces), %.1f GB as is\n", layers.size(),
           E, ns, (unsigned long long)stride, (unsigned long long)PE, raw_total / 1e9);
    if (layers.size() * ns > 65535) die(2, "too many code tables");

    // resume: progress.tsv's complete lines are the layers done; the part files at their recorded ends (what is past them, cut back)
    if (mkdir(out.c_str(), 0775) && errno != EEXIST) die(2, "cannot make " + out);
    lock_dir(out);
    const std::string prog = out + "/progress.tsv", idxp = out + "/index.bin.part", tabp = out + "/tables.bin.part", stp = out + "/stats.tsv.part";
    size_t done = 0;
    uint64_t stats_bytes = 0, coded_total = 0, disk_total = 0, alloc_total = 0, prog_bytes = 0;
    if (FILE *pf = fopen(prog.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof line, pf)) {
            const size_t n = strlen(line);
            if (!n || line[n - 1] != '\n') break;  // a line cut short: not a record
            prog_bytes += n;
            int L;
            unsigned long long cb, db, ab, sb;
            if (sscanf(line, "layer %d %*s %llu %llu %llu %llu", &L, &cb, &db, &ab, &sb) != 5) continue;
            if (done >= layers.size() || layers[done].L != L) die(5, "progress.tsv does not fit these layers: " + std::string(line));
            coded_total += cb, disk_total += db, alloc_total += ab, stats_bytes = sb, done++;
        }
        fclose(pf);
    }
    for (size_t i = 0; i < done; i++)
        if (file_size(out + "/" + layer_file(layers[i].L)) != stride * E) die(5, layer_file(layers[i].L) + ": missing or of another size");
    if (!exists(prog) && (exists(idxp) || exists(tabp) || exists(stp))) die(5, "part files without progress.tsv: look before rerunning");
    if (exists(prog) && file_size(prog) > prog_bytes) {
        if (truncate(prog.c_str(), (off_t)prog_bytes)) die(5, "cannot cut back " + prog);
        printf("entconv: progress.tsv: a last line cut short, cut off\n");
    }
    for (size_t i = done + 1; i < layers.size(); i++) {  // only the first layer not recorded can be a cut-short run's
        const std::string fn = layer_file(layers[i].L);
        if (exists(out + "/" + fn) || exists(out + "/" + fn + ".part")) die(5, fn + "(.part) of a later layer than a rerun redoes: look before rerunning");
    }
    {  // the part files: at least what progress.tsv records (past that: the unrecorded layer's, cut back); once every layer is
       // recorded, a final name in place of a part file of the recorded size is the cut-short run's rename
        const uint64_t want[3] = {done * (uint64_t)E * PE * sizeof(IndexEntry), done * (uint64_t)ns * 16, stats_bytes};
        const char *nm[3] = {"index.bin", "tables.bin", "stats.tsv"};
        for (int i = 0; i < 3; i++) {
            const std::string part = out + "/" + nm[i] + ".part", fin = out + "/" + nm[i];
            if (!exists(part) && done == layers.size() && file_size(fin) == want[i]) continue;
            if (exists(fin)) die(5, fin + " exists before every layer is recorded: look before rerunning");
            const uint64_t have = exists(part) ? file_size(part) : 0;
            if (have < want[i]) die(5, part + " is shorter than progress.tsv records: look before rerunning");
            if (have > want[i] && truncate(part.c_str(), (off_t)want[i])) die(5, "cannot cut back " + part);
        }
    }
    if (done) printf("entconv: resuming after layer %d (%zu of %zu done)\n", layers[done - 1].L, done, layers.size());
    {
        const double fb = free_bytes(out), need = 0.86 * stride * E * (layers.size() - done) + min_free_gb * 1e9;
        printf("entconv: free %.1f GB, need about %.1f GB (%.0f GB kept free)\n", fb / 1e9, need / 1e9, min_free_gb);
        if (fb < need) return 3;
    }

    // the source shards: one O_DIRECT descriptor each
    std::map<int, int> sfd;
    for (const Layer &ly : layers)
        for (const Seg &s : ly.seg)
            for (int sh : s.shard)
                if (!sfd.count(sh)) {
                    const int d = open_direct(f.paths[sh], O_RDONLY);
                    if (d < 0) die(2, "cannot open " + f.paths[sh]);
                    sfd[sh] = d;
                }
    FILE *fi = nullptr, *ft = nullptr, *fs = nullptr, *fp = nullptr;
    if (done < layers.size()) {
        fi = fopen(idxp.c_str(), "ab"), ft = fopen(tabp.c_str(), "ab"), fs = fopen(stp.c_str(), "ab"), fp = fopen(prog.c_str(), "a");
        if (!fi || !ft || !fs || !fp) die(5, "cannot open the part files in " + out);
    }
    const char *stop_mid = getenv("ENTCONV_STOP_MID");  // tests
    const int stop_at = stop_mid ? atoi(stop_mid) : 0;
    const uint64_t cap = (ent::max_coded(ent::kPiece) + kAlign - 1) / kAlign * kAlign;
    std::vector<Buf> wbuf(g_threads), rbuf(g_threads);
    std::vector<std::vector<uint8_t>> tmp(g_threads, std::vector<uint8_t>(ent::kSubVals + 16)), dec(g_threads, std::vector<uint8_t>(ent::kPiece));
    // the reorder buffer: 4 pieces a coding thread (a piece as written is at most 2 MiB)
    owrite::Writer wr(seq ? 4 * (size_t)g_threads : 1, seq ? ent::kPiece : kAlign);
    if (!wr.ok_alloc()) die(5, "out of memory");
    printf("entconv: writes: %s\n", seq ? ("one writer thread in file order, " + std::to_string(wr.slots()) + " pieces of 2 MiB buffered").c_str()
                                          : "every coding thread writes its own pieces (--write par)");
    Buf src;
    // a group's official bytes: expert g's matrix p at src + (g x stride + at)
    auto read_group = [&](const Layer &ly, int e0, int ng) {
        src.get((size_t)ng * stride);
        par((size_t)ng * ns, [&](size_t i, int) {
            const int g = (int)(i / ns), p = (int)(i % ns);
            const Seg &s = ly.seg[p];
            Buf b;
            const uint8_t *q = read_range(sfd[s.shard[e0 + g]], s.off[e0 + g], s.bytes, b, false);
            memcpy(src.p + (uint64_t)g * stride + s.at, q, s.bytes);
        });
    };
    for (size_t li = done; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        const std::string fn = layer_file(ly.L), fin = out + "/" + fn, fpart = fin + ".part";
        if (exists(fpart) || exists(fin)) {
            if (li != done) die(5, fn + "(.part) exists past progress.tsv: look before rerunning");
            printf("entconv: layer %d: %s from a run cut short (not in progress.tsv): made again over it\n", ly.L, (exists(fpart) ? fn + ".part" : fn).c_str());
        }
        if (free_bytes(out) < (double)stride * E + min_free_gb * 1e9) {
            printf("entconv: free space below a layer as is + %.0f GB before layer %d\n", min_free_gb, ly.L);
            return 3;
        }
        // pass 1: the exponents of each matrix kind over all experts
        std::vector<std::vector<uint64_t>> cnt((size_t)g_threads * ns, std::vector<uint64_t>(16, 0));
        for (int e0 = 0; e0 < E; e0 += group) {
            const int ng = std::min(group, E - e0);
            read_group(ly, e0, ng);
            par((size_t)ng * PE, [&](size_t i, int w) {
                const int g = (int)(i / PE);
                const uint64_t o = (i % PE) * ent::kPiece;
                int p = 0;
                while (p + 1 < ns && ly.seg[p + 1].at <= o) p++;
                ent::count(src.p + (uint64_t)g * stride + o, ent::kPiece, cnt[(size_t)w * ns + p].data());
            });
        }
        std::vector<ent::Table> tab(ns);
        std::vector<uint8_t> lens((size_t)ns * 16);
        for (int p = 0; p < ns; p++) {
            uint64_t c16[16] = {};
            for (int w = 0; w < g_threads; w++)
                for (int s = 0; s < 16; s++) c16[s] += cnt[(size_t)w * ns + p][s];
            ent::build_lengths(c16, lens.data() + p * 16);
            if (!ent::build_table(lens.data() + p * 16, tab[p])) die(5, "a code table does not build");
        }
        const uint16_t tid0 = (uint16_t)(li * ns);
        // pass 2: code, write, read back, compare
        const int wfd = open_direct(fpart, O_WRONLY | O_CREAT | O_TRUNC, 0664);
        if (wfd < 0) die(5, "cannot create " + fpart);
        std::vector<IndexEntry> lidx((size_t)E * PE);
        uint64_t l_coded = 0, l_disk = 0, l_raw_pieces = 0;
        const double w0 = wr.t_write, i0 = wr.t_idle, r0 = wr.t_room;
        double t_pass2 = 0;
        for (int e0 = 0; e0 < E; e0 += group) {
            const int ng = std::min(group, E - e0);
            read_group(ly, e0, ng);
            std::atomic<bool> bad{false};
            const double tp = secs();
            if (seq) wr.begin(wfd, (size_t)ng * PE);  // piece i at (e0 + i / PE) x stride + (i % PE) x 2 MiB: number order is file order
            par((size_t)ng * PE, [&](size_t i, int w) {
                const int g = (int)(i / PE);
                const uint64_t j = i % PE, o = j * ent::kPiece;
                int p = 0;
                while (p + 1 < ns && ly.seg[p + 1].at <= o) p++;
                const uint8_t *v = src.p + (uint64_t)g * stride + o;
                IndexEntry &x = lidx[(size_t)(e0 + g) * PE + j];
                x.crc_orig = stblcrc::crc32c(0, v, ent::kPiece);
                wbuf[w].get(cap);
                uint64_t z = ent::encode(v, ent::kPiece, tab[p], (uint16_t)(tid0 + p), x.crc_orig, wbuf[w].p);
                x.flags = 0;
                if (z > ent::kPiece - kAlign) memcpy(wbuf[w].p, v, ent::kPiece), z = ent::kPiece, x.flags = 1;
                const uint64_t pad = (z + kAlign - 1) / kAlign * kAlign;
                memset(wbuf[w].p + z, 0, pad - z);
                x.bytes = (uint32_t)z, x.crc_blob = stblcrc::crc32c(0, wbuf[w].p, z);
                if (seq) memcpy(wr.room(i), wbuf[w].p, pad), wr.put(i, (uint64_t)(e0 + g) * stride + o, pad);
                else if (!write_at(wfd, wbuf[w].p, (uint64_t)(e0 + g) * stride + o, pad)) bad = true;
            });
            if (seq && !wr.end()) bad = true;
            t_pass2 += secs() - tp;
            if (bad) die(5, std::string("a write failed: ") + strerror(errno));
            if (fdatasync(wfd)) die(5, "fdatasync " + fpart);
            const int rfd = open_direct(fpart, O_RDONLY);
            if (rfd < 0) die(5, "cannot reopen " + fpart);
            std::atomic<int> differ{0};
            par((size_t)ng * PE, [&](size_t i, int w) {
                const int g = (int)(i / PE);
                const uint64_t j = i % PE, o = j * ent::kPiece;
                const IndexEntry &x = lidx[(size_t)(e0 + g) * PE + j];
                const uint64_t pad = ((uint64_t)x.bytes + kAlign - 1) / kAlign * kAlign;
                rbuf[w].get(cap);
                bool ok = true;
                for (uint64_t got = 0; ok && got < pad;) {
                    const ssize_t r = pread(rfd, rbuf[w].p + got, pad - got, (off_t)((uint64_t)(e0 + g) * stride + o + got));
                    if (r <= 0) ok = false;
                    else got += (uint64_t)r;
                }
                const uint8_t *v = src.p + (uint64_t)g * stride + o;
                ok = ok && stblcrc::crc32c(0, rbuf[w].p, x.bytes) == x.crc_blob;
                if (ok && x.flags) {
                    ok = !memcmp(rbuf[w].p, v, ent::kPiece);
                } else if (ok) {  // decode with the layer's tables (the header's number is tid0 + kind)
                    ent::PieceHdr h;
                    ok = ent::header(rbuf[w].p, x.bytes, h) && h.table >= tid0 && h.table < tid0 + ns && h.n == ent::kPiece &&
                         h.crc == x.crc_orig;
                    if (ok) {
                        for (int sb = 0; sb < h.nsub; sb++) ent::decode_sub(rbuf[w].p, h, tab[h.table - tid0], sb, dec[w].data(), tmp[w].data());
                        ok = !memcmp(dec[w].data(), v, ent::kPiece);
                    }
                }
                if (!ok && differ++ < 4) fprintf(stderr, "entconv: layer %d expert %d piece %llu: read back differs\n", ly.L, e0 + g, (unsigned long long)j);
            });
            close(rfd);
            if (differ) die(5, "layer " + std::to_string(ly.L) + ": " + std::to_string(differ.load()) + " pieces read back differ");
            if (stop_at == 1 && li == done) {
                printf("entconv: stopped in layer %d after its first group (ENTCONV_STOP_MID)\n", ly.L);
                return 7;
            }
        }
        if (ftruncate(wfd, (off_t)(stride * E)) || fdatasync(wfd)) die(5, "cannot set the size of " + fpart);
        close(wfd);
        std::string lstats;
        for (int e = 0; e < E; e++)
            for (int p = 0; p < ns; p++) {
                const Seg &s = ly.seg[p];
                uint64_t cb = 0, rp = 0;
                for (uint64_t o = s.at; o < s.at + s.bytes; o += ent::kPiece) {
                    const IndexEntry &x = lidx[(size_t)e * PE + o / ent::kPiece];
                    cb += x.bytes, rp += x.flags & 1;
                    l_disk += ((uint64_t)x.bytes + kAlign - 1) / kAlign * kAlign;
                }
                l_coded += cb, l_raw_pieces += rp;
                char line[160];
                snprintf(line, sizeof line, "%d\t%d\t%d\t%llu\t%llu\t%.5f\t%llu\n", ly.L, e, p, (unsigned long long)cb, (unsigned long long)s.bytes,
                         (double)cb / s.bytes, (unsigned long long)rp);
                lstats += line;
            }
        const uint64_t alloc = file_blocks_bytes(fpart);
        // the layer is verified: its index entries, tables and stats, then its name, then progress.tsv
        if (fwrite(lidx.data(), sizeof(IndexEntry), lidx.size(), fi) != lidx.size() || fwrite(lens.data(), 1, lens.size(), ft) != lens.size() ||
            fwrite(lstats.data(), 1, lstats.size(), fs) != lstats.size() || fflush(fi) || fflush(ft) || fflush(fs) || fsync(fileno(fi)) ||
            fsync(fileno(ft)) || fsync(fileno(fs)))
            die(5, "cannot write the part files");
        if (stop_at == 2 && li == done) {
            printf("entconv: stopped in layer %d before its rename (ENTCONV_STOP_MID)\n", ly.L);
            return 7;
        }
        if (rename(fpart.c_str(), fin.c_str())) die(5, "cannot rename " + fpart);
        fsync_path(out);
        if (stop_at == 3 && li == done) {
            printf("entconv: stopped in layer %d before its progress line (ENTCONV_STOP_MID)\n", ly.L);
            return 7;
        }
        coded_total += l_coded, disk_total += l_disk, alloc_total += alloc, stats_bytes += lstats.size();
        fprintf(fp, "layer %d %s %llu %llu %llu %llu\n", ly.L, fn.c_str(), (unsigned long long)l_coded, (unsigned long long)l_disk,
                (unsigned long long)alloc, (unsigned long long)stats_bytes);
        fflush(fp), fsync(fileno(fp));
        printf("entconv: layer %d: coded %.4f, on the drive %.4f (allocated %.4f), %llu pieces as is, verified, %.0f s\n", ly.L,
               (double)l_coded / (stride * E), (double)l_disk / (stride * E), (double)alloc / (stride * E), (unsigned long long)l_raw_pieces, secs());
        if (seq)
            printf("entconv: layer %d writes: code + write %.2f s; the writer in pwrite %.2f s, waiting for the next piece %.2f s; the coders waiting for "
                   "room %.2f s (summed over threads)\n", ly.L, t_pass2, wr.t_write - w0, wr.t_idle - i0, wr.t_room - r0);
        else
            printf("entconv: layer %d writes: code + write %.2f s (--write par)\n", ly.L, t_pass2);
        fflush(stdout);
        if (const char *sa = getenv("ENTCONV_STOP_AFTER"); sa && li + 1 - done >= (size_t)atoi(sa)) {  // tests: a run cut short
            printf("entconv: stopped after %s layers (ENTCONV_STOP_AFTER)\n", sa);
            return 6;
        }
    }
    for (FILE *x : {fi, ft, fs, fp})
        if (x) fclose(x);
    const double ratio = (double)disk_total / raw_total;
    printf("entconv: %.1f GB as is -> %.1f GB coded, %.1f GB on the drive (%.4f), %.1f GB allocated\n", raw_total / 1e9, coded_total / 1e9,
           disk_total / 1e9, ratio, alloc_total / 1e9);
    if (ratio > 0.95) {
        printf("entconv: the gate (0.95 on the drive) is not met: no manifest\n");
        return 4;
    }
    // the manifest: the checkpoint's identity, the layers, every expert's sources
    std::vector<int> shards;
    for (const auto &kv : sfd) shards.push_back(kv.first);
    std::string man = "stbl-ent " + std::to_string(ent::kVersion) + "\ntag " + tag + "\n" + identity(f, ckpt, model_type, shards);
    man += "experts " + std::to_string(E) + "\nexpert_stride " + std::to_string(stride) + "\npieces " + std::to_string(PE) + "\nsegs " +
           std::to_string(ns) + "\n";
    // the index and the tables tied to the manifest by their CRC32C (the load checks both whole)
    for (const auto &[key, part] : {std::make_pair("index_crc32c ", idxp), std::make_pair("tables_crc32c ", tabp)}) {
        const std::string path = exists(part) ? part : part.substr(0, part.size() - 5);  // renamed by a run cut short at the renames below
        FILE *fc = fopen(path.c_str(), "rb");
        if (!fc) die(5, "cannot read " + path);
        std::vector<uint8_t> b(1 << 20);
        uint32_t c = 0;
        for (size_t n; (n = fread(b.data(), 1, b.size(), fc)) > 0;) c = stblcrc::crc32c(c, b.data(), n);
        fclose(fc);
        man += key + hex8(c) + "\n";
    }
    for (int p = 0; p < ns; p++)
        man += "seg " + std::to_string(p) + " " + pats[p] + " " + std::to_string(layers[0].seg[p].bytes) + " " + std::to_string(layers[0].seg[p].rows) +
               " " + std::to_string(layers[0].seg[p].k) + " " + std::to_string(layers[0].seg[p].at) + "\n";
    for (size_t li = 0; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        man += "layer " + std::to_string(ly.L) + " " + layer_file(ly.L) + " " + std::to_string(li) + "\n";
        for (int p = 0; p < ns; p++)
            for (int e = 0; e < E; e++)
                man += "src " + std::to_string(ly.L) + " " + std::to_string(p) + " " + std::to_string(e) + " " + base_name(f.paths[ly.seg[p].shard[e]]) +
                       " " + std::to_string(ly.seg[p].off[e]) + "\n";
    }
    char tot[200];
    snprintf(tot, sizeof tot, "total %llu %llu %llu %llu %.6f\nend\n", (unsigned long long)raw_total, (unsigned long long)coded_total,
             (unsigned long long)disk_total, (unsigned long long)alloc_total, ratio);
    man += tot;
    for (const char *nm : {"index.bin", "tables.bin", "stats.tsv"}) {
        const std::string from = out + "/" + nm + ".part", to = out + "/" + nm;
        if (!exists(from) && exists(to)) continue;  // renamed by a run cut short here (its size checked above)
        if (exists(to) || rename(from.c_str(), to.c_str())) die(5, std::string("cannot rename ") + nm + ".part");
        if (stop_at == 4) {
            printf("entconv: stopped after renaming %s.part (ENTCONV_STOP_MID)\n", nm);
            return 7;
        }
    }
    write_final(out, "ent.manifest", man);
    printf("entconv: done in %.0f s: %s/ent.manifest\n", secs(), out.c_str());
    return 0;
}
