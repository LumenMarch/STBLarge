// f12conv: the f12 converter (STBL_F12; core/f12_format.h). Reads a checkpoint's routed-expert BF16 tensors and writes their
// f12 form into a directory of its own (the checkpoint is only read): per MoE layer a file Lxx.f12 with expert e at
// e x expert_bytes, its blocks in the order of the PATTERNs ([gate_up][down] for Hy4-flash), and for the whole model the escape
// list exc.bin (u16), index.bin (per layer, expert and block: CRC32C of the block, CRC32C of the official bytes, escapes, first
// escape), stats.tsv (per matrix: escapes and the bytes with its share of the escape list) and, written last, f12.manifest
// (what the engine reads: the source shards' identities, the blocks of each layer). Each layer is written as Lxx.f12.part,
// read back from the drive (O_DIRECT where the file system has it), decoded and compared byte for byte with the official
// bytes, and only then renamed. A rerun resumes after the last layer in progress.tsv (its complete lines are the record of the
// layers done; their files and the part files up to the recorded ends are never written again). What a run of this converter cut
// short leaves past that record is redone over: the first layer not in progress.tsv (its Lxx.f12.part, or its Lxx.f12 when the run
// stopped between the rename and the progress line), the escape / index / stats part files' bytes past the recorded ends (cut
// back), a last progress line without its newline (cut off), and, once every layer is recorded, the final names the part files
// already had or a manifest's .part. Anything else stops the rerun (a file of a later layer, a part file shorter than recorded,
// part files without progress.tsv). The bytes are those of one run that never stopped.
// Writes: the threads only encode; each group's bytes are written by one thread in file order (one pwrite over the group), so a
// layer file lies on the drive in order (--write par: the group cut into 8 MiB chunks written by all threads at once, the old way,
// kept for comparisons only; the files' bytes are the same either way).
// The model-level gate (f12 only): the f12 bytes with the escape list at most 0.90 of the BF16 bytes, the escape list at most 1% of
// them; otherwise no manifest (exit 4).
// The format (core/f12_format.h): 1 when every block is of format 1's shapes (the output then as it always was), else 2.
// --format f11 (STBL_F11, read by `<checkpoint>.f11`): the experts' F11 blocks (core/f11_format.h K layout, 11 bits a value, any
// rows % 4 and k % 32), layer files Lxx.f11, the exception list exc.bin one byte an exception, f11.manifest headed "stbl-f11 1";
// written in file order only (--write seq), no model-level gate; the rest (resume, read back, index, stats) as for f12.
//   build: make f12conv (stbl/Makefile)
//   f12conv [--format f12|f11] [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] [--write seq|par] CKPT OUT PATTERN...
// PATTERN: a 3-D BF16 tensor [experts][rows][k] per MoE layer, {L} for the layer number (model.json's expert_tensors). Patterns
// with the same text before {L} are a group, the groups in the order they first come: the first group's layers keep their
// numbers L; a later group's (Qwen3.8-Flash-Next's draft head, mtp.layers.{L}) are numbered on from the previous group's last
// layer + 1 + L. Every group has as many patterns, its blocks of the same shapes in the same order.
// Exit: 0 done (or already done), 2 usage / input, 3 not enough free space, 4 gate not met, 5 a check failed or a rerun cannot resume,
// 6 stopped after F12CONV_STOP_AFTER=N layers of this run (tests), 7 stopped in this run's first layer by F12CONV_STOP_MID=S (tests:
// S 1 after its first group is written, 2 after the part files took its data, 3 after its rename; 4 between the final renames;
// 5 after its first group is read back and checked, with that group's bytes and times),
// 8 another run is converting into OUT.
#include <chrono>

#include "convert_common.h"
#include "core/f11_format.h"
#include "core/f12_format.h"

using namespace conv;

namespace {

void write_all(int fd, const uint8_t *p, uint64_t off, uint64_t n, bool seq) {  // n and off multiples of 4 KiB
    if (seq) {  // one thread, in file order
        if (!write_at(fd, p, off, n)) die(5, std::string("a write failed: ") + strerror(errno));
        return;
    }
    std::atomic<bool> bad{false};
    par((n + kChunk - 1) / kChunk, [&](size_t i, int) {
        const uint64_t o = i * kChunk, len = std::min(kChunk, n - o);
        if (!write_at(fd, p + o, off + o, len)) bad = true;
    });
    if (bad) die(5, std::string("a write failed: ") + strerror(errno));
}

struct Src {  // one block of every expert of a layer
    std::string tensor;
    int shard = 0;
    uint64_t off = 0, raw = 0;  // the tensor's data offset in its shard; an expert's BF16 bytes
    int rows = 0, k = 0;
    uint64_t at = 0, bytes = 0;  // the block in an expert's f12 bytes
};
struct Layer {
    int L = 0;
    std::vector<Src> src;
};

struct IndexEntry {
    uint32_t crc_block, crc_orig, esc, first;
};

}  // namespace

int main(int argc, char **argv) {
    g_prog = "f12conv";
    int group = 32;
    double min_free_gb = 100;
    std::string tag = "unknown", model_type = "unknown";
    bool seq = true;  // --write seq (default): one thread writes each group in file order; par: all threads write 8 MiB chunks at once
    bool f11 = false;  // --format f11
    int a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a += 2) {
        if (a + 1 >= argc) die(2, "usage");
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--format" && (v == "f12" || v == "f11")) f11 = v == "f11";
        else if (k == "--threads") g_threads = std::max(1, atoi(v.c_str()));
        else if (k == "--group") group = std::max(1, atoi(v.c_str()));
        else if (k == "--min-free-gb") min_free_gb = atof(v.c_str());
        else if (k == "--tag") tag = v;
        else if (k == "--model-type") model_type = v;
        else if (k == "--write" && (v == "seq" || v == "par")) seq = v == "seq";
        else die(2, "unknown option " + k);
    }
    if (argc - a < 3) die(2, "usage: f12conv [--format f12|f11] [--threads N] [--group N] [--min-free-gb G] [--tag TEXT] [--model-type T] [--write seq|par] CKPT OUT PATTERN...");
    if (f11 && !seq) die(2, "--format f11 writes in file order only (--write seq)");
    const char *ext = f11 ? "f11" : "f12";  // the layer files' and the manifest's names
    const uint64_t esz = f11 ? 1 : 2;       // an escape's bytes in exc.bin
    const std::string mname = std::string(ext) + ".manifest";
    const std::string ckpt = argv[a], out = argv[a + 1];
    std::vector<std::string> pats(argv + a + 2, argv + argc);
    f12::crc32c(0, "", 0);  // the table, before any thread
    const auto t_start = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    if (exists(out + "/" + mname)) {
        printf("f12conv: %s/%s exists: already converted\n", out.c_str(), mname.c_str());
        return 0;
    }
    StDir f;
    std::string err;
    if (!f.open(ckpt, err)) die(2, err);

    // the groups of patterns (their text before {L}); then each group's layers: every L whose names exist for all its patterns
    std::vector<std::string> gkey;
    std::vector<std::vector<std::string>> gpat;
    for (const std::string &p : pats) {
        const size_t q = p.find("{L}");
        if (q == std::string::npos) die(2, "pattern without {L}: " + p);
        const size_t g = std::find(gkey.begin(), gkey.end(), p.substr(0, q)) - gkey.begin();
        if (g == gkey.size()) gkey.push_back(p.substr(0, q)), gpat.emplace_back();
        gpat[g].push_back(p);
    }
    for (const auto &gp : gpat)
        if (gp.size() != gpat[0].size()) die(2, "pattern groups of different sizes (" + gkey[0] + "{L}..., " + gp[0] + ")");
    std::vector<Layer> layers;
    std::vector<int> gfirst;  // each group's first layer number
    int E = -1;
    uint32_t version = 1;
    for (size_t gi = 0; gi < gpat.size(); gi++) {
        const int L0 = layers.empty() ? 0 : layers.back().L + 1;
        gfirst.push_back(L0);
        for (int L = 0; L < 4096; L++) {
            Layer ly;
            ly.L = L0 + L;
            int found = 0;
            uint64_t at = 0;
            for (const std::string &p : gpat[gi]) {
                std::string name = p;
                name.replace(name.find("{L}"), 3, std::to_string(L));
                const StTensor *t = f.tensor(name);
                if (!t) continue;
                found++;
                if (t->type != DT_BF16 || t->dims.size() != 3) die(2, name + ": not a 3-D BF16 tensor (f12 encodes BF16 only)");
                const int e = (int)t->dims[2], rows = (int)t->dims[1], k = (int)t->dims[0];
                if (E < 0) E = e;
                if (e != E) die(2, name + ": another expert count");
                const uint32_t v = f11 ? (f11::shape_k(rows, k) ? f11::kVersion : 0) : f12::version_of(rows, k);
                if (!v) die(2, name + (f11 ? ": a shape F11 does not take (rows % 4, k % 32)" : ": a shape the f12 format does not take (rows % 4; k % 512 0, or 128 after a segment)"));
                version = std::max(version, v);
                Src s;
                s.tensor = name, s.shard = t->shard, s.off = t->offset, s.raw = t->nbytes / (uint64_t)e, s.rows = rows, s.k = k;
                s.at = at, s.bytes = f11 ? f11::expert_block_bytes(rows, k) : f12::block_bytes(rows, k);
                at += s.bytes;
                ly.src.push_back(s);
            }
            if (found && found != (int)gpat[gi].size()) die(2, "layer " + std::to_string(L) + " has only some of the patterns");
            if (found) layers.push_back(ly);
        }
        if (layers.empty() || layers.back().L < L0) die(2, "no tensor matches the patterns");
    }
    const int nt = (int)gpat[0].size();
    uint64_t stride = 0, raw_e = 0;
    for (const Src &s : layers[0].src) stride += s.bytes, raw_e += s.raw;
    for (const Layer &ly : layers) {
        uint64_t s1 = 0;
        for (const Src &s : ly.src) s1 += s.bytes;
        if (s1 != stride) die(2, "layers with experts of other shapes");
        for (int t = 0; t < nt; t++)  // every group's block t of block 0's shape (the engine reads them by one segment table)
            if (ly.src[t].rows != layers[0].src[t].rows || ly.src[t].k != layers[0].src[t].k) die(2, "layers with experts of other shapes");
    }
    const uint64_t raw_total = raw_e * E * layers.size(), f12_total = stride * E * layers.size();
    printf("f12conv: %s: %zu layers x %d experts, %d blocks an expert: %llu -> %llu bytes an expert (%.4f), %.1f GB in all\n", ext,
           layers.size(), E, nt, (unsigned long long)raw_e, (unsigned long long)stride, (double)stride / raw_e, f12_total / 1e9);
    if (!f11 && (double)f12_total > 0.90 * raw_total) {
        printf("f12conv: the f12 form saves less than 10%%: not converted\n");
        return 4;
    }

    // resume: progress.tsv's complete lines are the layers done; the part files at their recorded ends (what is past them, cut back)
    if (mkdir(out.c_str(), 0775) && errno != EEXIST) die(2, "cannot make " + out);
    lock_dir(out);
    const std::string prog = out + "/progress.tsv", excp = out + "/exc.bin.part", idxp = out + "/index.bin.part",
                      stp = out + "/stats.tsv.part";
    size_t done = 0;
    uint64_t esc_total = 0, stats_bytes = 0, prog_bytes = 0;
    std::vector<std::pair<uint64_t, uint64_t>> esc_range;  // per layer done: its first escape and its count
    if (FILE *pf = fopen(prog.c_str(), "r")) {
        char line[512];
        while (fgets(line, sizeof line, pf)) {
            const size_t n = strlen(line);
            if (!n || line[n - 1] != '\n') break;  // a line cut short: not a record
            prog_bytes += n;
            int L;
            unsigned long long ef, ec, sb;
            if (sscanf(line, "layer %d %*s %llu %llu %llu", &L, &ef, &ec, &sb) != 4) continue;
            if (done >= layers.size() || layers[done].L != L || ef != esc_total) die(5, "progress.tsv does not fit these layers: " + std::string(line));
            esc_range.push_back({ef, ec});
            esc_total = ef + ec, stats_bytes = sb, done++;
        }
        fclose(pf);
    }
    for (size_t i = 0; i < done; i++) {
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.%s", layers[i].L, ext);
        if (file_size(out + "/" + fn) != stride * E) die(5, std::string(fn) + ": missing or of another size");
    }
    if (!exists(prog) && (exists(excp) || exists(idxp) || exists(stp))) die(5, "part files without progress.tsv: look before rerunning");
    if (exists(prog) && file_size(prog) > prog_bytes) {
        if (truncate(prog.c_str(), (off_t)prog_bytes)) die(5, "cannot cut back " + prog);
        printf("f12conv: progress.tsv: a last line cut short, cut off\n");
    }
    for (size_t i = done + 1; i < layers.size(); i++) {  // only the first layer not recorded can be a cut-short run's
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.%s", layers[i].L, ext);
        if (exists(out + "/" + fn) || exists(out + "/" + fn + ".part")) die(5, std::string(fn) + "(.part) of a later layer than a rerun redoes: look before rerunning");
    }
    {  // the part files: at least what progress.tsv records (past that: the unrecorded layer's, cut back); once every layer is
       // recorded, a final name in place of a part file of the recorded size is the cut-short run's rename
        const uint64_t want[3] = {esc_total * esz, done * (uint64_t)E * nt * sizeof(IndexEntry), stats_bytes};
        const char *nm[3] = {"exc.bin", "index.bin", "stats.tsv"};
        for (int i = 0; i < 3; i++) {
            const std::string part = out + "/" + nm[i] + ".part", fin = out + "/" + nm[i];
            if (!exists(part) && done == layers.size() && file_size(fin) == want[i]) continue;
            if (exists(fin)) die(5, fin + " exists before every layer is recorded: look before rerunning");
            const uint64_t have = exists(part) ? file_size(part) : 0;
            if (have < want[i]) die(5, part + " is shorter than progress.tsv records: look before rerunning");
            if (have > want[i] && truncate(part.c_str(), (off_t)want[i])) die(5, "cannot cut back " + part);
        }
    }
    if (done) printf("f12conv: resuming after layer %d (%zu of %zu done)\n", layers[done - 1].L, done, layers.size());

    {  // free space: what is left to write, and min_free_gb besides
        struct statvfs sv;
        if (statvfs(out.c_str(), &sv)) die(2, "statvfs " + out);
        const char *sm = getenv("F12CONV_STOP_MID");  // 5: one group is all this run writes
        const double left = sm && atoi(sm) == 5 ? (double)stride * std::min(group, E) : (double)stride * E * (layers.size() - done);
        const double free_b = (double)sv.f_bavail * sv.f_frsize, need = left + min_free_gb * 1e9;
        printf("f12conv: free %.1f GB, need %.1f GB (%.0f GB kept free)\n", free_b / 1e9, need / 1e9, min_free_gb);
        if (free_b < need) return 3;
    }

    // the source shards: one O_DIRECT descriptor each
    std::map<int, int> sfd;
    for (const Layer &ly : layers)
        for (const Src &s : ly.src)
            if (!sfd.count(s.shard)) {
                const int d = open_direct(f.paths[s.shard], O_RDONLY);
                if (d < 0) die(2, "cannot open " + f.paths[s.shard]);
                sfd[s.shard] = d;
            }

    FILE *fe = nullptr, *fi = nullptr, *fs = nullptr, *fp = nullptr;
    if (done < layers.size()) {
        fe = fopen(excp.c_str(), "ab"), fi = fopen(idxp.c_str(), "ab"), fs = fopen(stp.c_str(), "ab"), fp = fopen(prog.c_str(), "a");
        if (!fe || !fi || !fs || !fp) die(5, "cannot open the part files in " + out);
    }
    const char *stop_mid = getenv("F12CONV_STOP_MID");  // tests
    const int stop_at = stop_mid ? atoi(stop_mid) : 0;
    std::vector<Buf> sbuf(nt);
    Buf obuf;
    std::vector<std::vector<uint16_t>> tmp(g_threads);
    for (size_t li = done; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.%s", ly.L, ext);
        const std::string fin = out + "/" + fn, fpart = fin + ".part";
        if (exists(fpart) || exists(fin)) {
            if (li != done) die(5, std::string(fn) + "(.part) exists past progress.tsv: look before rerunning");
            printf("f12conv: layer %d: %s from a run cut short (not in progress.tsv): made again over it\n", ly.L, exists(fpart) ? (std::string(fn) + ".part").c_str() : fn);
        }
        const int wfd = open_direct(fpart, O_WRONLY | O_CREAT | O_TRUNC, 0664);
        if (wfd < 0) die(5, "cannot create " + fpart);
        const uint64_t esc_first = esc_total;
        std::vector<uint16_t> lesc;            // the layer's escapes
        std::vector<uint8_t> lesc8;            // --format f11: its exceptions (one byte each)
        auto lesc_n = [&] { return f11 ? (uint64_t)lesc8.size() : (uint64_t)lesc.size(); };
        std::vector<IndexEntry> lidx((size_t)E * nt);
        std::string lstats;
        uint64_t worst = 0;
        double t_read = 0, t_enc = 0, t_write = 0, t_sync = 0, t_back = 0, tq = secs();
        auto lap = [&](double &acc) { const double t = secs(); acc += t - tq, tq = t; };
        for (int e0 = 0; e0 < E; e0 += group) {
            const int ng = std::min(group, E - e0);
            std::vector<const uint8_t *> src(nt);
            for (int t = 0; t < nt; t++) src[t] = read_range(sfd[ly.src[t].shard], ly.src[t].off + (uint64_t)e0 * ly.src[t].raw, (uint64_t)ng * ly.src[t].raw, sbuf[t]);
            lap(t_read);
            obuf.get((size_t)ng * stride);
            std::vector<std::vector<uint16_t>> esc((size_t)ng * nt);
            std::vector<std::vector<uint8_t>> esc8(f11 ? (size_t)ng * nt : 0);
            auto esc_n = [&](size_t i) { return f11 ? esc8[i].size() : esc[i].size(); };
            std::atomic<bool> bad{false};
            par((size_t)ng * nt, [&](size_t i, int) {
                const int g = (int)(i / nt), t = (int)(i % nt);
                const Src &s = ly.src[t];
                const uint16_t *w = (const uint16_t *)(src[t] + (uint64_t)g * s.raw);
                uint8_t *b = obuf.p + (uint64_t)g * stride + s.at;
                if (f11) {
                    memset(b, 0, s.bytes);  // encode_k writes the dense part and the records; the padding too
                    if (!f11::encode_k(w, s.rows, s.k, b, esc8[i], 0)) bad = true;
                } else if (!f12::encode(w, s.rows, s.k, b, esc[i], 0)) {
                    bad = true;
                }
                lidx[(size_t)(e0 + g) * nt + t].crc_orig = f12::crc32c(0, w, s.raw);
            });
            if (bad) die(5, "layer " + std::to_string(ly.L) + ": a block does not encode");
            std::vector<uint64_t> first((size_t)ng * nt);
            for (size_t i = 0; i < first.size(); i++) {
                first[i] = esc_first + lesc_n();
                if (f11) lesc8.insert(lesc8.end(), esc8[i].begin(), esc8[i].end());
                else lesc.insert(lesc.end(), esc[i].begin(), esc[i].end());
            }
            if (esc_first + lesc_n() > 0xffffffffull) die(5, "more than 2^32 escapes");
            par((size_t)ng * nt, [&](size_t i, int) {
                const int g = (int)(i / nt), t = (int)(i % nt);
                const Src &s = ly.src[t];
                uint8_t *b = obuf.p + (uint64_t)g * stride + s.at;
                if (!(f11 ? f11::rebase_k(b, s.rows, s.k, first[i]) : f12::rebase(b, s.rows, s.k, first[i]))) bad = true;
                IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                x.crc_block = f12::crc32c(0, b, s.bytes), x.esc = (uint32_t)esc_n(i), x.first = (uint32_t)first[i];
            });
            if (bad) die(5, "escape list index overflow");
            lap(t_enc);
            write_all(wfd, obuf.p, (uint64_t)e0 * stride, (uint64_t)ng * stride, seq);
            lap(t_write);
            if (fdatasync(wfd)) die(5, "fdatasync " + fpart);
            lap(t_sync);
            if (stop_at == 1 && li == done) {
                printf("f12conv: stopped in layer %d after its first group (F12CONV_STOP_MID)\n", ly.L);
                return 7;
            }
            // read back from the drive, decode, compare with the official bytes still in memory
            {
                const int rfd = open_direct(fpart, O_RDONLY);
                if (rfd < 0) die(5, "cannot reopen " + fpart);
                const uint8_t *back = read_range(rfd, (uint64_t)e0 * stride, (uint64_t)ng * stride, obuf);
                close(rfd);
                std::atomic<int> differ{0};
                par((size_t)ng * nt, [&](size_t i, int wk) {
                    const int g = (int)(i / nt), t = (int)(i % nt);
                    const Src &s = ly.src[t];
                    const uint8_t *b = back + (uint64_t)g * stride + s.at;
                    const IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                    std::vector<uint16_t> &d = tmp[wk];
                    d.resize((size_t)s.rows * s.k);
                    const bool ok = f12::crc32c(0, b, s.bytes) == x.crc_block &&
                                    (f11 ? f11::records_ok_k(b, s.rows, s.k, x.first, x.esc) &&
                                               f11::decode_k(b, s.rows, s.k, lesc8.data(), esc_first, lesc8.size(), d.data())
                                         : f12::decode(b, s.rows, s.k, lesc.data(), esc_first, lesc.size(), d.data())) &&
                                    !memcmp(d.data(), src[t] + (uint64_t)g * s.raw, s.raw);
                    if (!ok && differ++ < 4) fprintf(stderr, "f12conv: layer %d expert %d block %d: read back differs\n", ly.L, e0 + g, t);
                });
                if (differ) die(5, "layer " + std::to_string(ly.L) + ": " + std::to_string(differ.load()) + " blocks read back differ");
            }
            lap(t_back);
            if (stop_at == 5 && li == done) {  // tests and the first contact: one group written, read back and checked
                printf("f12conv: stopped in layer %d after its first group was read back and checked: %d experts, %llu bytes, %llu "
                       "escapes; read %.2f s, encode %.2f s, write %.2f s, sync %.2f s, read back + check %.2f s (F12CONV_STOP_MID)\n",
                       ly.L, ng, (unsigned long long)ng * stride, (unsigned long long)lesc_n(), t_read, t_enc, t_write, t_sync, t_back);
                return 7;
            }
            for (int g = 0; g < ng; g++)
                for (int t = 0; t < nt; t++) {
                    const IndexEntry &x = lidx[(size_t)(e0 + g) * nt + t];
                    const Src &s = ly.src[t];
                    char line[160];
                    snprintf(line, sizeof line, "%d\t%d\t%d\t%d\t%d\t%u\t%.3e\t%.4f\n", ly.L, e0 + g, t, s.rows, s.k, x.esc,
                             x.esc / ((double)s.rows * s.k), (s.bytes + (double)esz * x.esc) / s.raw);
                    lstats += line;
                    worst = std::max<uint64_t>(worst, x.esc);
                }
        }
        close(wfd);
        // the layer is verified: its escapes, index entries and stats, then its name, then progress.tsv
        if ((f11 ? fwrite(lesc8.data(), 1, lesc8.size(), fe) != lesc8.size() : fwrite(lesc.data(), 2, lesc.size(), fe) != lesc.size()) ||
            fwrite(lidx.data(), sizeof(IndexEntry), lidx.size(), fi) != lidx.size() ||
            fwrite(lstats.data(), 1, lstats.size(), fs) != lstats.size() || fflush(fe) || fflush(fi) || fflush(fs) || fsync(fileno(fe)) ||
            fsync(fileno(fi)) || fsync(fileno(fs)))
            die(5, "cannot write the part files");
        if (stop_at == 2 && li == done) {
            printf("f12conv: stopped in layer %d before its rename (F12CONV_STOP_MID)\n", ly.L);
            return 7;
        }
        if (rename(fpart.c_str(), fin.c_str())) die(5, "cannot rename " + fpart);
        fsync_path(out);
        if (stop_at == 3 && li == done) {
            printf("f12conv: stopped in layer %d before its progress line (F12CONV_STOP_MID)\n", ly.L);
            return 7;
        }
        const uint64_t ln = lesc_n();
        esc_range.push_back({esc_first, ln});
        esc_total += ln, stats_bytes += lstats.size();
        fprintf(fp, "layer %d %s %llu %llu %llu\n", ly.L, fn, (unsigned long long)esc_first, (unsigned long long)ln,
                (unsigned long long)stats_bytes);
        fflush(fp), fsync(fileno(fp));
        printf("f12conv: layer %d: %llu escapes (%.2e of values, most in a block %llu), verified, %.0f s\n", ly.L, (unsigned long long)ln,
               ln / ((double)raw_e / 2 * E), (unsigned long long)worst, secs());
        printf("f12conv: layer %d: read %.2f s, encode %.2f s, write %.2f s (%s), sync %.2f s, read back + check %.2f s\n", ly.L, t_read, t_enc,
               t_write, seq ? "one thread in file order" : "--write par", t_sync, t_back);
        fflush(stdout);
        if (!f11 && 2.0 * esc_total > 0.01 * raw_total) {
            printf("f12conv: the escape list passes 1%% of the BF16 bytes: not converted\n");
            return 4;
        }
        if (const char *sa = getenv("F12CONV_STOP_AFTER"); sa && li + 1 - done >= (size_t)atoi(sa)) {  // tests: a run cut short
            printf("f12conv: stopped after %s layers (F12CONV_STOP_AFTER)\n", sa);
            return 6;
        }
    }
    for (FILE *x : {fe, fi, fs, fp})
        if (x) fclose(x);
    const double ratio = (f12_total + (double)esz * esc_total) / raw_total;
    printf("f12conv: %.1f GB + %.3f GB of escapes for %.1f GB: %.4f\n", f12_total / 1e9, 1e-9 * esz * esc_total, raw_total / 1e9, ratio);
    if (!f11 && (ratio > 0.90 || 2.0 * esc_total > 0.01 * raw_total)) {
        printf("f12conv: the gate (0.90, escapes 1%%) is not met: no manifest\n");
        return 4;
    }

    // the manifest: the checkpoint's identity, the layers' files and blocks
    std::vector<int> shards;
    for (const auto &kv : sfd) shards.push_back(kv.first);
    std::string man = std::string(f11 ? "stbl-f11 " : "stbl-f12 ") + std::to_string(version) + "\ntag " + tag + "\n" + identity(f, ckpt, model_type, shards);
    man += "experts " + std::to_string(E) + "\nexpert_bytes " + std::to_string(stride) + "\nblocks " + std::to_string(nt) + "\n";
    for (int t = 0; t < nt; t++) man += "pattern " + std::to_string(t) + " " + gpat[0][t] + "\n";
    for (size_t gi = 1; gi < gpat.size(); gi++)  // a later group: its patterns and its first layer number
        for (int t = 0; t < nt; t++) man += "pattern " + std::to_string(t) + " " + gpat[gi][t] + " from " + std::to_string(gfirst[gi]) + "\n";
    for (size_t li = 0; li < layers.size(); li++) {
        const Layer &ly = layers[li];
        char fn[32];
        snprintf(fn, sizeof fn, "L%02d.%s", ly.L, ext);
        man += "layer " + std::to_string(ly.L) + " " + fn + " " + std::to_string(esc_range[li].first) + " " +
               std::to_string(esc_range[li].second) + "\n";
        for (int t = 0; t < nt; t++) {
            const Src &s = ly.src[t];
            man += "src " + std::to_string(ly.L) + " " + std::to_string(t) + " " + s.tensor + " " + base_name(f.paths[s.shard]) + " " +
                   std::to_string(s.off) + " " + std::to_string(s.rows) + " " + std::to_string(s.k) + " " + std::to_string(s.at) + " " +
                   std::to_string(s.bytes) + "\n";
        }
    }
    char tot[160];
    snprintf(tot, sizeof tot, "total %llu %llu %llu %.6f\nend\n", (unsigned long long)raw_total, (unsigned long long)f12_total,
             (unsigned long long)esc_total, ratio);
    man += tot;
    for (const char *nm : {"exc.bin", "index.bin", "stats.tsv"}) {
        const std::string from = out + "/" + nm + ".part", to = out + "/" + nm;
        if (!exists(from) && exists(to)) continue;  // renamed by a run cut short here (its size checked above)
        if (exists(to) || rename(from.c_str(), to.c_str())) die(5, std::string("cannot rename ") + nm + ".part");
        if (stop_at == 4) {
            printf("f12conv: stopped after renaming %s.part (F12CONV_STOP_MID)\n", nm);
            return 7;
        }
    }
    write_final(out, mname, man);
    printf("f12conv: done in %.0f s: %s/%s\n", secs(), out.c_str(), mname.c_str());
    return 0;
}
