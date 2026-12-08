// f12resconv: the converter of STBL_F12_RES (core/wv12_format.h). Reads a checkpoint's resident BF16 matrices named by the
// patterns (Hy4-flash: every layer's linear_gate, q_b_proj and o_proj) and writes their wv12 blocks into res.bin of a directory
// beside the checkpoint (`<checkpoint>.f12res`, what STBL_F12_RES=1 reads and a load without the switch uses; the checkpoint is only read), then res.manifest (written last: the
// checkpoint's identity as conv::identity writes it, and per matrix its tensor, shard, offset, shape, block offset, block bytes
// escapes and CRC32C). res.bin is written as res.bin.part (all-zero 4 KiB pages left as holes), every block read back from the drive (O_DIRECT where the file system has
// it), decoded and compared byte for byte with the official bytes, and only then renamed. res.manifest is the only record of a
// finished run: without it, a res.bin.part or res.bin in OUT is what a run of this converter cut short left, and the rerun makes
// res.bin anew over it (the part file truncated first, so no page of the old one stays where the new one leaves a hole; the
// rename replaces a res.bin). The bytes are those of one run that never stopped.
//   build: make f12resconv (stbl/Makefile)
//   f12resconv [--format f12|f11] [--min-free-gb G] [--tag TEXT] [--model-type T] [--skip-shape ROWSxK ...] [--not-bf16 stop|pass] CKPT OUT PATTERN...
// --format f11: the F11 blocks (core/f11_format.h: 11 bits a value, any rows % 4 and k % 32; STBL_F11_RES reads `<checkpoint>.f11res`),
// res.manifest headed "stbl-f11res 1"; the rest as for f12 (the default, wv12).
// PATTERN: a 2-D BF16 tensor name with {L} for the layer number; every L from 0 up whose tensor exists. A PATTERN without {L} is
// that one tensor (Hy4-flash's draft head: model.dfly_layers.mtp_fusion.eh_proj.weight, its hidden_correction's three).
// --not-bf16 (default stop): a matching tensor that is not 2-D BF16 stops the run; pass: it is passed over and counted (GLM-5.3:
// its MLA layers' FP8 o_proj share the name of the KDA layers' BF16 one), the scope line saying so. The load never sees those.
// --skip-shape (repeatable): matrices of that shape stay BF16 (a shape on which the wv12 kernel is not faster enough; the
// measurement decides it, not this program). The manifest names each of them on a skip line (tensor, shard, offset, shape) and
// the options on its scope line, so the load takes exactly these as BF16 and refuses a matrix that is on neither kind of line.
// Exit: 0 done (or already done), 2 usage / input, 3 not enough free space, 5 a check failed, 7 stopped by F12RESCONV_STOP_MID=S
// (tests: S 1 after the first matrix is written, 2 after the rename), 8 another run is converting into OUT.
#include <chrono>
#include <set>

#include "convert_common.h"
#include "core/f11_format.h"
#include "core/wv12_format.h"

using namespace conv;

namespace {

// n bytes at p (4 KiB aligned) to fd at off, skipping the all-zero 4 KiB pages (left as holes; the file is extended to its size
// at the end): a stand-in checkpoint's zero matrices then take no space, real weights have no such pages.
bool write_sparse(int fd, const uint8_t *p, uint64_t off, uint64_t n) {
    static const uint8_t zero[4096] = {};
    for (uint64_t i = 0; i < n;) {
        if (!memcmp(p + i, zero, 4096)) {
            i += 4096;
            continue;
        }
        uint64_t j = i + 4096;
        while (j < n && memcmp(p + j, zero, 4096)) j += 4096;
        if (!write_at(fd, p + i, off + i, j - i)) return false;
        i = j;
    }
    return true;
}

struct Mat {
    std::string tensor;
    int shard = 0, rows = 0, k = 0;
    uint64_t off = 0, raw = 0, at = 0, bytes = 0, esc = 0;
    uint32_t crc = 0;  // CRC32C of the block
};

}  // namespace

int main(int argc, char **argv) {
    g_prog = "f12resconv";
    double min_free_gb = 100;
    std::string tag = "unknown", model_type = "unknown", scope;
    std::set<std::pair<int, int>> skip_shape;
    bool pass_other = false, f11 = false;
    int passed = 0;
    int a = 1;
    for (; a < argc && !strncmp(argv[a], "--", 2); a += 2) {
        if (a + 1 >= argc) die(2, "usage");
        const std::string k = argv[a], v = argv[a + 1];
        if (k == "--format" && (v == "f12" || v == "f11")) f11 = v == "f11";
        else if (k == "--min-free-gb") min_free_gb = atof(v.c_str());
        else if (k == "--tag") tag = v;
        else if (k == "--model-type") model_type = v;
        else if (k == "--skip-shape") {
            int r = 0, c = 0;
            if (sscanf(v.c_str(), "%dx%d", &r, &c) != 2 || r <= 0 || c <= 0) die(2, "--skip-shape takes ROWSxK: " + v);
            skip_shape.insert({r, c}), scope += " skip-shape " + std::to_string(r) + "x" + std::to_string(c);
        }
        else if (k == "--not-bf16" && (v == "stop" || v == "pass")) pass_other = v == "pass";
        else die(2, "unknown option " + k);
    }
    if (pass_other) scope += " not-bf16 pass";
    if (argc - a < 3) die(2, "usage: f12resconv [--min-free-gb G] [--tag TEXT] [--model-type T] [--skip-shape ROWSxK ...] [--not-bf16 stop|pass] CKPT OUT PATTERN...");
    const std::string ckpt = argv[a], out = argv[a + 1];
    std::vector<std::string> pats(argv + a + 2, argv + argc);
    const auto t_start = std::chrono::steady_clock::now();
    auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    if (exists(out + "/res.manifest")) {
        printf("f12resconv: %s/res.manifest exists: already converted\n", out.c_str());
        return 0;
    }
    StDir f;
    std::string err;
    if (!f.open(ckpt, err)) die(2, err);
    std::vector<Mat> mats, skips;
    for (const std::string &p : pats) {
        const bool one = p.find("{L}") == std::string::npos;  // no {L}: that one tensor, which must exist
        if (one && !f.tensor(p)) die(2, "no tensor " + p);
        for (int L = 0; L < (one ? 1 : 4096); L++) {
            std::string name = p;
            if (!one) name.replace(name.find("{L}"), 3, std::to_string(L));
            const StTensor *t = f.tensor(name);
            if (!t) continue;
            if (t->type != DT_BF16 || t->dims.size() != 2) {
                if (!pass_other) die(2, name + ": not a 2-D BF16 tensor (wv12 encodes BF16 only)");
                passed++;
                continue;
            }
            Mat m;
            m.tensor = name, m.shard = t->shard, m.off = t->offset, m.rows = (int)t->dims[1], m.k = (int)t->dims[0], m.raw = t->nbytes;
            if (skip_shape.count({m.rows, m.k})) {
                skips.push_back(m);
                continue;
            }
            if (f11 ? !f11::shape_ok(m.rows, m.k) : !wv12::shape_ok(m.rows, m.k))
                die(2, name + (f11 ? ": a shape F11 does not cover (rows % 4, k % 32)" : ": a shape the wv12 kernel does not cover (rows % 4, k % 512)"));
            mats.push_back(m);
        }
    }
    if (mats.empty()) die(2, "no tensor matches the patterns (or every one is of a skipped shape)");
    uint64_t raw_total = 0;
    for (const Mat &m : mats) raw_total += m.raw;
    if (mkdir(out.c_str(), 0775) && errno != EEXIST) die(2, "cannot make " + out);
    lock_dir(out);
    const std::string fin = out + "/res.bin", fpart = fin + ".part";
    if (exists(fpart) || exists(fin))
        printf("f12resconv: %s without res.manifest: left by a run cut short; made again over it\n", exists(fpart) ? "res.bin.part" : "res.bin");
    const char *stop_mid = getenv("F12RESCONV_STOP_MID");  // tests
    const int stop_at = stop_mid ? atoi(stop_mid) : 0;
    {
        struct statvfs sv;
        if (statvfs(out.c_str(), &sv)) die(2, "statvfs " + out);
        const double free_b = (double)sv.f_bavail * sv.f_frsize, need = 0.8 * raw_total + min_free_gb * 1e9;
        printf("f12resconv: %zu matrices, %.2f GB BF16; free %.1f GB, need %.1f GB (%.0f GB kept free)\n", mats.size(), raw_total / 1e9,
               free_b / 1e9, need / 1e9, min_free_gb);
        if (free_b < need) return 3;
    }
    std::map<int, int> sfd;
    for (const Mat &m : mats)
        if (!sfd.count(m.shard)) {
            const int d = open_direct(f.paths[m.shard], O_RDONLY);
            if (d < 0) die(2, "cannot open " + f.paths[m.shard]);
            sfd[m.shard] = d;
        }
    const int wfd = open_direct(fpart, O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (wfd < 0) die(5, "cannot create " + fpart);
    Buf sbuf, bbuf, rbuf;
    uint64_t at = 0, esc_total = 0;
    std::vector<uint16_t> dec;
    for (size_t i = 0; i < mats.size(); i++) {
        Mat &m = mats[i];
        const uint16_t *w = (const uint16_t *)read_range(sfd[m.shard], m.off, m.raw, sbuf);
        std::vector<uint8_t> blk;
        if (!(f11 ? f11::encode_block(w, m.rows, m.k, blk, m.esc) : wv12::encode_block(w, m.rows, m.k, blk, m.esc)))
            die(5, m.tensor + ": a lane of a row has more than 255 escapes");
        m.at = at, m.bytes = blk.size(), m.crc = stblcrc::crc32c(0, blk.data(), blk.size());
        bbuf.get(blk.size());
        memcpy(bbuf.p, blk.data(), blk.size());
        if (!write_sparse(wfd, bbuf.p, at, blk.size()) || ftruncate(wfd, (off_t)(at + blk.size())))
            die(5, std::string("a write failed: ") + strerror(errno));
        if (fdatasync(wfd)) die(5, "fdatasync " + fpart);
        {  // read back from the drive, decode, compare with the official bytes
            const int rfd = open_direct(fpart, O_RDONLY);
            if (rfd < 0) die(5, "cannot reopen " + fpart);
            const uint8_t *back = read_range(rfd, at, blk.size(), rbuf);
            close(rfd);
            dec.resize((size_t)m.rows * m.k);
            if (memcmp(back, blk.data(), blk.size()) ||
                !(f11 ? f11::decode_block(back, m.rows, m.k, m.esc, dec.data()) : wv12::decode_block(back, m.rows, m.k, m.esc, dec.data())) ||
                memcmp(dec.data(), w, m.raw))
                die(5, m.tensor + ": read back differs from the official bytes");
        }
        at += m.bytes, esc_total += m.esc;
        printf("f12resconv: %s %d x %d: %llu escapes (%.2e), %.4f of BF16, verified, %.0f s\n", m.tensor.c_str(), m.rows, m.k,
               (unsigned long long)m.esc, m.esc / ((double)m.rows * m.k), (double)m.bytes / m.raw, secs());
        fflush(stdout);
        if (stop_at == 1) {
            printf("f12resconv: stopped after the first matrix (F12RESCONV_STOP_MID)\n");
            return 7;
        }
    }
    close(wfd);
    if (rename(fpart.c_str(), fin.c_str())) die(5, "cannot rename " + fpart);
    fsync_path(out);
    if (stop_at == 2) {
        printf("f12resconv: stopped after the rename (F12RESCONV_STOP_MID)\n");
        return 7;
    }
    std::vector<int> shards;
    for (const auto &kv : sfd) shards.push_back(kv.first);
    for (const Mat &m : skips)
        if (std::find(shards.begin(), shards.end(), m.shard) == shards.end()) shards.push_back(m.shard);
    std::sort(shards.begin(), shards.end());
    std::string man = (f11 ? "stbl-f11res " + std::to_string(f11::kVersion) : "stbl-f12res " + std::to_string(wv12::kVersion)) + "\ntag " + tag + "\n" + identity(f, ckpt, model_type, shards) +
                      "scope" + (scope.empty() ? std::string(" all") : scope) + "\n";
    for (const Mat &m : skips)
        man += "skip " + m.tensor + " " + base_name(f.paths[m.shard]) + " " + std::to_string(m.off) + " " + std::to_string(m.rows) + " " +
               std::to_string(m.k) + "\n";
    for (const Mat &m : mats)
        man += "mat " + m.tensor + " " + base_name(f.paths[m.shard]) + " " + std::to_string(m.off) + " " + std::to_string(m.rows) + " " +
               std::to_string(m.k) + " " + std::to_string(m.at) + " " + std::to_string(m.bytes) + " " + std::to_string(m.esc) + " " + hex8(m.crc) + "\n";
    char tot[160];
    snprintf(tot, sizeof tot, "total %zu %llu %llu %llu %.6f\nend\n", mats.size(), (unsigned long long)raw_total, (unsigned long long)at,
             (unsigned long long)esc_total, (double)at / raw_total);
    man += tot;
    write_final(out, "res.manifest", man);
    const std::string passed_note = pass_other ? ", " + std::to_string(passed) + " not BF16 passed over" : "";  // pass only: else the line as before
    printf("f12resconv: %zu matrices (%zu of skipped shapes left BF16%s), %.2f GB -> %.2f GB (%.4f), %llu escapes; done in %.0f s: %s/res.manifest\n",
           mats.size(), skips.size(), passed_note.c_str(), raw_total / 1e9,
           at / 1e9, (double)at / raw_total, (unsigned long long)esc_total, secs(), out.c_str());
    return 0;
}
