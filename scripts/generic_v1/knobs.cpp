// V1 (generic-engine migration, S9): the derived switches (core/knobs.cu) and the calibration file (core/calib.cu), new tree
// only. DeepSeek-V4.1-Flash's shape from config.json at the reference D (10.72 GB/s) must give the engine's defaults before
// S9 (STBL_SPEC_TOPK 6, STBL_HEAT_SOFT K 12, STBL_PREFETCH_VERIFY 12, STBL_PREFETCH 5, STBL_SPEC_CAP 32, STBL_EVICT_TAIL 1024,
// STBL_EVICT_LONG tail 4096); a switch set in the environment wins; STBL_DISK_GBPS=10.72 gives STBL_SPEC_WAIT's read
// estimate the divisor 12.3e6 bit for bit; calib.json keeps the other machines' entries when one is written.
//   knobs META DIR   (META: config.json's records as for draft_cfg; DIR: a scratch directory for calib.json)
#include "model.cu"

#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    CkptMeta g;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key)) continue;
        std::vector<std::string> &v = g.kv[key];
        for (std::string x; ls >> x;) v.push_back(x);
    }
    int bad = 0;
    auto check = [&](const char *what, double got, double want) {
        printf("knobs %s %g (want %g)%s\n", what, got, want, got == want ? "" : "  DIFFERS");
        bad += got != want;
    };
    // an expert's slot from the config: three matrices of FP4 codes (inter x dim / 2 bytes) and E8M0 scales (1 per 32)
    const double inter = g.u32("moe_intermediate_size"), dim = g.u32("hidden_size");
    const double E = 3 * (inter * dim / 2 + inter * dim / 32);
    check("expert bytes", E, 18800640);
    KnobIn k{(int)g.u32("num_hidden_layers"), (int)g.u32("n_routed_experts"), (int)g.u32("num_experts_per_tok"), E, 10.72e9};
    const Knobs o = derive_knobs(k);
    check("SPEC_TOPK", o.spec_topk, 6);
    check("HEAT_SOFT K", o.heat_soft_k, 12);
    check("PREFETCH_VERIFY", o.pf_verify, 12);
    check("PREFETCH", o.prefetch, 5);
    check("SPEC_CAP", o.spec_cap, 32);
    check("EVICT_TAIL", o.evict_tail, 1024);
    check("EVICT_LONG tail", o.evict_long_tail, 4096);
    for (double d : {9.7e9, 11.7e9}) {  // design 4.2: PREFETCH stays 5 for D in 9.7 .. 11.7 GB/s
        k.disk_bps = d;
        check(d < 10e9 ? "PREFETCH at 9.7 GB/s" : "PREFETCH at 11.7 GB/s", derive_knobs(k).prefetch, 5);
        printf("knobs (info) SPEC_CAP at %.1f GB/s: %d\n", d / 1e9, derive_knobs(k).spec_cap);
    }
    // the environment wins (load reads these switches through knob_env)
    setenv("STBL_PREFETCH", "3", 1);
    check("STBL_PREFETCH=3", knob_env("STBL_PREFETCH", o.prefetch), 3);
    setenv("STBL_PREFETCH", "", 1);
    check("STBL_PREFETCH empty", knob_env("STBL_PREFETCH", o.prefetch), 5);
    unsetenv("STBL_PREFETCH");
    check("STBL_PREFETCH unset", knob_env("STBL_PREFETCH", o.prefetch), 5);
    // STBL_DISK_GBPS=10.72: the read estimate's divisor is the literal it replaced
    Calib cal;
    cal.disk_gbps = atof("10.72");
    check("disk_bpms(10.72) == 12.3e6", cal.disk_bpms() == 12.3e6, 1);
    check("reference disk_bpms == 12.3e6", Calib().disk_bpms() == 12.3e6, 1);
    // calib.json: two machines, the first rewritten, the second kept
    const std::string path = std::string(argv[2]) + "/sub/calib.json";
    unlink(path.c_str());
    Calib a, b, r;
    a.disk_gbps = 11.875, a.t0_ms = 0.3125, a.b_dev_gbps = 238.5, a.b_host_gbps = 231.5, a.wake_us = 144.5;
    b.disk_gbps = 6.5, b.t0_ms = 0.25, b.b_dev_gbps = 100.5, b.b_host_gbps = 0, b.wake_us = 60.5;
    check("calib write a", calib_write(path, "spark | 259:1 Samsung | NVIDIA GB10", a), 1);
    check("calib write b", calib_write(path, "other | 8:0 | GPU", b), 1);
    a.disk_gbps = 12.25;
    check("calib rewrite a", calib_write(path, "spark | 259:1 Samsung | NVIDIA GB10", a), 1);
    check("calib read a", calib_read(path, "spark | 259:1 Samsung | NVIDIA GB10", r), 1);
    check("calib a disk", r.disk_gbps, 12.25);
    check("calib a wake", r.wake_us, 144.5);
    check("calib read b", calib_read(path, "other | 8:0 | GPU", r), 1);
    check("calib b t0", r.t0_ms, 0.25);
    check("calib read missing", calib_read(path, "none", r), 0);
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check("calib.json entries", (double)std::count(text.begin(), text.end(), '\n'), 4);  // {, two entries, }
    return bad ? 1 : 0;
}
