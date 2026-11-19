// V1 (generic-engine migration, S8): the DSpark draft head's shape read from config.json (ds_draft_cfg) equals the constants
// the engine had before (models/deepseek_v41/dspark.cu at b341e58: kDsBlock 5, kDsNoise 128799, kDsTargets {37, 38, 39},
// kDsExperts 128, kDsTopk 3, three blocks mtp.0..2, markov rank R 256). New tree only.
//   draft_cfg META   (META: config.json's text_config as ckpt_meta.py's records, "key value ..." per line; run_v1.sh
//                     writes it from fixtures/deepseek_v41_config.json or $V1_CKPT/config.json)
#include "model.cu"

#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    CkptMeta g;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {  // as CkptMeta::open parses ckpt_meta.py's text
        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key)) continue;
        std::vector<std::string> &v = g.kv[key];
        for (std::string x; ls >> x;) v.push_back(x);
    }
    const DsDraftCfg d = ds_draft_cfg(g);
    const std::vector<int> targets = {37, 38, 39};
    struct {
        const char *name;
        long got, want;
    } rows[] = {{"block", d.block, 5},     {"noise", d.noise, 128799}, {"experts", d.experts, 128},
                {"topk", d.topk, 3},       {"blocks", d.blocks, 3},    {"rank", d.rank, 256},
                {"targets", d.targets == targets, 1}};
    int bad = 0;
    for (auto &r : rows) {
        printf("draft_cfg %s %ld (before S8: %ld)%s\n", r.name, r.got, r.want, r.got == r.want ? "" : "  DIFFERS");
        bad += r.got != r.want;
    }
    return bad ? 1 : 0;
}
