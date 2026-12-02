// Hy4-flash, no GPU: every routed expert's two segments as the recipe's hy_expert_srcs builds them (models/hy_v4_flash/load.cu)
// from the checkpoint's shard headers. Compiles stbl/model.cu host-only (scripts/hostcheck stubs; no CUDA call is made), fills
// the shard directory's tensor table from TENSORS (tensors.py's dump of the real headers: name dtype shard offset bytes dims,
// innermost first) and prints per MoE layer and expert: layer expert shard offset bytes (gate_up) shard offset bytes (down),
// slot bytes, the down matrix's slot offset. check.py compares every line with the headers JSON.
//   segments TENSORS
#include "model.cu"

#include <fstream>
#include <sstream>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    StDir f;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string name, dtype;
        StTensor t;
        ls >> name >> dtype >> t.shard >> t.offset >> t.nbytes;
        for (uint64_t d; ls >> d;) t.dims.push_back(d);
        t.type = dtype == "BF16" ? DT_BF16 : dtype == "F32" ? DT_F32 : ~0u;
        f.tensors[name] = t;
    }
    int layers = 0, moe = 0;
    for (; f.tensor("model.layers." + std::to_string(layers) + ".input_layernorm.weight"); layers++) {
    }
    for (int il = 0; il < layers; il++) {
        const std::string pre = "model.layers." + std::to_string(il) + ".mlp.experts.";
        const StTensor *gu = f.tensor(pre + "gate_up_proj");
        if (!gu) continue;
        const int experts = (int)gu->dims[2], xw = (int)gu->dims[0], inter = (int)gu->dims[1] / 2;
        Layer l;
        hy_expert_srcs(f, l, pre, experts, inter, xw);
        check_layout(l.xs, "layer " + std::to_string(il));
        moe++;
        for (int e = 0; e < experts; e++)
            printf("%d %d %d %llu %llu %d %llu %llu %llu %llu\n", il, e, l.xs.src[0][e].shard, (unsigned long long)l.xs.src[0][e].w,
                   (unsigned long long)l.xs.seg[0].bytes, l.xs.src[1][e].shard, (unsigned long long)l.xs.src[1][e].w,
                   (unsigned long long)l.xs.seg[1].bytes, (unsigned long long)l.xs.slot, (unsigned long long)l.xs.mat_at[1]);
    }
    fprintf(stderr, "segments: %d layers, %d with routed experts\n", layers, moe);
    return 0;
}
