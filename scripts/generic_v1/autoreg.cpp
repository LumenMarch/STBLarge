// V1 (autoreg.sh): the recipe table of a tree with the fake model directory models/zz_fake/ added. OUT holds ckpt-<name>/
// config.json for zz_fake, an unknown type, architectures[0] only, and deepseek_v41.
#include "model.cu"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const std::string out = argv[1], types = argv[2];  // the tree's model directories (autoreg.sh), zz_fake among them
    int bad = 0;
    auto check = [&](const char *what, bool ok, const std::string &detail = "") {
        printf("autoreg: %s %s%s\n", what, ok ? "ok" : "FAILS", detail.empty() ? "" : (": " + detail).c_str());
        bad += !ok;
    };
    std::string names;
    for (const RecipeEntry &r : kRecipes) names += std::string(names.empty() ? "" : ",") + r.model_type;
    check(("recipe table " + types).c_str(), names == types, names);
    auto made = [&](const std::string &dir) {
        try {
            return std::string(make_recipe(dir)->name());
        } catch (const std::exception &e) {
            return std::string(e.what());
        }
    };
    check("make_recipe by model_type", made(out + "/ckpt-zz_fake") == "zz_fake: recipe made");
    check("make_recipe by architectures[0]", made(out + "/ckpt-arch") == "zz_fake: recipe made");
    check("make_recipe deepseek_v41", made(out + "/ckpt-ds") == "deepseek_v41");
    const std::string none = made(out + "/ckpt-nobody");
    check("unknown type lists both", none.find("supported: deepseek_v41 (DeepseekV41ForCausalLM), ") != std::string::npos &&
                                         none.find("zz_fake (ZzFakeForCausalLM)") != std::string::npos, none);
    char err[512] = {};
    stbl_model *m = stbl_open((out + "/ckpt-zz_fake").c_str(), 64, 0, err, sizeof err);
    check("stbl_open reaches the zz_fake recipe", !m && std::string(err) == "zz_fake: recipe made", err);
    return bad ? 1 : 0;
}
