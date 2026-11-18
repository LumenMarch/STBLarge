// The recipe registry (S3 of the generic-engine migration; design 4.1): config.json's model_type, or without one its
// architectures[0], names the model's recipe. A static table: a new model adds its line and its factory. Not a compile
// unit: stbl/model.cu includes it inside the anonymous namespace, before core/engine_load.cu.

std::unique_ptr<Recipe> deepseek_v41_recipe();  // models/deepseek_v41/recipe.cu

struct RecipeEntry {
    const char *model_type, *architecture;
    std::unique_ptr<Recipe> (*make)();
};

const RecipeEntry kRecipes[] = {
    {"deepseek_v41", "DeepseekV41ForCausalLM", deepseek_v41_recipe},
};

std::unique_ptr<Recipe> make_recipe(const std::string &dir) {
    std::string type, err;
    std::vector<std::string> arch;
    if (!ckpt_arch(dir, type, arch, err)) throw std::runtime_error(err);
    for (const RecipeEntry &r : kRecipes)
        if (type.empty() ? !arch.empty() && arch[0] == r.architecture : type == r.model_type) return r.make();
    std::string known;
    for (const RecipeEntry &r : kRecipes) known += std::string(known.empty() ? "" : ", ") + r.model_type + " (" + r.architecture + ")";
    throw std::runtime_error(dir + "/config.json: model_type '" + type + "'" + (arch.empty() ? "" : ", architectures[0] '" + arch[0] + "'") +
                             " has no recipe; supported: " + known);
}
