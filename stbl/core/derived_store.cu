// What the derived expert stores share (STBL_F12: core/f12_store.cu, the experts packed in the slot; STBL_ENT: core/ent_store.cu,
// the experts decoded as they land). A derived store is a directory its converter wrote beside the checkpoint (`stblarge
// <x>-convert`); the checkpoint is only read. Its manifest, written last, names the checkpoint (model_type, config.json's
// CRC32C, each source shard's name, size, header CRC32C and, where it is known, content sha256: stbl/convert_common.h's
// conv::identity, core/content_id.h) and the experts' sources. The load checks all of it and refuses anything else (no quiet
// fall back to the checkpoint's form); one derived store a load. Each store's cover check (derived_cover) also reads one part of
// the checkpoint per layer file (per shard for the residual stores) against what its converter noted, so a checkpoint whose
// contents changed under the same names, sizes and headers is refused where no sha256 can tell.
// Not a compile unit: stbl/model.cu includes it at its end inside the anonymous namespace, before the stores.

namespace dvs {

const char *const kSwitches[] = {"STBL_F12", "STBL_ENT"};

std::runtime_error bad(const char *sw, const std::string &dir, const std::string &why) {
    return std::runtime_error(std::string(sw) + ": " + dir + ": " + why);
}

std::string base_name(const std::string &p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

bool slurp(const std::string &path, std::vector<uint8_t> &out) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    uint8_t buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}

std::string hex8(uint32_t v) {
    char s[16];
    snprintf(s, sizeof s, "%08x", v);
    return s;
}

bool on(const char *sw) {
    const char *v = getenv(sw);
    return v && v[0] && strcmp(v, "0");
}

// A manifest whose shards' sha256s were not in it, the load's checks then passed: written back at the end of a load that
// succeeded (derived_writeback), into the manifest, else (a directory not writable) a side file in the state directory.
struct Pending {
    std::string manifest, text;
    std::map<std::string, std::string> shas;
};
std::vector<Pending> &pending() {
    static std::vector<Pending> p;
    return p;
}

// What to do when a copy no longer fits its checkpoint: make it again.
std::string again(const std::string &dir, const std::string &ckpt) {
    return "the checkpoint changed since the copy was made; move " + dir + " aside and run stblarge convert " + ckpt + ", which makes it again";
}

}  // namespace dvs

// The pending write-backs (dvs::pending): written when ok (the load succeeded), else dropped; a write that fails is said in a
// line and tried again at the next load.
void derived_writeback(bool ok) {
    std::vector<dvs::Pending> todo;
    todo.swap(dvs::pending());
    if (!ok) return;
    for (const dvs::Pending &p : todo) {
        if (stblid::write_through(p.manifest, stblid::with_shas(p.text, p.shas))) {
            fprintf(stderr, "stbl: %s: the sha256 of %zu source shard(s) added (checked against the copy first)\n", p.manifest.c_str(), p.shas.size());
        } else if (stblid::write_side(state_dir(), p.manifest, p.shas)) {
            fprintf(stderr, "stbl: %s cannot be written: the sha256 of %zu source shard(s) kept in %s instead\n", p.manifest.c_str(), p.shas.size(),
                    stblid::side_path(state_dir(), p.manifest).c_str());
        } else {
            fprintf(stderr, "stbl: %s: the sha256 of its source shards could not be kept (neither there nor in %s): tried again next load\n",
                    p.manifest.c_str(), state_dir().c_str());
        }
    }
}

// The load's cover check: one(i, rng) for each i < n, each reading one block of the checkpoint the copy was made from (part i:
// a layer file, a shard) and comparing it with what the copy's converter noted; it throws when they differ.
template <class One>
void derived_cover(int n, One &&one) {
    std::mt19937_64 rng(std::random_device{}());
    for (int i = 0; i < n; i++) one(i, rng);
}

// The directory the switch sw names (unset, empty or 0: off, ""; 1: the checkpoint's path + ext; else that directory). Two
// derived stores' switches set: an error, whichever store asks first.
std::string derived_dir(const char *sw, const char *ext, const std::string &ckpt) {
    if (!dvs::on(sw)) return "";
    for (const char *o : dvs::kSwitches)
        if (strcmp(o, sw) && dvs::on(o)) throw std::runtime_error(std::string(sw) + " and " + o + " are both set: one derived expert store a load");
    const char *v = getenv(sw);
    return strcmp(v, "1") ? std::string(v) : ckpt + ext;
}

// The manifest dir/file checked against this checkpoint: its first line "<magic> <version>", "tag" (into *tag), "model_type"
// the recipe's, "config_crc32c" this checkpoint's config.json's, each "shard NAME SIZE HDRCRC [SHA256]" a shard of this
// checkpoint of that size and header, and of that content where both sha256s are known (the manifest's, else the side file's;
// this shard's: core/content_id.h), and "end" last. Returns the other lines in their order (the store's own); anything else
// throws. A manifest without the sha256s that this checkpoint's shards have gets them once the load has passed (dvs::pending).
std::vector<std::string> derived_identity(const stbl_model *m, const std::string &ckpt, const std::string &dir, const char *sw,
                                          const char *file, const char *magic, unsigned version, std::string *tag) {
    using namespace dvs;
    const StDir &f = m->f;
    std::vector<uint8_t> raw;
    if (!slurp(dir + "/" + file, raw))
        throw bad(sw, dir, std::string("no ") + file + " (the converter writes it last: `stblarge <x>-convert` on the checkpoint, or a finished run)");
    std::istringstream in(std::string(raw.begin(), raw.end()));
    std::vector<std::string> rest;
    std::map<std::string, std::pair<uint64_t, std::string>> shards;  // name -> size, header CRC32C
    std::map<std::string, std::string> shas;                         // name -> content sha256 (the manifest's)
    bool head = false, end = false;
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key.empty()) continue;
        if (end) throw bad(sw, dir, std::string(file) + " has lines after its end line: " + line);
        if (!head) {
            int ver = 0;
            if (key != magic || !(ls >> ver) || ver != (int)version)
                throw bad(sw, dir, std::string(file) + " is not format " + std::to_string(version) + " (first line: " + line + ")");
            head = true;
        } else if (key == "tag") {
            ls >> *tag;
        } else if (key == "model_type") {
            std::string t;
            ls >> t;
            if (t != m->recipe->name()) throw bad(sw, dir, "made for model_type " + t + ", the checkpoint is " + m->recipe->name());
        } else if (key == "config_crc32c") {
            std::string want;
            ls >> want;
            std::vector<uint8_t> cfg;
            if (!slurp(ckpt + "/config.json", cfg)) throw bad(sw, dir, "cannot read " + ckpt + "/config.json");
            const std::string got = hex8(stblcrc::crc32c(0, cfg.data(), cfg.size()));
            if (want != got) throw bad(sw, dir, "made from another config.json (CRC32C " + want + ", this checkpoint's " + got + ")");
        } else if (key == "shard") {
            std::string name, crc, sha;
            uint64_t size = 0;
            ls >> name >> size >> crc >> sha;
            if (!shards.emplace(name, std::make_pair(size, crc)).second) throw bad(sw, dir, "shard " + name + " twice in " + file);
            if (stblid::is_sha256(sha)) shas[name] = sha;
        } else if (key == "end") {
            end = true;
        } else {
            rest.push_back(line);
        }
    }
    if (!head || !end) throw bad(sw, dir, std::string(file) + " incomplete");
    if (shards.empty()) throw bad(sw, dir, std::string(file) + " names no source shard (nothing ties it to this checkpoint)");
    // the shards the experts come from: the same files (name, size, header)
    std::map<std::string, int> sidx;
    for (size_t i = 0; i < f.paths.size(); i++) sidx[base_name(f.paths[i])] = (int)i;
    for (const auto &kv : shards) {
        auto it = sidx.find(kv.first);
        if (it == sidx.end()) throw bad(sw, dir, "the checkpoint has no shard " + kv.first);
        const int i = it->second;
        uint64_t hlen;
        memcpy(&hlen, f.map[i], 8);
        const std::string crc = hex8(stblcrc::crc32c(0, f.map[i], 8 + hlen));
        if (f.size[i] != kv.second.first || kv.second.second != crc)
            throw bad(sw, dir, kv.first + " differs from the shard it was made from (size " + std::to_string(f.size[i]) + " / " +
                                   std::to_string(kv.second.first) + ", header CRC32C " + crc + " / " + kv.second.second + ")");
    }
    // the shards' contents, where both sha256s are known
    const std::string man = dir + "/" + file;
    std::vector<std::string> names;
    for (const auto &kv : shards) names.push_back(kv.first);
    std::map<std::string, std::string> add;
    std::string now, was;
    const std::string diff = stblid::check_contents(ckpt, shas, stblid::read_side(state_dir(), man), names, &now, &was, &add);
    if (!diff.empty())
        throw bad(sw, dir, diff + " has other contents than the shard the copy was made from (sha256 " + now.substr(0, 12) + " / " +
                               was.substr(0, 12) + "): " + again(dir, ckpt));
    if (!add.empty()) pending().push_back({man, std::string(raw.begin(), raw.end()), add});
    return rest;
}

// Every expert's segments read from derived file `shard` (an index into stbl_model::rfd): expert e's segment p at
// e x stride + seg_at[p]. Only the sources change; a store whose slot differs from the checkpoint's sets the rest itself.
void derived_relayout(ExpertLayout &xs, int shard, uint64_t stride, const uint64_t *seg_at, int experts) {
    for (int p = 0; p < xs.nseg; p++) {
        xs.src[p].resize(experts);
        for (int e = 0; e < experts; e++) xs.src[p][e] = {shard, (uint64_t)e * stride + seg_at[p], 0};
    }
}

// The derived files' read descriptors after the checkpoint's in m->rfd (ExpSrc::shard shard0 + i): O_DIRECT when the shards'
// are, else buffered.
void derived_fds(stbl_model *m, int shard0, const std::vector<std::string> &paths, const char *sw) {
    if ((int)m->rfd.size() != shard0) throw std::runtime_error(std::string(sw) + ": read descriptors out of order");
    for (const std::string &p : paths) {
        const int d = ::open(p.c_str(), O_RDONLY | (m->direct ? O_DIRECT : 0));
        if (d < 0) throw std::runtime_error(std::string(sw) + ": cannot open " + p);
        m->rfd.push_back(d);
    }
}

// The load's sample check: env (default dflt) times one(rng), which reads a random part of the derived files, decodes it,
// compares it with the checkpoint's bytes (throwing when they differ) and names it; returns the names and the count.
template <class One>
std::pair<int, std::string> derived_sample(const char *env, int dflt, One &&one) {
    int n = dflt;
    if (const char *sv = getenv(env); sv && sv[0]) n = std::max(0, atoi(sv));
    std::mt19937_64 rng(std::random_device{}());
    std::string picks;
    for (int i = 0; i < n; i++) picks += (picks.empty() ? "" : ", ") + one(rng);
    return {n, picks};
}
