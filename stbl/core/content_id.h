// A checkpoint file's content identity, for the derived copies' manifests (stbl/convert_common.h's conv::identity writes it,
// core/derived_store.cu's derived_identity checks it): the file's sha256 when it is known without reading the file, else
// nothing (the load then relies on its sample checks against the checkpoint's bytes).
//   - in the Hugging Face cache, a snapshot's file is a link to blobs/<sha256> (a large, LFS file's blob is named by its
//     sha256; a small git file's by its 40-digit git blob id, which is not taken);
//   - in a directory `hf download --local-dir` filled, .cache/huggingface/download/<file>.metadata holds three lines: the
//     commit, the etag (an LFS file's sha256; a git file's blob id) and the time it was written. huggingface_hub takes the
//     note only while the file is not newer than it (mtime - 1 s <= the time); so does this.
// Host code only (no CUDA, no engine types): the converters, the load and the Mac test's driver (stbl/test_copy_source.py) include it.
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace stblid {

inline bool is_sha256(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

// The sha256 of ckpt/name as above; "" when it is not known.
inline std::string content_sha256(const std::string &ckpt, const std::string &name) {
    const std::string path = ckpt + "/" + name;
    char buf[4096];
    const ssize_t n = readlink(path.c_str(), buf, sizeof buf - 1);
    if (n > 0) {
        const std::string t(buf, (size_t)n);
        const size_t s = t.rfind('/');
        const std::string b = s == std::string::npos ? t : t.substr(s + 1);
        if (is_sha256(b)) return b;
    }
    FILE *f = fopen((ckpt + "/.cache/huggingface/download/" + name + ".metadata").c_str(), "r");
    if (!f) return "";
    char l[3][256] = {};
    const bool got = fgets(l[0], sizeof l[0], f) && fgets(l[1], sizeof l[1], f) && fgets(l[2], sizeof l[2], f);
    fclose(f);
    if (!got) return "";
    std::string etag = l[1];
    while (!etag.empty() && (etag.back() == '\n' || etag.back() == '\r' || etag.back() == ' ')) etag.pop_back();
    char *end = nullptr;
    const double when = strtod(l[2], &end);
    struct stat st;
    if (end == l[2] || stat(path.c_str(), &st) || !is_sha256(etag)) return "";
    return (double)st.st_mtime - 1 <= when ? etag : "";
}

// The content check of a copy's source shards (names): each one's sha256 now (content_sha256) against the one the copy was made
// from (was: the manifest's, else the side file's). Returns the first shard whose two are known and differ ("" when none) with
// the two in *now / *then; *add gets the shards whose sha256 is known now but not then (to be written back once the load passed).
inline std::string check_contents(const std::string &ckpt, const std::map<std::string, std::string> &was_manifest,
                                  const std::map<std::string, std::string> &was_side, const std::vector<std::string> &names,
                                  std::string *now_out, std::string *then_out, std::map<std::string, std::string> *add) {
    for (const std::string &name : names) {
        const std::string now = content_sha256(ckpt, name);
        auto it = was_manifest.find(name);
        auto is = was_side.find(name);
        const std::string then = it != was_manifest.end() ? it->second : is != was_side.end() ? is->second : "";
        if (!now.empty() && !then.empty() && now != then) {
            *now_out = now, *then_out = then;
            return name;
        }
        if (!now.empty() && then.empty()) (*add)[name] = now;
    }
    return "";
}

// The manifest text with each "shard NAME SIZE CRC" line whose NAME has a sha256 in shas given it as a fifth field (a line
// that has one already, or names another shard, as it is).
inline std::string with_shas(const std::string &text, const std::map<std::string, std::string> &shas) {
    std::istringstream in(text);
    std::string out;
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key, name, size, crc, sha;
        ls >> key >> name >> size >> crc >> sha;
        auto it = shas.find(name);
        if (key == "shard" && !crc.empty() && sha.empty() && it != shas.end()) line += " " + it->second;
        out += line + "\n";
    }
    return out;
}

// text written to path through path.part (fsync, rename); false when it cannot be (a directory that is not writable).
inline bool write_through(const std::string &path, const std::string &text) {
    const std::string part = path + ".part";
    FILE *f = fopen(part.c_str(), "w");
    if (!f) return false;
    const bool ok = fwrite(text.data(), 1, text.size(), f) == text.size() && fflush(f) == 0 && fsync(fileno(f)) == 0;
    fclose(f);
    if (!ok || rename(part.c_str(), path.c_str())) {
        unlink(part.c_str());
        return false;
    }
    return true;
}

// Where a copy's shard sha256s go when its manifest cannot be written: under the state directory, one file per manifest (its
// path, every '/' a '%').
inline std::string side_path(const std::string &state_dir, const std::string &manifest) {
    std::string k = manifest;
    for (char &c : k)
        if (c == '/') c = '%';
    return state_dir + "/copy-sources/" + k;
}

// The side file's shards: name -> sha256 ({} when there is none).
inline std::map<std::string, std::string> read_side(const std::string &state_dir, const std::string &manifest) {
    std::map<std::string, std::string> got;
    FILE *f = fopen(side_path(state_dir, manifest).c_str(), "r");
    if (!f) return got;
    char buf[1024];
    while (fgets(buf, sizeof buf, f)) {
        std::istringstream ls(buf);
        std::string key, name, sha;
        ls >> key >> name >> sha;
        if (key == "shard" && is_sha256(sha)) got[name] = sha;
    }
    fclose(f);
    return got;
}

inline bool write_side(const std::string &state_dir, const std::string &manifest, const std::map<std::string, std::string> &shas) {
    mkdir(state_dir.c_str(), 0755);
    mkdir((state_dir + "/copy-sources").c_str(), 0755);
    std::string text;
    for (const auto &kv : shas) text += "shard " + kv.first + " " + kv.second + "\n";
    return write_through(side_path(state_dir, manifest), text);
}

}  // namespace stblid
