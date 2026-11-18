// Reader for the official checkpoint directory: model.safetensors.index.json names the shards, each shard is
// an 8-byte little-endian header length, a JSON header (dtype, shape, data_offsets past the header) and the data.
#pragma once
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

// StTensor::type: the safetensors dtypes the engine reads (~0u for others)
enum : uint32_t { DT_F32, DT_BF16, DT_I8, DT_F8_E4M3, DT_F8_E8M0 };

struct StTensor {
    uint32_t type = 0;           // DT_*
    std::vector<uint64_t> dims;  // innermost first: dims[0] is the contiguous (last safetensors) dimension
    int shard = 0;
    uint64_t offset = 0;         // absolute offset of the data in the shard file
    uint64_t nbytes = 0;
};

struct StDir {
    std::vector<std::string> paths;  // shard files
    std::vector<int> fd;
    std::vector<const uint8_t *> map;
    std::vector<uint64_t> size;
    std::map<std::string, StTensor> tensors;

    bool open(const std::string &dir, std::string &err);
    ~StDir();

    const StTensor *tensor(const std::string &name) const;
    const uint8_t *data(const StTensor &t) const { return map[t.shard] + t.offset; }
};

// The numbers the engine needs from the checkpoint directory: its config.json (text_config, flattened as stbl/ckpt_meta.py
// prints it) and the Engram hash layout from meta/<tokenizer.json's sha256, 16 hex digits>.engram next to this library
// (made once by ckpt_meta.py --write; STBL_ENGRAM_META=FILE overrides), checked against the config. STBL_META_DUMP=FILE
// writes every record (test hook).
struct CkptMeta {
    std::map<std::string, std::vector<std::string>> kv;  // key -> its values as written

    bool open(const std::string &dir, std::string &err);
    uint32_t u32(const std::string &key) const;
    float f32(const std::string &key) const;  // the value's double, rounded to float
    std::vector<uint64_t> uints(const std::string &key) const;
};

// config.json's top-level model_type and architectures (either may be missing: empty), which pick the engine's model
// recipe (core/registry.cu).
bool ckpt_arch(const std::string &dir, std::string &model_type, std::vector<std::string> &architectures, std::string &err);
