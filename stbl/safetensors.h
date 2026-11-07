// Reader for the official checkpoint directory: model.safetensors.index.json names the shards, each shard is
// an 8-byte little-endian header length, a JSON header (dtype, shape, data_offsets past the header) and the data.
#pragma once
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

struct StTensor {
    uint32_t type = 0;           // QT_F32, QT_BF16, QT_I8, QT_STBL_E4M3 (F8_E4M3) or QT_STBL_E8M0 (F8_E8M0)
    std::vector<uint64_t> dims;  // GGUF order: dims[0] is the contiguous (last safetensors) dimension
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
