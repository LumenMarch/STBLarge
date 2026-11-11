#include "safetensors.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <set>
#include <sstream>
#include <stdexcept>

namespace {

// Just enough JSON for the index and the shard headers: objects, arrays, strings, unsigned integers.
struct Json {
    const char *p, *end;
    void ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    }
    void expect(char ch) {
        ws();
        if (p >= end || *p != ch) throw std::runtime_error(std::string("JSON: expected ") + ch);
        p++;
    }
    bool peek(char ch) {
        ws();
        return p < end && *p == ch;
    }
    std::string str() {
        expect('"');
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) p++;
            s += *p++;
        }
        expect('"');
        return s;
    }
    uint64_t num() {
        ws();
        uint64_t v = 0;
        if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("JSON: expected a number");
        while (p < end && *p >= '0' && *p <= '9') v = v * 10 + (uint64_t)(*p++ - '0');
        return v;
    }
    std::vector<uint64_t> nums() {
        std::vector<uint64_t> v;
        expect('[');
        while (!peek(']')) {
            v.push_back(num());
            if (peek(',')) p++;
        }
        p++;
        return v;
    }
    void skip() {  // any value
        ws();
        if (peek('"')) { str(); return; }
        if (peek('{') || peek('[')) {
            const char close = *p == '{' ? '}' : ']';
            p++;
            while (!peek(close)) {
                if (close == '}') { str(); expect(':'); }
                skip();
                if (peek(',')) p++;
            }
            p++;
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']') p++;  // number, true, false, null
    }
    template <class F> void object(F &&f) {  // f(key) reads the value
        expect('{');
        while (!peek('}')) {
            const std::string k = str();
            expect(':');
            f(k);
            if (peek(',')) p++;
        }
        p++;
    }
};

uint32_t dtype_id(const std::string &d) {
    if (d == "F32") return DT_F32;
    if (d == "BF16") return DT_BF16;
    if (d == "I8") return DT_I8;
    if (d == "F8_E4M3") return DT_F8_E4M3;
    if (d == "F8_E8M0") return DT_F8_E8M0;
    return ~0u;  // other dtypes (not used by the engine)
}

uint64_t elem_bytes(uint32_t t) { return t == DT_F32 ? 4 : t == DT_BF16 ? 2 : 1; }

// ckpt_meta.py's give() hands its text here
void take_meta(const char *p, size_t n, void *out) { static_cast<std::string *>(out)->assign(p, n); }

uint64_t whole(const std::string &key, const std::string &v) {
    char *e;
    const unsigned long long x = strtoull(v.c_str(), &e, 10);
    if (v.empty() || v[0] == '-' || *e) throw std::runtime_error("config: " + key + " = " + v + " is not a whole number");
    return x;
}

}  // namespace

bool StDir::open(const std::string &dir, std::string &err) {
    try {
        std::vector<char> idx;
        {
            FILE *f = fopen((dir + "/model.safetensors.index.json").c_str(), "rb");
            if (!f) throw std::runtime_error("cannot open " + dir + "/model.safetensors.index.json");
            char buf[1 << 16];
            for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) idx.insert(idx.end(), buf, buf + n);
            fclose(f);
        }
        std::set<std::string> shards;
        Json j{idx.data(), idx.data() + idx.size()};
        j.object([&](const std::string &k) {
            if (k != "weight_map") return j.skip();
            j.object([&](const std::string &) { shards.insert(j.str()); });
        });
        if (shards.empty()) throw std::runtime_error("empty weight_map in " + dir);
        for (const std::string &s : shards) {
            const int sh = (int)paths.size();
            paths.push_back(dir + "/" + s);
            const int d = ::open(paths.back().c_str(), O_RDONLY);
            if (d < 0) throw std::runtime_error("cannot open " + paths.back());
            fd.push_back(d);
            struct stat st;
            fstat(d, &st);
            size.push_back((uint64_t)st.st_size);
            void *m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, d, 0);
            if (m == MAP_FAILED) throw std::runtime_error("mmap failed: " + paths.back());
            map.push_back((const uint8_t *)m);
            uint64_t hlen;
            if (size[sh] < 8) throw std::runtime_error("short shard " + paths.back());
            memcpy(&hlen, map[sh], 8);
            if (8 + hlen > size[sh]) throw std::runtime_error("bad header length in " + paths.back());
            Json h{(const char *)map[sh] + 8, (const char *)map[sh] + 8 + hlen};
            h.object([&](const std::string &name) {
                if (name == "__metadata__") return h.skip();
                std::string dtype;
                std::vector<uint64_t> shape, offs;
                h.object([&](const std::string &k) {
                    if (k == "dtype") dtype = h.str();
                    else if (k == "shape") shape = h.nums();
                    else if (k == "data_offsets") offs = h.nums();
                    else h.skip();
                });
                StTensor t;
                t.type = dtype_id(dtype);
                t.dims.assign(shape.rbegin(), shape.rend());
                t.shard = sh;
                if (offs.size() != 2 || offs[1] < offs[0]) throw std::runtime_error("bad data_offsets for " + name);
                t.offset = 8 + hlen + offs[0];
                t.nbytes = offs[1] - offs[0];
                if (t.offset + t.nbytes > size[sh]) throw std::runtime_error("tensor " + name + " past end of file");
                uint64_t n = 1;
                for (uint64_t x : shape) n *= x;
                if (t.type != ~0u && n * elem_bytes(t.type) != t.nbytes) throw std::runtime_error("size mismatch for " + name);
                tensors[name] = t;
            });
        }
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

StDir::~StDir() {
    for (size_t i = 0; i < map.size(); i++) munmap((void *)map[i], size[i]);
    for (int d : fd) close(d);
}

const StTensor *StDir::tensor(const std::string &name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

bool CkptMeta::open(const std::string &dir, std::string &err) {
    try {
        // the Python C API of the calling process (ctypes loads this library into it)
        auto ensure = (int (*)())dlsym(RTLD_DEFAULT, "PyGILState_Ensure");
        auto release = (void (*)(int))dlsym(RTLD_DEFAULT, "PyGILState_Release");
        auto run = (int (*)(const char *))dlsym(RTLD_DEFAULT, "PyRun_SimpleString");
        if (!ensure || !release || !run)
            throw std::runtime_error("the checkpoint's config is read by ckpt_meta.py in the calling Python process: no Python here");
        Dl_info info;
        if (!dladdr((void *)&take_meta, &info) || !info.dli_fname) throw std::runtime_error("cannot locate libstbl.so");
        const std::string lib = info.dli_fname;
        const std::string here = lib.find('/') == std::string::npos ? "." : lib.substr(0, lib.rfind('/'));
        for (const std::string *s : {&dir, &here})
            if (s->find_first_of("'\\\n") != std::string::npos) throw std::runtime_error("unsupported path " + *s);
        std::string text;
        char args[64];
        snprintf(args, sizeof args, "', %llu, %llu)", (unsigned long long)(uintptr_t)&take_meta,
                 (unsigned long long)(uintptr_t)&text);
        const std::string code = "__import__('runpy').run_path('" + here + "/ckpt_meta.py')['give']('" + dir + args;
        const int g = ensure();
        const int rc = run(code.c_str());
        release(g);
        if (rc != 0) throw std::runtime_error(here + "/ckpt_meta.py failed on " + dir + " (traceback above)");
        std::istringstream in(text);
        for (std::string line; std::getline(in, line);) {
            std::istringstream ls(line);
            std::string key;
            if (!(ls >> key)) continue;
            std::vector<std::string> &v = kv[key];
            for (std::string x; ls >> x;) v.push_back(x);
        }
        return true;
    } catch (const std::exception &e) {
        err = e.what();
        return false;
    }
}

uint32_t CkptMeta::u32(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error("config: missing " + key);
    const uint64_t x = whole(key, it->second[0]);
    if (x > UINT32_MAX) throw std::runtime_error("config: " + key + " does not fit 32 bits");
    return (uint32_t)x;
}

float CkptMeta::f32(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.size() != 1) throw std::runtime_error("config: missing " + key);
    char *e;
    const double x = strtod(it->second[0].c_str(), &e);
    if (*e) throw std::runtime_error("config: " + key + " = " + it->second[0] + " is not a number");
    return (float)x;
}

std::vector<uint64_t> CkptMeta::uints(const std::string &key) const {
    auto it = kv.find(key);
    if (it == kv.end()) throw std::runtime_error("config: missing " + key);
    std::vector<uint64_t> v;
    for (const std::string &x : it->second) v.push_back(whole(key, x));
    return v;
}
