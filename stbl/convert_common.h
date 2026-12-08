// What the derived-store converters share (stbl/entconv.cpp for STBL_ENT; stbl/f12conv.cpp can take it over): parallel loops,
// O_DIRECT reads and writes in aligned chunks, files and names, and the checkpoint's identity lines of a manifest (model_type,
// config.json's CRC32C, each source shard's name / size / header CRC32C) that the engine's load checks (core/ent_store.cu).
// Host only, header only.
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "core/content_id.h"
#include "core/crc32c.h"
#include "safetensors.h"

#ifndef O_DIRECT
#define O_DIRECT 0  // macOS (tests): buffered
#endif
#ifdef __APPLE__
#define fdatasync fsync
#endif

namespace conv {

constexpr uint64_t kAlign = 4096;
constexpr uint64_t kChunk = 8ull << 20;
inline int g_threads = 8;
inline const char *g_prog = "conv";

[[noreturn]] inline void die(int code, const std::string &why) {
    fprintf(stderr, "%s: %s\n", g_prog, why.c_str());
    exit(code);
}

// f(i, worker) for i in 0..n-1 over g_threads workers
inline void par(size_t n, const std::function<void(size_t, int)> &f) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    const int w = (int)std::min<size_t>(g_threads, std::max<size_t>(n, 1));
    for (int t = 0; t < w; t++)
        th.emplace_back([&, t] {
            for (size_t i; (i = next++) < n;) f(i, t);
        });
    for (auto &x : th) x.join();
}

struct Buf {  // 4 KiB aligned, grows only
    uint8_t *p = nullptr;
    size_t n = 0;
    void get(size_t want) {
        if (want <= n) return;
        free(p);
        if (posix_memalign((void **)&p, kAlign, want)) die(5, "out of memory");
        n = want;
    }
    Buf() = default;
    Buf(const Buf &) = delete;
    ~Buf() { free(p); }
};

inline int open_direct(const std::string &path, int flags, mode_t mode = 0) {
    int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
    if (fd < 0 && errno == EINVAL) fd = ::open(path.c_str(), flags, mode);  // a file system without O_DIRECT
    return fd;
}

// bytes [off, off + n) of fd (O_DIRECT) into b, read in aligned chunks over the workers: returns where they start
inline const uint8_t *read_range(int fd, uint64_t off, uint64_t n, Buf &b, bool parallel = true) {
    const uint64_t a0 = off / kAlign * kAlign, a1 = (off + n + kAlign - 1) / kAlign * kAlign;
    b.get(a1 - a0);
    std::atomic<bool> bad{false};
    auto one = [&](size_t i, int) {
        const uint64_t o = a0 + i * kChunk, len = std::min(kChunk, a1 - o), need = std::min(len, off + n - std::min(off + n, o));
        uint64_t got = 0;
        while (got < len) {
            const ssize_t r = pread(fd, b.p + (o - a0) + got, len - got, (off_t)(o + got));
            if (r <= 0) break;  // the file's end inside the last aligned chunk
            got += (uint64_t)r;
        }
        if (got < need) bad = true;
    };
    const size_t chunks = (a1 - a0 + kChunk - 1) / kChunk;
    if (parallel) par(chunks, one);
    else
        for (size_t i = 0; i < chunks; i++) one(i, 0);
    if (bad) die(5, "a read failed");
    return b.p + (off - a0);
}

// n bytes at p (4 KiB aligned, n a multiple of 4 KiB) to fd at off (a multiple of 4 KiB)
inline bool write_at(int fd, const uint8_t *p, uint64_t off, uint64_t n) {
    for (uint64_t put = 0; put < n;) {
        const ssize_t r = pwrite(fd, p + put, n - put, (off_t)(off + put));
        if (r <= 0) return false;
        put += (uint64_t)r;
    }
    return true;
}

inline uint64_t file_size(const std::string &p) {
    struct stat st;
    return stat(p.c_str(), &st) ? ~0ull : (uint64_t)st.st_size;
}
inline uint64_t file_blocks_bytes(const std::string &p) {  // allocated bytes (st_blocks x 512): the holes not counted
    struct stat st;
    return stat(p.c_str(), &st) ? ~0ull : (uint64_t)st.st_blocks * 512;
}
inline bool exists(const std::string &p) { return file_size(p) != ~0ull; }

inline std::string hex8(uint32_t v) {
    char s[16];
    snprintf(s, sizeof s, "%08x", v);
    return s;
}

inline std::string base_name(const std::string &p) {
    const size_t s = p.rfind('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

inline void fsync_path(const std::string &p) {
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) fsync(fd), close(fd);
}

inline double free_bytes(const std::string &dir) {
    struct statvfs sv;
    if (statvfs(dir.c_str(), &sv)) die(2, "statvfs " + dir);
    return (double)sv.f_bavail * sv.f_frsize;
}

// The checkpoint's identity for a manifest: "model_type T", "config_crc32c X", and per source shard "shard NAME SIZE HEADERCRC
// [SHA256]" (the header: its 8-byte length and the JSON; the content's sha256 when it is known without reading the shard:
// core/content_id.h).
inline std::string identity(const StDir &f, const std::string &ckpt, const std::string &model_type, const std::vector<int> &shards) {
    std::string s = "model_type " + model_type + "\n";
    const std::string cp = ckpt + "/config.json";
    const uint64_t n = file_size(cp);
    const int d = ::open(cp.c_str(), O_RDONLY);
    if (d < 0 || n == ~0ull) die(2, "cannot read " + cp);
    std::vector<uint8_t> c(n);
    if (pread(d, c.data(), n, 0) != (ssize_t)n) die(2, "cannot read " + cp);
    close(d);
    s += "config_crc32c " + hex8(stblcrc::crc32c(0, c.data(), n)) + "\n";
    for (int sh : shards) {
        uint64_t hlen;
        memcpy(&hlen, f.map[sh], 8);
        const std::string sha = stblid::content_sha256(ckpt, base_name(f.paths[sh]));
        s += "shard " + base_name(f.paths[sh]) + " " + std::to_string(f.size[sh]) + " " + hex8(stblcrc::crc32c(0, f.map[sh], 8 + hlen)) +
             (sha.empty() ? "" : " " + sha) + "\n";
    }
    return s;
}

// An exclusive lock on dir (flock on a descriptor of it, held until the process ends): two runs into one directory would write
// over each other's part files, so the second stops (exit 8). Nothing is created for it.
inline void lock_dir(const std::string &dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd < 0) die(2, "cannot open " + dir);
    if (flock(fd, LOCK_EX | LOCK_NB)) die(8, "another run is converting into " + dir + " (it holds the directory's lock): not run");
}

// Writes text to dir/name through name.part (fsync, rename, fsync of the directory): the last step of a converter. A name.part
// already there (dir/name is not: every converter returns before this when it is) is a run cut short in this step: written over.
// CONV_STOP_FINAL (tests) stops after name.part is written, before the rename (exit 7).
inline void write_final(const std::string &dir, const std::string &name, const std::string &text) {
    const std::string mp = dir + "/" + name + ".part";
    FILE *mf = fopen(mp.c_str(), "w");
    if (!mf || fwrite(text.data(), 1, text.size(), mf) != text.size() || fflush(mf) || fsync(fileno(mf))) die(5, "cannot write " + mp);
    fclose(mf);
    if (getenv("CONV_STOP_FINAL")) {
        printf("%s: stopped before renaming %s (CONV_STOP_FINAL)\n", g_prog, mp.c_str());
        fflush(stdout);
        _exit(7);
    }
    if (rename(mp.c_str(), (dir + "/" + name).c_str())) die(5, "cannot rename " + mp);
    fsync_path(dir);
}

}  // namespace conv
