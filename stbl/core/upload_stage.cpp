// core/upload_stage.h. A stage is two halves: one is read (pread on the shard's descriptor) while the other is copied
// (cudaMemcpyAsync on a stream of its own), so that reading and copying overlap. A half is kHalfMax bytes, or half as much on a
// failed allocation, down to a page; the pinned stage is pinned (cudaMallocHost) where it can be had, else pageable (malloc); the
// pageable stage (STBL_UPLOAD_STAGE=2) is malloc's only.
#include "upload_stage.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t kHalfMax = (size_t)32 << 20;

struct UpStage {
    uint8_t *p = nullptr;
    size_t half = 0;
    bool pinned = false;
    cudaStream_t st = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
};
UpStage g_up_stage[2];  // [0]: the pinned one asked for (pageable where none can be had), [1]: STBL_UPLOAD_STAGE=2's pageable one
std::mutex g_up_mu;

[[noreturn]] void up_fail(const std::string &s) { throw std::runtime_error("upload: " + s); }

void up_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) up_fail(std::string(what) + ": " + cudaGetErrorString(e));
}

// STBL_UPLOAD_STAGE: unset or empty 1 (pinned stage); else its atoi: 0 the file mapping, 2 the pageable stage, any other the pinned stage
int up_mode() {
    const char *v = getenv("STBL_UPLOAD_STAGE");
    const int a = v && v[0] ? atoi(v) : 1;
    return a == 0 || a == 2 ? a : 1;
}

bool up_log() {
    const char *v = getenv("STBL_UPLOAD_LOG");
    return v && v[0] && atoi(v);
}

void up_release(UpStage &s) {
    if (s.st) cudaStreamSynchronize(s.st);
    if (s.p) s.pinned ? (void)cudaFreeHost(s.p) : free(s.p);
    for (cudaEvent_t e : s.ev)
        if (e) cudaEventDestroy(e);
    if (s.st) cudaStreamDestroy(s.st);
    s = UpStage();
}

UpStage &up_stage_take(bool pageable) {
    UpStage &g = g_up_stage[pageable];
    if (g.p) return g;
    UpStage s;
    const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    std::string why;
    for (size_t h = kHalfMax; !pageable && !s.p && h >= pg; h /= 2) {
        const cudaError_t e = cudaMallocHost((void **)&s.p, 2 * h);
        if (e == cudaSuccess) {
            s.half = h, s.pinned = true;
        } else {
            cudaGetLastError();
            s.p = nullptr;
            if (why.empty()) why = cudaGetErrorString(e);
        }
    }
    for (size_t h = kHalfMax; !s.p && h >= pg; h /= 2)
        if ((s.p = (uint8_t *)malloc(2 * h))) s.half = h;
    if (!s.p)
        up_fail("no memory for the reads' stage (" + (pageable ? std::string() : "cudaMallocHost of 2 x " + std::to_string(kHalfMax) + " down to 2 x " +
                std::to_string(pg) + " bytes: " + why + "; ") + "malloc of 2 x " + std::to_string(kHalfMax) + " down to 2 x " + std::to_string(pg) +
                " bytes: failed)");
    try {
        up_ck(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        for (cudaEvent_t &e : s.ev) up_ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    } catch (...) {
        up_release(s);
        throw;
    }
    if (!pageable && !s.pinned)
        fprintf(stderr, "stbl: upload: no pinned stage (cudaMallocHost: %s): the reads go through 2 x %zu bytes of pageable memory\n",
                why.c_str(), s.half);
    else if (s.half < kHalfMax)
        fprintf(stderr, "stbl: upload: a %s stage of 2 x %zu bytes (2 x %zu refused%s%s)\n", s.pinned ? "pinned" : "pageable", s.half, kHalfMax,
                why.empty() ? "" : ": ", why.c_str());
    g = s;
    return g;
}

// n bytes at off of fd into p: a short read goes on from where it stopped, EINTR again; the end of the file or an error throws.
void up_read(int fd, uint8_t *p, size_t n, uint64_t off, const std::string &path, uint64_t end) {
    for (size_t got = 0; got < n;) {
        const ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
        if (r > 0) {
            got += (size_t)r;
        } else if (r == 0) {
            up_fail(path + ": the file ends at byte " + std::to_string(off + got) + ", before byte " + std::to_string(end) +
                    " (it changed after the load opened it)");
        } else if (errno != EINTR) {
            up_fail(path + ": reading at byte " + std::to_string(off + got) + ": " + strerror(errno));
        }
    }
}

void up_staged(const UpStage &s, uint8_t *d, int fd, uint64_t off, uint64_t n, const std::string &path) {
    bool used[2] = {false, false};
    try {
        int k = 0;
        for (uint64_t at = 0; at < n; at += s.half, k ^= 1) {
            const size_t len = (size_t)std::min<uint64_t>(s.half, n - at);
            uint8_t *b = s.p + (size_t)k * s.half;
            if (used[k]) up_ck(cudaEventSynchronize(s.ev[k]), "cudaEventSynchronize");  // the half's last copy has read it
            up_read(fd, b, len, off + at, path, off + n);
            up_ck(cudaMemcpyAsync(d + at, b, len, cudaMemcpyHostToDevice, s.st), "cudaMemcpyAsync");
            up_ck(cudaEventRecord(s.ev[k], s.st), "cudaEventRecord");
            used[k] = true;
        }
    } catch (...) {
        cudaStreamSynchronize(s.st);  // nothing left reading the stage
        throw;
    }
    up_ck(cudaStreamSynchronize(s.st), "cudaStreamSynchronize");
}

const char *up_dtype(uint32_t t) {
    static const char *const name[] = {"F32", "BF16", "I8", "F8_E4M3", "F8_E8M0"};
    return t < sizeof name / sizeof name[0] ? name[t] : "other";
}

}  // namespace

void stbl_upload_range(void *d, const StDir &f, int shard, uint64_t off, uint64_t n, const char *what) {
    std::lock_guard<std::mutex> g(g_up_mu);
    if (shard < 0 || (size_t)shard >= f.paths.size()) up_fail(std::string(what) + ": no shard " + std::to_string(shard));
    const int mode = up_mode();
    const bool lg = up_log();
    const std::string &path = f.paths[shard];
    const auto t0 = std::chrono::steady_clock::now();
    const UpStage *s = mode ? &up_stage_take(mode == 2) : nullptr;
    if (lg) {  // before the copy: a copy that never returns is named
        fprintf(stderr, "stbl: upload %s: %llu bytes from %s at %llu (%s)\n", what, (unsigned long long)n, path.c_str(), (unsigned long long)off,
                !s ? "the file mapping" : s->pinned ? "pinned stage" : "pageable stage");
        fflush(stderr);
    }
    if (n && s) up_staged(*s, (uint8_t *)d, f.fd[shard], off, n, path);
    else if (n) up_ck(cudaMemcpy(d, f.map[shard] + off, n, cudaMemcpyHostToDevice), "cudaMemcpy");
    if (lg) {
        fprintf(stderr, "stbl: upload %s: %.1f ms\n", what, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        fflush(stderr);
    }
}

void stbl_upload_tensor(void *d, const StDir &f, const StTensor &t) {
    std::string what;
    if (up_log()) {  // its name (t is f's own entry, else the one at the same place), dtype, shape
        for (const auto &x : f.tensors)
            if (&x.second == &t || (x.second.shard == t.shard && x.second.offset == t.offset && x.second.nbytes == t.nbytes)) {
                what = x.first;
                if (&x.second == &t) break;
            }
        what += std::string(what.empty() ? "" : " ") + "(" + up_dtype(t.type) + " [";
        for (size_t i = t.dims.size(); i-- > 0;) what += std::to_string(t.dims[i]) + (i ? ", " : "");
        what += "])";
    }
    stbl_upload_range(d, f, t.shard, t.offset, t.nbytes, what.c_str());
}

void stbl_upload_stage_free() {
    std::lock_guard<std::mutex> g(g_up_mu);
    for (UpStage &s : g_up_stage) {
        if (!s.p) continue;
        if (up_log()) fprintf(stderr, "stbl: upload: stage freed (2 x %zu bytes, %s)\n", s.half, s.pinned ? "pinned" : "pageable");
        up_release(s);
    }
}
