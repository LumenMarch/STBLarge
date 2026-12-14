// The ledger of the engine compile unit's device and pinned host buffers (core/close_ledger.h): which model each belongs to,
// so that stbl_close frees them and a process can open a model again, or another one, in the room the closed one had. Host only,
// a compile unit of its own linked last: nothing before it in the library moves. The STBL_* variables a load sets for itself
// (a recipe's defaults, e.g. Hy4-flash's STBL_DIRECT_SLOT, GLM-5.3-Flash's STBL_ENT) are put back at its close, so that the next
// model opened in the process starts from the environment the first one did.
#include "close_ledger.h"

#undef cudaMalloc
#undef cudaMallocHost
#undef cudaFree
#undef cudaFreeHost

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <mutex>
#include <string>
#include <vector>

extern "C" char **environ;

namespace {

struct EnvVar {
    std::string name, value;
    bool set;  // false: not in the environment
};

struct EnvChange {
    const void *owner;
    EnvVar before, after;
};

struct LedgerEntry {
    void *p;
    size_t bytes;
    const void *owner;
    bool host;
    bool map = false;  // stbl_ledger_mapped: munmap
};

struct Ledger {
    std::mutex mu;
    std::vector<LedgerEntry> entries;
    std::vector<const void *> open;  // the models opened and not closed
    const void *opening = nullptr;   // the model stbl_open is loading
    std::vector<EnvVar> env0;        // the STBL_* variables when that load started
    std::vector<EnvChange> env;      // what each open model's load changed of them
    std::vector<void (*)(void)> idle;  // stbl_ledger_on_idle
    long fail_k = 0, made = 0;         // STBL_LOAD_FAIL=alloc:K: the opening load's K-th buffer is refused; its buffers so far
};

std::vector<EnvVar> stbl_env() {
    std::vector<EnvVar> v;
    for (char **e = environ; e && *e; e++)
        if (!strncmp(*e, "STBL_", 5))
            if (const char *eq = strchr(*e, '=')) v.push_back({std::string(*e, eq - *e), eq + 1, true});
    return v;
}

const EnvVar *find_var(const std::vector<EnvVar> &v, const std::string &name) {
    for (const EnvVar &x : v)
        if (x.name == name) return &x;
    return nullptr;
}

// The changes between a and b (the variables set, changed or removed), as before / after pairs.
std::vector<EnvChange> env_diff(const void *owner, const std::vector<EnvVar> &a, const std::vector<EnvVar> &b) {
    std::vector<EnvChange> out;
    for (const EnvVar &x : b) {
        const EnvVar *o = find_var(a, x.name);
        if (!o || o->value != x.value) out.push_back({owner, o ? *o : EnvVar{x.name, "", false}, x});
    }
    for (const EnvVar &x : a)
        if (!find_var(b, x.name)) out.push_back({owner, x, EnvVar{x.name, "", false}});
    return out;
}

// Puts back the changes whose variable still has the value the load gave it; returns how many.
size_t env_back(const std::vector<EnvChange> &ch) {
    size_t n = 0;
    for (const EnvChange &c : ch) {
        const char *now = getenv(c.after.name.c_str());
        if ((now != nullptr) != c.after.set || (now && c.after.value != now)) continue;  // changed again since: left as it is
        c.before.set ? setenv(c.before.name.c_str(), c.before.value.c_str(), 1) : unsetenv(c.before.name.c_str());
        n++;
    }
    return n;
}

Ledger &ledger() {
    static Ledger *l = new Ledger;  // never destroyed: a buffer freed while the process exits still finds it
    return *l;
}

const void *owner_now(const Ledger &l) {
    return l.opening ? l.opening : l.open.size() == 1 ? l.open[0] : nullptr;
}

// STBL_LOAD_FAIL=alloc:K (a test of the load's error path): true for the opening load's K-th device or pinned buffer.
bool refuse() {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    return l.opening && l.fail_k > 0 && ++l.made == l.fail_k;
}

void note(void *p, size_t bytes, bool host, bool map = false) {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    if (const void *o = owner_now(l)) l.entries.push_back({p, bytes, o, host, map});
}

void drop(void *p) {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    for (size_t i = l.entries.size(); i-- > 0;)
        if (l.entries[i].p == p) {
            l.entries[i] = l.entries.back();
            l.entries.pop_back();
            return;
        }
}

}  // namespace

extern "C" {

cudaError_t stbl_ledger_malloc(void **p, size_t bytes) {
    if (refuse()) return cudaErrorMemoryAllocation;
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess && *p) note(*p, bytes, false);
    return e;
}

cudaError_t stbl_ledger_malloc_host(void **p, size_t bytes) {
    if (refuse()) return cudaErrorMemoryAllocation;
    const cudaError_t e = cudaMallocHost(p, bytes);
    if (e == cudaSuccess && *p) note(*p, bytes, true);
    return e;
}

cudaError_t stbl_ledger_free(void *p) {
    if (p) drop(p);
    return cudaFree(p);
}

cudaError_t stbl_ledger_free_host(void *p) {
    if (p) drop(p);
    return cudaFreeHost(p);
}

void stbl_ledger_mapped(void *p, size_t bytes) {
    if (p && bytes) note(p, bytes, false, true);
}

void stbl_ledger_on_idle(void (*fn)(void)) {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    for (auto f : l.idle)
        if (f == fn) return;
    l.idle.push_back(fn);
}

void stbl_ledger_open(const void *m) {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    l.opening = m;
    l.env0 = stbl_env();
    const char *f = getenv("STBL_LOAD_FAIL");
    l.fail_k = f && !strncmp(f, "alloc:", 6) ? atol(f + 6) : 0, l.made = 0;
}

void stbl_ledger_opened(const void *m, int ok) {
    Ledger &l = ledger();
    std::lock_guard<std::mutex> lk(l.mu);
    l.opening = nullptr;
    std::vector<EnvChange> ch = env_diff(m, l.env0, stbl_env());
    l.env0.clear();
    if (ok) {
        l.open.push_back(m);
        l.env.insert(l.env.end(), ch.begin(), ch.end());
        return;
    }
    env_back(ch);  // a failed load: nothing of it stays open
    std::vector<LedgerEntry> kept;
    for (const LedgerEntry &x : l.entries)
        if (x.owner != m) kept.push_back(x);
    l.entries.swap(kept);
}

int stbl_ledger_release(const void *m, int free_them) {
    std::vector<LedgerEntry> mine;
    std::vector<void (*)(void)> idle;
    int left;
    {
        Ledger &l = ledger();
        std::lock_guard<std::mutex> lk(l.mu);
        std::vector<LedgerEntry> kept;
        for (const LedgerEntry &x : l.entries) (x.owner == m ? mine : kept).push_back(x);
        l.entries.swap(kept);
        for (size_t i = 0; i < l.open.size(); i++)
            if (l.open[i] == m) {
                l.open.erase(l.open.begin() + (long)i);
                break;
            }
        left = (int)l.open.size();
        if (!left && !l.opening) idle = l.idle;
        std::vector<EnvChange> mine_env, rest;
        for (const EnvChange &c : l.env) (c.owner == m ? mine_env : rest).push_back(c);
        l.env.swap(rest);
        if (const size_t k = env_back(mine_env)) fprintf(stderr, "stbl: close: %zu STBL_* variables the load set put back\n", k);
    }
    if (!free_them) return left;
    size_t n[2] = {0, 0}, failed = 0, maps = 0;
    double gib[2] = {0, 0};
    for (size_t i = mine.size(); i-- > 0;) {  // the latest first
        const LedgerEntry &x = mine[i];
        if (x.map) {
            maps += munmap(x.p, x.bytes) == 0;
            continue;
        }
        const cudaError_t e = x.host ? cudaFreeHost(x.p) : cudaFree(x.p);
        if (e != cudaSuccess) {
            failed++;
            cudaGetLastError();
            continue;
        }
        n[x.host]++, gib[x.host] += x.bytes / (double)(1ull << 30);
    }
    fprintf(stderr, "stbl: close: freed %zu device buffers (%.2f GiB) and %zu pinned host buffers (%.2f GiB)%s; %zu io_uring ring mappings "
            "unmapped; %d model%s still open\n", n[0], gib[0], n[1], gib[1], failed ? (", " + std::to_string(failed) + " not freed").c_str() : "",
            maps, left, left == 1 ? "" : "s");
    for (auto f : idle) f();  // (the device synchronized, nothing of a model runs)
    return left;
}

}  // extern "C"
