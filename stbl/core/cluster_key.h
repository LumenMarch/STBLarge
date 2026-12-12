// Cluster support: the links' pre-shared key. One header, no dependencies beyond libc: the engine (core/cluster.cu,
// core/cluster_load.cu) and scripts/cluster/expertd.cpp both include it, so the two ends of each link run the same code.
//
// STBL_CLUSTER_KEY (the key itself) or STBL_CLUSTER_KEY_FILE (a file that holds it; not readable by group or others) set
// on a listening end makes it refuse every connection that does not prove it knows the key; set on a connecting end, it
// proves it and wants the same proof back. Neither set: the links run as before, without authentication.
//
// The handshake, before any other message of a connection (C the connecting end, S the listening end):
//   C -> S   hello    cc         32 random bytes
//   S -> C   chal     cs         32 random bytes
//   C -> S   proof    HMAC-SHA-256(key, kLabel || C's role || cc || cs)
//   S -> C   ok       HMAC-SHA-256(key, kLabel || S's role || cc || cs)
// Each side's proof covers both challenges, so a recorded one does not answer a new connection, and its own role, so one
// side's proof cannot be sent back as the other's or used on the other link. The listening end shows nothing made with the
// key before the connecting end has proved itself.
//
// What it is not: it does not encrypt the link and does not sign the messages after the handshake. It keeps another host
// on the same network from connecting; it does not protect against someone who can read or change the link's packets.
#pragma once

#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

namespace stblkey __attribute__((visibility("hidden"))) {  // (hidden: a library that includes this exports none of it)

constexpr size_t kNonce = 32, kMac = 32, kMinKey = 16, kMaxKey = 4096;
constexpr double kSeconds = 10;  // a peer that has not finished the handshake by then is closed
enum Role : uint8_t { kHead = 1, kWorker = 2, kLoader = 3, kExpertd = 4 };
static const char kLabel[] = "STBLarge cluster link v1";  // (with its terminating 0)

// SHA-256 (FIPS 180-4).
struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64];
    uint64_t len = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t *in) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
            0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
            0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
            0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
            0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)in[4 * i] << 24 | (uint32_t)in[4 * i + 1] << 16 | (uint32_t)in[4 * i + 2] << 8 | in[4 * i + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
                   (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            k = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += k;
    }
    void add(const void *data, size_t n) {
        const uint8_t *p = (const uint8_t *)data;
        for (size_t fill = (size_t)(len % 64); n;) {
            const size_t take = n < 64 - fill ? n : 64 - fill;
            memcpy(buf + fill, p, take);
            len += take, p += take, n -= take, fill += take;
            if (fill == 64) block(buf), fill = 0;
        }
    }
    void finish(uint8_t out[32]) {
        const uint64_t bits = len * 8;
        const uint8_t one = 0x80, zero = 0;
        add(&one, 1);
        while (len % 64 != 56) add(&zero, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; i++) be[i] = (uint8_t)(bits >> (56 - 8 * i));
        add(be, 8);
        for (int i = 0; i < 8; i++) out[4 * i] = (uint8_t)(h[i] >> 24), out[4 * i + 1] = (uint8_t)(h[i] >> 16), out[4 * i + 2] = (uint8_t)(h[i] >> 8), out[4 * i + 3] = (uint8_t)h[i];
    }
};

// HMAC-SHA-256 (RFC 2104) of the parts, one after another.
struct Part {
    const void *p;
    size_t n;
};
inline void hmac(const std::vector<uint8_t> &key, const Part *parts, int nparts, uint8_t out[32]) {
    uint8_t k[64] = {};
    if (key.size() > 64) {
        Sha256 s;
        s.add(key.data(), key.size());
        s.finish(k);
    } else if (!key.empty()) {
        memcpy(k, key.data(), key.size());
    }
    uint8_t pad[64], inner[32];
    for (int i = 0; i < 64; i++) pad[i] = k[i] ^ 0x36;
    Sha256 a;
    a.add(pad, 64);
    for (int i = 0; i < nparts; i++) a.add(parts[i].p, parts[i].n);
    a.finish(inner);
    for (int i = 0; i < 64; i++) pad[i] = k[i] ^ 0x5c;
    Sha256 b;
    b.add(pad, 64);
    b.add(inner, 32);
    b.finish(out);
}

// A side's proof: its role and both challenges under the key.
inline void proof(const std::vector<uint8_t> &key, Role role, const uint8_t cc[kNonce], const uint8_t cs[kNonce], uint8_t out[kMac]) {
    const uint8_t r = role;
    const Part parts[4] = {{kLabel, sizeof kLabel}, {&r, 1}, {cc, kNonce}, {cs, kNonce}};
    hmac(key, parts, 4, out);
}

// Equal, in time that does not depend on where they differ.
inline bool same(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t d = 0;
    for (size_t i = 0; i < n; i++) d |= a[i] ^ b[i];
    return d == 0;
}

// n random bytes from the kernel; false when it gives none.
inline bool random_bytes(uint8_t *out, size_t n) {
    const int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    size_t got = 0;
    while (got < n) {
        const ssize_t k = read(fd, out + got, n - got);
        if (k <= 0) break;
        got += (size_t)k;
    }
    close(fd);
    return got == n;
}

// The key of this process's environment. Returns "" and leaves key empty when none is set; "" and a key when one is; an
// error's text otherwise (the caller stops with it: a key that was asked for and cannot be used is not skipped).
inline std::string load(std::vector<uint8_t> &key) {
    key.clear();
    const char *k = getenv("STBL_CLUSTER_KEY"), *f = getenv("STBL_CLUSTER_KEY_FILE");
    const bool hk = k && k[0], hf = f && f[0];
    if (!hk && !hf) return "";
    if (hk && hf) return "STBL_CLUSTER_KEY and STBL_CLUSTER_KEY_FILE are both set: set one";
    if (hk) {
        key.assign((const uint8_t *)k, (const uint8_t *)k + strlen(k));
    } else {
        const int fd = open(f, O_RDONLY | O_CLOEXEC);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) {
            if (fd >= 0) close(fd);
            return std::string("STBL_CLUSTER_KEY_FILE: cannot read ") + f;
        }
        if (!S_ISREG(st.st_mode) || (st.st_mode & 077)) {
            close(fd);
            return std::string("STBL_CLUSTER_KEY_FILE: ") + f + " must be a regular file that only its owner can read (chmod 600)";
        }
        key.resize(kMaxKey + 1);
        size_t got = 0;
        for (ssize_t n; got < key.size() && (n = read(fd, key.data() + got, key.size() - got)) > 0;) got += (size_t)n;
        close(fd);
        key.resize(got);
        while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' ' || key.back() == '\t')) key.pop_back();
    }
    const char *name = hk ? "STBL_CLUSTER_KEY" : "STBL_CLUSTER_KEY_FILE";
    if (key.size() < kMinKey || key.size() > kMaxKey) {
        const size_t n = key.size();
        key.clear();
        return std::string(name) + ": the key has " + std::to_string(n) + " bytes; it must have " + std::to_string(kMinKey) + " to " +
               std::to_string(kMaxKey) + " (for example: head -c 32 /dev/urandom | base64)";
    }
    return "";
}

}  // namespace stblkey
