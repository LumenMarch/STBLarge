// The derived-store converters' ordered writes (stbl/entconv.cpp; the x64 converter entxconv.cpp carries the same file). The coding
// threads hand each coded piece to a bounded reorder buffer by its number; one writer thread writes them out in number order, which
// is file-offset order, so a layer file goes onto the drive in order (16 threads writing at once left it scattered: neighbouring
// pieces physically adjacent 0.80-0.88 against 0.98-1.00 written in order, and read 3%-10% slower; measured on one DGX Spark's SSD).
// Pieces are numbered 0..n-1 in a batch; a coder asks for piece k's buffer with room(k) (it waits while k is `slots` or more
// ahead of the writer), puts the bytes there and calls put(k, offset, length); a length of 0 writes nothing (a piece given up).
// Every number of a batch must be put once, or end() waits forever. Host only, header only.
#pragma once
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace owrite {

class Writer {
   public:
    // slots buffers of cap bytes each (4 KiB aligned; a piece's bytes as written, at most cap)
    Writer(size_t slots, size_t cap) : S(slots ? slots : 1), cap_(cap), buf(S, nullptr), off(S), len(S), ready(S, 0) {
        for (auto &b : buf)
            if (posix_memalign((void **)&b, 4096, cap_)) b = nullptr;
    }
    ~Writer() {
        if (th.joinable()) th.join();
        for (auto b : buf) free(b);
    }
    Writer(const Writer &) = delete;
    bool ok_alloc() const {
        for (auto b : buf)
            if (!b) return false;
        return true;
    }
    size_t slots() const { return S; }
    size_t cap() const { return cap_; }

    // a batch: pieces 0..n-1 to fd
    void begin(int fd, size_t n) {
        fd_ = fd, n_ = n, next = 0, failed = false;
        th = std::thread([this] { loop(); });
    }
    uint8_t *room(size_t k) {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> g(m);
        if (k >= next + S) {
            cv_room.wait(g, [&] { return k < next + S; });
            t_room += secs(t0);
        }
        return buf[k % S];
    }
    void put(size_t k, uint64_t o, uint64_t l) {
        {
            std::lock_guard<std::mutex> g(m);
            const size_t s = k % S;
            off[s] = o, len[s] = l, ready[s] = 1;
        }
        cv_ready.notify_one();
    }
    // waits for the batch's last write; false when a write failed (errno then the write's)
    bool end() {
        th.join();
        if (failed) errno = err;
        return !failed;
    }
    // totals over all batches: seconds the writer spent in pwrite, waiting for the next piece, and the coders waiting for room
    double t_write = 0, t_idle = 0, t_room = 0;
    uint64_t bytes = 0;

   private:
    static double secs(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    void loop() {
        for (size_t k = 0; k < n_; k++) {
            const size_t s = k % S;
            uint64_t o, l;
            {
                const auto t0 = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> g(m);
                if (!ready[s]) {
                    cv_ready.wait(g, [&] { return ready[s] != 0; });
                    t_idle += secs(t0);
                }
                o = off[s], l = len[s];
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (uint64_t done = 0; !failed && done < l;) {
                const ssize_t r = pwrite(fd_, buf[s] + done, l - done, (off_t)(o + done));
                if (r <= 0) failed = true, err = r < 0 ? errno : EIO;
                else done += (uint64_t)r;
            }
            t_write += secs(t0), bytes += l;
            {
                std::lock_guard<std::mutex> g(m);
                ready[s] = 0, next = k + 1;
            }
            cv_room.notify_all();
        }
    }
    const size_t S, cap_;
    std::vector<uint8_t *> buf;
    std::vector<uint64_t> off, len;
    std::vector<char> ready;
    std::mutex m;
    std::condition_variable cv_room, cv_ready;
    std::thread th;
    int fd_ = -1, err = 0;
    size_t n_ = 0, next = 0;
    bool failed = false;
};

}  // namespace owrite
