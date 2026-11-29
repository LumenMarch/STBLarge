// Typed, non-owning views bound once at reader startup. No private native class is redefined across TUs.
#pragma once
#include "kc10_engine.h"
#include "gdec_api.h"
#include "ent_format.h"
#include <condition_variable>
#include <linux/io_uring.h>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#pragma GCC visibility push(hidden)
namespace kc13 {
struct Piece {
    uint8_t *dst, *sdst;
    const uint8_t *shost;
    int fd, layer, e;
    uint64_t off, bytes, soff, sbytes;
    bool nur, dir;
    void *request;
};
struct UrReq {
    void *native = nullptr;
    Piece pc{};
    std::atomic<int> *left = nullptr;
    const std::atomic<int> *fate = nullptr, *job_state = nullptr;
    const std::atomic<bool> *urgent = nullptr;
    bool dem = false, bg = false, counted = true;
};
struct GdecOrig { int shard; uint64_t w; };
bool next(stbl_model *, UrReq &);
void done(stbl_model *, const UrReq &, bool);
void drop(stbl_model *, const UrReq &, int);
void count_io(stbl_model *, const UrReq &, uint64_t);
void trace(stbl_model *, char, int, int);
void check_piece(stbl_model *, const Piece &);
bool demand_empty(stbl_model *);  // reader already holds the ring mutex
GdecOrig original(stbl_model *, size_t);
void bind_buffer(stbl_model *, size_t, uint8_t *&, cudaStream_t &, cudaEvent_t &, void *&);
struct EntFields {
    const std::vector<std::string> &paths;
    const std::vector<int16_t> &fd2file;
    const std::vector<int16_t> &cpus;
    const std::unique_ptr<std::vector<uint32_t>[]> &len;
    const std::vector<uint64_t> &dseg_at;
    const std::vector<uint32_t> &seg_nr;
    const std::vector<uint32_t> &seg_lgk;
    const uint64_t &stride;
    const uint64_t &experts;
    const bool &stats;
    const bool &prio;
    const int &items;
    const int &ntab;
    const uint32_t &S;
    ent::Table *const &tables;
    std::atomic<uint64_t> &n_raw;
    std::atomic<uint64_t> &n_bad;
    std::atomic<uint64_t> &n_dec;
    std::atomic<uint64_t> &n_late;
    std::atomic<uint64_t> &busy_ns;
    uint64_t (&hist)[2][4][24];
    uint64_t (&qlen)[64];
    uint64_t &full_polls;
    uint64_t &full_polls_all;
    uint64_t &full_wait;
};
struct StoreFields {
    void *const &dev;
    const int &sms;
    const int &hold;
    const int &mode;
    const int &aw_max;
    const double &bias;
    const double &tc;
    const double &tg1;
    const double &tgp;
    const bool &v4;
    const bool &aw_on;
    const bool &aw_auto;
    const bool &pf;
    const bool &p7;
    const int64_t &spin_ns;
    bool &off;
    bool &stop;
    GdecRoute &rt;
    GdecRoute4 &r4;
    GdecAwake &aw;
    GdecOvTest &ov;
    GdecQ &busy;
    std::thread * &th;
    std::mutex &mu;
    std::condition_variable &cv;
    std::atomic<int> &nq;
    std::atomic<uint64_t> &n_spin_sleep;
    std::atomic<uint64_t> &n_spin_hit;
    int &held;
    int &held_max;
    int &cpu_busy;
    int &nth;
    uint64_t &n_p7_fail;
    uint64_t &n_p7_raw;
    uint64_t &n_p7_pack;
    uint64_t &n_p7_gpu;
    uint64_t &n_launched;
    uint64_t &n_launches;
    uint64_t &n_fail;
    uint64_t &n_late;
    uint64_t &n_want;
    uint64_t &sum_want;
    uint64_t &n_bat_untracked;
    uint64_t &pf_need0;
    uint64_t &pf_unneeded;
    uint64_t &n_dem_gpu;
    uint64_t &n_dem_cpu;
    uint64_t &n_pf_cpu;
    uint64_t &n_pf_gpu;
    uint64_t &n_bat;
    uint64_t &bat_gpu;
    uint64_t &bat_all;
    uint64_t &cc_n;
    uint64_t (&rej)[7];
    uint64_t (&hist)[9][24];
    uint64_t (&h3)[7][24];
    uint64_t (&n_route)[3][3];
    uint64_t (&pf_late)[3];
    uint64_t (&pf_early)[3];
    int64_t &t_busy;
    int64_t &t_want;
    int64_t &t_ov;
    int64_t &ov_unknown;
    int64_t &ov_idle;
    int64_t &ov_busy;
    double &ov_pen_ms;
    double &ov_kernel_ms;
    const uint32_t (&p7_rows)[6];
    const uint64_t (&p7_ecap)[6];
};
struct RingFields {
    const int &fd;
    const int &depth;
    const int &cpu;
    const int &spin;
    const int &nur_buf;
    const bool &fixed;
    bool &stop;
    const unsigned &sq_n;
    unsigned *const &sq_tail;
    unsigned *const &sq_mask;
    unsigned *const &sq_arr;
    unsigned *const &cq_head;
    unsigned *const &cq_tail;
    unsigned *const &cq_mask;
    io_uring_sqe *const &sqes;
    io_uring_cqe *const &cqes;
    std::mutex &mu;
    std::condition_variable &cv;
    int &pf_busy;
    int &bg_busy;
};
struct ModelFields {
    const bool &direct;
    const bool &capturing;
    const int &pf_defer;
    const uint64_t &dio_align;
    cudaStream_t const &st;
    cudaEvent_t const &idle_ev;
    std::atomic<int> &gpu_wait;
    uint64_t &pf_staged;
    uint64_t &pf_unused;
    uint64_t &pf_idle_copied;
    const std::vector<std::pair<uint8_t *, size_t>> &nur_chunk;
    const std::unordered_map<int,int> &cc_fd;
    const std::vector<int> &rfd;
    std::atomic<uint64_t> &cc_n;
    std::atomic<uint64_t> &cc_bad;
};
void run(stbl_model *, Landing &, EntFields, StoreFields, RingFields, ModelFields, size_t buffers);
} // namespace kc13
#pragma GCC visibility pop
