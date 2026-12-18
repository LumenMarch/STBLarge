// STBL_GDEC: the C functions of its own compile units, linked last: stbl/gdec.cu (the GPU side) and stbl/gdec_cpu.cpp (the x64
// layout on the CPU, core/entx_format.h, built by the host compiler as stbl/ent_decode.cpp). core/gdec_store.cu calls them.
// Included at file scope.
#pragma once
#include <stdarg.h>
#include <stdint.h>

#include <atomic>

struct GdecTest {  // stbl_gdec_selftest's numbers: per block shape (threads, SMs a launch), the ms of a launch of 1 and of kl pieces
    int nshape, pick, pieces, kl;
    int tpb[9], sms[9];
    double t1[9], tl[9];
};

// The third version (STBL_GDEC=1; STBL_GDEC_PF=0 goes back to the second's split): every coded piece read goes to the CPU, to the
// GPU while the main stream is idle, or to the GPU beside the compute, by stbl_gdec_route's estimate of when it lands and when it
// is needed. Its numbers come from the load's self-tests and from online estimates of what the pieces took.
struct GdecOvTest {  // the self-test's overlap part: per SM count, decode launches beside a GEMV-like probe on the highest priority stream
    int n, pick;
    int sms[4];
    double to1[4], top[4], d[4], tail[4];  // ms: a launch of 1 piece, a piece more (kl / kl); the probe's extra time / the decodes'
                                           // kernel time; the decodes past the probe's end (ms; > 0: part of them not beside it)
    double probe_ms;                       // the probe's run alone (ms)
};

struct GdecEst {  // an online mean and mean absolute deviation (as TCP's round-trip estimate: gains 1/8 and 1/4)
    double m, d;
    uint64_t n;
};

struct GdecRoute {  // stbl_gdec_route's state
    double tg1, tgp, to1, top, dov, bias;  // ms (the self-tests); dov: the compute's delay per ms of an overlapped decode kernel
    double t_item;                         // ms a CPU work item (the caller's: the decode threads' core time / work items queued)
    int nth;                               // decode threads
    GdecEst wc, ri, ro, slack;  // CPU read -> landed past its queue (ms); GPU idle / overlap measured / estimated; prefetch read -> routed
};

struct GdecAsk {  // a piece read
    int cls;     // 0 demand, 1 a prefetch piece its layer had routed when read, 2 another prefetch piece
    int idle;    // the main stream: 1 idle, 0 busy, -1 not asked
    int gpu_ok;  // the GPU may take it (held below the cap, scales, header, the path not off)
    int ahead;   // CPU work items ahead of it
    int held;    // pieces the GPU holds
};

struct GdecPick {  // stbl_gdec_route's answer
    int dest;                                // 0 CPU, 1 GPU while the main stream is idle, 2 GPU beside the compute
    double need, lc, lg, pen, base, qms;     // ms: needed in; CPU / GPU landing (with the deviation); the overlap's cost to the compute;
                                             // the GPU's estimate before its ratio; the CPU's queue part
};

// The fourth version (STBL_GDEC=1; STBL_GDEC_SPLIT=3 goes back to the third's split): the landings by online quantiles, prefetch
// pieces and pieces read while the main stream is busy to the CPU unless the GPU lands them earlier, some decode threads awake.
struct GdecQ {  // online p10 / p50 / p90 (stochastic approximation, the step scaled by the spread s: an O(1) update)
    double q10, q50, q90, s;
    uint64_t n;
};

struct GdecRoute4 {  // stbl_gdec_route4's state
    double tg1, tgp, to1, top, dov, bias;  // as GdecRoute's
    double t_item;                         // ms a CPU work item (the caller's)
    int nth;                               // decode threads
    int ov;                                // STBL_GDEC_OV: 1 the GPU beside the compute may take pieces (0: the CPU takes them)
    double cpu_min, share;                 // STBL_GDEC_CPU_MIN; the CPU's sliding share of the pieces the GPU could take
    GdecQ wc, ri, ro, slack;               // as GdecRoute's estimates, by quantiles
};

struct GdecAwake {  // STBL_GDEC_AWAKE: decode threads that wait for work awake (stbl_gdec_awake_wait) instead of on the condition
    std::atomic<int> *nq;                   // the queued work items (GdecStore::nq)
    std::atomic<int> want{0}, slots{0}, stop{0}, nwait{0};  // awake threads wanted; slots handed out; stop; threads waiting
    std::atomic<uint64_t> ns{0}, hit{0}, back{0};          // ns awake waiting; waits that got work; waits left as not wanted
    int wfe = 1;                                            // ldaxr + wfe (else yield)
};

extern "C" {
// stbl/gdec_cpu.cpp
double stbl_gdec_wake_us(int cpu, int rounds);  // a sleeping thread on cpu (-1: not pinned): notify -> running, the median (us; 0: none)
int stbl_gdec_awake_role(GdecAwake *a);         // 1: the calling decode thread is one of the awake ones now
void stbl_gdec_awake_wait(GdecAwake *a);        // waits awake until work is queued, stop, or the thread is no longer wanted awake
double stbl_gdec_awake_us(int cpu, int wfe, int rounds);  // an awake waiter on cpu: write -> running, the median (us; 0: none)
void stbl_gdec_set_xdec(int on);                // STBL_GDEC_XDEC: stbl_entx_decode_units uses the variant decoder (core/entx_fast.h)
// stbl/gdec.cu: the fourth version's split
void stbl_gdec_route4(GdecRoute4 *r, const GdecAsk *a, GdecPick *p);
void stbl_gdec_q(GdecQ *q, double x);  // one more sample
// stbl/gdec.cu: the third version's split
void stbl_gdec_route(const GdecRoute *r, const GdecAsk *a, GdecPick *p);
void stbl_gdec_est(GdecEst *e, double x);  // one more sample
// stbl/gdec_cpu.cpp
int stbl_entx_header(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, void *hdr);  // entx::header into an ent::PieceHdr: 1 when one
void stbl_entx_decode_units(const uint8_t *piece, const void *hdr, const void *table, uint32_t S, uint32_t nr, int u0, int u1, uint8_t *out,
                            uint8_t *tmp);  // units u0 .. u1 - 1 (tmp: 64 Ki + 16 bytes)
int stbl_entx_decode(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, const void *tables, int ntables, uint8_t *out, uint8_t *tmp);
int stbl_entx_build_table(const uint8_t *len16, void *table);  // ent::build_table into an ent::Table: 1 when a code
uint32_t stbl_entx_crc32c(const void *p, uint64_t n);
uint32_t stbl_crc32c_update(uint32_t crc, const void *p, uint64_t n);
uint32_t stbl_p7c_tail_escapes(const uint8_t *piece, uint64_t bytes, uint32_t S, uint32_t lgk, const void *tables, int ntables, uint8_t *out,
                               uint8_t *tmp);  // STBL_GDEC_P7: a matrix's escapes from its last piece (~0u: not one)
uint32_t stbl_p7c_encode_piece(const uint8_t *fp8, int k, int nr, uint32_t esc0, uint8_t *codes, uint8_t *base, uint32_t *rowoff,
                               uint8_t *exc);                         // STBL_GDEC_P7: a piece stored as is, on the CPU
uint32_t stbl_p7c_count_piece(const uint8_t *fp8, int k, int nr);  // its escapes
void stbl_p7c_decode_rows(const uint8_t *codes, const uint8_t *base, const uint32_t *rowoff, const uint8_t *exc, int k, int nr,
                          uint8_t *out);  // STBL_GDEC_P7's cache check: p7::decode_rows
uint32_t stbl_p7c_through(const char *path, const uint32_t *len, uint64_t idx, uint64_t stride, const uint64_t *dseg_at, int ns,
                          const uint32_t *seg_lgk, uint32_t S, const void *tables, int ntables);  // STBL_GDEC_P7's load (~0u: failed)
int stbl_p7c_scan(int nfiles, const char *const *paths, int n, const int *fi, const uint64_t *off, const uint32_t *len, const uint8_t *lgk,
                  uint32_t S, const void *tables, int ntables, int threads, uint32_t *escapes);  // STBL_GDEC_P7's load scan (0, or -1 - i)
// stbl/gdec.cu
void *stbl_gdec_open(const void *tables, int ntab, int nstreams, char *err, int errn);  // tables: ntab ent::Table; nullptr on failure
const uint8_t *stbl_gdec_devptr(const void *host);                                       // pinned host memory's device address, or nullptr
void stbl_gdec_info(void *ctx, int *nsm, int *tpb, int *sms, int *nstreams);
int stbl_gdec_k7(void *ctx, int *regs);  // STBL_GDEC_P7's GPU decode: threads a block (registers a thread in *regs)
int stbl_gdec_selftest(void *ctx, int n, const char *const *paths, const uint64_t *offs, const uint32_t *lens, const uint32_t *nr, const uint32_t *lgk,
                       int kl, int tpb, int sms, GdecTest *t, int ov, int ov_sms, GdecOvTest *o, char *err,
                       int errn);  // 1: the shape picked (t; ov: the overlap's SM count too, o), 0 on failure
int stbl_gdec_launch(void *ctx, int n, const uint8_t *const *in, uint8_t *const *out, const uint32_t *table, const uint8_t *lgk, int ov,
                     void **stream);  // a cudaError_t; ov: the overlap's SM count; *stream: the decode stream it went on
int stbl_gdec_launch7(void *ctx, int n, const uint8_t *const *in, const uint8_t *const *fp8, uint8_t *const *mb, const uint32_t *table,
                      const uint8_t *lgk, const uint32_t *v0, const uint32_t *rows, int ov, void *on, int sms, void **stream);  // STBL_GDEC_P7
void stbl_gdec_close(void *ctx);
}
