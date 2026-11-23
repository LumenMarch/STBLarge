// Aggregate O_DIRECT read throughput for expert-sized random regions: threads x pread vs one io_uring.
//
// usage: bench_read FILE [seconds [PIECE_MIB DEPTH]]   (reads only; run alone on the machine so nothing else uses the SSD;
//        with PIECE_MIB DEPTH only that io_uring configuration)
// Each read job is a random 4 KiB-aligned region of 6,266,880 bytes (one expert part: gate, up or down)
// read in pieces of P bytes. pread: T threads each read pieces back to back. io_uring: one thread keeps
// QD pieces in flight with registered buffers (IORING_OP_READ_FIXED). Prints GB/s per configuration.
#define _GNU_SOURCE
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#ifndef REGION  // -DREGION=<bytes>: another model's expert segment (Hy4-flash: 9437184 gate_up, 4718592 down)
#define REGION 6266880ull
#endif
#define ALIGN 4096ull

static int fd;
static uint64_t fsize;
static double secs = 3;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t rnd(uint64_t *s) {
    *s ^= *s << 13, *s ^= *s >> 7, *s ^= *s << 17;
    return *s;
}

static uint64_t region(uint64_t *s) { return rnd(s) % ((fsize - 2 * REGION) / ALIGN) * ALIGN; }

struct targ {
    uint64_t piece, bytes, seed;
    double stop;
};

static void *pread_worker(void *p) {
    struct targ *a = p;
    void *buf;
    if (posix_memalign(&buf, ALIGN, a->piece)) exit(1);
    while (now() < a->stop) {
        const uint64_t off = region(&a->seed);
        for (uint64_t i = 0; i < REGION; i += a->piece) {
            const uint64_t n = (REGION - i < a->piece ? REGION - i : a->piece + ALIGN - 1) / ALIGN * ALIGN;
            if (pread(fd, buf, n, off + i) < 0) exit(2);
            a->bytes += n;
        }
    }
    free(buf);
    return NULL;
}

static double run_pread(int threads, uint64_t piece) {
    pthread_t th[64];
    struct targ a[64];
    const double t0 = now();
    for (int t = 0; t < threads; t++) {
        a[t] = (struct targ){piece, 0, 0x9e3779b97f4a7c15ull * (t + 1), t0 + secs};
        pthread_create(&th[t], NULL, pread_worker, &a[t]);
    }
    uint64_t bytes = 0;
    for (int t = 0; t < threads; t++) pthread_join(th[t], NULL), bytes += a[t].bytes;
    return bytes / (now() - t0) / 1e9;
}

static double run_uring(int qd, uint64_t piece) {
    struct io_uring_params pr;
    memset(&pr, 0, sizeof pr);
    const int rfd = syscall(__NR_io_uring_setup, qd, &pr);
    if (rfd < 0) { perror("io_uring_setup"); exit(3); }
    uint8_t *sq = mmap(0, pr.sq_off.array + pr.sq_entries * 4, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    uint8_t *cq = mmap(0, pr.cq_off.cqes + pr.cq_entries * sizeof(struct io_uring_cqe), PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
    struct io_uring_sqe *sqes = mmap(0, pr.sq_entries * sizeof(struct io_uring_sqe), PROT_READ | PROT_WRITE,
                                     MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
    unsigned *sq_tail = (unsigned *)(sq + pr.sq_off.tail), *sq_mask = (unsigned *)(sq + pr.sq_off.ring_mask);
    unsigned *sq_arr = (unsigned *)(sq + pr.sq_off.array);
    unsigned *cq_head = (unsigned *)(cq + pr.cq_off.head), *cq_tail = (unsigned *)(cq + pr.cq_off.tail);
    unsigned *cq_mask = (unsigned *)(cq + pr.cq_off.ring_mask);
    struct io_uring_cqe *cqes = (struct io_uring_cqe *)(cq + pr.cq_off.cqes);
    struct iovec *iov = calloc(qd, sizeof *iov);
    for (int i = 0; i < qd; i++) {
        if (posix_memalign(&iov[i].iov_base, ALIGN, piece + ALIGN)) exit(1);
        iov[i].iov_len = piece + ALIGN;
    }
    if (syscall(__NR_io_uring_register, rfd, IORING_REGISTER_BUFFERS, iov, qd) < 0) { perror("register"); exit(4); }
    uint64_t seed = 0x1234567ull, off = region(&seed), at = 0, bytes = 0;
    const double t0 = now(), stop = t0 + secs;
    int inflight = 0;
    int *free_buf = malloc(qd * sizeof(int)), nfree = qd;
    for (int i = 0; i < qd; i++) free_buf[i] = i;
    for (;;) {
        unsigned tail = *sq_tail, queued = 0;
        while (nfree && now() < stop) {
            if (at >= REGION) off = region(&seed), at = 0;
            const uint64_t n = (REGION - at < piece ? REGION - at : piece + ALIGN - 1) / ALIGN * ALIGN;
            const int b = free_buf[--nfree];
            struct io_uring_sqe *e = &sqes[tail & *sq_mask];
            memset(e, 0, sizeof *e);
            e->opcode = IORING_OP_READ_FIXED, e->fd = fd, e->off = off + at, e->addr = (uint64_t)iov[b].iov_base;
            e->len = n, e->buf_index = b, e->user_data = (uint64_t)b << 32 | n;
            sq_arr[tail & *sq_mask] = tail & *sq_mask;
            tail++, queued++, at += piece;
        }
        __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
        inflight += queued;
        if (!inflight) break;
        if (syscall(__NR_io_uring_enter, rfd, queued, 1, IORING_ENTER_GETEVENTS, NULL, 0) < 0) { perror("enter"); exit(5); }
        unsigned head = *cq_head;
        while (head != __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE)) {
            struct io_uring_cqe *c = &cqes[head & *cq_mask];
            if (c->res < 0) { fprintf(stderr, "read: %s\n", strerror(-c->res)); exit(6); }
            bytes += c->res, free_buf[nfree++] = (int)(c->user_data >> 32), inflight--, head++;
        }
        __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
    }
    const double gbs = bytes / (now() - t0) / 1e9;
    close(rfd);
    return gbs;
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: bench_read FILE [seconds]\n"), 1;
    if (argc > 2) secs = atof(argv[2]);
    fd = open(argv[1], O_RDONLY | O_DIRECT);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) return perror(argv[1]), 1;
    fsize = st.st_size;
    if (argc > 4) {  // one io_uring configuration: PIECE_MIB DEPTH (the engine's: 2 16)
        const uint64_t piece = (uint64_t)(atof(argv[3]) * 1048576);
        printf("io_uring piece %5.2f MiB  depth   %2d: %6.2f GB/s\n", piece / 1048576.0, atoi(argv[4]), run_uring(atoi(argv[4]), piece));
        return 0;
    }
    const uint64_t pieces[] = {512 << 10, 1 << 20, 2 << 20, 4 << 20, REGION};
    for (int p = 0; p < 5; p++) {
        for (int t = 4; t <= 24; t += t < 8 ? 4 : t < 16 ? 4 : 8)
            printf("pread    piece %5.2f MiB  threads %2d: %6.2f GB/s\n", pieces[p] / 1048576.0, t, run_pread(t, pieces[p])), fflush(stdout);
        for (int q = 8; q <= 64; q *= 2)
            printf("io_uring piece %5.2f MiB  depth   %2d: %6.2f GB/s\n", pieces[p] / 1048576.0, q, run_uring(q, pieces[p])), fflush(stdout);
    }
    return 0;
}
