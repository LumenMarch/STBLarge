// hostcheck stub of the Linux io_uring UAPI header (field names only)
#pragma once
#include <stdint.h>
struct io_sqring_offsets { uint32_t head, tail, ring_mask, ring_entries, flags, dropped, array, resv1; uint64_t resv2; };
struct io_cqring_offsets { uint32_t head, tail, ring_mask, ring_entries, overflow, cqes, flags, resv1; uint64_t resv2; };
struct io_uring_params { uint32_t sq_entries, cq_entries, flags, sq_thread_cpu, sq_thread_idle, features, wq_fd, resv[3];
                         io_sqring_offsets sq_off; io_cqring_offsets cq_off; };
struct io_uring_sqe { uint8_t opcode, flags; uint16_t ioprio; int32_t fd; uint64_t off; uint64_t addr; uint32_t len;
                      uint32_t rw_flags; uint64_t user_data; uint16_t buf_index; uint16_t personality; int32_t splice_fd_in; uint64_t __pad2[2]; };
struct io_uring_cqe { uint64_t user_data; int32_t res; uint32_t flags; };
enum { IORING_OP_READ = 22, IORING_OP_READ_FIXED = 4, IORING_ENTER_GETEVENTS = 1, IORING_REGISTER_BUFFERS = 0 };
#define IORING_OFF_SQ_RING 0ULL
#define IORING_OFF_CQ_RING 0x8000000ULL
#define IORING_OFF_SQES 0x10000000ULL
#define __NR_io_uring_setup 425
#define __NR_io_uring_enter 426
#define __NR_io_uring_register 427
