// The resident weights' copies from the checkpoint into device memory (core/upload_stage.cpp, a compile unit of its own linked
// last). STBL_UPLOAD_STAGE unset or empty, or a value whose atoi is neither 0 nor 2: the bytes are read from the shard's descriptor
// (pread) into a pinned stage and copied from there, so the driver never copies from the shard's file mapping; atoi 2: the same
// through a pageable (malloc) stage; atoi 0: copied from the mapping (cudaMemcpy).
// STBL_UPLOAD_LOG=1: on stderr, a line before each copy (what, bytes, dtype, shape, shard and offset, the way) and one after
// (milliseconds), and a line when a stage is freed.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "../safetensors.h"

// Bytes [off, off + n) of shard `shard` of f to device memory at d (synchronous: done on return); `what` names them in the log.
// Throws on a failed read, a file shorter than off + n, or a failed copy.
void stbl_upload_range(void *d, const StDir &f, int shard, uint64_t off, uint64_t n, const char *what);
// Tensor t of f (t.nbytes bytes) to d: stbl_upload_range, logged by its name, dtype and shape.
void stbl_upload_tensor(void *d, const StDir &f, const StTensor &t);
// Frees the stage (the next upload takes it again).
void stbl_upload_stage_free();
