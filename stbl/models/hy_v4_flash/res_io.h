// STBL_F12_RES's reading and checks (res_io.cpp): the manifest, the blocks, the sample check. Its own compile unit (stbl/Makefile's
// RECIPE_HOST), so that the switch's state, containers and strings stay out of model.cu: the load (load.cu's hy_res_*) passes it
// pointers and C strings, builds no std::string and calls no std template of its own. On failure a function fills err with
// "STBL_F12_RES: <dir>: <why>".
#pragma once
#include <stdint.h>

#include <string>
#include <vector>

struct HyResIo;
struct StDir;
struct stbl_model;
struct HyResMat {  // a manifest matrix found for the load
    int idx;
    int rows, k;
    uint64_t bytes, esc;  // its block's bytes and escapes
};

// The checkpoint's identity lines of dir's manifest: core/derived_store.cu's derived_identity (inside model.cu, so the load hands
// it over as this function), its result returned into the caller's object.
typedef std::vector<std::string> (*HyResIdentity)(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag);

// The STBL_F12_RES directory (sw: the switch's value, "1" for the checkpoint's path + ".f12res", else the directory) checked against
// the checkpoint f of m: its manifest after the identity, as a whole, and res.bin opened. scout_q4: STBL_HY_SCOUT_Q4 is set (its
// MXFP4 copies are made from the BF16 matrices: refused). nullptr and err on failure.
HyResIo *hy_res_io_open(const char *sw, const StDir *f, int scout_q4, const stbl_model *m, HyResIdentity identity, char *err, int n);
// STBL_F12_RES not set (the default): "1" when the directory beside the checkpoint f (its path + ".f12res") has res.manifest, else
// nullptr, its off line printed; nullptr too, its off line naming the switch, when STBL_HY_SCOUT_Q4 is set (refused with it).
const char *hy_res_io_auto(const StDir *f);
// STBL_F12 not set (the default, at LoadStep::kConfig): set to the directory beside the checkpoint f (its path + ".f12") when it has
// f12.manifest and STBL_ENT is not set (else its off line printed, naming STBL_ENT when that is why). Set (0, 1 or a directory): nothing.
void hy_res_io_f12_auto(const StDir *f);
// The tensor name + ".weight" of f the load takes (rows x k): 1 = in the manifest (x filled), 0 = on a skip line (the load takes it
// BF16), -1 = neither or not the very tensor (BF16 of that shape, its shard and offset).
int hy_res_io_find(HyResIo *r, const StDir *f, const char *name, int rows, int k, HyResMat *x, char *err, int n);
// x's block read, its row records and CRC32C checked; valid until the next call. NULL on failure.
const void *hy_res_io_read(HyResIo *r, const HyResMat *x, char *err, int n);
// After the layers: every manifest matrix taken; then STBL_F12_RES_SAMPLE (default 4) picks of a random matrix, each decoded and
// compared with f's bytes (dropped from the process and the page cache after); then the log line. 1 = ok.
int hy_res_io_close(HyResIo *r, const StDir *f, char *err, int n);
// Closes res.bin and frees r (nullptr: nothing).
void hy_res_io_free(HyResIo *r);
// A failed CUDA call: throws std::runtime_error("<call>: <why>"), CK's exception, its string built here.
[[noreturn]] void hy_res_io_cuda_error(const char *call, const char *why);

// CK (stbl/model.cu) for the switch's code in model.cu (load.cu's hy_res_*, res_copy.cu, res_copy_pf.cu): the same check and
// exception, without CK's std::string in model.cu.
#define HY_RES_CK(x)                                                         \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) hy_res_io_cuda_error(#x, cudaGetErrorString(e_)); \
    } while (0)

// The first batch of the rest (models/hy_v4_flash/res2_copy.cu: the shared expert, the latent projections, q_a / kv_a, Engram, layer 0's
// gate / up and the draft head's GEMV matrices), appended after the functions above:
// 1 = the manifest names the tensor name + ".weight" (a mat or a skip line; hy_res_io_find takes it), else 0 (the load takes it BF16).
int hy_res_io_has(const HyResIo *r, const char *name);
// The manifest's matrices (mat and skip lines) whose tensor name starts with prefix.
int hy_res_io_part_n(const HyResIo *r, const char *prefix);
// hy_res_io_close for a part of the manifest: in = 1 the matrices whose name starts with prefix (the draft head's, after its load),
// in = 0 the others (after the layers; the draft head's are left to its load, which does not run without STBL_DSPARK). Every one
// of the part taken; STBL_F12_RES_SAMPLE picks among the part's, decoded and compared with f's bytes; its log line (in = 0 the
// same line as hy_res_io_close's, ending with the count of the draft head's). 1 = ok.
int hy_res_io_close_part(HyResIo *r, const StDir *f, const char *prefix, int in, char *err, int n);
