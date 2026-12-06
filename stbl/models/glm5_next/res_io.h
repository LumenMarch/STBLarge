// GLM-5.3-Flash's STBL_F12_RES reading and checks (res_io.cpp; Hy4-flash's models/hy_v4_flash/res_io.* renamed, its STBL_HY_SCOUT_Q4
// refusal left out): the manifest, the blocks, the sample check. Its own compile unit (stbl/Makefile's
// RECIPE_HOST), so that the switch's state, containers and strings stay out of model.cu: the load (load.cu's glm_res_*) passes it
// pointers and C strings, builds no std::string and calls no std template of its own. On failure a function fills err with
// "STBL_F12_RES: <dir>: <why>".
#pragma once
#include <stdint.h>

#include <string>
#include <vector>

struct GlmResIo;
struct StDir;
struct stbl_model;
struct GlmResMat {  // a manifest matrix found for the load
    int idx;
    int rows, k;
    uint64_t bytes, esc;  // its block's bytes and escapes
};

// The checkpoint's identity lines of dir's manifest: core/derived_store.cu's derived_identity (inside model.cu, so the load hands
// it over as this function), its result returned into the caller's object.
typedef std::vector<std::string> (*GlmResIdentity)(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag);

// The STBL_F12_RES directory (sw: the switch's value, "1" for the checkpoint's path + ".f12res", else the directory) checked against
// the checkpoint f of m: its manifest after the identity, as a whole, and res.bin opened. nullptr and err on failure.
GlmResIo *glm_res_io_open(const char *sw, const StDir *f, const stbl_model *m, GlmResIdentity identity, char *err, int n);
// STBL_F12_RES not set (the default): "1" when the directory beside the checkpoint f (its path + ".f12res") has res.manifest, else
// nullptr, its off line printed.
const char *glm_res_io_auto(const StDir *f);
// STBL_ENT not set (the default, at LoadStep::kConfig): set to the directory beside the checkpoint f that has its manifest, the x64
// copy (its path + ".entx64": entx.manifest and no ent.manifest) before the .ent copy (its path + ".ent": ent.manifest); neither:
// its off line printed. A switch set that the copy refuses (STBL_F12, STBL_URING=0, STBL_DIRECT_SLOT, STBL_PF_PIECE not 2 MiB,
// STBL_PF_DEFER > 0; STBL_NURSERY with the x64 copy's 7-bit cache on): not set either, its off line naming the switch. Set (0, 1 or a directory): nothing.
void glm_res_io_ent_auto(const StDir *f);
// At LoadStep::kConfig, after glm_res_io_ent_auto: the core's STBL_EVICT_PHASE (core/evict_scan.cu) and STBL_HEAD_ROWS (model.cu
// head_rows_open) not set: set to 1 (on) before the load reads them. STBL_HEAD_ROWS stays off where the output head is not screened
// (no draft head and STBL_HEAD_SCREEN not set), and with its off line where a switch set refuses it (STBL_HEAD_SCREEN=0,
// STBL_DS_HEAD8=0 with the draft head). Set (0 included): nothing. STBL_GDEC_BIAS (core/gdec_store.cu) not set: set to 0 with
// its line (the recipe's default); set: nothing. STBL_PF_XBATCH (kc10_xbatch.cu) not set: 1 with its line; set: nothing. STBL_PF_STRIDED (prefill_strided.cu): 2, STBL_PF_FP8GEMM (pf_fp8gemm.cu): 1, the same way.
void glm_res_io_switch_auto();
// The tensor name + ".weight" of f the load takes (rows x k): 1 = in the manifest (x filled), 0 = on a skip line (the load takes it
// BF16), -1 = neither or not the very tensor (BF16 of that shape, its shard and offset).
int glm_res_io_find(GlmResIo *r, const StDir *f, const char *name, int rows, int k, GlmResMat *x, char *err, int n);
// x's block read, its row records and CRC32C checked; valid until the next call. NULL on failure.
const void *glm_res_io_read(GlmResIo *r, const GlmResMat *x, char *err, int n);
// After the layers: every manifest matrix taken; then STBL_F12_RES_SAMPLE (default 4) picks of a random matrix, each decoded and
// compared with f's bytes (dropped from the process and the page cache after); then the log line. 1 = ok.
int glm_res_io_close(GlmResIo *r, const StDir *f, char *err, int n);
// Closes res.bin and frees r (nullptr: nothing).
void glm_res_io_free(GlmResIo *r);
// A failed CUDA call: throws std::runtime_error("<call>: <why>"), CK's exception, its string built here.
[[noreturn]] void glm_res_io_cuda_error(const char *call, const char *why);
// A refusal of the switch's code in model.cu: throws std::runtime_error("STBL_F12_RES: <why>"), its string built here.
[[noreturn]] void glm_res_io_error(const char *why);

// CK (stbl/model.cu) for the switch's code in model.cu (load.cu's glm_res_*, res_copy.cu, res_copy_pf.cu): the same check and
// exception, without CK's std::string in model.cu.
#define GLM_RES_CK(x)                                                         \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) glm_res_io_cuda_error(#x, cudaGetErrorString(e_)); \
    } while (0)
