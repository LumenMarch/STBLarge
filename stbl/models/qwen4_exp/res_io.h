// Qwen3.8-Flash-Next's STBL_F12_RES reading and checks (res_io.cpp; GLM-5.3-Flash's models/glm5_next/res_io.* renamed, its STBL_ENT
// and switch defaults left out): the manifest, the blocks, the sample check. Its own compile unit (stbl/Makefile's QW_LAST), so
// that the switch's state, containers and strings stay out of model.cu: the load (load.cu's qw_res_*) passes it pointers and C
// strings (the switch's device uploads are load.cu's). On failure a function fills err with "STBL_F12_RES: <dir>: <why>".
#pragma once
#include <stdint.h>

#include <string>
#include <vector>

struct QwResIo;
struct StDir;
struct stbl_model;
struct QwResMat {  // a manifest matrix found for the load
    int idx;
    int rows, k;
    uint64_t bytes, esc;  // its block's bytes and escapes
};

// The checkpoint's identity lines of dir's manifest: core/derived_store.cu's derived_identity (inside model.cu, so the load hands
// it over as this function), its result returned into the caller's object.
typedef std::vector<std::string> (*QwResIdentity)(const stbl_model *m, const std::string &ckpt, const std::string &dir, std::string *tag);

// The STBL_F12_RES directory (sw: the switch's value, "1" for the checkpoint's path + ".f12res", else the directory) checked against
// the checkpoint f of m: its manifest after the identity, as a whole, and res.bin opened. nullptr and err on failure.
QwResIo *qw_res_io_open(const char *sw, const StDir *f, const stbl_model *m, QwResIdentity identity, char *err, int n, int f11 = 0);
// STBL_F12_RES not set (the default): "1" when the directory beside the checkpoint f (its path + ".f12res") has res.manifest, else
// nullptr, its off line printed.
const char *qw_res_io_auto(const StDir *f);
// STBL_F12 not set (the BF16 checkpoint's default, at LoadStep::kConfig): 1 and dir (n bytes) = the directory beside the checkpoint f
// (its path + ".f12") when it has f12.manifest and STBL_ENT is not set; else 0, its off line printed (naming STBL_ENT when that is why).
int qw_res_io_f12_auto(const StDir *f, char *dir, int n);
// STBL_F11 and STBL_F12 both not set (the BF16 checkpoint's default, at LoadStep::kConfig): 1 and dir (n bytes) = the directory
// beside the checkpoint f (its path + ".f11") when it has f11.manifest and STBL_ENT is not set, its line printed; 0 when it has none
// (nothing printed), or with its off line (STBL_ENT set, the path too long).
int qw_res_io_f11x_auto(const StDir *f, char *dir, int n);
// The tensor name + ".weight" of f the load takes (rows x k): 1 = in the manifest (x filled), 0 = on a skip line (the load takes it
// BF16), -1 = neither or not the very tensor (BF16 of that shape, its shard and offset).
// f11: the STBL_F11_RES directory (".f11res"; F11 blocks, core/f11_format.h) in place of STBL_F12_RES's wv12 one.
int qw_res_io_is_f11(const QwResIo *r);
uint64_t qw_res_io_max_vals(const QwResIo *r);  // the most values of a block qw_res_io_read gave
int qw_res_io_find(QwResIo *r, const StDir *f, const char *name, int rows, int k, QwResMat *x, char *err, int n);
// x's block read, its row records and CRC32C checked; valid until the next call. NULL on failure.
const void *qw_res_io_read(QwResIo *r, const QwResMat *x, char *err, int n);
// After the layers: every manifest matrix taken; then STBL_F12_RES_SAMPLE (default 4) picks of a random matrix, each decoded and
// compared with f's bytes (dropped from the process and the page cache after); then the log line. 1 = ok.
int qw_res_io_close(QwResIo *r, const StDir *f, char *err, int n);
// Closes res.bin and frees r (nullptr: nothing).
void qw_res_io_free(QwResIo *r);
// A refusal of the switch's code in model.cu (why: an err these functions filled, "STBL_F12_RES: <dir>: <why>"): throws
// std::runtime_error(why), its string built here.
[[noreturn]] void qw_res_io_error(const char *why);
// A tensor the load takes in its BF16 form though the manifest may have its block (a switch's: STBL_QW_GR_BF16): checked as
// qw_res_io_find checks it, the block not read; it counts as taken, and the log line counts it apart from the wv12 matrices.
// 1 = a manifest matrix passed, 0 = on a skip line, -1 = neither or not the very tensor.
int qw_res_io_pass(QwResIo *r, const StDir *f, const char *name, int rows, int k, char *err, int n);
// STBL_F11_RES and STBL_F12_RES both not set (the BF16 checkpoint's default): "1" when the directory beside the checkpoint f (its
// path + ".f11res") has res.manifest, its line printed; else nullptr, its off line printed.
const char *qw_res_io_f11_auto(const StDir *f);
