// Session state save / restore and the expert cache manifest (stbl.h: stbl_state_*, stbl_cache_*), included at the end of
// model.cu.
//
// A sequence's state is what later positions read: the position, the Engram history, every layer's window KV ring, the kv
// source layers' compressed KV and index key rows up to the position and their compressor half-block state, and the draft
// head's window rings (flushed first, so ds_pos = pos) and whether its next block is the long one. The rollback log and the draft inputs of the last forward are not part
// of it: a save point is past the rollback, and after a load stbl_rollback has nothing to drop (as after stbl_prefill). The
// values are copied as they are (fp32), so going on from a loaded state is bit for bit going on without the switch. The
// buffers stay where they are: CUDA Graphs keep their addresses.

namespace {
#include "core/state.cu"

}  // namespace

extern "C" {
#include "core/state_api.cu"

}  // extern "C"
