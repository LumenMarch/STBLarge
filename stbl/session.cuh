// Session state save / restore and the expert cache manifest (stbl.h: stbl_state_*, stbl_cache_*), included at the end of
// model.cu.
//
// A sequence's state is what later positions read: the position, the recipe's state list (core/state_list.h; DeepSeek-V4.1:
// the Engram history, every layer's window KV ring, the kv source layers' compressed KV and index key rows up to the
// position and their compressor half-block state, and the draft head's window rings, flushed first so ds_pos = pos) and
// whether the next draft block is the long one. Format STBLSES2: the header names the model_type and the list's hash, so a
// state loads only into an engine with the same layout; a state of the format before (STBLSES1) is refused, and the caller
// prefills the sequence again (serve.py drops such prefix snapshots). The rollback log and the draft inputs of the last forward are not part
// of it: a save point is past the rollback, and after a load stbl_rollback has nothing to drop (as after stbl_prefill). The
// values are copied as they are (fp32), so going on from a loaded state is bit for bit going on without the switch. The
// buffers stay where they are: CUDA Graphs keep their addresses.

namespace {
#include "core/state.cu"

}  // namespace

extern "C" {
#include "core/state_api.cu"

}  // extern "C"
