// The Inkling 2 fields behind the core's recipe pointers (models/inkling2/state.h): ik_of(m) the IkState. Not a compile unit:
// stbl/model.cu includes it inside the anonymous namespace, after core/engine.h.

inline IkState *ik_of(const stbl_model *m) { return static_cast<IkState *>(m->rs.get()); }
