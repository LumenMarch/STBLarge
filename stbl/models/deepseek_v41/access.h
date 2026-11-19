// The DeepSeek-V4.1 fields behind the core's recipe pointers (models/deepseek_v41/state.h): ds_of(m) the DsState, ds_of(c)
// the DsCfg, ds_of(l) a layer's DsLayer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/engine.h.
#define STBL_RECIPE_STATE 1  // (scripts/generic_v1 tells the trees apart by it)

inline DsState *ds_of(const stbl_model *m) { return static_cast<DsState *>(m->rs.get()); }
inline DsCfg *ds_of(const Cfg &c) { return static_cast<DsCfg *>(c.rc); }
inline DsLayer *ds_of(const Layer &l) { return static_cast<DsLayer *>(l.rl); }
inline DsLayer *ds_of(const Layer *l) { return static_cast<DsLayer *>(l->rl); }
