// The Hy4-flash fields behind the core's recipe pointers (models/hy_v4_flash/state.h): hy_of(m) the HyState, hy_of(c) the
// HyCfg, hy_of(l) a layer's HyLayer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/engine.h.

inline HyState *hy_of(const stbl_model *m) { return static_cast<HyState *>(m->rs.get()); }
inline HyCfg *hy_of(const Cfg &c) { return static_cast<HyCfg *>(c.rc); }
inline HyLayer *hy_of(const Layer &l) { return static_cast<HyLayer *>(l.rl); }
