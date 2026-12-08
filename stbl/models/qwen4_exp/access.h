// The Qwen3.8-Flash-Next fields behind the core's recipe pointers (models/qwen4_exp/state.h): qw_of(m) the QwState, qw_of(c) the
// QwCfg, qw_of(l) a layer's QwLayer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/engine.h.

inline QwState *qw_of(const stbl_model *m) { return static_cast<QwState *>(m->rs.get()); }
inline QwCfg *qw_of(const Cfg &c) { return static_cast<QwCfg *>(c.rc); }
inline QwLayer *qw_of(const Layer &l) { return static_cast<QwLayer *>(l.rl); }
