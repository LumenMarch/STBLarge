// The GLM-5.3-Flash fields behind the core's recipe pointers (models/glm5_next/state.h): glm_of(m) the GlmState, glm_of(c) the
// GlmCfg, glm_of(l) a layer's GlmLayer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/engine.h.

inline GlmState *glm_of(const stbl_model *m) { return static_cast<GlmState *>(m->rs.get()); }
inline GlmCfg *glm_of(const Cfg &c) { return static_cast<GlmCfg *>(c.rc); }
inline GlmLayer *glm_of(const Layer &l) { return static_cast<GlmLayer *>(l.rl); }
