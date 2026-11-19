// V1: the DeepSeek-V4.1 state in each tree a test builds against (included after stbl/model.cu, from S2 on): behind the
// core's recipe pointers (ds_of; the tree defines STBL_RECIPE_STATE), or before that stbl_model::ds, Cfg::ds and Layer::ds.
#pragma once
#ifdef STBL_RECIPE_STATE
#define V1_DS(m) ds_of(m)
#define V1_DSC(c) ds_of(c)
#define V1_DSL(l) ds_of(l)
#define V1_DS_MAKE(m) ((m)->rs = std::make_unique<DsState>(), (m)->c.rc = &ds_of(m)->c)
#define V1_DS_LAYER(l, d) ((l).rl = (d))
#else
#define V1_DS(m) ((m)->ds.get())
#define V1_DSC(c) ((c).ds)
#define V1_DSL(l) ((l).ds)
#define V1_DS_MAKE(m) ((m)->ds = std::make_unique<DsState>(), (m)->c.ds = &(m)->ds->c)
#define V1_DS_LAYER(l, d) ((l).ds = (d))
#endif
