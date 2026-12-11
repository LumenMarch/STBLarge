// Vision C API entry points (included by stbl/model.cu inside extern "C", after core/conc_api.cu).

int stbl_has_vision(const stbl_model *m) {
    if (!m || !m->recipe || !m->rs) return 0;
    if (strcmp(m->recipe->name(), "deepseek_v41") != 0) return 0;
    return (ds_of(m)->vis_cfg.enabled && ds_vision_compiled()) ? 1 : 0;
}

int stbl_dim(const stbl_model *m) {
    return m ? m->c.dim : 0;
}

int stbl_vision_encode(stbl_model *m, const float *patches_f32, int n_vit_h, int n_vit_w,
                       const int *types, int n_span, uint16_t *out_bf16) {
    try {
        if (!m || !m->recipe || !m->rs || strcmp(m->recipe->name(), "deepseek_v41") != 0)
            throw std::runtime_error("vision: unsupported model recipe");
        DsState *ds = ds_of(m);
        if (!ds->vis_cfg.enabled)
            throw std::runtime_error("vision: disabled or checkpoint has no vision_config");
        if (!patches_f32 || !types || !out_bf16)
            throw std::runtime_error("vision: null buffer");
        if (!ds->vision) {
            ds->vision = ds_vision_create(m->f, ds->vis_cfg, m->st);
        }
        ds_vision_encode_span(ds->vision, patches_f32, n_vit_h, n_vit_w, types, n_span, out_bf16, m->st);
        return 0;
    } catch (const std::exception &e) {
        if (m) m->err = e.what();
        return -1;
    }
}

int stbl_prefill_vl(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds,
                    const int *img_pos, int n_img, float *logits) {
    struct InPrefill {
        InPrefill() { g_io.prefill = 1; }
        ~InPrefill() { g_io.prefill = 0; }
    } in_prefill;
    try {
        if (m->mg) mg_poll(m);
        ev_long_set(m, false);
        const int r = prefill_vl(m, tokens, n, img_embeds, img_pos, n_img, logits);
        m->ev_long_from = m->pos;
        return r;
    } catch (const std::exception &e) {
        if (m) m->err = e.what();
        return -1;
    }
}
