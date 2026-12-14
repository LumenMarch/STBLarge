// The C entry points of STBL_CACHE_BANDS's leases (core/lend.cu; stbl.h). Not a compile unit: stbl/model.cu includes it inside
// extern "C", after core/engine_api.cu. Each is called between two forwards, on the thread that runs them.

int64_t stbl_mem_lendable(stbl_model *m) {
    try {
        return (int64_t)cb_lendable(m);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int64_t stbl_mem_borrow(stbl_model *m, int64_t bytes) {
    try {
        if (bytes <= 0) throw std::runtime_error("stbl_mem_borrow: bytes must be > 0");
        return cb_borrow(m, (uint64_t)bytes);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_mem_return(stbl_model *m, int64_t lease) {
    try {
        const int r = cb_return(m, lease);
        if (r < 0) m->err = "stbl_mem_return: no such lease";
        if (r == 2) m->err = "stbl_mem_return: some bands could be neither used nor unmapped: the expert cache is smaller till the close";
        return r;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_mem_poll(stbl_model *m) {
    try {
        return cb_poll(m);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}
