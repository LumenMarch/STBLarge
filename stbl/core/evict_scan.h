// core/evict_scan.cu: take_slot's tail scan over a contiguous copy of the LRU order, the same choices. stbl_model::evs is made
// at the load; each hook's call site tests it first (nullptr before the load got there).
void evs_open(stbl_model *m);                                // at the load (once ev_freq is sized)
void evs_close(stbl_model *m);                               // stbl_close: its line, then frees it
std::list<uint64_t>::iterator evs_scan(stbl_model *m);       // take_slot's pick (the LRU node, or lru.end()), its counts kept
void evs_front(stbl_model *m, uint64_t key, int slot);       // key now at the LRU list's front (pushed or spliced there)
void evs_back(stbl_model *m, uint64_t key, int slot);        // key now at its back
void evs_drop(stbl_model *m, uint64_t key);                  // key erased from the list
