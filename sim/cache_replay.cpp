// Expert cache replacement policies replayed offline on an engine run's routes (scripts/route_bound.py --steps-out): every
// (forward, layer) step needs its keys resident at once; the cache holds `slots` keys and starts empty; misses are counted in
// the decode steps (D lines). Any model. Time is the step index (a forward's layers are consecutive steps).
//   min            Belady: evict the resident key used again furthest in the future (the lower bound)
//   lru            the least recently used
//   tail:N:H       among the N least recently used, the lowest use count decayed with half-life H steps (the engine's rule)
//   lfu:H          the lowest decayed use count over the whole cache
//   quota          LRU within each layer, the slots split evenly between the layers
// POLICY@c,w (prefetch occupancy): before each decode step, the next step's true keys are put in (as a prefetch would) with
// probability c each, and w random keys of the next step's layer that it does not use (wasted prefetches, rounded randomly):
// they take slots and recency like any read; misses count only the keys not resident when the step needs them.
// POLICY#k,p (eviction protection by prediction): when evicting at step t, the keys the next k steps use are skipped, each with
// probability p (a predictor of recall p protecting what it expects the next k layers to use; STBL_EVICT_PROTECT).
// A key may carry a tag in bits 48..55 (the caller's grouping, e.g. accepted / rejected positions) and a weight in bits 56..62
// (0..127 = 0..1, e.g. its routing weight; bit 63 stays clear): the decode misses are also counted per tag, and CACHE_REPLAY_PER_STEP=FILE writes
// each decode step's misses per tag ("step tag:misses ..."); CACHE_REPLAY_OCC=FILE writes each layer's mean occupancy over the
// decode steps.
// POLICY!M (admission): a key read for a step whose tag has a bit of M enters at the eviction end, not the newest end.
// POLICY^ (weighted counts): the decayed use count adds the key's weight instead of 1.
// POLICY%FILE (per-layer partition): layer l holds at most the share of the slots given by line l of FILE (weights, any scale);
// the policy evicts within the layer.
// tail:N:H/N2:H2 (STBL_EVICT_LONG): N2, H2 from an "L 1" line of STEPS on, N, H again from an "L 0" line (the counts rescaled
// to the switch, as ev_long_set). POLICY~ (STBL_HEAT_SOFT): an "S n key:w ..." line after a step adds w to those keys' decayed
// use counts at that step (count only: the keys are not read).
// usage: cache_replay STEPS SLOTS TOKENS POLICY...   (prints decode misses, per token, and first-use misses)
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Step {
    bool dec;
    std::vector<int64_t> keys;
    std::vector<int> tags;
    int mode = -1;                                   // an "L m" line before the step
    std::vector<std::pair<int64_t, double>> soft;    // "S" lines after it
};

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    std::vector<Step> st;
    int pending_mode = -1;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string d;
        int n;
        ls >> d >> n;
        if (d == "L") {
            pending_mode = n;
            continue;
        }
        if (d == "S") {
            for (int i = 0; i < n && !st.empty(); i++) {
                std::string kw;
                ls >> kw;
                const size_t c = kw.find(':');
                st.back().soft.push_back({atoll(kw.substr(0, c).c_str()), atof(kw.c_str() + c + 1)});
            }
            continue;
        }
        Step s{d == "D", {}};
        s.mode = pending_mode, pending_mode = -1;
        for (int i = 0; i < n; i++) {
            int64_t k;
            ls >> k;
            s.keys.push_back(k & ((1ll << 48) - 1));
            s.tags.push_back((int)(k >> 48));
        }
        st.push_back(std::move(s));
    }
    const size_t C = atol(argv[2]);
    const double tokens = atof(argv[3]);
    const size_t T = st.size();
    // next use of each step's keys (for MIN)
    std::vector<std::vector<int64_t>> nxt(T);
    {
        std::unordered_map<int64_t, int64_t> last;
        for (size_t t = T; t-- > 0;) {
            for (int64_t k : st[t].keys) {
                auto it = last.find(k);
                nxt[t].push_back(it == last.end() ? INT64_MAX : it->second);
            }
            for (int64_t k : st[t].keys) last[k] = (int64_t)t;
        }
    }
    int layers = 0;
    for (const Step &s : st)
        for (int64_t k : s.keys) layers = std::max(layers, (int)(k >> 16) + 1);
    std::vector<int> per_layer_e(layers, 0);  // the largest expert id seen in each layer (for the wasted prefetches)
    for (const Step &s : st)
        for (int64_t k : s.keys) per_layer_e[k >> 16] = std::max(per_layer_e[k >> 16], (int)(k & 0xffff) + 1);
    for (int a = 4; a < argc; a++) {
        std::string pol = argv[a];
        double pc = 0, pw = 0;  // POLICY@c,w
        int pk = 0;
        double pp = 0;  // POLICY#k,p
        const std::string full = pol;
        std::vector<double> cap;  // POLICY%FILE
        if (size_t at = pol.find('%'); at != std::string::npos) {
            std::ifstream cf(pol.substr(at + 1));
            std::vector<double> w;
            for (double v; cf >> v;) w.push_back(v);
            w.resize(layers, 0);
            double sw = 0;
            for (double v : w) sw += v;
            for (double v : w) cap.push_back(sw > 0 ? v / sw * C : 0);
            pol = pol.substr(0, at);
        }
        const bool soft = pol.find('~') != std::string::npos;
        if (soft) pol.erase(pol.find('~'), 1);
        const bool weighted = pol.find('^') != std::string::npos;
        if (weighted) pol.erase(pol.find('^'), 1);
        int adm = 0;  // POLICY!M
        if (size_t at = pol.find('!'); at != std::string::npos) adm = atoi(pol.c_str() + at + 1), pol = pol.substr(0, at);
        if (size_t at = pol.find('#'); at != std::string::npos) sscanf(pol.c_str() + at + 1, "%d,%lf", &pk, &pp), pol = pol.substr(0, at);
        if (size_t at = pol.find('@'); at != std::string::npos) sscanf(pol.c_str() + at + 1, "%lf,%lf", &pc, &pw), pol = pol.substr(0, at);
        uint64_t rs = 0x9e3779b97f4a7c15ull;
        auto rnd = [&] { rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17; return (double)(rs >> 11) / 9007199254740992.0; };
        long miss = 0, first = 0;
        std::map<int, long> by_tag;
        FILE *per_step = getenv("CACHE_REPLAY_PER_STEP") ? fopen(getenv("CACHE_REPLAY_PER_STEP"), "w") : nullptr;
        std::unordered_set<int64_t> seen;
        std::unordered_map<int64_t, std::pair<double, double>> fq;  // key -> (decayed count, at step)
        auto freq = [&](int64_t k, double t, double H) {
            auto it = fq.find(k);
            if (it == fq.end()) return 0.0;
            return it->second.first * exp2(-(t - it->second.second) / H);
        };
        std::vector<double> occ(layers, 0);
        long occ_n = 0;
        int N = 0;
        double H = 1e18;
        int N1 = 0, N2 = 0;
        double H1 = 1e18, H2 = 1e18;
        if (!pol.compare(0, 5, "tail:")) {
            sscanf(pol.c_str() + 5, "%d:%lf", &N, &H);
            if (size_t sl = pol.find('/'); sl != std::string::npos) sscanf(pol.c_str() + sl + 1, "%d:%lf", &N2, &H2);
            N1 = N, H1 = H;
        }
        if (!pol.compare(0, 4, "lfu:")) N = (int)C, H = atof(pol.c_str() + 4);
        const bool quota = pol == "quota";
        std::unordered_map<int64_t, int64_t> res;       // key -> value in `order`
        std::set<std::pair<int64_t, int64_t>> order;     // (value, key): MIN next use (largest evicted); else last use
        std::vector<size_t> per(layers, 0);
        auto put = [&](int64_t k, size_t t, int64_t v) {  // a read that is not this step's miss (a prefetch)
            auto it = res.find(k);
            if (it != res.end()) order.erase({it->second, k});
            else per[k >> 16]++;
            res[k] = v;
            order.insert({v, k});
            seen.insert(k);
            if (N || H < 1e17) fq[k] = {freq(k, (double)t, H) + 1, (double)t};
        };
        for (size_t t = 0; t < T; t++) {
            const Step &s = st[t];
            if (s.mode >= 0 && N2 > 0) {  // the long-output switch: counts rescaled to now with the old half-life
                for (auto &kv : fq) kv.second = {kv.second.first * exp2(-((double)t - kv.second.second) / H), (double)t};
                N = s.mode ? N2 : N1, H = s.mode ? H2 : H1;
            }
            std::unordered_set<int64_t> now(s.keys.begin(), s.keys.end());
            std::unordered_set<int64_t> prot;  // POLICY#k,p: what the next k steps use, each kept with probability p
            for (int d = 1; d <= pk && t + d < T; d++)
                for (int64_t k : st[t + d].keys)
                    if (rnd() < pp) prot.insert(k);
            if ((pc > 0 || pw > 0) && s.dec && t + 1 < T) {  // the next step's prefetches land before this step's eviction
                const Step &nx = st[t + 1];
                for (size_t i = 0; i < nx.keys.size(); i++)
                    if (!res.count(nx.keys[i]) && rnd() < pc) put(nx.keys[i], t, pol == "min" ? nxt[t + 1][i] : (int64_t)t);
                const int l = nx.keys.empty() ? 0 : (int)(nx.keys[0] >> 16);
                for (int wv = (int)pw + (rnd() < pw - (int)pw); wv > 0; wv--) {
                    const int64_t k = ((int64_t)l << 16) + (int64_t)(rnd() * per_layer_e[l]);
                    if (!res.count(k) && !std::count(nx.keys.begin(), nx.keys.end(), k)) put(k, t, pol == "min" ? INT64_MAX : (int64_t)t);
                }
            }
            std::map<int, long> step_tag;
            for (size_t i = 0; i < s.keys.size(); i++) {
                const int64_t k = s.keys[i];
                auto it = res.find(k);
                if (it == res.end()) {
                    if (s.dec) miss++, first += !seen.count(k), by_tag[s.tags[i] & 255]++, step_tag[s.tags[i] & 255]++;
                    per[k >> 16]++;
                } else
                    order.erase({it->second, k});
                seen.insert(k);
                int64_t v = pol == "min" ? nxt[t][i] : (int64_t)t;
                if (it == res.end() && (s.tags[i] & adm) && pol != "min") v = order.empty() ? -1 : order.begin()->first - 1;
                res[k] = v;
                order.insert({v, k});
                if (N || H < 1e17) {
                    const double f = freq(k, (double)t, H);
                    fq[k] = {f + (weighted ? (s.tags[i] >> 8) / 127.0 : 1.0), (double)t};
                }
            }
            if (soft && s.dec && (N || H < 1e17))
                for (auto [k, w] : s.soft) fq[k] = {freq(k, (double)t, H) + w, (double)t};
            if (per_step && s.dec) {
                fprintf(per_step, "%zu", t);
                for (auto &pr : step_tag) fprintf(per_step, " %d:%ld", pr.first, pr.second);
                fprintf(per_step, "\n");
            }
            auto evict = [&](int64_t k) {
                order.erase({res[k], k});
                res.erase(k);
                per[k >> 16]--;
            };
            if (quota) {  // each layer keeps at most C / layers: its least recently used beyond that
                for (int64_t k0 : s.keys) {
                    const int l = (int)(k0 >> 16);
                    while (per[l] > C / layers) {
                        int64_t victim = -1;
                        for (auto &pr : order)
                            if ((pr.second >> 16) == l && !now.count(pr.second)) {
                                victim = pr.second;
                                break;
                            }
                        if (victim < 0) break;
                        evict(victim);
                    }
                }
                continue;
            }
            if (s.dec) {
                occ_n++;
                for (int l = 0; l < layers; l++) occ[l] += per[l];
            }
            const int sl = s.keys.empty() ? 0 : (int)(s.keys[0] >> 16);  // a step is one layer's
            auto over = [&] { return cap.empty() ? res.size() > C : (double)per[sl] > cap[sl]; };
            auto other = [&](int64_t k) { return !cap.empty() && (int)(k >> 16) != sl; };
            while (over()) {
                int64_t victim = -1;
                if (pol == "min") {
                    for (auto it = order.rbegin(); it != order.rend(); ++it)
                        if (!now.count(it->second) && !other(it->second)) {
                            victim = it->second;
                            break;
                        }
                } else if (N) {  // the lowest decayed count among the N least recently used
                    double best = 1e300;
                    int seen_n = 0;
                    for (auto it = order.begin(); it != order.end() && seen_n < N; ++it) {
                        if (now.count(it->second) || prot.count(it->second) || other(it->second)) continue;
                        seen_n++;
                        const double f = freq(it->second, (double)t, H);
                        if (f < best) best = f, victim = it->second;
                    }
                } else {
                    for (auto it = order.begin(); it != order.end(); ++it)
                        if (!now.count(it->second) && !prot.count(it->second) && !other(it->second)) {
                            victim = it->second;
                            break;
                        }
                }
                if (victim < 0 && !prot.empty()) {  // every candidate protected: the protection yields (the cache never grows past C)
                    prot.clear();
                    continue;
                }
                if (victim < 0) break;
                evict(victim);
            }
        }
        pol = full;
        printf("%-24s decode misses %ld (%.1f per token), first use %ld (%.1f per token), used before %.1f per token\n", pol.c_str(),
               miss, miss / tokens, first, first / tokens, (miss - first) / tokens);
        if (by_tag.size() > 1 || (by_tag.size() == 1 && by_tag.begin()->first)) {
            printf("%-24s per tag:", "");
            for (auto &pr : by_tag) printf(" %d:%.2f", pr.first, pr.second / tokens);
            printf(" per token\n");
        }
        if (per_step) fclose(per_step);
        if (getenv("CACHE_REPLAY_OCC")) {
            FILE *of = fopen(getenv("CACHE_REPLAY_OCC"), "w");
            for (int l = 0; l < layers; l++) fprintf(of, "%.1f\n", occ[l] / std::max(occ_n, 1l));
            fclose(of);
        }
        fflush(stdout);
    }
}
