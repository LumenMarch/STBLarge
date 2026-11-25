// core/ent_rule.h on stand-in sysfs trees (no GPU, macOS or Linux):
//   rule_test DIR    (DIR: a fresh directory; the stand-in trees are written under it)
// Prints one line per case and "rule: N of N ok"; exit 1 when any case fails.
#include <sys/stat.h>

#include <initializer_list>

#include "core/ent_rule.h"

static std::string tree(const std::string &dir, const std::string &name, const std::vector<int> &caps) {  // caps[c] < 0: no file
    const std::string d = dir + "/" + name;
    mkdir(d.c_str(), 0755);
    for (size_t c = 0; c < caps.size(); c++) {
        const std::string cd = d + "/cpu" + std::to_string(c);
        mkdir(cd.c_str(), 0755);
        if (caps[c] < 0) continue;
        FILE *f = fopen((cd + "/cpu_capacity").c_str(), "w");
        fprintf(f, "%d\n", caps[c]);
        fclose(f);
    }
    return d;
}

static std::vector<int> range(int a, int b) {  // [a, b)
    std::vector<int> v;
    for (int i = a; i < b; i++) v.push_back(i);
    return v;
}

static std::string str(const std::vector<int> &v) {
    std::string s;
    for (int c : v) s += (s.empty() ? "" : ",") + std::to_string(c);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const std::string dir = argv[1];
    mkdir(dir.c_str(), 0755);
    int ok = 0, all = 0;
    auto group = [&](const char *name, const std::string &sys, const std::vector<int> &allowed, const std::vector<int> &want) {
        const entrule::Group g = entrule::pick_group(sys, allowed);
        const bool p = g.cpus == want;
        ok += p, all++;
        printf("%s group %-12s -> %s (%s)%s\n", p ? "ok  " : "FAIL", name, str(g.cpus).c_str(), g.why.c_str(),
               p ? "" : (" want " + str(want)).c_str());
    };
    auto count = [&](double need, double core, int grp, int want) {
        const int t = entrule::threads(need, core, grp);
        ok += t == want, all++;
        printf("%s threads need %.2f core %.2f group %d -> %d%s\n", t == want ? "ok  " : "FAIL", need, core, grp, t,
               t == want ? "" : (" want " + std::to_string(want)).c_str());
    };
    // one kind: 8 CPUs of 1024 -> all but the 3 lowest-numbered
    group("same", tree(dir, "same", std::vector<int>(8, 1024)), range(0, 8), range(3, 8));
    // two kinds, a DGX Spark's layout (A725 0-4, 10-14; X925 5-9, 15-19) -> the ten small cores
    std::vector<int> sp = {718, 718, 718, 718, 718, 997, 997, 997, 997, 997, 731, 731, 731, 731, 731, 1017, 1017, 1017, 1017, 1024};
    const std::string sps = tree(dir, "gb10", sp);
    group("gb10", sps, range(0, 20), {0, 1, 2, 3, 4, 10, 11, 12, 13, 14});
    // the same machine, the process on CPUs 0-9 only (a cgroup or taskset) -> 0-4
    group("gb10-0-9", sps, range(0, 10), range(0, 5));
    // three kinds (400 x4, 800 x4, 1024 x2) -> the lowest
    group("three", tree(dir, "three", {400, 400, 400, 400, 800, 800, 800, 800, 1024, 1024}), range(0, 10), range(0, 4));
    // capacities within 15% of each other (900..1024): one kind
    group("near", tree(dir, "near", {900, 950, 1000, 1024, 900, 950}), range(0, 6), {0, 4, 5});
    // no cpu_capacity files -> as one kind
    group("missing", tree(dir, "missing", std::vector<int>(8, -1)), range(0, 8), range(3, 8));
    // one CPU without the file -> as one kind
    group("one-missing", tree(dir, "one-missing", {512, 512, 512, -1, 1024, 1024, 1024, 1024}), range(0, 8), range(3, 8));
    // no sysfs tree at all -> as one kind
    group("no-tree", dir + "/none", range(0, 6), range(3, 6));
    // 1 big + 7 small: only one CPU outside the small kind -> two small ones left to the engine as well (the lowest-numbered)
    group("one-big", tree(dir, "one-big", {500, 500, 500, 500, 500, 500, 500, 1024}), range(0, 8), range(2, 7));
    // 3 or fewer CPUs: all of them, shared
    group("tiny", tree(dir, "tiny", {1024, 1024}), range(0, 2), range(0, 2));
    // 4 CPUs of one kind: one decode CPU
    group("four", tree(dir, "four", std::vector<int>(4, 1024)), range(0, 4), {3});
    // the thread count: a DGX Spark's drive 11.064 GB/s / 0.8251 = 13.41 GB/s decoded
    count(13.41, 2.01, 10, 10);  // 13.41 / 1.407 = 9.53
    count(13.41, 2.13, 10, 9);   // 8.99
    count(13.41, 4.02, 10, 5);   // 4.77
    count(30.0, 2.0, 10, 10);    // capped at the group
    count(13.41, 2.0, 1, 1);
    count(0, 2.0, 10, 1);        // nothing to decode
    count(13.41, 0, 10, 10);     // no self-test number: the whole group
    printf("rule: %d of %d ok\n", ok, all);
    return ok == all ? 0 : 1;
}
