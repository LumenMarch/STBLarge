// STBL_GDEC_AUTO / STBL_GDEC / STBL_GDEC_XDEC / STBL_GDEC_P7 on the host, no GPU: stbl/p7c.cu's load-time state (its text from
// `struct Shape {` through stbl_p7c_on, cut out by the build line below): stbl_p7c_decide's table of the switches against an x64
// directory or not (and STBL_GDEC_AUTO unset: kAutoDefault), and the shape table across loads (stbl_p7c_begin / stbl_p7c_set_on:
// a load after another's close starts empty; while one is open a conflicting shape is refused). Prints a line per case, exits 1 on
// any failure.
//   build: sed -n '/^struct Shape {/,/^int stbl_p7c_on/p' stbl/p7c.cu > OUT/p7c_part.inc
//          c++ -O2 -std=c++17 -Istbl -Iscripts/hostcheck/inc -IOUT scripts/gdec/p7c_switch_test.cpp -o OUT/p7c_switch_test
#include <stdio.h>
#include <stdlib.h>

#include "core/p7c_api.h"
#include "core/p7c_core.h"

namespace {
#include "p7c_part.inc"
}  // extern "C"

namespace {
int bad = 0;
const char *kVars[] = {"STBL_GDEC_AUTO", "STBL_GDEC", "STBL_GDEC_XDEC", "STBL_GDEC_P7"};

// env: the four switches' values ("" unset); want: ask, want, gdec, xdec after stbl_p7c_decide(x64)
void check(const char *name, int x64, const char *const env[4], int ask, int want, int gdec, int xdec) {
    for (int i = 0; i < 4; i++) {
        if (env[i][0]) setenv(kVars[i], env[i], 1);
        else unsetenv(kVars[i]);
    }
    stbl_p7c_decide(x64);
    const int got[4] = {stbl_p7c_ask(), stbl_p7c_want(), stbl_p7c_gdec(), stbl_p7c_xdec()}, exp[4] = {ask, want, gdec, xdec};
    int ok = 1;
    for (int i = 0; i < 4; i++) ok &= got[i] == exp[i];
    printf("%-44s x64 %d: ask %d want %d gdec %d xdec %d (want %d %d %d %d) %s\n", name, x64, got[0], got[1], got[2], got[3], ask, want,
           gdec, xdec, ok ? "ok" : "FAIL");
    bad += !ok;
}
}  // namespace

int main() {
    const int A = kAutoDefault ? 1 : 0;
    printf("kAutoDefault %d\n", kAutoDefault);
    //                                        AUTO   GDEC   XDEC   P7
    const char *none[4] = {"", "", "", ""}, *auto1[4] = {"1", "", "", ""}, *auto0[4] = {"0", "", "", ""};
    const char *a_g0[4] = {"1", "0", "", ""}, *a_p0[4] = {"1", "", "", "0"}, *a_x0[4] = {"1", "", "0", ""}, *a_p2[4] = {"1", "", "", "2"};
    const char *expl[4] = {"", "1", "", "1"}, *expl_a0[4] = {"0", "1", "", "1"}, *expl_g0[4] = {"", "0", "", "1"};
    const char *a_all[4] = {"1", "1", "1", "1"}, *g1[4] = {"", "1", "", ""};
    check("nothing set", 0, none, 0, 0, 0, 0);
    check("nothing set (kAutoDefault)", 1, none, 2 * A, A, A, A);
    check("STBL_GDEC_AUTO=1", 0, auto1, 0, 0, 0, 0);
    check("STBL_GDEC_AUTO=1", 1, auto1, 2, 1, 1, 1);
    check("STBL_GDEC_AUTO=0", 1, auto0, 0, 0, 0, 0);
    check("STBL_GDEC_AUTO=1 STBL_GDEC=0", 1, a_g0, 2, 0, 0, 1);
    check("STBL_GDEC_AUTO=1 STBL_GDEC_P7=0", 1, a_p0, 0, 0, 1, 1);
    check("STBL_GDEC_AUTO=1 STBL_GDEC_XDEC=0", 1, a_x0, 2, 1, 1, 0);
    check("STBL_GDEC_AUTO=1 STBL_GDEC_P7=2", 1, a_p2, 1, 0, 1, 1);
    check("STBL_GDEC_AUTO=1, all four 1", 1, a_all, 1, 1, 1, 1);
    check("STBL_GDEC_AUTO=1, all four 1", 0, a_all, 1, 0, 1, 1);
    check("STBL_GDEC=1 STBL_GDEC_P7=1 (kAutoDefault)", 0, expl, 1, 0, 1, 0);
    check("STBL_GDEC=1 STBL_GDEC_P7=1 (kAutoDefault)", 1, expl, 1, 1, 1, A);
    check("STBL_GDEC_AUTO=0 STBL_GDEC=1 STBL_GDEC_P7=1", 1, expl_a0, 1, 1, 1, 0);
    check("STBL_GDEC=0 STBL_GDEC_P7=1", 1, expl_g0, 1, 0, 0, A);
    check("STBL_GDEC=1 (kAutoDefault)", 1, g1, 2 * A, A, 1, A);
    check("STBL_GDEC=1 (kAutoDefault)", 0, g1, 0, 0, 1, 0);
    // the shape table across loads
    int s = 0;
    stbl_p7c_begin();
    s += !stbl_p7c_shape(512, 4096, 100, 2048);  // load 1
    stbl_p7c_set_on(1);
    stbl_p7c_begin();                              // load 2 while load 1 is open: the table kept
    s += stbl_p7c_shape(512, 4096, 90, 2048);      //   another capacity: refused
    s += !stbl_p7c_shape(512, 4096, 100, 2048);    //   the same: taken
    stbl_p7c_set_on(0);                            // load 1 closes
    stbl_p7c_begin();                              // load 3: empty
    s += !stbl_p7c_shape(512, 4096, 90, 2048);
    s += stbl_p7c_on() != 0;
    stbl_p7c_set_on(0);                            // (a close more than the opens: stays 0)
    s += stbl_p7c_on() != 0;
    printf("shapes across loads: %d wrong %s\n", s, s ? "FAIL" : "ok");
    bad += s != 0;
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
