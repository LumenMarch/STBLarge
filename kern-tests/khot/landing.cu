#define STBL_KHOT_LANDING
#include "../../stbl/gdec.cu"

// Test-only, same single-piece PACK specialization and block cap as launch7.
extern "C" int stbl_kc11_test_pack7(const uint8_t *header, const uint8_t *fp8, uint8_t *mb,
                                    int rows, int lgk, uint32_t first, int sms, cudaStream_t st) {
    GdecArgs7 a{};
    a.n = 1; a.in[0] = header; a.fp8[0] = fp8; a.mb[0] = mb;
    a.rows[0] = rows; a.lgk[0] = lgk; a.v0[0] = first;
    return int(launch7(0,1,a,blocks_for(0,1,sms),st));
}

#include "core/kc10_api.h"
// Single-piece GPU-routed comparison. Fix both entropy kernels at 512 threads.
extern "C" int stbl_kc11_test_x64(const uint8_t *in, const uint32_t *gt, uint8_t *scratch, uint8_t *mb,
                                  const uint8_t *meta, int rows, int lgk, unsigned first, unsigned cap, int kc10) {
    if (!kc10) {
        GdecArgs7 a{};
        a.in[0]=in; a.mb[0]=mb; a.rows[0]=rows; a.lgk[0]=lgk; a.v0[0]=first; a.n=1; a.gt=gt;
        return int(launch7(1,0,a,blocks_for(1,1,8),nullptr));
    }
    GdecArgs a{};
    a.in[0]=in; a.out[0]=scratch; a.lgk[0]=lgk; a.n=1; a.gt=gt;
    auto e = launch(1,a,blocks_for(1,1,8),nullptr);
    return e ? int(e) : stbl_kc11_pack(scratch,mb,meta,rows,1<<lgk,first,gd::kVals,cap,8,nullptr);
}
