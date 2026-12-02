"""GLM-5.3-Flash's operators on the GPU (ops/gemv_fp8_b128.cu, models/glm5_next/kernels_*.cu), no model loaded:
- bitwise, counted: FP8 128-block activation quantization against the pure-torch W8A8 semantics (the reference implementation's
  W8A8: a_s = max|a| / 448, codes e4m3(a / a_s)); the multi-column GEMV and the experts' multi-column kernel against
  one-column calls; the KDA recurrence of n positions in one launch against n one-position launches (outputs and state), the
  deferred commit (a verify forward leaves the committed state untouched; folding the kept prefix gives the state of
  committing those positions one by one), the convolution of n positions against n one-position calls; the routed sum by
  expert id against FP8Experts.forward's index_add_ in torch; the SwiGLU's BF16 values and codes against torch;
- reported, not counted (torch picks its own summation order): the FP8 GEMV against the torch block matmul, the KDA
  recurrence against recurrent_kimi_delta_attention, the convolution against F.conv1d, mHC against
  Glm5NextTextHyperConnection, the gated norm, the k-pool and its LayerNorm keys.
usage: test_glm_ops.py   (seconds, under 2 GB)
"""
import ctypes
import os

import torch
import torch.nn.functional as F

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I, Z, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
lib.stbl_qa128_floats.restype = Z
dev = "cuda"
p = lambda t: P(t.data_ptr())
bad = 0
torch.manual_seed(0)
FP8 = torch.float8_e4m3fn


def report(name, a, b, exact=True):
    global bad
    torch.cuda.synchronize()
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    d = (a != b).sum().item()
    if exact:
        bad += d
    extra = ""
    if d:
        rel = ((a - b).abs() / b.abs().clamp_min(1e-30)).max().item()
        ai, bi = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
        extra = f", max {(ai - bi).abs().max().item()} fp32 ulp, max rel {rel:.3g}"
    print(f"{name}: {d} of {a.numel()} differ{'' if exact else ' (order check, not counted)'}{extra}")


def bf(x):
    return x.bfloat16().float()


# ---- 1. activation quantization (QA128) against the torch semantics
def act_quant_ref(x):  # the reference's act_quant
    m, k = x.shape
    xb = x.float().view(m, k // 128, 128)
    s = xb.abs().amax(-1) / 448.0
    q = (xb / s.clamp_min(1e-12)[..., None]).clamp(-448, 448).to(FP8)
    return q.view(m, k), s


def qa(x):
    n, k = x.shape
    w = lib.stbl_qa128_floats(I(k))
    out = torch.zeros(n, w, device=dev)
    lib.stbl_act_quant_b128(p(out), Z(w), p(x), Z(k), I(k), I(n), None)
    return out, w


for k in (4096, 1536, 2048, 16384):
    x = bf(torch.randn(5, k, device=dev) * 3)
    x[1, :128] = 0  # an all-zero block
    q, w = qa(x)
    torch.cuda.synchronize()
    codes = q.view(torch.uint8)[:, :k]
    scales = q.view(torch.uint8)[:, k:k + k // 128 * 4].contiguous().view(torch.float32)
    rq, rs = act_quant_ref(x)
    report(f"act quant codes k {k} (div.full vs torch's IEEE division)", codes.view(FP8).float(), rq.float(), exact=False)
    report(f"act quant scales k {k}", scales, rs)


# ---- 2. FP8 GEMV: n columns = one column; against the torch block matmul (reported)
def fp8_weight(rows, k):
    w = torch.randn(rows, k, device=dev) * 0.05
    wb = w.view(rows // 128, 128, k // 128, 128)
    s = wb.abs().amax(dim=(1, 3)) / 448.0
    codes = (wb / s[:, None, :, None]).clamp(-448, 448).to(FP8).view(rows, k)
    return codes, s.contiguous()


def ref_linear(x, codes, s):  # the reference's block_matmul, fp32
    rq, rs = act_quant_ref(x)
    n, k = x.shape
    rows = codes.shape[0]
    wv = codes.float().view(rows, k // 128, 128)
    acc = torch.zeros(n, rows, device=dev, dtype=torch.float64)
    for kb in range(k // 128):  # fma(dot * a_s, w_s, acc) as the reference (FMA True) emulates it
        t = (rq.float().view(n, k // 128, 128)[:, kb] @ wv[:, kb].t()) * rs[:, kb, None]
        acc = (t.double() * s.repeat_interleave(128, 0)[:rows, kb][None].double() + acc).float().double()
    return bf(acc.float())


for rows, k in ((2048, 4096), (512, 4096), (4096, 2048), (16384, 1536)):
    codes, s = fp8_weight(rows, k)
    x = bf(torch.randn(8, k, device=dev))
    q, w = qa(x)
    for dot in (0, 1):
        yn = torch.zeros(8, rows, device=dev)
        lib.stbl_gemv_fp8b_n(p(yn), Z(rows), p(codes), p(s), p(q), Z(w), I(rows), I(k), I(1), I(8), I(dot), None)
        y1 = torch.zeros(8, rows, device=dev)
        for c in range(8):
            lib.stbl_gemv_fp8b_n(p(y1[c]), Z(rows), p(codes), p(s), p(q[c]), Z(w), I(rows), I(k), I(1), I(1), I(dot), None)
        report(f"fp8b (dot {dot}) 8 cols = 1 col {rows}x{k}", yn, y1)
    yn = torch.zeros(8, rows, device=dev)
    lib.stbl_gemv_fp8b_n(p(yn), Z(rows), p(codes), p(s), p(q), Z(w), I(rows), I(k), I(1), I(8), I(0), None)
    ref = ref_linear(x, codes, s)
    report(f"fp8b vs torch block matmul {rows}x{k}", yn, ref, exact=False)
    dq = (codes.double().view(rows // 128, 128, k // 128, 128) * s.double()[:, None, :, None]).view(rows, k)
    rq, rs = act_quant_ref(x)
    xd = (rq.double().view(8, k // 128, 128) * rs.double()[..., None]).view(8, k)
    yd = xd @ dq.t()
    print(f"  diag: |kernel - fp64| max {(yn.double() - yd).abs().max().item():.4g}, |torch ref - fp64| max "
          f"{(ref.double() - yd).abs().max().item():.4g}, |fp64| max {yd.abs().max().item():.4g}; kernel[0,:4] {yn[0, :4].tolist()} "
          f"ref[0,:4] {ref[0, :4].tolist()} fp64[0,:4] {yd[0, :4].tolist()}")

# ---- 3. experts' multi-column kernel (scales right after the codes) = one-column GEMV
rows, k = 2048, 4096
nm, cols = 5, [1, 8, 3, 2, 5]
slots, ss = [], []
for j in range(nm):
    codes, s = fp8_weight(rows, k)
    buf = torch.empty(rows * k + s.numel() * 4, dtype=torch.uint8, device=dev)
    buf[:rows * k] = codes.view(torch.uint8).reshape(-1)
    buf[rows * k:] = s.reshape(-1).view(torch.uint8)
    slots.append(buf), ss.append((codes, s))
xs = [[qa(bf(torch.randn(1, k, device=dev)))[0][0] for _ in range(8)] for _ in range(nm)]
ya = [[torch.zeros(rows, device=dev) for _ in range(8)] for _ in range(nm)]
W = (P * nm)(*[b.data_ptr() for b in slots]); NC = (I * nm)(*cols)
X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
Y = (P * (nm * 8))(*[ya[j][c].data_ptr() for j in range(nm) for c in range(8)])
assert lib.stbl_gemv_fp8b_cols(W, NC, X, Y, I(nm), I(rows), I(k), I(1), I(1), None) == 1
wq = lib.stbl_qa128_floats(I(k))
a, b = [], []
for j in range(nm):
    for c in range(cols[j]):
        yb = torch.zeros(rows, device=dev)
        lib.stbl_gemv_fp8b_n(p(yb), Z(rows), p(ss[j][0]), p(ss[j][1]), p(xs[j][c]), Z(wq), I(rows), I(k), I(1), I(1), I(1), None)
        a.append(ya[j][c]), b.append(yb)
report(f"fp8b (dot 1) expert cols {cols} = 1 col", torch.cat(a), torch.cat(b))

# ---- 4. SwiGLU with its quantization (FP8Experts._apply_gate in BF16, then the down projection's act quant)
cnt, inter, lim = 6, 2048, 10.0
g, u = bf(torch.randn(cnt, inter, device=dev) * 6), bf(torch.randn(cnt, inter, device=dev) * 6)
mid = torch.zeros(cnt, inter, device=dev)
lib.stbl_glm_swiglu_q(p(mid), p(g), p(u), Z(inter), I(cnt), I(inter), Fl(lim), None)
act = (F.silu(g.bfloat16().clamp(max=lim)) * u.bfloat16().clamp(-lim, lim)).float()
rq, rs = act_quant_ref(act)
torch.cuda.synchronize()
report("swiglu_q codes (div.full vs torch's IEEE division)", mid.view(torch.uint8)[:, :inter].contiguous().view(FP8).float(), rq.float(),
       exact=False)
report("swiglu_q scales", mid.view(torch.uint8)[:, inter:inter + inter // 128 * 4].contiguous().view(torch.float32), rs)

# ---- 5. the routed sum and the routing weights' denominator: probes of torch's actual addition order on the GPU
# (fp8_grouped_mm_experts_forward: weighted_out = proj_out (BF16) * sample_weights.to(BF16) is BF16, then
# weighted_out.view(T, k, H).sum(dim=1) -> BF16, + shared_experts in BF16; Glm5NextTextTopkRouter: topk_weights.sum(dim=-1) on
# fp32 [T, k]) against candidate trees, on data over many binades (data of one magnitude cannot tell the trees apart); then the
# engine's choices, counted: stbl_moe_sum_wx (lanes LANES, flags 3: BF16 terms, BF16 sum before the shared add) and
# the router's halving tree (SumRule::kPairTree).
def tree_sum(x, kind):  # x [..., K] along the last dim (fp32): candidate addition orders, each add an exact fp32 op
    K = x.shape[-1]
    col = [x[..., t] for t in range(K)]

    def serial(v):
        a = v[0]
        for t in v[1:]:
            a = a + t
        return a

    def pairwise(v):
        while len(v) > 1:
            v = [v[i] + v[i + 1] if i + 1 < len(v) else v[i] for i in range(0, len(v), 2)]
        return v[0]

    def halving(v):
        while len(v) > 1:
            h = len(v) // 2
            v = [v[i] + v[i + h] for i in range(h)]
        return v[0]

    f = {"serial": serial, "pairwise": pairwise, "halving": halving}
    name, g, inner, outer = kind
    if name in f:
        return f[name](col)
    groups = [col[i * (K // g):(i + 1) * (K // g)] for i in range(g)] if name == "chunk" else [col[i::g] for i in range(g)]
    return f[outer]([f[inner](gr) if len(gr) > 1 else gr[0] for gr in groups])


KINDS = [("serial", 0, "", ""), ("pairwise", 0, "", ""), ("halving", 0, "", "")] + [
    (nm, g, i, o) for nm in ("chunk", "stride") for g in (2, 4) for i in ("serial", "pairwise", "halving")
    for o in ("serial", "pairwise", "halving")]
LANES, K, dim, E = 4, 8, 4096, 288
torch.manual_seed(1)
for n in (1, 3, 8, 64, 300, 2400):
    logits = torch.randn(n, E, device=dev)
    sfc = logits.sigmoid() + torch.randn(E, device=dev) * 0.01
    idx = torch.topk(sfc, k=K, dim=-1, sorted=False)[1]
    rule = 0
    for j in range(n):
        row = idx[j].tolist()
        srt = sorted(row, key=lambda e: (-sfc[j, e].item(), e))
        rule += row == sorted(srt[:-1]) + [srt[-1]]
    tw = torch.exp(torch.randn(n, K, device=dev) * 4)
    den = tw.sum(dim=-1, keepdim=True)[:, 0]
    hit = [k for k in KINDS if torch.equal(tree_sum(tw, k), den)]
    proj = (torch.randn(n * K, dim, device=dev) * torch.exp(torch.randn(n * K, 1, device=dev) * 3)).bfloat16()
    wo = torch.exp(torch.randn(n * K, device=dev) * 2)
    weighted = proj * wo.to(torch.bfloat16).unsqueeze(-1)  # BF16 x BF16 -> BF16
    rsum = weighted.view(n, K, dim).sum(dim=1)  # BF16
    shared = (torch.randn(n, dim, device=dev) * 4).bfloat16()
    ref = (rsum + shared).float()
    hit2 = [k for k in KINDS if torch.equal(tree_sum(weighted.float().view(n, K, dim).transpose(1, 2), k).bfloat16(), rsum)]
    print(f"n {n}: topk(sorted=False) = best 7 by id then the 8th in {rule} of {n} rows; topk_weights.sum(dim=-1) trees with 0 "
          f"differences {hit}; BF16 sum(dim=1) trees with 0 differences {hit2}")
    report(f"n {n}: the halving tree (SumRule::kPairTree) vs topk_weights.sum(dim=-1)", tree_sum(tw, ("halving", 0, "", "")), den)
    p32 = proj.float().view(n, K, dim).contiguous()
    sh32, e16 = shared.float().contiguous(), proj.view(n, K, dim).contiguous()  # kept alive until the kernels have run
    Wh = (Fl * (n * K))(*wo.flatten().tolist())
    Rh = (I * (n * K))(*([*range(K)] * n))
    for lanes in (1, 2, 4, 8):
        out = torch.empty(n, dim, device=dev)
        lib.stbl_moe_sum_wx(p(out), p(p32), None, p(sh32), Wh, Rh, I(n), I(K), I(dim), I(lanes), I(3), None)
        report(f"n {n}: engine sum ({lanes} lanes) vs the reference", out, ref, exact=lanes == LANES)
    out2 = torch.empty(n, dim, device=dev)
    lib.stbl_moe_sum_wx(p(out2), None, p(e16), p(sh32), Wh, Rh, I(n), I(K),
                        I(dim), I(LANES), I(3), None)
    report(f"n {n}: prefill sum (BF16 outputs, {LANES} lanes) vs the reference", out2, ref)

# ---- 6. KDA: convolution, prep, recurrence, gated norm
H, hd, kw, R = 8, 128, 4, 11  # a few heads (the kernels take any count)
HD = H * hd
ch = 3 * HD
convw = bf(torch.randn(ch, kw, device=dev) * 0.5)


def conv(x3, ring, n, pos0, write=1):  # x3 [3][n][HD]
    out = torch.zeros(n, ch, device=dev)
    lib.stbl_glm_kda_conv(p(out), p(ring), p(x3), p(convw), I(ch), I(kw), I(n), I(pos0), I(R), I(write), None)
    return out


T = 7
xs3 = bf(torch.randn(3, T, HD, device=dev))
ringA, ringB = torch.zeros(R, ch, device=dev), torch.zeros(R, ch, device=dev)
oa = conv(xs3.contiguous(), ringA, T, 0)
ob = torch.cat([conv(xs3[:, j:j + 1].contiguous(), ringB, 1, j) for j in range(T)])
report("conv 7 positions = 7 single", oa, ob)
xin = torch.cat([xs3[0], xs3[1], xs3[2]], dim=1).t()[None]  # [1][ch][T]
rconv = F.conv1d(F.pad(xin, (kw - 1, 0)), convw[:, None, :], groups=ch)[0].t()
report("conv vs F.conv1d + silu (BF16)", oa, F.silu(bf(rconv).bfloat16()).float(), exact=False)

rr = lib.stbl_glm_kda_rec_row(I(hd))
A_log = torch.randn(H, device=dev) * 0.3
dt = torch.randn(HD, device=dev) * 0.5
fb = bf(torch.randn(T, HD, device=dev))
bproj = bf(torch.randn(T, H, device=dev))
rec = torch.zeros(T, H, rr, device=dev)
qn = torch.zeros(T, H, hd, device=dev)
lib.stbl_glm_kda_prep(p(rec), p(qn), p(oa), p(fb), p(bproj), p(A_log), p(dt), Fl(-5.0), I(H), I(hd), I(T), None)
torch.cuda.synchronize()
q_r, k_r, v_r = oa[:, :HD].view(T, H, hd), oa[:, HD:2 * HD].view(T, H, hd), oa[:, 2 * HD:].view(T, H, hd)


def l2(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


g_r = -5.0 * torch.sigmoid(torch.exp(A_log)[:, None] * (fb.view(T, H, hd) + dt.view(H, hd)))
beta_r = bf(torch.sigmoid(bproj.bfloat16()).float())
report("prep k (l2norm)", rec[:, :, :hd], l2(k_r), exact=False)
report("prep g", rec[:, :, hd:2 * hd], g_r, exact=False)
report("prep v", rec[:, :, 2 * hd:3 * hd], v_r)
report("prep beta", rec[:, :, 3 * hd], beta_r)
report("prep q", qn, l2(q_r) * (1 / 128 ** 0.5), exact=False)


def run_rec(S, rec_old, fold, rec_new, q, n, commit, write=1):
    o = torch.zeros(max(n, 1), H, hd, device=dev)
    lib.stbl_glm_kda_rec(p(S), p(rec_old) if rec_old is not None else None, I(fold), p(rec_new) if rec_new is not None else None,
                         p(q) if q is not None else None, p(o), I(n), I(commit), I(write), I(H), I(hd), None)
    torch.cuda.synchronize()
    return o


S0 = torch.randn(H, hd, hd, device=dev) * 0.1
# n positions committed in one launch = n one-position launches
Sa, Sb = S0.clone(), S0.clone()
oa_ = run_rec(Sa, None, 0, rec, qn, T, 1)
ob_ = torch.cat([run_rec(Sb, None, 0, rec[j:j + 1].contiguous(), qn[j:j + 1].contiguous(), 1, 1) for j in range(T)])
report("kda rec 7 positions = 7 single (outputs)", oa_, ob_)
report("kda rec 7 positions = 7 single (state)", Sa, Sb)
# deferred commit: a verify forward of 4 leaves S untouched; keep 2 and fold them = commit 2 one by one; its outputs as committed
Sc = S0.clone()
ov = run_rec(Sc, None, 0, rec[:4].contiguous(), qn[:4].contiguous(), 4, 0)
report("kda verify leaves the committed state", Sc, S0)
report("kda verify outputs = committed outputs", ov, oa_[:4])
o_next = run_rec(Sc, rec[:4].contiguous(), 2, rec[2:3].contiguous(), qn[2:3].contiguous(), 1, 0)  # rollback to 2, next forward
Sd = S0.clone()
run_rec(Sd, None, 0, rec[:2].contiguous(), qn[:2].contiguous(), 2, 1)
report("kda fold of the kept 2 = commit 2", Sc, Sd)
report("kda next forward after the rollback", o_next, oa_[2:3])
Se = Sc.clone()
run_rec(Se, rec[2:3].contiguous(), 1, None, None, 0, 0)  # state_fold of the pending one
run_rec(Sd, None, 0, rec[2:3].contiguous(), qn[2:3].contiguous(), 1, 1)
report("kda state_fold = commit", Se, Sd)
Sg = S0.clone()
og = run_rec(Sg, None, 0, rec[:3].contiguous(), qn[:3].contiguous(), 3, 0, write=0)
report("kda guess writes nothing", Sg, S0)
# against recurrent_kimi_delta_attention (fp32 torch), reported
Sr = S0.clone()
outs = []
for j in range(T):
    kk, gg, vv, bb = rec[j, :, :hd], rec[j, :, hd:2 * hd], rec[j, :, 2 * hd:3 * hd], rec[j, :, 3 * hd]
    Sr = Sr * gg.exp()[..., None]
    mem = (Sr * kk[..., None]).sum(-2)
    delta = (vv - mem) * bb[:, None]
    Sr = Sr + kk[..., None] * delta[:, None, :]
    outs.append((Sr * qn[j][..., None]).sum(-2))
report("kda rec vs torch recurrent (outputs)", oa_, bf(torch.stack(outs)), exact=False)
report("kda rec vs torch recurrent (state)", Sa, Sr, exact=False)

# gated norm (Glm5NextTextRMSNormGated, fp32 then bf16)
x = bf(torch.randn(T, HD, device=dev))
gate = bf(torch.randn(T, HD, device=dev))
wn = bf(torch.randn(hd, device=dev))
on = torch.zeros(T, HD, device=dev)
lib.stbl_glm_gated_norm(p(on), p(x), p(gate), p(wn), I(H), I(hd), Fl(1e-5), I(T), None)
xv = x.view(T, H, hd)
rn = (wn * (xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + 1e-5)) * torch.sigmoid(gate.view(T, H, hd)))
report("gated norm vs torch", on, bf(rn.reshape(T, HD)), exact=False)

# ---- 7. mHC (Glm5NextTextHyperConnection) on 3 positions, reported
hc, dim = 4, 4096
Sx = bf(torch.randn(3, hc, dim, device=dev))
fn = bf(torch.randn(24, hc * dim, device=dev) * 0.02)
scale = torch.rand(3, device=dev) + 0.5
base = torch.randn(24, device=dev) * 0.1
pre, post, comb, part = (torch.zeros(3, 4, device=dev), torch.zeros(3, 4, device=dev), torch.zeros(3, 16, device=dev),
                         torch.zeros(3 * 25, device=dev))
fn16 = fn.bfloat16().contiguous()
lib.stbl_glm_hc_coef(p(pre), p(post), p(comb), p(Sx), p(fn16), p(scale), p(base), I(hc), I(dim), I(20), Fl(1e-5), Fl(1e-6), I(3),
                     p(part), None)
flat = Sx.view(3, -1)
flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
mx = flat @ fn.t()
r_pre = torch.sigmoid(mx[:, :4] * scale[0] + base[:4]) + 1e-6
r_post = 2 * torch.sigmoid(mx[:, 4:8] * scale[1] + base[4:8])
cm = torch.softmax(mx[:, 8:].view(3, 4, 4) * scale[2] + base[8:].view(4, 4), dim=-1) + 1e-6
cm = cm / (cm.sum(-2, keepdim=True) + 1e-6)
for _ in range(19):
    cm = cm / (cm.sum(-1, keepdim=True) + 1e-6)
    cm = cm / (cm.sum(-2, keepdim=True) + 1e-6)
report("mhc pre vs torch", pre, r_pre, exact=False)
report("mhc post vs torch", post, r_post, exact=False)
report("mhc comb vs torch", comb.view(3, 4, 4), cm, exact=False)
xo = bf(torch.randn(3, dim, device=dev))
So = torch.zeros_like(Sx)
lib.stbl_glm_hc_post(p(So), p(Sx), p(xo), p(post), p(comb), I(hc), I(dim), I(3), None)
r_m = post.bfloat16().unsqueeze(-1) * xo.bfloat16().unsqueeze(-2) + torch.matmul(comb.view(3, 4, 4).bfloat16().transpose(-1, -2), Sx.bfloat16())
report("mhc merge vs torch (bf16)", So, r_m.float(), exact=False)

# ---- 8. k-pool: LayerNorm keys and the 4-slot pooling, reported
D, ntok = 128, 16
kx = bf(torch.randn(ntok, D, device=dev))
lw, lb = bf(torch.randn(D, device=dev)), bf(torch.randn(D, device=dev) * 0.1)
k16 = torch.zeros(ntok, D, dtype=torch.bfloat16, device=dev)
lib.stbl_glm_layer_norm16(p(k16), Z(D), p(kx), Z(D), p(lw), p(lb), I(ntok), I(D), Fl(1e-6), None)
rk_ = F.layer_norm(kx.bfloat16(), (D,), lw.bfloat16(), lb.bfloat16(), 1e-6)
report("k_norm LayerNorm vs torch", k16.float(), rk_.float(), exact=False)
tg = torch.randn(ntok, D, device=dev).bfloat16()
ape = bf(torch.randn(4, D, device=dev))
pooled = torch.zeros(ntok // 4, D, device=dev)
lib.stbl_glm_pool4(p(pooled), p(k16), p(tg), p(ape), I(0), I(ntok // 4), I(D), I(0), None)
lg = tg.float().view(-1, 4, D) + ape[None]
pr = lg.softmax(dim=1).bfloat16()
rp = (pr * rk_.view(-1, 4, D)).sum(dim=1)
report("k-pool vs torch", pooled, rp.float(), exact=False)

print("errors:", bad)
if bad == 0:
    print("bitwise identical: every counted check")
raise SystemExit(1 if bad else 0)
