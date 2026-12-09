"""Qwen3.8-Flash-Next's dense operators on the GPU (models/qwen4_exp/kernels_*.cu), no model loaded; both forms (vLLM: the 4-bit
checkpoint's, Transformers: the BF16 checkpoint's) wherever they differ.
- bitwise, counted: n positions in one call against n one-position calls (GDN convolution and recurrence with the deferred
  commit, fold, guess and state_fold; QSA's q / k post-processing, selection and attention; the Gated Residual; PLE across its
  ring chunks; the norm); the elementwise steps against torch (Transformers' BF16 arithmetic: silu, the gate mean and its write-
  back coefficients, the write-back, the GDN decay / beta / v, the routed sum by rank and by expert id, the shared expert's
  activation and gate, the FP8 cache write, the copies); the indexer's selection against the same scores ranked on the host
  (512 groups, ties to the smaller group, visible tokens 2051 / 2052 on both sides); with a reference file
  (STBL_QW_OPS_REF, from scripts/qwen/ref_ops/make_refs.py in the vLLM image): b12x's grouped norm (its Triton sum order),
  scaled SiLU, gate mean, combine, combine_norm (the stream and its norm, whose sum order is b12x's own), vLLM's convolution
  update and FP8 cache write;
- reported, not counted (summation orders torch / Triton pick): the norms, the GDN recurrence and l2norm, QSA's norms, RoPE
  and attention, PLE, against torch; b12x's GDN gated norm against the reference file.
The CuTe-derived kernels' multiply-adds in the vLLM form, contracted into fma (1) or separate (0), as the recipe takes them:
STBL_QW_CNORM_FMA (combine_norm) and STBL_QW_GDN_FMA (the GDN prep and recurrence), each unset or empty following STBL_QW_FMA,
and that unset the 4-bit checkpoint's defaults (qround.h: combine_norm 1, GDN 1); the Transformers form always 0.
Each section runs in its own try: one that raises prints its traceback and "SECTION <name> ERROR" and the sections after it still
run (a C++ exception from a kernel entry, or a CUDA fault, still ends or poisons the process); "sections that raised: ..." lists
them at the end and the exit code is then 1.
usage: test_qwen_ops.py   (STBL_QW_OPS_LIB: a library other than ./libstbl.so; seconds, under 2 GB)
"""
import contextlib
import ctypes
import os
import sys
import traceback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.environ.get("STBL_QW_OPS_LIB") or os.path.join(HERE, "libstbl.so"))
P, I = ctypes.c_void_p, ctypes.c_int
dev = "cuda"
bad = 0
torch.manual_seed(0)
BF, FP8 = torch.bfloat16, torch.float8_e4m3fn
VLLM, HF = 0, 1
REF = torch.load(os.environ["STBL_QW_OPS_REF"]) if os.environ.get("STBL_QW_OPS_REF") else None


def fma_switch(k, default):  # as load.cu qw_fma_switches resolves it
    for v in (os.environ.get(k), os.environ.get("STBL_QW_FMA")):
        if v:
            return int(v)
    return default


FCN, FGDN = fma_switch("STBL_QW_CNORM_FMA", 1), fma_switch("STBL_QW_GDN_FMA", 1)
print(f"multiply-adds contracted (vLLM form): combine_norm {FCN}, GDN prep / recurrence {FGDN} | reference file:",
      os.environ.get("STBL_QW_OPS_REF") or "none")


def p(t):
    return P(t.data_ptr()) if t is not None else None


def call(name, *a):
    getattr(lib, "stbl_qw_" + name)(*[x if isinstance(x, (P, type(None))) else (p(x) if torch.is_tensor(x) else I(x)) for x in a], None)
    torch.cuda.synchronize()


def report(name, a, b, exact=True):
    global bad
    a, b = a.float().reshape(-1).cpu(), b.float().reshape(-1).cpu()
    ai, bi = a.view(torch.int32).long(), b.view(torch.int32).long()
    m = ai != bi
    d = int(m.sum().item())
    if exact:
        bad += d
    extra = ""
    if d:  # the relative difference over references not 0; how many differ at a reference of 0; how many by more than 1 BF16 place
        nz = m & (b != 0)
        rel = ((a - b).abs()[nz] / b.abs()[nz]).max().item() if nz.any() else 0.0
        near = m & ((ai < 0) == (bi < 0)) & ((ai - bi).abs() <= 65536)
        extra = (f", max {(ai - bi).abs().max().item()} fp32 ulp, max rel {rel:.3g} (reference not 0), {int((m & (b == 0)).sum())} at a "
                 f"reference of 0, {int((m & ~near).sum())} beyond 1 BF16 place or of the other sign")
    print(f"{name}: {d} of {a.numel()} differ{'' if exact else ' (order check, not counted)'}{extra}")


def ref(*keys):
    if REF is None or any(k not in REF for k in keys):
        print(f"{keys[0][:2]} reference: skipped (no reference file, or its op failed in the image)")
        return None
    return [REF[k].to(dev) for k in keys]


def bf(x):
    return x.to(BF).float()


def w16(*shape, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).to(BF)


def z(*shape):
    return torch.zeros(*shape, device=dev)


def hf_norm(x, w, group):  # Qwen4ExpTextRMSNorm on BF16 values: fp32, (1 + w), one rounding
    xs = x.float().reshape(*x.shape[:-1], -1, group)
    o = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2)
    return (o * (1.0 + w.float())).to(BF)


SECTION_ERRORS = []


@contextlib.contextmanager
def section(name):  # one section raising prints its traceback and "SECTION <name> ERROR"; the sections after it still run
    try:
        yield
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print(f"SECTION {name} ERROR", flush=True)
        SECTION_ERRORS.append(name)


D, S, H4, L = 2560, 4, 10240, 320

# ---- 1. Gated Residual
n = 5
X, o, injl = bf(torch.randn(n, H4, device=dev)), bf(torch.randn(n, D, device=dev)), bf(torch.randn(n, S, device=dev) * 2)
wn, G, dlr = w16(H4, scale=0.1), bf(torch.randn(n, H4, device=dev) * 3), bf(torch.randn(n, L, device=dev) * 4)
with section("hc"):
    for m in (VLLM, HF):
        tag = "vllm" if m == VLLM else "hf"
        N = z(n, H4)
        call("hc_norm", N, X, wn, n, m)
        N1 = torch.cat([(lambda t: (call("hc_norm", t, X[j:j + 1].contiguous(), wn, 1, m), t)[1])(z(1, H4)) for j in range(n)])
        report(f"hc_norm {tag} 5 positions = 5 single", N, N1)
        report(f"hc_norm {tag} vs Transformers' norm", N, hf_norm(X, wn, D), exact=False)
        a = z(n, L)
        call("hc_lowrank_act", a, dlr, n, m)
        if m == HF:
            report("hc_lowrank_act hf vs F.silu(bf16(d / 4))", a, F.silu((dlr.to(BF) / 4)).float())
        x, inj = z(n, D), z(n, S)
        call("hc_mix", x, inj, N, G, injl, n, m)
        if m == HF:
            rx = (torch.sigmoid(G.to(BF)).view(n, S, D) * N.to(BF).view(n, S, D)).mean(dim=-2)
            report("hc_mix hf vs torch (sigmoid, BF16 product, mean)", x, rx.float())
            report("hc_mix hf inj vs 2 sigmoid(injl / 4)", inj, (2 * torch.sigmoid(injl.to(BF) / 4)).float())
            Xo = z(n, H4)
            call("hc_combine", Xo, X, o, inj, n, 2)
            rX = (X.to(BF).view(n, S, D) + o.to(BF)[:, None, :] * inj.to(BF)[..., None]).float().view(n, H4)
            report("hc_combine hf vs X + bf16(o inj)", Xo, rX)
            Xo2, N2 = z(n, H4), z(n, H4)
            call("hc_combine_norm", Xo2, N2, X, o, inj, wn, n, 2, 0)
            report("hc_combine_norm hf stream", Xo2, rX)
            report("hc_combine_norm hf norm vs Transformers' norm", N2, hf_norm(rX, wn, D), exact=False)
        else:
            report("hc_mix vllm inj = the raw logits", inj, injl)
            Xo2, N2 = z(n, H4), z(n, H4)
            call("hc_combine_norm", Xo2, N2, X, o, injl, wn, n, 0, FCN)
            Xo3, N3 = z(n, H4), z(n, H4)
            for j in range(n):
                call("hc_combine_norm", Xo3[j:j + 1], N3[j:j + 1], X[j:j + 1].contiguous(), o[j:j + 1].contiguous(), injl[j:j + 1].contiguous(),
                     wn, 1, 0, FCN)
            report("hc_combine_norm vllm 5 positions = 5 single (stream, norm)", torch.cat([Xo2, N2]), torch.cat([Xo3, N3]))
with section("hc vs b12x"):
    r = ref("hc_X", "hc_w", "hc_pd", "hc_G", "hc_o", "hc_injl", "hc_N", "hc_a", "hc_x", "hc_comb", "hc_comb2", "hc_N2")
    if r:
        rX_, rw, rpd, rG, ro, rinj, rN, ra, rxm, rc, rc2, rN2 = r
        n_ = rX_.shape[0]
        N = z(n_, H4)
        call("hc_norm", N, rX_.float(), rw, n_, VLLM)
        report("hc_norm vllm vs b12x grouped_rmsnorm", N, rN)
        a = z(n_, L)
        call("hc_lowrank_act", a, rpd.float(), n_, VLLM)
        report("hc_lowrank_act vllm vs b12x scaled_silu", a, ra)
        x, inj = z(n_, D), z(n_, S)
        call("hc_mix", x, inj, rN.float(), rG.float(), rinj.float(), n_, VLLM)
        report("hc_mix vllm vs b12x gate_mean", x, rxm)
        Xo = z(n_, H4)
        call("hc_combine", Xo, rX_.float(), ro.float(), rinj.float(), n_, 1)
        report("hc_combine vllm (fma) vs b12x combine", Xo, rc)
        Xo2, N2 = z(n_, H4), z(n_, H4)
        call("hc_combine_norm", Xo2, N2, rX_.float(), ro.float(), rinj.float(), rw, n_, 0, FCN)
        report("hc_combine_norm vllm stream vs b12x combine_norm", Xo2, rc2)
        report("hc_combine_norm vllm norm vs b12x combine_norm (its block sum order)", N2, rN2)

# ---- 2. GDN
CH, KH, VH, HD, RR = 10240, 16, 48, 128, 11
cw = w16(CH, 4, scale=0.5)
T = 7
xs = bf(torch.randn(T, CH, device=dev))
with section("gdn_conv"):
    for m in (VLLM, HF):
        tag = "vllm" if m == VLLM else "hf"
        ringA, ringB = z(RR, CH), z(RR, CH)
        oa, ob = z(T, CH), z(T, CH)
        call("gdn_conv", oa, ringA, xs, cw, T, 0, RR, 1, m)
        for j in range(T):
            call("gdn_conv", ob[j:j + 1], ringB, xs[j:j + 1].contiguous(), cw, 1, j, RR, 1, m)
        report(f"gdn_conv {tag} 7 positions = 7 single", oa, ob)
        if m == HF:
            rc = F.conv1d(F.pad(xs.t()[None].to(BF), (3, 0)), cw[:, None, :], groups=CH)[0].t()
            report("gdn_conv hf vs F.conv1d + silu (BF16)", oa, F.silu(rc).float(), exact=False)
with section("gdn_conv vs vLLM"):
    r = ref("cv_w", "cv_state", "cv_x", "cv_y5", "cv_y1")
    if r:
        rw, rst, rx, ry5, ry1 = r
        for cnt, ry in ((5, ry5), (1, ry1)):
            ring = z(RR, CH)
            ring[0:3] = rst[0].t().float()  # positions 0..2 = the state, oldest first
            out = z(cnt, CH)
            call("gdn_conv", out, ring, rx[0, :, :cnt].t().contiguous().float(), rw, cnt, 3, RR, 1, VLLM)
            report(f"gdn_conv vllm {cnt} positions vs vLLM causal_conv1d_update", out, ry[0, :, :cnt].t())

with section("gdn_prep"):
    rr = lib.stbl_qw_gdn_rec_row(ctypes.c_int(48))
    A_log, dt_b = w16(VH, scale=0.5), w16(VH, scale=0.5)
    av, bv = bf(torch.randn(T, VH, device=dev) * 3), bf(torch.randn(T, VH, device=dev) * 2)
    av[0, 0] = 25.0  # softplus past 20
    qkv = oa
    for m in (VLLM, HF):
        tag = "vllm" if m == VLLM else "hf"
        rec, qn = z(T, rr), z(T, KH, HD)
        call("gdn_prep", rec, qn, qkv, av, bv, A_log, dt_b, T, m, FGDN if m == VLLM else 0)
        vrec = rec[:, KH * HD:].view(T, VH, HD + 2)
        report(f"gdn_prep {tag} v", vrec[..., :HD], qkv[:, 2 * KH * HD:].view(T, VH, HD))
        rg = -torch.exp(A_log.float()) * F.softplus(av + dt_b.float())
        report(f"gdn_prep {tag} g vs -exp(A_log) softplus(a + dt_bias)", vrec[..., HD], rg)
        if m == HF:
            report("gdn_prep hf beta vs sigmoid(b) in BF16", vrec[..., HD + 1], torch.sigmoid(bv.to(BF)).float())
        else:
            report("gdn_prep vllm beta (rcp.approx) vs bf16(1 / (1 + exp(-b)))", vrec[..., HD + 1], bf(1 / (1 + torch.exp(-bv))), exact=False)
        l2 = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)
        report(f"gdn_prep {tag} k (l2norm)", rec[:, :KH * HD].view(T, KH, HD), l2(qkv[:, KH * HD:2 * KH * HD].view(T, KH, HD)), exact=False)
        report(f"gdn_prep {tag} q (l2norm / sqrt(128))", qn, l2(qkv[:, :KH * HD].view(T, KH, HD)) * 0.0883883461356163, exact=False)


def run_rec(S_, rec_old, fold, rec_new, q, n_, commit, write=1):
    o_ = z(max(n_, 1), VH, HD)
    call("gdn_rec", S_, rec_old, fold, rec_new, q, o_, n_, commit, write, FGDN)
    return o_


with section("gdn_rec"):
    S0 = torch.randn(VH, HD, HD, device=dev) * 0.1  # [h][v][k]
    Sa, Sb = S0.clone(), S0.clone()
    oa_ = run_rec(Sa, None, 0, rec, qn, T, 1)
    ob_ = torch.cat([run_rec(Sb, None, 0, rec[j:j + 1].contiguous(), qn[j:j + 1].contiguous(), 1, 1) for j in range(T)])
    report("gdn_rec 7 positions = 7 single (outputs)", oa_, ob_)
    report("gdn_rec 7 positions = 7 single (state)", Sa, Sb)
    Sc = S0.clone()
    ov = run_rec(Sc, None, 0, rec[:4].contiguous(), qn[:4].contiguous(), 4, 0)
    report("gdn_rec verify leaves the committed state", Sc, S0)
    report("gdn_rec verify outputs = committed outputs", ov, oa_[:4])
    o_next = run_rec(Sc, rec[:4].contiguous(), 2, rec[2:3].contiguous(), qn[2:3].contiguous(), 1, 0)
    Sd = S0.clone()
    run_rec(Sd, None, 0, rec[:2].contiguous(), qn[:2].contiguous(), 2, 1)
    report("gdn_rec fold of the kept 2 = commit 2", Sc, Sd)
    report("gdn_rec next forward after the rollback", o_next, oa_[2:3])
    Se = Sc.clone()
    run_rec(Se, rec[2:3].contiguous(), 1, None, None, 0, 0)
    run_rec(Sd, None, 0, rec[2:3].contiguous(), qn[2:3].contiguous(), 1, 1)
    report("gdn_rec state_fold = commit", Se, Sd)
    Sg = S0.clone()
    run_rec(Sg, None, 0, rec[:3].contiguous(), qn[:3].contiguous(), 3, 0, write=0)
    report("gdn_rec guess writes nothing", Sg, S0)
    Sr, outs = S0.transpose(1, 2).clone(), []  # torch_recurrent_gated_delta_rule's [h][k][v]
    for j in range(T):
        kk = rec[j, :KH * HD].view(KH, HD).repeat_interleave(3, 0)
        qq = qn[j].repeat_interleave(3, 0)
        vr = rec[j, KH * HD:].view(VH, HD + 2)
        Sr = Sr * torch.exp(vr[:, HD])[:, None, None]
        delta = (vr[:, :HD] - (Sr * kk[..., None]).sum(-2)) * vr[:, HD + 1:HD + 2]
        Sr = Sr + kk[..., None] * delta[:, None, :]
        outs.append((Sr * qq[..., None]).sum(-2))
    report("gdn_rec vs torch recurrent (outputs)", oa_, bf(torch.stack(outs)), exact=False)
    report("gdn_rec vs torch recurrent (state)", Sa, Sr.transpose(1, 2), exact=False)
with section("gdn_out"):
    og, zg, wg = bf(torch.randn(3, VH * HD, device=dev)), bf(torch.randn(3, VH * HD, device=dev) * 2), w16(HD, scale=0.5)
    for m in (VLLM, HF):
        out = z(3, VH * HD)
        call("gdn_out", out, og, zg, wg, 3, m)
        xv = og.view(3, VH, HD)
        rn = (wg * (xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + 1e-6)).to(BF)).float() * torch.sigmoid(zg.view(3, VH, HD))
        report(f"gdn_out {'vllm' if m == VLLM else 'hf'} vs Transformers' gated norm", out, bf(rn.reshape(3, -1)), exact=False)
with section("gdn_out vs b12x"):
    r = ref("gn_o", "gn_z", "gn_w", "gn_out")
    if r:
        out = z(3, VH * HD)
        call("gdn_out", out, r[0].float().reshape(3, -1).contiguous(), r[1].float().reshape(3, -1).contiguous(), r[2], 3, VLLM)
        report("gdn_out vllm vs b12x gated norm", out, r[3].reshape(3, -1), exact=False)

# ---- 3. QSA
QH, KVH, AHD, ROT, IH, ID = 24, 2, 256, 64, 4, 128
ctx = 6000
inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
fr = torch.arange(ctx, dtype=torch.float32)[:, None] * inv[None]
cs = torch.cat([fr.cos(), fr.sin()], 1).to(dev).contiguous()  # [ctx][cos 32 | sin 32] fp32 (the kernels round to BF16)


def rope_bf16(x, pos):  # x [..., d] BF16 tensor, positions pos [rows]: eager BF16 RoPE on the first 64 dims
    c, s = cs[pos, :ROT // 2].to(BF), cs[pos, ROT // 2:].to(BF)
    c, s = torch.cat([c, c], -1), torch.cat([s, s], -1)
    while c.dim() < x.dim():
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    xr, xp = x[..., :ROT], x[..., ROT:]
    rot = torch.cat([-xr[..., ROT // 2:], xr[..., :ROT // 2]], -1)
    return torch.cat([xr * c + rot * s, xp], -1)


n, pos0 = 8, 2045
qraw, kraw = bf(torch.randn(n, QH * 2 * AHD, device=dev)), bf(torch.randn(n, KVH * AHD, device=dev) * 2)
qnw, knw = w16(AHD, scale=0.2), w16(AHD, scale=0.2)
with section("qk_post"):
    for m in (VLLM, HF):
        tag = "vllm" if m == VLLM else "hf"
        q, gate, k = z(n, QH * AHD), z(n, QH * AHD), z(n, KVH * AHD)
        call("qk_post", q, gate, k, qraw, kraw, qnw, knw, cs, pos0, n, m)
        q1, g1, k1 = z(n, QH * AHD), z(n, QH * AHD), z(n, KVH * AHD)
        for j in range(n):
            call("qk_post", q1[j:j + 1], g1[j:j + 1], k1[j:j + 1], qraw[j:j + 1].contiguous(), kraw[j:j + 1].contiguous(), qnw, knw, cs, pos0 + j, 1, m)
        report(f"qk_post {tag} 8 positions = 8 single (q)", q, q1)
        report(f"qk_post {tag} 8 positions = 8 single (gate)", gate, g1)
        report(f"qk_post {tag} 8 positions = 8 single (k)", k, k1)
        report(f"qk_post {tag} gate copy", gate, qraw.view(n, QH, 2 * AHD)[..., AHD:].reshape(n, -1))
        pos = torch.arange(pos0, pos0 + n, device=dev)
        rq = rope_bf16(hf_norm(qraw.view(n, QH, 2 * AHD)[..., :AHD], qnw, AHD), pos).float()
        report(f"qk_post {tag} q vs eager norm + RoPE", q, rq, exact=False)
with section("kv_write"):
    kc8, vc8 = torch.zeros(ctx, KVH, AHD, device=dev, dtype=torch.uint8), torch.zeros(ctx, KVH, AHD, device=dev, dtype=torch.uint8)
    kb, vb = torch.zeros(ctx, KVH, AHD, device=dev, dtype=BF), torch.zeros(ctx, KVH, AHD, device=dev, dtype=BF)
    kall, vall = bf(torch.randn(ctx, KVH * AHD, device=dev) * 3), bf(torch.randn(ctx, KVH * AHD, device=dev) * 3)
    kall[0, :4] = bf(torch.tensor([500.0, -500.0, 464.0, 1e-3], device=dev))  # BF16 values, as every K / V row the kernel gets
    for c0 in range(0, ctx, 8):
        c = min(8, ctx - c0)
        call("kv_write", kc8, vc8, kall[c0:c0 + c].contiguous(), vall[c0:c0 + c].contiguous(), c0, c, 1, 1)
        call("kv_write", kb, vb, kall[c0:c0 + c].contiguous(), vall[c0:c0 + c].contiguous(), c0, c, 0, 0)
    fp8ref = lambda t: t.clamp(-448, 448).to(FP8).view(torch.uint8)
    report("kv_write FP8 vs saturating e4m3", torch.cat([kc8, vc8]).float(), fp8ref(torch.cat([kall, vall]).view(-1, KVH, AHD)).float())
    report("kv_write BF16 copy", torch.cat([kb, vb]).float(), torch.cat([kall, vall]).view(-1, KVH, AHD))
with section("kv_write vs vLLM"):
    r = ref("kv_k", "kv_v", "kv_kc", "kv_vc")
    if r:
        T6 = r[0].shape[0]
        kt, vt = torch.zeros(T6, KVH, AHD, device=dev, dtype=torch.uint8), torch.zeros(T6, KVH, AHD, device=dev, dtype=torch.uint8)
        call("kv_write", kt, vt, r[0].float().reshape(T6, -1).contiguous(), r[1].float().reshape(T6, -1).contiguous(), 0, T6, 1, 1)
        report("kv_write FP8 vs vLLM reshape_and_cache_flash (bytes)", torch.cat([kt, vt]).float(), torch.cat([r[2], r[3]]).float())

    # indexer over the whole context: raw keys, pools, then the selection for positions on both sides of 2051 / 2052 visible
with section("idx_post / idx_pool"):
    qk_all = bf(torch.randn(ctx, IH * ID + ID, device=dev) * 2)
    iqw, ikw = w16(ID, scale=0.2), w16(ID, scale=0.2)
    iq_all, ik = z(ctx, IH, ID), torch.zeros(ctx, ID, device=dev, dtype=BF)
    for c0 in range(0, ctx, 8):
        call("idx_post", iq_all[c0:c0 + 8], ik, qk_all[c0:c0 + 8].contiguous(), iqw, cs, c0, 8, 0)
    report("idx_post raw keys (BF16 copy)", ik.float(), qk_all[:, IH * ID:])
    pos_all = torch.arange(ctx, device=dev)
    report("idx_post q vs eager norm + RoPE", iq_all, rope_bf16(hf_norm(qk_all[:, :IH * ID].view(ctx, IH, ID), iqw, ID), pos_all).float(),
           exact=False)
    NG = ctx // 4
    gk = z(NG + 1, ID)
    call("idx_pool", gk, ik, ikw, cs, 0, NG, 0)
    rp = rope_bf16(hf_norm(ik[:NG * 4].float().view(NG, 4, ID).mean(1).to(BF), ikw, ID), torch.arange(NG, device=dev) * 4).float()
    report("idx_pool vs eager mean + norm + RoPE", gk[:NG], rp, exact=False)


def host_scores(iqj, gkr):  # the kernel's order: lane l sums dims l + 32 e, the butterfly, relu, heads from 0, the scale
    iqj, gkr = iqj.float().cpu(), gkr.float().cpu()
    sc = torch.zeros(gkr.shape[0])
    for h in range(IH):
        lanes = torch.zeros(gkr.shape[0], 32)
        for e in range(4):
            lanes = lanes + iqj[h, 32 * e:32 * e + 32][None] * gkr[:, 32 * e:32 * e + 32]
        idx = torch.arange(32)
        for d in (1, 2, 4, 8, 16):
            lanes = lanes + lanes[:, idx ^ d]
        sc = sc + lanes[:, 0].clamp_min(0)
    return sc * 0.0883883461356163


def host_select(sc, p):
    G = (p + 1) // 4
    if G <= 512:
        groups = list(range(G))
    else:
        order = sorted(range(G), key=lambda g: (-sc[g].item(), g))
        groups = sorted(order[:512])
    return [4 * g + e for g in groups for e in range(4)] + list(range(4 * G, p + 1))


SEL_CAP = (512 * 4 + 3 + (8 - 2) + 7) // 8 * 8  # kq_dense.h KQ_SEL_CAP: a selection row (the kernels' stride)


def select(pos0_, n_, gkr, iqr):
    sel, nsel = torch.zeros(n_, SEL_CAP, dtype=torch.int32, device=dev), torch.zeros(n_, dtype=torch.int32, device=dev)
    score = z(n_, ctx // 4 + 1)
    call("idx_select", sel, nsel, score, ctx // 4 + 1, iqr, gkr, pos0_, n_, SEL_CAP, 0)
    return sel, nsel


with section("idx_select"):
    for label, gkr in (("random", gk), ("10 distinct keys: ties", gk[torch.arange(NG + 1, device=dev) % 10].contiguous())):
        for pos0_ in (2045, 5000):
            n_ = 8
            iqr = iq_all[pos0_:pos0_ + n_].contiguous()
            sel, nsel = select(pos0_, n_, gkr, iqr)
            miss = 0
            for j in range(n_):
                want = host_select(host_scores(iqr[j], gkr[:NG]), pos0_ + j)
                got = sel[j, :nsel[j]].tolist()
                miss += int(got != want)
            bad += miss
            print(f"idx_select {label}, positions {pos0_}..{pos0_ + n_ - 1} (visible {pos0_ + 1}..{pos0_ + n_}): {miss} of {n_} positions differ "
                  f"from the host ranking")
            s1 = [select(pos0_ + j, 1, gkr, iqr[j:j + 1].contiguous()) for j in range(n_)]
            report(f"idx_select {label} {pos0_}: 8 positions = 8 single", torch.cat([sel, nsel[:, None]], 1).float(),
                   torch.cat([torch.cat([a, b[:, None]], 1) for a, b in s1]).float())

with section("qsa_attn"):
    sel, nsel = select(2045, 8, gk, iq_all[2045:2053].contiguous())  # visible 2046..2053: dense up to 2051, sparse from 2052
    qg = bf(torch.randn(8, QH * 2 * AHD, device=dev))
    for m, fp8 in ((VLLM, 1), (HF, 0), (VLLM, 0), (HF, 1)):
        tag = f"{'vllm' if m == VLLM else 'hf'} {'FP8' if fp8 else 'BF16'}"
        kc_, vc_ = (kc8, vc8) if fp8 else (kb, vb)
        q, gate, k = z(8, QH * AHD), z(8, QH * AHD), z(8, KVH * AHD)
        call("qk_post", q, gate, k, qg, kraw, qnw, knw, cs, 2045, 8, m)
        oatt = z(8, QH * AHD)
        call("qsa_attn", oatt, q, gate, kc_, vc_, sel, nsel, 2045, 8, fp8, m, 0, 1, None)
        o1 = z(8, QH * AHD)
        for j in range(8):
            call("qsa_attn", o1[j:j + 1], q[j:j + 1].contiguous(), gate[j:j + 1].contiguous(), kc_, vc_, sel[j:j + 1].contiguous(),
                 nsel[j:j + 1].contiguous(), 2045 + j, 1, fp8, m, 0, 1, None)
        report(f"qsa_attn {tag} 8 positions = 8 single", oatt, o1)
        kd = (kc_.view(FP8) if fp8 else kc_).float().to(BF)
        vd = (vc_.view(FP8) if fp8 else vc_).float().to(BF)
        want = []
        for j in range(8):
            t = sel[j, :nsel[j]].long()
            qj = q[j].view(QH, AHD).to(BF)
            kh, vh = kd[t].repeat_interleave(12, 1).transpose(0, 1), vd[t].repeat_interleave(12, 1).transpose(0, 1)  # [24][t][256]
            lg = (qj[:, None, :] @ kh.transpose(1, 2))[:, 0] * (1 / 16)
            pr = torch.softmax(lg.float(), -1).to(BF)
            oj = (pr[:, None, :] @ vh)[:, 0]
            want.append((torch.sigmoid(gate[j].view(QH, AHD).to(BF)) * oj).float().reshape(-1))
        report(f"qsa_attn {tag} vs eager attention (visible 2046..2053)", oatt, torch.stack(want), exact=False)

# ---- 4. PLE (20 positions: several ring chunks)
with section("ple"):
    n, PR = 20, 17
    key, val = bf(torch.randn(n, H4, device=dev)), bf(torch.randn(n, D, device=dev))
    Xp = bf(torch.randn(n, H4, device=dev))
    kn, qn_, un, pw = w16(H4, scale=0.2), w16(H4, scale=0.2), w16(H4, scale=0.2), w16(H4, 4, scale=0.5)
    for m in (VLLM, HF):
        tag = "vllm" if m == VLLM else "hf"
        XA, XB, ringA, ringB = Xp.clone(), Xp.clone(), z(PR, H4), z(PR, H4)
        call("ple", XA, key.clone(), val, kn, qn_, un, pw, ringA, PR, 0, n, 1, m)
        for j in range(n):
            call("ple", XB[j:j + 1], key[j:j + 1].clone(), val[j:j + 1].contiguous(), kn, qn_, un, pw, ringB, PR, j, 1, 1, m)
        report(f"ple {tag} 20 positions = 20 single", torch.cat([XA, ringA]), torch.cat([XB, ringB]))
        kq = hf_norm(key, kn, D).view(n, S, D)
        qq = hf_norm(Xp, qn_, D).view(n, S, D)
        g = (kq * qq).sum(-1, keepdim=True) / (2560 ** 0.5)
        g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
        V = (torch.sigmoid(g) * val.to(BF)[:, None, :]).flatten(-2)
        U = hf_norm(V, un, D)
        cv = F.silu(F.conv1d(F.pad(U.t()[None], (9, 0)), pw[:, None, :], groups=H4, dilation=3))[0].t()
        report(f"ple {tag} vs Transformers' PLE", XA, (Xp.to(BF) + (V + cv)).float(), exact=False)
with section("ngram_bf16"):
    rows = torch.randn(3, 16, 160, device=dev).to(BF)
    e = z(3, D)
    call("ngram_bf16", e, rows, 3)
    report("ngram_bf16 copy", e, rows.float().view(3, D))

# ---- 5. misc
with section("rms1p"):
    x = bf(torch.randn(6, D, device=dev))
    for m in (VLLM, HF):
        out, out1 = z(6, D), z(6, D)
        call("rms1p", out, x, wn[:D], 6, D, m)
        for j in range(6):
            call("rms1p", out1[j:j + 1], x[j:j + 1].contiguous(), wn[:D], 1, D, m)
        report(f"rms1p {'vllm' if m == VLLM else 'hf'} 6 rows = 6 single", out, out1)
        report(f"rms1p {'vllm' if m == VLLM else 'hf'} vs Transformers' norm", out, hf_norm(x, wn[:D], D), exact=False)
with section("shared_act"):
    gs, us = bf(torch.randn(4, 640, device=dev) * 4), bf(torch.randn(4, 640, device=dev) * 4)
    for m in (VLLM, HF):
        mid = z(4, 640)
        call("shared_act", mid, gs, us, 4, m)
        if m == HF:
            report("shared_act hf vs bf16(bf16(silu(g)) * u)", mid, (F.silu(gs.to(BF)) * us.to(BF)).float())
        else:
            report("shared_act vllm (div.full) vs bf16(g / (1 + exp(-g)) * u)", mid, bf(gs / (1 + torch.exp(-gs)) * us), exact=False)
sh, sg = bf(torch.randn(4, D, device=dev)), bf(torch.randn(4, device=dev) * 2)
with section("shared_gate"):
    out = z(4, D)
    call("shared_gate", out, sh, sg, 4, 0)
    report("shared_gate vs bf16(bf16(sigmoid(g)) * sh)", out, (torch.sigmoid(sg.to(BF))[:, None] * sh.to(BF)).float())
with section("moe_sum"):
    n, K = 6, 10
    eo = bf(torch.randn(n, K, D, device=dev) * 2)
    wt = torch.rand(n, K) / K
    ids = torch.stack([torch.randperm(512)[:K] for _ in range(n)]).int()
    for m in (VLLM, HF):
        out, out16 = z(n, D), z(n, D)
        call("moe_sum", out, eo, None, sh[:1].expand(n, D).contiguous(), P(wt.data_ptr()), P(ids.data_ptr()), n, K, m)
        call("moe_sum", out16, None, eo.to(BF).contiguous(), sh[:1].expand(n, D).contiguous(), P(wt.data_ptr()), P(ids.data_ptr()), n, K, m)
        acc = torch.zeros(n, D, device=dev, dtype=BF)
        for j in range(n):
            order = sorted(range(K), key=lambda t: ids[j, t].item()) if m == HF else range(K)
            for t in order:
                w_ = torch.tensor(wt[j, t].item(), device=dev)
                term = (eo[j, t].to(BF) * w_.to(BF)) if m == HF else (eo[j, t] * w_).to(BF)
                acc[j] = acc[j] + term
        want = (acc + sh[:1].to(BF)) if m == HF else (acc.float() + sh[:1]).to(BF)
        report(f"moe_sum {'vllm (rank order, fp32 weights)' if m == VLLM else 'hf (expert id order, BF16 weights)'} vs torch", out, want.float())
        report(f"moe_sum {'vllm' if m == VLLM else 'hf'} BF16-stored outputs = fp32-stored", out16, out)

print("errors:", bad)
print("sections that raised:", ", ".join(SECTION_ERRORS) or "none")
if bad == 0 and not SECTION_ERRORS:
    print("bitwise identical: every counted check")
raise SystemExit(1 if bad or SECTION_ERRORS else 0)
