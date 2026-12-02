"""The operators added for Hy4-flash (kernels.h, ops/*.cu) on the GPU: the multi-column BF16 expert GEMV against one-column
calls (bitwise), and the others against the reference arithmetic written in torch the way Transformers PR #50903 c2ec850
(modeling_hy_v4_flash.py, integrations/moe.py grouped_mm_experts_forward) computes it, BF16 tensors op by op.

Bitwise where the reference's order is fixed (elementwise ops, the expert columns); where torch picks its own summation
order (the fp32 expert sum, the pooling's linears, the group scores) it prints how many values differ and by how many ULPs, so
the order the engine chose can be checked against torch's.

usage: test_hy4_ops.py   (seconds, under 1 GB)
"""
import ctypes
import os

import torch
import torch.nn.functional as F

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I, Z, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
dev = "cuda"
p = lambda t: P(t.data_ptr())
bad = 0
torch.manual_seed(0)


def report(name, a, b, exact=True):
    global bad
    torch.cuda.synchronize()
    d = (a != b).sum().item()
    if exact:
        bad += d
    ulp = 0
    if d:
        ai, bi = a.float().contiguous().view(torch.int32), b.float().contiguous().view(torch.int32)
        ulp = (ai.long() - bi.long()).abs().max().item()
    print(f"{name}: {d} of {a.numel()} differ{'' if exact else ' (order check, not counted)'}" + (f", max {ulp} fp32 ulp" if d else ""))


# 1. router scores: sigmoid in fp32 (HYV4FlashTopkRouter.forward `router_logits.sigmoid()`)
x = torch.randn(8 * 512, device=dev) * 4
y = x.clone()
lib.stbl_sigmoid(p(y), I(y.numel()), None)
report("sigmoid", y, x.sigmoid())

# 2. BF16 expert columns: each column bit for bit stbl_gemv_bf16 on it alone
for rows, k in ((3072, 1536), (1536, 1536)):
    for cols in ([1, 1, 2, 1], [3, 1, 8, 2, 5, 1, 1, 4], [8] * 8, [1] * 16):
        nm = len(cols)
        ws = [torch.randn(rows, k, device=dev).bfloat16() for _ in range(nm)]
        xs = [[torch.randn(k, device=dev).bfloat16().float() for _ in range(8)] for _ in range(nm)]
        ya = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
        yb = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
        W = (P * nm)(*[w.data_ptr() for w in ws]); NC = (I * nm)(*cols)
        X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
        Y = (P * (nm * 8))(*[ya[j][c].data_ptr() for j in range(nm) for c in range(8)])
        assert lib.stbl_gemv_bf16_cols(W, NC, X, Y, I(nm), I(rows), I(k), I(1), None) == 1
        for j in range(nm):
            for c in range(cols[j]):
                lib.stbl_gemv_bf16(p(yb[j][c]), p(ws[j]), p(xs[j][c]), I(rows), I(k), I(1), I(0), None)
        a = torch.cat([ya[j][c] for j in range(nm) for c in range(cols[j])])
        b = torch.cat([yb[j][c] for j in range(nm) for c in range(cols[j])])
        report(f"bf16 cols {rows}x{k} {cols}", a, b)

# 3. the routed experts' SwiGLU on merged gate / up rows (HYV4FlashExperts._apply_gate), BF16 op by op
cnt, inter, lim = 24, 1536, 10.0
gu = (torch.randn(cnt, 2 * inter, device=dev) * 6).bfloat16()
mid = torch.empty(cnt, inter, device=dev)
gu32 = gu.float()
lib.stbl_swiglu2_bf16(p(mid), p(gu32), I(cnt), I(inter), Fl(lim), None)
gate, up = gu.chunk(2, dim=-1)
ref = F.silu(gate.clamp(min=None, max=lim)) * up.clamp(min=-lim, max=lim)
report("swiglu2 bf16 (clamped)", mid, ref.float())
# no clamp: HYV4FlashMLP act_fn(gate_proj(x)) * up_proj(x)
g, u = (torch.randn(4, 13824, device=dev) * 6).bfloat16(), (torch.randn(4, 13824, device=dev) * 6).bfloat16()
out = torch.empty(4, 13824, device=dev)
g32, u32 = g.float(), u.float()  # kept alive until the kernel has run
lib.stbl_silu_mul_bf16(p(out), p(g32), p(u32), I(out.numel()), None)
report("silu*mul bf16", out, (F.silu(g) * u).float())

# 4. the routed sum in grouped_mm's precision: BF16 outputs times fp32 weights, summed in fp32 by sum(dim=1), one rounding;
# the engine adds in expert-id order (the order torch.topk(sorted=False) is assumed to give): checked against torch's sum
n, K, dim = 8, 16, 1536
eo = (torch.randn(n, K, dim, device=dev) * 3).bfloat16()
w = torch.rand(n, K, device=dev) / 4
ids = torch.stack([torch.randperm(512, device=dev)[:K] for _ in range(n)])
order = ids.argsort(dim=1)  # terms by expert id
out = torch.empty(n, dim, device=dev)
wo = torch.gather(w, 1, order).cpu()
eo32 = eo.float()
lib.stbl_moe_sum_w(p(out), p(eo32), None, (Fl * (n * K))(*wo.flatten().tolist()), (I * (n * K))(*order.cpu().flatten().tolist()),
                   I(n), I(K), I(dim), I(1), None)
eo_s = torch.gather(eo, 1, order[:, :, None].expand(n, K, dim))
ref = (eo_s * torch.gather(w, 1, order)[:, :, None]).sum(dim=1).to(torch.bfloat16)  # weighted_out.view(...).sum(dim=1)
report("moe sum by id vs torch sum(dim=1)", out, ref.float(), exact=False)
seq = torch.zeros(n, dim, device=dev)
for t in range(K):
    seq = seq + eo_s[:, t].float() * torch.gather(w, 1, order)[:, t:t + 1]
report("moe sum by id vs sequential fp32", out, seq.bfloat16().float())

# 5. interleaved RoPE: table from the reference's inv_freq (compute_default_rope_parameters on the host), cos / sin of the
# fp32 angles on the device rounded to BF16; apply_rotary_pos_emb in fp32 (no FMA), BF16 out
for base in (10000.0, 10000000.0):
    rope, ctx = 64, 4096
    inv = 1.0 / (base ** (torch.arange(0, rope, 2, dtype=torch.float) / rope))
    table = torch.empty(ctx, rope // 2, 2, device=dev)
    inv_d = inv.to(dev)
    lib.stbl_rope_table_il(p(table), p(inv_d), I(rope), I(ctx), None)
    pos = torch.arange(ctx, device=dev)
    freqs = pos[:, None].float() * inv_d
    report(f"rope table cos (theta {base:g})", table[..., 0], freqs.cos().bfloat16().float())
    report(f"rope table sin (theta {base:g})", table[..., 1], freqs.sin().bfloat16().float())
    heads, width, pos0, nn = 32, 256, 1234, 6
    q = (torch.randn(nn, heads, width, device=dev)).bfloat16()
    qe = q.float().clone()
    lib.stbl_rope_il(p(qe), Z(heads * width), I(nn), I(heads), I(width), I(width - rope), I(rope), p(table), I(pos0), None)
    cos = freqs.cos().bfloat16()[pos0:pos0 + nn].repeat_interleave(2, dim=-1)[:, None, :]
    sin = freqs.sin().bfloat16()[pos0:pos0 + nn].repeat_interleave(2, dim=-1)[:, None, :]
    qr = q[..., width - rope:]
    rot = torch.stack((-qr[..., 1::2], qr[..., 0::2]), dim=-1).flatten(-2)
    ref = torch.cat([q[..., :width - rope].float(), ((qr.float() * cos) + (rot.float() * sin)).bfloat16().float()], dim=-1)
    report(f"rope interleaved (theta {base:g})", qe, ref)

# 6. IndexPool: pooled group keys (pool_groups + key_norm + RoPE at the group start) and the group scores
G, D = 40, 128
tk = (torch.randn(G * 4, D, device=dev)).bfloat16()
wkv, wg = torch.randn(D, D, device=dev) / 11, torch.randn(D, D, device=dev) / 11
ape, kw = torch.randn(4, D, device=dev) / 10, (torch.rand(D, device=dev) + 0.5).bfloat16().float()
inv = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float) / 64))
table = torch.empty(G * 4, 32, 2, device=dev)
lib.stbl_rope_table_il(p(table), p(inv.to(dev)), I(64), I(G * 4), None)
out = torch.empty(G, D, device=dev)
lib.stbl_pool4_keys(p(out), p(tk), I(0), I(G), p(wkv), p(wg), p(ape), p(kw), Fl(1e-5), p(table), I(64), None)
grouped = tk.view(G, 4, D).float()
values, gates = grouped @ wkv.T, grouped @ wg.T + ape
pooled = (values * gates.softmax(dim=1)).sum(dim=1)
hs = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + 1e-5)
keys = (kw * hs).bfloat16()
cs = table[0::4]  # each group's first position
c2, s2 = cs[..., 0].repeat_interleave(2, -1), cs[..., 1].repeat_interleave(2, -1)
kr = keys[:, 64:]
rot = torch.stack((-kr[:, 1::2], kr[:, 0::2]), dim=-1).flatten(-2)
ref = torch.cat([keys[:, :64].float(), (kr.float() * c2 + rot.float() * s2).bfloat16().float()], dim=-1)
report("pool4 keys vs torch (linears in cuBLAS order)", out, ref, exact=False)
heads, nq = 16, 3
qq = torch.randn(nq, heads, D, device=dev).bfloat16().float()
hw = torch.randn(nq, heads, device=dev)
ns = [G, G - 7, 13]
sc = torch.full((nq, G), float("nan"), device=dev)
lib.stbl_group_score(p(sc), Z(G), p(qq), p(hw), p(out), (I * nq)(*ns), I(G), I(nq), I(heads), None)
ref = (hw[:, :, None] * F.relu(qq @ out.T)).sum(dim=1)
torch.cuda.synchronize()
for y in range(nq):
    report(f"group scores query {y} vs torch (matmul order)", sc[y, :ns[y]], ref[y, :ns[y]], exact=False)

# 7. Hy4-flash's own kernels (models/hy_v4_flash/kernels_*.cu) against the reference written in torch, BF16 op by op
def bf(x):
    return x.bfloat16().float()


rows, dim = 6, 3072
x = bf(torch.randn(rows, dim, device=dev) * 3)
w = bf(torch.rand(dim, device=dev) + 0.5)
out = torch.empty(rows, dim, device=dev)
lib.stbl_hy_rms_norm(p(out), Z(dim), p(x), Z(dim), p(w), I(rows), I(dim), Fl(1e-5), None)
ref = w * bf(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5))  # HYV4FlashRMSNorm.forward
report("hy rms_norm vs HYV4FlashRMSNorm (variance order)", out, bf(ref), exact=False)
lib.stbl_hy_rms_norm_fused(p(out), Z(dim), p(x), Z(dim), p(w), Z(0), I(rows), I(dim), Fl(1.1920928955078125e-07), None)
report("hy rms_norm_fused vs F.rms_norm (eps None)", out, F.rms_norm(x.bfloat16(), (dim,), w.bfloat16()).float(), exact=False)
hc, n = 4, 5
S = bf(torch.randn(n, hc, dim, device=dev) * 2)
fn, scl, base_ = torch.randn(2 * hc, hc * dim, device=dev) / 100, torch.rand(2, device=dev), torch.randn(2 * hc, device=dev)
pre, post = torch.empty(n, hc, device=dev), torch.empty(n, hc, device=dev)
lib.stbl_hy_ihc_mixes(p(pre), p(post), p(S), p(fn), p(scl), p(base_), I(2 * hc), I(hc), I(dim), Fl(1e-5), Fl(1e-6), Fl(2.0), I(n), None)
flat = S.flatten(1)
mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)  # HYV4FlashHyperConnection.forward
rpre = torch.sigmoid(mixes[:, :hc] * scl[0] + base_[:hc]) + 1e-6
rpost = 2.0 * torch.sigmoid(mixes[:, hc:] * scl[1] + base_[hc:]) + 1e-6
report("ihc mixes pre vs torch (linear order)", pre, rpre, exact=False)
report("ihc mixes post vs torch (linear order)", post, rpost, exact=False)
o1 = torch.empty(n, dim, device=dev)
lib.stbl_hy_ihc_pre(p(o1), p(S), p(rpre), I(hc), I(dim), I(n), None)
report("ihc pre vs torch.sum(dim=2) (order)", o1, bf(torch.sum(rpre[:, :, None] * S, dim=1)), exact=False)
xa = bf(torch.randn(n, dim, device=dev))
S2 = torch.empty_like(S)
lib.stbl_hy_ihc_post(p(S2), p(S), p(xa), p(rpost), I(hc), I(dim), I(n), None)
report("ihc post (elementwise)", S2, bf(rpost[:, :, None] * xa[:, None, :] + S))
# Engram rows: _fp8_round_trip and the per-head nn.RMSNorm
heads, hd = 16, 96
raw = (torch.randn(n, heads, hd, device=dev) * torch.rand(n, heads, 1, device=dev) * 5).bfloat16()
hn = bf(torch.rand(heads, hd, device=dev) + 0.5)
emb = torch.empty(n, heads, hd, device=dev)
lib.stbl_hy_engram_embed(p(emb), p(raw.view(torch.int16)), p(hn), I(n), I(heads), I(hd), I(1), None)
xe = raw
scale = xe.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
qd = (xe / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(xe.dtype) * scale
xe = xe + (qd - xe)
ref = torch.stack([F.rms_norm(xe[:, h], (hd,), hn[h].bfloat16()) for h in range(heads)], dim=1).float()
report("engram fp8 round trip + head norms vs torch (norm order)", emb, ref, exact=False)


# Absorbed MLA attention against the unabsorbed BF16 eager form of the reference (different rounding by design: report)
class HyKeys(ctypes.Structure):
    _fields_ = [("nk", I * 8), ("lo", I * 8), ("ng", I * 8), ("own", I * 8), ("grp", P * 8), ("dpos", P), ("win", I), ("dense_max", I), ("gng", I), ("picks", P)]


H, nope, rope_, vdim, rank, T, nq = 32, 192, 64, 256, 512, 300, 3
lat = bf(torch.randn(T, rank + rope_, device=dev))
cache = lat.bfloat16().contiguous()
kvb = (torch.randn(H * (nope + vdim), rank, device=dev) / 22).bfloat16()
q = bf(torch.randn(nq, H, nope + rope_, device=dev))
sinks = torch.randn(H, device=dev)
gate = bf(torch.randn(nq, H * vdim, device=dev))
qa, olat, ao = torch.empty(nq, H, rank + rope_, device=dev), torch.empty(nq, H, rank, device=dev), torch.empty(nq, H * vdim, device=dev)
lds = T + 8
S = torch.empty(nq, H, lds, device=dev)
K = HyKeys()
for j in range(nq):
    K.nk[j], K.lo[j] = T - 2 + j - 50 * j, 50 * j  # query j at position T - 3 + j attends to lo .. its position
lib.stbl_hy_q_absorb(p(qa), p(q), p(kvb), I(nq), I(H), I(nope), I(rope_), I(vdim), I(rank), None)
lib.stbl_hy_attn_scores(p(S), Z(lds), p(qa), p(cache.view(torch.int16)), I(0), p(cache.view(torch.int16)), I(1 << 30), ctypes.byref(K),
                        I(nq), I(H), I(rank), I(rope_), Fl(0.0625), None)
lib.stbl_hy_attn_softmax(p(S), Z(lds), p(sinks), ctypes.byref(K), I(nq), I(H), None)
lib.stbl_hy_attn_value(p(olat), p(S), Z(lds), p(cache.view(torch.int16)), I(0), p(cache.view(torch.int16)), I(1 << 30), ctypes.byref(K),
                       I(nq), I(H), I(rank), I(rope_), None)
lib.stbl_hy_attn_vup_gate(p(ao), p(olat), p(kvb), p(gate), I(nq), I(H), I(nope), I(vdim), I(rank), None)
kv = (cache[:, :rank] @ kvb.T).view(T, H, nope + vdim)  # expand_kv: kv_b_proj in BF16
for j in range(nq):
    keys = slice(K.lo[j], K.lo[j] + K.nk[j])
    kn, vv = kv[keys, :, :nope], kv[keys, :, nope:]
    key = torch.cat([kn, cache[keys, None, rank:].expand(-1, H, -1)], dim=-1)  # [t][h][256]
    w_ = torch.einsum("hd,thd->ht", q[j].bfloat16(), key) * 0.0625
    w_ = torch.cat([w_, sinks[:, None]], dim=-1)
    pr = F.softmax(w_ - w_.max(dim=-1, keepdim=True).values, dim=-1, dtype=w_.dtype)[:, :-1].bfloat16()
    o = torch.einsum("ht,thd->hd", pr, vv)  # BF16
    o = (o * torch.sigmoid(gate[j].view(H, vdim).bfloat16())).float().flatten()
    rel = ((ao[j] - o).abs().max() / o.abs().max()).item()
    print(f"MLA absorbed vs unabsorbed eager, query {j} ({K.nk[j]} keys): max |d| / max |ref| = {rel:.2e} (design R3: rounding differs)")
# 4b. The router and the routed sum exactly as the reference calls torch (HYV4FlashTopkRouter.forward, grouped_mm_experts_forward),
# to learn the orders torch uses on this GPU: torch.topk(k=16, sorted=False)'s order, topk_weights.sum(dim=-1) (16 contiguous
# fp32) and weighted_out.view(n, 16, dim).sum(dim=1) against candidate addition trees. Printed, not counted: the engine's order
# is then set from what matches with 0 differences.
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
    def halving(v):  # warp-shuffle style: v[i] += v[i + len / 2] until one is left
        while len(v) > 1:
            h = len(v) // 2
            v = [v[i] + v[i + h] for i in range(h)]
        return v[0]
    name, g, inner, outer = kind
    if name == "serial":
        return serial(col)
    if name == "pairwise":
        return pairwise(col)
    groups = [col[i * (K // g):(i + 1) * (K // g)] for i in range(g)] if name == "chunk" else [col[i::g] for i in range(g)]
    part = [{"serial": serial, "pairwise": pairwise, "halving": halving}[inner](v) for v in groups]
    return {"serial": serial, "pairwise": pairwise, "halving": halving}[outer](part)

KINDS = [("serial", 0, "", ""), ("pairwise", 0, "", "")] + [(nm, g, i, o) for nm in ("chunk", "stride") for g in (2, 4, 8)
                                                             for i in ("serial", "pairwise", "halving") for o in ("serial", "pairwise", "halving")]
E, K, dim = 512, 16, 1536
torch.manual_seed(1)
for n in (1, 3, 8, 64, 300, 2400):
    logits = torch.randn(n, E, device=dev)
    sfc = logits.sigmoid() + torch.randn(E, device=dev) * 0.01
    idx = torch.topk(sfc, k=K, dim=-1, sorted=False)[1]
    rule = 0
    for j in range(n):
        row = idx[j].tolist()
        srt = sorted(row, key=lambda e: (-sfc[j, e].item(), e))
        rule += row == sorted(srt[:-1]) + [srt[-1]]  # the 15 best by expert id, the 16th last
    # sums on data that separates the trees: magnitudes spread over many binades
    tw = torch.exp(torch.randn(n, K, device=dev) * 4)
    den = tw.sum(dim=-1)
    hit = [k for k in KINDS if torch.equal(tree_sum(tw, k), den)]
    proj = (torch.randn(n * K, dim, device=dev) * torch.exp(torch.randn(n * K, 1, device=dev) * 3)).bfloat16()
    wo = torch.exp(torch.randn(n * K, device=dev) * 2)
    weighted = proj * wo.unsqueeze(-1)  # BF16 x fp32 -> fp32 (the reference's promotion)
    ref = weighted.view(n, K, dim).sum(dim=1)
    hit2 = [k for k in KINDS if torch.equal(tree_sum(weighted.view(n, K, dim).transpose(1, 2), k), ref)]
    print(f"n {n}: topk(sorted=False) order = best 15 by id then the 16th in {rule} of {n} rows; "
          f"topk_weights.sum(dim=-1) trees with 0 differences {hit}; sum(dim=1) trees with 0 differences {hit2}")
    # the engine's choices, counted: the route sum as a halving tree (SumRule::kPairTree), the expert sum in 4 lanes (stbl_moe_sum_w)
    report(f"n {n}: halving tree vs topk_weights.sum(dim=-1)", tree_sum(tw, ("stride", 8, "serial", "halving")), den)
    out = torch.empty(n, dim, device=dev)
    p32 = proj.float().view(n, K, dim)  # kept alive until the kernel has run
    for j0 in range(0, n, 16):
        c = min(16, n - j0)
        lib.stbl_moe_sum_w(p(out[j0:]), p(p32[j0:]), None, (Fl * (c * K))(*wo.view(n, K)[j0:j0 + c].flatten().tolist()),
                           (I * (c * K))(*([*range(K)] * c)), I(c), I(K), I(dim), I(4), None)
    report(f"n {n}: engine sum (4 lanes) vs the reference's sum(dim=1).to(bf16)", out, ref.bfloat16().float())
    e16 = proj.view(n, K, dim)
    out2 = torch.empty(n, dim, device=dev)
    for j0 in range(0, n, 16):
        c = min(16, n - j0)
        lib.stbl_moe_sum_wx(p(out2[j0:]), None, p(e16[j0:]), None, (Fl * (c * K))(*wo.view(n, K)[j0:j0 + c].flatten().tolist()),
                            (I * (c * K))(*([*range(K)] * c)), I(c), I(K), I(dim), I(4), I(0), None)
    report(f"n {n}: prefill sum (BF16 outputs, 4 lanes) vs the reference", out2, ref.bfloat16().float())

# stbl_rows_copy with more rows than its 64-entry map (STBL_WAVE's merge: 8 positions x topk 16 = 128 rows)
for nr in (64, 128, 200):
    src = torch.randn(256, 1536, device=dev)
    dst = torch.zeros(256, 1536, device=dev)
    sp, dp = torch.randperm(256)[:nr], torch.randperm(256)[:nr]
    lib.stbl_rows_copy(p(dst), p(src), (I * nr)(*dp.tolist()), (I * nr)(*sp.tolist()), I(nr), I(1536), None)
    want = torch.zeros_like(dst)
    want[dp.to(dev)] = src[sp.to(dev)]
    report(f"rows_copy {nr} rows", dst, want)
print("bitwise identical (all exact checks)" if bad == 0 else f"{bad} differences (exact checks)")
