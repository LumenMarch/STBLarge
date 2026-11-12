"""Offline estimate: screening the output head with a 4-bit copy (draft side and main side).

Input: the STBL_HEAD_DUMP directories of one run each (head8.bin / head8_s.bin, draft.bin, main.bin).
Draft side: the reference is the engine's draft score S = FP8 copy . xq + markov bias (argmax = the draft token, top two =
margin). A 4-bit copy Q of the FP8 copy gives A = Q . xq + bias; |A - S| <= |W8 - Q|_row |xq| (Cauchy-Schwarz), so the
rows whose upper bound reaches the largest lower bound (C1) hold the argmax, those reaching the second largest (C2) the top
two. Main side: the reference is the BF16 head . xn (the verification's argmax), Q a 4-bit copy of the BF16 head; the FP8
row (today's screening) is replayed too to check against the engine's candidate counts.
Usage: head_screen4.py <dump root> [prompt ...]   (prints a summary)
"""
import os, sys
import numpy as np
import torch
from safetensors import safe_open

CK = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))
V, D, R, KMAX = 129280, 5120, 256, 8
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def tensor(name, shard):
    with safe_open(f"{CK}/model-{shard:05d}-of-00048.safetensors", "pt", device="cpu") as f:
        return f.get_tensor(name)


def load_w8(d):
    q = torch.from_numpy(np.fromfile(f"{d}/head8.bin", np.uint8)).to(dev).view(V, D).view(torch.float8_e4m3fn).float()
    s = torch.from_numpy(np.fromfile(f"{d}/head8_s.bin", np.uint8)).to(dev).view(V // 32, D // 32).float()
    sc = torch.exp2(s - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return q * sc


def quant(ref, kind):
    """dequantized 4-bit copy of ref [V][D] (in row chunks); bytes per weight"""
    out = torch.empty_like(ref)
    for r0 in range(0, V, 8192):
        x = ref[r0:r0 + 8192]
        if kind.startswith("int4g"):
            g = int(kind[5:])
            xg = x.view(x.shape[0], D // g, g)
            sc = (xg.abs().amax(-1, keepdim=True) / 7).half().float().clamp_min(1e-30)
            out[r0:r0 + 8192] = (torch.round(xg / sc).clamp(-7, 7) * sc).view_as(x)
        elif kind == "mxfp4":
            xg = x.view(x.shape[0], D // 32, 32)
            a = xg.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0 ** -126)
            sc = torch.exp2(torch.ceil(torch.log2(a / 6)))
            v = (xg / sc).clamp(-6, 6)
            grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)
            idx = (v.abs().unsqueeze(-1) - grid).abs().argmin(-1)
            out[r0:r0 + 8192] = (torch.sign(v) * grid[idx] * sc).view_as(x)
        else:
            raise ValueError(kind)
    by = {"int4g32": 0.5 + 2 / 32, "int4g64": 0.5 + 2 / 64, "int4g128": 0.5 + 2 / 128, "mxfp4": 0.5 + 1 / 32}[kind]
    return out, by


def row_err(ref, q):
    e = torch.empty(V, dtype=torch.float64, device=dev)
    for r0 in range(0, V, 8192):
        e[r0:r0 + 8192] = (ref[r0:r0 + 8192].double() - q[r0:r0 + 8192].double()).norm(dim=1)
    return e.float() * (1 + 1e-5)


def read_draft(path):
    b = np.fromfile(path, np.uint8)
    o, recs = 0, []
    while o < len(b):
        h = np.frombuffer(b[o:o + 4 * (5 + KMAX)], np.int32)
        n = int(h[2])
        o += 4 * (5 + KMAX)
        xq = np.frombuffer(b[o:o + 4 * n * D], np.float32).reshape(n, D); o += 4 * n * D
        xn = np.frombuffer(b[o:o + 4 * n * D], np.float32).reshape(n, D); o += 4 * n * D
        recs.append((h.copy(), xq, xn))
    return recs


def read_main(path):
    b = np.fromfile(path, np.uint8)
    o, recs = 0, []
    while o < len(b):
        h = np.frombuffer(b[o:o + 4 * (2 + 2 * KMAX)], np.int32)
        n = int(h[1])
        o += 4 * (2 + 2 * KMAX)
        xn = np.frombuffer(b[o:o + 4 * n * D], np.float32).reshape(n, D); o += 4 * n * D
        recs.append((h.copy(), xn))
    return recs


def dist(a):
    a = np.asarray(a)
    if len(a) == 0:
        return "-"
    return (f"mean {a.mean():.1f} p50 {np.percentile(a, 50):.0f} p90 {np.percentile(a, 90):.0f} "
            f"p99 {np.percentile(a, 99):.0f} max {a.max()} >4096 {100 * (a > 4096).mean():.2f}%")


def screen(A, eb):
    lo, hi = A - eb, A + eb
    t = lo.topk(2, dim=1).values
    c1 = (hi >= t[:, :1]).sum(1)
    c2 = (hi >= t[:, 1:2]).sum(1)
    return c1, c2, hi >= t[:, :1]


def main():
    root = sys.argv[1]
    prompts = sys.argv[2:] or sorted(p for p in os.listdir(root) if os.path.exists(f"{root}/{p}/draft.bin"))
    W = tensor("head.weight", 43).to(dev).float()
    mkE = tensor("mtp.2.markov_head.embed.weight", 46).to(dev).float()
    mkH = tensor("mtp.2.markov_head.head.weight", 46).to(dev).float()
    W8 = load_w8(f"{root}/{prompts[0]}")
    print(f"W8 vs W: max rel row err {(row_err(W, W8) / W.norm(dim=1)).max():.4f}")
    # data
    data = {}
    for p in prompts:
        dr = read_draft(f"{root}/{p}/draft.bin")
        Xq, Xn, prev, eid = [], [], [], []
        rounds = len(dr)
        heads = sum(1 for h, _, _ in dr if h[4] > 0)
        steps = 0
        for h, xq, xn in dr:
            st = int(h[4])
            steps += st
            for k in range(st):
                Xq.append(xq[k]); Xn.append(xn[k])
                prev.append(int(h[1]) if k == 0 else int(h[5 + k - 1]))
                eid.append(int(h[5 + k]))
        mr = read_main(f"{root}/{p}/main.bin")
        Mx, Mrow, Mcnt = [], [], []
        for h, xn in mr:
            for j in range(int(h[1])):
                Mx.append(xn[j]); Mrow.append(int(h[2 + 2 * j])); Mcnt.append(int(h[3 + 2 * j]))
        data[p] = dict(Xq=torch.tensor(np.array(Xq), device=dev), Xn=torch.tensor(np.array(Xn), device=dev),
                       prev=torch.tensor(prev, device=dev), eid=torch.tensor(eid, device=dev),
                       Mx=torch.tensor(np.array(Mx), device=dev), Mrow=torch.tensor(Mrow, device=dev), Mcnt=np.array(Mcnt),
                       rounds=rounds, heads=heads, steps=steps, fwd=len(mr))
        print(f"{p}: draft rounds {rounds}, head read {heads} ({100 * heads / max(rounds, 1):.0f}%), argmax steps {steps} "
              f"({steps / max(heads, 1):.2f} per head read); screened forwards {len(mr)}, positions {len(Mx)}")
    kinds = ["int4g32", "int4g64", "int4g128", "mxfp4"]
    CH = 256
    # draft side
    print("\n== draft side: reference = FP8 copy . xq + markov bias ==")
    for p in prompts:
        d = data[p]
        N = len(d["eid"])
        ref, mex, bfagree = [], [], []
        for c0 in range(0, N, CH):
            xq = d["Xq"][c0:c0 + CH]
            B = mkE[d["prev"][c0:c0 + CH]] @ mkH.T
            S = xq @ W8.T + B
            t2 = S.topk(2, dim=1)
            ref.append(t2.indices[:, 0]); mex.append(t2.values[:, 0] - t2.values[:, 1])
            Sb = d["Xn"][c0:c0 + CH] @ W.T + B
            bfagree.append(Sb.argmax(1) == t2.indices[:, 0])
        d["ref"], d["mex"] = torch.cat(ref), torch.cat(mex)
        agree = (d["ref"] == d["eid"]).float().mean().item()
        bf = torch.cat(bfagree).float().mean().item()
        print(f"{p}: replayed argmax = engine draft {100 * agree:.2f}% of {N}; BF16 head . xn (official) gives the same draft "
              f"{100 * bf:.2f}%; exact margin p50 {d['mex'].median().item():.2f}")
    for kind in kinds:
        Q, by = quant(W8, kind)
        e = row_err(W8, Q)
        print(f"\n-- {kind}: {by:.4f} B/weight, {by * V * D / 2 ** 20:.0f} MiB (FP8 {V * D / 2 ** 20:.0f} MiB); row bound median "
              f"{e.median().item():.4f} (FP8 copy vs BF16: {row_err(W, W8).median().item():.4f})")
        for p in prompts:
            d = data[p]
            N = len(d["eid"])
            C1, C2, rk, merr = [], [], [], []
            for c0 in range(0, N, CH):
                xq = d["Xq"][c0:c0 + CH]
                B = mkE[d["prev"][c0:c0 + CH]] @ mkH.T
                S = xq @ W8.T + B
                A = xq @ Q.T + B
                eb = e[None, :] * xq.norm(dim=1, keepdim=True) * (1 + 1e-5)
                c1, c2, cand = screen(A, eb)
                C1.append(c1); C2.append(c2)
                r = d["ref"][c0:c0 + CH]
                ar = A.gather(1, r[:, None])
                rk.append((A > ar).sum(1))
                # approximate margin: exact top among C1, the runner-up = max(exact over the other candidates, A elsewhere)
                Sx = torch.where(cand, S, A)
                Sx.scatter_(1, r[:, None], -float("inf"))
                merr.append(S.gather(1, r[:, None])[:, 0] - Sx.max(1).values - d["mex"][c0:c0 + CH])
            C1, C2 = torch.cat(C1).cpu().numpy(), torch.cat(C2).cpu().numpy()
            rk, merr = torch.cat(rk).cpu().numpy(), torch.cat(merr).abs().cpu().numpy()
            print(f"  {p}: C1 (argmax) {dist(C1)}")
            print(f"  {p}: C2 (top two) {dist(C2)}")
            print(f"  {p}: rank of the draft in the 4-bit order: p50 {np.percentile(rk, 50):.0f} p99 {np.percentile(rk, 99):.0f} "
                  f"max {rk.max()}; in top-16 {100 * (rk < 16).mean():.2f}% top-64 {100 * (rk < 64).mean():.2f}%; "
                  f"approx-margin |err| p50 {np.percentile(merr, 50):.3f} p90 {np.percentile(merr, 90):.3f} max {merr.max():.3f}")
        del Q
        torch.cuda.empty_cache()
    # main side
    print("\n== main side: reference = BF16 head . xn (fp32) ==")
    e8 = row_err(W, W8)
    for p in prompts:
        d = data[p]
        N = len(d["Mrow"])
        ref, C1 = [], []
        for c0 in range(0, N, CH):
            x = d["Mx"][c0:c0 + CH]
            Y = x @ W.T
            ref.append(Y.argmax(1))
            c1, _, _ = screen(x @ W8.T, e8[None, :] * x.norm(dim=1, keepdim=True))
            C1.append(c1)
        d["mref"] = torch.cat(ref)
        C1 = torch.cat(C1).cpu().numpy()
        agree = (d["mref"] == d["Mrow"]).float().mean().item()
        eng = d["Mcnt"]
        print(f"{p}: replayed argmax = engine {100 * agree:.2f}% of {N}; FP8 screening replayed C1 {dist(C1)}")
        print(f"{p}: engine FP8 counts {dist(eng)}; replay = engine on {100 * (C1 == eng).mean():.1f}%")
    for kind in kinds:
        Q, by = quant(W, kind)
        e = row_err(W, Q)
        print(f"\n-- {kind}: {by:.4f} B/weight; row bound median {e.median().item():.4f}")
        for p in prompts:
            d = data[p]
            N = len(d["Mrow"])
            C1 = []
            for c0 in range(0, N, CH):
                x = d["Mx"][c0:c0 + CH]
                c1, _, _ = screen(x @ Q.T, e[None, :] * x.norm(dim=1, keepdim=True))
                C1.append(c1)
            print(f"  {p}: C1 {dist(torch.cat(C1).cpu().numpy())}")
        del Q
        torch.cuda.empty_cache()


def window_scan(root, prompts):
    """Draft side, MXFP4 / int4g32 copy: the window rows A + B + c e X >= max(A + B - c e X) (c < 1: not certified) and
    the top-K of A + B: how often the FP8 top two fall outside, and the window sizes."""
    W8 = load_w8(f"{root}/{prompts[0]}")
    mkE = tensor("mtp.2.markov_head.embed.weight", 46).to(dev).float()
    mkH = tensor("mtp.2.markov_head.head.weight", 46).to(dev).float()
    cs = [0.01, 0.02, 0.05, 0.1, 0.2]
    for kind in ["mxfp4", "int4g32"]:
        Q, by = quant(W8, kind)
        e = row_err(W8, Q)
        print(f"\n-- window scan {kind}")
        for p in prompts:
            dr = read_draft(f"{root}/{p}/draft.bin")
            Xq, prev = [], []
            for h, xq, _ in dr:
                for k in range(int(h[4])):
                    Xq.append(xq[k]); prev.append(int(h[1]) if k == 0 else int(h[5 + k - 1]))
            Xq = torch.tensor(np.array(Xq), device=dev); prev = torch.tensor(prev, device=dev)
            miss = {c: 0 for c in cs}; cnt = {c: [] for c in cs}; r2 = []
            for c0 in range(0, len(prev), 256):
                xq = Xq[c0:c0 + 256]
                B = mkE[prev[c0:c0 + 256]] @ mkH.T
                S = xq @ W8.T + B
                A = xq @ Q.T + B
                top = S.topk(2, dim=1).indices
                av = A.gather(1, top)
                r2.append((A[:, :, None] > av[:, None, :]).sum(1).max(1).values)
                eX = e[None, :] * xq.norm(dim=1, keepdim=True)
                for c in cs:
                    lo, hi = A - c * eX, A + c * eX
                    t = lo.topk(2, dim=1).values[:, 1:2]
                    inw = hi >= t
                    cnt[c].append(inw.sum(1))
                    miss[c] += (~inw.gather(1, top)).any(1).sum().item()
            r2 = torch.cat(r2).cpu().numpy()
            N = len(prev)
            print(f"  {p}: {N} drafts; worst rank of the top two in A + B: p50 {np.percentile(r2, 50):.0f} p99 "
                  f"{np.percentile(r2, 99):.0f} max {r2.max()}; outside top-16 {(r2 >= 16).sum()} top-32 {(r2 >= 32).sum()}")
            for c in cs:
                cc = torch.cat(cnt[c]).cpu().numpy()
                print(f"    c {c}: window {dist(cc)}; top two outside {miss[c]}")
        del Q
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "--window":
        a = sys.argv[3:] or sorted(p for p in os.listdir(sys.argv[2]) if os.path.exists(f"{sys.argv[2]}/{p}/draft.bin"))
        window_scan(sys.argv[2], a)
    else:
        main()
