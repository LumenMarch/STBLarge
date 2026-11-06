"""Learned expert eviction (LRB-style): a small MLP predicts how many positions until an expert is used
again, from its use history; on a miss the cache evicts, among random resident candidates, the one
predicted to come back last.

usage: reuse_learn.py TRAINDIR TESTDIR [--slots 4929] [--cands 64]   (CPU; collect_moe.py output)
Features of expert k at position `now`: log ages of its last 8 uses (missing: log 4096), uses within the
last 16 / 64 / 256 positions (of those 8), its layer (one-hot) and log of its share of all uses in the
training set. Target: log(1 + positions to its next use) (this forward: 1; none: 4096). Training samples:
at every (forward, layer) step of the training prompts, 2 random experts used before. Test: each test
prompt replays from an empty cache; misses per generated token by window for sampled-candidate LRU, the
learned policy and sampled-candidate Belady (true next use).
"""
import argparse

import numpy as np
import torch

from moe_data import E, L, load

WINDOWS = (0, 128, 256, 512, 1024, 1 << 30)
H, CAP = 8, 4096.0


def steps(p):
    """[(window or -1, generated tokens, position, keys)] per (forward, layer), keys an int array."""
    npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
    out, gen = [], 0
    for fi, fwd in enumerate(p["fwd"]):
        w, ntok = -1, 0
        if fi >= npre:
            w = next(i for i in range(len(WINDOWS) - 1) if WINDOWS[i] <= gen < WINDOWS[i + 1])
            ntok = p["meta"]["passes"][fi - npre][2] + 1
            gen += ntok
        for il in range(L):
            keys = np.unique(fwd[il][0].numpy().ravel()) + il * E
            out.append((w, ntok if il == 0 else 0, p["pos"][fi], keys))
    return out


def next_use(seq):
    """For each step, the position of the next later use of each of its keys (CAP-far if none)."""
    last, nxt = {}, [None] * len(seq)
    for t in range(len(seq) - 1, -1, -1):
        nxt[t] = np.array([last.get(int(k), np.inf) for k in seq[t][3]])
        for k in seq[t][3]:
            last[int(k)] = seq[t][2]
    return nxt


def features(hist, idx, now, logpop):
    age = now - hist[idx]  # [n, H], inf where missing
    f = [np.log1p(np.minimum(age, CAP))]
    f += [(age < w).sum(1, keepdims=True) / H for w in (16, 64, 256)]
    lay = np.zeros((len(idx), L))
    lay[np.arange(len(idx)), idx // E] = 1
    f += [lay, logpop[idx, None]]
    return np.concatenate(f, 1).astype(np.float32)


def use(hist, keys, now):
    hist[keys, 1:] = hist[keys, :-1]
    hist[keys, 0] = now


def train(seqs, logpop, rng):
    X, Y = [], []
    for seq in seqs:
        hist = np.full((L * E, H), -np.inf)
        future = {}  # key -> [(step, position)] of its uses
        for t, (_, _, pos, keys) in enumerate(seq):
            for k in keys:
                future.setdefault(int(k), []).append((t, pos))
        ptr = {k: 0 for k in future}
        seen = []
        for t, (_, _, pos, keys) in enumerate(seq):
            if seen:  # two random experts used before, at every (forward, layer) step
                cand = rng.choice(seen, size=min(2, len(seen)), replace=False)
                tgt = []
                for k in cand:
                    u, i = future[int(k)], ptr[int(k)]
                    while i < len(u) and u[i][0] < t:
                        i += 1
                    ptr[int(k)] = i
                    tgt.append(min(u[i][1] - pos + 1, CAP) if i < len(u) else CAP)
                X.append(features(hist, cand, pos, logpop))
                Y.append(np.log1p(np.array(tgt, dtype=np.float32)))
            new = keys[np.isinf(hist[keys, 0])]
            seen.extend(int(k) for k in new)
            use(hist, keys, pos)
    X, Y = torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                              torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    perm = torch.randperm(len(X))
    va, tr = perm[: len(X) // 10], perm[len(X) // 10:]
    for ep in range(8):
        for b in tr[torch.randperm(len(tr))].split(1024):
            loss = ((net(X[b]).squeeze(1) - Y[b]) ** 2).mean()
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            print(f"epoch {ep}: validation MSE {((net(X[va]).squeeze(1) - Y[va]) ** 2).mean():.3f} "
                  f"(predicting the mean: {Y[va].var():.3f}); {len(X)} samples", flush=True)
    return net


def replay(seq, slots, cands, policy, net, logpop, rng, tot):
    nxt = next_use(seq) if policy == "belady" else None
    nu = np.full(L * E, np.inf)  # belady: next use of each key, refreshed at its uses
    hist = np.full((L * E, H), -np.inf)
    res = np.zeros(L * E, dtype=bool)
    used = 0
    for t, (w, ntok, pos, keys) in enumerate(seq):
        if w >= 0:
            tot["tokens"][w] += ntok
        need = keys[~res[keys]]
        over = used + len(need) - slots
        if over > 0:
            pool = np.flatnonzero(res)
            pool = pool[~np.isin(pool, keys)]
            cand = rng.choice(pool, size=min(len(pool), cands + over), replace=False)
            if policy == "lru":
                far = pos - hist[cand, 0]
            elif policy == "belady":
                far = nu[cand]
            else:
                with torch.no_grad():
                    far = net(torch.from_numpy(features(hist, cand, pos, logpop))).squeeze(1).numpy()
            victims = cand[np.argsort(-far, kind="stable")[:over]]
            res[victims] = False
            used -= over
        if w >= 0:
            seenb = ~np.isinf(hist[need, 0])
            tot["evicted"][w] += int(seenb.sum())
            tot["first"][w] += int((~seenb).sum())
        res[need] = True
        used += len(need)
        use(hist, keys, pos)
        if nxt is not None:
            nu[keys] = nxt[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("--slots", type=int, default=4929)
    ap.add_argument("--cands", type=int, default=64)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    tr = [steps(p) for p in load(a.train, with_x=False)]
    pop = np.ones(L * E)
    for seq in tr:
        for _, _, _, keys in seq:
            pop[keys] += 1
    logpop = np.log(pop / pop.sum()).astype(np.float32)
    net = train(tr, logpop, rng)
    te = [steps(p) for p in load(a.test, with_x=False)]
    nw = len(WINDOWS) - 1
    print(f"test: {len(te)} prompts, each from an empty cache, {a.slots} slots, {a.cands} candidates", flush=True)
    for policy in ("lru", "learned", "belady"):
        tot = {"first": [0] * nw, "evicted": [0] * nw, "tokens": [0] * nw}
        for seq in te:
            replay(seq, a.slots, a.cands, policy, net, logpop, rng, tot)
        parts = [f"{WINDOWS[i]}-{min(WINDOWS[i + 1], 99999)}: first {tot['first'][i] / t:.1f} used before "
                 f"{tot['evicted'][i] / t:.1f}" for i in range(nw) if (t := tot["tokens"][i])]
        print(f"sampled {policy}: misses/token by generated tokens | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
