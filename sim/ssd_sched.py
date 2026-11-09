"""What-if simulator of the expert-read schedule within verify forwards (prefetch policy x SSD queue x GPU timeline).

usage: ssd_sched.py SPEC [SPEC ...] [--policies base,ab,...]   (STBL_SPEC_LOG files next to their run.py logs; CPU only)
Routes, the uncached set and the stale-router / stall-window scores of every layer come from the log; the GPU timeline
from constants measured on STBL_TRACE runs (stallpf5 base): a layer runs from its routing R; work A_n (cached experts
etc.) can overlap the wait for its reads, work B (missing experts, sum, next layer's front half) follows them:
R' = max(R + A_n, X) + B, with A_n + B the routing-to-routing time of a layer without reads to wait for at n positions.
Each read of an expert landing while the GPU is not waiting adds CONTEND ms to it (memory traffic of the copy and
repacking). The SSD serves the pieces in flight in processor sharing at BW; as in the engine, demand pieces go first
(up to DEPTH in flight) and prefetch pieces start only while no demand piece is queued or in flight (up to PF_MAX).
Layer 0 has no record and is taken as a layer without reads. The uncached set does not follow the simulated policy.

Round 2: ssd_sched.py --guess NAME.guess [...] [--policies2 base,p2bg3,defer,...] takes an STBL_GUESS_LOG with the
STBL_TRACE and run.py log of the same run (NAME.trace, NAME.log): the next layer's and the layer after next's stale-router
scores, the timeline constants calibrated on that trace, landing cost per piece fitted as in land_cost.py, three read
classes (demand, prefetch, background), online hit rates for the threshold policies, and deferred landing (POL2).
"""
import argparse
import heapq
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_eval import E, prompt_len, records  # noqa: E402

BW = 12.3e9 / 1e3          # bytes per ms
EXP = 18.8e6               # bytes per expert
DEPTH = 16
NOSTALL = {1: 1.74, 2: 2.11, 3: 2.43, 4: 2.71, 5: 3.02}  # routing to routing without reads to wait for (ms)
B_AFTER = 1.1              # reads in -> next routing
HOST = 0.04                # routing -> reads queued
CONTEND = 0.3              # GPU ms per expert read landing while the GPU computes (ssd2: k5 vs base)
LAT = 0.3                  # last piece read -> expert usable (copy, repacking, host notice)
TAIL = {1: 19.5, 2: 20.8, 3: 22.2, 4: 23.1, 5: 26.5}       # last layer's reads in -> next forward (tail, draft)
HEAD = {1: 0.9, 2: 1.3, 3: 1.8, 4: 2.7, 5: 2.1}

POLICIES = {
    "base": dict(k=8, cap1=8, capn=12, abandon=False, piece=2 << 20, pf_max=8),
    "ab": dict(k=8, cap1=8, capn=12, abandon=True, piece=2 << 20, pf_max=8),
    "ab512": dict(k=8, cap1=8, capn=12, abandon=True, piece=512 << 10, pf_max=8),
    "upf4": dict(k=8, cap1=8, capn=12, abandon=False, piece=2 << 20, pf_max=4),
    "k6": dict(k=6, cap1=6, capn=12, abandon=True, piece=2 << 20, pf_max=8),
    "k5": dict(k=5, cap1=5, capn=12, abandon=True, piece=2 << 20, pf_max=8),
    "k5-512": dict(k=5, cap1=5, capn=12, abandon=True, piece=512 << 10, pf_max=8),
    "k4": dict(k=4, cap1=4, capn=12, abandon=True, piece=2 << 20, pf_max=8),
    "k3": dict(k=3, cap1=3, capn=12, abandon=True, piece=2 << 20, pf_max=8),
    "k5c10": dict(k=5, cap1=5, capn=10, abandon=True, piece=2 << 20, pf_max=8),
    "k5c8": dict(k=5, cap1=5, capn=8, abandon=True, piece=2 << 20, pf_max=8),
    "k5-p2": dict(k=5, cap1=5, capn=12, abandon=True, piece=2 << 20, pf_max=8, lead=2, early=True),
    "spec": dict(k=8, cap1=8, capn=12, abandon=True, piece=512 << 10, pf_max=8, spec=True),
    "early": dict(k=8, cap1=8, capn=12, abandon=True, piece=512 << 10, pf_max=8, early=True),
    "oracle": dict(k=8, cap1=8, capn=12, abandon=True, piece=2 << 20, pf_max=8, oracle=True),
    "oracle2": dict(k=8, cap1=8, capn=12, abandon=True, piece=2 << 20, pf_max=8, oracle=True, lead=2, early=True),
    "oracle-fwd": dict(k=8, cap1=8, capn=12, abandon=True, piece=2 << 20, pf_max=16, oracle=True, lead=99),
    "oracle-prev": dict(k=8, cap1=8, capn=12, abandon=True, piece=2 << 20, pf_max=16, oracle=True, lead=99, prev=True),
    "early-k6": dict(k=6, cap1=6, capn=12, abandon=True, piece=512 << 10, pf_max=8, early=True),
    "early-k5": dict(k=5, cap1=5, capn=12, abandon=True, piece=512 << 10, pf_max=8, early=True),
    "stale2-k6": dict(k=6, cap1=6, capn=12, abandon=True, piece=512 << 10, pf_max=8, lead=2, early=True),
    "stale2": dict(k=8, cap1=8, capn=12, abandon=True, piece=512 << 10, pf_max=8, lead=2, early=True),
    "nopf": dict(k=0, cap1=0, capn=0, abandon=True, piece=2 << 20, pf_max=8),
}


def guesses(s, cold, k, cap1, capn):
    n = s.shape[0]
    if k == 0:
        return []
    tops = [np.argsort(-s[j], kind="stable")[:k] for j in range(n)]
    out = []
    for r in range(k):
        for j in range(n):
            e = int(tops[j][r])
            if e not in out:
                out.append(e)
    return [e for e in out[:cap1 if n == 1 else capn] if cold[e]]


class SSD:
    """Pieces in processor sharing; demand first, prefetch only while no demand is queued or in flight."""

    def __init__(self, piece, pf_max):
        self.t = 0.0
        self.piece_pf, self.pf_max = piece, pf_max
        self.dq, self.pq = [], []          # queued pieces: [job, bytes]
        self.fly = []                      # in flight: [remaining bytes, job, demand?]
        self.done_at = {}                  # job id -> time its last piece finished
        self.left = defaultdict(int)       # job id -> pieces not finished
        self.dropped = set()
        self.landed = []                   # (time, job) of finished jobs

    def add(self, job, demand, now):
        self.advance(now)
        size = 2 << 20 if demand else self.piece_pf
        nb = int(np.ceil(EXP / size))
        q = self.dq if demand else self.pq
        for i in range(nb):
            q.append([job, min(size, EXP - i * size)])
        self.left[job] += nb
        self.start()

    def drop(self, job):
        """Queued pieces of the job are skipped (in-flight ones finish)."""
        self.dropped.add(job)
        before = len(self.pq)
        self.pq = [p for p in self.pq if p[0] != job]
        self.left[job] -= before - len(self.pq)

    def start(self):
        nd = sum(1 for f in self.fly if f[2])
        npf = len(self.fly) - nd
        while self.dq and len(self.fly) < DEPTH:
            j, b = self.dq.pop(0)
            self.fly.append([b, j, True])
            nd += 1
        while not self.dq and nd == 0 and self.pq and npf < self.pf_max and len(self.fly) < DEPTH:
            j, b = self.pq.pop(0)
            self.fly.append([b, j, False])
            npf += 1

    def advance(self, until):
        """Runs the device to time `until`."""
        while self.fly and self.t < until:
            k = len(self.fly)
            rate = BW / k
            dt = min(f[0] for f in self.fly) / rate
            if self.t + dt > until:
                for f in self.fly:
                    f[0] -= rate * (until - self.t)
                self.t = until
                return
            self.t += dt
            for f in self.fly:
                f[0] -= rate * dt
            fin = [f for f in self.fly if f[0] <= 1e-6]
            self.fly = [f for f in self.fly if f[0] > 1e-6]
            for f in fin:
                self.left[f[1]] -= 1
                if self.left[f[1]] == 0:
                    self.done_at[f[1]] = self.t + LAT
                    self.landed.append((self.t, f[1]))
            self.start()
        self.t = max(self.t, until)

    def finish(self, jobs, now):
        """Time at which all of `jobs` have finished (runs the device that far)."""
        self.advance(now)
        while any(self.left[j] > 0 for j in jobs):
            if not self.fly:
                self.start()
                if not self.fly:
                    raise RuntimeError("stuck")
            k = len(self.fly)
            self.advance(self.t + min(f[0] for f in self.fly) / (BW / k) + 1e-9)
        return max([now] + [self.done_at[j] for j in jobs])


def simulate(recs, P, pol):
    fwd = defaultdict(dict)
    for r in recs:
        if r["pos"] >= P:
            fwd[r["pos"]][r["t"]] = r
    ssd = SSD(pol["piece"], pol["pf_max"])
    now, jid = 0.0, 0
    out = defaultdict(float)
    for pos in sorted(fwd):
        layers = fwd[pos]
        n = min(max(r["n"] for r in layers.values()), 5)
        out["cycles"] += 1
        now += HEAD[n] + NOSTALL[n]           # head and layer 0
        pend = {}                             # expert -> job of a prefetch for layer t
        ts = sorted(layers)
        # first prefetch (for ts[0]) issued during layer 0
        def issue(t, at):
            nonlocal jid
            r = layers[t]
            if pol.get("oracle"):
                g = [e for e in dict.fromkeys(int(x) for x in r["routes"].ravel()) if r["cold"][e]]
            else:
                sc = r["spec"] if pol.get("spec") and pol.get("_stalled") else r["stale"]
                g = guesses(sc, r["cold"], pol["k"], pol["cap1"], pol["capn"])
            jobs = {}
            for e in g:
                jid += 1
                jobs[e] = jid
                ssd.add(jid, False, at)
                out["prefetch reads"] += 1
            return jobs
        pol["_stalled"] = False
        lead = pol.get("lead", 1)
        pends = {}
        if lead == 99:   # every layer's reads issued at the start (or the previous forward's tail), layer order
            t0 = now - NOSTALL[n] - HEAD[n] - (TAIL[n] if pol.get("prev") else 0)
            for t in ts:
                pends[t] = issue(t, t0)
        else:
            for t in ts[:lead]:
                pends[t] = issue(t, now - NOSTALL[n] + HOST)
        for i, t in enumerate(ts):
            r = layers[t]
            R = now
            pend = pends.pop(t, {})
            routed = [e for e in dict.fromkeys(int(x) for x in r["routes"].ravel()) if r["cold"][e]]
            need = []
            for e in routed:
                if e in pend:
                    need.append(pend[e])
                    ssd.advance(R)
                    if ssd.left[pend[e]] == 0 and ssd.done_at[pend[e]] <= R:
                        out["A in time"] += 1
                    else:
                        out["I late"] += 1
                else:
                    jid += 1
                    ssd.add(jid, True, R + HOST)
                    need.append(jid)
                    out["M demand"] += 1
            for e, j in pend.items():
                if e not in routed:
                    if pol["abandon"]:
                        ssd.drop(j)
                    elif ssd.left[j] == int(np.ceil(EXP / pol["piece"])) and all(f[1] != j for f in ssd.fly):
                        ssd.drop(j)          # not started: cancelled
            X = ssd.finish(need, R + HOST) if need else R + HOST
            stalled = X - R > 0.05 + HOST
            pol["_stalled"] = stalled
            if stalled:
                out["stall ms"] += X - R - HOST
                out["stall layers"] += 1
            if lead != 99 and i + lead < len(ts):
                pends[ts[i + lead]] = issue(ts[i + lead], R + HOST if pol.get("early") else X)
            # GPU time: memory traffic of reads landing while it computes
            gpu_free = R + (NOSTALL[n] - B_AFTER)          # the GPU waits from here to X
            t_end = max(gpu_free, X) + B_AFTER
            ssd.advance(t_end)
            landed = sum(1 for tl, _ in ssd.landed if tl < t_end and not gpu_free <= tl < X)
            ssd.landed = [x for x in ssd.landed if x[0] >= t_end]
            now = t_end + CONTEND * landed
            out["contention ms"] += CONTEND * landed
        now += TAIL[n]
        ssd.advance(now)
        ssd.landed = []
        out["time ms"] = now
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", nargs="*")
    ap.add_argument("--policies", default="base,ab,ab512,upf4,k6,k5,k5-512,spec,oracle,nopf")
    ap.add_argument("--guess", nargs="*", default=[], help="STBL_GUESS_LOG files (round 2 simulator)")
    ap.add_argument("--policies2", default="base,nopf,k4,k6,p2bg2,p2bg3,p2bg5,th20,oracle")
    a = ap.parse_args()
    if a.guess:
        main2(a.guess, a.policies2.split(","))
    for path in a.spec:
        P = prompt_len(path)
        recs = list(records(path))
        base_t = None
        for name in a.policies.split(","):
            o = simulate(recs, P, dict(POLICIES[name]))
            C = o["cycles"]
            base_t = base_t or o["time ms"]
            print(f"{os.path.basename(path)} {name:7s}: cycle {o['time ms'] / C:6.1f} ms ({o['time ms'] / base_t * 100 - 100:+5.1f}%), "
                  f"stall {o['stall ms'] / C:5.1f} ms in {o['stall layers'] / C:4.1f} layers, contention {o['contention ms'] / C:4.1f}; "
                  f"per cycle prefetch {o['prefetch reads'] / C:5.1f}, A {o['A in time'] / C:4.1f}, I {o['I late'] / C:4.1f}, "
                  f"M {o['M demand'] / C:4.1f}")


# ---- round 2: STBL_GUESS_LOG + STBL_TRACE of the same run ------------------------------------------------------------
# usage: ssd_sched.py --guess NAME.guess [...] [--policies2 base,...]   (NAME.trace and NAME.log next to each)
# The GPU timeline constants come from the run's own trace (calibrate): per position count n, head (F -> first routing),
# a layer without reads (routing to routing, less the landing cost of the pieces that landed in it), reads in -> next
# routing in stall layers, and tail (last layer's reads in -> next forward). Each piece landing while the GPU computes
# adds PIECE_COST (land_cost.py fit on the trace). Classes: demand first; prefetch only while no demand piece is queued
# or in flight (up to pf_max); background only while, in addition, no prefetch piece is queued (up to bg_max).

POL2 = {
    "base": dict(k=5, capn=12),
    "nopf": dict(k=0, capn=0),
    "k4": dict(k=4, capn=12),
    "k6": dict(k=6, capn=12),
    # L+2 guesses (layer t's router on t - 2's FFN input), issued at t - 2's routing
    "p2pf2": dict(k=5, capn=12, k2=2, cap2n=6, cls2="p", refine=True),
    "p2bg2": dict(k=5, capn=12, k2=2, cap2n=6, cls2="g", refine=True),
    "p2bg3": dict(k=5, capn=12, k2=3, cap2n=8, cls2="g", refine=True),
    "p2bg5": dict(k=5, capn=12, k2=5, cap2n=12, cls2="g", refine=True),
    "p2bg3keep": dict(k=5, capn=12, k2=3, cap2n=8, cls2="g", refine=False),
    "p2bg3b4": dict(k=5, capn=12, k2=3, cap2n=8, cls2="g", refine=True, bg_max=4),
    "p2bg3b8": dict(k=5, capn=12, k2=3, cap2n=8, cls2="g", refine=True, bg_max=8),
    # probability thresholds (hit rates by source, rank and position count, learned online over the run)
    "th14": dict(thresh=0.14),
    "th20": dict(thresh=0.20),
    "th25": dict(thresh=0.25),
    "th30": dict(thresh=0.30),
    "th20-2g20": dict(thresh=0.20, thresh2=0.20, cls2="g", refine=True),
    "th20-2g35": dict(thresh=0.20, thresh2=0.35, cls2="g", refine=True),
    "th20-2g50": dict(thresh=0.20, thresh2=0.50, cls2="g", refine=True),
    "th20-2p35": dict(thresh=0.20, thresh2=0.35, cls2="p", refine=True),
    "base-2g35": dict(k=5, capn=12, thresh2=0.35, cls2="g", refine=True),
    "base-2g50": dict(k=5, capn=12, thresh2=0.50, cls2="g", refine=True),
    "oracle": dict(oracle=True),
    "oracle2g": dict(oracle=True, oracle2="g"),
    # deferred landing: a prefetch piece read before its layer routes stays in pinned staging (only the SSD DMA write,
    # DMA_SHARE of the landing cost); it is copied into its slot while the GPU waits for reads, or at its layer's routing
    # if routed (the rest of the cost, and COPY latency), or never (unrouted)
    "defer": dict(k=5, capn=12, defer=True),
    "defer-k6": dict(k=6, capn=12, defer=True),
    "defer-k8": dict(k=8, capn=12, defer=True),
    "defer-th14": dict(thresh=0.14, defer=True),
    "defer-th10": dict(thresh=0.10, defer=True),
    "defer-2g3": dict(k=5, capn=12, k2=3, cap2n=12, cls2="g", refine=True, defer=True),
    "defer-2g5": dict(k=5, capn=12, k2=5, cap2n=12, cls2="g", refine=True, defer=True),
    "defer-2g3keep": dict(k=5, capn=12, k2=3, cap2n=12, cls2="g", refine=False, defer=True),
    "defer-2p3": dict(k=5, capn=12, k2=3, cap2n=12, cls2="p", refine=True, defer=True),
}
DMA_SHARE = 1 / 3          # NVMe write of the staging (of 56 MB: write 18.8, copy read 18.8 + write 18.8)
COPY = 51e6                # bytes per ms of the staging -> slot copies (bench_land: 64 experts alone 23.5 ms)
RMAX = 16  # ranks considered by the threshold policies


def guess_forwards(path):
    """[(n, {layer: (routes [n][K], cold [2][E] for layers + 1 / + 2, scores + bias [2][n][E])})] in run order,
    and the layer count."""
    raw = np.fromfile(path, dtype=np.uint8)
    nl, ne, K = (int(v) for v in np.frombuffer(raw[:12], np.int32))
    bias = np.frombuffer(raw[12:12 + nl * ne * 4], np.float32).reshape(nl, ne)
    at = 12 + nl * ne * 4
    fwds, cur, last = [], None, 1 << 30
    while at + 12 <= raw.size:
        il, n, pos = (int(v) for v in np.frombuffer(raw[at:at + 12], np.int32))
        size = 12 + n * K * 4 + 2 * ne + 2 * n * ne * 4
        if at + size > raw.size:
            break
        o = at + 12
        routes = np.frombuffer(raw[o:o + n * K * 4], np.int32).reshape(n, K)
        o += n * K * 4
        cold = raw[o:o + 2 * ne].astype(bool).reshape(2, ne)
        o += 2 * ne
        s = np.frombuffer(raw[o:o + 2 * n * ne * 4], np.float32).reshape(2, n, ne).copy()
        at += size
        for d in (0, 1):
            if il + 1 + d < nl:
                s[d] += bias[il + 1 + d]
        if il <= last:
            cur = (pos, n, {})
            fwds.append(cur)
        last = il
        cur[2][il] = (routes, cold, s)
    return fwds, nl


def calibrate(trace, P):
    """Timeline constants per position count from an STBL_TRACE (see above)."""
    import land_cost
    rows = land_cost.samples(trace)
    piece = 0.0243
    if len(rows) >= 50:
        L = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows])
        X = np.array([[r[2], r[3]] for r in rows], dtype=float)
        for l in np.unique(L):
            m = L == l
            y[m] -= y[m].mean()
            X[m] -= X[m].mean(0)
        piece = float(np.linalg.lstsq(X, y, rcond=None)[0][0])
    ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(trace)))
    fwd = [i for i, x in enumerate(ev) if x[1] == "F"]
    head, layer, after, tail, cyc = (defaultdict(list) for _ in range(5))
    for j, i0 in enumerate(fwd[:-1]):
        if ev[i0][3] < P:
            continue
        n = min(ev[i0][2], 8)
        seg = ev[i0:fwd[j + 1]]
        R, W, X = {}, {}, {}
        done = []
        for t, k, lay, x in seg:
            if k == "R":
                R.setdefault(lay, t)
            elif k == "W":
                W.setdefault(lay, t)
            elif k == "X":
                X.setdefault(lay, t)
            elif k in "YZzb":
                done.append(t)
        ls = sorted(R)
        if not ls:
            continue
        head[n].append(R[ls[0]] - ev[i0][0])
        cyc[n].append(ev[fwd[j + 1]][0] - ev[i0][0])
        for a, Lr in enumerate(ls[:-1]):
            w, x = W.get(Lr), X.get(Lr)
            t0, t1 = R[Lr], R[ls[a + 1]]
            if w is not None and x is not None and x - w > 0.05:
                after[n].append(t1 - x)
            else:
                layer[n].append(t1 - t0 - piece * sum(1 for t in done if t0 <= t < t1))
        tail[n].append(ev[fwd[j + 1]][0] - X.get(ls[-1], R[ls[-1]]))
    med = lambda d: {n: float(np.median(v)) for n, v in d.items() if v}
    c = dict(head=med(head), layer=med(layer), after=med(after), tail=med(tail), piece=piece,
             measured=sum(sum(v) for v in cyc.values()) / max(sum(len(v) for v in cyc.values()), 1))
    return c


def near(d, n):
    return d[n] if n in d else d[min(d, key=lambda k: abs(k - n))]


class SSD2:
    """Pieces in processor sharing at BW; classes d (demand), p (prefetch), g (background)."""

    def __init__(self, pf_max, bg_max):
        self.t = 0.0
        self.pf_max, self.bg_max = pf_max, bg_max
        self.q = {"d": [], "p": [], "g": []}   # queued pieces [job, bytes]
        self.fly = []                          # [remaining, job, class, bytes]
        self.left = defaultdict(int)
        self.done_at = {}
        self.landed = []                       # (time, bytes)
        self.cls = {}

    def add(self, job, cls, now, front=False):
        self.advance(now)
        nb = int(np.ceil(EXP / (2 << 20)))
        ps = [[job, min(2 << 20, EXP - i * (2 << 20))] for i in range(nb)]
        self.q[cls] = ps + self.q[cls] if front else self.q[cls] + ps
        self.left[job] += nb
        self.cls[job] = cls
        self.start()

    def queued(self, job):
        return sum(1 for c in "dpg" for p in self.q[c] if p[0] == job)

    def started(self, job):
        return self.left[job] < int(np.ceil(EXP / (2 << 20)))

    def drop(self, job):
        """Queued pieces are skipped (in-flight ones finish and land)."""
        for c in "pg":
            before = len(self.q[c])
            self.q[c] = [p for p in self.q[c] if p[0] != job]
            self.left[job] -= before - len(self.q[c])
        if self.left[job] == 0 and job not in self.done_at:
            self.done_at[job] = self.t

    def move(self, job, to, front=False):
        """The job's queued pieces go to class `to` (at its front or back)."""
        ps = []
        for c in "dpg":
            ps += [p for p in self.q[c] if p[0] == job]
            self.q[c] = [p for p in self.q[c] if p[0] != job]
        self.q[to] = ps + self.q[to] if front else self.q[to] + ps
        self.cls[job] = to
        self.start()

    def start(self):
        cnt = defaultdict(int)
        for f in self.fly:
            cnt[f[2]] += 1
        while self.q["d"] and len(self.fly) < DEPTH:
            j, b = self.q["d"].pop(0)
            self.fly.append([b, j, "d", b])
            cnt["d"] += 1
        if self.q["d"] or cnt["d"]:
            return
        while self.q["p"] and cnt["p"] < self.pf_max and len(self.fly) < DEPTH:
            j, b = self.q["p"].pop(0)
            self.fly.append([b, j, "p", b])
            cnt["p"] += 1
        if self.q["p"]:
            return
        while self.q["g"] and cnt["g"] < self.bg_max and len(self.fly) < DEPTH:
            j, b = self.q["g"].pop(0)
            self.fly.append([b, j, "g", b])
            cnt["g"] += 1

    def advance(self, until):
        while self.fly and self.t < until:
            rate = BW / len(self.fly)
            dt = min(f[0] for f in self.fly) / rate
            if self.t + dt > until:
                for f in self.fly:
                    f[0] -= rate * (until - self.t)
                self.t = until
                return
            self.t += dt
            for f in self.fly:
                f[0] -= rate * dt
            fin = [f for f in self.fly if f[0] <= 1e-6]
            self.fly = [f for f in self.fly if f[0] > 1e-6]
            for f in fin:
                self.left[f[1]] -= 1
                self.landed.append((self.t, f[3], f[1]))
                if self.left[f[1]] == 0:
                    self.done_at[f[1]] = self.t + LAT
            self.start()
        self.t = max(self.t, until)

    def finish(self, jobs, now):
        self.advance(now)
        while any(self.left[j] > 0 for j in jobs):
            if not self.fly:
                self.start()
                if not self.fly:
                    raise RuntimeError("stuck")
            self.advance(self.t + min(f[0] for f in self.fly) / (BW / len(self.fly)) + 1e-9)
        return max([now] + [self.done_at[j] for j in jobs])


def ranked(s, cold, k, cap):
    """Each position's top k (score + bias) interleaved by rank, the uncached ones, at most cap."""
    n = s.shape[0]
    tops = [np.argsort(-s[j], kind="stable")[:k] for j in range(n)]
    out = []
    for r in range(k):
        for j in range(n):
            e = int(tops[j][r])
            if e not in out:
                out.append(e)
    return [e for e in out[:cap] if cold[e]]


def min_ranks(s, cold):
    """Uncached experts among the top RMAX of some position -> best rank."""
    best = {}
    for j in range(s.shape[0]):
        for r, e in enumerate(np.argsort(-s[j], kind="stable")[:RMAX]):
            e = int(e)
            if cold[e] and r < best.get(e, RMAX):
                best[e] = r
    return best


class HitRate:
    """Online hit rate of uncached guesses by (source, best rank, position-count bucket); prior until MIN samples."""
    MIN = 30

    def __init__(self):
        self.c = defaultdict(lambda: [0, 0])

    @staticmethod
    def key(src, r, n):
        return src, r, min(n, 4)

    def p(self, src, r, n):
        h, t = self.c[self.key(src, r, n)]
        return h / t if t >= self.MIN else 1.0 / (1 + r)

    def update(self, src, best, routed, n):
        for e, r in best.items():
            v = self.c[self.key(src, r, n)]
            v[0] += e in routed
            v[1] += 1


def simulate2(fwds, nl, P, cal, pol):
    ssd = SSD2(pol.get("pf_max", 8), pol.get("bg_max", 2))
    defer = pol.get("defer", False)
    hr = HitRate()
    piece_ms = cal["piece"] / (EXP / 9)
    out = defaultdict(float)
    now, jid = 0.0, 0
    for pos, n0, recs in fwds:
        if pos < P or 0 not in recs:
            continue
        n = min(n0, 8)
        out["cycles"] += 1
        R0 = now + near(cal["head"], n)
        pend = defaultdict(dict)   # target layer -> expert -> job
        jsrc = {}                  # job -> source (1: L+1 guess, 2: L+2 only)
        staged = {}                # defer: prefetch job -> bytes read into staging, not yet copied into its slot
        urgent = set()             # defer: prefetch jobs routed at their layer (their pieces land at once)

        def issue(t, at, src):
            """Prefetches for target t at time `at` from layer t - src's guess."""
            nonlocal jid
            rec = recs.get(t - src)
            if rec is None or t >= nl or t not in recs:
                return
            routes, cold, s = rec
            sc, cd = s[src - 1], cold[src - 1]
            if pol.get("oracle"):
                if src == 2 and not pol.get("oracle2"):
                    return
                g = [e for e in dict.fromkeys(int(x) for x in recs[t][0].ravel()) if cd[e]]
            elif src == 1 and "thresh" in pol:
                best = min_ranks(sc, cd)
                g = sorted((e for e, r in best.items() if hr.p(1, r, n) >= pol["thresh"]), key=lambda e: -hr.p(1, best[e], n))
            elif src == 1:
                g = ranked(sc, cd, pol["k"], pol["k"] if n == 1 else pol["capn"])
            elif "thresh2" in pol:
                best = min_ranks(sc, cd)
                g = sorted((e for e, r in best.items() if hr.p(2, r, n) >= pol["thresh2"]), key=lambda e: -hr.p(2, best[e], n))
            elif pol.get("k2"):
                g = ranked(sc, cd, pol["k2"], pol["k2"] if n == 1 else pol["cap2n"])
            else:
                return
            cls = "p" if src == 1 else pol.get("oracle2") or pol.get("cls2", "p")
            for e in g:
                if e in pend[t]:
                    j = pend[t][e]
                    if src == 1 and jsrc[j] == 2:   # an L+2 read the L+1 guess also wants
                        jsrc[j] = 1
                        if ssd.cls.get(j) == "g":
                            ssd.move(j, "p")
                            out["promoted"] += 1
                    continue
                jid += 1
                pend[t][e] = jid
                jsrc[jid] = src
                staged[jid] = 0
                ssd.add(jid, cls, at)
                out[f"reads {cls}"] += 1
            if src == 1 and pol.get("refine"):  # earlier L+2 reads of t the new guess leaves out
                for e, j in list(pend[t].items()):
                    if jsrc[j] == 2:
                        ssd.drop(j)
                        out["refined"] += 1
                        del pend[t][e]

        # layer 0 has no reads; it routes at R0 and issues layer 1's (and 2's) prefetches
        issue(1, R0 + HOST, 1)
        issue(2, R0 + HOST, 2)
        now = R0 + near(cal["layer"], n)
        for t in range(1, nl):
            if t not in recs:
                break
            R = now
            routes = recs[t][0]
            routed_all = list(dict.fromkeys(int(x) for x in routes.ravel()))
            cold = recs[t - 1][1][0]
            # online hit rates of both sources for target t
            hr.update(1, min_ranks(recs[t - 1][2][0], cold), set(routed_all), n)
            if t >= 2:
                hr.update(2, min_ranks(recs[t - 2][2][1], recs[t - 2][1][1]), set(routed_all), n)
            need = []
            ssd.advance(R)
            copy_at_r = 0
            for e in routed_all:
                if not cold[e]:
                    continue
                j = pend[t].pop(e, None)
                if j is not None:
                    need.append(j)
                    if defer:
                        urgent.add(j)
                        copy_at_r += staged.pop(j, 0)
                    if ssd.left[j] == 0 and ssd.done_at[j] <= R:
                        out["A in time"] += 1
                    else:
                        out["I late"] += 1
                        if not ssd.started(j):
                            ssd.move(j, "d")        # not started: taken by the demand read
                        elif ssd.cls.get(j) == "g":
                            ssd.move(j, "p", front=True)
                else:
                    jid += 1
                    ssd.add(jid, "d", R + HOST)
                    need.append(jid)
                    out["M demand"] += 1
            for e, j in pend.pop(t, {}).items():    # unrouted: abandoned
                ssd.drop(j)
                out["unrouted"] += 1
                out["discarded MB"] += staged.pop(j, 0) / 1e6 if defer else 0
            X = ssd.finish(need, R + HOST) if need else R + HOST
            cont_r = 0.0
            if copy_at_r:                            # routed experts in staging: copied now, during the cached ones' work
                X = max(X, R + HOST + copy_at_r / COPY)
                cont_r = piece_ms * copy_at_r * (1 - DMA_SHARE)
                out["contention ms"] += cont_r
            if X - R > 0.05 + HOST:
                out["stall ms"] += X - R - HOST
                out["stall layers"] += 1
            issue(t + 1, R + HOST, 1)
            issue(t + 2, R + HOST, 2)
            lay = near(cal["layer"], n)
            aft = min(near(cal["after"], n), lay)
            gpu_free = R + lay - aft
            t_end = max(gpu_free, X) + aft
            ssd.advance(t_end)
            cost = 0.0
            for tl, b, j in ssd.landed:
                f = 1.0
                if defer and j in staged and j not in urgent:   # into staging only
                    staged[j] += b
                    f = DMA_SHARE
                if not gpu_free <= tl < X:
                    cost += piece_ms * b * f
            ssd.landed = []
            if defer and X > gpu_free:               # the GPU waits: staged experts are copied meanwhile, for free
                room = (X - gpu_free) * COPY
                for j in list(staged):
                    if staged[j] and room > 0:
                        c = min(staged[j], room)
                        staged[j] -= c
                        room -= c
                        out["copied in stalls MB"] += c / 1e6
            now = t_end + cost + cont_r
            out["contention ms"] += cost
        now += near(cal["tail"], n)
        for t, d in pend.items():
            for j in d.values():
                ssd.drop(j)
                staged.pop(j, None)
        ssd.advance(now)
        ssd.landed = []
        out["time ms"] = now
    return out


def main2(paths, policies):
    import spec_eval  # noqa: F401  (prompt_len of the .log next to it)
    for path in paths:
        base = os.path.splitext(path)[0]
        P = prompt_len(base + ".spec")
        cal = calibrate(base + ".trace", P)
        fwds, nl = guess_forwards(path)
        print(f"{os.path.basename(base)}: measured cycle {cal['measured']:.1f} ms; per landed expert "
              f"{cal['piece'] * 9:.3f} ms; layer (n=1/2/4) " +
              "/".join(f"{near(cal['layer'], k):.2f}" for k in (1, 2, 4)) + "; after " +
              "/".join(f"{near(cal['after'], k):.2f}" for k in (1, 2, 4)) + "; tail " +
              "/".join(f"{near(cal['tail'], k):.1f}" for k in (1, 2, 4)))
        bt = None
        for name in policies:
            o = simulate2(fwds, nl, P, cal, dict(POL2[name]))
            C = max(o["cycles"], 1)
            bt = bt or o["time ms"]
            print(f"  {name:10s}: cycle {o['time ms'] / C:6.1f} ms ({o['time ms'] / bt * 100 - 100:+5.1f}%), stall "
                  f"{o['stall ms'] / C:5.1f} in {o['stall layers'] / C:4.1f} layers, contention {o['contention ms'] / C:4.1f}; "
                  f"reads p {o['reads p'] / C:5.1f} g {o['reads g'] / C:5.1f} (promoted {o['promoted'] / C:4.1f}, "
                  f"refined {o['refined'] / C:4.1f}, unrouted {o['unrouted'] / C:4.1f}); A {o['A in time'] / C:4.1f}, "
                  f"I {o['I late'] / C:4.1f}, M {o['M demand'] / C:4.1f}" +
                  (f"; staging copied in stalls {o['copied in stalls MB'] / C:.0f} MB, discarded {o['discarded MB'] / C:.0f} MB"
                   if POL2[name].get("defer") else ""))


if __name__ == "__main__":
    main()
