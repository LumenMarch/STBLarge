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
    ap.add_argument("spec", nargs="+")
    ap.add_argument("--policies", default="base,ab,ab512,upf4,k6,k5,k5-512,spec,oracle,nopf")
    a = ap.parse_args()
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


if __name__ == "__main__":
    main()
