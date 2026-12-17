"""Strictly lossless (TVD=0 / 0-ULP) CPU-side speculative drafting helpers:
  - ContextSAM: per-conversation exact multi-order suffix matcher (O(1) per token, < 5 us/query)
  - SpecMemory: persistent cross-session 3/5/8-gram phrase table with atomic SHA-256 persistence

All proposed tokens are verified verbatim by the target model's exact verifier (greedy or
position-keyed Philox4x64-10 Gumbel-Max), preserving 100% bit-exact output parity.
"""
from collections import OrderedDict
import hashlib
import os
import struct


class ContextSAM:
    """Exact context suffix matcher over a conversation's committed token stream.

    Indexes end positions p <= len(toks) - 2 for orders (8, 5, 4, 3), so every stored
    position is guaranteed to have at least one continuation token toks[p + 1].
    """

    ORDERS = (8, 5, 4, 3)

    def __init__(self, max_tokens=16384):
        self.max_tokens = max_tokens
        self.toks = []
        self.idx = {o: {} for o in self.ORDERS}
        self._indexed_to = -1  # highest end index p already inserted into self.idx

    def feed(self, tokens):
        if not tokens:
            return
        toks = self.toks
        if len(tokens) > self.max_tokens:
            tokens = tokens[-self.max_tokens:]
            toks.clear()
            for d in self.idx.values():
                d.clear()
            self._indexed_to = -1
        toks.extend(int(t) for t in tokens)
        if len(toks) > self.max_tokens * 2:
            # Compact periodically while preserving the most recent max_tokens history
            drop = len(toks) - self.max_tokens
            del toks[:drop]
            for d in self.idx.values():
                d.clear()
            self._indexed_to = -1
        # Index every end position p up to len(toks) - 2 so toks[p + 1] always exists
        end_p = len(toks) - 2
        if end_p <= self._indexed_to:
            return
        start_p = max(0, self._indexed_to + 1)
        idx8, idx5, idx4, idx3 = self.idx[8], self.idx[5], self.idx[4], self.idx[3]
        for p in range(start_p, end_p + 1):
            if p >= 2:
                idx3[(toks[p - 2], toks[p - 1], toks[p])] = p
                if p >= 3:
                    idx4[(toks[p - 3], toks[p - 2], toks[p - 1], toks[p])] = p
                    if p >= 4:
                        idx5[(toks[p - 4], toks[p - 3], toks[p - 2], toks[p - 1], toks[p])] = p
                        if p >= 7:
                            idx8[(toks[p - 7], toks[p - 6], toks[p - 5], toks[p - 4],
                                  toks[p - 3], toks[p - 2], toks[p - 1], toks[p])] = p
        self._indexed_to = end_p

    def query(self, max_k=7, min_len=3, extra=None):
        """Return (draft_tokens, exact_match_len) matching the current suffix (+ optional extra drafts).

        When `extra` is None, queries against the committed tail self.toks[-32:].
        When `extra` is provided (Mode B tail extension after DSpark), queries against
        self.toks[-32:] + extra without mutating self.toks.
        """
        toks = self.toks
        n = len(toks)
        if max_k <= 0 or n < min_len + 1:
            return [], 0
        if extra:
            tail = toks[max(0, n - 32):] + list(extra)
        else:
            tail = toks[max(0, n - 32):]
        tl = len(tail)
        if tl < min_len:
            return [], 0

        best_p = -1
        matched_order = 0
        for o in self.ORDERS:
            if o > tl or o < min_len:
                continue
            key = tuple(tail[tl - o:tl])
            p = self.idx[o].get(key, -1)
            if p >= 0 and p + 1 < n:
                best_p = p
                matched_order = o
                break
        if best_p < 0:
            return [], 0

        # Extend backwards to measure exact suffix match length (capped at 32)
        mlen = matched_order
        max_back = min(tl, best_p + 1, 32)
        while mlen < max_back and toks[best_p - mlen] == tail[tl - 1 - mlen]:
            mlen += 1
        if mlen < min_len:
            return [], 0

        # Extract up to max_k continuation tokens strictly from committed history
        avail = min(max_k, n - 1 - best_p)
        if avail <= 0:
            return [], 0
        return toks[best_p + 1:best_p + 1 + avail], mlen


class SpecMemory:
    """Persistent cross-session multi-order {8, 5, 3} phrase memory (fail-closed SHA-256 binary)."""

    MAGIC = b"STSM"
    VERSION = 1
    ORDERS = (8, 5, 3)

    def __init__(self, max_per_order=80000):
        self.max_per_order = max(1024, int(max_per_order))
        # key (tuple of ints) -> [next_tok, hits, total]
        self.tables = {o: OrderedDict() for o in self.ORDERS}
        self.dirty = False

    def total_entries(self):
        return sum(len(t) for t in self.tables.values())

    def learn(self, tokens):
        """Update n-gram tables from verified, committed target tokens only."""
        n = len(tokens)
        if n < 4:
            return
        max_e = self.max_per_order
        toks = [int(t) for t in tokens]
        for o in self.ORDERS:
            if n <= o:
                continue
            tab = self.tables[o]
            for i in range(o, n):
                key = tuple(toks[i - o:i])
                nxt = toks[i]
                ent = tab.get(key)
                if ent is None:
                    if len(tab) >= max_e:
                        tab.popitem(last=False)
                    tab[key] = [nxt, 1, 1]
                else:
                    tab.move_to_end(key)
                    if ent[0] == nxt:
                        if ent[1] < 65535:
                            ent[1] += 1
                        if ent[2] < 65535:
                            ent[2] += 1
                    else:
                        if ent[2] < 65535:
                            ent[2] += 1
                        if ent[1] * 2 < ent[2]:
                            ent[0] = nxt
                            ent[1] = 1
                            ent[2] = 2
            self.dirty = True

    def propose(self, tail, max_k=7, min_order=5, min_hits=3, min_prob=0.85):
        """Strictly causal multi-step continuation lookup from committed suffix `tail`.

        Returns (draft_tokens, first_matched_order, min_confidence).
        """
        if max_k <= 0 or len(tail) < 3:
            return [], 0, 0.0
        ctx = [int(t) for t in tail[-8:]]
        out = []
        first_order = 0
        min_conf = 1.0
        for step in range(max_k):
            req_o = min_order if step == 0 else 3
            found = None
            matched_o = 0
            for o in self.ORDERS:
                if o < req_o or len(ctx) < o:
                    continue
                ent = self.tables[o].get(tuple(ctx[-o:]))
                if ent is not None and ent[1] >= min_hits:
                    prob = ent[1] / ent[2]
                    if prob >= min_prob:
                        found = ent[0]
                        matched_o = o
                        if prob < min_conf:
                            min_conf = prob
                        break
            if found is None:
                break
            if step == 0:
                first_order = matched_o
            out.append(found)
            ctx.append(found)
            if len(ctx) > 8:
                del ctx[0]
        return out, first_order, (min_conf if out else 0.0)

    def save(self, path, fp16):
        """Atomic write with magic, version, 16-byte model/tokenizer fingerprint, and trailing SHA-256."""
        fp_b = fp16[:16].ljust(16, b"\x00")
        chunks = [struct.pack("<4sI16sIII", self.MAGIC, self.VERSION, fp_b,
                              len(self.tables[8]), len(self.tables[5]), len(self.tables[3]))]
        for o in self.ORDERS:
            fmt = "<" + "i" * o + "iHH"
            pack = struct.Struct(fmt).pack
            buf = bytearray()
            for key, (nxt, hits, tot) in self.tables[o].items():
                buf += pack(*key, nxt, min(hits, 65535), min(tot, 65535))
            chunks.append(bytes(buf))
        body = b"".join(chunks)
        digest = hashlib.sha256(body).digest()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(body)
            f.write(digest)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self.dirty = False
        return self.total_entries()

    def load(self, path, fp16):
        """Fail-closed load: validates header, fingerprint, exact byte length, and SHA-256."""
        if not os.path.isfile(path):
            return 0
        with open(path, "rb") as f:
            raw = f.read()
        hdr_sz = 4 + 4 + 16 + 12
        if len(raw) < hdr_sz + 32:
            return 0
        body, digest = raw[:-32], raw[-32:]
        if hashlib.sha256(body).digest() != digest:
            return 0
        magic, ver, fp_b, n8, n5, n3 = struct.unpack("<4sI16sIII", body[:hdr_sz])
        if magic != self.MAGIC or ver != self.VERSION or fp_b != fp16[:16].ljust(16, b"\x00"):
            return 0
        counts = (n8, n5, n3)
        expect = hdr_sz
        for o, cnt in zip(self.ORDERS, counts):
            expect += cnt * (o * 4 + 8)
        if len(body) != expect:
            return 0
        off = hdr_sz
        max_e = self.max_per_order
        loaded = 0
        for o, cnt in zip(self.ORDERS, counts):
            tab = self.tables[o]
            tab.clear()
            st = struct.Struct("<" + "i" * o + "iHH")
            rec_sz = st.size
            skip = max(0, cnt - max_e)
            off += skip * rec_sz
            for _ in range(cnt - skip):
                vals = st.unpack_from(body, off)
                off += rec_sz
                tab[vals[:o]] = [vals[o], vals[o + 1], max(vals[o + 2], vals[o + 1], 1)]
                loaded += 1
        self.dirty = False
        return loaded
