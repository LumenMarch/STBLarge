"""Which tokens a byte automaton lets through, for the whole vocabulary at once (regex_constraint.py, grammar_constraint.py).

Automaton is the base of those two: a state is a hashable object, empty (falsy) when dead; a subclass gives step(state, byte)
and final(state). advance(state, data) and done(state) are what serve.Constraint calls (as for json_constraint's Grammar);
token_mask(state, tok, n, eos) is the bool array of the n tokens the state allows, the end tokens when the text may end there.

A mask is one walk over the vocabulary, column by column (numpy): the tokens with bytes, longest first, their bytes concatenated
once per tokenizer (Vocab); every token's state id goes through a table [state id, byte] -> state id filled as the walk meets
transitions it has not seen (step() once each, kept across masks); a token leaves the walk when its state dies or its bytes end
(allowed when it ends alive). So a mask costs one gather per byte of the tokens still alive, not a step per token, and masks
are kept per state (the last MASKS)."""

import threading
from collections import OrderedDict

import numpy as np

import json_constraint

DEAD = frozenset()


class Vocab:
    """The tokens of a tokenizer that have bytes (special / added tokens have none and are never allowed by bytes), longest
    first: ids, lens, and their bytes concatenated (flat, at off)."""

    def __init__(self, tb, n):
        got = [(t, b) for t in range(n) for b in (tb(t),) if b]
        got.sort(key=lambda x: -len(x[1]))
        self.n = n
        self.ids = np.array([t for t, _ in got], np.int64)
        self.lens = np.array([len(b) for _, b in got], np.int64)
        self.flat = np.frombuffer(b"".join(b for _, b in got), np.uint8)
        self.off = np.concatenate([[0], np.cumsum(self.lens)[:-1]]).astype(np.int64)


_vocabs = {}
_vocab_lock = threading.Lock()


def vocab_of(tok, n):
    """The Vocab of tok's first n ids (built once per tokenizer and n), from json_constraint.token_bytes as serve.Constraint reads
    a token's bytes."""
    key = (id(tok), n)
    with _vocab_lock:
        v = _vocabs.get(key)
        if v is None or v[0] is not tok:
            v = _vocabs[key] = (tok, Vocab(lambda t: json_constraint.token_bytes(tok, t), n))
        return v[1]


class Automaton:
    MEMO = 1 << 20  # (state, byte) steps kept before the memo starts over
    TABLE = 1 << 16  # state ids in the mask table before it starts over (at the start of a mask)
    MASKS = 64

    def __init__(self, start):
        self.start = start
        self.memo = {}
        self.masks = OrderedDict()
        self.lock = threading.Lock()
        self._reset_table()

    # what a subclass gives
    def step(self, state, b):
        raise NotImplementedError

    def final(self, state):
        raise NotImplementedError

    # what serve.Constraint calls
    def next(self, state, b):
        key = (state, b)
        r = self.memo.get(key)
        if r is None:
            if len(self.memo) > self.MEMO:
                self.memo.clear()
            r = self.memo[key] = self.step(state, b) or DEAD
        return r

    def advance(self, state, data):
        for b in data:
            state = self.next(state, b)
            if not state:
                return DEAD
        return state

    def done(self, state):
        return bool(state) and self.final(state)

    def token_mask(self, state, tok, n, eos=()):
        m = self.mask(state, vocab_of(tok, n)).copy()
        if eos and self.done(state):
            m[[e for e in eos if 0 <= e < n]] = True
        return m

    # the walk
    def _reset_table(self):
        self.ids, self.states = {DEAD: 0}, [DEAD]
        self.table = np.zeros((64, 256), np.int32) - 1
        self.table[0] = 0

    def _id(self, s):
        i = self.ids.get(s)
        if i is None:
            i = self.ids[s] = len(self.states)
            self.states.append(s)
            if i >= len(self.table):
                grow = np.zeros((len(self.table), 256), np.int32) - 1
                self.table = np.concatenate([self.table, grow])
        return i

    def mask(self, state, voc):
        """The bool array of voc.n: the tokens whose bytes state lets through (end tokens not included)."""
        key = (state, id(voc))
        with self.lock:
            m = self.masks.get(key)
            if m is not None:
                self.masks.move_to_end(key)
                return m
            if len(self.states) > self.TABLE:
                self._reset_table()
            m = np.zeros(voc.n, bool)
            rows = np.arange(len(voc.ids))
            cur = np.full(len(rows), self._id(state), np.int32)
            j = 0
            while rows.size:
                b = voc.flat[voc.off[rows] + j]
                nxt = self.table[cur, b]
                unk = nxt < 0
                if unk.any():
                    for p in np.unique(cur[unk].astype(np.int64) * 256 + b[unk]).tolist():
                        i, c = divmod(p, 256)
                        k = self._id(self.next(self.states[i], c))
                        self.table[i, c] = k
                    nxt = self.table[cur, b]
                end = voc.lens[rows] == j + 1
                live = nxt != 0
                m[voc.ids[rows[end & live]]] = True
                keep = live & ~end
                rows, cur = rows[keep], nxt[keep]
                j += 1
            self.masks[key] = m
            if len(self.masks) > self.MASKS:
                self.masks.popitem(last=False)
            return m
