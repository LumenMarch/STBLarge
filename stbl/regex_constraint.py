"""guided_regex / structured_outputs.regex for serve.py: the output is a whole match of a regular expression, as a byte automaton.

The pattern is parsed into a tree, compiled to an NFA over bytes (each character class becomes the byte sequences of its
UTF-8 encodings, so a token may end inside a character and a byte that no character of the class can start or go on with is
refused at once), and walked as sets of NFA states (a DFA built as the output and the masks meet its states: Regex.step).

The dialect is the one vLLM's default backend (xgrammar) takes, which is what its docs call the Rust style:
  literals, \\ before any punctuation, \\n \\t \\r \\f \\v \\0 \\a \\e, \\xHH, \\x{H...}, \\uHHHH, \\u{H...}, \\cX
  [...] [^...] with ranges; \\d \\w (ASCII: [0-9], [0-9A-Za-z_]) \\s (ECMAScript whitespace) and \\D \\W \\S, in a class too
  .  any character, newline included (xgrammar's)
  * + ? {m} {m,} {m,n} (a trailing ? (lazy) is taken: the same language for a whole match), | ( ) (?: ) (?<name> ) (?P<name> )
  ^ first and $ last: dropped (the match is of the whole output anyway)
Refused (RegexError, a 400 naming it): backreferences, lookahead / lookbehind, \\b \\B, \\A \\z \\Z \\G, \\p{..}, flags such as
(?i), possessive quantifiers, ^ or $ elsewhere, POSIX classes, a NUL, {,n}, counts above REP_MAX, an NFA above NFA_MAX states.
"""

import threading
from collections import OrderedDict

from token_mask import DEAD, Automaton

REP_MAX = 2000  # llama.cpp's MAX_REPETITION_THRESHOLD
NFA_MAX = 200000
ANY = ((0, 0xD7FF), (0xE000, 0x10FFFF))  # every Unicode scalar value (no surrogates: they have no UTF-8)
DIGIT = ((0x30, 0x39),)
WORD = ((0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A))
SPACE = ((0x09, 0x0D), (0x20, 0x20), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F),
         (0x205F, 0x205F), (0x3000, 0x3000), (0xFEFF, 0xFEFF))
CONTROL = {"n": 10, "t": 9, "r": 13, "f": 12, "v": 11, "0": 0, "a": 7, "e": 27}
HEX = "0123456789abcdefABCDEF"


class RegexError(ValueError):
    pass


# ---- character sets: sorted, merged tuples of (lo, hi) code point ranges, never a surrogate
def norm(ranges):
    out = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    cut = []
    for lo, hi in out:  # without the surrogates
        for a, b in ANY:
            if max(lo, a) <= min(hi, b):
                cut.append((max(lo, a), min(hi, b)))
    return tuple(cut)


def complement(ranges):
    out, at = [], 0
    for lo, hi in norm(ranges) + ((0x110000, 0x110000),):
        if at < lo:
            out.append((at, lo - 1))
        at = hi + 1
    return norm(out)


def utf8_seqs(lo, hi):
    """The byte-range sequences ([(lo, hi), ...], one range per byte) whose union is exactly the UTF-8 encodings of the code
    points lo..hi (the split of the Rust regex crate's utf8 module: each piece has one encoded length and differs only in
    whole trailing bytes)."""
    out, todo = [], [(lo, hi)]
    while todo:
        s, e = todo.pop()
        if s <= 0xDFFF and e >= 0xD800:  # surrogates are not characters
            if e > 0xDFFF:
                todo.append((0xE000, e))
            if s < 0xD800:
                todo.append((s, 0xD7FF))
            continue
        cut = next(((s, mx, mx + 1, e) for mx in (0x7F, 0x7FF, 0xFFFF) if s <= mx < e), None)
        if cut is None and e > 0x7F:
            for i in (1, 2, 3):
                m = (1 << (6 * i)) - 1
                if (s & ~m) != (e & ~m):
                    if s & m:
                        cut = (s, s | m, (s | m) + 1, e)
                        break
                    if (e & m) != m:
                        cut = (s, (e & ~m) - 1, e & ~m, e)
                        break
        if cut:
            todo.append(cut[2:])
            todo.append(cut[:2])
            continue
        out.append(list(zip(chr(s).encode(), chr(e).encode())))
    return out


# ---- the parser: ("set", ranges) | ("cat", [node]) | ("alt", [node]) | ("rep", node, lo, hi or None)
class Parser:
    def __init__(self, s):
        self.s, self.i = s, 0

    def err(self, msg):
        raise RegexError(f"regex: {msg} (at {self.i} in {self.s!r})")

    def peek(self, k=0):
        return self.s[self.i + k] if self.i + k < len(self.s) else None

    def take(self):
        c = self.peek()
        if c is None:
            self.err("the pattern ends too early")
        self.i += 1
        return c

    def parse(self):
        node = self.alt()
        if self.peek() is not None:
            self.err("unmatched ')'")
        return node

    def alt(self):
        alts = [self.seq()]
        while self.peek() == "|":
            self.i += 1
            alts.append(self.seq())
        return alts[0] if len(alts) == 1 else ("alt", alts)

    def seq(self):
        items = []
        while self.peek() is not None and self.peek() not in "|)":
            items.append(self.quant(self.atom()))
        return items[0] if len(items) == 1 else ("cat", items)

    def count(self):
        """{m}, {m,}, {m,n} after its '{': (m, n or None)."""
        def num():
            j = self.i
            while self.peek() is not None and self.peek().isdigit():
                self.i += 1
            return int(self.s[j:self.i]) if self.i > j else None
        lo = num()
        if lo is None:
            self.err("a repetition count needs its lower bound ({m}, {m,} or {m,n}; {,n} is not taken)")
        hi = lo
        if self.peek() == ",":
            self.i += 1
            hi = num()
        if self.peek() != "}":
            self.err("invalid repetition count")
        self.i += 1
        if max(lo, hi or 0) > REP_MAX:
            self.err(f"a repetition count above {REP_MAX}")
        if hi is not None and hi < lo:
            self.err("a repetition count whose maximum is below its minimum")
        return lo, hi

    def quant(self, node):
        c = self.peek()
        if c is None or c not in "*+?{":
            return node
        self.i += 1
        lo, hi = {"*": (0, None), "+": (1, None), "?": (0, 1)}.get(c) or self.count()
        if self.peek() == "?":  # lazy: the same whole matches
            self.i += 1
        elif self.peek() == "+":
            self.err("possessive quantifiers are not supported")
        if self.peek() is not None and self.peek() in "*+?{":
            self.err("two repetition operators in a row")
        return ("rep", node, lo, hi)

    def atom(self):
        c = self.take()
        if c == "(":
            if self.peek() == "?":
                rest = self.s[self.i:]
                if rest.startswith(("?=", "?!")):
                    self.err("lookahead is not supported")
                if rest.startswith(("?<=", "?<!")):
                    self.err("lookbehind is not supported")
                if rest.startswith("?P="):
                    self.err("backreferences are not supported")
                if rest.startswith("?:"):
                    self.i += 2
                elif rest.startswith(("?<", "?P<")):
                    self.i += 2 if rest.startswith("?<") else 3
                    j = self.s.find(">", self.i)
                    name = self.s[self.i:j] if j > 0 else ""
                    if not name or not (name[0].isalpha() or name[0] == "_") or not all(x.isalnum() or x == "_" for x in name):
                        self.err("a group name must be a word, closed by '>'")
                    self.i = j + 1
                else:
                    self.err("group flags and modifiers ((?i) and the like) are not supported")
            node = self.alt()
            if self.peek() != ")":
                self.err("the parenthesis is not closed")
            self.i += 1
            return node
        if c == "[":
            return ("set", self.cls())
        if c == ".":
            return ("set", ANY)
        if c == "\\":
            v = self.escape(False)
            return ("set", v if isinstance(v, tuple) else ((v, v),))
        if c == "^":
            self.err("'^' is taken only at the start of the pattern")
        if c == "$":
            self.err("'$' is taken only at the end of the pattern")
        if c in "*+?":
            self.err(f"'{c}' with nothing to repeat")
        if c == "{":
            self.err("'{' that does not follow something to repeat (write \\{ for the character)")
        return ("set", ((ord(c), ord(c)),))

    def hexnum(self, k):
        """k hex digits, or {H...}."""
        if self.peek() == "{":
            j = self.s.find("}", self.i)
            if j < 0:
                self.err("a bad \\x / \\u escape")
            h, self.i = self.s[self.i + 1:j], j + 1
        else:
            h = self.s[self.i:self.i + k]
            self.i += k
            if len(h) != k:
                self.err("a bad \\x / \\u escape")
        if not h or len(h) > 8 or any(x not in HEX for x in h):
            self.err("a bad \\x / \\u escape")
        v = int(h, 16)
        if v > 0x10FFFF or 0xD800 <= v <= 0xDFFF:
            self.err(f"\\u{{{h}}} is not a Unicode scalar value")
        return v

    def escape(self, in_class):
        """After a backslash: a code point, or a set (a tuple) for \\d \\w \\s and their negations."""
        c = self.peek()
        if c is None:
            self.err("the escape sequence is not finished")
        self.i += 1
        sets = {"d": DIGIT, "w": WORD, "s": SPACE}
        if c in sets:
            return norm(sets[c])
        if c.lower() in sets and c.isupper():
            return complement(sets[c.lower()])
        if c in CONTROL:
            return CONTROL[c]
        if c == "x":
            return self.hexnum(2)
        if c == "u":
            return self.hexnum(4)
        if c == "c":
            x = self.take()
            if not x.isascii() or not x.isalpha():
                self.err("\\c takes a letter")
            return ord(x) % 32
        if c in "123456789k":
            self.err("backreferences are not supported")
        if c in "bB":
            self.err("word boundaries (\\b, \\B) are not supported")
        if c in "pP":
            self.err("Unicode property classes (\\p{..}, \\P{..}) are not supported")
        if c in "AzZG":
            self.err(f"the anchor \\{c} is not supported")
        if c.isalnum():
            self.err(f"unknown escape \\{c}")
        return ord(c)

    def cls(self):
        """A class after its '[': its ranges."""
        neg = self.peek() == "^"
        self.i += neg
        items, first = [], True
        while True:
            c = self.peek()
            if c is None:
                self.err("unclosed '['")
            if c == "]" and not first:
                self.i += 1
                break
            if c == "[" and self.peek(1) in (":", ".", "="):
                self.err("POSIX classes ([:alpha:] and the like) are not supported")
            if c == "[":
                self.err("a '[' inside a class (write \\[ for the character)")
            lo = self.cls_atom()
            first = False
            if isinstance(lo, tuple):
                items += lo
                continue
            if self.peek() == "-" and self.peek(1) not in ("]", None):
                self.i += 1
                hi = self.cls_atom()
                if isinstance(hi, tuple):
                    self.err("a range that ends in a class (\\d, \\w, \\s)")
                if hi < lo:
                    self.err("a range out of order")
                items.append((lo, hi))
            else:
                items.append((lo, lo))
        r = complement(items) if neg else norm(items)
        if not r:
            self.err("an empty character class")
        return r

    def cls_atom(self):
        c = self.take()
        return self.escape(True) if c == "\\" else ord(c)


def parse(pattern):
    if not isinstance(pattern, str):
        raise RegexError("regex: the pattern must be a string")
    if "\x00" in pattern:
        raise RegexError("regex: the pattern must not contain NUL characters")
    s = pattern[1:] if pattern.startswith("^") else pattern
    if s.endswith("$"):  # a last '$' that is not escaped (an even run of backslashes before it)
        j = len(s) - 1
        if (j - len(s[:j].rstrip("\\"))) % 2 == 0:
            s = s[:j]
    return Parser(s).parse()


# ---- the NFA over bytes
class NFA:
    def __init__(self):
        self.eps, self.edges = [], []

    def new(self):
        if len(self.eps) >= NFA_MAX:
            raise RegexError(f"regex: too large (above {NFA_MAX} automaton states)")
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def build(self, node):
        """(start, end) of node's piece."""
        k = node[0]
        s = self.new()
        if k == "set":
            e = self.new()
            for lo, hi in node[1]:
                for seq in utf8_seqs(lo, hi):
                    cur = s
                    for i, (a, b) in enumerate(seq):
                        nxt = e if i == len(seq) - 1 else self.new()
                        self.edges[cur].append((a, b, nxt))
                        cur = nxt
            return s, e
        if k == "cat":
            cur = s
            for x in node[1]:
                a, b = self.build(x)
                self.eps[cur].append(a)
                cur = b
            return s, cur
        if k == "alt":
            e = self.new()
            for x in node[1]:
                a, b = self.build(x)
                self.eps[s].append(a)
                self.eps[b].append(e)
            return s, e
        _, x, lo, hi = node
        cur = s
        for _ in range(lo):
            a, b = self.build(x)
            self.eps[cur].append(a)
            cur = b
        e = self.new()
        self.eps[cur].append(e)
        if hi is None:  # a loop
            a, b = self.build(x)
            self.eps[cur].append(a)
            self.eps[b].append(cur)
        else:  # (x (x (...)?)?)?
            for _ in range(hi - lo):
                a, b = self.build(x)
                self.eps[cur].append(a)
                self.eps[b].append(e)
                cur = b
        return s, e


class Regex(Automaton):
    """A regular expression as a byte automaton: a state is the frozenset of the NFA states the bytes so far reach (those with
    a byte to take, and the accepting one)."""

    def __init__(self, pattern):
        self.pattern = pattern
        nfa = NFA()
        s, self.accept = nfa.build(parse(pattern))
        self.edges = nfa.edges
        self._eps = nfa.eps
        self._clo = {}
        super().__init__(self.closure([s]))

    def closure(self, states):
        out = set()
        for s in states:
            c = self._clo.get(s)
            if c is None:
                seen, todo = {s}, [s]
                while todo:
                    for t in self._eps[todo.pop()]:
                        if t not in seen:
                            seen.add(t)
                            todo.append(t)
                c = self._clo[s] = frozenset(t for t in seen if self.edges[t] or t == self.accept)
            out |= c
        return frozenset(out)

    def step(self, state, b):
        nxt = [t for s in state for lo, hi, t in self.edges[s] if lo <= b <= hi]
        return self.closure(nxt) if nxt else DEAD

    def final(self, state):
        return self.accept in state


_cache, _lock = OrderedDict(), threading.Lock()


def compile_regex(pattern, keep=32):
    """The Regex of pattern (RegexError: 400), kept across requests (the last `keep` patterns: their steps and masks too)."""
    with _lock:
        r = _cache.get(pattern)
        if r is not None:
            _cache.move_to_end(pattern)
            return r
    r = Regex(pattern)
    with _lock:
        _cache[pattern] = r
        if len(_cache) > keep:
            _cache.popitem(last=False)
    return r
