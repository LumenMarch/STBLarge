"""Regex and grammar constraints (regex_constraint.py, grammar_constraint.py, token_mask.py) and serve.py's structured-output
fields, against references written apart from them: Python's re for regexes, a least-fixpoint recognizer over the parsed rules
for grammars (recognize below), each token tried alone for masks, the stand-in model's own logits for the tokens picked.
The serve part runs on test_serve.py's stand-in library (no GPU, no weights).

usage: test_constraints.py [CHECKPOINT_DIR] [--tokenizer TOKENIZER_JSON] [--only GROUPS]
  CHECKPOINT_DIR  as test_serve.py's (config.json, chat_template.jinja)
  --tokenizer     a tokenizer.json of the model's family: masks over its whole vocabulary, characters split across tokens,
                  and the milliseconds a mask takes
Each check prints PASS / FAIL; a counter-example (a broken variant) must make its check fail ("caught"). Exit status 0 only
when every check passes and every counter-example is caught.
"""

import argparse
import contextlib
import itertools
import json
import os
import random
import re
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grammar_constraint as gc  # noqa: E402
import regex_constraint as rc  # noqa: E402
import token_mask as tm  # noqa: E402

RESULTS = {"fail": 0, "uncaught": 0}


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {detail}", flush=True)
    RESULTS["uncaught"] += not ok


# ---- references
# (ours, Python's re for the same language (re.DOTALL | re.ASCII: xgrammar's dot, ASCII \d \w; the alphabets keep \s ASCII), alphabet)
RE_CASES = [
    (r"\d{3}-\d{4}", None, "0123-a"),
    (r"(ab|a)*c?", None, "abc"),
    (r"[a-c]+x|y{2,3}", None, "abxy"),
    (r"^(?:a|bc)+$", None, "abc"),
    (r"[^ab]?b{0,2}", None, "abc-"),
    (r"a*?b", None, "ab"),
    (r"(?P<n>a)(?<m>b)?", r"(?P<n>a)(?P<m>b)?", "ab"),
    (r"[\w-]+@[a-z]+\.com", None, "a1_-@.com"),
    (r"\x41\u0042\u{43}D", "ABCD", "ABCD"),
    (r"[é中]+a|\.", None, "é中a."),
    (r"\s*\.?[\S]", None, " \t.a"),
    (r"(a|b)*a(a|b){2}", None, "ab"),
    (r".{2}\n?", None, "a\né"),
    (r"[\u4e00-\u9fff]+。?", "[\u4e00-\u9fff]+。?", "中文。a"),
    (r"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?", None, "0-1.e+5"),
    (r"[^\"\\]{0,3}\"", None, "a\"\\é"),
]
RE_BAD = [("(?=a)", "lookahead"), ("(?!a)", "lookahead"), ("(?<=a)b", "lookbehind"), ("(?<!a)b", "lookbehind"),
          ("(a)\\1", "backreference"), ("(?P<n>a)(?P=n)", "backreference"), ("\\k<n>", "backreference"), ("\\bx", "word boundar"),
          ("(?i)a", "flags"), ("a++", "possessive"), ("a**", "two repetition"), ("a{,3}", "lower bound"), ("[]", "unclosed"),
          ("[^\\x00-\\u{10FFFF}]", "empty"), ("\\p{L}", "property"), ("a\x00", "NUL"), ("a^b", "'^'"), ("$a", "'$'"),
          ("[[:alpha:]]", "POSIX"), ("a{3000}", "above"), ("(a", "not closed"), ("a)", "unmatched"), ("\\q", "unknown escape"),
          ("\\Ax", "anchor"), ("*a", "nothing to repeat"), ("x{2,1}", "below"), ("\\uD800", "scalar"), (5, "string")]

ARITH = """# arithmetic, left-recursive as written in textbooks
root ::= expr
expr ::= expr "+" term | term
term ::= [0-9]+ | "(" expr ")"
"""
SQL = """
    root ::= select_statement

    select_statement ::= "SELECT " column " from " table " where " condition

    column ::= "col_1 " | "col_2 "

    table ::= "table_1 " | "table_2 "

    condition ::= column "= " number

    number ::= "1 " | "2 "
"""
JSON_GBNF = r"""
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
ws ::= | " " | "\n" [ \t]{0,20}
"""
LIST_GBNF = 'root ::= item ("," " "? item){0,4}\nitem ::= [a-z]+ | "\\"" [^"\\n]* "\\""'
G_CASES = [
    ('root ::= "a" root "b" | ""', "ab"),
    (ARITH, "01+()"),
    ('root ::= ("x" | "yz")* "!"?', "xyz!"),
    ('root ::= item{2,3}\nitem ::= [a-b] | "é"', "abé"),
    ('root ::= [^ab]{1,2} | "a"? "b"*', "abc"),
    ('root ::= x\nx ::= y | "q"\ny ::= ("p" x)?', "pq"),
    ('# comment\nroot   ::=   "[" ( value ("," value)* )? "]"\nvalue ::= [0-9] | root  # nested', "[],0"),
    ('root ::= ("a"? "b"?)* "c"', "abc"),
    ('root ::= rule_1.x\nrule_1.x ::= "\\x41" [\\u00e9-\\u00ea] . "\\t"?', "Aéêz\t"),
    ('root ::= [^]{0,2} "."', "a.\n中"),
]
G_SAMPLES = [  # (grammar, texts it must take)
    (SQL, ["SELECT col_1  from table_2  where col_2 = 1 "]),
    (JSON_GBNF, ['{"a": [1, 2.5e3, {"b": null}], "c": "x\\"y \\u00e9 中文"}', "{}", '{"k":true}']),
    (LIST_GBNF, ["abc, def,\"x y\"", "a"]),
    (ARITH, ["1+(2+3)+45", "(((7)))"]),
]
G_BAD = [('root ::= <think> "x"', "token references"), ('root ::= <[12]>', "token references"), ('root ::= !<[1]> "x"', "token references"),
         ('root ::= Regex("a")', "macros"), ('root[max_tokens=3] ::= "a"', "rule options"), ('root ::= (= "a") "a"', "lookahead"),
         ('root: "a"\n%import common.WS', "Lark"), ('root ::= [\\d]', "\\d"), ('root ::= a\na ::= b "x"\nb ::= a "y" | "z"', "left recursion"),
         ('root ::= "a"\nroot ::= "b"', "twice"), ('root ::= undefined', "undefined"), ('x ::= "a"', "no root"),
         ('root ::= "a" root', "no finite"), ('root ::= "a"++', "two repetition"), ('root ::= "a"{3000}', "above"),
         ('root ::= "\\q"', "unknown escape"), ('root ::= []', "empty"), ('root ::= "a\nb"', "raw newline"), ('root ::= ("a"', "not closed"),
         ('root ::= "a"{,2}', "lower bound"), ('root ::= "\\x4"', "hex digits"), ("", "non-empty"), ('root ::= x\nx ::= "a"? x "b" | "c"', "left recursion")]


def py_re(ours, py):
    return re.compile(py if py is not None else ours, re.DOTALL | re.ASCII)


def recognize(src, s):
    """Whether the parsed rules src (Parser(text).parse()) derive the string s from root: the least fixpoint of the end positions
    of each (rule, start) over code points (left recursion included). Written apart from Lower / CFG."""
    table = {}

    def m(node, i):
        k = node[0]
        if k in ("alt", "grp"):
            if k == "grp":
                return m(node[1], i)
            out = set()
            for x in node[1]:
                out |= m(x, i)
            return out
        if k == "cat":
            pos = {i}
            for x in node[1]:
                pos = set().union(*[m(x, p) for p in pos]) if pos else set()
            return pos
        if k == "lit":
            t = node[1].decode()
            return {i + len(t)} if s.startswith(t, i) else set()
        if k == "set":
            return {i + 1} if i < len(s) and any(a <= ord(s[i]) <= b for a, b in node[1]) else set()
        if k == "ref":
            return table.get((node[1], i), set())
        _, x, lo, hi = node

        def step(ps):
            return set().union(*[m(x, p) for p in ps]) if ps else set()
        cur = {i}
        for _ in range(lo):
            cur = step(cur)
        out = set(cur)
        if hi is None:
            front = set(cur)
            while front:
                front = step(front) - out
                out |= front
        else:
            for _ in range(hi - lo):
                cur = step(cur)
                out |= cur
        return out
    changed = True
    while changed:
        changed = False
        for name, body in src.items():
            for i in range(len(s) + 1):
                v = m(body, i)
                if v != table.get((name, i), set()):
                    table[(name, i)] = v
                    changed = True
    return len(s) in table.get(("root", 0), set())


def strings(alpha, budget=25000):
    """Every string over alpha, shortest first, about budget of them."""
    L = 0
    while sum(len(alpha) ** k for k in range(L + 2)) <= budget:
        L += 1
    for k in range(L + 1):
        for t in itertools.product(alpha, repeat=k):
            yield "".join(t)


def completion(a, st, limit=64):
    """The shortest bytes that take a from state st to a complete text (BFS over bytes), None when there is none within limit."""
    seen, q = {st}, deque([(st, b"")])
    while q:
        s, path = q.popleft()
        if a.done(s):
            return path
        if len(path) >= limit:
            continue
        for b in range(256):
            t = a.next(s, b)
            if t and t not in seen:
                seen.add(t)
                q.append((t, path + bytes([b])))
    return None


def walk(a, rng, max_bytes=40, stop=0.25):
    """A random text of a: random allowed bytes, ending at random once complete (and when nothing else is allowed)."""
    st, out = a.start, b""
    for _ in range(max_bytes):
        if a.done(st) and rng.random() < stop:
            return out
        nxt = [b for b in range(256) if a.next(st, b)]
        if not nxt:
            break
        b = rng.choice(nxt)
        st, out = a.next(st, b), out + bytes([b])
    tail = completion(a, st)
    return None if tail is None else out + tail


def lang_check(a, accepts, alpha):
    """(strings tried, mismatches against accepts, live prefixes without a completion that accepts takes)."""
    n, wrong, dead = 0, [], []
    live = []
    for s in strings(alpha):
        st = a.advance(a.start, s.encode())
        ours, ref = a.done(st), accepts(s)
        n += 1
        if ours != ref:
            wrong.append(s)
        elif st:
            live.append((s, st))
    for s, st in random.Random(5).sample(live, min(300, len(live))):
        tail = completion(a, st)
        try:
            ok = tail is not None and accepts(s + tail.decode())
        except UnicodeDecodeError:
            ok = False
        if not ok:
            dead.append(s)
    return n, wrong, dead


# ---- regex
def check_regex(args):
    total, bad = 0, []
    for ours, py, alpha in RE_CASES:
        a, ref = rc.Regex(ours), py_re(ours, py)
        n, wrong, dead = lang_check(a, lambda s: ref.fullmatch(s) is not None, alpha)
        total += n
        if wrong or dead:
            bad.append((ours, wrong[:3], dead[:3]))
    say("regex.same_language_as_re", not bad, f"{len(RE_CASES)} patterns, {total} strings each compared with re.fullmatch, live "
        f"prefixes completed and checked; differing {bad[:2]}")
    rng, nw, badw = random.Random(11), 0, []
    for ours, py, _ in RE_CASES:
        a, ref = rc.Regex(ours), py_re(ours, py)
        for _ in range(200):
            out = walk(a, rng)
            nw += 1
            try:
                ok = out is not None and ref.fullmatch(out.decode()) is not None
            except UnicodeDecodeError:
                ok = False
            if not ok:
                badw.append((ours, out))
    say("regex.random_walks_match", not badw, f"{nw} random texts of the automata, each valid UTF-8 and a whole match: bad {badw[:3]}")
    wrong = []
    for p, word in RE_BAD:
        try:
            rc.Regex(p)
            wrong.append((p, "taken"))
        except rc.RegexError as e:
            if word not in str(e):
                wrong.append((p, str(e)))
    say("regex.refused", not wrong, f"{len(RE_BAD)} patterns refused, each naming its construct: wrong {wrong}")
    # \s is ECMAScript's whitespace (xgrammar's); \d \w ASCII
    a = rc.Regex(r"\s")
    sp = [c for c in map(chr, range(0x3001)) if a.done(a.advance(a.start, c.encode()))]
    say("regex.classes", "".join(sp) == "\t\n\x0b\x0c\r \xa0\u1680" + "".join(map(chr, range(0x2000, 0x200B))) + "\u2028\u2029\u202f\u205f\u3000"
        and not rc.Regex(r"\d").done(rc.Regex(r"\d").advance(rc.Regex(r"\d").start, "٣".encode())), f"\\s takes {len(sp)} characters below U+3001")
    # every code point's UTF-8 through a class, and a code point outside it refused at its first byte
    cls = rc.Regex(r"[\u0080-\u07ff\u4e00-\u9fff\u{10000}-\u{10ffff}]")
    probe = [0x80, 0x7FF, 0x4E00, 0x9FFF, 0x10000, 0x10FFFF, 0x1F600]
    okc = all(cls.done(cls.advance(cls.start, chr(c).encode())) for c in probe)
    okn = not cls.advance(cls.start, "a".encode()) and not cls.advance(cls.start, b"\xe0") and not cls.advance(cls.start, b"\xc0")
    say("regex.utf8_bytes", okc and okn, f"{len(probe)} code points at the class edges taken; 'a', E0 (lead of U+0800..U+0FFF), C0 refused at the first byte")
    # counter-example: the multi-byte split broken (any continuation byte after a lead): random texts stop being UTF-8 / matches
    keep = rc.utf8_seqs
    rc.utf8_seqs = lambda lo, hi: [[(a, b) if i == 0 else (0x80, 0xBF) for i, (a, b) in enumerate(s)] for s in keep(lo, hi)]
    try:
        a, ref, rng2, broke = rc.Regex(r"[\u4e00-\u9fff]+"), re.compile("[\u4e00-\u9fff]+"), random.Random(3), 0
        for _ in range(100):
            out = walk(a, rng2)
            try:
                broke += out is None or ref.fullmatch(out.decode()) is None
            except UnicodeDecodeError:
                broke += 1
        caught("regex.utf8_split_broken", broke > 0, f"{broke} of 100 random texts not CJK-only (continuation bytes 80..BF after any lead)")
    finally:
        rc.utf8_seqs = keep


# ---- grammar
def check_grammar(args):
    total, bad = 0, []
    for text, alpha in G_CASES:
        a, src = gc.CFG(text), gc.Parser(text).parse()
        n, wrong, dead = lang_check(a, lambda s: recognize(src, s), alpha)
        total += n
        if wrong or dead:
            bad.append((text[:30], wrong[:3], dead[:3]))
    say("grammar.same_language_as_recognizer", not bad, f"{len(G_CASES)} grammars, {total} strings compared with the fixpoint "
        f"recognizer, live prefixes completed and checked; differing {bad[:2]}")
    rng, nw, badw = random.Random(13), 0, []
    for text, _ in G_CASES + [(g, None) for g, _ in G_SAMPLES]:
        a, src = gc.CFG(text), gc.Parser(text).parse()
        for _ in range(60):
            out = walk(a, rng, 60)
            nw += 1
            try:
                ok = out is not None and recognize(src, out.decode())
            except UnicodeDecodeError:
                ok = False
            if not ok:
                badw.append((text[:20], out))
    say("grammar.random_walks_match", not badw, f"{nw} random texts of the automata, each derived by the recognizer: bad {badw[:3]}")
    wrong = []
    for text, samples in G_SAMPLES:
        a, src = gc.CFG(text), gc.Parser(text).parse()
        for s in samples:
            if not a.done(a.advance(a.start, s.encode())) or not recognize(src, s):
                wrong.append(s)
    say("grammar.samples", not wrong, f"{sum(len(s) for _, s in G_SAMPLES)} texts of vLLM's SQL example, a JSON GBNF, a list, "
        f"arithmetic: not taken {wrong}")
    wrong = []
    for text, word in G_BAD:
        try:
            gc.CFG(text)
            wrong.append((text, "taken"))
        except gc.GrammarError as e:
            if word not in str(e):
                wrong.append((text, str(e)))
    say("grammar.refused", not wrong, f"{len(G_BAD)} grammars refused, each naming its construct: wrong {wrong}")
    # nesting deeper than MAX_DEPTH: deeper "(" not allowed, the rest still is; a full close completes it
    a = gc.CFG('root ::= "(" root ")" | "x"')
    st, depth, t0 = a.start, 0, time.perf_counter()
    while a.next(st, ord("(")):
        st, depth = a.next(st, ord("(")), depth + 1
    t1 = time.perf_counter()
    end = a.advance(st, b"x" + b")" * depth)
    say("grammar.depth_limit", depth == gc.MAX_DEPTH - 1 and a.done(end) and a.dropped > 0,
        f"'(' allowed {depth} deep (MAX_DEPTH {gc.MAX_DEPTH}), then 'x' and the closes complete it; {(t1 - t0) / depth * 1e3:.3f} ms a byte on the way")


# ---- masks: token_mask against each token tried alone
def fake_tok():
    import test_serve
    return test_serve.FakeTok(), test_serve.VOCAB, test_serve.FakeTok.eos_ids


def per_token(a, st, tb, n, eos):
    return np.array([(t in eos and a.done(st)) or (t not in eos and bool(tb[t]) and bool(a.advance(st, tb[t]))) for t in range(n)])


def walk_states(a, tb, rng, steps=12, eos=()):
    """States along a random token-level walk (tokens drawn among those allowed alone)."""
    out, st = [a.start], a.start
    ids = [t for t in range(len(tb)) if tb[t]]
    for _ in range(steps):
        ok = [t for t in rng.sample(ids, min(len(ids), 4000)) if a.advance(st, tb[t])]
        if not ok:
            break
        st = a.advance(st, tb[rng.choice(ok)])
        out.append(st)
    return out


def check_mask(args):
    import json_constraint as jc
    tok, n, eos = fake_tok()
    tb = [jc.token_bytes(tok, t) for t in range(n)]
    autos = [rc.Regex(p) for p, _, _ in RE_CASES] + [gc.CFG(t) for t, _ in G_CASES] + [gc.CFG(g) for g, _ in G_SAMPLES]
    rng, cnt, bad = random.Random(17), 0, []
    for a in autos:
        for st in walk_states(a, tb, rng):
            m = a.token_mask(st, tok, n, eos)
            cnt += 1
            if not np.array_equal(m, per_token(a, st, tb, n, eos)):
                bad.append(getattr(a, "pattern", "cfg"))
    say("mask.equals_each_token", not bad, f"{cnt} states of {len(autos)} automata, {n} stand-in tokens each: differing {bad[:3]}")


def check_real(args):
    if not args.tokenizer:
        print("SKIP real: no --tokenizer")
        return
    import json_constraint as jc
    from tokenizers import Tokenizer

    class RealTok:
        def __init__(self, path):
            self.t = Tokenizer.from_file(path)

        def decode(self, ids):
            return self.t.decode(ids, skip_special_tokens=False)
    tok = RealTok(args.tokenizer)
    n = tok.t.get_vocab_size(with_added_tokens=True)
    n = max(n, 248320)
    eos = {tok.t.token_to_id("<|im_end|>"), tok.t.token_to_id("<|endoftext|>")}
    t0 = time.perf_counter()
    voc = tm.vocab_of(tok, n)
    tv = time.perf_counter() - t0
    tb = [jc.token_bytes(tok, t) for t in range(n)]
    enc = lambda s: tok.t.encode(s, add_special_tokens=False).ids  # noqa: E731
    say("real.vocab", len(voc.ids) > 240000, f"{len(voc.ids)} of {n} ids have bytes, longest {int(voc.lens.max())} bytes, "
        f"{int(voc.lens.sum())} bytes in all; laid out in {tv:.2f} s (once per tokenizer)")
    cases = [("regex", r"\d{3}-\d{4}", "555-0199"), ("regex", r"[a-z ]+", "hello there world"), ("regex", r".*", "any text, 中文 too"),
             ("regex", r"(yes|no|maybe)", "maybe"), ("regex", r"[\u4e00-\u9fff]+。", "中文测试一下。"),
             ("regex", r"\w+@\w+\.com\n", "alan@example.com\n"), ("regex", r"[^\"]{0,40}", "no quotes in here"),
             ("grammar", JSON_GBNF, '{"name": "中文 \\"q\\"", "n": [1, 2.5], "ok": true}'), ("grammar", SQL, "SELECT col_1  from table_1  where col_1 = 2 "),
             ("grammar", ARITH, "12+(3+45)")]
    rows, bad = [], []
    for kind, spec, sample in cases:
        a = rc.Regex(spec) if kind == "regex" else gc.CFG(spec)
        sts, st, steps = [a.start], a.start, []
        for t in enc(sample):
            s0 = time.perf_counter()
            st = a.advance(st, tb[t])
            steps.append(time.perf_counter() - s0)
            sts.append(st)
        done = a.done(st)
        first, cached = [], []
        for s in sts[:-1][:8]:
            s0 = time.perf_counter()
            m = a.token_mask(s, tok, n, eos)
            first.append(time.perf_counter() - s0)
            s0 = time.perf_counter()
            a.token_mask(s, tok, n, eos)
            cached.append(time.perf_counter() - s0)
            if not np.array_equal(m, per_token(a, s, tb, n, eos)):
                bad.append((spec[:20], "mask"))
        if not done:
            bad.append((spec[:20], "sample not complete"))
        rows.append(f"{kind} {spec[:24]!r}: {len(sts) - 1} tokens; mask first {np.median(first) * 1e3:.1f} ms (max {max(first) * 1e3:.1f}), "
                    f"cached {np.median(cached) * 1e3:.3f} ms; a step {np.median(steps) * 1e3:.3f} ms")
    say("real.mask_equals_each_token", not bad, f"{len(cases)} constraints, {n} tokens a state: bad {bad}")
    for r in rows:
        print("  " + r)
    # random token-level texts: valid UTF-8 (characters split across tokens join up) and whole matches
    rng, badw, nw, split = random.Random(23), [], 0, 0
    part = np.array([bool(tb[t]) and not _utf8_whole(tb[t]) for t in range(n)])  # tokens holding part of a character
    for spec, ref in ((r"[\u4e00-\u9fff]+。", re.compile("[\u4e00-\u9fff]+。")), (r"[a-zé]{2,9}( [0-9]{1,3})?", None)):
        a = rc.Regex(spec)
        ref = ref or re.compile(spec)
        for _ in range(40):
            st, ids, ended = a.start, [], False
            for _ in range(40):
                m = a.token_mask(st, tok, n, eos)
                if m[min(eos)] and rng.random() < 0.3:
                    ended = True
                    break
                cand = np.flatnonzero(m)
                cp = cand[part[cand]]
                if cp.size and rng.random() < 0.5:  # half the time a token that splits a character, when one is allowed
                    cand = cp
                t = int(cand[rng.randrange(len(cand))])
                if t in eos:
                    ended = True
                    break
                ids.append(t)
                st = a.advance(st, tb[t])
            if not ended:
                continue
            data = b"".join(tb[t] for t in ids)
            split += any(not _utf8_whole(tb[t]) for t in ids)
            nw += 1
            try:
                ok = a.done(st) and ref.fullmatch(data.decode()) is not None
            except UnicodeDecodeError:
                ok = False
            if not ok:
                badw.append((spec, data[:30]))
    say("real.token_walks", not badw and nw > 20, f"{nw} texts of random allowed tokens, ended by an end token: {split} used tokens "
        f"that split a character; not valid UTF-8 or not a whole match {badw[:3]}")
    # the worst cases: a regex whose DFA keeps meeting new states, a long one, deep nesting
    worst, r2 = [], random.Random(31)
    ab = "".join(r2.choice("ab") for _ in range(120)) + "a" * 13
    for name, a, text in (("dfa_blowup (a|b)*a(a|b){12}, random a/b", rc.Regex("(a|b)*a(a|b){12}"), ab),
                          ("long [a-z]{1,2000}", rc.Regex("[a-z]{1,2000}"), "abcdefghij" * 30),
                          ("choice of 500 words", rc.Regex("|".join(f"word{i}x" for i in range(500))), "word123x"),
                          ("json nested 200 deep", gc.CFG(JSON_GBNF), '{"a": ' * 200 + "1" + "}" * 200)):
        st, ms = a.start, []
        for t in enc(text):
            s0 = time.perf_counter()
            a.token_mask(st, tok, n, eos)
            ms.append((time.perf_counter() - s0) * 1e3)
            st = a.advance(st, tb[t])
        worst.append(f"{name}: {len(ms)} steps, a mask median {np.median(ms):.1f} ms, max {max(ms):.1f} ms, complete {a.done(st)}")
    a, st, k = gc.CFG(JSON_GBNF), None, 0
    st = a.start
    while a.advance(st, b'{"a": '):
        st, k = a.advance(st, b'{"a": '), k + 1
    worst.append(f"JSON GBNF nests {k} objects deep at most (MAX_DEPTH {gc.MAX_DEPTH} frames); deeper '{{' is not allowed")
    say("real.worst_cases", True, "measured, see below")
    for w in worst:
        print("  " + w)


def _utf8_whole(b):
    try:
        b.decode()
        return True
    except UnicodeDecodeError:
        return False


# ---- Choice.pick: the mask path picks what trying each token in order picks
def check_pick(args):
    import serve
    import test_serve as ts
    tok, n, eos = fake_tok()

    class Plain:  # the same automaton without token_mask: Choice.pick tries the tokens one by one (the JSON path)
        def __init__(self, a):
            self.a, self.start = a, a.start

        def advance(self, st, data):
            return self.a.advance(st, data)

        def done(self, st):
            return self.a.done(st)
    import json_constraint as jc
    tb = [jc.token_bytes(tok, t) for t in range(n)]
    rng, nrng = random.Random(29), np.random.default_rng(29)
    same, total = 0, 0
    for a in [rc.Regex(p) for p, _, _ in RE_CASES[:8]] + [gc.CFG(t) for t, _ in G_CASES[:5]] + [gc.CFG(JSON_GBNF)]:
        for st in walk_states(a, tb, rng, 6):
            for smp in (None, serve.Sampler(0.8, None, 1.0, seed=3), serve.Sampler(1.0, 20, 0.9, seed=4), serve.Sampler(0.7, 5, 1.0, seed=5)):
                z = nrng.normal(0, 3, n).astype(np.float32)
                z[nrng.integers(0, n, 3)] += 30
                g = int(np.argmax(z))
                c1 = serve.Choice(smp, None, serve.Constraint(a, tok, eos))
                c2 = serve.Choice(smp, None, serve.Constraint(Plain(a), tok, eos))
                total += 1
                same += c1.pick(z, 7, g, st) == c2.pick(z, 7, g, st)
    say("pick.mask_same_as_one_by_one", same == total, f"{same} of {total} picks equal (greedy, temperature, top_k / top_p; random logits)")
    del ts


# ---- serve: the fields, the outputs, greedy among the allowed
def check_serve(args):
    import serve
    import test_serve as ts
    tok = ts.FakeTok()
    eng = ts.make_engine(args.ckpt)
    eng.fake.leaf_every = 2
    m = [{"role": "user", "content": "constrain"}]
    reqs = [  # (name, the request's fields, a script that leaves the constraint, how the reply is judged)
        ("guided_regex", {"guided_regex": r"\d{3}-\d{4}"}, "call me at 5", lambda s: re.fullmatch(r"\d{3}-\d{4}", s, re.A)),
        ("structured_outputs.regex", {"structured_outputs": {"regex": r"(yes|no), [a-z ]{3,20}\."}}, "maybe so",
         lambda s: re.fullmatch(r"(yes|no), [a-z ]{3,20}\.", s)),
        ("guided_grammar", {"guided_grammar": ARITH}, "two plus two", lambda s: recognize(gc.Parser(ARITH).parse(), s)),
        ("structured_outputs.grammar", {"structured_outputs": {"grammar": SQL}}, "select everything", lambda s: recognize(gc.Parser(SQL).parse(), s)),
        ("grammar (llama.cpp)", {"grammar": LIST_GBNF}, "A; B", lambda s: recognize(gc.Parser(LIST_GBNF).parse(), s)),
        ("guided_json", {"guided_json": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}, '{"a": "x"}',
         lambda s: isinstance(json.loads(s).get("a"), int)),
        ("structured_outputs.json (text)", {"structured_outputs": {"json": json.dumps({"type": "array", "items": {"type": "boolean"}, "maxItems": 3})}},
         "[1, 2]", lambda s: all(isinstance(x, bool) for x in json.loads(s)) and len(json.loads(s)) <= 3),
        ("json_schema (llama.cpp)", {"json_schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}, "nothing",
         lambda s: isinstance(json.loads(s)["q"], str)),
        ("json_schema {} (llama.cpp: any object)", {"json_schema": {}}, "[]", lambda s: isinstance(json.loads(s), dict)),
        ("structured_outputs.json_object", {"structured_outputs": {"json_object": True}}, "plain words", lambda s: isinstance(json.loads(s), dict)),
        ("guided_choice", {"guided_choice": ["red", "green"]}, "blue", lambda s: s in ("red", "green")),
    ]
    res = []
    for name, fields, text, judge in reqs:
        ts.script(eng, text)
        o, st = ts.chat(eng, {"messages": m, "max_tokens": 3000, **fields})
        s = tok.decode(o[:-1] if o[-1] in tok.eos_ids else o)  # the text as generated (the parsed content is stripped)
        r = ts.run(lambda: judge(s))
        res.append((name, bool(r) and not isinstance(r, str) and o[-1] in tok.eos_ids, s[:40]))
    say("serve.fields_conform", all(r[1] for r in res), "; ".join(f"{r[0]} {'ok' if r[1] else 'BAD'} {r[2]!r}" for r in res))
    # text that keeps to the constraint comes out as it is
    same = []
    for fields, text in (({"guided_regex": r"\d{3}-\d{4}"}, "555-0199"), ({"guided_grammar": ARITH}, "1+(2+3)"),
                         ({"grammar": JSON_GBNF}, '{"a": [true, 1.5], "b": "x"}')):
        ts.script(eng, text)
        o, _ = ts.chat(eng, {"messages": m, "max_tokens": 400, **fields})
        same.append(eng.parse(o, "chat")["content"] == text)
    say("serve.keeps_conforming_as_is", all(same), f"{same}")
    # greedy among the allowed, step by step: each token is the highest logit among the tokens allowed alone after the ones before
    wrong, checked = [], 0
    for name, fields, text, _ in reqs[:5]:
        ts.script(eng, text)
        o, _ = ts.chat(eng, {"messages": m, "max_tokens": 400, **fields})
        w, c = greedy_replay(eng, o, fields)
        wrong += [(name, x) for x in w]
        checked += c
    say("serve.greedy_among_allowed", not wrong and checked > 50, f"{checked} positions: the token = argmax of the model's logits over "
        f"the tokens allowed alone; differing {wrong[:3]}")
    # drafts do not change it; sampling conforms for every seed; thinking: the constraint starts after the reasoning
    n0 = ts.make_engine(args.ckpt)
    n0.fake.max_drafts, n0.fake.leaf_every = 0, 0
    pair = []
    for more in ({}, {"temperature": 0.9, "seed": 11}):
        for fields, text in (({"guided_regex": r"[a-c]{5,30}"}, "abd" * 6), ({"guided_grammar": JSON_GBNF}, '{"k": [1, 2], "z": no}')):
            ts.script(eng, text)
            ts.script(n0, text)
            req = {"messages": m, "max_tokens": 300, **fields, **more}
            pair.append(ts.chat(eng, req)[0] == ts.chat(n0, req)[0])
    say("serve.drafts_do_not_change_it", all(pair), f"greedy, sampled x regex, grammar: {pair}")
    ok = []
    for s in range(4):
        ts.script(eng, None)
        o, _ = ts.chat(eng, {"messages": m, "max_tokens": 300, "temperature": 1.0, "seed": s, "guided_grammar": LIST_GBNF})
        c = eng.parse(o, "chat")["content"]
        ok.append(o[-1] in tok.eos_ids and recognize(gc.Parser(LIST_GBNF).parse(), c))
    say("serve.sampled", all(ok), f"4 seeds, grammar: {ok}")
    ts.script(eng, "free words, not digits\n</think>\n\nphone: 555 0199")
    o, _ = ts.chat(eng, {"messages": m, "max_tokens": 400, "guided_regex": r"\d{3}-\d{4}", "chat_template_kwargs": {"enable_thinking": True}})
    msg = eng.parse(o, "thinking")
    say("serve.thinking", (msg.get("reasoning_content") or "").startswith("free words") and re.fullmatch(r"\d{3}-\d{4}", msg.get("content") or ""),
        f"reasoning {(msg.get('reasoning_content') or '')[:20]!r}, content {msg.get('content')!r}")
    # HTTP: 400 with the construct named; a stream conforms
    h = ts.Http(eng)
    try:
        bad = [h.post("/v1/chat/completions", {"messages": m, **q}) for q in (
            {"guided_regex": "(?<=a)b"}, {"structured_outputs": {"grammar": 'root ::= Regex("x")'}}, {"grammar": "root: x"},
            {"guided_regex": "a", "guided_grammar": 'root ::= "a"'}, {"structured_outputs": {"regex": "a"}, "response_format": {"type": "json_object"}},
            {"structured_outputs": {"structural_tag": "{}"}}, {"guided_json": "not json"}, {"structured_outputs": {"json_object": 1}})]
        words = ["lookbehind", "macros", "Lark", "one kind", "response_format", "structural_tag", "schema", "true or false"]
        okb = all(c == 400 and w in (r.get("error") or {}).get("message", "") for (c, r), w in zip(bad, words))
        say("serve.refused_400", okb, "; ".join(f"{c} {(r.get('error') or {}).get('message', '')[:50]!r}" for c, r in bad))
        ts.script(eng, "x1y2")
        _, objs, _ = h.stream({"messages": m, "max_tokens": 200, "guided_regex": r"[a-z]{2}\d{2}"})
        sc = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if isinstance(o, dict) and o.get("choices"))
        say("serve.stream", re.fullmatch(r"[a-z]{2}\d{2}", sc) is not None, f"{sc!r}")
    finally:
        h.close()
        ts.script(eng, None)

    # counter-examples on the mask: one token too many, one too few, the end too early; the constraint not applied
    keep = tm.Automaton.token_mask
    z_id = ts.BASE + ord("Z")

    def one_more(self, state, tok_, n, eos=()):
        r = keep(self, state, tok_, n, eos)
        r[z_id] = True
        return r

    def one_less(self, state, tok_, n, eos=()):
        r = keep(self, state, tok_, n, eos)
        on = np.flatnonzero(r)
        if on.size:
            r[on[0]] = False
        return r

    def end_early(self, state, tok_, n, eos=()):
        r = keep(self, state, tok_, n, eos)
        r[list(eos)] = True
        return r
    trials = {"mask_one_more": (one_more, {"guided_regex": r"\d{3}-\d{4}"}, "Z12-3456"),
              "mask_one_less": (one_less, {"guided_regex": r"[a-c]{24}"}, "x" * 24),
              "end_too_early": (end_early, {"guided_regex": r"\d{4}"}, "12")}
    for name, (fn, fields, text) in trials.items():
        tm.Automaton.token_mask = fn
        try:
            ts.script(eng, text)
            o, _ = ts.chat(eng, {"messages": m, "max_tokens": 100, **fields})
            s = eng.parse(o, "chat")["content"]
            pat = fields["guided_regex"]
            w, _ = greedy_replay(eng, o, fields)
            caught(f"serve.{name}", re.fullmatch(pat, s) is None or bool(w), f"{s!r}, positions off the greedy-among-allowed {len(w)}")
        finally:
            tm.Automaton.token_mask = keep
            ts.script(eng, None)
    import grammar_constraint
    keep_of = grammar_constraint.of_request
    grammar_constraint.of_request = lambda req: None
    try:
        ts.script(eng, "call me at 5")
        o, _ = ts.chat(eng, {"messages": m, "max_tokens": 100, "guided_regex": r"\d{3}-\d{4}"})
        caught("serve.not_applied", re.fullmatch(r"\d{3}-\d{4}", eng.parse(o, "chat")["content"]) is None, f"{eng.parse(o, 'chat')['content']!r}")
    finally:
        grammar_constraint.of_request = keep_of
        ts.script(eng, None)
    del serve


def greedy_replay(eng, out, fields):
    """Positions of out (the turn just run on eng) whose token is not the argmax of the stand-in model's logits there over the
    tokens allowed alone (the automaton's advance per token; the end tokens when the text is complete)."""
    import json_constraint as jc
    import test_serve as ts
    a = gc.of_request(fields)
    tok, eos = ts.FakeTok(), ts.FakeTok.eos_ids
    tb = [jc.token_bytes(tok, t) for t in range(ts.VOCAB)]
    full = list(eng.fake.seq) + [out[-1]]
    P, st, wrong = len(full) - len(out), a.start, []
    for i, t in enumerate(out):
        z = eng.model.logits(full[:P + i]).astype(np.float64)
        allowed = per_token(a, st, tb, ts.VOCAB, eos)
        want = int(np.flatnonzero(allowed)[np.argmax(z[allowed])]) if allowed.any() else min(eos)
        if t != want:
            wrong.append((i, t, want))
        if t in eos:
            break
        st = a.advance(st, tb[t])
    return wrong, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_QWEN", os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next"))))
    ap.add_argument("--tokenizer")
    ap.add_argument("--only", help="comma-separated check groups (default: all)")
    a = ap.parse_args()
    os.environ["STBL_OFFICIAL"] = a.ckpt
    groups = {"regex": check_regex, "grammar": check_grammar, "mask": check_mask, "pick": check_pick, "serve": check_serve, "real": check_real}
    with contextlib.redirect_stderr(open(os.devnull, "w")):  # serve's log lines
        for name, fn in groups.items():
            if not a.only or name in a.only.split(","):
                fn(a)
    print(f"test_constraints: {RESULTS['fail']} failed, {RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if RESULTS["fail"] or RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
