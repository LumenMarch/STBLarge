"""Hy4-flash's completions: reasoning, content and the XML-style tool calls its chat template asks for
(<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V
</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>).

An argument value is typed by the tool's JSON schema as vLLM's hy_v4 tool parser does (tool_parsers/hy_v4_tool_parser.py
_parse_value @ 926d5b1): the property's schema (a local $ref resolved; type, a type list, anyOf / oneOf) gives a set of types;
"null" is null where the schema allows null; then boolean (true / false), integer, number (a float when it has ".", "e" or
"E"), JSON for any other type but string, the raw string for string; a value none of these takes is read as JSON, else as a
Python literal, else kept as the string. A parameter the schema does not name, a tool without properties and a call of a
tool not in the list are typed as strings. Without the tools (tools None) a value is taken as JSON when it parses (the
template writes non-string values with tojson) and as the raw string otherwise.
"""

import ast
import copy
import json
from urllib.parse import unquote

ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string", "bool": "boolean",
           "binary": "boolean", "int": "integer", "float": "number", "double": "number", "list": "array", "dict": "object",
           "map": "object"}
TYPE_KEYS = ("type", "anyOf", "oneOf")


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _norm(t):
    if t in ALIASES:
        return ALIASES[t]
    low = t.lower()
    return "integer" if low.startswith(("int", "uint", "long", "short", "unsigned")) else "number" if low.startswith(("num", "float")) \
        else t


def _is_ref(s):
    return isinstance(s, dict) and isinstance(s.get("$ref"), str) and not any(s.get(k) for k in TYPE_KEYS)


def _target(root, ref):
    """The local schema a $ref names: "#", "#/json/pointer" or "#anchor" (no other document)."""
    base, sep, frag = ref.partition("#")
    if not sep or base:
        return None
    if frag == "" or frag.startswith("/"):
        t = root
        for tok in frag[1:].split("/") if frag else []:
            tok = unquote(tok).replace("~1", "/").replace("~0", "~")
            if isinstance(t, dict) and tok in t:
                t = t[tok]
            elif isinstance(t, list) and tok.isdigit() and int(tok) < len(t):
                t = t[int(tok)]
            else:
                return None
        return t if isinstance(t, dict) else None
    stack, seen, anchor = [(root, 0)], set(), unquote(frag)
    while stack:
        node, depth = stack.pop()
        if depth > 8 or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            if node.get("$anchor") == anchor:
                return node
            stack.extend((c, depth + 1) for c in node.values())
        elif isinstance(node, list):
            stack.extend((c, depth + 1) for c in node)
    return None


def _ref_type(s, root, seen=frozenset(), hops=0):
    ref = s.get("$ref")
    if not isinstance(ref, str) or ref in seen or hops >= 3:
        return {}
    t = _target(root, ref)
    if t is None:
        return {}
    ts = {k: copy.deepcopy(t[k]) for k in TYPE_KEYS if t.get(k)}
    if ts:
        return _union_refs(ts, root, seen | {ref}, hops + 1) or ts
    return _ref_type(t, root, seen | {ref}, hops + 1) if _is_ref(t) else {}


def _union_refs(s, root, seen=frozenset(), hops=0):
    out = None
    for k in ("anyOf", "oneOf"):
        b = s.get(k)
        if not isinstance(b, list) or not any(_is_ref(x) for x in b):
            continue
        out = out or copy.deepcopy(s)
        for i, x in enumerate(out[k]):
            r = _ref_type(x, root, seen, hops) if _is_ref(x) else None
            if r:
                out[k][i] = r
    return out


def arg_schema(tools, name, key):
    """vLLM hy_v4's _get_arg_schema: the schema of tool `name`'s parameter `key`, a local $ref resolved ({} for none)."""
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") != name:
            continue
        p = f.get("parameters")
        s = p.get("properties", {}).get(key, {}) if isinstance(p, dict) and isinstance(p.get("properties"), dict) else {}
        if not isinstance(s, dict):
            return {}
        try:
            return (_ref_type(s, p) if _is_ref(s) else _union_refs(s, p)) or s
        except Exception:  # noqa: BLE001  (as vLLM: untyped)
            return {}
    return {}


def _options(s):
    if "type" in s:
        return [{"type": t} for t in s["type"]] if isinstance(s["type"], list) else [s]
    for k in ("anyOf", "oneOf"):
        if k in s:
            return [o for b in s[k] for o in _options(b)]
    return [{"type": "string"}]


def typed(v, schema):
    """vLLM hy_v4's _parse_value: the raw value v by its parameter's schema."""
    kinds = {_norm(o.get("type", "string")) for o in _options(schema)}
    if v == "null" and "null" in kinds:
        return None
    kinds -= {"null"}
    if "boolean" in kinds and v.lower() in ("true", "false"):
        return v.lower() == "true"
    for k, f in (("integer", int), ("number", lambda x: float(x) if "." in x or "e" in x or "E" in x else int(x))):
        if k in kinds:
            try:
                return f(v)
            except (ValueError, TypeError):
                pass
    if kinds - {"string", "boolean", "integer", "number"}:
        try:
            return json.loads(v)
        except ValueError:
            pass
    if "string" in kinds:
        return v
    try:
        return json.loads(v)
    except Exception:  # noqa: BLE001
        pass
    try:
        return ast.literal_eval(v)
    except Exception:  # noqa: BLE001
        return v


def split_calls(C, block, tools=None, partial=False):
    """The calls of the text between <tool_calls> and </tool_calls>: [{"name", "params": [(key, value)], "closed"}]. partial:
    a call's name only once an <arg_key> or its </tool_call> follows it, its arguments only once their </arg_value> is there
    (a growing completion)."""
    calls = []
    for part in block.split(C.TOOLCALL_BEGIN)[1:]:
        closed = C.TOOLCALL_END in part
        part = part.split(C.TOOLCALL_END)[0]
        name, at, rest = part.partition(C.ARGKEY_BEGIN)
        if partial and not at and not closed:
            break
        name, params = name.strip(), []
        for kv in (C.ARGKEY_BEGIN + rest if rest else "").split(C.ARGKEY_BEGIN)[1:]:
            key, _, val = kv.partition(C.ARGKEY_END)
            val, end, _ = val.partition(C.ARGVALUE_BEGIN)[2].partition(C.ARGVALUE_END)
            if partial and not end:
                break
            params.append((key, _value(val) if tools is None else typed(val, arg_schema(tools, name, key))))
        calls.append({"name": name, "params": params, "closed": closed})
    return calls


def parse_calls(C, block, tools=None):
    """The tool calls of the text between <tool_calls> and </tool_calls> (C: chat.py's special strings)."""
    return [{"type": "function", "function": {"name": c["name"], "arguments": dict(c["params"])}} for c in split_calls(C, block, tools)]


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops = [C.TOOLCALLS_BEGIN]  # where streamed text turns into tool calls

    def _split(self, text):
        """(reasoning, text after it) of a completion, without its end token."""
        C = self.C
        if text.endswith(C.END):
            text = text[:-len(C.END)]
        reasoning = ""
        if C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            reasoning = reasoning.removeprefix(C.THINK_BEGIN)
        return reasoning, text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with the
        end-of-turn token when the model ended it); tools: the request's, to type the arguments."""
        C = self.C
        reasoning, text = self._split(text)
        calls = []
        if C.TOOLCALLS_BEGIN in text:
            text, _, block = text.partition(C.TOOLCALLS_BEGIN)
            calls = parse_calls(C, block.partition(C.TOOLCALLS_END)[0], tools)
        return {"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls}

    def stream_calls(self, text, tools=None):
        """The calls of a growing completion so far (split_calls, partial), for streaming them as they complete."""
        _, text = self._split(text)
        C = self.C
        return split_calls(C, text.partition(C.TOOLCALLS_BEGIN)[2].partition(C.TOOLCALLS_END)[0], tools, partial=True) \
            if C.TOOLCALLS_BEGIN in text else []
