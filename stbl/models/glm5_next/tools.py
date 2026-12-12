"""GLM-5.3-Flash's completions: reasoning, content and tool calls in the GLM-4.5 family's form, as vLLM's / SGLang's glm47
parser reads them: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>, one or more after the content;
the turn ends with <|observation|> after tool calls, <|user|> or <|endoftext|> otherwise.

An argument value is typed by the type the tool's JSON schema declares for it, as vLLM's glm47 parser does
(vllm/parser/glm47_moe.py and ParserEngine._fix_arg_types @ 926d5b1: tool_parsers/utils.py extract_types_from_schema and
coerce_to_schema_type): of the types the schema names (type, enum values, anyOf / oneOf / allOf), the first that converts in
the order null, integer, number, boolean, object, array, string; none: JSON when it parses, else the raw string. A parameter
the schema does not name, a tool without properties and a call of a tool not in the list stay strings. Without the tools
(tools None) a value is taken as JSON when it parses (the template writes non-string values with tojson) and as the raw
string otherwise.
"""

import json
import math

ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string", "int": "integer",
           "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer", "uint64": "integer", "long": "integer",
           "short": "integer", "unsigned": "integer", "float": "number", "float32": "number", "float64": "number",
           "double": "number", "bool": "boolean", "dict": "object", "arr": "array", "list": "array", "sequence": "array"}
JSON_TYPES = {type(None): "null", bool: "boolean", int: "integer", float: "number", str: "string", list: "array", dict: "object"}


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def _finite(x):
    try:
        json.dumps(x, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def schema_types(schema):
    """vLLM's extract_types_from_schema: the type names a property's schema allows (["string"] when it names none)."""
    if not isinstance(schema, dict):
        return ["string"]
    types = set()
    t = schema.get("type")
    types.update([t] if isinstance(t, str) else [x for x in t if isinstance(x, str)] if isinstance(t, list) else [])
    if isinstance(schema.get("enum"), list):
        types.update(JSON_TYPES[type(v)] for v in schema["enum"] if type(v) in JSON_TYPES)
    for k in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(k), list):
            for c in schema[k]:
                types.update(schema_types(c))
    return list(types) or ["string"]


def coerce(v, types):
    """vLLM's coerce_to_schema_type: the raw value v as the first of types (normalized) it converts to."""
    have = {ALIASES.get(t.strip().lower(), t.strip().lower()) for t in types}
    for t in ("null", "integer", "number", "boolean", "object", "array", "string"):
        if t not in have:
            continue
        if t == "null" and v.lower() == "null":
            return None
        if t == "string":
            return v
        if t in ("integer", "number"):
            try:
                return int(v)
            except ValueError:
                pass
        if t == "number":
            try:
                f = float(v)
            except ValueError:
                continue
            if math.isfinite(f):
                return f if f != int(f) else int(f)
        if t == "boolean" and v.lower().strip() in ("true", "1", "false", "0"):
            return v.lower().strip() in ("true", "1")
        if t in ("object", "array"):
            try:
                x = json.loads(v)
            except ValueError:
                continue
            if _finite(x):
                return x
    x = _value(v)
    return x if x is v or _finite(x) else v


def _props(tools, name):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            p = (f.get("parameters") or {}).get("properties")
            return p if isinstance(p, dict) else {}
    return {}


def split_calls(C, text, tools=None, partial=False):
    """The calls in text from its first <tool_call>: [{"name", "params": [(key, value)], "closed"}]. partial: a call's name
    only once an <arg_key> or its </tool_call> follows it, its arguments only once their </arg_value> is there (a growing
    completion)."""
    calls = []
    for part in text.split(C.TOOLCALL_BEGIN)[1:]:
        closed = C.TOOLCALL_END in part
        part = part.split(C.TOOLCALL_END)[0]
        name, at, rest = part.partition(C.ARGKEY_BEGIN)
        if partial and not at and not closed:
            break
        name, params = name.strip(), []
        props = _props(tools, name)
        for kv in (C.ARGKEY_BEGIN + rest if rest else "").split(C.ARGKEY_BEGIN)[1:]:
            key, _, val = kv.partition(C.ARGKEY_END)
            val, end, _ = val.partition(C.ARGVALUE_BEGIN)[2].partition(C.ARGVALUE_END)
            if partial and not end:
                break
            key = key.strip()
            params.append((key, _value(val) if tools is None else coerce(val, schema_types(props[key])) if isinstance(props.get(key), dict)
                           else val))
        calls.append({"name": name, "params": params, "closed": closed})
    return calls


def parse_calls(C, text, tools=None):
    return [{"type": "function", "function": {"name": c["name"], "arguments": dict(c["params"])}} for c in split_calls(C, text, tools)]


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops = [C.TOOLCALL_BEGIN]  # where streamed text turns into tool calls

    def _split(self, text):
        """(reasoning, text after it) of a completion, without its end token."""
        C = self.C
        for end in C.END_TOKENS:
            if text.endswith(end):
                text = text[:-len(end)]
                break
        reasoning = ""
        if C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            reasoning = reasoning.removeprefix(C.THINK_BEGIN)
        return reasoning, text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with one of
        the end tokens when the model ended it); tools: the request's, to type the arguments."""
        C = self.C
        reasoning, text = self._split(text)
        calls = []
        if C.TOOLCALL_BEGIN in text:
            text, _, block = text.partition(C.TOOLCALL_BEGIN)
            calls = parse_calls(C, C.TOOLCALL_BEGIN + block, tools)
        return {"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls}  # the template writes
        # no white space of its own around them (<think>R</think>C<tool_call>): their white space is the model's

    def stream_calls(self, text, tools=None):
        """The calls of a growing completion so far (split_calls, partial), for streaming them as they complete."""
        _, text = self._split(text)
        return split_calls(self.C, text, tools, partial=True) if self.C.TOOLCALL_BEGIN in text else []
