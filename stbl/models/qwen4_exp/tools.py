"""Qwen3.8-Flash-Next's completions: reasoning, content and tool calls in the form its chat template asks for (the Qwen3-Coder
XML form, as vLLM's qwen3_coder parser reads it): <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n...
</function>\\n</tool_call>, one or more after the content; the turn ends with <|im_end|> (or <|endoftext|>).

A parameter value (one newline trimmed at each end) is typed by the type the tool's JSON schema declares for it, as vLLM's
qwen3_coder parser does (convert): "null" is null; string types stay strings; integer types int(), number types float() (an
integral one as an int), boolean types true / false, object / array types JSON, anything else a Python literal; a value that
does not convert, a parameter the schema does not name, and a call of a tool not in the list stay strings. Without the tools
(tools None) a value is taken as JSON when it parses and as the raw string otherwise.
"""

import ast
import json


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def convert(v, name, props):
    """vLLM qwen3_coder's _convert_param_value: the value v of parameter `name` by its schema in props (the tool's
    parameters.properties)."""
    if v.lower() == "null":
        return None
    if name not in props:
        return v
    spec = props[name]
    t = str(spec["type"]).strip().lower() if isinstance(spec, dict) and "type" in spec else "string"
    if t in ("string", "str", "text", "varchar", "char", "enum"):
        return v
    if t.startswith(("int", "uint", "long", "short", "unsigned")):
        try:
            return int(v)
        except ValueError:
            return v
    if t.startswith(("num", "float")):
        try:
            f = float(v)
            return f if f - int(f) != 0 else int(f)
        except (ValueError, OverflowError):
            return v
    if t in ("boolean", "bool", "binary"):
        return v.lower() == "true"
    if t in ("object", "array", "arr") or t.startswith(("dict", "list")):
        try:
            return json.loads(v)
        except ValueError:
            pass
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return v


def _props(tools, name):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            p = (f.get("parameters") or {}).get("properties")
            return p if isinstance(p, dict) else {}
    return {}


def split_calls(C, text, tools=None, partial=False):
    """The calls in text from its first <tool_call>: [{"name", "params": [(key, value)], "closed"}]. partial: a call's name
    only once its ">" is there, its parameters only once their </parameter> is (a growing completion)."""
    calls = []
    for part in text.split(C.TOOLCALL_BEGIN)[1:]:
        closed = C.FUNCTION_END in part or C.TOOLCALL_END in part
        part = part.split(C.TOOLCALL_END)[0]
        fn = part.partition(C.FUNCTION_BEGIN)[2]
        name, gt, body = fn.partition(">")
        if partial and not gt:
            break
        name = name.strip()
        body = body.partition(C.FUNCTION_END)[0]
        props, params = _props(tools, name), []
        for p in body.split(C.PARAMETER_BEGIN)[1:]:
            key, _, val = p.partition(">")
            val, end, _ = val.partition(C.PARAMETER_END)
            if partial and not end:
                break
            val = val[1:] if val.startswith("\n") else val
            val = val[:-1] if val.endswith("\n") else val
            params.append((key.strip(), _value(val) if tools is None else convert(val, key.strip(), props)))
        calls.append({"name": name, "params": params, "closed": closed})
    return calls


def parse_calls(C, text, tools=None):
    return [{"type": "function", "function": {"name": c["name"], "arguments": dict(c["params"])}} for c in split_calls(C, text, tools)]


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops = [C.TOOLCALL_BEGIN]  # where streamed text turns into tool calls
        # the white space the chat template writes around an answer's parts (<think>\n R \n</think>\n\n C \n\n<tool_call>): before
        # the end of the thinking, after it, before the first tool call; taken off the parts, the rest of their white space kept
        self.edges = ("\n", "\n\n", "\n\n")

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
            if reasoning.startswith(C.THINK_BEGIN):  # the template writes <think>\n
                reasoning = reasoning[len(C.THINK_BEGIN):].removeprefix("\n")
        return reasoning, text

    def parse(self, text, thinking_mode, tools=None):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with one of
        the end tokens when the model ended it); tools: the request's, to type the arguments."""
        C = self.C
        closed = C.THINK_END in text
        reasoning, text = self._split(text)
        if closed:
            reasoning, text = reasoning.removesuffix(self.edges[0]), text.removeprefix(self.edges[1])
        calls = []
        if C.TOOLCALL_BEGIN in text:
            text, _, block = text.partition(C.TOOLCALL_BEGIN)
            text = text.removesuffix(self.edges[2])
            calls = parse_calls(C, C.TOOLCALL_BEGIN + block, tools)
        return {"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls}

    def stream_calls(self, text, tools=None):
        """The calls of a growing completion so far (split_calls, partial), for streaming them as they complete."""
        _, text = self._split(text)
        return split_calls(self.C, text, tools, partial=True) if self.C.TOOLCALL_BEGIN in text else []
