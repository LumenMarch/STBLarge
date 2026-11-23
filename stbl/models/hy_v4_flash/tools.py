"""Hy4-flash's completions: reasoning, content and the XML-style tool calls its chat template asks for
(<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource><arg_value:opensource>V
</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>).

An argument value is taken as JSON when it parses (the template writes non-string values with tojson) and as the raw string
otherwise; without the tool's schema a string argument that happens to be valid JSON (a number, true, ...) comes back typed,
which vLLM's hy_v4 tool parser decides from the schema instead.
"""

import json


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_calls(C, block):
    """The tool calls of the text between <tool_calls> and </tool_calls> (C: chat.py's special strings)."""
    calls = []
    for part in block.split(C.TOOLCALL_BEGIN)[1:]:
        part = part.split(C.TOOLCALL_END)[0]
        name, _, rest = part.partition(C.ARGKEY_BEGIN)
        args = {}
        rest = C.ARGKEY_BEGIN + rest if rest else ""
        for kv in rest.split(C.ARGKEY_BEGIN)[1:]:
            key, _, val = kv.partition(C.ARGKEY_END)
            val = val.partition(C.ARGVALUE_BEGIN)[2].partition(C.ARGVALUE_END)[0]
            args[key] = _value(val)
        calls.append({"type": "function", "function": {"name": name.strip(), "arguments": args}})
    return calls


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops = [C.TOOLCALLS_BEGIN]  # where streamed text turns into tool calls

    def parse(self, text, thinking_mode):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with the
        end-of-turn token when the model ended it)."""
        C = self.C
        if text.endswith(C.END):
            text = text[:-len(C.END)]
        reasoning = ""
        if C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            reasoning = reasoning.removeprefix(C.THINK_BEGIN)
        calls = []
        if C.TOOLCALLS_BEGIN in text:
            text, _, block = text.partition(C.TOOLCALLS_BEGIN)
            calls = parse_calls(C, block.partition(C.TOOLCALLS_END)[0])
        return {"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls}
