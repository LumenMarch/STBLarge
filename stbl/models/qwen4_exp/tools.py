"""Qwen3.8-Flash-Next's completions: reasoning, content and tool calls in the form its chat template asks for (the Qwen3-Coder
XML form, as vLLM's qwen3_coder parser reads it): <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n...
</function>\\n</tool_call>, one or more after the content; the turn ends with <|im_end|> (or <|endoftext|>).

A parameter value is taken as JSON when it parses (the template writes non-string values with tojson) and as the raw string
otherwise; without the tool's schema a string argument that happens to be valid JSON comes back typed, which the qwen3_coder
parser decides from the schema instead.
"""

import json


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_calls(C, text):
    calls = []
    for part in text.split(C.TOOLCALL_BEGIN)[1:]:
        part = part.split(C.TOOLCALL_END)[0]
        fn = part.partition(C.FUNCTION_BEGIN)[2]
        name, _, body = fn.partition(">")
        body = body.partition(C.FUNCTION_END)[0]
        args = {}
        for p in body.split(C.PARAMETER_BEGIN)[1:]:
            key, _, val = p.partition(">")
            val = val.partition(C.PARAMETER_END)[0]
            val = val[1:] if val.startswith("\n") else val
            val = val[:-1] if val.endswith("\n") else val
            args[key.strip()] = _value(val)
        calls.append({"type": "function", "function": {"name": name.strip(), "arguments": args}})
    return calls


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.stops = [C.TOOLCALL_BEGIN]  # where streamed text turns into tool calls

    def parse(self, text, thinking_mode):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion (the text after the prompt, ending with one of
        the end tokens when the model ended it)."""
        C = self.C
        for end in C.END_TOKENS:
            if text.endswith(end):
                text = text[:-len(end)]
                break
        reasoning = ""
        if C.THINK_END in text:
            reasoning, _, text = text.partition(C.THINK_END)
            reasoning = reasoning.removeprefix(C.THINK_BEGIN)
        calls = []
        if C.TOOLCALL_BEGIN in text:
            text, _, block = text.partition(C.TOOLCALL_BEGIN)
            calls = parse_calls(C, C.TOOLCALL_BEGIN + block)
        return {"role": "assistant", "content": text.strip(), "reasoning_content": reasoning.strip(), "tool_calls": calls}
