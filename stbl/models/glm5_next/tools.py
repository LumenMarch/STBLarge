"""GLM-5.3-Flash's completions: reasoning, content and tool calls in the GLM-4.5 family's form, as vLLM's / SGLang's glm47
parser reads them: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>, one or more after the content;
the turn ends with <|observation|> after tool calls, <|user|> or <|endoftext|> otherwise.

An argument value is taken as JSON when it parses (the template writes non-string values with tojson) and as the raw string
otherwise; without the tool's schema a string argument that happens to be valid JSON comes back typed, which the glm47 parser
decides from the schema instead.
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
        name, _, rest = part.partition(C.ARGKEY_BEGIN)
        args = {}
        rest = C.ARGKEY_BEGIN + rest if rest else ""
        for kv in rest.split(C.ARGKEY_BEGIN)[1:]:
            key, _, val = kv.partition(C.ARGKEY_END)
            val = val.partition(C.ARGVALUE_BEGIN)[2].partition(C.ARGVALUE_END)[0]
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
        return {"role": "assistant", "content": text, "reasoning_content": reasoning, "tool_calls": calls}  # the template writes
        # no white space of its own around them (<think>R</think>C<tool_call>): their white space is the model's
