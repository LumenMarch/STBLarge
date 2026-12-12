"""Qwen4-35B-A3B's completions: reasoning, content and tool calls, read with the official encoder's own tool-call markup rules
(encoding_qwen4.py: _TOOLCALL_RE, _parse_parameters; a parameter value is JSON when it parses, else the raw string). The text is
the completion after the prompt (the prompt ends in an open <think>, or <think></think> with thinking off); the turn ends with
<|im_end|> (or <|endoftext|>). The ids form of the same reading is the encoder's parse_assistant_response_ids.

stream_calls reads the calls of a growing completion by the same rules: a call once its <function=NAME> line is complete (its
parameters each once its </parameter> is there), a whole call by _TOOLCALL_RE.
"""

import re


class Tools:
    def __init__(self, chat):
        self.C = C = chat.S  # chat.py's special strings
        self.official = chat.official
        self.stops = [C.TOOLCALL_BEGIN]  # where streamed text turns into tool calls

    def parse(self, text, thinking_mode):
        """{"role", "content", "reasoning_content", "tool_calls"} of a completion."""
        C, O = self.C, self.official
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
            for m in O._TOOLCALL_RE.finditer(C.TOOLCALL_BEGIN + block):
                calls.append({"type": "function", "function": {"name": m.group("name"), "arguments": O._parse_parameters(m.group("body"))}})
        return {"role": "assistant", "content": text.strip(), "reasoning_content": reasoning.strip(), "tool_calls": calls}

    def stream_calls(self, text, tools=None):
        """[{"name", "params": [(key, value)], "closed"}] of a growing completion (after its thinking, when closed)."""
        C, O = self.C, self.official
        text = text.partition(C.THINK_END)[2] if C.THINK_END in text else text
        if C.TOOLCALL_BEGIN not in text:
            return []
        block = C.TOOLCALL_BEGIN + text.partition(C.TOOLCALL_BEGIN)[2]
        head = re.compile(rf"{re.escape(C.TOOLCALL_BEGIN)}\r?\n<function=(?P<name>.*?)>\r?\n", re.DOTALL)  # _TOOLCALL_RE's start
        calls, at = [], 0
        while at >= 0:
            m = O._TOOLCALL_RE.match(block, at)
            if not m:
                h = head.match(block, at)
                if h:
                    calls.append({"name": h["name"], "params": list(O._parse_parameters(block[h.end():]).items()), "closed": False})
                break
            calls.append({"name": m["name"], "params": list(O._parse_parameters(m["body"]).items()), "closed": True})
            at = block.find(C.TOOLCALL_BEGIN, m.end())
        return calls
