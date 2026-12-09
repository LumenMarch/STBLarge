"""Qwen4-35B-A3B's completions: reasoning, content and tool calls, read with the official encoder's own tool-call markup rules
(encoding_qwen4.py: _TOOLCALL_RE, _parse_parameters; a parameter value is JSON when it parses, else the raw string). The text is
the completion after the prompt (the prompt ends in an open <think>, or <think></think> with thinking off); the turn ends with
<|im_end|> (or <|endoftext|>). The ids form of the same reading is the encoder's parse_assistant_response_ids.
"""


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
