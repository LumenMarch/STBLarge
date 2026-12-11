"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode)."""

import inspect
import os
import sys

# Map OpenAI / Anthropic standard reasoning effort names onto DeepSeek-V4.1's
# native encoding.py budget aliases ("low"=50, "high"=75, "max"=100, or int 1..100).
_EFFORT_ALIASES = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def _parse_thinking_mode(thinking_mode):
    mode, _, eff = (thinking_mode or "chat").partition(":")
    eff = eff.strip()
    if mode not in ("chat", "thinking"):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max|1..100]")
    if mode == "chat" or eff.lower() == "none":
        return "chat", None
    if not eff:
        return "thinking", None
    low = eff.lower()
    if low in _EFFORT_ALIASES:
        return "thinking", _EFFORT_ALIASES[low]
    if eff.isdigit() and 1 <= int(eff) <= 100:
        return "thinking", int(eff)
    raise ValueError(
        f"Invalid reasoning_effort {eff!r} for DeepSeek-V4.1 (expected none, low, medium, high, xhigh, max, or 1..100)"
    )


class Chat:
    def __init__(self, ckpt):
        sys.path.insert(0, os.path.join(ckpt, "encoding"))
        import encoding
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token
        self._has_effort = "reasoning_effort" in inspect.signature(encoding.encode_messages).parameters

    def encode(self, msgs, thinking_mode="chat"):
        mode, effort = _parse_thinking_mode(thinking_mode)
        if self._has_effort and effort is not None:
            return self.E.encode_messages(msgs, thinking_mode=mode, reasoning_effort=effort)
        return self.E.encode_messages(msgs, thinking_mode=mode)
