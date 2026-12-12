"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode).

thinking_mode: "chat"; "thinking" (the encoder's default reasoning effort, high); "thinking:<effort>" that reasoning_effort, as
encode_messages takes it: low, high, max, or an integer from 1 to 100 (written in digits)."""

import os
import sys


def mode_of(thinking_mode):
    """(encode_messages' thinking_mode, its reasoning_effort or None) of the engine's thinking_mode."""
    mode, sep, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking") or sep and (mode == "chat" or not eff):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max|1-100]")
    return mode, None if not eff else int(eff) if eff.isascii() and eff.isdigit() else eff


class Chat:
    def __init__(self, ckpt):
        sys.path.insert(0, os.path.join(ckpt, "encoding"))
        import encoding
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token

    def _mode(self, thinking_mode):
        mode, eff = mode_of(thinking_mode)
        levels = getattr(self.E, "REASONING_EFFORT_MAPPINGS", {})
        if eff is not None and not (isinstance(eff, int) and 1 <= eff <= 100 or eff in levels):
            raise ValueError(f"reasoning_effort {eff!r}: {', '.join(levels)} or an integer from 1 to 100")
        return mode, eff

    def encode(self, msgs, thinking_mode="chat"):
        mode, eff = self._mode(thinking_mode)
        return self.E.encode_messages(msgs, thinking_mode=mode, **({"reasoning_effort": eff} if eff is not None else {}))

    def history(self, msgs, thinking_mode="chat"):
        """The text every later prompt of the conversation starts with: the prompt for msgs without its generation prompt (the
        "<｜Assistant｜>" and thinking token the encoder writes after the last user message). msgs ending with an answer: the
        prompt with a user message after them, without that message, as a later prompt renders them (in the thinking mode the
        encoder drops the reasoning of the answers before the last user message). None for another shape, and for an encoding
        without these names."""
        E = self.E
        user, asst = getattr(E, "USER_SP_TOKEN", None), getattr(E, "ASSISTANT_SP_TOKEN", None)
        if not (msgs and user and asst):
            return None
        if msgs[-1].get("role") == "assistant":
            text, head = self.encode(list(msgs) + [{"role": "user", "content": ""}], thinking_mode), user + asst
        else:
            text, head = self.encode(msgs, thinking_mode), asst
        for end in (E.thinking_start_token, E.thinking_end_token):
            if text.endswith(head + end):
                return text[:-len(head + end)]
        return None
