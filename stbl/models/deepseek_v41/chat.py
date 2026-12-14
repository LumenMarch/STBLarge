"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode).

thinking_mode: "chat"; "thinking" (the encoder's default reasoning effort, high); "thinking:<effort>" that reasoning_effort, as
encode_messages takes it: low, high, max, or an integer from 1 to 100 (written in digits).

When the checkpoint's encoding.py defines tokenize_prompt / _Prompt (DeepSeek-V4.1-Flash-1214+) and tokenizer.json is present,
Chat exposes encode_ids / history_ids / prefix_ids so STBLarge tokenizes prompts with control-token boundary protection
(literal control-token spellings in user text and tool results stay ordinary text; grounding markers stay special in assistant
content). Earlier checkpoints without tokenize_prompt (e.g. 1017) keep text-based tokenization unchanged."""

import os
import sys
import types


def mode_of(thinking_mode):
    """(encode_messages' thinking_mode, its reasoning_effort or None) of the engine's thinking_mode."""
    mode, sep, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking") or sep and (mode == "chat" or not eff):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max|1-100]")
    return mode, None if not eff else int(eff) if eff.isascii() and eff.isdigit() else eff


class Chat:
    def __init__(self, ckpt):
        self.ckpt = ckpt
        self._tok = None
        sys.path.insert(0, os.path.join(ckpt, "encoding"))
        import encoding
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token
        if (
            hasattr(encoding, "tokenize_prompt")
            and hasattr(encoding, "_Prompt")
            and os.path.isfile(os.path.join(ckpt, "tokenizer.json"))
        ):
            self.encode_ids = self._encode_ids
            self.history_ids = self._history_ids
            self.prefix_ids = self._prefix_ids

    @property
    def _hf_tok(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = types.SimpleNamespace(
                backend_tokenizer=Tokenizer.from_file(os.path.join(self.ckpt, "tokenizer.json"))
            )
        return self._tok

    def _mode(self, thinking_mode):
        mode, eff = mode_of(thinking_mode)
        levels = getattr(self.E, "REASONING_EFFORT_MAPPINGS", {})
        if eff is not None and not (isinstance(eff, int) and 1 <= eff <= 100 or eff in levels):
            raise ValueError(f"reasoning_effort {eff!r}: {', '.join(levels)} or an integer from 1 to 100")
        return mode, eff

    def encode(self, msgs, thinking_mode="chat"):
        mode, eff = self._mode(thinking_mode)
        return self.E.encode_messages(msgs, thinking_mode=mode, **({"reasoning_effort": eff} if eff is not None else {}))

    def _trim_prompt(self, text, cut):
        Prompt = getattr(self.E, "_Prompt", None)
        if Prompt is not None and isinstance(text, Prompt):
            if all(e <= cut or s >= cut for s, e in text.special_spans):
                return Prompt(str(text)[:cut], tuple((s, e) for s, e in text.special_spans if e <= cut))
        return text[:cut]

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
                return self._trim_prompt(text, len(text) - len(head + end))
        return None

    def _encode_ids(self, msgs, thinking_mode="chat"):
        return self.E.tokenize_prompt(self.encode(msgs, thinking_mode), self._hf_tok)

    def _history_ids(self, msgs, thinking_mode="chat"):
        h = self.history(msgs, thinking_mode)
        return self.E.tokenize_prompt(h, self._hf_tok) if h and isinstance(h, self.E._Prompt) else None

    def _prefix_ids(self, msgs, thinking_mode="chat"):
        if not (msgs and msgs[0].get("role") == "system"):
            return None
        p = self.encode(msgs[:1], thinking_mode)
        return self.E.tokenize_prompt(p, self._hf_tok) if p and isinstance(p, self.E._Prompt) else None
