"""Generation options shared by serve.py and the terminal chat: forced tool calls (tool_choice "required" / a named function),
the logit processors (penalties, min_p, logit_bias, min_tokens, bad_words) and the thinking budget. Plain Python and numpy;
each does nothing unless its request key is given.

Forced tool calls (as vLLM does them: the reply is JSON the schema allows, then read as the calls):
  a named function   the reply is that function's arguments (its parameters schema); one call
  "required"         the reply is a JSON array of {"name": <a tool's name>, "parameters": <its arguments>}, one or more calls
The model writes JSON instead of its own tool-call format there; the schemas go through json_constraint.py (its keywords).

Logit processors, applied to a verified position's logits before the token is picked, in this order (vLLM's, from memory):
  logit_bias {token id: bias}      added
  min_tokens N                     the end tokens (and stop_token_ids) at -inf while fewer than N tokens are out
  bad_words [string]               the token that would complete one (its tokens, the earlier ones already out) at -inf
  repetition_penalty r (> 0)       a token in the prompt or the output: logit / r when positive, logit * r otherwise
  frequency_penalty f, presence_penalty p   minus f * (its count in the output) + p * (it is in the output)
  min_p m (after temperature)      Sampler: tokens below m times the top probability dropped
Each position's processors see the output as it is up to that position (accepted drafts included), so verifying several
positions at once gives the tokens one position at a time would.
"""

import json

import numpy as np

import json_constraint


def forced_tools(tools, tool_choice, parallel=True):
    """(json schema, mode) for a tool_choice that forces a call, or None for "auto" / "none" / not given. mode: the named
    function's name, or "required" (parallel False, the request's parallel_tool_calls: exactly one call). ValueError (400) for
    a choice that names no tool, or forced calls without tools."""
    if tool_choice in (None, "auto", "none"):
        return None
    fns = [t.get("function", t) for t in tools or []]
    if not fns:
        raise ValueError("tool_choice forces a call: tools are required")
    if tool_choice == "required":
        alts = [{"type": "object", "properties": {"name": {"const": f["name"]}, "parameters": f.get("parameters") or {"type": "object"}},
                 "required": ["name", "parameters"]} for f in fns]
        one = {} if parallel is not False else {"maxItems": 1}
        return {"type": "array", "minItems": 1, **one, "items": alts[0] if len(alts) == 1 else {"anyOf": alts}}, "required"
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        f = next((f for f in fns if f.get("name") == name), None)
        if f is None:
            raise ValueError(f"tool_choice names function {name!r}, which is not in tools")
        return f.get("parameters") or {"type": "object"}, name
    raise ValueError(f"tool_choice {json.dumps(tool_choice)}: \"auto\", \"none\", \"required\" or {{\"type\": \"function\", \"function\": {{\"name\": ...}}}}")


def forced_calls(text, mode):
    """The tool calls of a forced reply (the JSON text): [{"type", "function": {"name", "arguments"}}]; [] when it does not parse
    (cut by max_tokens)."""
    try:
        v = json.loads(text)
    except ValueError:
        return []
    if mode != "required":
        return [{"type": "function", "function": {"name": mode, "arguments": json.dumps(v, ensure_ascii=False)}}]
    return [{"type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["parameters"], ensure_ascii=False)}} for c in v]


def check_schemas(tools):
    """strict tools: their parameter schemas must compile (400 otherwise), as they are what a forced call is held to."""
    for t in tools or []:
        f = t.get("function", t)
        if f.get("strict"):
            json_constraint.compile_schema(f.get("parameters") or {"type": "object"}, f"tools.{f.get('name')}.parameters")


class LogitProc:
    """The request's logit processors (module doc); of() gives None when it asks for none (the plain path)."""
    KEYS = ("logit_bias", "min_tokens", "bad_words", "repetition_penalty", "frequency_penalty", "presence_penalty")

    def __init__(self, req, tok, eos_ids, stop_ids=()):
        self.bias = {int(k): float(v) for k, v in (req.get("logit_bias") or {}).items()}
        self.min_tokens = int(req.get("min_tokens") or 0)
        self.rep = float(req.get("repetition_penalty") or 1.0)
        self.freq, self.pres = float(req.get("frequency_penalty") or 0.0), float(req.get("presence_penalty") or 0.0)
        self.ends = sorted(set(eos_ids) | set(stop_ids))
        self.bad = [tok.encode(w, add_special_tokens=False) for w in req.get("bad_words") or []]
        self.bad = [b for b in self.bad if b]
        self.prompt = None  # set by the turn: the prompt's tokens (repetition_penalty counts them too)

    @staticmethod
    def of(req, tok, eos_ids, stop_ids=()):
        """None when no key is given (or each is its neutral value); ValueError (400) on a bad value."""
        lb = req.get("logit_bias")
        if lb is not None and (not isinstance(lb, dict) or not all(str(k).lstrip("-").isdigit() and isinstance(v, (int, float))
                                                                    and not isinstance(v, bool) and -100 <= v <= 100 for k, v in lb.items())):
            raise ValueError("logit_bias must map token ids to numbers from -100 to 100")
        mt = req.get("min_tokens")
        if mt is not None and (isinstance(mt, bool) or not isinstance(mt, int) or mt < 0):
            raise ValueError(f"min_tokens must be an integer >= 0, got {mt!r}")
        bw = req.get("bad_words")
        if bw is not None and (not isinstance(bw, list) or not all(isinstance(w, str) for w in bw)):
            raise ValueError("bad_words must be a list of strings")
        rp = req.get("repetition_penalty")
        if rp is not None and (isinstance(rp, bool) or not isinstance(rp, (int, float)) or not rp > 0):
            raise ValueError(f"repetition_penalty must be > 0, got {rp!r}")
        for k in ("frequency_penalty", "presence_penalty"):
            v = req.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not -2 <= v <= 2):
                raise ValueError(f"{k} must be from -2 to 2, got {v!r}")
        if not (lb or mt or bw or (rp is not None and rp != 1) or req.get("frequency_penalty") or req.get("presence_penalty")):
            return None
        return LogitProc(req, tok, eos_ids, stop_ids)

    def apply(self, logits, out):
        """The processed logits (float32, a copy) of a position whose output so far is `out` (the prompt not included)."""
        z = logits.astype(np.float32, copy=True)
        for t, b in self.bias.items():
            if 0 <= t < len(z):
                z[t] += b
        if len(out) < self.min_tokens:
            z[[t for t in self.ends if t < len(z)]] = -np.inf
        for b in self.bad:
            if len(b) == 1 or (len(out) >= len(b) - 1 and list(out[len(out) - len(b) + 1:]) == b[:-1]):
                z[b[-1]] = -np.inf
        if self.rep != 1.0:
            seen = np.unique(np.concatenate([np.asarray(self.prompt or [], np.int64), np.asarray(out, np.int64)]).astype(np.int64))
            seen = seen[(seen >= 0) & (seen < len(z))]
            v = z[seen]
            z[seen] = np.where(v > 0, v / np.float32(self.rep), v * np.float32(self.rep))
        if (self.freq or self.pres) and len(out):
            ids, cnt = np.unique(np.asarray(out, np.int64), return_counts=True)
            keep = (ids >= 0) & (ids < len(z))
            ids, cnt = ids[keep], cnt[keep]
            z[ids] -= np.float32(self.freq) * cnt.astype(np.float32) + np.float32(self.pres)
        return z


def guided_choice(req):
    """vLLM's choice (guided_choice, or structured_outputs.choice): the reply is exactly one of these strings; None when not
    given. Its regex and grammar forms: ValueError (400), not taken here."""
    so = req.get("structured_outputs") or {}
    if not isinstance(so, dict):
        raise ValueError("structured_outputs must be an object")
    for k in ("guided_regex", "guided_grammar", "guided_json"):
        if req.get(k) is not None:
            raise ValueError(f"{k} is not supported (response_format json_schema takes JSON; a choice: guided_choice)")
    for k in so:
        if k != "choice":
            raise ValueError(f"structured_outputs.{k} is not supported (choice is)")
    c = req.get("guided_choice", so.get("choice"))
    if c is None:
        return None
    if not isinstance(c, list) or not c or not all(isinstance(x, str) and x for x in c):
        raise ValueError("a choice must be a non-empty list of non-empty strings")
    return c


def think_close(end):
    """What is fed when the thinking budget is reached: a closing line (Qwen's own wording for this, from its model card,
    from memory) and the model's end-of-thinking string `end`, then the blank line its answers start after."""
    return "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n" + end + "\n\n"


def think_budget_of(req, default=None):
    """The request's thinking_budget (tokens of reasoning before the answer is started for it), else the server's; None: none."""
    v = req.get("thinking_budget")
    v = default if v is None else v
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"thinking_budget must be an integer >= 0, got {v!r}")
    return v
