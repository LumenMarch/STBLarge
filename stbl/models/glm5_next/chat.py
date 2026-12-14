"""GLM-5.3-Flash's chat encoding: the checkpoint's chat_template.jinja (zai-org/GLM-5.3-Flash @ 46a050b) written out in
Python for text, so that the engine needs no jinja2 at run time; stbl/test_glm_chat.py renders the official template (with
jinja2, as transformers' apply_chat_template sets it up) on a set of conversations and checks the two agree to the character.

Images: a part of type image or image_url renders as the template renders it (IMAGE, "<|begin_of_image|><|image|><|end_of_image|>",
in every message and tool response; serve.py expands the <|image|> and puts the image in, vision_serve.py, which takes the
images in the order encode(seen=...) renders them). Differences from the template, on input the engine does not take: videos and
audio raise (text and images only); a tool call's `arguments` given as a JSON string is parsed first (the template needs a
mapping); tool_reference contents raise.

thinking_mode: "chat" ends the generation prompt with an empty thinking block, <|assistant|><think></think> (Joy's decision
11-19 for the speed suite, the form the template gives earlier assistant turns without reasoning; the official template has
no switch for it); "thinking" keeps the template's <|assistant|><think>. Reasoning effort: the template's default (Max), or
"low" / "high" / "max" passed as thinking_mode "thinking:low" etc.
"""

import json
import types

GMASK_SOP = "[gMASK]<sop>"
SYSTEM, USER, ASSISTANT, OBSERVATION = "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>"
ENDOFTEXT = "<|endoftext|>"
THINK_BEGIN, THINK_END = "<think>", "</think>"
TOOLCALL_BEGIN, TOOLCALL_END = "<tool_call>", "</tool_call>"
ARGKEY_BEGIN, ARGKEY_END = "<arg_key>", "</arg_key>"
ARGVALUE_BEGIN, ARGVALUE_END = "<arg_value>", "</arg_value>"
TOOLRESPONSE_BEGIN, TOOLRESPONSE_END = "<tool_response>", "</tool_response>"
END_TOKENS = (ENDOFTEXT, USER, OBSERVATION)  # generation_config eos_token_id 154820, 154827, 154829
IMAGE = "<|begin_of_image|><|image|><|end_of_image|>"  # the template's emit_image


def tojson(x):
    """The template's tojson(ensure_ascii=False) as transformers sets it up: json.dumps with ensure_ascii False."""
    return json.dumps(x, ensure_ascii=False)


def visible_text(content, seen=None):
    """The template's visible_text; seen: a list the image parts are appended to, in the order rendered"""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, (list, tuple)):
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                out.append(item.get("text", ""))
            elif isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict) and item.get("type") in ("image", "image_url"):
                if seen is not None:
                    seen.append(item)
                out.append(IMAGE)
            elif isinstance(item, dict) and item.get("type") in ("video", "video_url", "audio", "audio_url", "input_audio"):
                raise NotImplementedError("videos and audio: the engine takes text and images")
        return "".join(out)
    return str(content)


def tool_to_json(tool):
    return "{" + ", ".join(f'"{k}": {tojson(v)}' for k, v in tool.items() if k not in ("defer_loading", "strict")) + "}"


def _fn(tool):
    return tool["function"] if isinstance(tool, dict) and "function" in tool else tool


def tools_prompt(tools):
    s = (SYSTEM + "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    for t in map(_fn, tools):
        if not t.get("defer_loading"):
            s += tool_to_json(t) + "\n"
    return s + ("</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
                "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
                "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")


def _id(obj):
    return obj.get("tool_call_id") or obj.get("id") or ""


def _response(m):
    """(texts, ids, the image parts of each text)"""
    c = m.get("content")
    if isinstance(c, list) and c and isinstance(c[0], dict) and c[0].get("type") == "tool_reference":
        raise NotImplementedError("tool_reference contents")
    parts = [(e.get("output"), _id(e)) for e in c] if isinstance(c, list) and c and isinstance(c[0], dict) and "output" in c[0] else [(c, _id(m))]
    texts, ids, imgs = [], [], []
    for x, i in parts:
        seen = []
        texts.append(TOOLRESPONSE_BEGIN + visible_text(x, seen) + TOOLRESPONSE_END)
        ids.append(i)
        imgs.append(seen)
    return texts, ids, imgs


def _tool_block(msgs, start, end, seen=None):
    """The responses of tool messages start .. end, in their tool calls' order when every id pairs up (the template's sort);
    seen: as visible_text's, in that order."""
    texts, ids, imgs = [], [], []
    for k in range(start, end + 1):
        t, i, g = _response(msgs[k])
        texts += t
        ids += i
        imgs += g
    order = range(len(texts))
    prev = msgs[start - 1] if start > 0 else None
    calls = prev.get("tool_calls") if prev and prev.get("role") == "assistant" else None
    if calls:
        tcs = [_id(tc) for tc in calls]
        if "" not in ids and "" not in tcs and len(set(ids)) == len(ids) and len(set(tcs)) == len(tcs) and all(i in tcs for i in ids):
            at = {i: p for p, i in enumerate(ids)}
            order = [at[t] for t in tcs if t in at]
    if seen is not None:
        for k in order:
            seen += imgs[k]
    return "".join(texts[k] for k in order)


def encode(msgs, tools=None, effort=None, add_generation_prompt=True, clear_thinking=False, seen=None):
    """The template's text; seen: a list the image parts are appended to, in the order their IMAGE stands in the text (a
    ValueError when the template drops one: an image in an assistant turn's text before its <think>)."""
    n0 = None if seen is None else len(seen)
    eff = effort if effort in ("low", "high") else "max"
    out = GMASK_SOP + SYSTEM + "Reasoning Effort: " + eff.capitalize()
    if tools:
        out += tools_prompt(tools)
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    i = 0
    while i < len(msgs):
        m = msgs[i]
        role = m.get("role")
        if role == "user":
            out += USER + visible_text(m.get("content"), seen)
        elif role == "assistant":
            out += ASSISTANT
            content = visible_text(m.get("content"), seen)
            reasoning = None
            if isinstance(m.get("reasoning_content"), str):
                reasoning = m["reasoning_content"]
            elif THINK_END in content:
                reasoning = content.split(THINK_END)[0].split(THINK_BEGIN)[-1]
                content = content.split(THINK_END)[-1]
            if (not clear_thinking or i > last_user) and reasoning is not None:
                out += THINK_BEGIN + reasoning + THINK_END
            else:
                out += THINK_BEGIN + THINK_END
            if content.strip():
                out += content.strip()
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    f = tc.get("function", tc)
                    args = f.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    out += TOOLCALL_BEGIN + f["name"]
                    for k, v in args.items():
                        out += ARGKEY_BEGIN + k + ARGKEY_END + ARGVALUE_BEGIN + (v if isinstance(v, str) else tojson(v)) + ARGVALUE_END
                    out += TOOLCALL_END
        elif role == "tool":
            end = i
            while end + 1 < len(msgs) and msgs[end + 1].get("role") == "tool":
                end += 1
            out += OBSERVATION + _tool_block(msgs, i, end, seen)
            i = end + 1
            continue
        elif role == "system" and not m.get("tools_only"):  # tools_only: serve.py's carrier of the tools, no system message
            out += SYSTEM + visible_text(m.get("content"), seen)
        i += 1
    if add_generation_prompt:
        out += ASSISTANT + THINK_BEGIN
    if seen is not None and out.count(IMAGE) != len(seen) - n0:
        raise ValueError(f"images: {len(seen) - n0} image parts, {out.count(IMAGE)} in the prompt (the template drops an image "
                         "in an assistant turn's text before its <think>; an image's tokens typed as text)")
    return out


def effort_of(thinking_mode):
    """(effort, empty thinking block) of the engine's thinking_mode."""
    mode, _, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking"):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max]")
    return eff or None, mode == "chat"


class Chat:
    eos_token, thinking_end_token = ENDOFTEXT, THINK_END

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)

    def encode(self, msgs, thinking_mode="chat"):
        """The prompt text for msgs (tools, as serve.py attaches them, in the leading system message's "tools"). A
        conversation that ends with an assistant turn gets no generation prompt (it is a history, e.g. the multi-turn
        replay's prefix)."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        effort, empty = effort_of(thinking_mode)
        gen = not msgs or msgs[-1].get("role") != "assistant"
        return encode(msgs, tools=tools or None, effort=effort, add_generation_prompt=gen) + (THINK_END if gen and empty else "")

    def history(self, msgs, thinking_mode="chat"):
        """The prompt for msgs without its generation prompt (<|assistant|><think>, and in chat mode the empty thinking block's
        </think>): the text every later prompt of the conversation starts with."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        return encode(msgs, tools=tools or None, effort=effort_of(thinking_mode)[0], add_generation_prompt=False)

    def prefix(self, msgs, thinking_mode="chat"):
        """For serve.py's prefix snapshot: the prompt's start that later conversations with the same leading system message
        (and tools) share, the template's header (reasoning effort, tools) and that message, up to the next message's role
        token; None without a leading system message."""
        if not msgs or msgs[0].get("role") != "system":
            return None
        return self.history(msgs[:1], thinking_mode)

    def segment(self, prev, full):
        """The multi-turn replay's new segment after a history `prev` (ending with an assistant turn) in `full`: GLM ends a
        turn with the next role's token (<|user|>, <|observation|>), which the model generated as its end-of-turn token
        and the replay already put in the context, so the segment starts after it."""
        seg = full[len(prev):]
        for t in (USER, OBSERVATION):
            if seg.startswith(t):
                return seg[len(t):]
        return seg
