"""Hy4-flash's chat encoding: the checkpoint's chat_template.jinja (tencent/Hy4-flash @ d88c9df) written out in Python, so
that the engine needs no jinja2 at run time; stbl/test_hy4_chat.py renders the official template (with jinja2, the way
transformers' apply_chat_template sets it up) on a set of conversations and checks the two agree to the character.

Differences from the template, on input the template refuses or the engine does not take: videos raise (images are taken);
an image_url part without its image_url raises ValueError (the template renders it as an image with no picture:
check_image_parts); a tool call's `arguments` given as a JSON string is parsed first (the template needs a mapping); the
fallback_strategy / add_vision_id switches are not offered.

thinking_mode: the engine's "chat" is reasoning_effort "no_think" (what the DeepSeek suite's thinking_mode="chat" is to
DeepSeek), "thinking" is "high" (the template's default), "thinking:<effort>" (chat's reasoning_effort) that effort;
"no_think" / "high" / "max" are taken as they are.
"""

import json
import types

HY = ":opensource"
START, MIDDLE, END = f"<｜hy_start{HY}｜>", f"<｜hy_middle{HY}｜>", f"<｜hy_end{HY}｜>"
THINK_BEGIN, THINK_END = f"<think{HY}>", f"</think{HY}>"
TOOLCALLS_BEGIN, TOOLCALLS_END = f"<tool_calls{HY}>", f"</tool_calls{HY}>"
TOOLCALL_BEGIN, TOOLCALL_END = f"<tool_call{HY}>", f"</tool_call{HY}>"
ARGKEY_BEGIN, ARGKEY_END = f"<arg_key{HY}>", f"</arg_key{HY}>"
ARGVALUE_BEGIN, ARGVALUE_END = f"<arg_value{HY}>", f"</arg_value{HY}>"
TOOLRESPONSE_BEGIN, TOOLRESPONSE_END = f"<tool_response{HY}>", f"</tool_response{HY}>"
REASONING_MODE = f"<｜reasoning_mode{HY}｜>"
IMAGE_START, IMAGE_PAD, IMAGE_END = f"<｜hy_image▁start{HY}｜>", f"<｜hy_image▁pad{HY}｜>", f"<｜hy_image▁end{HY}｜>"
EFFORTS = ("max", "high", "no_think")


def tojson(x):
    """transformers' chat-template tojson (utils/chat_template_utils.py): json.dumps with its defaults, ensure_ascii=False."""
    return json.dumps(x, ensure_ascii=False)


def _is_mapping(x):
    return isinstance(x, dict)


def is_image(item):
    """the template's image test (render_content): 'image' in item or 'image_url' in item or item.type in ['image', 'image_url']"""
    return _is_mapping(item) and ("image" in item or "image_url" in item or item.get("type") in ("image", "image_url"))


def check_image_parts(messages):
    """A part of type "image_url" without an "image_url" (or "image") key has no source: ValueError (a 400) naming the message
    and the part. The template renders it as an image (its test looks at the type), so it would reach the image count with no
    picture; refused here first, stricter than the template. Tool outputs' parts are checked the same way."""
    def walk(content, where):
        if isinstance(content, (list, tuple)):
            for j, item in enumerate(content):
                if _is_mapping(item):
                    if item.get("type") == "image_url" and "image_url" not in item and "image" not in item:
                        raise ValueError(f"{where}, part {j}: an image_url part without its image_url (send the image as "
                                         '{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}})')
                    if "output" in item:
                        walk(item["output"], f"{where}, part {j}'s output")
    for i, m in enumerate(messages or []):
        if _is_mapping(m):
            walk(m.get("content"), f"message {i}")


def render_content(content):
    """The template's render_content: a string, a list of parts ({"type": "text", "text": ...}, images, strings), None. An image
    part is its start, pad and end tokens (vision_serve.py expands the pad to the image's tokens)."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, (list, tuple)):
        out = []
        for item in content:
            if _is_mapping(item) and item.get("type") == "text":
                out.append(item.get("text", ""))
            elif is_image(item):
                out.append(IMAGE_START + IMAGE_PAD + IMAGE_END)
            elif _is_mapping(item) and ("video" in item or "video_url" in item or item.get("type") in ("video", "video_url")):
                raise NotImplementedError("videos: the engine takes images on Hy4-flash, not videos")
            elif isinstance(item, str):
                out.append(item)
            else:
                out.append(str(item))
        return "".join(out)
    return str(content)


def tool_to_json(tool):
    return "{" + ", ".join(f'"{k}": {tojson(v)}' for k, v in tool.items() if k not in ("defer_loading", "strict")) + "}"


def _fn(tool):
    return tool["function"] if _is_mapping(tool) and "function" in tool else tool


def render_tools_prompt(tools):
    listed = [tool_to_json(t) for t in map(_fn, tools) if not t.get("defer_loading")]
    return ("# Tools\n\nYou may call one or more functions to assist with the user query."
            "\n\nYou are provided with function signatures within <tools></tools> XML tags:"
            "\n<tools>\n" + "\n".join(listed) + "\n</tools>\n\n"
            f"For function call returns, you should first print {TOOLCALLS_BEGIN}"
            "\nFor each function call, you should return object like:\n"
            f"{TOOLCALL_BEGIN}{{function-name}}"
            f"{ARGKEY_BEGIN}{{arg-key-1}}{ARGKEY_END}{ARGVALUE_BEGIN}{{arg-value-1}}{ARGVALUE_END}"
            f"{ARGKEY_BEGIN}{{arg-key-2}}{ARGKEY_END}{ARGVALUE_BEGIN}{{arg-value-2}}{ARGVALUE_END}"
            f"...{TOOLCALL_END}"
            f"\nAt the end of function call returns, you should print {TOOLCALLS_END}")


def render_tool_response(message):
    content = message.get("content")
    out = [TOOLRESPONSE_BEGIN]
    if isinstance(content, str):
        out.append(content)
    elif isinstance(content, (list, tuple)):
        open_ = False
        for item in content:
            search = _is_mapping(item) and item.get("type") == "tool_search_output"
            if search and not open_:
                out.append("<tools>\n")
                open_ = True
            elif not search and open_:
                out.append("</tools>")
                open_ = False
            if search:
                for tool in item.get("tools") or []:
                    out.append(tool_to_json(_fn(tool)) + "\n")
            elif _is_mapping(item) and "output" in item:
                out.append(render_content(item["output"]))
            else:
                out.append(render_content([item]))
        if open_:
            out.append("</tools>")
    else:
        out.append(render_content(content))
    out.append(TOOLRESPONSE_END)
    return "".join(out)


def render_tool_responses(tool_messages, tool_call_ids):
    """One cluster of consecutive tool messages, in the tool-call order of the assistant turn before it when every id
    matches exactly one message, else in their own order."""
    ordered = None
    if tool_call_ids and len(tool_call_ids) == len(tool_messages):
        ordered = []
        for cid in tool_call_ids:
            hits = [t for t in tool_messages if (t["tool_call_id"] if "tool_call_id" in t else t.get("id")) == cid]
            if len(hits) != 1:
                ordered = None
                break
            ordered.append(hits[0])
    return "".join(render_tool_response(t) for t in (ordered if ordered is not None else tool_messages))


def merge_tool_responses(messages):
    out, cluster = [], []
    for m in messages:
        if m["role"] == "tool":
            cluster.append(m)
            continue
        if cluster:
            out.append({"role": "tool", "content": cluster})
            cluster = []
        out.append(m)
    if cluster:
        out.append({"role": "tool", "content": cluster})
    return out


def _arguments(func):
    a = func["arguments"]
    return json.loads(a) if isinstance(a, str) else a


def encode(messages, reasoning_effort="high", tools=None, add_generation_prompt=True, preserved_thinking=None,
           raw_last_assistant=False):
    """chat_template.jinja's text for messages (OpenAI-style dicts) and tools."""
    if reasoning_effort not in EFFORTS:
        raise ValueError(f"reasoning_effort error : {reasoning_effort}, should be no_think/high/max")
    check_image_parts(messages)
    if preserved_thinking is None:
        preserved_thinking = bool(tools)
    msgs = merge_tool_responses(messages)
    lead_system = bool(msgs) and msgs[0]["role"] == "system"
    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
    mode = f"{REASONING_MODE}reasoning_effort:{reasoning_effort}"
    out = []
    if not lead_system:  # synthesized for the tools and the reasoning mode
        out.append(f"{START}system{MIDDLE}" + (render_tools_prompt(tools) if tools else "") + mode + END)
    prev_ids, last_is_assistant = [], False
    for i, m in enumerate(msgs):
        role, last = m["role"], i == len(msgs) - 1
        calls = m.get("tool_calls") if role == "assistant" else None
        if role == "system":
            out.append(f"{START}system{MIDDLE}")
            if i == 0:
                body = render_content(m.get("content"))
                out.append((render_tools_prompt(tools) if tools else "") + ("\n\n" if tools and body else "") + body + mode)
            else:
                out.append(render_content(m.get("content")))
            out.append(END)
        elif role == "user":
            out.append(f"{START}user{MIDDLE}" + render_content(m.get("content")) + END)
        elif role == "assistant":
            body = render_content(m.get("content"))
            reasoning = ""
            if isinstance(m.get("reasoning"), str) and m["reasoning"]:
                reasoning = m["reasoning"]
            elif isinstance(m.get("reasoning_content"), str) and m["reasoning_content"]:
                reasoning = m["reasoning_content"]
            if reasoning_effort != "no_think" and (preserved_thinking or i > last_user) and reasoning:
                content = THINK_BEGIN + reasoning + THINK_END + body
            else:
                content = THINK_BEGIN + THINK_END + body
            out.append(f"{START}assistant{MIDDLE}")
            if calls:
                ids = []
                for t in calls:
                    cid = t["id"] if t.get("id") else t.get("tool_call_id")
                    if not cid:
                        ids = None
                        break
                    ids.append(cid)
                prev_ids = ids or []
                out.append(content + TOOLCALLS_BEGIN)
                for t in calls:
                    func = _fn(t)
                    out.append(TOOLCALL_BEGIN + func["name"])
                    for k, v in _arguments(func).items():
                        out.append(ARGKEY_BEGIN + str(k) + ARGKEY_END + ARGVALUE_BEGIN + (v if isinstance(v, str) else tojson(v))
                                   + ARGVALUE_END)
                    out.append(TOOLCALL_END)
                out.append(TOOLCALLS_END)
            else:
                out.append(body if last and raw_last_assistant else content)
            if not (last and raw_last_assistant):
                out.append(END)
        elif role == "tool":
            out.append(f"{START}tool{MIDDLE}" + render_tool_responses(m["content"], prev_ids) + END)
        else:
            out.append(f"{START}{role}{MIDDLE}" + render_content(m.get("content")) + END)
        if role != "assistant" or not calls:
            prev_ids = []
        if last and role == "assistant":
            last_is_assistant = True
    if add_generation_prompt and not last_is_assistant:
        out.append(f"{START}assistant{MIDDLE}{THINK_BEGIN}" + (THINK_END if reasoning_effort == "no_think" else ""))
    return "".join(out)


def effort_of(thinking_mode):
    """The template's reasoning_effort of the engine's thinking_mode: "chat" no_think, "thinking" high, "thinking:<effort>"
    and a bare effort that effort."""
    mode = {"chat": "no_think", "thinking": "high"}.get(thinking_mode, thinking_mode)
    return mode.partition(":")[2] if mode.startswith("thinking:") else mode


class Chat:
    eos_token, thinking_end_token = END, THINK_END

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)

    @staticmethod
    def thinks(thinking_mode):
        """Whether a turn in thinking_mode thinks (its output starts with the reasoning): every effort but no_think."""
        return effort_of(thinking_mode) != "no_think"

    def encode(self, msgs, thinking_mode="chat"):
        """The prompt text for msgs (tools, as serve.py attaches them, in the leading system message's "tools")."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        return encode(msgs, effort_of(thinking_mode), tools=tools or None)

    def history(self, msgs, thinking_mode="chat"):
        """The prompt for msgs without its generation prompt: the text every later prompt of the conversation starts with."""
        tools = msgs[0].get("tools") if msgs and msgs[0].get("role") == "system" else None
        return encode(msgs, effort_of(thinking_mode), tools=tools or None, add_generation_prompt=False)

    def prefix(self, msgs, thinking_mode="chat"):
        """For serve.py's prefix snapshot: the prompt's leading system turn (the system message, the tools and the reasoning
        mode, through its <｜hy_end｜>), which later conversations with the same system message (and tools) share; None without
        a leading system message."""
        if not msgs or msgs[0].get("role") != "system":
            return None
        return self.history(msgs[:1], thinking_mode)
