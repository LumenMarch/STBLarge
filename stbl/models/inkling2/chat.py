"""Inkling 2 Small's chat encoding: the checkpoint's chat_template.jinja (thinkingmachines/Inkling-2-Small @ 885d78b) written out
in Python for text, so that the engine needs no jinja2 at run time; stbl/test_inkling_chat.py renders the official template (with
jinja2, as transformers' apply_chat_template sets it up) on a set of conversations and checks the two agree to the character.

The official encoding is apply_chat_template's: the whole rendered string through the checkpoint's tokenizer.json with
add_special_tokens=False. A user's text that spells a special token is read as that token there too, so the engine tokenizes the
whole string the same way (run.py Tok; tokenizer.json has no post-processor to add tokens).

The templates are told apart by their SHA-256: TEMPLATES maps each known one to its encoder; an unknown template raises (no silent
fallback).

Images: an image part (user and tool messages) renders as the template's <|content_image|><|unused_200054|><|end_message|>; the
serve expands the one <|unused_200054|> to the image's tokens as Inkling2Processor.replace_image_token does (models/inkling2/
vision_serve.py). Differences from the template, on input the engine does not take or that an API hands it in another form: a tool
call's `arguments` given as a JSON string is parsed first (the template needs a mapping); a leading system message
whose content is "" and that carries the request's tools (serve.py's with_tools when the request has no system message) only
carries them: it is not rendered as a message.

The template writes no generation prompt: the model starts its turn itself (<|message_model|>...). Every prompt holds one
"Thinking effort level" line, before the first message that is not a system message (at the end when there is none).
thinking_mode: "chat" is reasoning_effort "none" (level 0); "thinking" the template's default (0.9); "thinking:LEVEL" passes
LEVEL, one of the template's names (minimal, low, medium, high, xhigh, max; none is "chat").
"""

import hashlib
import json
import os
import types

MESSAGE_USER, MESSAGE_MODEL, MESSAGE_SYSTEM, MESSAGE_TOOL = "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>"
CONTENT_TEXT, CONTENT_THINKING, CONTENT_XML = "<|content_text|>", "<|content_thinking|>", "<|content_xml|>"
CONTENT_INVOKE_TOOL_JSON, END_MESSAGE = "<|content_invoke_tool_json|>", "<|end_message|>"
CONTENT_IMAGE, IMAGE_TOKEN = "<|content_image|>", "<|unused_200054|>"  # an image part; IMAGE_TOKEN: Inkling2Processor's image_token
IMAGE_TYPES = ("image", "input_image", "image_url")
END_SAMPLING = "<|content_model_end_sampling|>"  # generation_config eos_token_id 200006
END_TOKENS = (END_SAMPLING,)
ROLE_TOKEN = {"user": MESSAGE_USER, "assistant": MESSAGE_MODEL, "system": MESSAGE_SYSTEM, "tool": MESSAGE_TOOL}
EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}


def tojson(x, separators=None, sort_keys=False):
    """The template's tojson as transformers sets it up: json.dumps with ensure_ascii False."""
    return json.dumps(x, ensure_ascii=False, separators=separators, sort_keys=sort_keys)


def effort_line(effort=None):
    """emit_thinking_effort(): effort a level name or a number in [0, 0.99]; None: the template's 0.9."""
    eff = 0.9 if effort is None else effort
    if isinstance(eff, str):
        if eff.strip() not in EFFORT_MAP:
            raise ValueError("Unknown reasoning_effort: " + eff)
        num = EFFORT_MAP[eff.strip()]
    else:
        num = float(eff)
    if num < 0.0 or num > 0.99:
        raise ValueError("reasoning_effort must be in [0.0, 0.99]")
    return MESSAGE_SYSTEM + CONTENT_TEXT + "Thinking effort level: " + ("0" if num == 0.0 else str(num)) + END_MESSAGE


def _args(fn):
    a = fn.get("arguments") or {}
    if isinstance(a, str):
        a = json.loads(a)
    if not isinstance(a, dict):
        raise ValueError("tool call arguments must be an object")
    return a


def image_parts(msgs):
    """The image parts of msgs in the order the template renders them: each message's content list in order (a string content has
    none); one in a message that is not a user's or a tool's is the template's error."""
    out = []
    for m in msgs:
        content = m.get("content")
        if isinstance(content, (list, tuple)):
            for part in content:
                if isinstance(part, dict) and part.get("type") in IMAGE_TYPES:
                    if m.get("role") not in ("user", "tool"):
                        raise ValueError("Image content is only supported for user and tool messages")
                    out.append(part)
    return out


def _parts(rtok, role, content):
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(rtok + CONTENT_TEXT + part + END_MESSAGE)
        elif "type" not in part or part["type"] in ("text", "input_text"):
            out.append(rtok + CONTENT_TEXT + (part["text"] if isinstance(part.get("text"), str) else "") + END_MESSAGE)
        elif part["type"] in IMAGE_TYPES:
            if role not in ("user", "tool"):
                raise ValueError("Image content is only supported for user and tool messages")
            out.append(rtok + CONTENT_IMAGE + IMAGE_TOKEN + END_MESSAGE)
        elif part["type"] in ("audio", "input_audio", "audio_url"):
            raise ValueError("Inkling 2 does not accept audio input")
        else:
            raise ValueError(f"Unsupported content part type: {part['type']}")
    return out


def encode_885d78b(msgs, tools=None, effort=None):
    """chat_template.jinja @ 885d78b (sha256 53a9035f...) for text."""
    out = []
    if tools:
        specs = []
        for t in tools:
            fn = t["function"] if "function" in t else t
            specs.append({"description": fn.get("description") or "", "name": fn["name"], "parameters": fn.get("parameters") or {},
                          "type": t.get("type") or "function"})
        out.append(MESSAGE_SYSTEM + "tool_declare" + CONTENT_XML + tojson(specs, (",", ":"), True) + END_MESSAGE)
    emitted = False
    for m in msgs:
        role = m.get("role")
        if role not in ROLE_TOKEN:
            raise ValueError(f"Unknown message role: {role}")
        if not emitted and role != "system":
            out.append(effort_line(effort))
            emitted = True
        rtok = ROLE_TOKEN[role]
        if role == "tool":
            if m.get("name"):
                rtok += m["name"]
            elif m.get("tool_call_id"):
                for prev in msgs:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if "id" in tc and tc["id"] == m["tool_call_id"] and "name" in tc["function"]:
                                rtok += tc["function"]["name"]
        elif role == "assistant" and m.get("name"):
            rtok += m["name"]
        content, calls, rc = m.get("content"), m.get("tool_calls"), m.get("reasoning_content")
        if role == "assistant" and rc:
            out.append(rtok + CONTENT_THINKING + str(rc) + END_MESSAGE)
        if isinstance(content, str) and (content or not (role == "assistant" and (calls or rc))):
            out.append(rtok + CONTENT_TEXT + content + END_MESSAGE)
        elif content:
            out += _parts(rtok, role, content)
        if role == "assistant" and calls:
            for tc in calls:
                fn = tc["function"]
                if not isinstance(fn.get("name"), str):
                    raise ValueError("tool call function name must be a string")
                if m.get("name") and m["name"] != fn["name"]:
                    raise ValueError(f"assistant name {m['name']} does not match its tool call {fn['name']}")
                args = _args(fn)
                body = ",".join(tojson(k) + ":" + tojson(v, (",", ":")) for k, v in sorted(args.items(), key=lambda kv: kv[0]))
                out.append(MESSAGE_MODEL + fn["name"] + CONTENT_INVOKE_TOOL_JSON + '{"name":' + tojson(fn["name"], (",", ":"), True)
                           + ',"args":{' + body + "}}" + END_MESSAGE)
        if role == "assistant":
            out.append(END_SAMPLING)
    if not emitted:
        out.append(effort_line(effort))
    return "".join(out)


TEMPLATES = {"53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc": encode_885d78b}


def encoder_of(path):
    """The encoder of the chat_template.jinja at path (by its SHA-256)."""
    with open(path, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    if h not in TEMPLATES:
        raise NotImplementedError(f"{path}: chat template sha256 {h} has no encoder in models/inkling2/chat.py")
    return TEMPLATES[h]


def effort_of(thinking_mode):
    """The template's reasoning_effort for the engine's thinking_mode (None: the template's default)."""
    mode, _, level = (thinking_mode or "chat").partition(":")
    if mode == "chat" and not level:
        return "none"
    if mode == "thinking" and (not level or level in EFFORT_MAP):
        return level or None
    raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:{'|'.join(k for k in EFFORT_MAP if k != 'none')}]")


def split_tools(msgs):
    """(messages to render, tools): the tools of a leading system message; that message only carried them when its content is ""."""
    if not msgs or msgs[0].get("role") != "system" or not msgs[0].get("tools"):
        return msgs, None
    first = {k: v for k, v in msgs[0].items() if k != "tools"}
    return (msgs[1:] if first.get("content") == "" else [first] + msgs[1:]), msgs[0]["tools"]


class Chat:
    eos_token, thinking_end_token = END_SAMPLING, END_MESSAGE

    def __init__(self, ckpt):
        self.ckpt = ckpt
        self.S = types.SimpleNamespace(**{k: v for k, v in globals().items() if k.isupper()})  # the special strings (tools.py)
        self.enc = encoder_of(os.path.join(ckpt, "chat_template.jinja"))

    def encode(self, msgs, thinking_mode="chat"):
        """The prompt text for msgs (tools, as serve.py attaches them, in the leading system message's "tools")."""
        m, tools = split_tools(msgs)
        return self.enc(m, tools=tools, effort=effort_of(thinking_mode))

    def history(self, msgs, thinking_mode="chat"):
        """The prompt for msgs without a generation prompt: the template writes none, so the prompt itself."""
        return self.encode(msgs, thinking_mode)

    def thinks(self, thinking_mode):
        """Whether the turn thinks: an effort level above 0."""
        e = effort_of(thinking_mode)
        return (0.9 if e is None else EFFORT_MAP[e]) > 0.0
