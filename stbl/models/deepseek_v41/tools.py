"""DeepSeek-V4.1's completions: reasoning, content and DSML tool calls, by the checkpoint's own parser
(encoding.parse_message_from_completion_text).

stream_calls reads the calls of a growing completion by the parser's own rules (parse_tool_calls: its tags, its two patterns,
">\\n" between tags), a call once the tag after its name has begun, a parameter once its closing tag has. The parser gives a
call's arguments as text: each parameter "key": value, a string one as JSON, another as the model wrote it; serve streams them
as JSON, so a parameter is streamed only while its JSON is that text (else the rest comes with the final message), and a
completion the parser would refuse (a duplicate parameter, a malformed tag) streams nothing more."""

import json
import re


class Tools:
    def __init__(self, chat):
        self.E = chat.E
        self.stops = [f"\n\n<{self.E.dsml_token}{self.E.tool_calls_block_name}"]  # where the tool calls block starts

    def parse(self, text, thinking_mode):
        return self.E.parse_message_from_completion_text(text, (thinking_mode or "chat").partition(":")[0])

    def stream_calls(self, text, tools=None):
        """[{"name", "params": [(key, value)], "closed"}] of a growing completion (after its thinking, when closed)."""
        E = self.E
        if not all(hasattr(E, n) for n in ("tool_call_tag_name", "tool_parameter_tag_name", "_split_tool_name")):
            return None
        text = text.partition(E.thinking_end_token)[2] if E.thinking_end_token in text else text
        i = text.find(self.stops[0])
        if i < 0:
            return []
        d = E.dsml_token
        call_o, call_c = f"<{d}{E.tool_call_tag_name}", f"</{d}{E.tool_call_tag_name}"
        par_o, par_c = f"<{d}{E.tool_parameter_tag_name}", f"/{d}{E.tool_parameter_tag_name}"

        def next_tag(at, tags):  # (position, tag) of the first of tags from at; (-1, None) for none yet
            found = [(p, t) for t in tags for p in [text.find(t, at)] if p >= 0]
            return min(found) if found else (-1, None)
        calls, at = [], i + len(self.stops[0])
        while True:
            j = text.find(call_o, at)
            if j < 0 or text[at:j] != ">\n":  # the block's end, not there yet or malformed
                return calls
            at = j + len(call_o)
            k, tag = next_tag(at, (par_o, call_c))
            name = re.findall(r'^\s*name="(.*?)">\n$', text[at:k], flags=re.DOTALL) if k >= 0 else []
            if len(name) != 1:
                return calls
            try:
                name = E._split_tool_name(name[0])[1]
            except AssertionError:
                return calls
            call = {"name": name, "params": [], "closed": False}
            calls.append(call)
            at = k + len(tag)
            while tag == par_o:
                q = text.find(par_c, at)
                if q < 0:
                    m = re.match(r'^ name="([^"]*)" string="true">(.*)$', text[at:], flags=re.DOTALL)
                    if m and m.group(1) not in dict(call["params"]):
                        key, raw = m.group(1), m.group(2)
                        close_tag = "<" + par_c
                        cut = len(raw)
                        for n in range(min(len(close_tag) - 1, len(raw)), 0, -1):
                            if raw.endswith(close_tag[:n]):
                                cut = len(raw) - n
                                break
                        call["partial"] = (key, raw[:cut].rstrip("\ufffd"))
                    return calls
                kv = re.findall(r'^ name="(.*?)" string="(true|false)">(.*?)<$', text[at:q], flags=re.DOTALL)
                if len(kv) != 1 or kv[0][0] in dict(call["params"]):
                    return calls
                key, is_str, v = kv[0]
                if is_str == "false":
                    try:
                        val = json.loads(v)
                    except ValueError:
                        return calls
                    if json.dumps(val, ensure_ascii=False) != v:  # not its JSON as written: the rest with the final message
                        return calls
                    v = val
                call["params"].append((key, v))
                at = q + len(par_c)
                k, tag = next_tag(at, (par_o, call_c))
                if k < 0 or text[at:k] != ">\n":
                    return calls
                at = k + len(tag)
            call["closed"] = True
