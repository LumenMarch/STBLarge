"""DeepSeek-V4.1's completions: reasoning, content and DSML tool calls, by the checkpoint's own parser
(encoding.parse_message_from_completion_text)."""


class Tools:
    def __init__(self, chat):
        self.E = chat.E
        self.stops = [f"\n\n<{self.E.dsml_token}{self.E.tool_calls_block_name}"]  # where the tool calls block starts

    def parse(self, text, thinking_mode):
        return self.E.parse_message_from_completion_text(text, thinking_mode)
