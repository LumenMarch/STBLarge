"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode)."""

import os
import sys


class Chat:
    def __init__(self, ckpt):
        sys.path.insert(0, os.path.join(ckpt, "encoding"))
        import encoding
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token

    def encode(self, msgs, thinking_mode="chat"):
        return self.E.encode_messages(msgs, thinking_mode=thinking_mode)
