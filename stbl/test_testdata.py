"""The model files kept for the tests (testdata/) are the ones their README names, byte for byte: each file's sha256 as recorded
here. usage: test_testdata.py"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHA256 = {"Qwen3.8-Flash-Next/config.json": "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
          "Qwen3.8-Flash-Next/chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
          "Qwen3.8-Flash-Next/LICENSE": "a0dc422560841fd68e06d974907f8b4c709bca44a67daad2b528437bdf676c08",
          "Qwen3.8-Flash-Next/preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"}

bad = []
for rel, want in SHA256.items():
    got = hashlib.sha256(open(os.path.join(HERE, "testdata", rel), "rb").read()).hexdigest()
    print(f"{'PASS' if got == want else 'FAIL'} {rel}: {got}")
    if got != want:
        bad.append(rel)
data = open(os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next/config.json"), "rb").read()
changed = hashlib.sha256(data[:-1] + bytes([data[-1] ^ 1])).hexdigest() != SHA256["Qwen3.8-Flash-Next/config.json"]
print(f"{'caught' if changed else 'NOT CAUGHT'} one byte changed")
print(f"test_testdata: {len(bad)} failed, {0 if changed else 1} counter-examples not caught")
sys.exit(1 if bad or not changed else 0)
