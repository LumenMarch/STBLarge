"""GLM-5.3-Flash's image requests through serve.py on a stand-in library (no GPU, no weights): the real serve.py,
models/glm5_next/chat.py, vision_serve.py and vision_pre.py, on test_vision_serve.py's stand-ins (its FakeLibV with the GLM
tower's entries and patch size; its tokenizer with GLM's special strings and image tokens).

usage: test_vision_serve_glm.py [CHECKPOINT_DIR]   (config.json, processor_config.json, chat_template.jinja; default STBL_GLM or
       ~/models/GLM-5.3-Flash)
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail):
  render     chat.py's text = the checkpoint's template (jinja2) on image conversations (images in user, system, assistant and tool
             messages, tool responses in their calls' order), both thinking modes; a video raises; an image the template drops
             (before an assistant turn's <think>) raises
  order      vision_serve.sources = the images in the order rendered (tool responses reordered by their calls)
  one image  placeholders expanded to t h w / 4 and fed with features through stbl_gv_open / stbl_gv_encode, then freed; same
             request twice -> same output; another picture of the same size -> another; text-only requests never call the
             vision entries
  reuse      a follow-up resumes by tokens with the same picture and answers as a fresh run; another picture does not resume
  gate       without images_checked in model.json an image request is a 400 naming it; load_env {"STBL_GLM_IMAGES": "1"} through
             serve.image_load_env only when images are taken (and not with --parallel 2)
  size       an image over vision_pre.MAX_PX pixels refused before decoding
  real       vision_pre's real load and patches (torch, torchvision) when they import: the grid = layout's canvas in patches,
             patches [t h w][3 x 2 x 14 x 14] BF16, image tokens = t h w / 4
  terminal   chat_cli.Pictures on the checkpoint (its settings from vision_serve.image_config): an image file's line gives
             vision_pre.picture's canvas and tokens; an image path typed goes as an image part
Exit status 0 only when every check passes and every counter-example is caught. Work files go to a new temporary directory.
"""
import argparse
import ctypes
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as TS  # noqa: E402
import test_vision_serve as TV  # noqa: E402
import serve  # noqa: E402
import model_registry  # noqa: E402

GLM_SPECIALS = ["<|system|>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>", "[gMASK]", "<sop>", "<think>",
                "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
                "<tool_response>", "</tool_response>"]


class FakeLibG(TV.FakeLibV):
    """FakeLibV with the GLM tower's entries (patches of 3 x 2 x 14 x 14); the Qwen tower's entries refused"""
    PK = 3 * 2 * 14 * 14

    def stbl_gv_open(self, d, err, n):
        return TV.FakeLibV.stbl_qv_open(self, d, err, n)

    def stbl_gv_encode(self, *a):
        return TV.FakeLibV.stbl_qv_encode(self, *a)

    def stbl_qv_open(self, *a):
        raise AttributeError("stbl_qv_open: not the GLM tower's entry")

    def stbl_qv_encode(self, *a):
        raise AttributeError("stbl_qv_encode: not the GLM tower's entry")


def setup(ck):
    """test_vision_serve's stand-ins for checkpoint ck: GLM's image tokens, vision_pre's load / patches / libs replaced"""
    cfg = json.load(open(os.path.join(ck, "config.json")))
    TV.CFG, TV.IMG_ID, TV.DIM = cfg, cfg["image_token_id"], cfg["text_config"]["hidden_size"]
    TV.VSPECIAL = {"<|begin_of_image|>": cfg["image_start_token_id"], "<|image|>": cfg["image_token_id"],
                   "<|end_of_image|>": cfg["image_end_token_id"]}
    mod = TV.VMOD = model_registry.vision_module(ck)
    real = {"load": mod.VP.load, "patches": mod.VP.patches, "libs": mod.VP.libs}
    mod.VP.load, mod.VP.patches, mod.VP.libs = load_standin, patches_standin, lambda: None
    return mod, real


def load_standin(src, max_px=None):
    """vision_pre's checks before decoding (raw_of, size_of), then Pillow's decode"""
    from PIL import Image
    VP = TV.VMOD.VP
    raw = VP.raw_of(src)
    VP.size_of(raw, max_px)
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).transpose(2, 0, 1)


def patches_standin(img, cfg):
    h, w = img.shape[-2:]
    (th, tw), _ = TV.VMOD.VP.layout(h, w, cfg)
    gh, gw = th // cfg.patch, tw // cfg.patch
    seed = zlib.crc32(np.ascontiguousarray(img).tobytes())
    return np.random.default_rng(seed).integers(0, 65536, (gh * gw, FakeLibG.PK), dtype=np.uint16), (1, gh, gw)


def make(ck, ctx=8192):
    real = TS.FakeLib
    TS.FakeLib = FakeLibG
    serve.Tok = lambda c: TV.tok()
    try:
        e = TS.make_engine(ck, ctx=ctx)
    finally:
        TS.FakeLib = real
    e.tok = TV.tok()
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=os.path.expanduser(os.environ.get("STBL_GLM", "~/models/GLM-5.3-Flash")))
    src = os.path.abspath(ap.parse_args().ckpt)
    OUT = tempfile.mkdtemp(prefix="stbl-test-vision-glm-")
    print(f"work: {OUT}", flush=True)
    CK = os.path.join(OUT, "GLM-5.3-Flash")  # the checkpoint's three files (no weights)
    os.makedirs(CK)
    for f in ("config.json", "processor_config.json", "chat_template.jinja"):
        shutil.copy(os.path.join(src, f), CK)
    real_entry = model_registry.entry
    model_registry.entry = lambda t, ck: dict(real_entry(t, ck), images_checked=True)  # the mark the machine run sets
    VMOD, REAL = setup(CK)
    VP = VMOD.VP
    say, caught, run = TV.say, TV.caught, TV.run
    A, B, C = TV.png(64, 48, 1), TV.png(64, 48, 2), TV.png(40, 90, 3)  # A and B the same size
    img = lambda d: {"type": "image_url", "image_url": {"url": TV.url(d)}}  # noqa: E731

    def chat(e, msgs, sid=None, n=8):
        return e.chat({"messages": msgs, "max_tokens": n}, sid or f"t-{os.urandom(4).hex()}", None, False)  # by tokens

    with TS.special_tokens(GLM_SPECIALS, (1, 2, 4)):
        # ---- render
        T = TV.template(CK)
        calls = [{"id": "c1", "function": {"name": "f", "arguments": {}}}, {"id": "c2", "function": {"name": "g", "arguments": {}}}]
        convs = [
            [{"role": "user", "content": [img(A), {"type": "text", "text": "what is this?"}]}],
            [{"role": "system", "content": [{"type": "text", "text": "see"}, img(C)]},
             {"role": "user", "content": [{"type": "text", "text": "a"}, img(A), {"type": "image", "image": TV.url(B)}]},
             {"role": "assistant", "content": [{"type": "text", "text": "two"}, img(C)]}, {"role": "user", "content": "and?"}],
            [{"role": "user", "content": "call them"}, {"role": "assistant", "content": "", "tool_calls": calls},
             {"role": "tool", "tool_call_id": "c2", "content": [img(B), {"type": "text", "text": "g's"}]},
             {"role": "tool", "tool_call_id": "c1", "content": [img(C), {"type": "text", "text": "f's"}]}],
        ]
        e0 = make(CK)
        bad = [(i, mode) for i, cv in enumerate(convs) for mode, end in (("thinking", ""), ("chat", "</think>"))
               if e0.enc(cv, mode) != T.render(messages=cv, add_generation_prompt=True) + end]
        say(f"render: {len(convs)} image conversations x 2 thinking modes = the template", not bad, bad)
        r = run(lambda: e0.enc([{"role": "user", "content": [{"type": "video", "video": "x"}]}], "chat"))
        say("render: a video is refused (400)", isinstance(r, NotImplementedError), repr(r))
        drop = [{"role": "user", "content": "x"}, {"role": "assistant", "content": [img(A), {"type": "text", "text": "<think>r</think>ok"}]},
                {"role": "user", "content": [img(B)]}]
        r = run(lambda: VMOD.sources(drop))
        say("render: an image the template drops raises", isinstance(r, ValueError) and T.render(messages=drop).count(VMOD.CHAT.IMAGE) == 1, repr(r))

        # ---- order
        got = VMOD.sources(convs[2])
        say("order: tool responses' images in their calls' order", got == [TV.url(C), TV.url(B)], [s[-12:] for s in got])
        flat = [VMOD.source_of(it) for m in convs[2] if isinstance(m.get("content"), list) for it in m["content"] if VMOD.is_image(it)]
        caught("order counter-example: the messages' order", flat != got, [s[-12:] for s in flat])

        # ---- one image
        e = make(CK)
        chat(e, [{"role": "user", "content": "plain text"}])
        say("text-only: no vision call", e.fake.vcalls == 0 and e.vis is None, f"{e.fake.vcalls} calls")
        q = [{"role": "user", "content": [img(A), {"type": "text", "text": "describe"}]}]
        k0 = len(e.fake.prefills)
        o_a, st = chat(e, q)
        n_pad = sum(1 for pre in e.fake.prefills[k0:] for t in pre if t >= 2_000_000)
        grid = e.vis.prepare([TV.url(A)])[0].grid
        say("one image: placeholders expanded and fed with features", n_pad == grid[0] * grid[1] * grid[2] // 4 and st["images"] == 1
            and e.fake.encodes == 1, f"{n_pad} image rows for grid {grid}, {e.fake.encodes} encodes")
        say("one image: features freed after the prefill, set kept", len(e.fake.mm) == 1 and e.fake.mm[0][2] is None and not e.fake.bad,
            f"{[(s, k, f is None) for s, k, f in e.fake.mm]}")
        o_a2, _ = chat(make(CK), q)
        o_b, _ = chat(make(CK), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}])
        say("one image: same request -> same output; another picture of the size -> another", o_a == o_a2 and o_a != o_b,
            f"{o_a[:4]} {o_b[:4]}")
        keep = VMOD._Lib.NAMES
        VMOD._Lib.NAMES = {}  # counter-example: the Qwen tower's entry names
        try:
            r = run(lambda: chat(make(CK), q))
        finally:
            VMOD._Lib.NAMES = keep
        caught("one image counter-example: the Qwen tower's entries", isinstance(r, Exception), repr(r)[:120])

        # ---- reuse
        e = make(CK)
        e.model.script = TS.FakeTok().encode("A grey square.") + [2]  # the answer, then <|user|>: GLM's end of a turn
        chat(e, q, n=30)
        e.model.script = None
        follow = q + [{"role": "assistant", "content": "A grey square."}, {"role": "user", "content": "more"}]
        enc0 = e.fake.encodes
        of, st = chat(e, follow)
        ref, _ = chat(make(CK), follow)
        say("reuse: same picture resumes by tokens, answers as a fresh run", st["how"].startswith("resumed") and of == ref and not e.fake.bad,
            f"{st['how']}, encodes {e.fake.encodes - enc0}, equal {of == ref}")
        ob, st = chat(e, [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}] + follow[1:])
        ref_b, _ = chat(make(CK), [{"role": "user", "content": [img(B), {"type": "text", "text": "describe"}]}] + follow[1:])
        say("reuse: another picture of the same size does not resume into the first one's", ob == ref_b and not e.fake.bad,
            f"{st['how']}, equal {ob == ref_b}")

        # ---- gate
        env = serve.image_load_env(CK), serve.image_load_env(CK, 2)
        say("gate: load_env through serve.image_load_env (not with --parallel 2)", env == ({"STBL_GLM_IMAGES": "1"}, {}), env)
        model_registry.entry = real_entry
        try:
            r = run(lambda: chat(make(CK), q))
            env0 = serve.image_load_env(CK)
        finally:
            model_registry.entry = lambda t, ck: dict(real_entry(t, ck), images_checked=True)
        say("gate: without images_checked an image request is a 400 naming it, no load_env",
            isinstance(r, ValueError) and "images_checked" in str(r) and env0 == {}, repr(r)[:160])

        # ---- size
        chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
        big = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 9460, 9460, 8, 2, 0, 0, 0))  # 89,491,600 pixels
               + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b""))  # its header only: refused before any decode
        r = run(lambda: chat(make(CK), [{"role": "user", "content": [img(big)]}]))
        say("size: over MAX_PX a 400 before decoding", isinstance(r, ValueError) and "pixels taken" in str(r), repr(r)[:120])
        r = run(lambda: VP.size_of(VP.raw_of(TV.url(big)), None))
        caught("size counter-example: no cap", not isinstance(r, Exception), repr(r)[:80])

    # ---- real load and patches
    VP.load, VP.patches, VP.libs = REAL["load"], REAL["patches"], REAL["libs"]
    try:
        VP.libs()
        have = True
    except Exception as x:  # noqa: BLE001
        have, why = False, x
    if have:
        cfg = VP.Config(json.load(open(os.path.join(CK, "processor_config.json"))), TV.IMG_ID)
        rows = []
        for d in (A, C, TV.png(1000, 30, 4), TV.png(5, 5, 5)):
            im = VP.load(TV.url(d))
            p, g = VP.patches(im, cfg)
            (th, tw), _ = VP.layout(im.shape[1], im.shape[2], cfg)
            rows.append(g == (1, th // 14, tw // 14) and p.shape == (g[1] * g[2], 3 * 2 * 14 * 14) and p.dtype == np.uint16
                        and VP.image_tokens(g, cfg) * 4 == g[1] * g[2] and cfg.min_tokens <= VP.image_tokens(g, cfg) <= cfg.max_tokens)
        say("real: grids, patch shapes and token counts of 4 images", all(rows), rows)
    else:
        print(f"skip real: {type(why).__name__}: {why}", flush=True)

    # ---- terminal
    import chat_cli
    pics = chat_cli.Pictures(CK)
    path = os.path.join(OUT, "c.png")
    open(path, "wb").write(C)
    part, line = pics.take(path)
    w, h, rw, rh, n = VP.picture(C, pics.cfg)
    say("terminal: Pictures takes the image with vision_pre.picture's sizes", pics.why is None and f"resized to {rw} x {rh}: {n} image tokens" in line
        and part["image_url"]["url"] == TV.url(C), line)
    r = run(lambda: pics.message(f"look {path}"))
    say("terminal: an image path typed with GLM's processor_config.json goes as an image, not as text",
        isinstance(r, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in r), repr(r)[:160])
    keep = VMOD.image_config
    del VMOD.image_config  # counter-example: a vision module without image_config
    try:
        r = run(lambda: chat_cli.Pictures(CK).message(f"look {path}"))
    finally:
        VMOD.image_config = keep
    caught("terminal counter-example: no image_config, the path goes as text", isinstance(r, str), repr(r)[:120])

    model_registry.entry = real_entry
    print(f"{TV.RES['fail']} failed, {TV.RES['uncaught']} not caught", flush=True)
    return 1 if TV.RES["fail"] or TV.RES["uncaught"] else 0


if __name__ == "__main__":
    sys.exit(main())
