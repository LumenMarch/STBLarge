"""Qwen4Exp's images in serve.py: the image parts of a request's messages, their pixels (vision_pre.py: the official library
functions), the placeholder runs of the token ids, the vision tower's features (the engine library's stbl_qv_* entries, the tower
opened on the first image) and the sequence's image set in the engine (stbl_qv_mm_*: 3-D positions, features).

An image is known by its key: sha256 of its BF16 pixel values and its grid (two requests with the same picture share it; two
pictures of one size do not; the two image backends' pixels of one picture, when they differ, have two keys). A span is one image
in a sequence: (slot, n, key, grid), slot its first placeholder's position, n = t h w / merge^2 placeholders, grid (t, h, w) in
patches.

The order of the images is the chat template's (models/qwen4_exp/chat.py render_content: the messages in order, the parts of a
content list in order; a system message takes none). Image parts: {"type": "image_url", "image_url": {"url": ...}} (or the url
as a string), {"type": "image", "image": ...}, {"image": ...}, Anthropic's {"type": "image", "source": {"type": "base64",
"media_type": ..., "data": ...}}. Sources: data:image/... URLs or base64 (no network: an http(s) URL is a 400)."""
import ctypes
import hashlib
import importlib.util
import json
import os
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_models_qwen4_exp_vision_pre", os.path.join(HERE, "vision_pre.py"))
VP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VP)


def is_image(item):
    """the template's test (render_content): 'image' in item or 'image_url' in item or item.type == 'image'"""
    return isinstance(item, dict) and ("image" in item or "image_url" in item or item.get("type") == "image")


def source_of(item):
    """the data URL / base64 string of an image part"""
    if "image_url" in item:
        u = item["image_url"]
        u = u.get("url") if isinstance(u, dict) else u
    elif isinstance(item.get("image"), str):
        u = item["image"]
    elif isinstance(item.get("source"), dict):
        s = item["source"]
        if s.get("type") != "base64":
            raise ValueError(f"image: source type {s.get('type')!r} is not taken (base64 only: the server fetches no URL, send the image inline)")
        u = f"data:{s.get('media_type') or 'image/png'};base64,{s.get('data') or ''}"
    else:
        raise ValueError("image: no url, image or base64 source in the part")
    if not isinstance(u, str) or not u:
        raise ValueError("image: empty source")
    return u


def sources(msgs):
    """the request's image sources in the template's order"""
    out = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, (list, tuple)):
            out += [source_of(it) for it in c if is_image(it)]
    return out


def missing(ckpt):
    """What the checkpoint lacks for images (its vision part: config.json's vision_config and image_token_id,
    preprocessor_config.json), or None when it has them"""
    try:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
    except (OSError, ValueError):
        return "config.json"
    need = [k for k in ("vision_config", "image_token_id") if k not in cfg]
    if not os.path.isfile(os.path.join(ckpt, "preprocessor_config.json")):
        need.append("preprocessor_config.json")
    return ", ".join(need) or None


class Image:
    def __init__(self, key, grid, patches):
        self.key, self.grid, self.patches = key, tuple(int(v) for v in grid), patches


class Images:
    """the serve's images: preparation, the tower, the features' cache (least recently used first, within max_bytes), the engine
    set. lib, m: the engine library (CDLL) and model handle."""

    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
        pre = json.load(open(os.path.join(ckpt, "preprocessor_config.json")))
        tc = cfg["text_config"]
        rp = tc["rope_parameters"]
        self.cfg = VP.Config(pre, cfg["image_token_id"])
        self.dim, self.hc = int(tc["hidden_size"]), int(tc["hc_count"])
        self.rot = int(round(tc["head_dim"] * rp.get("partial_rotary_factor", 1.0)))
        sec = rp["mrope_section"]
        self.lh, self.lw = 3 * int(sec[1]), 3 * int(sec[2])
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.tower = None
        self.cache, self.cache_bytes, self.max_bytes = OrderedDict(), 0, max_bytes
        self.prepared = OrderedDict()  # sha256 of a source -> its Image (decoded once: every turn re-sends a conversation's images)
        self.used = False  # an image set registered in the engine (text-only serving never calls stbl_qv_mm_*)
        self.sig = False   # the library's vision entries typed (on their first use)

    def typed(self):
        """the library, its vision entries typed for ctypes (on the first use: a request refused before needs none)"""
        if self.sig:
            return self.lib
        V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        sig = {"stbl_qv_open": ([P, P, I], V), "stbl_qv_encode": ([V, V, V, I, V, V, P, I], I),
               "stbl_qv_mm_add": ([V, I, I, I, I, I, I, I, I, I, V, P, I], I), "stbl_qv_mm_cut": ([V, I], None),
               "stbl_qv_mm_done": ([V, I], None), "stbl_qv_mm_drop": ([V], None), "stbl_qv_mm_count": ([V], I),
               "stbl_qv_mm_pos": ([V, I, V], I)}
        for name, (args, res) in sig.items():
            f = getattr(self.lib, name)
            f.argtypes, f.restype = args, res
        self.sig = True
        return self.lib

    def prepare(self, srcs, keep_bytes=1 << 30):
        """sources -> Images (decoded, resized and patched as the official processor does; ValueError: a 400); a source seen before
        (the same string, on the same image backend) is not decoded again: the latest sources' Images are kept within keep_bytes
        of pixel values"""
        out = []
        for s in srcs:
            sk = hashlib.sha256((VP.backend() + "\n" + s).encode()).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                p, grid = VP.patches(VP.load(s, self.cfg.max_px), self.cfg)
                p = np.ascontiguousarray(p)
                key = hashlib.sha256(p.tobytes() + np.asarray(grid, np.int64).tobytes()).hexdigest()
                img = self.prepared[sk] = Image(key, grid, p)
                while len(self.prepared) > 1 and sum(x.patches.nbytes for x in self.prepared.values()) > keep_bytes:
                    self.prepared.popitem(last=False)
            self.prepared.move_to_end(sk)
            out.append(img)
        return out

    def tokens(self, img):
        return VP.image_tokens(img.grid, self.cfg)

    def merged(self, grid):
        t, h, w = grid
        return t, h // self.cfg.merge, w // self.cfg.merge

    def expand(self, ids, imgs):
        """ids with one <|image_pad|> per image (imgs in order) -> ids with each expanded to its placeholders"""
        return VP.expand(list(ids), [i.grid for i in imgs], self.cfg)[0]

    def runs(self, ids):
        """the placeholder runs of ids: [(start, length)]"""
        out, i, tid = [], 0, self.cfg.image_token_id
        while i < len(ids):
            if ids[i] == tid:
                j = i
                while j < len(ids) and ids[j] == tid:
                    j += 1
                out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    def spans(self, ids, imgs, base=0):
        """the spans of the placeholder runs of ids (one run an image, imgs in order), slots from base"""
        r = self.runs(ids)
        if len(r) != len(imgs):
            raise ValueError(f"image: {len(r)} placeholder runs for {len(imgs)} images")
        out = []
        for (s, n), img in zip(r, imgs):
            if n != self.tokens(img):
                raise ValueError(f"image: a run of {n} placeholders for an image of {self.tokens(img)}")
            out.append((base + s, n, img.key, img.grid))
        return out

    # ---- the tower
    def features(self, imgs):
        """BF16 features [n][dim] (numpy uint16) per image, from the cache or one encode of those not in it"""
        todo = [i for i in imgs if i.key not in self.cache]
        if todo:
            if self.tower is None:
                err = ctypes.create_string_buffer(512)
                self.tower = self.typed().stbl_qv_open(self.ckpt.encode(), err, 512)
                if not self.tower:
                    raise RuntimeError(f"vision tower: {err.value.decode()}")
            uniq = list(OrderedDict((i.key, i) for i in todo).values())
            pt = np.ascontiguousarray(np.concatenate([i.patches for i in uniq]))
            grid = np.asarray([i.grid for i in uniq], np.int32)
            n = sum(self.tokens(i) for i in uniq)
            out = np.empty((n, self.dim), np.uint16)
            err = ctypes.create_string_buffer(512)
            if self.lib.stbl_qv_encode(self.tower, pt.ctypes.data, grid.ctypes.data, len(uniq), out.ctypes.data, None, err, 512) < 0:
                raise RuntimeError(f"vision tower: {err.value.decode()}")
            k = 0
            for i in uniq:
                t = self.tokens(i)
                self.cache[i.key] = out[k:k + t]
                self.cache_bytes += out[k:k + t].nbytes
                k += t
        res = []
        for i in imgs:
            self.cache.move_to_end(i.key)
            res.append(self.cache[i.key])
        while self.cache_bytes > self.max_bytes and len(self.cache) > len(imgs):
            _, v = self.cache.popitem(last=False)
            self.cache_bytes -= v.nbytes
        return res

    # ---- the engine's set
    def add(self, span, feats=None):
        slot, n, key, grid = span
        t, h, w = self.merged(grid)
        err = ctypes.create_string_buffer(512)
        f = None if feats is None else np.ascontiguousarray(feats, np.uint16)
        if f is not None and f.shape != (n, self.dim):
            raise RuntimeError(f"image features {f.shape}, expected {(n, self.dim)}")
        r = self.typed().stbl_qv_mm_add(self.m, self.dim, self.hc, self.rot, self.lh, self.lw, slot, t, h, w,
                                    None if f is None else f.ctypes.data, err, 512)
        if r < 0:
            raise RuntimeError(err.value.decode())
        self.used = True

    def sync(self, spans):
        """the engine's set = spans (positions only: their slots are in the engine's state already); nothing when no image was ever
        registered and there is none"""
        if not self.used and not spans:
            return
        self.typed().stbl_qv_mm_cut(self.m, 0)
        for s in spans:
            self.add(s)

    def feed(self, spans, imgs):
        """the spans about to be fed, in slot order: their features into the engine's set, after the spans before them (in place
        of those it holds by position only: a stopped prefill's, not wholly fed); ValueError for a span whose image is not in imgs"""
        by = {i.key: i for i in imgs}
        miss = [s for s in spans if s[2] not in by]
        if miss:
            raise ValueError(f"the conversation's prefill stopped inside its image at position {miss[0][0]}: send the conversation "
                             "again with its images")
        if self.used:
            self.typed().stbl_qv_mm_cut(self.m, spans[0][0])
        for s, f in zip(spans, self.features([by[s[2]] for s in spans])):
            self.add(s, f)

    def done(self, pos):
        if self.used:
            self.typed().stbl_qv_mm_done(self.m, pos)

    def drop(self):
        if self.used:
            self.typed().stbl_qv_mm_drop(self.m)
