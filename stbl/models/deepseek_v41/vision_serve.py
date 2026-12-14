"""DeepSeek-V4.1's images in serve.py: extracts image parts in encoding.py's order, prepares patches via vision_pre.py,
caches BF16 vision features (encoded lazily via stbl_dsv_encode), and injects overlapping spans during prefill via
stbl_dsv_prefill (pure-text chunks stay on stbl_prefill).

An image is identified by its sha256 key (vision_pre.PreparedImage.sha256). A span is (slot, n, key, grid) where slot is
the first <|deepseek_image|> placeholder's absolute position, n is its expanded token count, and grid is (n_llm_h, n_llm_w).
"""

from collections import OrderedDict
import ctypes
import hashlib
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_models_deepseek_v41_vision_pre", os.path.join(HERE, "vision_pre.py"))
VP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VP)

IMAGE_TYPES = ("image", "image_url")
OTHER_MEDIA = ("video", "video_url", "audio", "audio_url")


def is_image(item):
    """Matches DeepSeek-V4.1 encoding.py _is_image_block: content block of type 'image' or 'image_url'."""
    return isinstance(item, dict) and item.get("type") in IMAGE_TYPES


def source_of(item):
    """Extract a vision_pre-compatible image source string (data URL / base64 / URL) from a content block."""
    if item.get("type") == "image_url" or "image_url" in item:
        u = item.get("image_url")
        u = u.get("url") if isinstance(u, dict) else u
    elif isinstance(item.get("source"), dict):
        s = item["source"]
        stype = s.get("type")
        if stype == "base64":
            u = f"data:{s.get('media_type') or 'image/png'};base64,{s.get('data') or ''}"
        elif stype == "url" and isinstance(s.get("url"), str):
            u = s["url"]
        else:
            raise ValueError(f"image: source type {stype!r} is not supported (expected 'base64')")
    elif isinstance(item.get("url"), str):
        u = item["url"]
    elif isinstance(item.get("data"), str):
        u = f"data:image/png;base64,{item['data']}"
    elif isinstance(item.get("image"), str):
        u = item["image"]
    else:
        raise ValueError("image: no url, image, data, or base64 source in the part")
    if not isinstance(u, str) or not u.strip():
        raise ValueError("image: empty source")
    return u


def _order_tool_runs(msgs):
    """Reorder runs of tool messages by their preceding assistant's tool_calls order, matching encoding.py."""
    out = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
            out.append(m)
            call_order = [tc.get("id") for tc in m["tool_calls"] if isinstance(tc, dict) and tc.get("id")]
            j = i + 1
            while j < len(msgs) and isinstance(msgs[j], dict) and msgs[j].get("role") == "tool":
                j += 1
            if call_order and j > i + 1:
                rank = {cid: idx for idx, cid in enumerate(call_order)}
                run = list(msgs[i + 1:j])
                run.sort(key=lambda t: rank.get(t.get("tool_call_id"), len(rank)))
                out.extend(run)
            else:
                out.extend(msgs[i + 1:j])
            i = j
        else:
            out.append(m)
            i += 1
    return out


def _collect_blocks(blocks, out):
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t in OTHER_MEDIA:
            raise ValueError(f"{t} parts: the server takes text and images on this model")
        if is_image(b):
            out.append(source_of(b))
        elif t == "tool_result" and isinstance(b.get("content"), (list, tuple)):
            _collect_blocks(b["content"], out)


def sources(msgs):
    """Extract image sources in DeepSeek-V4.1 encoding.py's prompt order; reject video/audio parts with ValueError."""
    out = []
    for m in _order_tool_runs(msgs):
        if not isinstance(m, dict):
            continue
        blocks = m.get("content_blocks") if isinstance(m.get("content_blocks"), (list, tuple)) else m.get("content")
        if isinstance(blocks, (list, tuple)):
            _collect_blocks(blocks, out)
    return out


def missing(ckpt):
    """Return what ckpt lacks for DeepSeek-V4.1 vision, or None when config.json has vision_config."""
    try:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return "config.json"
    vc = cfg.get("vision_config")
    if not isinstance(vc, dict) or not vc.get("num_hidden_layers"):
        return "vision_config"
    return None


class Image:
    def __init__(self, prep):
        self.prep = prep
        self.key = prep.sha256
        self.grid = (int(prep.n_llm_h), int(prep.n_llm_w))


class Images:
    """DeepSeek-V4.1 server-side vision state: image preparation, LRU feature cache, and chunk-safe prefill injection."""

    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        cfg = VP.VisionConfig.from_ckpt(ckpt)
        if cfg is None:
            raise ValueError("images: checkpoint config.json has no valid vision_config")
        self.cfg = cfg
        self.ckpt, self.lib, self.m = ckpt, lib, m
        self.dim = int(cfg.out_dim)
        self.cache = OrderedDict()     # sha256 -> uint16 [n_span, dim]
        self.cache_bytes = 0
        self.max_bytes = max_bytes
        self.prepared = OrderedDict()  # sha256(source) -> Image
        self._pending = []             # [(slot, n, feats_uint16), ...] sorted by slot
        self.sig = False
        self._has_vis = None

    def typed(self):
        """Bind DeepSeek-V4.1 vision C API signatures lazily on first use."""
        if self.sig:
            return self.lib
        V, I, P = ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p
        for name, (args, res) in {
            "stbl_dim": ([V], I),
            "stbl_dsv_has_vision": ([V], I),
            "stbl_dsv_encode": ([V, V, I, I, V, I, V], I),
            "stbl_dsv_prefill": ([V, V, I, V, V, I, V], I),
            "stbl_prefill": ([V, V, I, V], I),
        }.items():
            fn = getattr(self.lib, name, None)
            if fn is not None and hasattr(fn, "argtypes"):
                fn.argtypes, fn.restype = args, res
        if getattr(self.lib, "stbl_dim", None) is not None:
            d = int(self.lib.stbl_dim(self.m))
            if d > 0:
                self.dim = d
        self.sig = True
        return self.lib

    def _ensure_enabled(self):
        lib = self.typed()
        if self._has_vis is None:
            fn = getattr(lib, "stbl_dsv_has_vision", None)
            self._has_vis = bool(fn and fn(self.m))
        if not self._has_vis:
            raise RuntimeError("deepseek_v41 vision is unavailable (STBL_VISION=0 or built without cuBLAS)")
        return lib

    def prepare(self, srcs, keep_bytes=1 << 30):
        """Decode and patch image sources (cached by source hash across conversation turns)."""
        out = []
        for s in srcs:
            sk = hashlib.sha256(s.encode("utf-8", "surrogatepass")).hexdigest()
            img = self.prepared.get(sk)
            if img is None:
                prep = VP.prepare_image({"url": s}, self.cfg)
                img = self.prepared[sk] = Image(prep)
                while len(self.prepared) > 1 and sum(x.prep.patches.nbytes for x in self.prepared.values()) > keep_bytes:
                    self.prepared.popitem(last=False)
            self.prepared.move_to_end(sk)
            out.append(img)
        return out

    def tokens(self, img):
        return int(len(img.prep.types))

    def expand(self, ids, imgs):
        """Expand each <|deepseek_image|> placeholder into len(img.prep.types) placeholders."""
        tid = self.cfg.image_token_id
        out = []
        idx = 0
        for tok in ids:
            if tok == tid:
                if idx >= len(imgs):
                    raise ValueError(f"image: more placeholders than images ({len(imgs)})")
                out.extend([tid] * len(imgs[idx].prep.types))
                idx += 1
            else:
                out.append(tok)
        if idx != len(imgs):
            raise ValueError(f"image: {idx} placeholders for {len(imgs)} images")
        return out

    def runs(self, ids):
        """Return contiguous placeholder runs [(start, length)] in ids."""
        out, i, tid = [], 0, self.cfg.image_token_id
        n_ids = len(ids)
        while i < n_ids:
            if ids[i] == tid:
                j = i
                while j < n_ids and ids[j] == tid:
                    j += 1
                out.append((i, j - i))
                i = j
            else:
                i += 1
        return out

    def spans(self, ids, imgs, base=0):
        """Map placeholder runs in ids to absolute spans (slot, n, key, grid)."""
        r = self.runs(ids)
        if len(r) != len(imgs):
            raise ValueError(f"image: {len(r)} placeholder runs for {len(imgs)} images")
        out = []
        for (s, n), img in zip(r, imgs):
            want = self.tokens(img)
            if n != want:
                raise ValueError(f"image: a run of {n} placeholders for an image of {want}")
            out.append((base + s, n, img.key, img.grid))
        return out

    def features(self, imgs):
        """Return BF16 [n_span, dim] uint16 features per image, encoding cache misses via stbl_dsv_encode."""
        todo = [i for i in imgs if i.key not in self.cache]
        if todo:
            lib = self._ensure_enabled()
            seen = set()
            for img in todo:
                if img.key in seen:
                    continue
                seen.add(img.key)
                p = img.prep
                n_span = len(p.types)
                patches = np.ascontiguousarray(p.patches, dtype=np.float32)
                types = np.ascontiguousarray(p.types, dtype=np.int32)
                out = np.empty((n_span, self.dim), dtype=np.uint16)
                rc = lib.stbl_dsv_encode(
                    self.m,
                    patches.ctypes.data,
                    int(p.n_vit_h),
                    int(p.n_vit_w),
                    types.ctypes.data,
                    int(n_span),
                    out.ctypes.data,
                )
                if rc < 0:
                    err = lib.stbl_error(self.m)
                    msg = err.decode(errors="replace") if err else "stbl_dsv_encode failed"
                    raise RuntimeError(f"vision tower: {msg}")
                self.cache[img.key] = out
                self.cache_bytes += out.nbytes
        res = []
        for img in imgs:
            self.cache.move_to_end(img.key)
            res.append(self.cache[img.key])
        while self.cache_bytes > self.max_bytes and len(self.cache) > len(imgs):
            _, v = self.cache.popitem(last=False)
            self.cache_bytes -= v.nbytes
        return res

    def sync(self, spans):
        """DeepSeek-V4.1 uses standard 1D RoPE after prefill, so already-fed spans need no engine state."""
        self._pending = []

    def feed(self, spans, imgs):
        """Stage features for spans about to be prefilled (supports chunked prefill and interrupted resume)."""
        by = {i.key: i for i in imgs}
        miss = [s for s in spans if s[2] not in by]
        if miss:
            raise ValueError(
                f"the conversation's prefill stopped inside its image at position {miss[0][0]}: "
                "send the conversation again with its images"
            )
        feats = self.features([by[s[2]] for s in spans])
        self._pending = sorted(
            [(int(s[0]), int(s[1]), f) for s, f in zip(spans, feats)],
            key=lambda x: x[0],
        )

    def prefill(self, ids, logits_ptr, pos):
        """Prefill one token chunk starting at engine position pos, injecting any overlapping staged image spans."""
        lib = self.typed()
        n = len(ids)
        arr = (ctypes.c_int * n)(*ids)
        if not self._pending:
            return lib.stbl_prefill(self.m, arr, n, logits_ptr)
        end = pos + n
        emb_parts = []
        pos_parts = []
        for slot, span_n, feats in self._pending:
            lo = max(slot, pos)
            hi = min(slot + span_n, end)
            if lo < hi:
                emb_parts.append(feats[lo - slot:hi - slot])
                pos_parts.append(np.arange(lo - pos, hi - pos, dtype=np.int32))
        if not emb_parts:
            return lib.stbl_prefill(self.m, arr, n, logits_ptr)
        self._ensure_enabled()
        emb_all = np.ascontiguousarray(
            emb_parts[0] if len(emb_parts) == 1 else np.concatenate(emb_parts, axis=0),
            dtype=np.uint16,
        )
        pos_all = np.ascontiguousarray(
            pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts, axis=0),
            dtype=np.int32,
        )
        return lib.stbl_dsv_prefill(
            self.m, arr, n, emb_all.ctypes.data, pos_all.ctypes.data, int(len(pos_all)), logits_ptr
        )

    def done(self, pos):
        """Release staged features for spans wholly consumed up to pos."""
        if self._pending:
            self._pending = [x for x in self._pending if x[0] + x[1] > pos]

    def drop(self):
        self._pending = []

    def close(self):
        """Release staged features and host image caches before stbl_close (matches serve.close_images)."""
        self._pending = []
        self.cache.clear()
        self.prepared.clear()
        self.cache_bytes = 0
