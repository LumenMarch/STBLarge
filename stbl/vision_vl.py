"""Pure-NumPy + Pillow vision preprocessor for DeepSeek-V4.1 (zero PyTorch).

Matches official inference/image_processor.py grid planning, padding, normalization,
patch layout, and token type sequence, while hardening image loading against local
file reads and SSRF on network-exposed servers.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import io
import ipaddress
import json
import math
import os
import socket
import urllib.parse
import urllib.request

import numpy as np

IMAGE_START = 0
IMAGE = 1
IMAGE_NEW_LINE = 2
IMAGE_END = 3

MAX_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MiB decoded limit
MAX_IMAGE_PIXELS = 40_000_000       # prevent decompression bombs


@dataclass(frozen=True)
class VisionConfig:
    patch_size: int = 14
    downsample_ratio: int = 3
    max_n_token: int = 1024
    min_pixels: int = 295936
    max_wh_ratio: float | None = None
    image_token_id: int = 129264
    out_dim: int = 5120

    @classmethod
    def from_ckpt(cls, ckpt_dir: str) -> "VisionConfig | None":
        cfg_path = os.path.join(ckpt_dir, "config.json")
        if not os.path.isfile(cfg_path):
            return None
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        vc = cfg.get("vision_config")
        if not isinstance(vc, dict) or not vc.get("num_hidden_layers"):
            return None
        tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
        return cls(
            patch_size=int(vc.get("patch_size", 14)),
            downsample_ratio=int(vc.get("downsample_ratio", 3)),
            max_n_token=int(vc.get("max_image_tokens", 1024)),
            min_pixels=int(vc.get("min_pixels", 295936)),
            max_wh_ratio=vc.get("max_wh_ratio"),
            image_token_id=int(cfg.get("image_token_id", 129264)),
            out_dim=int(tc.get("hidden_size", 5120)),
        )


@dataclass
class PreparedImage:
    sha256: str
    patches: np.ndarray   # float32 [n_vit_h * n_vit_w, 3 * patch_size^2], C-contiguous
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int
    types: np.ndarray     # int32 [n_span], C-contiguous


@dataclass(frozen=True)
class ImageSpan:
    start: int            # start token offset in the full prompt token sequence
    length: int           # number of tokens (= types.size)
    sha256: str           # content hash of raw image bytes
    embeds: np.ndarray | None = None  # uint16 [length, out_dim] BF16 (lazily populated before prefill)

    @property
    def key(self) -> tuple[int, int, str]:
        return (self.start, self.length, self.sha256)


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height: int, best_width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    return (
        math.ceil((best_height // patch_size) / downsample_ratio),
        math.ceil((best_width // patch_size) / downsample_ratio),
    )


def solve_resize_ratio(height: int, width: int, patch_size: int, downsample_ratio: int, max_n_token: int) -> tuple[int, int]:
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def safe_resize(height: int, width: int, best_height: int, best_width: int,
                patch_size: int, downsample_ratio: int, max_n_token: int) -> tuple[int, int, int, int]:
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise ValueError(f"resized image still exceeds max_n_token={max_n_token}")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width: int, height: int, cfg: VisionConfig) -> tuple[int, int, int, int]:
    p = cfg.patch_size
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image dimensions {width}x{height}")
    w, h = float(width), float(height)
    if cfg.max_wh_ratio is not None and w > h * cfg.max_wh_ratio:
        w = h * cfg.max_wh_ratio
    if 0 < w * h < cfg.min_pixels:
        ratio = (cfg.min_pixels / (w * h)) ** 0.5
        w = int(w * ratio)
        h = int(h * ratio)
    best_width = math.ceil(w / p) * p
    best_height = math.ceil(h / p) * p
    return safe_resize(int(h), int(w), best_height, best_width, p, cfg.downsample_ratio, cfg.max_n_token)


def image_token_types(n_llm_h: int, n_llm_w: int) -> np.ndarray:
    types = [IMAGE_START]
    types += ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h
    types.append(IMAGE_END)
    return np.asarray(types, dtype=np.int32)


def _fetch_remote_image(url: str) -> bytes:
    if os.environ.get("STBL_VISION_ALLOW_REMOTE_URL", "0") != "1":
        raise ValueError(
            "Remote image URLs are disabled by default for security; send a base64 data: URL "
            "(or set STBL_VISION_ALLOW_REMOTE_URL=1 on trusted hosts)."
        )
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported image URL scheme: {parsed.scheme!r}")
    # Block SSRF to loopback / private / link-local / multicast addresses
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"Cannot resolve image host {parsed.hostname!r}: {e}") from None
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Refusing remote image URL resolving to non-public IP {ip}")
    req = urllib.request.Request(url, headers={"User-Agent": "STBLarge/vision"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = resp.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Remote image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
    return data


def load_image_bytes(record: dict) -> bytes:
    """Safely extract raw image bytes from an OpenAI/Anthropic/encoding.py media record.

    Never reads arbitrary local filesystem paths.
    """
    if not isinstance(record, dict):
        raise ValueError("Invalid image record (expected dict)")
    data = record.get("data")
    if isinstance(data, bytes):
        raw = data
    elif isinstance(data, str):
        raw = base64.b64decode(data)
    else:
        source = record.get("source")
        if isinstance(source, dict):
            if source.get("data") is not None:
                raw = base64.b64decode(source["data"])
            elif source.get("url"):
                return load_image_bytes({"url": source["url"]})
            else:
                raise ValueError("Image source has neither data nor url")
        else:
            url = record.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError(f"Cannot load image from record keys: {list(record.keys())}")
            if url.startswith("data:"):
                header, sep, payload = url.partition(",")
                if not sep or ";base64" not in header:
                    raise ValueError(f"Unsupported data URL encoding: {header!r}")
                try:
                    raw = base64.b64decode(payload)
                except Exception as e:
                    raise ValueError(f"Invalid base64 image data URL: {e}") from None
            elif url.startswith(("http://", "https://")):
                raw = _fetch_remote_image(url)
            else:
                raise ValueError("Local file paths are not allowed for image inputs; send a base64 data: URL")
    if len(raw) == 0:
        raise ValueError("Empty image payload")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image payload exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit")
    return raw


def prepare_image(record: dict, cfg: VisionConfig) -> PreparedImage:
    """Decode, resize/pad, normalize, and patchify one image into FP32 ViT patches."""
    try:
        from PIL import Image, ImageOps
    except ImportError as e:
        raise RuntimeError("Pillow is required for vision inputs (pip install pillow)") from e

    raw = load_image_bytes(record)
    digest = hashlib.sha256(raw).hexdigest()
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as src:
            image = src.convert("RGB")
    except Exception as e:
        raise ValueError(f"Failed to decode image: {e}") from None

    p = cfg.patch_size
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, cfg)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    if cfg.max_wh_ratio is not None and image.width >= cfg.max_wh_ratio * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))

    # Match inference/image_processor.py lines 126-128 verbatim
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    x = (x - 0.5) / 0.5
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3 * p * p)
    patches = np.ascontiguousarray(patches, dtype=np.float32)
    types = image_token_types(n_llm_h, n_llm_w)
    return PreparedImage(
        sha256=digest,
        patches=patches,
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
        types=types,
    )


class EmbedCache:
    """Small LRU cache mapping image sha256 -> (n_span, embeds_u16) so repeated images avoid re-running ViT."""

    def __init__(self, max_items: int = 8):
        self.max_items = max(0, max_items)
        self._items: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, sha256: str) -> np.ndarray | None:
        arr = self._items.get(sha256)
        if arr is not None:
            self._items.move_to_end(sha256)
        return arr

    def put(self, sha256: str, embeds: np.ndarray) -> None:
        if self.max_items <= 0:
            return
        self._items[sha256] = embeds
        self._items.move_to_end(sha256)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)


def spans_match_prefix(spans_a: tuple[tuple[int, int, str], ...],
                       spans_b: tuple[tuple[int, int, str], ...],
                       prefix_len: int) -> bool:
    """Return True iff every image span overlapping [0, prefix_len) is identical in both sequences."""
    a = tuple(s for s in spans_a if s[0] < prefix_len)
    b = tuple(s for s in spans_b if s[0] < prefix_len)
    if a != b:
        return False
    # Never match inside the middle of an image span
    return all(s[0] + s[1] <= prefix_len for s in a)
