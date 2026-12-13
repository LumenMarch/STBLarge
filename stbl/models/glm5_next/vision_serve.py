"""GLM-5.3-Flash's images in serve.py: models/qwen4_exp/vision_serve.py's Images (preparation, the features' cache, the engine
set) on this model's parts. A copy of that module of its own, with its VP this model's vision_pre.py (the official
Glm5NextImageProcessor's steps), so every method it inherits prepares, counts and expands as this model does.
  parts      the template's (models/glm5_next/chat.py): a part of type image or image_url, in every message and tool response, in
             the order chat.encode renders them (tool responses in their calls' order); sources: data:image/... URLs or base64
             (stbl/vision_parts.py source_of: no network)
  tower      stbl_gv_open / stbl_gv_encode (vision.h: the same arguments as the Qwen tower's stbl_qv_open / stbl_qv_encode),
             features [t h w / merge^2][hidden_size]
  set        stbl_qv_mm_* with no positions of its own: the language model's positions are one per token (Glm5NextTextModel:
             position_ids = arange) and its forwards read only the features (prefill.cu, recipe.cu stbl_qv_mm_embed); rot 2,
             lh = lw = 0 fill the set's sizes
  load_env   STBL_GLM_IMAGES=1 at the load (serve.image_load_env): the tower's weights and its largest encode kept out of the
             expert cache (load.cu GlmRecipe::load_reserve_gib)
The draft head (mtp.cu) reads the token embedding at every position, an image's placeholders too, as vLLM's GLM MTP does (its
drafter takes no image features: Glm5NextMTP has no supports_multimodal_embeddings); drafts are verified, so this changes the
acceptance only."""
import importlib.util
import json
import os
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VP = _load("stbl_models_glm5_next_vision_pre", os.path.join(HERE, "vision_pre.py"))
CHAT = _load("stbl_models_glm5_next_chat_images", os.path.join(HERE, "chat.py"))
_Q = _load("stbl_models_glm5_next_qwen_images", os.path.join(HERE, os.pardir, "qwen4_exp", "vision_serve.py"))
_Q.VP = VP  # the copy's methods prepare, count and expand with this model's vision_pre
source_of = _Q.source_of


def is_image(item):
    """the template's test (visible_text): a mapping of type image or image_url"""
    return isinstance(item, dict) and item.get("type") in ("image", "image_url")


def sources(msgs):
    """the request's image sources in the order the template renders them"""
    seen = []
    CHAT.encode(msgs, seen=seen)
    return [source_of(it) for it in seen]


def missing(ckpt):
    """What the checkpoint lacks for images (config.json's vision_config and image_token_id, processor_config.json's
    image_processor), or None when it has them"""
    try:
        cfg = json.load(open(os.path.join(ckpt, "config.json")))
    except (OSError, ValueError):
        return "config.json"
    need = [k for k in ("vision_config", "image_token_id") if k not in cfg]
    try:
        if "image_processor" not in json.load(open(os.path.join(ckpt, "processor_config.json"))):
            need.append("processor_config.json image_processor")
    except (OSError, ValueError):
        need.append("processor_config.json")
    return ", ".join(need) or None


def image_config(ckpt):
    """the image processor's settings (processor_config.json) and the image token id, as Images and the terminal read them"""
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    return VP.Config(json.load(open(os.path.join(ckpt, "processor_config.json"))), cfg["image_token_id"])


def load_env(ckpt):
    return {"STBL_GLM_IMAGES": "1"}


class _Lib:
    """the engine library with the GLM tower's entries under the names the Qwen Images calls"""
    NAMES = {"stbl_qv_open": "stbl_gv_open", "stbl_qv_encode": "stbl_gv_encode"}

    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        return getattr(self._lib, self.NAMES.get(name, name))


class Images(_Q.Images):
    def __init__(self, ckpt, lib, m, max_bytes=2 << 30):
        tc = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
        self.cfg = image_config(ckpt)
        self.dim, self.hc = int(tc["hidden_size"]), int(tc["hc_mult"])
        self.rot, self.lh, self.lw = 2, 0, 0
        self.ckpt, self.lib, self.m = ckpt, _Lib(lib), m
        self.tower = None
        self.cache, self.cache_bytes, self.max_bytes = OrderedDict(), 0, max_bytes
        self.prepared = OrderedDict()
        self.used = False
        self.sig = False
