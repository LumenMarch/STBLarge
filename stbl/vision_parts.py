"""Image parts of chat messages, shared by the models' vision_serve.py: which parts are images (the Qwen chat templates' test), the data
URL / base64 source of one, and a request's sources in order. Image parts: {"type": "image_url", "image_url": {"url": ...}} (or the url
as a string), {"type": "image", "image": ...}, {"image": ...}, Anthropic's {"type": "image", "source": {"type": "base64",
"media_type": ..., "data": ...}}. Sources: data:image/... URLs or base64 (no network: an http(s) URL is refused where the source is
decoded). A model whose chat format orders or tests its parts otherwise keeps its own is_image / sources (models/qwen4_moe)."""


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
