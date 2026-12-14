"""GLM-5.3-Flash's image preprocessing and image-token layout for the serve's image requests, with Pillow and NumPy only (no torch).
The steps are the official Glm5NextImageProcessor's (Transformers, image_processing_glm5_next.py, torchvision backend) with its
arguments; each value is the one torch / torchvision computes, bit for bit (stbl/vision_np.py). Decoding and the checks before it
are stbl/vision_decode.py's (the official loader's pixels, load_image_as_tensor: torchvision.io.decode_image(bytes, mode=RGB,
apply_exif_orientation=True), with Pillow).
  smart_resize the aligned canvas (smart_resize 59-120): both sides multiples of factor = patch x merge, two frames' pixels within
               [min_image_tokens, max_image_tokens] x temporal x factor^2; over the budget a binary search on the height
  resize       the content inside the canvas (Glm5NextImageProcessor.resize 148-183): scaled by min(canvas / size), never up
               unless the image is under the token minimum; resized (torchvision BICUBIC, antialias, uint8) only when the content
               size differs from the image's; then padded on the right and at the bottom with 0 (tvF.pad, still uint8), so the
               padding is normalized with the image (a padded pixel is (0 - mean x 255) / (std x 255))
  normalize    x.to(float32), tvF.normalize with mean = torch.tensor(image_mean) * (1.0 / rescale_factor), std the same
               (image_processing_backends.py rescale_and_normalize: the rescale fused into the normalization)
  patches      patchify's reshape / permute / expand (patchify 185-215, the merge order), then .to(BF16) as the model's
               pixel_values.type(BF16)
  tokens       each <|image|> id expanded to t h w / merge^2 of them (Glm5NextProcessor.replace_image_token); the language
               model's positions are one per token (Glm5NextTextModel: position_ids = arange), so there is no position index here
Pillow is imported on the first image only (libs: vision_decode.make_libs)."""
import importlib.util
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(_HERE, os.pardir, os.pardir, "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)

check_b64, header_size, structure, backend = _VD.check_b64, _VD.header_size, _VD.structure, _VD.backend
MAX_B64 = _VD.MAX_B64
_spec = importlib.util.spec_from_file_location("stbl_vision_np", os.path.join(_HERE, os.pardir, os.pardir, "vision_np.py"))
VN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VN)  # stbl/vision_np.py: torch's resize, normalize and BF16 in NumPy
PIP_GROUP = "glm-images"  # pyproject.toml's group with this model's image libraries (the refusal's install command)
_LIBS = None


def libs():
    """the torchvision backend's libraries (vision_decode.make_libs), imported on the first image and kept"""
    global _LIBS
    if _LIBS is None:
        _LIBS = _VD.make_libs("torchvision", PIP_GROUP)
    return _LIBS


class Config:
    """the image processor's settings (processor_config.json "image_processor") and the model's image token id"""

    def __init__(self, pre, image_token_id):
        pre = pre.get("image_processor", pre)
        self.patch, self.tpatch, self.merge = int(pre["patch_size"]), int(pre["temporal_patch_size"]), int(pre["merge_size"])
        self.expand_factor = int(pre.get("patch_expand_factor", 1))
        self.min_tokens, self.max_tokens = int(pre["min_image_tokens"]), int(pre["max_image_tokens"])
        self.mean, self.std = list(pre["image_mean"]), list(pre["image_std"])
        self.rescale = float(pre.get("rescale_factor", 1 / 255))
        self.image_token_id = int(image_token_id)
        self.factor = self.patch * self.merge * self.expand_factor
        self.max_px = None  # no bound before decoding: the official processor resizes any size down to its token budget


def smart_resize(num_frames, height, width, temporal_factor, factor, min_tokens, max_tokens):
    """image_processing_glm5_next.py smart_resize: the aligned (height, width) of the canvas"""
    per_token = temporal_factor * factor ** 2
    min_px, max_px = min_tokens * per_token, max_tokens * per_token

    def align(v):
        return math.ceil(v / factor) * factor

    def fit(frames):
        if max_px < frames * factor ** 2:
            raise ValueError(f"image: max_image_tokens {max_tokens} is under one aligned patch")
        low, high, best = 1, height, (factor, factor)
        while low <= high:
            ch = (low + high) // 2
            cw = max(1, math.floor(width * ch / height))
            hh, ww = align(ch), align(cw)
            if frames * hh * ww <= max_px:
                best, low = (hh, ww), ch + 1
            else:
                high = ch - 1
        return best

    frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    h, w = align(height), align(width)
    if frames * h * w < min_px:
        scale = math.sqrt(min_px / (num_frames * height * width))
        h, w = align(max(1, math.ceil(height * scale))), align(max(1, math.ceil(width * scale)))
    if frames * h * w > max_px:
        h, w = fit(frames)
    return h, w


def layout(height, width, cfg):
    """((canvas h, w), (content h, w)) of an image of height x width: Glm5NextImageProcessor.resize's sizes"""
    T, f = cfg.tpatch, cfg.factor
    th, tw = smart_resize(T, height, width, T, f, cfg.min_tokens, cfg.max_tokens)
    scale = min(th / height, tw / width)
    if T * height * width >= T * f ** 2 * cfg.min_tokens:
        scale = min(1.0, scale)
    ch = max(1, min(th, math.floor(height * scale)))
    cw = max(1, min(tw, math.floor(width * scale)))
    return (th, tw), (ch, cw)


def check(raw, max_px=None):
    """vision_decode.check_input on the torchvision backend: the format, size and frames; no pixel bound (the official
    processor resizes a larger image down to its token budget; the memory an image takes is judged when it is prepared,
    vision_mem.py). max_px: not used (an input bound is not the processor's)"""
    return _VD.check_input(raw, "torchvision")


def raw_of(src, max_px=None):
    """vision_decode.raw_of's source rules and base64 bound, then check on the bytes"""
    raw = _VD.raw_of(src, None)
    check(raw)
    return raw


def load(src, max_px=None):
    """a data URL or bare base64 string -> uint8 [3][H][W], decoded as the official loader decodes it (vision_decode.load, the
    torchvision backend), after raw_of's checks"""
    if backend() != "torchvision":
        raise ValueError("images: GLM-5.3-Flash takes the torchvision backend only (the official Glm5NextImageProcessor has no other)")
    raw_of(src)
    return _VD.load(src, None, libs, backend)


def picture(raw, cfg):
    """the terminal's line for an image file's bytes (chat_cli.Pictures.take): (width, height, the canvas's width, height, image
    tokens), before decoding; ValueError, a 400"""
    w, h = check(raw)
    (th, tw), _ = layout(h, w, cfg)
    return w, h, tw, th, image_tokens((1, th // cfg.patch, tw // cfg.patch), cfg)


def pixel_values(img, cfg):
    """uint8 [3][H][W] -> (pixel_values fp32 [n][C T P P] exactly as the official processor gives them, (t, h, w) in patches)"""
    np = libs()[2]
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    (th, tw), (ch, cw) = layout(h, w, cfg)
    x = img if (ch, cw) == (h, w) else VN.resize_bicubic_aa(img, ch, cw)
    x = np.pad(x, ((0, 0), (0, th - ch), (0, tw - cw)))  # tvF.pad(fill=0) on the uint8 image: right and bottom
    x = VN.normalize(x, cfg.mean, cfg.std, cfg.rescale)
    C, H, W = x.shape
    gh, gw = H // P, W // P
    x = np.transpose(x.reshape(C, gh // M, M, P, gw // M, M, P), (1, 4, 2, 5, 0, 3, 6))
    x = np.broadcast_to(x[:, :, :, :, :, None, :, :], (*x.shape[:5], T, *x.shape[5:]))
    return x.reshape(gh * gw, C * T * P * P), (1, gh, gw)


def patches(img, cfg):
    """uint8 [3][H][W] -> (BF16 bits [n][C T P P] as a numpy uint16 array, (t, h, w)): the model's pixel_values.type(BF16),
    computed from the resized uint8 image (vision_np.patches_bf16: pixel_values' values, the padding included, rounded, laid out)"""
    h, w = img.shape[-2:]
    (th, tw), (ch, cw) = layout(h, w, cfg)
    x = img if (ch, cw) == (h, w) else VN.resize_bicubic_aa(img, ch, cw)
    return VN.patches_bf16(x, cfg.mean, cfg.std, cfg.rescale, cfg.patch, cfg.merge, cfg.tpatch, rows=False, pad_to=(th, tw)), \
        (1, th // cfg.patch, tw // cfg.patch)


def image_tokens(grid, cfg):
    t, h, w = grid
    return t * h * w // (cfg.merge * cfg.merge)


def expand(ids, grids, cfg):
    """each <|image|> id (one per image, in order) -> image_tokens(grid) of them; types 1 on those"""
    out, types, k = [], [], 0
    for i in ids:
        if i == cfg.image_token_id:
            if k >= len(grids):
                raise ValueError("image: more image placeholders than images")
            n = image_tokens(grids[k], cfg)
            out += [i] * n
            types += [1] * n
            k += 1
        else:
            out.append(i)
            types.append(0)
    if k != len(grids):
        raise ValueError("image: fewer image placeholders than images")
    return out, types
