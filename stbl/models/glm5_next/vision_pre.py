"""GLM-5.3-Flash's image preprocessing and image-token layout for the serve's image requests. The steps are the official
Glm5NextImageProcessor's (Transformers, image_processing_glm5_next.py, torchvision backend) with its arguments, so the pixels are
the official ones by construction. Decoding and the checks before it are stbl/vision_decode.py's (the official loader,
load_image_as_tensor: torchvision.io.decode_image(bytes, mode=RGB, apply_exif_orientation=True)).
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
torch and torchvision are imported on the first image only (libs: vision_decode.make_libs), CPU tensors only."""
import importlib.util
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(_HERE, os.pardir, os.pardir, "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)

raw_of, check, check_b64, header_size, structure, backend = _VD.raw_of, _VD.check, _VD.check_b64, _VD.header_size, _VD.structure, _VD.backend
MAX_B64 = _VD.MAX_B64
# The decoded image's pixels at most: the official processor scales any size down to its token budget, so this bounds the
# decode's memory only; Pillow's decompression-bomb limit (PIL.Image.MAX_IMAGE_PIXELS, 89,478,485), 6 bytes a pixel at most
MAX_PX = 1024 * 1024 * 1024 // 4 // 3
_LIBS = None


def libs():
    """the torchvision backend's libraries (vision_decode.make_libs), imported on the first image and kept"""
    global _LIBS
    if _LIBS is None:
        _LIBS = _VD.make_libs("torchvision")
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
        self.max_px = MAX_PX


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


def load(src, max_px=MAX_PX):
    """a data URL or bare base64 string -> uint8 [3][H][W], decoded as the official loader decodes it (vision_decode.load, the
    torchvision backend), after vision_decode's checks and, with max_px, at most max_px pixels and 6 max_px decoded bytes"""
    if backend() != "torchvision":
        raise ValueError("images: GLM-5.3-Flash takes the torchvision backend only (the official Glm5NextImageProcessor has no other)")
    if max_px is not None:
        size_of(raw_of(src), max_px)
    return _VD.load(src, None, libs, backend)


def size_of(raw, max_px=MAX_PX):
    """(width, height) of an image's bytes before decoding: vision_decode.check's checks, then at most max_px pixels and 6 max_px
    decoded bytes; ValueError, a 400"""
    w, h = check(raw)
    nbytes = structure(raw)[3]
    if max_px is not None and (w * h > max_px or nbytes > 6 * max_px):
        raise ValueError(f"image: {w} x {h} pixels ({nbytes} bytes decoded), over the {max_px} pixels taken")
    return w, h



def picture(raw, cfg):
    """the terminal's line for an image file's bytes (chat_cli.Pictures.take): (width, height, the canvas's width, height, image
    tokens), before decoding; ValueError, a 400"""
    w, h = size_of(raw, cfg.max_px)
    (th, tw), _ = layout(h, w, cfg)
    return w, h, tw, th, image_tokens((1, th // cfg.patch, tw // cfg.patch), cfg)


def pixel_values(img, cfg):
    """uint8 [3][H][W] -> (pixel_values fp32 [n][C T P P] exactly as the official processor gives them, (t, h, w) in patches)"""
    torch, _, _, tvF = libs()
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    (th, tw), (ch, cw) = layout(h, w, cfg)
    x = img[None]
    if (ch, cw) != (h, w):
        x = tvF.resize(x, [ch, cw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    x = tvF.pad(x, [0, 0, tw - cw, th - ch], fill=0)
    mean = torch.tensor(cfg.mean) * (1.0 / cfg.rescale)
    std = torch.tensor(cfg.std) * (1.0 / cfg.rescale)
    x = tvF.normalize(x.to(torch.float32), mean, std, inplace=True)
    B, C, H, W = x.shape
    gh, gw = H // P, W // P
    x = x.reshape(B, C, gh // M, M, P, gw // M, M, P).permute(0, 2, 5, 3, 6, 1, 4, 7)
    x = x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, T, -1, -1).reshape(B, gh * gw, C * T * P * P)
    return x[0], (1, gh, gw)


def patches(img, cfg):
    """uint8 [3][H][W] -> (BF16 bits [n][C T P P] as a numpy uint16 array, (t, h, w)): the model's pixel_values.type(BF16)"""
    torch = libs()[0]
    pv, grid = pixel_values(img, cfg)
    return pv.to(torch.bfloat16).view(torch.int16).numpy().view("uint16"), grid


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
