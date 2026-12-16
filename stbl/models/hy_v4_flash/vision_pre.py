"""Hy4-flash's image preprocessing and image-token layout for the serve's image requests, with Pillow and NumPy only (no torch).
The steps are the official HYV4FlashImageProcessor's (Transformers 5.24.0.dev0, image_processing_hy_v4_flash.py; the Pillow
backend image_processing_pil_hy_v4_flash.py) with its arguments; each value is the one the official backend computes, bit for bit.
Decoding, the checks before it and the backend switch (STBL_IMAGE_BACKEND) are stbl/vision_decode.py's: the official loaders'
pixels (torchvision's decode_image(bytes, mode=RGB, apply_exif_orientation=True), with Pillow; the Pillow backend's load_image).
  smart_resize the target size (smart_resize 58-84: Qwen2-VL's formula, factor = patch x merge; Python's round, half to even)
  resize       always BICUBIC, whatever processor_config.json's resample says (HYV4FlashImageProcessor.resize 147-174: the
               reference processor never used it); torchvision: tvF.resize(uint8, [h, w], BICUBIC, antialias=True) on the CPU, as
               stbl/vision_np.py resize_bicubic_aa computes it
  normalize    torchvision: x.to(float32), tvF.normalize with mean = torch.tensor(image_mean) * (1 / rescale_factor), std the same
               (image_processing_backends.py rescale_and_normalize: the rescale fused; vision_np.normalize); Pillow: as qwen4_exp's
               pixel_values_pil
  patches      patchify 176-209: the patches in plain row-major order (rows of the grid, then columns: permute 0 2 3 5 6 1 4 7,
               unlike Qwen's merge-block order), then .to(BF16) as the model's pixel_values.type(BF16)
  tokens       each image's <|hy_image pad|> id (the chat template's image_start pad end) expanded to (h / merge)(w / merge + 1)
               of them: one more per merged row, the tower's row-end feature (HYV4FlashProcessor.replace_image_token and
               _num_frame_tokens); the language model's 3-D positions are the engine's (stbl_qv_mm_add with lh, lw from
               mrope_section), so there is no position index here
Pillow is imported on the first image only (libs())."""
import importlib.util
import math
import os

_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)

backend, MAX_B64, check_b64, header_size, structure = _VD.backend, _VD.MAX_B64, _VD.check_b64, _VD.header_size, _VD.structure  # stbl/vision_decode.py (raw_of, check: this file's)

_spec = importlib.util.spec_from_file_location("stbl_vision_np", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vision_np.py"))
VN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(VN)  # stbl/vision_np.py: torch's resize, normalize and BF16 in NumPy

_LIBS = None
PIP_GROUP = "hy4-images"  # pyproject.toml's group with this model's image libraries (the refusal's install command)


def libs():
    """the backend's libraries (vision_decode.make_libs), imported on the first image and kept for that backend"""
    global _LIBS
    b = backend()
    if _LIBS is None or _LIBS[0] != b:
        _LIBS = (b, _VD.make_libs(b, PIP_GROUP))
    return _LIBS[1]


def smart_resize(height, width, factor, min_px, max_px):
    """image_processing_hy_v4_flash.py smart_resize 58-84: both sides multiples of factor, the area within [min_px, max_px], the
    aspect kept as near as may be"""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"image: aspect ratio {max(height, width) / min(height, width)} over 200")
    hb, wb = round(height / factor) * factor, round(width / factor) * factor
    if hb * wb > max_px:
        beta = math.sqrt((height * width) / max_px)
        hb = max(factor, math.floor(height / beta / factor) * factor)
        wb = max(factor, math.floor(width / beta / factor) * factor)
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (height * width))
        hb = math.ceil(height * beta / factor) * factor
        wb = math.ceil(width * beta / factor) * factor
    return hb, wb


def bf16_bits(x, np):
    """fp32 -> BF16 bits (numpy uint16), rounded to nearest, ties to even, as torch's .to(bfloat16) rounds a finite value"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


class Config:
    """the image processor's settings (processor_config.json "image_processor") and the model's image token id"""

    def __init__(self, pre, image_token_id):
        pre = pre.get("image_processor", pre)
        size = pre.get("size", {})
        self.min_px, self.max_px = int(size.get("shortest_edge", pre.get("min_pixels"))), int(size.get("longest_edge", pre.get("max_pixels")))
        self.patch, self.tpatch, self.merge = int(pre["patch_size"]), int(pre["temporal_patch_size"]), int(pre["merge_size"])
        self.mean, self.std = list(pre["image_mean"]), list(pre["image_std"])
        self.rescale = float(pre.get("rescale_factor", 1 / 255))
        self.image_token_id = int(image_token_id)


def check(raw, max_px=None):
    """vision_decode.check_input on this backend: the format, size and frames, and the official loader's bound (Pillow's on pil,
    none on torchvision). max_px (the processor's longest_edge, max_pixels 4,194,304, what the model gets at most) is not an input
    bound: smart_resize scales a larger image down to it (image_processing_hy_v4_flash.py 76-79; a 4092 x 4096 picture reaches the
    model as 2048 x 2016); the memory it takes is judged when it is prepared (vision_mem.py)"""
    return _VD.check_input(raw, backend())


def raw_of(src, max_px=None):
    """vision_decode.raw_of's source rules and base64 bound, then check (this file's) on the bytes"""
    raw = _VD.raw_of(src, None)
    check(raw)
    return raw


def load(src, max_px=None):
    """a data URL or bare base64 string -> uint8 [3][H][W] as the backend's official loader decodes it (vision_decode.load), after
    this file's check: an image larger than the processor gives the model is taken and resized, as the official one is"""
    raw_of(src)
    return _VD.load(src, None, libs, backend)


def _patchify(x, P, M, T):
    """[C][H][W] -> ([gh gw][C T P P], gh, gw): rows of the grid, then columns, each patch C, T, P, P (patchify 176-209: permute
    0 2 3 5 6 1 4 7 of [1][C][gh / M][M][P][gw / M][M][P])"""
    np = libs()[2]
    C, H, W = x.shape
    gh, gw = H // P, W // P
    y = np.transpose(np.asarray(x, dtype=np.float32).reshape(C, gh // M, M, P, gw // M, M, P), (1, 2, 4, 5, 0, 3, 6))
    y = np.broadcast_to(y[:, :, :, :, :, None, :, :], (*y.shape[:5], T, *y.shape[5:]))
    return y.reshape(gh * gw, C * T * P * P), gh, gw


def pixel_values(img, cfg):
    """uint8 [3][H][W] -> (pixel_values fp32 [n][C T P P] exactly as the official processor gives them, (t, h, w) in patches)"""
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    nh, nw = smart_resize(h, w, P * M, cfg.min_px, cfg.max_px)
    x = VN.normalize(VN.resize_bicubic_aa(img, nh, nw), cfg.mean, cfg.std, cfg.rescale)
    pv, gh, gw = _patchify(x, P, M, T)
    return pv, (1, gh, gw)


def pixel_values_pil(img, cfg):
    """uint8 [3][H][W] (numpy) -> (pixel_values fp32 [n][C T P P] as the Pillow backend gives them, (t, h, w)):
    HYV4FlashImageProcessorPil._preprocess (image_processing_pil_hy_v4_flash.py: resize = image_transforms.py resize, PIL
    resize((w, h), BICUBIC, reducing_gap=None); rescale in float64 then float32; normalize (x - mean) / std in float32; patchify)"""
    Image, _, np = libs()
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    nh, nw = smart_resize(h, w, P * M, cfg.min_px, cfg.max_px)
    x = np.array(Image.fromarray(np.ascontiguousarray(np.moveaxis(img, 0, -1))).resize((nw, nh), resample=Image.Resampling.BICUBIC,
                                                                                       reducing_gap=None))
    x = (np.moveaxis(x, -1, 0).astype(np.float64) * cfg.rescale).astype(np.float32)
    mean, std = np.array(cfg.mean, dtype=np.float32), np.array(cfg.std, dtype=np.float32)
    x = ((x.T - mean) / std).T
    pv, gh, gw = _patchify(x, P, M, T)
    return pv, (1, gh, gw)


def patches(img, cfg):
    """uint8 [3][H][W] -> (BF16 bits [n][C T P P] as a numpy uint16 array, (t, h, w)): the model's pixel_values.type(BF16); on the
    torchvision backend computed from the resized uint8 image (vision_np.patches_bf16: pixel_values' values, rounded, laid out
    as _patchify lays them, row by row)"""
    if backend() == "pil":
        pv, grid = pixel_values_pil(img, cfg)
        return VN.bf16_bits(pv), grid
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    nh, nw = smart_resize(*img.shape[-2:], P * M, cfg.min_px, cfg.max_px)
    x = VN.resize_bicubic_aa(img, nh, nw)
    return VN.patches_bf16(x, cfg.mean, cfg.std, cfg.rescale, P, M, T, rows=True), (1, nh // P, nw // P)


def image_tokens(grid, cfg):
    """(h / merge)(w / merge + 1) per frame: one row-end token per merged row (HYV4FlashProcessor._num_frame_tokens)"""
    t, h, w = grid
    return t * (h // cfg.merge) * (w // cfg.merge + 1)


def expand(ids, grids, cfg):
    """each <|hy_image pad|> id (one per image, in order) -> image_tokens(grid) of them; mm_token_type_ids 1 on those"""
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
