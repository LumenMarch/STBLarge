"""Inkling 2 Small's image preprocessing and image-token layout for the serve's image requests, without PyTorch: Pillow decodes, numpy
does what the official Inkling2ImageProcessor does (Transformers 5.26.0 image_processing_inkling2.py _preprocess).
  decode       stbl/vision_decode.py's checks before decoding (format, size, frames, base64 bound); Pillow: Image.open, EXIF
               orientation (ImageOps.exif_transpose), RGB (the official loader's decode_image(mode=RGB, apply_exif_orientation=True):
               an alpha band dropped, not composited)
  pixels       no resize; padded on the right and at the bottom to whole cells of size x size pixels with -1 on the 0-255 scale;
               (x - 127.5) / 127.5 in fp32 (rescale 1/255 and mean / std 0.5 fused, as TorchvisionBackend.rescale_and_normalize);
               cut into one cell an image token in raster order: [rows cols][size][size][3]; kept as BF16 bits (the tower's
               pixel_values.to(bfloat16))
  tokens       the template's one <|unused_200054|> an image expanded to rows x cols of them (Inkling2Processor.replace_image_token);
               the language model has no rotary positions (a relative bias over distances), so there is no position index here
Pillow and numpy are imported on the first image only (libs()); nothing here runs on the GPU."""
import importlib.util
import io
import json
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(_HERE, os.pardir, os.pardir, "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)

check_b64, header_size, structure = _VD.check_b64, _VD.header_size, _VD.structure
MAX_B64 = _VD.MAX_B64
PIP_GROUP = "inkling-images"  # pyproject.toml's group with this model's image library (the refusal's install command)
IMAGE_TOKEN = "<|unused_200054|>"  # Inkling2Processor's image_token (the template writes it once an image)
DEFAULT_SIZE = 40  # Inkling2ImageProcessor.size's height and width when the checkpoint gives no processor settings
_LIBS = None


def backend():
    """the decoder: Pillow (the official processor's torchvision is not taken: no PyTorch here)"""
    return "pil"


def libs():
    """(PIL.Image, PIL.ImageOps, numpy), imported on the first image and kept: ValueError naming what is missing and the command
    that installs it"""
    global _LIBS
    if _LIBS is None:
        _LIBS = _VD.make_libs("pil", PIP_GROUP)
    return _LIBS


def settings(ckpt):
    """(the file, the image processor's settings) the official processor reads from the checkpoint: preprocessor_config.json, or
    processor_config.json's "image_processor"; (None, {}) when there is neither (the class's own defaults)"""
    for name in ("preprocessor_config.json", "processor_config.json"):
        p = os.path.join(ckpt, name)
        if os.path.isfile(p):
            d = json.load(open(p))
            if name == "processor_config.json":
                d = d.get("image_processor", {})
            return name, d
    return None, {}


def token_id(ckpt):
    """IMAGE_TOKEN's id in the checkpoint's tokenizer.json (Inkling2Processor: tokenizer.convert_tokens_to_ids(image_token))"""
    tj = json.load(open(os.path.join(ckpt, "tokenizer.json")))
    for t in tj.get("added_tokens", []):
        if t.get("content") == IMAGE_TOKEN:
            return int(t["id"])
    v = tj.get("model", {}).get("vocab", {})
    if isinstance(v, dict) and IMAGE_TOKEN in v:
        return int(v[IMAGE_TOKEN])
    raise KeyError(f"tokenizer.json has no {IMAGE_TOKEN}")


class Config:
    """the image processor's cell size (its size setting), its normalization (refused when not the class's: mean and std 0.5,
    rescale 1/255) and the image token id; max_px None: no bound before decoding beyond Pillow's (the memory an image takes is
    judged when it is prepared, stbl/vision_mem.py)"""

    def __init__(self, pre, image_token_id):
        s = pre.get("size") or {}
        self.h, self.w = int(s.get("height", DEFAULT_SIZE)), int(s.get("width", DEFAULT_SIZE))
        for k, want in (("image_mean", [0.5, 0.5, 0.5]), ("image_std", [0.5, 0.5, 0.5])):
            if k in pre and [float(v) for v in pre[k]] != want:
                raise ValueError(f"image processor {k} {pre[k]}: this preprocessing is written for {want}")
        if "rescale_factor" in pre and abs(float(pre["rescale_factor"]) - 1 / 255) > 1e-12:
            raise ValueError(f"image processor rescale_factor {pre['rescale_factor']}: this preprocessing is written for 1/255")
        for k in ("do_rescale", "do_normalize", "do_convert_rgb"):
            if pre.get(k) is False:
                raise ValueError(f"image processor {k} false: this preprocessing is written for true")
        self.image_token_id = int(image_token_id)
        self.cell = self.h * self.w * 3  # values of one image token's pixel_values
        self.max_px = None


def grid_of(height, width, cfg):
    """(1, rows, cols): Inkling2ImageProcessor._preprocess's image_grid_thw for an image of height x width"""
    return 1, math.ceil(height / cfg.h), math.ceil(width / cfg.w)


def image_tokens(grid, cfg=None):
    t, h, w = grid
    return t * h * w


def check(raw, max_px=None):
    """vision_decode.check_input on the Pillow decoder: the format, size and frames, Pillow's own pixel bound"""
    return _VD.check_input(raw, backend())


def raw_of(src, max_px=None):
    raw = _VD.raw_of(src, None)
    check(raw)
    return raw


def decode(raw):
    """bytes -> uint8 [H][W][3]: Pillow's open, EXIF orientation, RGB (ValueError: a 400)"""
    Image, ImageOps, np = libs()
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))
    except Exception as e:
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e


def load(src, max_px=None):
    """a data URL or bare base64 string -> uint8 [H][W][3], after raw_of's checks"""
    return decode(raw_of(src))


def picture(raw, cfg):
    """the terminal's line for an image file's bytes (chat_cli.Pictures.take): (width, height, the padded width, height, image
    tokens), before decoding; ValueError, a 400"""
    w, h = check(raw)
    g = grid_of(h, w, cfg)
    return w, h, g[2] * cfg.w, g[1] * cfg.h, image_tokens(g)


def bf16_bits(x):
    """fp32 numpy array -> its BF16 bits (round to nearest even; finite values only: the sum never passes 2^32), uint16"""
    np = libs()[2]
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def patches(img, cfg):
    """uint8 [H][W][3] -> (BF16 bits [rows cols][size size 3], (1, rows, cols)): Inkling2ImageProcessor._preprocess's pixel_values
    as the tower's pixel_values.to(bfloat16) rounds them"""
    np = libs()[2]
    H, W, C = img.shape
    g = grid_of(H, W, cfg)
    rows, cols = g[1], g[2]
    p = np.full((rows * cfg.h, cols * cfg.w, C), -1.0, np.float32)
    p[:H, :W] = img
    p -= np.float32(127.5)
    p /= np.float32(127.5)
    p = p.reshape(rows, cfg.h, cols, cfg.w, C).transpose(0, 2, 1, 3, 4).reshape(rows * cols, cfg.cell)
    return np.ascontiguousarray(bf16_bits(p)), g


def expand(ids, grids, cfg):
    """each image token id (one an image, in order) -> image_tokens(grid) of them; types 1 on those"""
    out, types, k = [], [], 0
    for i in ids:
        if i == cfg.image_token_id:
            if k >= len(grids):
                raise ValueError("image: more image placeholders than images")
            n = image_tokens(grids[k])
            out += [i] * n
            types += [1] * n
            k += 1
        else:
            out.append(i)
            types.append(0)
    if k != len(grids):
        raise ValueError("image: fewer image placeholders than images")
    return out, types
