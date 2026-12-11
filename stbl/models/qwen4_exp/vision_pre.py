"""Qwen4Exp's image preprocessing and image-token layout for the serve's image requests. The preprocessing calls the very library
functions the official processor calls (Transformers 5.26.0.dev0), with its arguments, so the pixels are the official ones by
construction. The official processor has two backends; STBL_IMAGE_BACKEND picks one (backend()):
  torchvision  (the default) Qwen2VLImageProcessor, the official default with torchvision installed: the steps below
  pil          Qwen2VLImageProcessorPil, the official one without torchvision: Pillow and NumPy (load_pil, pixel_values_pil)
The checks before decoding (raw_of, check) are the same for both. Each backend gives the official processor's pixel values on
that backend, bit for bit. The two backends' values differ from each other: the bicubic resize (torch's int16 weights, Pillow's
22-bit ones) and transparent colors (the Pillow backend composites them on white).
  load         a data URL / base64 string -> torchvision.io.decode_image(bytes, mode=RGB, apply_exif_orientation=True), uint8 [3][H][W]
               (image_utils.py load_image_as_tensor 520-575; torchcodec is not used: the official environment has none);
               refused (ValueError, a 400): what the decoder rejects, and what it returns as something other than one uint8
               RGB image (16-bit PNG -> uint16, animated GIF -> several frames: the official pipeline would not give an ordinary image);
               before decoding (check), from the file's structure: its size, its frames (an animation is refused there, before the
               decoder allocates every frame) and the bytes the decoder would allocate
  smart_resize the target size (image_processing_qwen2_vl.py smart_resize 63-88; an integer / float formula of the sizes)
  resize       torchvision.transforms.v2.functional.resize(uint8, [h, w], BICUBIC, antialias=True) on the CPU
               (image_processing_backends.py resize 234-287 with PILImageResampling.BICUBIC through pil_torch_interpolation_mapping)
  normalize    x.to(float32), then tvF.normalize with mean = std = torch.tensor([0.5] * 3) * (1.0 / (1 / 255))
               (image_processing_backends.py 317-367: the rescale fused into the normalization)
  patches      patchify's reshape / permute / expand (image_processing_qwen2_vl.py 177-210), then .to(BF16) as the model's
               pixel_values.type(BF16); returned as BF16 bits
  tokens       <|image_pad|> expanded to t h w / m^2 ids (processing_qwen3_vl.py replace_image_token), mm_token_type_ids 1 there
  rope_index   the 3-axis positions of the language model and the delta after the last image (modeling_qwen4_exp.py get_rope_index)
The image libraries (torch and torchvision, or Pillow) are needed only here and only for images: they are imported on the first
image request (a text-only serve never imports them), and only CPU tensors are made, so no CUDA context is created (decode_image
and resize run their CPU ops for CPU inputs: torchvision io/image.py 416-470, transforms/v2/functional/_geometry.py 285-362)."""
import base64
import io
import math
import os


class Config:
    """the processor's sizes (preprocessor_config.json) and the model's image token id"""

    def __init__(self, pre, image_token_id):
        size = pre.get("size", {})
        self.min_px, self.max_px = int(size["shortest_edge"]), int(size["longest_edge"])
        self.patch, self.tpatch, self.merge = int(pre["patch_size"]), int(pre["temporal_patch_size"]), int(pre["merge_size"])
        self.mean, self.std = list(pre.get("image_mean", [0.5] * 3)), list(pre.get("image_std", [0.5] * 3))
        self.rescale = float(pre.get("rescale_factor", 1 / 255))
        self.image_token_id = int(image_token_id)


_LIBS = None
BACKENDS = ("torchvision", "pil")  # the official processor's backend names


def backend():
    """the image backend: STBL_IMAGE_BACKEND, torchvision (the default) or pil (ValueError for another value)"""
    b = os.environ.get("STBL_IMAGE_BACKEND") or "torchvision"
    if b not in BACKENDS:
        raise ValueError(f"images: STBL_IMAGE_BACKEND={b!r} is not one of {', '.join(BACKENDS)}")
    return b


def libs():
    """the backend's libraries, imported on the first image (ValueError naming what is missing): torchvision -> torch,
    torchvision's decode_image / ImageReadMode / functional; pil -> PIL.Image, PIL.ImageOps, numpy"""
    global _LIBS
    b = backend()
    if _LIBS is None or _LIBS[0] != b:
        missing = []
        if b == "pil":
            try:
                import numpy as np
                from PIL import Image, ImageOps
            except ImportError:
                raise ValueError("images need Pillow (the serve runs text-only without it)") from None
            _LIBS = (b, (Image, ImageOps, np))
            return _LIBS[1]
        try:
            import torch
        except ImportError:
            missing.append("torch")
        try:
            from torchvision.io import ImageReadMode, decode_image
            from torchvision.transforms.v2 import functional as tvF
        except ImportError:
            missing.append("torchvision")
        if missing:
            raise ValueError("images need " + " and ".join(missing) + " (the serve runs text-only without them)")
        torch.set_num_threads(2)  # the CPU ops of a resize hold the engine's lock: not every core (each output value on its own: the same values)
        _LIBS = (b, (torch, decode_image, ImageReadMode, tvF))
    return _LIBS[1]


MAX_B64 = 32 << 20  # characters of one image's base64
MAX_FRAMES = 1  # frames of an image: an animated GIF or WebP is refused before it is decoded


def _gif(b):
    """(width, height, frames, the decoder's bytes) of a GIF from its block structure, nothing decompressed (the blocks giflib's
    DGifSlurp reads, each skipped by its lengths), taken only where torchvision's decode_gif stays inside its memory: it sizes
    its output by the logical screen widened to the first frame, then writes each frame at its offset and reads each pixel's
    color from the table by its index with no bounds check. So refused: a frame not inside the logical screen; no color
    table; a background color past the table; an LZW code size outside 2..8; blocks past the end; any other block. (A pixel
    index past a small table: load pads the tables to 256 entries first, _gif_tables.) The bytes: each frame's index raster,
    and the output, frames x 3 x the size."""
    bad = ValueError("image: a GIF whose blocks do not read as one (cannot decode)")
    sw, sh = int.from_bytes(b[6:8], "little"), int.from_bytes(b[8:10], "little")
    gcolors = 2 << (b[10] & 7) if b[10] & 0x80 else 0
    if gcolors and b[11] >= gcolors:
        raise bad
    i = 13 + 3 * gcolors
    frames, raster = [], 0
    while True:
        if i >= len(b):
            raise bad
        if b[i] == 0x3B:
            break
        if b[i] == 0x21 and i + 2 <= len(b):  # an extension: label, then sub-blocks
            i += 2
        elif b[i] == 0x2C and i + 10 <= len(b):  # a frame: its descriptor, local table, LZW code size, then sub-blocks
            fx, fy, fw, fh = (int.from_bytes(b[i + k:i + k + 2], "little") for k in (1, 3, 5, 7))
            colors = 2 << (b[i + 9] & 7) if b[i + 9] & 0x80 else gcolors
            i += 10 + (3 * colors if b[i + 9] & 0x80 else 0)
            if fx + fw > sw or fy + fh > sh:
                raise ValueError(f"image: a GIF frame of {fw} x {fh} at ({fx}, {fy}) outside its {sw} x {sh} canvas")
            if not colors or i >= len(b) or not 2 <= b[i] <= 8:
                raise bad
            frames.append((fx, fy, fw, fh))
            raster += fw * fh
            i += 1
        else:
            raise bad
        while i < len(b) and b[i]:
            i += 1 + b[i]
        if i >= len(b):
            raise bad
        i += 1
    if not frames:
        raise bad
    return sw, sh, len(frames), raster + len(frames) * 3 * sw * sh


def _gif_tables(b):
    """a GIF that check took, its global and local color tables padded with black to 256 entries and their size fields set to
    match. giflib allocates each table at the size its field gives and decode_gif looks a pixel's color up by its index; an
    index is an LZW code below 2^8 (code size <= 8, check), so it falls inside a table of 256, and an image whose indices are
    inside its own table decodes to the same pixels"""
    spots, i = [], 13  # (the size field's offset, the table's end, its colors)
    if b[10] & 0x80:
        i += 3 * (2 << (b[10] & 7))
        spots.append((10, i, 2 << (b[10] & 7)))
    while b[i] != 0x3B:
        if b[i] == 0x2C:
            n = 2 << (b[i + 9] & 7) if b[i + 9] & 0x80 else 0
            if n:
                spots.append((i + 9, i + 10 + 3 * n, n))
            i += 11 + 3 * n
        else:
            i += 2
        while b[i]:
            i += 1 + b[i]
        i += 1
    out = bytearray(b)
    for at, end, n in reversed(spots):
        out[at] |= 7
        out[end:end] = bytes(3 * (256 - n))
    return bytes(out)


def _png(b):
    """(width, height, 1, bytes) of a PNG from IHDR: the decoder's output is 3 channels of 1 byte, or of 2 at bit depth 16. An
    APNG is one image too: decode_png reads the default image (IDAT) and skips the animation's chunks, as the official
    processor's decode does"""
    w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
    if b[8:12] != b"\x00\x00\x00\x0d" or b[24] not in {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}.get(b[25], ()):
        raise ValueError("image: a PNG header (IHDR) the format does not have (cannot decode)")
    return w, h, 1, w * h * 3 * (2 if b[24] == 16 else 1)


def _webp(b):
    """(width, height, frames, bytes) of a WebP: VP8 / VP8L's size, or VP8X's canvas (its animation flag: the ANMF chunks are
    the frames)"""
    kind, w, h, frames = b[12:16], 0, 0, 1
    if kind == b"VP8 " and b[23:26] == b"\x9d\x01\x2a":
        w, h = int.from_bytes(b[26:28], "little") & 0x3FFF, int.from_bytes(b[28:30], "little") & 0x3FFF
    elif kind == b"VP8L" and b[20] == 0x2F:
        v = int.from_bytes(b[21:25], "little")
        w, h = (v & 0x3FFF) + 1, ((v >> 14) & 0x3FFF) + 1
    elif kind == b"VP8X":
        w, h = int.from_bytes(b[24:27], "little") + 1, int.from_bytes(b[27:30], "little") + 1
        if b[20] & 0x02:
            frames, i = 0, 12
            while i + 8 <= len(b):
                frames += b[i:i + 4] == b"ANMF"
                i += 8 + (int.from_bytes(b[i + 4:i + 8], "little") + 1) // 2 * 2
            frames = max(frames, 1)  # flagged with one frame or none: decode_image refuses it itself, before allocating
    else:
        raise ValueError("image: not a PNG, JPEG, GIF or WebP whose size its header gives")
    return w, h, frames, frames * 3 * w * h


def _jpeg(b):
    """(width, height, 1, bytes) of a JPEG: its markers walked by their lengths from SOI to the first frame header (SOF), past
    any amount of metadata (EXIF, XMP, ICC)"""
    i = 2
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            break
        m = b[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m in (0xD9, 0xDA):
            break
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and i + 9 <= len(b):
            w, h = int.from_bytes(b[i + 7:i + 9], "big"), int.from_bytes(b[i + 5:i + 7], "big")
            return w, h, 1, 3 * w * h
        i += 2 + int.from_bytes(b[i + 2:i + 4], "big")
    raise ValueError("image: not a PNG, JPEG, GIF or WebP whose size its header gives")


def structure(raw):
    """(width, height, frames, bytes) of a PNG, JPEG, GIF or WebP before anything is decoded: the size decode_image gives, the
    frames it would decode, the bytes it would allocate; ValueError for another format or one that does not parse"""
    b = raw if isinstance(raw, bytes) else bytes(raw)
    if b[:8] == b"\x89PNG\r\n\x1a\n" and b[12:16] == b"IHDR" and len(b) >= 33:
        return _png(b)
    if b[:6] in (b"GIF87a", b"GIF89a") and len(b) >= 13:
        return _gif(b)
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP" and len(b) >= 30:
        return _webp(b)
    if b[:2] == b"\xff\xd8":
        return _jpeg(b)
    raise ValueError("image: not a PNG, JPEG, GIF or WebP whose size its header gives")


def header_size(raw):
    """(width, height) the decoder gives the image (structure)"""
    return structure(raw)[:2]


def check_b64(n):
    """n characters of base64 within MAX_B64 (ValueError, a 400)"""
    if n > MAX_B64:
        raise ValueError(f"image: {n} characters of base64, over the {MAX_B64} taken")


def check(raw, max_px=None):
    """(width, height) of an image's bytes before anything is decoded: not empty, a structure that gives the size (structure),
    one frame, and with max_px width x height at most max_px and the decoder's bytes at most those of the largest image it may
    give (max_px pixels, 3 channels of 2 bytes: a 16-bit one); ValueError, a 400"""
    if not raw:
        raise ValueError("image: empty")
    w, h, frames, nbytes = structure(raw)
    if w <= 0 or h <= 0:
        raise ValueError(f"image: its header gives {w} x {h} pixels")
    if frames > MAX_FRAMES:  # the words decode_image's result would get (load), said before it allocates the frames
        shape = f"torch.uint8 ({frames}, 3, {h}, {w})" if raw[:3] == b"GIF" else f"an animation of {frames} frames"
        raise ValueError(f"image: decodes to {shape} (16-bit or animated images are not taken)")
    if max_px is not None and w * h > max_px:
        raise ValueError(f"image: {w} x {h} = {w * h} pixels, over the {max_px} the image processor gives the model at most")
    if max_px is not None and nbytes > 6 * max_px:
        raise ValueError(f"image: decoding it takes {nbytes} bytes, over the {6 * max_px} of the largest image taken")
    return w, h


def raw_of(src, max_px=None):
    """the bytes of a data URL or bare base64 string, checked before decoding: at most MAX_B64 characters of base64, and check
    (with max_px: the processor's longest_edge, the largest image it gives the model); ValueError (a 400) naming no content
    of the request"""
    if src.startswith("data:image/"):
        src = src.partition(",")[2]
        if not src:
            raise ValueError("image: a data URL without its base64 part (data:image/...;base64,<data>)")
    elif src.startswith("data:") or src.startswith("http://") or src.startswith("https://"):
        raise ValueError("image: only data:image/... URLs or base64 are taken (the server fetches no URL: send the image inline)")
    check_b64(len(src))
    try:
        raw = base64.decodebytes(src.encode())
    except Exception as e:
        raise ValueError(f"image: not base64 ({type(e).__name__})") from e
    check(raw, max_px)
    return raw


def load(src, max_px=None):
    """a data URL or bare base64 string -> uint8 [3][H][W] as the backend's official loader decodes it, after raw_of's checks:
    torchvision load_image_as_tensor (a torch tensor), pil load_pil (a numpy array)"""
    raw = raw_of(src, max_px)
    if backend() == "pil":
        return load_pil(raw)
    if raw[:3] == b"GIF":
        raw = _gif_tables(raw)
    torch, decode_image, ImageReadMode, _ = libs()
    try:
        img = decode_image(torch.frombuffer(bytearray(raw), dtype=torch.uint8), mode=ImageReadMode.RGB, apply_exif_orientation=True)
    except Exception as e:
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e
    if img.dtype != torch.uint8 or img.dim() != 3 or img.shape[0] != 3:
        raise ValueError(f"image: decodes to {img.dtype} {tuple(img.shape)} (16-bit or animated images are not taken)")
    return img


def load_pil(raw):
    """bytes -> uint8 [3][H][W] as the pil backend has them: image_utils.py load_image 474-516 (PIL.Image.open,
    ImageOps.exif_transpose, convert("RGB")), then PilBackend.process_image's convert_to_rgb (image_processing_backends.py
    462-505, image_transforms.py convert_to_rgb 759-790: an image still with alpha bands or a transparency entry is composited
    onto white) and its move of the channels first"""
    Image, ImageOps, np = libs()
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        if "A" in im.getbands() or im.info.get("transparency") is not None:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
        else:
            im = im.convert("RGB")
        return np.moveaxis(np.array(im), -1, 0)
    except Exception as e:
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e


def pixel_values_pil(img, cfg):
    """uint8 [3][H][W] -> (pixel_values fp32 [n][C T P P] as the pil backend gives them, (t, h, w) in patches):
    Qwen2VLImageProcessorPil._preprocess (image_processing_pil_qwen2_vl.py 209-258): resize = smart_resize, then
    image_transforms.py resize 316-386 (to_pil_image, PIL resize((w, h), BICUBIC, reducing_gap=None), back to channels first);
    rescale 92-129 (float64 x rescale_factor, then float32); normalize 387-447 ((x - mean) / std in float32); patchify 164-199"""
    Image, _, np = libs()
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    nh, nw = smart_resize(h, w, P * M, cfg.min_px, cfg.max_px)
    x = np.array(Image.fromarray(np.ascontiguousarray(np.moveaxis(img, 0, -1))).resize((nw, nh), resample=Image.Resampling.BICUBIC,
                                                                                       reducing_gap=None))
    x = (np.moveaxis(x, -1, 0).astype(np.float64) * cfg.rescale).astype(np.float32)
    mean, std = np.array(cfg.mean, dtype=np.float32), np.array(cfg.std, dtype=np.float32)
    x = ((x.T - mean) / std).T
    C, H, W = x.shape
    gh, gw = H // P, W // P
    x = np.transpose(np.asarray(x, dtype=np.float32).reshape(C, gh // M, M, P, gw // M, M, P), (1, 4, 2, 5, 0, 3, 6))
    x = np.broadcast_to(x[:, :, :, :, :, None, :, :], (*x.shape[:5], T, *x.shape[5:]))
    return x.reshape(gh * gw, C * T * P * P), (1, gh, gw)


def bf16_bits(x, np):
    """fp32 -> BF16 bits (numpy uint16), rounded to nearest, ties to even, as torch's .to(bfloat16) rounds a finite value"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def smart_resize(height, width, factor, min_px, max_px):
    """image_processing_qwen2_vl.py smart_resize: both sides multiples of factor, the area within [min_px, max_px], the aspect
    kept as near as may be (Python's round: half to even)"""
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


def pixel_values(img, cfg):
    """uint8 [3][H][W] -> (pixel_values fp32 [n][C T P P] exactly as the official processor gives them, (t, h, w) in patches)"""
    torch, _, _, tvF = libs()
    P, M, T = cfg.patch, cfg.merge, cfg.tpatch
    h, w = img.shape[-2:]
    nh, nw = smart_resize(h, w, P * M, cfg.min_px, cfg.max_px)
    img = tvF.resize(img[None], [nh, nw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    mean = torch.tensor(cfg.mean) * (1.0 / cfg.rescale)
    std = torch.tensor(cfg.std) * (1.0 / cfg.rescale)
    x = tvF.normalize(img.to(torch.float32), mean, std, inplace=True)
    B, C, H, W = x.shape
    gh, gw = H // P, W // P
    x = x.reshape(B, C, gh // M, M, P, gw // M, M, P).permute(0, 2, 5, 3, 6, 1, 4, 7)
    x = x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, T, -1, -1).reshape(B, gh * gw, C * T * P * P)
    return x[0], (1, gh, gw)


def patches(img, cfg):
    """uint8 [3][H][W] -> (BF16 bits [n][C T P P] as a numpy uint16 array, (t, h, w)): the model's pixel_values.type(BF16)"""
    if backend() == "pil":
        pv, grid = pixel_values_pil(img, cfg)
        return bf16_bits(pv, libs()[2]), grid
    torch = libs()[0]
    pv, grid = pixel_values(img, cfg)
    return pv.to(torch.bfloat16).view(torch.int16).numpy().view("uint16"), grid


def image_tokens(grid, cfg):
    t, h, w = grid
    return t * h * w // (cfg.merge * cfg.merge)


def expand(ids, grids, cfg):
    """each <|image_pad|> id (one per image, in order) -> image_tokens(grid) of them; mm_token_type_ids 1 on those"""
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


def rope_index(types, grids, cfg):
    """get_rope_index for one sequence: runs of text advance all three axes by one a token; an image run of (t, h, w) gives
    (start + frame, start + row, start + col) on the merged grid and advances by max(h, w) / m. Returns ([3][L] ints, delta =
    max + 1 - L)."""
    pos = [[], [], []]
    cur, k, i, L = 0, 0, 0, len(types)
    while i < L:
        j = i
        while j < L and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            for a in range(3):
                pos[a] += list(range(cur, cur + j - i))
            cur += j - i
        else:
            t, h, w = grids[k]
            k += 1
            lt, lh, lw = t, h // cfg.merge, w // cfg.merge
            if lt * lh * lw != j - i:
                raise ValueError("image: placeholder run does not match its grid")
            for ft in range(lt):
                for r in range(lh):
                    for c in range(lw):
                        pos[0].append(ft + cur), pos[1].append(r + cur), pos[2].append(c + cur)
            cur += max(h, w) // cfg.merge
        i = j
    top = max(max(p) for p in pos) if L else -1
    return pos, top + 1 - L
