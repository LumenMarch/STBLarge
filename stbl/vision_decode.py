"""Images' bytes before a model's preprocessing, shared by the models' vision_pre.py: the backend choice (STBL_IMAGE_BACKEND), the image
libraries' import, the checks before decoding (a data URL or base64 source, its size, the file's structure: format, size, frames,
the bytes the decoder would allocate) and the decoding. No torch: both backends decode with Pillow.
  torchvision  (the default) the pixels the official default (torchvision's decode_image(bytes, mode=RGB,
               apply_exif_orientation=True)) gives, with Pillow: open, the EXIF orientation applied on a JPEG or a PNG (torchvision
               applies it on those two only), convert("RGB") (an alpha channel or a transparent colour dropped, not composited); a
               GIF drawn as decode_gif draws it (_gif_canvas); a 16-bit PNG refused as torchvision's uint16 result was
  pil          Pillow's load_image with convert_to_rgb (the official Pillow backend: a transparent colour composited onto white)
Nothing here is model specific: each model's vision_pre.py keeps its resize, patches and token layout (stbl/vision_np.py for the
torchvision backend's values), and its own cache of the libraries (libs())."""
import base64
import io
import os
import sys


BACKENDS = ("torchvision", "pil")  # the official processors' backend names


def backend():
    """the image backend: STBL_IMAGE_BACKEND, torchvision (the default) or pil (ValueError for another value)"""
    b = os.environ.get("STBL_IMAGE_BACKEND") or "torchvision"
    if b not in BACKENDS:
        raise ValueError(f"images: STBL_IMAGE_BACKEND={b!r} is not one of {', '.join(BACKENDS)}")
    return b


def install_hint(missing, group=None):
    """the command that installs the missing image libraries, as words to append to the refusal: the model's dependency group of
    pyproject.toml (group: its name, from the model's vision_pre.py PIP_GROUP), else the packages by name"""
    if group:
        return f"; to install them, from the top of the repository: {sys.executable} -m pip install -e '.[{group}]'"
    return f"; to install them: {sys.executable} -m pip install " + " ".join(n.lower() for n in missing)


def make_libs(b, group=None):
    """the image libraries, imported (ValueError naming what is missing and the command that installs it: install_hint):
    PIL.Image, PIL.ImageOps, numpy, for either backend. A model's vision_pre.py keeps them (its libs())."""
    try:
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError:
        raise ValueError("images need Pillow (the serve runs text-only without it)" + install_hint(["Pillow"], group)) from None
    return (Image, ImageOps, np)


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


# An image is not refused by its size against the processor: the official processors resize a larger image down to their
# longest_edge. The official loaders' own bound: the Pillow backend's load_image opens the image with PIL, which raises
# DecompressionBombError above 2 x Image.MAX_IMAGE_PIXELS = 2 x (1024 * 1024 * 1024 // 4 // 3) pixels (PIL/Image.py
# _decompression_bomb_check); torchvision's decode_image has none. The memory an image takes is judged by vision_mem.py when it
# is prepared, against the memory free then.
PIL_MAX_PX = 2 * (1024 * 1024 * 1024 // 4 // 3)


def input_bound(backend):
    """the most pixels an image may have before decoding: Pillow's bound (both backends decode with Pillow, whose open raises
    DecompressionBombError past it), said before decoding"""
    return PIL_MAX_PX


def check_input(raw, backend):
    """check's format, size and frame rules, then input_bound(backend): (width, height); ValueError (a 400)"""
    w, h = check(raw, None)
    bound = input_bound(backend)
    if bound is not None and w * h > bound:
        raise ValueError(f"image: {w} x {h} = {w * h} pixels, over the {bound} the Pillow decoder takes")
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


def load(src, max_px, libs, backend):
    """a data URL or bare base64 string -> uint8 [3][H][W] (numpy) as the backend's official loader decodes it, after raw_of's
    checks: torchvision load_rgb, pil load_pil; libs, backend: the caller's (its libs() and backend())"""
    raw = raw_of(src, max_px)
    if backend() == "pil":
        return load_pil(raw, libs)
    return load_rgb(raw, libs)


def load_rgb(raw, libs):
    """bytes -> uint8 [3][H][W] as torchvision.io.decode_image(bytes, mode=RGB, apply_exif_orientation=True) gives them
    (image_utils.py load_image_as_tensor, the official default's loader): with Pillow, Image.open; the EXIF orientation applied on
    a JPEG or a PNG only (decode_image: "Only applies to JPEG and PNG images"); convert("RGB"), which drops an alpha channel or a
    transparent colour as decode_image's RGB mode does (nothing composited); channels first. A 16-bit PNG is refused with the
    words torchvision's uint16 result got (Pillow would give it as 8 bits)"""
    Image, ImageOps, np = libs()
    b = raw if isinstance(raw, bytes) else bytes(raw)
    if b[:8] == b"\x89PNG\r\n\x1a\n" and len(b) >= 33 and b[24] == 16:
        w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
        raise ValueError(f"image: decodes to torch.uint16 (3, {h}, {w}) (16-bit or animated images are not taken)")
    if b[:3] == b"GIF":
        b = _gif_tables(b)  # an index past a small colour table reads black, as torchvision's padded tables give it
    try:
        im = Image.open(io.BytesIO(b))
        if im.format == "GIF":
            a = _gif_canvas(b, im, np)
        else:
            if im.format in ("JPEG", "PNG"):
                im = ImageOps.exif_transpose(im)
            a = np.asarray(im.convert("RGB"))
    except Exception as e:
        raise ValueError(f"image: cannot decode ({type(e).__name__}: {str(e)[:120]})") from e
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image: decodes to {a.dtype} {tuple(a.shape)} (16-bit or animated images are not taken)")
    return np.ascontiguousarray(np.moveaxis(a, -1, 0))


def _gif_canvas(b, im, np):
    """a one-frame GIF as torchvision's decode_gif draws it (torchvision 0.29.0 csrc/io/image/cpu/decode_gif.cpp): a canvas of the
    logical screen filled with the global table's background colour (black without a global table), then the frame at its offset,
    each pixel its table's colour except the transparent index, which leaves the background (Pillow's own RGB would give the
    transparent index its table colour). b: the bytes after _gif_tables (tables of 256 entries); im: Pillow's image of them"""
    sw, sh = int.from_bytes(b[6:8], "little"), int.from_bytes(b[8:10], "little")
    bg = tuple(b[13 + 3 * b[11]:16 + 3 * b[11]]) if b[10] & 0x80 else (0, 0, 0)
    im.load()
    x0, y0, x1, y1 = im.dispose_extent
    idx = np.asarray(im)
    if im.mode == "P":
        pal = np.frombuffer(bytes(im.getpalette("RGB")), np.uint8).reshape(-1, 3)
    elif im.mode == "L":  # Pillow keeps a grey identity table as L: the value is the index
        pal = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)
    else:
        raise ValueError(f"a GIF frame in mode {im.mode}")
    out = np.empty((sh, sw, 3), np.uint8)
    out[:] = bg
    fr = idx[y0:y1, x0:x1]
    t = im.info.get("transparency")
    keep = np.ones(fr.shape, bool) if t is None else fr != t
    region = out[y0:y1, x0:x1]
    region[keep] = pal[fr[keep]]
    return out


def load_pil(raw, libs):
    """bytes -> uint8 [3][H][W] as the pil backend has them (libs: the caller's libs(), the pil backend's): image_utils.py load_image 474-516 (PIL.Image.open,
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
