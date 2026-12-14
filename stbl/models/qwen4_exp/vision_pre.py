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
import importlib.util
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


_spec = importlib.util.spec_from_file_location("stbl_vision_decode", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "vision_decode.py"))
_VD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_VD)
BACKENDS, backend, MAX_B64, MAX_FRAMES = _VD.BACKENDS, _VD.backend, _VD.MAX_B64, _VD.MAX_FRAMES  # stbl/vision_decode.py
_gif, _gif_tables, _png, _webp, _jpeg, structure, header_size = _VD._gif, _VD._gif_tables, _VD._png, _VD._webp, _VD._jpeg, _VD.structure, _VD.header_size
check_b64 = _VD.check_b64
_LIBS = None
PIP_GROUP = "qwen-images"  # pyproject.toml's group with this model's image libraries (the refusal's install command)


def libs():
    """the backend's libraries (vision_decode.make_libs), imported on the first image and kept for that backend"""
    global _LIBS
    b = backend()
    if _LIBS is None or _LIBS[0] != b:
        _LIBS = (b, _VD.make_libs(b, PIP_GROUP))
    return _LIBS[1]


def check(raw, max_px=None):
    """vision_decode.check_input on this backend: the format, size and frames, and the official loader's bound (Pillow's on pil,
    none on torchvision). max_px (the processor's longest_edge, what the model gets at most) is not an input bound: a larger
    image is resized down to it, as the official processor does; the memory it takes is judged when it is prepared
    (vision_mem.py)"""
    return _VD.check_input(raw, backend())


def raw_of(src, max_px=None):
    """vision_decode.raw_of's source rules and base64 bound, then check (this file's) on the bytes"""
    raw = _VD.raw_of(src, None)
    check(raw)
    return raw


def load(src, max_px=None):
    """vision_decode.load with this module's libs() and backend(), after this file's check"""
    raw_of(src)
    return _VD.load(src, None, libs, backend)


def load_pil(raw):
    """vision_decode.load_pil with this module's libs()"""
    return _VD.load_pil(raw, libs)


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
