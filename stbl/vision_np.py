"""The image steps of the default image backend in NumPy, value for value what torch and torchvision compute on the CPU (no torch
needed): the antialiased bicubic resize of a uint8 image, the normalization, the BF16 rounding.

resize_bicubic_aa(img, h, w) = torchvision.transforms.v2.functional.resize(img, [h, w], BICUBIC, antialias=True) on a uint8
[C][H][W] CPU tensor: torch's separable uint8 kernel (aten/src/ATen/native/cpu/UpSampleKernel.cpp, v2.14.0; the generic path, as
on aarch64 for a tensor that is not channels-last, upsample_bicubic2d_aa_kernel_impl):
  - the same size: the image itself (torchvision returns it unchanged); otherwise the width first, then the height (each only when
    it changes), the intermediate image uint8 (upsample_separable_Nd_kernel_impl)
  - per pass, in double (HelperInterpBase::_compute_index_ranges_weights, _compute_indices_min_size_weights_aa): scale = in / out
    (area_pixel_compute_scale, no align_corners, no scale given); support = 2 x scale when scale >= 1, else 2; max_interp_size =
    ceil(support) x 2 + 1; for output i: center = scale x (i + 0.5), invscale = 1 / scale when scale >= 1 else 1, xmin =
    max((int64) (center - support + 0.5), 0), xsize = min((int64) (center + support + 0.5), in) - xmin clamped to [0,
    max_interp_size]; w_j = filter((j + xmin - center + 0.5) x invscale) for j < xsize, summed in order, each divided by the sum
    (when it is not 0); wt_max the largest weight of all outputs
  - the filter (HelperInterpCubic::aa_filter, Keys a = -0.5): |x| < 1: ((a + 2) |x| - (a + 3)) |x| |x| + 1; |x| < 2:
    ((a |x| - 5a) |x| + 8a) |x| - 4a; else 0
  - int16 weights (_compute_index_ranges_int16_weights): the precision p is the first of 0 .. 21 with (int) (0.5 + wt_max x
    2^(p + 1)) >= 2^15 (22 when none); each weight w x 2^p rounded half away from zero ((int) (v + 0.5), or (int) (v - 0.5) when v < 0)
  - each output (basic_loop_separable_1d_horizontal / _vertical<uint8_t>): 2^(p - 1) + sum_j src[xmin + j] x w_j in integers,
    then >> p (arithmetic) clamped to [0, 255]
normalize(img, mean, std, rescale) = img.to(float32) then torchvision's normalize with mean = torch.tensor(mean) x (1 / rescale)
(a float32 tensor times the float32 of 1 / rescale), std the same: (x - mean) / std, two float32 operations per value.
bf16_bits(x) = torch's .to(bfloat16) of finite float32 values: round to nearest, ties to even."""
import math

import numpy as np

A = -0.5  # Keys' cubic, antialias=True


def _filter(x):
    x = abs(x)
    if x < 1.0:
        return ((A + 2) * x - (A + 3)) * x * x + 1
    if x < 2.0:
        return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
    return 0.0


def aa_weights(in_size, out_size):
    """(xmin [out] int64, xsize [out] int64, weights int16-valued [out][K] int64, precision p) for one pass"""
    scale = in_size / out_size  # double, as static_cast<double>(input_size) / output_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    K = int(math.ceil(support)) * 2 + 1
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    xmin = np.zeros(out_size, np.int64)
    xsize = np.zeros(out_size, np.int64)
    wf = np.zeros((out_size, K), np.float64)
    wt_max = 0.0
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)  # int(): truncation toward zero, as static_cast<int64_t>
        n = min(int(center + support + 0.5), in_size) - lo
        n = min(max(n, 0), K)
        total = 0.0
        row = [0.0] * K
        for j in range(n):
            w = _filter((j + lo - center + 0.5) * invscale)
            row[j] = w
            total += w
        if total != 0.0:
            for j in range(n):
                row[j] /= total
                wt_max = max(wt_max, row[j])
        xmin[i], xsize[i] = lo, n
        wf[i] = row
    p = 0
    while p < 22:
        if int(0.5 + wt_max * (1 << (p + 1))) >= (1 << 15):
            break
        p += 1
    v = wf * (1 << p)
    wi = np.where(v < 0, np.trunc(-0.5 + v), np.trunc(0.5 + v)).astype(np.int64)
    return xmin, xsize, wi, p


def _pass(x, axis, out_size):
    """one 1-D pass of uint8 x [C][H][W] along axis (2: width, 1: height) to out_size, a channel at a time (int32 sums: exact)"""
    in_size = x.shape[axis]
    xmin, xsize, w, p = aa_weights(in_size, out_size)
    K = w.shape[1]
    live = np.arange(K)[None, :] < xsize[:, None]
    idx = np.minimum(np.where(live, xmin[:, None] + np.arange(K)[None, :], xmin[:, None]), in_size - 1)  # past xsize: weight 0
    w = np.where(live, w, 0).astype(np.int32)
    out = np.empty([out_size if a == axis else s for a, s in enumerate(x.shape)], np.uint8)
    ax = axis - 1
    shape = [1, 1]
    shape[ax] = out_size
    for c in range(x.shape[0]):
        acc = np.full(out.shape[1:], 1 << (p - 1), np.int32)
        for k in range(K):
            acc += np.take(x[c], idx[:, k], axis=ax).astype(np.int32) * w[:, k].reshape(shape)
        out[c] = np.clip(acc >> p, 0, 255)
    return out


def resize_bicubic_aa(img, h, w):
    """uint8 [C][H][W] -> uint8 [C][h][w] (torchvision's antialiased bicubic on the CPU)"""
    x = np.ascontiguousarray(img, dtype=np.uint8)
    if (h, w) == x.shape[1:]:
        return x
    if w != x.shape[2]:
        x = _pass(x, 2, w)
    if h != x.shape[1]:
        x = _pass(x, 1, h)
    return x


def normalize(img, mean, std, rescale):
    """uint8 [C][H][W] -> float32 (x - mean x (1 / rescale)) / (std x (1 / rescale)), as torchvision's normalize on img.to(float32)"""
    k = np.float32(1.0 / rescale)
    m = (np.asarray(mean, np.float32) * k).astype(np.float32).reshape(-1, 1, 1)
    s = (np.asarray(std, np.float32) * k).astype(np.float32).reshape(-1, 1, 1)
    x = img.astype(np.float32)
    x -= m
    x /= s
    return x


def bf16_bits(x):
    """float32 -> BF16 bits (uint16), round to nearest, ties to even (torch's .to(bfloat16) of a finite value)"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)
