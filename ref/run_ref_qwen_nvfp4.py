"""Quantization-simulation reference for Qwen3.8-Flash-Next, 4-bit checkpoint (NVFP4 experts, MXFP8 dense).

Checkpoint: local-inference-lab/Qwen3.8-Flash-Next-NVFP4 @ 7c4f1bc. Simulated server: the pinned vLLM image
(vLLM b40673cd0, b12x 1.3.0 9043b448, torch 2.13, triton 3.7.1) with the BF16 output head. The engine's per-layer
dumps (STBL_DUMP / STBL_DUMP_ROUTES) are compared against what this file writes.

usage: run_ref_qwen_nvfp4.py --ckpt DIR --bench DIR --anchor DIR --out DIR --samples a,b,c
                             [--tokens 64] [--device cuda] [--layers N] [--check-only]
Exit codes: 0 ok, 2 bad inputs (missing files, names, shapes, existing outputs), 1 runtime failure.

What is computed
----------------
Teacher forcing. For each sample the token sequence is the first turn's prompt (<bench>/inputs/<s>.json,
turns[0]["ids"]) followed by the vLLM anchor's first generated ids (<anchor>/<s>.ids.json, gen_ids[0][:tokens], the
bench_suite format). With G = len(gen) the forward consumes prompt + gen[:G-1]; logits are taken at the last prompt
position and at every fed generated position (G predictions, compared with gen[0..G-1]).

Layer-major ("load each layer once"): all positions of all samples go through layer l, every sample's 4-stream
residual [positions][4][2560] (BF16) is kept between layers, layer l's weights are freed, then layer l + 1. The
checkpoint (98.5 GiB) never sits in memory whole. The n-gram (PLE) tables (128 shards x 2,500,012 rows x (80 B codes +
10 B E4M3 scales), 28.8 GB, layer index 1) are never loaded: only the rows the hashes name are read (numpy memmap of
the shard files, sorted row gather).

Roles (vLLM chunks prompts by 4096 tokens, --max-num-batched-tokens 4096): a prompt position whose chunk has more
than 8 tokens is "prefill": MXFP8 projections quantize the activation (W8A8). Every other position (a last chunk of
<= 8 tokens, every generated / verified position) is A16: activation BF16, weight decoded to BF16. GDN uses the
recurrent (decode) form at every position, the prompt included (as the engine does).

Output, per sample, in --out (written to <name>.tmp.<pid> then renamed; an existing <s>.ref.bin is refused):
  <s>.ref.bin     one JSON line (format stbl-qwen-ref-v1, see write_header), then little-endian float32 records
                  [T][layers][4*2560], values BF16-representable. Record (t, l) is the 4-stream residual after layer
                  l, before layer l + 1's PLE update (the engine's dump_before_input() is true,
                  stbl/core/engine_forward.cu:34-45), for the forward that consumes tokens[t] at positions[t]. Only
                  single-position decode forwards are dumped by the engine, i.e. those that feed gen[i] at P + i,
                  i = 0 .. G-2: tokens = gen[:G-1], positions = P .. P+G-2, T = G-1.
  <s>.ref.routes  int32 [T][layers][10] top-k expert ids in rank order (stbl/core/moe_sched.cu:388-389).
  <s>.ref.rw      float32 [T][layers][10] the renormalized routing weights.
  <s>.ref.json    prompt / anchor ids used, the reference's argmax and BF16 top-5 logits at the G predicted
                  positions, the first position where its argmax leaves the anchor, timings, versions, sha256 of
                  config.json, the approximations used.

Memory peak (121.7 GiB unified memory shared by CPU and GPU; inference from tensor headers, not measured)
------------------------------------------------------------------------------------------------------------
  layer weights          ~1.42 GiB experts (512 x 2.64 MiB) + <= 0.13 GiB dense + 0.06 GiB PLE dense, one layer at
                         a time; experts dequantized once per layer and kept in BF16 (exact): 4.9 GiB; dense
                         dequant (BF16 for A16 rows, fp32 for W8A8 rows) <= 0.5 GiB per projection
  streams                20 KiB per position (BF16 4 x 2560) for every position of every sample (100k positions:
                         1.9 GiB), plus the MoE side's stream, x and inj in the same size class
  per-chunk activations  --chunk rows (default 4096) x <= 16384 columns fp32: <= 0.27 GiB per tensor, a handful live
  MoE chunk              --moe-rows (default 16384) x 10 x 2560 BF16 weighted expert outputs: 0.78 GiB
  GDN state              48 x 128 x 128 fp32 = 3 MiB per sample (only the current layer's)
  QSA cache              per sample: S x 2 x 256 FP8 K and V + S x 128 indexer keys, current layer only
                         (100k positions: ~0.13 GiB)
  output head            BF16 248320 x 2560 = 1.18 GiB, processed in 32768-row fp32 slices (0.31 GiB)
  embedding              BF16 table 1.18 GiB, loaded once at the start and freed
  page cache             safetensors reads go through the page cache (clean, reclaimable pages); the script
                         drops each shard's cached pages after its layer (posix_fadvise DONTNEED) so the 98.5 GiB
                         read does not crowd out GPU allocations on the unified memory.
  Expected peak: about 15-20 GiB for ~100k total positions (streams + one layer + its expert cache + one MoE
  chunk); the 8 short + 3 long bench samples (~50k positions) stay below that.

Arithmetic per block (sources relative to the image's site-packages; "Inductor" = the compile cache kernels)
------------------------------------------------------------------------------------------------------------
  embedding     BF16 row, repeated into 4 streams (vllm/models/qwen3_8_flash_next/model.py:454-455)
  layer order   [PLE layer: H = combine(H, o, inj) (fma form), H = bf16(H + ple(H))] -> grouped norm + mix ->
                attention / GDN -> combine_and_mix (norm form) -> MoE -> write-back with the next call site's
                form (model.py:249-300, 528-532)
  grouped norm  bf16(x * rsqrt(sum(x^2)/2560 + 1e-6) * (1 + w)), per stream, fp32
                (b12x/norm/hyperconnection/_cute.py:99-152, 523-570)
  mix           [down; inject] = BF16 linear (hyperconnection.py:194-212); bottleneck = bf16(s * sig(s)),
                s = bf16(down / 4), sig(v) = 1 / (1 + exp_fast(-v)) (_cute.py:292-310, 50-51); G = BF16 linear;
                x = bf16(sum_s bf16(N_s * bf16(sig(G_s))) / 4), streams in order (_cute.py:387-407)
  write-back    combine (before the PLE layer): bf16(fma(2 rcp.approx(1 + exp_fast(-inj/4)), o, state))
                (_cute.py:435-466); combine_norm (every other site): bf16(state + (2 / (1 + exp_fast(-inj/4))) * o)
                and the next norm from the rounded value (_cute.py:503-570, packed variant 611-735)
  MXFP8 linear  A16 rows: weight E4M3 x 2^(e-127) exact in BF16 (cvt.rn.bf16x2.e4m3x2 / ue8m0x2, mul.bf16x2:
                b12x/_lib/intrinsics.py:2974-2996), K split into min(4, ceil(K/64)) parts of whole 64-column tiles
                (b12x/_lib/dense_gemm.py:2132-2135), fp32 part sums added in part order then rounded to BF16
                (dense_gemm.py:6531-6538, b12x/gemm/blockscaled/_a16.py:138-183; policy (128, 64, 4) for M 1..8,
                gemm/blockscaled/_policy.py:63-70). W8A8 rows: per 32 values amax, byte = pow2_ceil(amax * fp32(1/448))
                (byte 127 when amax == 0), values cvt.rn.satfinite.e4m3(x * 2^(127-byte))
                (b12x/_lib/quant/mxfp8_rows.py:120-152, intrinsics.py:223-240, 5605-5650), fp32 dot, BF16 out.
  GDN           q|k|v|z columns as in the checkpoint, value head h uses key head h // 3 (vllm/model_executor/layers/
                mamba/gdn/qwen_gdn_linear_attn.py:913-916; b12x/sequence/gdn_decode/_cute_kernels.py:1024); conv:
                each tap product rounded to BF16, fp32 sum oldest tap first, SiLU fp32, BF16 out, state = raw inputs
                (vllm/model_executor/layers/mamba/ops/causal_conv1d.py:957-1072); q, k L2-normalized with eps 1e-6
                inside the rsqrt, q times fp32(128^-0.5) after; decay = exp(-exp(A_log) * softplus(a + dt_bias))
                (threshold 20); beta = bf16(rcp.approx(1 + exp(-b))); S = S * decay, delta = (v - S k) beta,
                S += delta k^T, o = bf16(S q), fp32 state (_cute_kernels.py:560-675); gated RMSNorm: n =
                bf16(o rsqrt(mean(o^2) + 1e-6)), bf16(n * w) (plain w), bf16(that * sigmoid(z))
                (gdn_decode/_kernels.py:455-516); out_proj MXFP8
  QSA           q|gate per head, k, v (MXFP8); q/k: fp32 (1+w) RMSNorm and neox rotation of the first 64 dims
                in fp32 with a BF16 cos/sin table, one rounding (Inductor triton_poi_fused_4); K/V cached as
                E4M3 rn satfinite, scale 1.0 (qsa.py:594-610, CUDA source not in the image); indexer: per head
                (1+w) norm -> bf16 -> RoPE with rb(rb(n c) + rb(p s)); raw keys BF16; group g = bf16(fp32 sum of
                4 keys / 4), norm, RoPE at position 4g, formed when complete; score = sum_h relu(iq_h . gk)
                * fp32(1/sqrt(128)); all visible positions while pos + 1 <= 2051, else the top 512 groups (lower
                id wins ties) plus the 0..3 tail positions (b12x/attention/qsa/_kernels.py:395-1309); attention:
                fp32 scores, p = ex2.approx(s * c - m * c), c = fp32(log2 e / 16), P rounded to BF16 before PV,
                out = acc * rcp.approx(sum p) -> BF16 (b12x/attention/paged/_selected_forward.py, softmax.py:
                53-97); bf16(out * sigmoid(gate)) (Inductor triton_poi_fused_blockscaled_bf16_mul_sigmoid_view_0,
                this is the QSA gate), o_proj MXFP8
  PLE           n-gram hash (b12x/sequence/ple_hash/reference.py:126-167, multipliers / offsets / primes read
                from the checkpoint), rows bf16(fp32(e2m1 * e4m3) * scale2) (ple_embedding/reference.py:49-66),
                key / value BF16 linears, (1+w) norms per stream, sim = sum(kn qn) / fp32(sqrt(2560)),
                gate = bf16(sigmoid(copysign(sqrt(max(|sim|, 1e-6)), sim))), u = bf16(gate * value),
                depthwise conv over norm(u) with dilation 3 (taps t-9, t-6, t-3, t), bf16(u + bf16(silu(bf16
                (conv)))) (b12x/sequence/ple/reference.py:11-176, ple_layer.py:811-813)
  router        logits = BF16 linear (vllm/model_executor/models/qwen3_next.py:124-130); fp32 softmax
                exp(v - max) / sum, top-10 by probability, lower expert id wins ties, renormalized by the sum of
                the 10, weights fp32 (vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:21-56 Triton
                kernel, used for <= 128 rows, i.e. every decode / verify forward; > 128 rows (prefill chunks) use
                the compiled topk_softmax whose source is not in the image: same formula assumed)
  experts       per expert: a1_gs = 1/max(in_gate, in_up), alpha1 = ws2_gate / a1_gs, a2_gs = 1/in_down,
                alpha2 = ws2_down / a2_gs, IEEE fp32 (vllm .../fused_moe/b12x.py:349-351, b12x/moe/fused_moe/
                _impl.py:6428-6462); activation NVFP4 "fast" quantization per 16 values (b12x/_lib/intrinsics.py:
                6121-6145, decode 4446-4475): s = e4m3(min(gs * (amax * rcp.approx(6)), 448)),
                r = rcp.approx(decode(s)) * gs with decode reading E4M3 subnormals as normals, codes = e2m1(x * r);
                FC1 fp32, g, u = alpha1 * acc; h = bf16((g * rcp.approx(1 + exp_fast(-g))) * u)
                (moe/_shared/kernels/dynamic.py:1730-1760, 6177-6204); h quantized with a2_gs; FC2 as 5 slices of
                128 intermediate columns, each bf16(alpha2 * partial), slices added in order in BF16 -> y_e;
                routed sum: bf16(w * y_e) added in rank order in BF16 (vLLM: red.global.add.bf16x2 in completion
                order, dynamic.py:8186-8290, 8415-8416)
  shared expert MXFP8 gate/up/down with the role rule; bf16(g / (1 + exp(-g)) * u) in one rounding (Inductor
                triton_poi_fused_mul_silu_slice_0); out = bf16(bf16(sigmoid(gate_logit)) * down) (eager form,
                SHARED_GATE_FUSED switches to one rounding); moe = bf16(routed + shared). The shared expert runs as
                a separate MLP (FUSED_SHARED_EXPERT = False; vLLM's FSE path, vllm/model_executor/layers/fused_moe/
                runner/moe_runner.py:283-288, qwen3_next.py:139-180, is unprobed).
  final mixer   combine_and_mix (norm form) with the mixer's norm, mix without inject (model.py:528-532)
  output head   BF16 linear, logits rounded to BF16, argmax with the lowest id winning ties

May differ from the real kernels (all make the comparison "numerically close" rather than bit-exact)
-----------------------------------------------------------------------------------------------------
  | where                                   | real kernel                         | here                          |
  |-----------------------------------------|-------------------------------------|-------------------------------|
  | rcp.approx.ftz, ex2.approx(.ftz)        | PTX approximations                  | the same PTX through a Triton |
  |   (NVFP4 quant, SwiGLU, HC sigmoid)     |                                     | inline-asm kernel when Triton |
  |                                         |                                     | is importable, else IEEE ops  |
  | exp_fast = ex2.approx.ftz(x * log2 e)   | CuTe DSL fastmath exp lowering      | inference, not read in MLIR   |
  | Triton tl.exp / tl.sigmoid / "/"        | ex2.approx / div.full (inference)   | ex2.approx + IEEE division    |
  | rsqrt (fastmath / libdevice)            | rsqrt.approx                        | torch.rsqrt (same instruction |
  |                                         |                                     | family, inference)            |
  | MMA accumulation order (MXFP8, NVFP4,   | tensor-core order inside a K tile   | cuBLAS-free fp32 matmul, TF32 |
  |   BF16 cuBLAS linears)                  |                                     | off; only the A16 4-part      |
  |                                         |                                     | split is reproduced           |
  | reductions (norm sums, softmax sums,    | warp / block tree order             | torch reduction order         |
  |   attention, router denominator)        |                                     |                               |
  | MoE routed sum                          | atomic BF16 adds, completion order  | rank order                    |
  | MoE FC2 K slicing                       | as compiled for tile 16 (unprobed)  | 5 x 128 slices (design)       |
  | GDN on prompt positions                 | 16-token chunked algorithm          | recurrent form                |
  | combine_norm state + scale * o          | may be contracted to fma by NVVM    | separate mul and add          |
  | fma in combine                          | fma.rn.f32                          | float64 a*b + c rounded once  |
  |                                         |                                     | to fp32 (double rounding rare)|
  | Inductor fusions                        | rounding points as compiled         | copied rounding points        |
  | router > 128 rows (prefill chunks)      | compiled topk_softmax (no source)   | Triton-kernel formula         |
  | QSA online softmax                      | running max, 16-column tiles, KV    | one global max, no splits     |
  |                                         | splits (64 for 1 row, 16 for <= 64) |                               |
  |                                         | merged through lse                  |                               |
  | QSA prompt-side selection order         | score order                         | irrelevant here (one pass)    |
  | FP8 K/V write                           | CUDA reshape_and_cache_flash (no    | rn + satfinite (inference)    |
  |                                         | source in the image)                |                               |
  | RoPE table                              | built once by vLLM (CPU or GPU?)    | built on --device, then BF16  |
  | GDN / PLE conv, GDN state update        | possible fma contraction            | separate mul and add          |
  | GDN prompt-side gated norm              | FLA layer_norm_fwd (no source)      | decode-path b12x norm         |

Which records can be bit-exact against the engine's dump
---------------------------------------------------------
  Probably none after layer 0, and layer 0 only with luck: record (t, 0) depends on (a) the GDN state accumulated
  over the whole prompt (recurrent here and in the engine, chunked in vLLM), whose fp32 summation order differs
  from the engine's kernel, (b) the A16 MMA order inside each K part, (c) the norm / softmax reduction orders and
  (d) the MoE expert MMA order and the routed-sum order. Bit-exact pieces exist inside a layer (the NVFP4 /
  MXFP8 quantization of a given input, the A16 weight decode, the n-gram row decode, the hash ids, the FP8 K/V
  bytes, the expert scalars), not in the dumped streams. The routes ([T][48][10]) are the most robust
  comparison: they flip only when two router probabilities are within the accumulated drift. Treat records as
  "numerically close" (relative error growing with depth), routes as "equal except near-ties".
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time

import numpy as np

FORMAT = "stbl-qwen-ref-v1"
PREFILL_CHUNK = 4096        # vLLM --max-num-batched-tokens
A16_MAX_ROWS = 8            # b12x A16 heuristic for M 1..8 (gemm/blockscaled/_policy.py:63-70)
LM = "model.language_model."
FUSED_SHARED_EXPERT = False  # vLLM FSE path (moe_runner.py:283-288) unprobed: the separate-MLP form is simulated
SHARED_GATE_FUSED = False    # True: bf16(sigmoid(g) * shared) in one rounding; False: eager two roundings
SAFETENSORS_DTYPES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I64": 8, "F16": 2, "I32": 4}


def fail(code, msg):
    print(f"ref: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


# ----------------------------------------------------------------------------------------------- checkpoint index

class Checkpoint:
    """Name -> (shard path, dtype, shape, byte offset, size) from model.safetensors.index.json and the shard headers.
    Reads no tensor data by itself; rows() gathers rows of a 2-D tensor through a numpy memmap."""

    check_sizes = True

    def __init__(self, root):
        self.root = root
        idx_path = os.path.join(root, "model.safetensors.index.json")
        if not os.path.isfile(idx_path):
            fail(2, f"no {idx_path}")
        with open(idx_path) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.info, self.maps = {}, {}
        for shard in sorted(set(self.weight_map.values())):
            path = os.path.join(root, shard)
            if not os.path.isfile(path):
                fail(2, f"missing shard {path}")
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            end = 0
            for name, v in header.items():
                if name == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.info[name] = (path, v["dtype"], v["shape"], 8 + n + a, b - a)
                end = max(end, 8 + n + b)
            if self.check_sizes and os.path.getsize(path) < end:
                fail(2, f"shard {path} is truncated ({os.path.getsize(path)} < {end} bytes)")

    def meta(self, name):
        if name not in self.weight_map or name not in self.info:
            fail(2, f"tensor {name} not in the checkpoint index / headers")
        return self.info[name]

    def check(self, name, dtype, shape):
        _, d, s, _, _ = self.meta(name)
        if d != dtype or list(s) != list(shape):
            fail(2, f"tensor {name}: {d} {s}, expected {dtype} {list(shape)}")

    def rows(self, name, idx):
        """Rows idx (int64 numpy, any order) of a 2-D tensor, as a uint8 numpy array [len(idx), row bytes]."""
        path, dtype, shape, off, _ = self.meta(name)
        row = shape[1] * SAFETENSORS_DTYPES[dtype]
        if path not in self.maps:
            self.maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        table = self.maps[path][off:off + shape[0] * row].reshape(shape[0], row)
        order = np.argsort(idx, kind="stable")  # sorted gather: sequential page reads
        out = np.empty((len(idx), row), np.uint8)
        out[order] = table[idx[order]]
        return out

    def small(self, name, np_dtype):
        """A small tensor read whole through the memmap (no torch)."""
        path, dtype, shape, off, size = self.meta(name)
        if path not in self.maps:
            self.maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return np.frombuffer(bytes(self.maps[path][off:off + size]), dtype=np_dtype).reshape(shape)

    def drop_cache(self, names):
        """Drop the page cache of the shards holding names (Linux; clean pages only)."""
        if not hasattr(os, "posix_fadvise"):
            return
        for path in {self.meta(n)[0] for n in names}:
            m = self.maps.pop(path, None)
            del m
            try:
                fd = os.open(path, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------- model config

class Cfg:
    def __init__(self, ckpt_dir):
        path = os.path.join(ckpt_dir, "config.json")
        if not os.path.isfile(path):
            fail(2, f"no {path}")
        raw = open(path, "rb").read()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        t = json.loads(raw).get("text_config")
        if t is None:
            fail(2, "config.json has no text_config")
        try:
            self.layers = int(t["num_hidden_layers"])
            self.dim = int(t["hidden_size"])
            self.hc = int(t["hc_count"])
            self.lowrank = int(t["hc_lowrank"])
            self.eps = float(t["rms_norm_eps"])
            self.types = list(t["layer_types"])
            self.vocab = int(t["vocab_size"])
            self.experts = int(t["num_experts"])
            self.topk = int(t["num_experts_per_tok"])
            self.inter = int(t["moe_intermediate_size"])
            self.shared_inter = int(t["shared_expert_intermediate_size"])
            self.heads, self.kv_heads, self.hd = int(t["num_attention_heads"]), int(t["num_key_value_heads"]), int(t["head_dim"])
            self.lk_heads, self.lv_heads = int(t["linear_num_key_heads"]), int(t["linear_num_value_heads"])
            self.lkd, self.lvd = int(t["linear_key_head_dim"]), int(t["linear_value_head_dim"])
            self.conv_k = int(t["linear_conv_kernel_dim"])
            self.ple_layers = [int(i) - 1 for i in t["ple_layer_ids"]]  # vLLM: layer_idx + 1 in ple_layer_ids (model.py:174)
            self.ngram, self.heads_per_ngram = int(t["ngram_size"]), int(t["heads_per_ngram"])
            self.ple_conv_k = int(t["ple_conv_kernel_size"])
            self.ngram_parts = int(t["split_ngram_parts"])
            self.idx_heads, self.idx_dim = int(t["indexer_n_heads"]), int(t["indexer_head_dim"])
            self.idx_budget, self.idx_ratio = int(t["indexer_budget"]), int(t["indexer_compress_ratio"])
            rope = t["rope_parameters"]
            self.rope_theta = float(rope["rope_theta"])
            self.rot_dim = int(self.hd * float(rope["partial_rotary_factor"]))
            self.eos = int(t["eos_token_id"])
        except (KeyError, TypeError, ValueError) as e:
            fail(2, f"config.json text_config: {e!r}")
        if len(self.types) != self.layers:
            fail(2, "layer_types length != num_hidden_layers")


def layer_names(cfg, l):
    """Every tensor layer l reads, with (dtype, shape); the same list drives --check-only, loading and freeing."""
    p, d, H = f"{LM}layers.{l}.", cfg.dim, cfg.hc * cfg.dim
    out = {}

    def mx(name, rows, k):
        out[name + ".weight"] = ("F8_E4M3", [rows, k])
        out[name + ".weight_scale"] = ("U8", [rows, k // 32])

    for side in ("attn_hyper_connection", "mlp_hyper_connection"):
        out[f"{p}{side}.hc_norm.weight"] = ("BF16", [H])
        out[f"{p}{side}.input_mix_weight_down.weight"] = ("BF16", [cfg.lowrank, H])
        out[f"{p}{side}.block_inject_weight.weight"] = ("BF16", [cfg.hc, H])
        out[f"{p}{side}.input_mix_weight_up.weight"] = ("BF16", [H, cfg.lowrank])
    if cfg.types[l] == "linear_attention":
        a, qkv = p + "linear_attn.", 2 * cfg.lk_heads * cfg.lkd + cfg.lv_heads * cfg.lvd
        mx(a + "in_proj_qkv", qkv, d)
        mx(a + "in_proj_z", cfg.lv_heads * cfg.lvd, d)
        mx(a + "in_proj_a", cfg.lv_heads, d)
        mx(a + "in_proj_b", cfg.lv_heads, d)
        mx(a + "out_proj", d, cfg.lv_heads * cfg.lvd)
        out[a + "conv1d.weight"] = ("BF16", [qkv, 1, cfg.conv_k])
        out[a + "A_log"] = ("BF16", [cfg.lv_heads])
        out[a + "dt_bias"] = ("BF16", [cfg.lv_heads])
        out[a + "norm.weight"] = ("BF16", [cfg.lvd])
    else:
        a = p + "self_attn."
        mx(a + "q_proj", 2 * cfg.heads * cfg.hd, d)
        mx(a + "k_proj", cfg.kv_heads * cfg.hd, d)
        mx(a + "v_proj", cfg.kv_heads * cfg.hd, d)
        mx(a + "o_proj", d, cfg.heads * cfg.hd)
        out[a + "q_norm.weight"] = ("BF16", [cfg.hd])
        out[a + "k_norm.weight"] = ("BF16", [cfg.hd])
        mx(a + "indexer.index_qk_proj", (cfg.idx_heads + 1) * cfg.idx_dim, d)
        out[a + "indexer.q_layernorm.weight"] = ("BF16", [cfg.idx_dim])
        out[a + "indexer.k_layernorm.weight"] = ("BF16", [cfg.idx_dim])
    m = p + "mlp."
    out[m + "gate.weight"] = ("BF16", [cfg.experts, d])
    out[m + "shared_expert_gate.weight"] = ("BF16", [1, d])
    mx(m + "shared_expert.gate_proj", cfg.shared_inter, d)
    mx(m + "shared_expert.up_proj", cfg.shared_inter, d)
    mx(m + "shared_expert.down_proj", d, cfg.shared_inter)
    for e in range(cfg.experts):
        x = f"{m}experts.{e}."
        for w, rows, k in (("gate_proj", cfg.inter, d), ("up_proj", cfg.inter, d), ("down_proj", d, cfg.inter)):
            out[f"{x}{w}.weight"] = ("U8", [rows, k // 2])
            out[f"{x}{w}.weight_scale"] = ("F8_E4M3", [rows, k // 16])
            out[f"{x}{w}.weight_scale_2"] = ("F32", [])
            out[f"{x}{w}.input_scale"] = ("F32", [])
    if l in cfg.ple_layers:
        q, n_heads = p + "ple.", (cfg.ngram - 1) * cfg.heads_per_ngram
        out[q + "key_proj.weight"] = ("BF16", [H, d])
        out[q + "value_proj.weight"] = ("BF16", [d, d])
        for nm in ("norm_key", "norm_query", "norm_conv"):
            out[f"{q}{nm}.weight"] = ("BF16", [H])
        out[q + "conv1d.weight"] = ("BF16", [H, 1, cfg.ple_conv_k])
        e = q + "ple_embedding."
        out[e + "layer_multipliers"] = ("I64", [cfg.ngram])
        out[e + "ngram_heads_offsets"] = ("I64", [n_heads])
        out[e + "ngram_heads_vocab_sizes"] = ("I64", [n_heads])
        out[e + "ngram_embedding.weight_scale_2"] = ("F32", [1])
    return out


def ngram_table_names(cfg, l):
    e = f"{LM}layers.{l}.ple.ple_embedding.ngram_embedding."
    return [(f"{e}shard_{i}.weight", f"{e}shard_{i}.weight_scale") for i in range(cfg.ngram_parts)]


def top_names(cfg):
    H = cfg.hc * cfg.dim
    x = f"{LM}hyper_connection_mixer."
    return {f"{LM}embed_tokens.weight": ("BF16", [cfg.vocab, cfg.dim]), "lm_head.weight": ("BF16", [cfg.vocab, cfg.dim]),
            x + "hc_norm.weight": ("BF16", [H]), x + "input_mix_weight_down.weight": ("BF16", [cfg.lowrank, H]),
            x + "input_mix_weight_up.weight": ("BF16", [H, cfg.lowrank])}


# --------------------------------------------------------------------------------------------- n-gram hash (numpy)

def ngram_rows(ids, mult, offsets, vocab_sizes, eos, ngram, heads_per_ngram):
    """Row ids [S][(ngram-1) * heads_per_ngram] of a fresh sequence (context [EOS, EOS] before position 0).
    b12x/sequence/ple_hash/reference.py:126-167: the lag-d token becomes EOS when any token at lag 1..d-1 is EOS or
    its position is < 0; mix_n = xor of tok_lag_i * mult[i] (int64, no overflow: tok < vocab, mult <= 2^63/vocab);
    id = offset[h] + mix % prime[h]; heads 0..7 bigram, 8..15 trigram."""
    ids = np.asarray(ids, np.int64)
    S = len(ids)
    lag = [ids]
    alive = np.ones(S, bool)
    for d in range(1, ngram):
        prev = np.full(S, eos, np.int64)
        if d < S:
            prev[d:] = ids[:-d]
        if d >= 2:
            alive &= lag[d - 1] != eos
        lag.append(np.where(alive, prev, eos))
    mult = np.asarray(mult, np.int64)
    out = np.empty((S, (ngram - 1) * heads_per_ngram), np.int64)
    mix = lag[0] * mult[0]
    for n in range(2, ngram + 1):
        mix = mix ^ (lag[n - 1] * mult[n - 1])
        for h in range(heads_per_ngram):
            c = (n - 2) * heads_per_ngram + h
            out[:, c] = offsets[c] + np.remainder(mix, vocab_sizes[c])
    return out


# --------------------------------------------------------------------------------------------------- samples / io

class Sample:
    def __init__(self, name, prompt, gen):
        self.name, self.prompt, self.gen = name, prompt, gen
        self.P, self.G = len(prompt), len(gen)
        self.seq = prompt + gen[:-1]                    # every fed token
        self.S = len(self.seq)
        self.tokens = gen[:-1]                          # dumped forwards
        self.positions = list(range(self.P, self.P + self.G - 1))
        self.T = len(self.tokens)
        self.pred_rows = list(range(self.P - 1, self.S))  # positions whose logits predict gen[0..G-1]

    def w8a8_mask(self):
        """True where the position is a prompt position in a vLLM prefill chunk of more than 8 tokens."""
        m = np.zeros(self.S, bool)
        for c0 in range(0, self.P, PREFILL_CHUNK):
            n = min(PREFILL_CHUNK, self.P - c0)
            if n > A16_MAX_ROWS:
                m[c0:c0 + n] = True
        return m


def load_samples(a):
    out = []
    for name in [s for s in a.samples.split(",") if s]:
        if os.sep in name or name.startswith("."):
            fail(2, f"bad sample name {name!r}")
        ip =os.path.join(a.bench, "inputs", f"{name}.json")
        ap = os.path.join(a.anchor, f"{name}.ids.json")
        if not os.path.isfile(ip):
            fail(2, f"{name}: no prompt file {ip}")
        if not os.path.isfile(ap):
            fail(2, f"{name}: no anchor {ap} (the anchor is required)")
        try:
            prompt = [int(x) for x in json.load(open(ip))["turns"][0]["ids"]]
            anc = json.load(open(ap))
            gen = [int(x) for x in anc["gen_ids"][0][:a.tokens]]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            fail(2, f"{name}: unreadable input / anchor: {e!r}")
        fed = anc.get("fed_ids")
        if fed and [int(x) for x in fed[0]] != prompt:
            fail(2, f"{name}: anchor fed_ids[0] differs from the prompt of {ip}")
        if not prompt or len(gen) < 2:
            fail(2, f"{name}: prompt of {len(prompt)} tokens, {len(gen)} anchor tokens (need >= 1 and >= 2)")
        out.append(Sample(name, prompt, gen))
    if not out:
        fail(2, "no samples")
    return out


def out_paths(out, name):
    return {k: os.path.join(out, f"{name}.ref.{k}") for k in ("bin", "routes", "rw", "json")}


def write_header(s, layers, cfg, notes):
    h = {"format": FORMAT, "sample": s.name, "layers": layers, "hc": cfg.hc, "dim": cfg.dim, "topk": cfg.topk,
         "prompt_len": s.P, "positions": s.positions, "tokens": s.tokens, "routes": f"{s.name}.ref.routes",
         "weights": f"{s.name}.ref.rw", "anchor_gen": s.gen, "notes": notes}
    return (json.dumps(h, separators=(",", ":")) + "\n").encode()


class RecordFile:
    """<s>.ref.bin written in place through a memmap under a temporary name, renamed when complete."""

    def __init__(self, path, header, T, layers, width):
        self.path, self.tmp = path, f"{path}.tmp.{os.getpid()}"
        with open(self.tmp, "wb") as f:
            f.write(header)
            f.truncate(len(header) + T * layers * width * 4)
        self.data = np.memmap(self.tmp, dtype="<f4", mode="r+", offset=len(header), shape=(T, layers, width)) if T else None

    def put(self, l, rec):            # rec: float32 [T][width] for layer l
        if self.data is not None:
            self.data[:, l, :] = rec

    def close(self):
        if self.data is not None:
            self.data.flush()
            del self.data
        os.replace(self.tmp, self.path)


def write_atomic(path, payload):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ the scheduler

def run(a, cfg, ckpt, samples, model, layers):
    """Layer-major schedule shared by the torch model and the stand-in."""
    notes = model.notes()
    width = cfg.hc * cfg.dim
    recs = {s.name: RecordFile(out_paths(a.out, s.name)["bin"], write_header(s, layers, cfg, notes), s.T, layers, width)
            for s in samples}
    routes = {s.name: np.zeros((s.T, layers, cfg.topk), np.int32) for s in samples}
    rws = {s.name: np.zeros((s.T, layers, cfg.topk), np.float32) for s in samples}
    t_start = time.time()
    states = model.begin(samples)
    timing = {"embed_s": round(time.time() - t_start, 1), "layers_s": []}
    for l in range(layers):
        t0 = time.time()
        model.load_layer(l)
        out = model.layer(l, states)             # {name: (records [T][width] f32, ids [T][k] i32, w [T][k] f32)}
        for s in samples:
            rec, ids, w = out[s.name]
            recs[s.name].put(l, rec)
            routes[s.name][:, l, :] = ids
            rws[s.name][:, l, :] = w
        model.free_layer(l)
        timing["layers_s"].append(round(time.time() - t0, 1))
        print(f"ref: layer {l} ({cfg.types[l]}) {time.time() - t0:.1f}s", flush=True)
    heads = model.head(states) if layers == cfg.layers else {}
    timing["total_s"] = round(time.time() - t_start, 1)
    for s in samples:
        p = out_paths(a.out, s.name)
        write_atomic(p["routes"], routes[s.name].astype("<i4").tobytes())
        write_atomic(p["rw"], rws[s.name].astype("<f4").tobytes())
        h = heads.get(s.name)
        rep = {"sample": s.name, "prompt_ids": s.prompt, "anchor_gen": s.gen, "layers": layers, "timing": timing,
               "versions": model.versions(), "config_sha256": cfg.sha256, "notes": notes}
        if h is not None:
            argmax = [int(x) for x in h["argmax"]]
            diff = next((i for i, (x, y) in enumerate(zip(argmax, s.gen)) if x != y), None)
            rep.update({"pred_positions": s.pred_rows, "argmax": argmax, "top5_ids": h["top5_ids"],
                        "top5_logits_bf16": h["top5_logits"], "first_diff": diff})
        write_atomic(p["json"], (json.dumps(rep, indent=1) + "\n").encode())
        recs[s.name].close()                    # the .bin last: its presence marks a complete sample
    return timing


def check_inputs(a, cfg, ckpt, samples, layers):
    for name, (dt, shape) in top_names(cfg).items():
        ckpt.check(name, dt, shape)
    for l in range(layers):
        for name, (dt, shape) in layer_names(cfg, l).items():
            ckpt.check(name, dt, shape)
        if l in cfg.ple_layers:
            rows = None
            for wn, sn in ngram_table_names(cfg, l):
                r = ckpt.meta(wn)[2][0]
                rows = r if rows is None else rows
                ckpt.check(wn, "U8", [rows, cfg.dim // ((cfg.ngram - 1) * cfg.heads_per_ngram) // 2])
                ckpt.check(sn, "F8_E4M3", [rows, cfg.dim // ((cfg.ngram - 1) * cfg.heads_per_ngram) // 16])
    for s in samples:
        bad = [t for t in s.seq + s.gen[-1:] if not 0 <= t < cfg.vocab]
        if bad:
            fail(2, f"{s.name}: token ids outside the vocabulary: {bad[:5]}")
        print(f"ref: {s.name}: prompt {s.P} tokens ({int(s.w8a8_mask().sum())} W8A8 positions), "
              f"{s.G} anchor tokens, {s.T} dumped forwards", flush=True)


# ------------------------------------------------------------------------------------------ torch model (the math)

def torch_model(cfg, ckpt, device):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    bf, f32 = torch.bfloat16, torch.float32
    LOG2E = 1.4426950408889634
    dev = torch.device(device)

    # -- PTX approximations: the exact instructions through Triton inline asm when possible (see the table above)
    ptx = {}
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _ptx_kernel(x_ptr, y_ptr, n, OP: tl.constexpr, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < n
            x = tl.load(x_ptr + i, mask=m, other=1.0)
            if OP == 0:
                y = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
            elif OP == 1:
                y = tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
            else:
                y = tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)
            tl.store(y_ptr + i, y, mask=m)

        def _ptx(op, x):
            x = x.to(f32).contiguous()
            y = torch.empty_like(x)
            n = x.numel()
            if n:
                _ptx_kernel[(triton.cdiv(n, 1024),)](x, y, n, OP=op, BLOCK=1024)
            return y

        if dev.type == "cuda":
            probe = _ptx(0, torch.tensor([4.0], device=dev))
            if float(probe[0]) == 0.25:
                ptx["fn"] = _ptx
    except Exception as e:  # noqa: BLE001  (fallback recorded in the notes)
        ptx["error"] = repr(e)[:200]
    approx_mode = "ptx-triton" if "fn" in ptx else "ieee-fallback"

    def rcp_approx(x):
        return ptx["fn"](0, x) if "fn" in ptx else 1.0 / x.to(f32)

    def ex2_approx_ftz(x):
        return ptx["fn"](1, x) if "fn" in ptx else torch.exp2(x.to(f32))

    def ex2_approx(x):
        return ptx["fn"](2, x) if "fn" in ptx else torch.exp2(x.to(f32))

    def exp_fast(x):        # CuTe DSL cute.math.exp(x, fastmath=True) (inference: ex2.approx.ftz(x * log2 e))
        return ex2_approx_ftz(x * LOG2E)

    def exp_tl(x):          # Triton tl.exp on fp32 (inference: ex2.approx.f32(x * log2 e))
        return ex2_approx(x * LOG2E)

    def sig_cute(v):        # _cute.py:50-51: 1 / (1 + exp_fast(-v)), IEEE division
        return 1.0 / (1.0 + exp_fast(-v))

    def sig_tl(v):          # Triton tl.sigmoid = 1 / (1 + tl.exp(-v))
        return 1.0 / (1.0 + exp_tl(-v))

    def fma(a, b, c):       # fma.rn.f32 via float64 (a*b exact in float64), one fp32 rounding (double rounding rare)
        return (a.double() * b.double() + c.double()).to(f32)

    # -- small format helpers
    E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)

    def e2m1_rn_sat(x):     # cvt.rn.satfinite.e2m1: round to nearest even on the E2M1 grid, saturate at 6
        a = x.abs()
        i = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
             + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int())
        return torch.copysign(E2M1_GRID[i], x)

    def e4m3_rn_sat(x):     # cvt.rn.satfinite.e4m3 (values, as fp32)
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(f32)

    def e4m3_decode_fast(s):  # intrinsics.py:4446-4475: 2^(e-7) * (1 + m/8), subnormals read as normals
        u = s.view(torch.uint8).to(torch.int32)
        e = ((u >> 3) & 15).to(f32) - 7.0
        m = (u & 7).to(f32)
        return ex2_approx(e) * (m * 0.125 + 1.0), u == 0

    def ue8m0_pow(byte):    # 2^(byte - 127) as fp32 (bit construction; byte 0 -> 2^-127 subnormal)
        b = byte.to(torch.int32)
        normal = (b.clamp(min=1) << 23).view(f32)
        return torch.where(b == 0, torch.full_like(normal, 2.0 ** -127), normal)

    def nvfp4_fast_quant(x, gs):
        """Rows x [n][K] fp32, global scale gs (python float, fp32 value) -> dequantized activation e2m1 * e4m3(s)
        [n][K] fp32 (the value the block-scaled MMA multiplies; gs is folded into alpha)."""
        n, K = x.shape
        if gs == 0.0:
            return torch.zeros_like(x)
        blk = x.view(n, K // 16, 16)
        amax = blk.abs().amax(-1)
        sf = (torch.tensor(gs, dtype=f32, device=x.device) * (amax * rcp_approx(torch.tensor([6.0], device=x.device)))).clamp(max=448.0)
        s8 = sf.to(torch.float8_e4m3fn)                  # cvt.rn.satfinite.e4m3 (sf >= 0, <= 448)
        dec, zero = e4m3_decode_fast(s8)
        inv = torch.where(zero, torch.zeros_like(dec), rcp_approx(dec))
        r = inv * torch.tensor(gs, dtype=f32, device=x.device)
        codes = e2m1_rn_sat(blk * r.unsqueeze(-1))
        codes = torch.where((inv == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
        return (codes * s8.to(f32).unsqueeze(-1)).view(n, K)

    def nvfp4_weight(codes_u8, scale_e4m3):
        """Checkpoint NVFP4 weight [rows][K/2] U8 (low nibble = even column) + [rows][K/16] E4M3 -> fp32 [rows][K]."""
        lo = (codes_u8 & 0xF).long()
        hi = (codes_u8 >> 4).long()
        v = torch.stack([E2M1[lo], E2M1[hi]], -1).flatten(-2)
        return (v.view(v.shape[0], -1, 16) * scale_e4m3.to(f32).unsqueeze(-1)).view(v.shape[0], -1)

    # -- linears
    def lin_bf16(x, w):     # BF16 x BF16 -> fp32 accumulate -> BF16 (cuBLAS order not reproduced)
        return (x.to(f32) @ w.to(f32).t()).to(bf)

    def mx_weight_bf16(w8, s8):   # A16 decode: E4M3 x 2^(e-127), exact in BF16
        k = w8.shape[1]
        return (w8.to(f32).view(w8.shape[0], k // 32, 32) * ue8m0_pow(s8).unsqueeze(-1)).view(w8.shape[0], k).to(bf)

    def mx_weight_f32(w8, s8):
        k = w8.shape[1]
        return (w8.to(f32).view(w8.shape[0], k // 32, 32) * ue8m0_pow(s8).unsqueeze(-1)).view(w8.shape[0], k)

    def mxfp8_rows(x):      # mxfp8_rows.py:120-152 with min_amax 0: dequantized activation [n][K] fp32
        n, k = x.shape
        blk = x.to(f32).view(n, k // 32, 32)
        amax = blk.abs().amax(-1)
        bits = (amax * float(np.float32(1.0) / np.float32(448.0))).contiguous().view(torch.int32)
        mant = bits & 0x007FFFFF
        bumped = torch.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
        byte = ((bumped >> 23) & 0xFF)
        byte = torch.where(amax == 0, torch.full_like(byte, 127), byte)
        inv = torch.where(byte == 0, torch.zeros_like(amax), ((254 - byte).clamp(min=0) << 23).view(f32))
        q = e4m3_rn_sat(blk * inv.unsqueeze(-1))
        return (q * ue8m0_pow(byte).unsqueeze(-1)).view(n, k)

    class MX:
        """One MXFP8 projection, the role rule applied per row."""

        def __init__(self, w8, s8):
            self.w8, self.s8 = w8, s8
            self.rows, self.k = w8.shape
            kt = -(-self.k // 64)
            parts = min(4, kt)
            self.bounds = [i * kt // parts * 64 for i in range(parts)] + [self.k]
            self._wb = self._wf = None

        def __call__(self, x, w8a8):
            """x [n][K] BF16, w8a8 bool [n] -> [n][rows] BF16."""
            y = torch.empty(x.shape[0], self.rows, dtype=bf, device=x.device)
            q = w8a8.nonzero().flatten()
            d = (~w8a8).nonzero().flatten()
            if len(q):
                if self._wf is None:
                    self._wf = mx_weight_f32(self.w8, self.s8).t().contiguous()
                y[q] = (mxfp8_rows(x[q]) @ self._wf).to(bf)
            if len(d):
                if self._wb is None:
                    self._wb = mx_weight_bf16(self.w8, self.s8).to(f32).t().contiguous()
                xd = x[d].to(f32)
                acc = torch.zeros(len(d), self.rows, dtype=f32, device=x.device)
                for k0, k1 in zip(self.bounds[:-1], self.bounds[1:]):
                    acc = acc + xd[:, k0:k1] @ self._wb[k0:k1]
                y[d] = acc.to(bf)
            return y

    # -- Gated Residual
    def gnorm(Hf, w):       # Hf [n][hc][dim] fp32 (BF16 values), w [hc*dim] BF16 -> BF16 [n][hc][dim]
        inv = torch.rsqrt((Hf * Hf).sum(-1, keepdim=True) / float(cfg.dim) + float(np.float32(cfg.eps)))
        return ((Hf * inv) * (1.0 + w.to(f32).view(cfg.hc, cfg.dim))).to(bf)

    def mix(N, W, inject=True):
        """N [n][hc][dim] BF16 -> x [n][dim] BF16, inj [n][hc] BF16 (None for the final mixer)."""
        n = N.shape[0]
        Nf = N.reshape(n, -1)
        down = lin_bf16(Nf, W["down"])
        inj = lin_bf16(Nf, W["inject"]) if inject else None
        sc = (down.to(f32) / float(cfg.hc)).to(bf).to(f32)
        bott = (sc * sig_cute(sc)).to(bf)
        G = lin_bf16(bott, W["up"]).view(n, cfg.hc, cfg.dim)
        g = sig_cute(G.to(f32)).to(bf).to(f32)
        Nn = N.to(f32)
        total = torch.zeros(n, cfg.dim, dtype=f32, device=N.device)
        for s in range(cfg.hc):
            total = total + (Nn[:, s] * g[:, s]).to(bf).to(f32)
        return (total / float(cfg.hc)).to(bf), inj

    def combine_fma(H, o, inj):      # before the PLE layer (_cute.py:435-466)
        x = inj.to(f32) / float(cfg.hc)
        scale = 2.0 * rcp_approx(1.0 + exp_fast(-x))
        return fma(scale.unsqueeze(-1), o.to(f32).unsqueeze(1).expand_as(H), H.to(f32)).to(bf)

    def combine_norm(H, o, inj):     # every other write-back (_cute.py:503-570): the state only; norm recomputed
        scale = 2.0 * sig_cute(inj.to(f32) / float(cfg.hc))
        return (H.to(f32) + scale.unsqueeze(-1) * o.to(f32).unsqueeze(1)).to(bf)

    # -- the layer-weight store
    class Store:
        def __init__(self):
            self.t = {}
            self.handles = {}

        def get(self, name):
            path = ckpt.meta(name)[0]
            if path not in self.handles:
                from safetensors import safe_open
                self.handles[path] = safe_open(path, framework="pt", device=str(dev) if dev.type == "cuda" else "cpu")
            return self.handles[path].get_tensor(name).to(dev)

        def load(self, names):
            for n in names:
                self.t[n] = self.get(n)

        def free(self):
            self.t.clear()
            self.handles.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    store = Store()

    def W(name):
        return store.t[name]

    def scalar(name):
        return np.float32(float(W(name).reshape(-1)[0]))

    class State:
        def __init__(self, s, H):
            self.s, self.H = s, H                       # H [S][hc][dim] BF16
            self.w8a8 = torch.from_numpy(s.w8a8_mask()).to(dev)
            self.dec = torch.arange(s.P, s.S, device=dev)  # rows of the dumped forwards

    class Model:
        def notes(self):
            return {"approx": approx_mode, "approx_error": ptx.get("error"), "gdn": "recurrent at every position",
                    "router": "Triton-kernel formula for every row", "moe_sum": "5 FC2 slices, rank-order BF16 sum",
                    "shared_expert": "separate MLP" + (", fused gate" if SHARED_GATE_FUSED else ", eager gate"),
                    "head": "BF16"}

        def versions(self):
            v = {"torch": torch.__version__, "numpy": np.__version__}
            try:
                import b12x
                v["b12x"] = getattr(b12x, "__version__", "?")
            except Exception:  # noqa: BLE001
                v["b12x"] = None
            try:
                import triton
                v["triton"] = triton.__version__
            except Exception:  # noqa: BLE001
                v["triton"] = None
            return v

        def begin(self, samples):
            emb = store.get(f"{LM}embed_tokens.weight")
            states = []
            for s in samples:
                e = emb[torch.tensor(s.seq, device=dev)]
                states.append(State(s, e.unsqueeze(1).repeat(1, cfg.hc, 1).contiguous()))
            del emb
            ckpt.drop_cache([f"{LM}embed_tokens.weight"])
            return states

        def load_layer(self, l):
            self.names = list(layer_names(cfg, l))
            store.load(self.names)

        def free_layer(self, l):
            store.free()
            ckpt.drop_cache(self.names)

        def layer(self, l, states):
            p = f"{LM}layers.{l}."
            hcw = {side: {"norm": W(f"{p}{side}.hc_norm.weight"), "down": W(f"{p}{side}.input_mix_weight_down.weight"),
                          "inject": W(f"{p}{side}.block_inject_weight.weight"), "up": W(f"{p}{side}.input_mix_weight_up.weight")}
                   for side in ("attn_hyper_connection", "mlp_hyper_connection")}
            attn = gdn_layer(l) if cfg.types[l] == "linear_attention" else qsa_layer(l)
            ple = ple_layer(l, states) if l in cfg.ple_layers else None
            next_fma = (l + 1) in cfg.ple_layers
            moe = moe_layer(l)
            out = {}
            for st in states:
                s, chunk = st.s, ARGS_CHUNK[0]
                attn.begin(st)
                if ple is not None:
                    ple.begin(st)
                x2_all = torch.empty(s.S, cfg.dim, dtype=bf, device=dev)
                inj2_all = torch.empty(s.S, cfg.hc, dtype=bf, device=dev)
                for c0 in range(0, s.S, chunk):
                    c1 = min(s.S, c0 + chunk)
                    H = st.H[c0:c1]
                    if ple is not None:
                        H = (H.to(f32) + ple.run(st, c0, c1, H).to(f32)).to(bf)
                    N = gnorm(H.to(f32), hcw["attn_hyper_connection"]["norm"])
                    x, inj = mix(N, hcw["attn_hyper_connection"])
                    o = attn.run(st, c0, c1, x)
                    H2 = combine_norm(H, o, inj)
                    N2 = gnorm(H2.to(f32), hcw["mlp_hyper_connection"]["norm"])
                    x2_all[c0:c1], inj2_all[c0:c1] = mix(N2, hcw["mlp_hyper_connection"])
                    st.H[c0:c1] = H2
                attn.end(st)
                ids, wts = moe.run(st, x2_all, inj2_all, next_fma)   # writes st.H[:] = layer output
                rec = st.H[st.dec].reshape(len(st.dec), -1).to(f32).cpu().numpy()
                out[s.name] = (rec, ids[st.dec].cpu().numpy().astype(np.int32), wts[st.dec].cpu().numpy().astype(np.float32))
            return out

        def head(self, states):
            x = f"{LM}hyper_connection_mixer."
            names = [x + "hc_norm.weight", x + "input_mix_weight_down.weight", x + "input_mix_weight_up.weight"]
            store.load(names)
            mw = {"down": W(names[1]), "up": W(names[2])}
            rows = []
            for st in states:
                r = torch.tensor(st.s.pred_rows, device=dev)
                N = gnorm(st.H[r].to(f32), W(names[0]))    # streams already hold the last write-back (norm form)
                hx, _ = mix(N, mw, inject=False)
                rows.append(hx)
            store.free()
            head = store.get("lm_head.weight")
            res = {}
            for st, hx in zip(states, rows):
                vals, idxs = [], []
                for v0 in range(0, cfg.vocab, 32768):
                    lg = (hx.to(f32) @ head[v0:v0 + 32768].to(f32).t()).to(bf).to(f32)
                    tv, ti = torch.sort(lg, dim=-1, descending=True, stable=True)   # equal logits: lower id first
                    vals.append(tv[:, :5]), idxs.append(ti[:, :5] + v0)
                    del lg, tv, ti
                v, i = torch.cat(vals, -1), torch.cat(idxs, -1)    # candidates in ascending-id chunk order
                order = torch.sort(v, dim=-1, descending=True, stable=True).indices
                v, i = torch.gather(v, -1, order), torch.gather(i, -1, order)
                res[st.s.name] = {"argmax": i[:, 0].tolist(), "top5_ids": i[:, :5].tolist(), "top5_logits": v[:, :5].tolist()}
            del head
            ckpt.drop_cache(["lm_head.weight"])
            return res

    # ------------------------------------------------------------------------------------------- MoE block
    def moe_layer(l):
        m = f"{LM}layers.{l}.mlp."
        sh = {k: MX(W(f"{m}shared_expert.{k}.weight"), W(f"{m}shared_expert.{k}.weight_scale"))
              for k in ("gate_proj", "up_proj", "down_proj")}
        gate_w, sgate_w = W(m + "gate.weight"), W(m + "shared_expert_gate.weight")
        scal = []
        for e in range(cfg.experts):
            x = f"{m}experts.{e}."
            ig, iu, idn = scalar(x + "gate_proj.input_scale"), scalar(x + "up_proj.input_scale"), scalar(x + "down_proj.input_scale")
            a1 = np.float32(1.0) / max(ig, iu)
            a2 = np.float32(1.0) / idn
            scal.append((float(a1), float(scalar(x + "gate_proj.weight_scale_2") / a1),
                         float(a2), float(scalar(x + "down_proj.weight_scale_2") / a2)))
        I = cfg.inter
        deq = {}                          # expert -> (gate, up, down) dequantized; e2m1 x e4m3 is exact in BF16

        def expert_w(e):
            if e not in deq:
                p = f"{m}experts.{e}."
                deq[e] = tuple(nvfp4_weight(W(p + f"{w}.weight"), W(p + f"{w}.weight_scale")).to(bf)
                               for w in ("gate_proj", "up_proj", "down_proj"))
            return (t.to(f32) for t in deq[e])

        def router(x):
            v = lin_bf16(x, gate_w).to(f32)
            ex = exp_tl(v - v.amax(-1, keepdim=True))
            p = ex / ex.sum(-1, keepdim=True)
            p = torch.where(torch.isfinite(p), p, torch.zeros_like(p))
            ps, pi = torch.sort(p, dim=-1, descending=True, stable=True)   # lower expert id wins ties
            ps, pi = ps[:, :cfg.topk], pi[:, :cfg.topk]
            den = ps.sum(-1, keepdim=True)
            return pi.to(torch.int32), ps / torch.where(den > 0, den, torch.ones_like(den))

        def experts(x, ids, w):
            """x [n][dim] BF16 -> routed sum [n][dim] BF16."""
            n = x.shape[0]
            contrib = torch.zeros(n, cfg.topk, cfg.dim, dtype=bf, device=x.device)
            flat = ids.reshape(-1).long()
            order = torch.argsort(flat, stable=True)
            counts = torch.bincount(flat, minlength=cfg.experts).cpu().tolist()
            xf = x.to(f32)
            start = 0
            for e, c in enumerate(counts):
                if not c:
                    continue
                sel = order[start:start + c]
                start += c
                rows, ranks = sel // cfg.topk, sel % cfg.topk
                a1, al1, a2, al2 = scal[e]
                wg, wu, wd = expert_w(e)
                xq = nvfp4_fast_quant(xf[rows], a1)
                g = al1 * (xq @ wg.t())
                u = al1 * (xq @ wu.t())
                h = ((g * rcp_approx(1.0 + exp_fast(-g))) * u).to(bf).to(f32)
                hq = nvfp4_fast_quant(h, a2)
                y = None
                for s0 in range(0, I, 128):
                    part = (al2 * (hq[:, s0:s0 + 128] @ wd[:, s0:s0 + 128].t())).to(bf)
                    y = part if y is None else (y.to(f32) + part.to(f32)).to(bf)
                wv = w[rows, ranks].unsqueeze(-1)
                contrib[rows, ranks] = (wv * y.to(f32)).to(bf)
            out = contrib[:, 0]
            for r in range(1, cfg.topk):
                out = (out.to(f32) + contrib[:, r].to(f32)).to(bf)
            return out

        def shared(x, w8a8):
            g = sh["gate_proj"](x, w8a8).to(f32)
            u = sh["up_proj"](x, w8a8).to(f32)
            mid = (g / (1.0 + torch.exp(-g)) * u).to(bf)
            d = sh["down_proj"](mid, w8a8)
            gl = lin_bf16(x, sgate_w).to(f32)
            if SHARED_GATE_FUSED:
                return (torch.sigmoid(gl) * d.to(f32)).to(bf)
            return (torch.sigmoid(gl).to(bf).to(f32) * d.to(f32)).to(bf)

        class Moe:
            def run(self, st, x2, inj2, next_fma):
                S = st.s.S
                ids_all = torch.empty(S, cfg.topk, dtype=torch.int32, device=dev)
                w_all = torch.empty(S, cfg.topk, dtype=f32, device=dev)
                for c0 in range(0, S, ARGS_MOE[0]):
                    c1 = min(S, c0 + ARGS_MOE[0])
                    x = x2[c0:c1]
                    ids, w = router(x)
                    o = (experts(x, ids, w).to(f32) + shared(x, st.w8a8[c0:c1]).to(f32)).to(bf)
                    H2 = st.H[c0:c1]
                    st.H[c0:c1] = combine_fma(H2, o, inj2[c0:c1]) if next_fma else combine_norm(H2, o, inj2[c0:c1])
                    ids_all[c0:c1], w_all[c0:c1] = ids, w
                return ids_all, w_all

        if FUSED_SHARED_EXPERT:
            fail(1, "FUSED_SHARED_EXPERT is not simulated")
        return Moe()

    # ------------------------------------------------------------------------------------------- GDN layer
    def gdn_layer(l):
        """Recurrent form at every position (decode path: vllm/model_executor/layers/mamba/gdn/
        qwen_gdn_linear_attn.py:2239-2313 -> b12x sequence/gdn_decode, cutedsl backend)."""
        a = f"{LM}layers.{l}.linear_attn."
        proj = {k: MX(W(f"{a}{k}.weight"), W(f"{a}{k}.weight_scale")) for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")}
        conv_w = W(a + "conv1d.weight").view(-1, cfg.conv_k).to(f32)          # [10240][4]
        neg_A = -torch.exp(W(a + "A_log").to(f32))                             # A_log: fp32 parameter loaded from BF16
        dt_bias = W(a + "dt_bias").to(f32)
        norm_w = W(a + "norm.weight")
        nk, nv, dk, dv = cfg.lk_heads, cfg.lv_heads, cfg.lkd, cfg.lvd
        rep = nv // nk
        scale = float(np.float32(dk ** -0.5))

        class Gdn:
            def begin(self, st):
                st.ring = torch.zeros(cfg.conv_k - 1, conv_w.shape[0], dtype=bf, device=dev)   # raw inputs, zeros at start
                st.S = torch.zeros(nv, dv, dk, dtype=f32, device=dev)                       # S[h][v][k] fp32

            def end(self, st):
                del st.ring, st.S

            def run(self, st, c0, c1, x):
                n, m = c1 - c0, st.w8a8[c0:c1]
                qkv = proj["in_proj_qkv"](x, m)
                z = proj["in_proj_z"](x, m)
                av = proj["in_proj_a"](x, m).to(f32)
                bv = proj["in_proj_b"](x, m).to(f32)
                # short conv (vllm ops/causal_conv1d.py:1059-1072): each tap product rounded to BF16 (Triton bf16 * bf16,
                # inference), fp32 sum oldest tap first, SiLU in fp32, BF16 out; the state holds the raw inputs
                X = torch.cat([st.ring, qkv], 0)
                acc = torch.zeros(n, X.shape[1], dtype=f32, device=dev)
                for j in range(cfg.conv_k):
                    acc = acc + (X[j:j + n].to(f32) * conv_w[:, j]).to(bf).to(f32)
                co = (acc / (1.0 + exp_tl(-acc))).to(bf).to(f32)
                st.ring = X[-(cfg.conv_k - 1):].clone()
                q = co[:, :nk * dk].view(n, nk, dk)
                k = co[:, nk * dk:2 * nk * dk].view(n, nk, dk)
                v = co[:, 2 * nk * dk:].view(n, nv, dv)
                # L2 norm (b12x gdn_decode/_cute_kernels.py:577-609): eps inside the rsqrt, q scaled after
                q = (q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)) * scale
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
                q = q.repeat_interleave(rep, 1)                 # value head h uses key head h // 3 (_cute_kernels.py:1024)
                k = k.repeat_interleave(rep, 1)
                # gates (_cute_kernels.py:560-631): softplus threshold 20, decay exp(-exp(A_log) * sp), beta rounded to BF16
                xg = av + dt_bias
                sp = torch.where(xg > 20.0, xg, torch.log1p(torch.exp(xg)))
                decay = torch.exp(neg_A * sp)
                beta = rcp_approx(1.0 + torch.exp(-bv)).to(bf).to(f32)
                o = torch.empty(n, nv, dv, dtype=f32, device=dev)
                S = st.S
                for t in range(n):                              # _cute_kernels.py:634-675
                    S.mul_(decay[t].view(nv, 1, 1))
                    mem = torch.bmm(S, k[t].unsqueeze(-1)).squeeze(-1)
                    d = (v[t] - mem) * beta[t].unsqueeze(-1)
                    S.add_(d.unsqueeze(-1) * k[t].unsqueeze(1))
                    o[t] = torch.bmm(S, q[t].unsqueeze(-1)).squeeze(-1)
                o = o.to(bf).to(f32)
                # gated RMSNorm (b12x gdn_decode/_kernels.py:455-516): plain w, sigmoid(z), three roundings
                nrm = (o * torch.rsqrt((o * o).sum(-1, keepdim=True) / float(dv) + 1e-6)).to(bf)
                wtd = (nrm.to(f32) * norm_w.to(f32)).to(bf).to(f32)
                y = (wtd * sig_tl(z.view(n, nv, dv).to(f32))).to(bf)
                return proj["out_proj"](y.view(n, nv * dv), m)

        return Gdn()

    # ------------------------------------------------------------------------------------------- QSA layer
    def rope_table(n_pos):
        """vLLM rotary cache: inv_freq = 1 / theta^(arange(0, rot, 2) / rot), cos | sin rounded to BF16."""
        rot = cfg.rot_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rot, 2, dtype=f32, device=dev) / rot))
        fr = torch.arange(n_pos, dtype=f32, device=dev)[:, None] * inv[None, :]
        return fr.cos().to(bf).to(f32), fr.sin().to(bf).to(f32)

    def qsa_layer(l):
        a = f"{LM}layers.{l}.self_attn."
        proj = {k: MX(W(f"{a}{k}.weight"), W(f"{a}{k}.weight_scale"))
                for k in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj")}
        qn_w, kn_w = W(a + "q_norm.weight").to(f32), W(a + "k_norm.weight").to(f32)
        iqn_w, ikn_w = W(a + "indexer.q_layernorm.weight").to(f32), W(a + "indexer.k_layernorm.weight").to(f32)
        H, KV, D, R2 = cfg.heads, cfg.kv_heads, cfg.hd, cfg.rot_dim // 2
        IH, ID, ratio = cfg.idx_heads, cfg.idx_dim, cfg.idx_ratio
        groups_cap = cfg.idx_budget // ratio                 # 512 groups; all visible positions while pos + 1 <= 2051
        width = cfg.idx_budget + ratio - 1
        sl2 = float(np.float32(D ** -0.5 * LOG2E))
        iscale = float(np.float32(1.0 / math.sqrt(ID)))

        def norm_rope(x, w, cos, sin):    # Inductor triton_poi_fused_4: fp32 norm, rotation in fp32, one rounding
            xf = x.to(f32)
            n = (xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) / float(D) + 1e-6)) * (w + 1.0)
            c, s = cos[:, None, :], sin[:, None, :]
            lo, hi = n[..., :R2], n[..., R2:2 * R2]
            return torch.cat([lo * c - hi * s, hi * c + lo * s, n[..., 2 * R2:]], -1).to(bf)

        def rope_bf16(nb, cos, sin):      # b12x attention/qsa/_kernels.py (ROPE_IS_BF16): rb(rb(n c) + rb(p s))
            n = nb.to(f32)
            lo, hi = n[..., :R2], n[..., R2:2 * R2]
            c, s = cos, sin
            while c.dim() < n.dim():
                c, s = c.unsqueeze(-2), s.unsqueeze(-2)
            rl = ((lo * c).to(bf).to(f32) + (-hi * s).to(bf).to(f32)).to(bf)
            rh = ((hi * c).to(bf).to(f32) + (lo * s).to(bf).to(f32)).to(bf)
            return torch.cat([rl, rh, nb[..., 2 * R2:]], -1)

        def idx_norm(x, w):
            xf = x.to(f32)
            return ((xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) / float(ID) + 1e-6)) * (1.0 + w)).to(bf)

        class Qsa:
            def begin(self, st):
                S = st.s.S
                st.cos, st.sin = rope_table(S)
                st.kc = torch.empty(S, KV, D, dtype=torch.uint8, device=dev)     # E4M3 bytes (uint8: gather-safe)
                st.vc = torch.empty(S, KV, D, dtype=torch.uint8, device=dev)
                st.rk = torch.empty(S, ID, dtype=bf, device=dev)      # raw indexer keys, BF16
                st.gk = torch.empty(S // ratio + 1, ID, dtype=bf, device=dev)

            def end(self, st):
                del st.cos, st.sin, st.kc, st.vc, st.rk, st.gk

            def run(self, st, c0, c1, x):
                n, m = c1 - c0, st.w8a8[c0:c1]
                cos, sin = st.cos[c0:c1], st.sin[c0:c1]
                qg = proj["q_proj"](x, m).view(n, H, 2 * D)
                q = norm_rope(qg[..., :D], qn_w, cos, sin)
                gate = qg[..., D:].reshape(n, H * D)
                k = norm_rope(proj["k_proj"](x, m).view(n, KV, D), kn_w, cos, sin)
                v = proj["v_proj"](x, m).view(n, KV, D)
                st.kc[c0:c1] = k.to(f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)   # scale 1.0
                st.vc[c0:c1] = v.to(f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
                iqk = proj["indexer.index_qk_proj"](x, m)
                iq = rope_bf16(idx_norm(iqk[:, :IH * ID].view(n, IH, ID), iqn_w), cos, sin)
                st.rk[c0:c1] = iqk[:, IH * ID:]
                g0, g1 = c0 // ratio, c1 // ratio                  # groups completed inside this chunk
                if g1 > g0:              # pooled = bf16(fp32 sum in position order / 4), norm, RoPE at position 4g
                    blk = st.rk[ratio * g0:ratio * g1].to(f32).view(g1 - g0, ratio, ID)
                    acc = blk[:, 0]
                    for j in range(1, ratio):
                        acc = acc + blk[:, j]
                    pooled = (acc / float(ratio)).to(bf)
                    p0 = torch.arange(g0, g1, device=dev) * ratio
                    st.gk[g0:g1] = rope_bf16(idx_norm(pooled, ikn_w), st.cos[p0], st.sin[p0])
                out = torch.empty(n, H, D, dtype=bf, device=dev)
                for b0 in range(0, n, 64):
                    b1 = min(n, b0 + 64)
                    out[b0:b1] = self.attend(st, c0 + b0, c0 + b1, q[b0:b1], iq[b0:b1])
                gated = (out.reshape(n, H * D).to(f32) * sig_tl(gate.to(f32))).to(bf)
                return proj["o_proj"](gated, m)

            def attend(self, st, p0, p1, q, iq):
                pos = torch.arange(p0, p1, device=dev)
                nq = p1 - p0
                if p1 <= width:              # every visible position selected
                    idx = torch.arange(p1, device=dev).expand(nq, p1)
                    valid = idx <= pos[:, None]
                else:
                    G = (pos + 1) // ratio
                    gmax = int(G.max())
                    gk = st.gk[:gmax].to(f32)
                    sc = torch.zeros(nq, gmax, dtype=f32, device=dev)
                    for h in range(IH):      # heads in order, relu(dot) * (1 / sqrt(128))
                        sc = sc + torch.relu(iq[:, h].to(f32) @ gk.t()) * iscale
                    gid = torch.arange(gmax, device=dev)
                    sc = torch.where(gid[None, :] < G[:, None], sc, torch.full_like(sc, -float("inf")))
                    order = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :groups_cap]
                    few = G <= groups_cap
                    tok = (order[:, :, None] * ratio + torch.arange(ratio, device=dev)).reshape(nq, -1)
                    gvalid = torch.gather(sc, 1, order) > -float("inf")
                    tvalid = gvalid[:, :, None].expand(nq, groups_cap, ratio).reshape(nq, -1)
                    tail = G[:, None] * ratio + torch.arange(ratio - 1, device=dev)
                    idx = torch.cat([tok, tail], 1)
                    valid = torch.cat([tvalid, tail <= pos[:, None]], 1)
                    if bool(few.any()):      # rows with <= 512 groups: everything visible (only near the boundary)
                        full = torch.arange(width, device=dev).expand(nq, width)
                        idx = torch.where(few[:, None], full, idx)
                        valid = torch.where(few[:, None], full <= pos[:, None], valid)
                idx = torch.where(valid, idx, torch.zeros_like(idx))
                K = st.kc[idx].view(torch.float8_e4m3fn).to(f32)     # [nq][w][KV][D], E4M3 -> exact
                V = st.vc[idx].view(torch.float8_e4m3fn).to(f32)
                Q = q.to(f32).view(nq, KV, H // KV, D)
                s = torch.einsum("ngqd,nwgd->ngqw", Q, K)
                s = torch.where(valid[:, None, None, :], s, torch.full_like(s, -float("inf")))
                mx = s.amax(-1, keepdim=True)
                p = ex2_approx(s * sl2 - mx * sl2)
                den = p.sum(-1, keepdim=True)
                acc = torch.einsum("ngqw,nwgd->ngqd", p.to(bf).to(f32), V)
                return (acc * rcp_approx(den)).to(bf).view(nq, H, D)

        return Qsa()

    # ------------------------------------------------------------------------------------------- PLE layer
    def ple_layer(l, states):
        """b12x sequence/ple*/reference.py; vllm/models/qwen3_8_flash_next/ple_layer.py. Context [EOS, EOS] at the
        sequence start (model_state.py:414-438), conv state zeros, dilation = ngram_size."""
        q = f"{LM}layers.{l}.ple."
        e = q + "ple_embedding."
        mult = ckpt.small(e + "layer_multipliers", "<i8")
        offs = ckpt.small(e + "ngram_heads_offsets", "<i8")
        sizes = ckpt.small(e + "ngram_heads_vocab_sizes", "<i8")
        scale2 = float(W(e + "ngram_embedding.weight_scale_2").reshape(-1)[0])
        tables = ngram_table_names(cfg, l)
        per = ckpt.meta(tables[0][0])[2][0]
        nh = (cfg.ngram - 1) * cfg.heads_per_ngram
        hdim = cfg.dim // nh
        wk, wv = W(q + "key_proj.weight"), W(q + "value_proj.weight")
        nk, nq_, nc = (W(q + n + ".weight").to(f32).view(cfg.hc, cfg.dim) for n in ("norm_key", "norm_query", "norm_conv"))
        cw = W(q + "conv1d.weight").view(-1, cfg.ple_conv_k).to(f32)          # [10240][4]
        dil = cfg.ngram
        hist = dil * (cfg.ple_conv_k - 1)
        sq = float(np.float32(math.sqrt(cfg.dim)))

        def gn(x, w):
            xf = x.to(f32)
            return ((xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) / float(cfg.dim) + float(np.float32(cfg.eps)))) * (1.0 + w)).to(bf)

        def gather(rows):                 # rows int64 [n][16] -> codes uint8 [n][16][80], scales [n][16][10]
            flat = rows.reshape(-1)
            shard, row = flat // per, flat % per
            codes = np.empty((len(flat), hdim // 2), np.uint8)
            scales = np.empty((len(flat), hdim // 16), np.uint8)
            for sidx in np.unique(shard):
                sel = np.nonzero(shard == sidx)[0]
                codes[sel] = ckpt.rows(tables[sidx][0], row[sel])
                scales[sel] = ckpt.rows(tables[sidx][1], row[sel])
            return codes, scales

        class Ple:
            def begin(self, st):
                st.ng = ngram_rows(st.s.seq, mult, offs, sizes, cfg.eos, cfg.ngram, cfg.heads_per_ngram)
                st.ple_ring = torch.zeros(hist, cfg.hc * cfg.dim, dtype=bf, device=dev)

            def run(self, st, c0, c1, Hc):
                n = c1 - c0
                codes, scales = gather(st.ng[c0:c1])
                cu = torch.from_numpy(codes).to(dev)
                sc = torch.from_numpy(scales).to(dev).view(torch.float8_e4m3fn).to(f32)
                val = torch.stack([E2M1[(cu & 0xF).long()], E2M1[(cu >> 4).long()]], -1).view(-1, hdim // 16, 16)
                emb = ((val * sc.unsqueeze(-1)) * scale2).to(bf).view(n, cfg.dim)   # bf16(fp32(e2m1 * e4m3) * scale2)
                key = lin_bf16(emb, wk).view(n, cfg.hc, cfg.dim)
                value = lin_bf16(emb, wv)
                kn, qn = gn(key, nk), gn(Hc, nq_)
                sim = (kn.to(f32) * qn.to(f32)).sum(-1) / sq
                gate = sig_tl(torch.copysign(torch.sqrt(sim.abs().clamp(min=1e-6)), sim)).to(bf)
                u = (gate.to(f32)[..., None] * value.to(f32)[:, None, :]).to(bf)
                un = gn(u, nc).view(n, -1)
                X = torch.cat([st.ple_ring, un], 0)
                acc = torch.zeros(n, X.shape[1], dtype=f32, device=dev)
                for j in range(cfg.ple_conv_k):  # oldest tap first: positions t - 9, t - 6, t - 3, t
                    o0 = j * dil
                    acc = acc + X[o0:o0 + n].to(f32) * cw[:, j]
                conv = acc.to(bf).to(f32)
                act = (conv * sig_tl(conv)).to(bf)
                st.ple_ring = X[-hist:].clone()
                return (u.view(n, -1).to(f32) + act.to(f32)).to(bf).view(n, cfg.hc, cfg.dim)

        return Ple()

    return Model()


ARGS_CHUNK = [4096]
ARGS_MOE = [16384]


# --------------------------------------------------------------------------------- stand-in (no torch, for checks)

def standin_model(cfg, ckpt):
    """Exercises the I/O and the schedule without torch: every tensor a layer would load is resolved against the
    index (names, dtypes, shapes), no weight data is read except through the hash / row-gather paths, and the
    "streams" carry (layer, position, sample) markers so record order can be checked."""

    class Model:
        def notes(self):
            return {"standin": True}

        def versions(self):
            return {"numpy": np.__version__}

        def begin(self, samples):
            for name, (dt, shape) in top_names(cfg).items():
                ckpt.check(name, dt, shape)
            return [{"s": s, "k": k} for k, s in enumerate(samples)]

        def load_layer(self, l):
            for name, (dt, shape) in layer_names(cfg, l).items():
                ckpt.check(name, dt, shape)

        def free_layer(self, l):
            pass

        def layer(self, l, states):
            out = {}
            for st in states:
                s = st["s"]
                if l in cfg.ple_layers:
                    e = f"{LM}layers.{l}.ple.ple_embedding."
                    rows = ngram_rows(s.seq, ckpt.small(e + "layer_multipliers", "<i8"),
                                      ckpt.small(e + "ngram_heads_offsets", "<i8"),
                                      ckpt.small(e + "ngram_heads_vocab_sizes", "<i8"), cfg.eos, cfg.ngram, cfg.heads_per_ngram)
                    st["ngram_rows"] = rows
                rec = np.zeros((s.T, cfg.hc * cfg.dim), np.float32)
                rec[:, 0] = l
                rec[:, 1] = np.asarray(s.positions, np.float32)
                rec[:, 2] = st["k"]
                ids = (np.arange(cfg.topk, dtype=np.int32)[None, :] + l + np.asarray(s.positions, np.int32)[:, None]) % cfg.experts
                w = np.full((s.T, cfg.topk), 1.0 / cfg.topk, np.float32)
                out[s.name] = (rec, ids, w)
            return out

        def head(self, states):
            return {st["s"].name: {"argmax": list(st["s"].gen), "top5_ids": [[t] * 5 for t in st["s"].gen],
                                   "top5_logits": [[0.0] * 5 for _ in st["s"].gen]} for st in states}

    return Model()


# ------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Qwen3.8-Flash-Next NVFP4 quantization-simulation reference")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", type=int, default=None, help="run only the first N layers (quick partial run)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--chunk", type=int, default=4096, help="positions per attention-side chunk")
    ap.add_argument("--moe-rows", type=int, default=16384, help="rows per MoE chunk")
    ap.add_argument("--standin", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.tokens < 2:
        fail(2, "--tokens must be >= 2")
    cfg = Cfg(a.ckpt)
    layers = cfg.layers if a.layers is None else a.layers
    if not 1 <= layers <= cfg.layers:
        fail(2, f"--layers must be in 1..{cfg.layers}")
    samples = load_samples(a)
    if len({s.name for s in samples}) != len(samples):
        fail(2, "duplicate sample names")
    ckpt = Checkpoint(a.ckpt)
    check_inputs(a, cfg, ckpt, samples, layers)
    if not a.check_only:
        os.makedirs(a.out, exist_ok=True)
        for s in samples:
            if os.path.exists(out_paths(a.out, s.name)["bin"]):
                fail(2, f"{out_paths(a.out, s.name)['bin']} exists; refusing to overwrite")
    if a.check_only:
        print("ref: inputs ok", flush=True)
        return 0
    ARGS_CHUNK[0], ARGS_MOE[0] = max(1, a.chunk), max(1, a.moe_rows)
    model = standin_model(cfg, ckpt) if a.standin else torch_model(cfg, ckpt, a.device)
    try:
        t = run(a, cfg, ckpt, samples, model, layers)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        fail(1, f"runtime failure: {e!r}")
    print(f"ref: done in {t['total_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
