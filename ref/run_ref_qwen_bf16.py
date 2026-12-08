"""Official reference for Qwen3.8-Flash-Next, the BF16 checkpoint (Qwen/Qwen3.8-Flash-Next @ 812d96e).

The arithmetic is Transformers' own (models/qwen4_exp/modeling_qwen4_exp.py of the pinned source tree, imported as installed;
nothing of the model code is changed or copied): Qwen4ExpForCausalLM, the text model of the checkpoint, built on the meta device
and filled from the checkpoint's shards by name ("model.X" is the checkpoint's "model.language_model.X"). Two kinds of weights do
not fit in the 121.7 GiB of unified memory (335 GiB in all) and are read as needed instead, without touching the code that uses
them:
  - the routed experts (48 layers x 512 x 9,830,400 B): every Qwen4ExpTextExperts module gets a forward pre-hook that, from the
    routed ids the module is called with, fills the rows of those experts in one shared pair of full-size buffers
    gate_up [512][1280][2560] / down [512][2560][640] (5.0 GB) and points the module's gate_up_proj / down_proj at them. The
    experts' forward (whichever config._experts_implementation selects: Transformers' default grouped_mm, or eager) reads only
    the rows of the experts it routes to, so its values and its summation order are the unmodified module's. The experts' bytes
    come from an LRU on the GPU (--lru experts, default 4000 = 39 GB), filled by pread of the expert's two segments (the
    tensor's start + e x the segment) and dropped from the page cache after each read.
  - the n-gram table (128 shards x 2,500,012 x 160 BF16, 102 GB): Qwen4ExpTextNGramEmbedding.ngram_embedding is replaced by a
    module that gathers the rows from numpy memmaps of the shard files; row r is shard r // 2,500,012, row r % 2,500,012
    (Transformers concatenates shard_0 .. shard_127 in numeric order at load: conversion_mapping.py Concatenate(dim=0) over
    the state dict sorted by dot_natural_key).
Everything else (about 8.8 GB of BF16, the output head and the embedding table included) is on the GPU as stored.

usage: run_ref_qwen_bf16.py --ckpt DIR --bench DIR --anchor DIR --out DIR --samples a,b,c [--tokens 64]
         [--mode tf|step|blocks:N] [--prefill-chunk N] [--attn sdpa|eager] [--experts-impl grouped_mm|eager]
         [--lru N] [--save-logits] [--mtp-depth K] [--repeat R] [--generate N] [--poison-unrouted] [--verify-experts N] [--check-only]
The implementations are set explicitly, not left to a default: --experts-impl (default grouped_mm) and --attn (default sdpa) are
Transformers' defaults of a model made by from_pretrained without either argument (the official configuration the B line
follows); the values the built model's modules then read (their config's _experts_implementation / _attn_implementation) and the
functions those values dispatch to are written into every ref.json (experts_implementation, experts_forward, attn_implementation,
attn_forward).
--verify-experts N: before the samples, N (layer, expert) pairs (layer 0, the last layer and random ones; the draft head's group
too with --mtp-depth) read through the expert LRU are compared byte for byte with safetensors' own read of the same expert
(safe_open(shard).get_slice(name)[e]); the result goes into every ref.json (expert_bytes_check).
--generate N: no anchor; the reference's own greedy tokens (the decode form, up to N, written to <s>.ids.json) take its place (the
draft head's acceptance on prompts of its own). --poison-unrouted: before each experts call every row of the shared buffers is
NaN and only the routed experts' rows are filled: identical outputs to a run without it show the experts' code reads no other row.
Exit codes: 0 ok, 2 bad inputs (missing files, names, shapes, an existing output), 1 runtime failure.

What is computed (teacher forcing)
---------------------------------
For each sample the token sequence is the first turn's prompt (<bench>/inputs/<s>.json turns[0]["ids"]) and then the anchor's
first generated ids (<anchor>/<s>.ids.json gen_ids[0][:tokens], the bench_suite format: the engine's output for the anchor of
the B line, its teacher forcing). With G of them, prompt + gen[:G-1] are fed and the logits taken at the last prompt position
and at every fed generated position (G predictions). How they are fed (--mode), each a legitimate way the official code runs:
  tf         the prompt in forwards of --prefill-chunk tokens (0: one forward; the cache carries the rest), then gen[:G-1] in one
             forward: every position through the chunked GDN algorithm (Transformers' prefill form);
  step       the prompt as in tf, then every generated position its own forward (the recurrent GDN, the decode form);
  blocks:N   the prompt as in tf, then the generated positions N at a time (Transformers keeps the last positions'
             states recurrently, cache.get_recurrent_states_to_keep: the multi-position verification form).
--prefill-chunk 0 with --mode tf feeds prompt and generated positions in one forward (the whole sequence's prefill).
Together with --attn and two runs of one setting (--repeat 2) these give the official implementation's own spread, the
yardstick of the engine's (B design, section 1.4: (1) tf vs step, (2) chunk 2048 vs 512, (3) blocks:2..4 vs step, (4) sdpa vs
eager, (5) repeat, (6) BF16 ties of the output head's top two).

Output, per sample, in --out (each written under a temporary name and renamed; an existing <s>.ref.json is refused)
-----------------------------------------------------------------------------------------------------------------------
  <s>.ref.bin     one JSON line (format stbl-qwen-ref-v1, the header scripts/qwen/layer_cmp.py reads), then float32 records
                  [T][48][4 * 2560] (BF16 values): record (t, l) is the decoder layer l's output (the 4 streams after its MoE
                  write-back, before layer l + 1's PLE update: the engine's dump_before_input), for the forward position that
                  feeds tokens[t] = gen[t] at P + t, t = 0 .. G - 2 (the positions the engine dumps: its single-position
                  decode forwards).
  <s>.ref.routes  int32 [T][48][10] the routed experts in rank order (torch.topk sorted); <s>.ref.rw float32 [T][48][10] their
                  weights (the router's BF16 output, widened).
  <s>.routes.npy  int16 [S][48][10] the routed experts of every position (prompt included): u(n), the union of n adjacent
                  positions' experts per layer, and the cache replay come from it (scripts/qwen_b1/ref_stats_b.py un).
  <s>.ref.json    prompt / anchor ids, the argmax and BF16 top-5 logits at the G predictions, the first position where the
                  argmax leaves the anchor, the predictions whose BF16 top two are equal (ties: the argmax takes the lower id)
                  and the lead (top one minus top two) at each, the mode and settings, config._experts_implementation and
                  _attn_implementation as the model resolved them, the versions (transformers, torch), the n-gram constants
                  read and their agreement with the ones Transformers computes from config, the expert reads and LRU hits.
  <s>.logits.npy  (--save-logits) uint16 [G][vocab]: the BF16 logits of the G predictions, for the full-vocabulary comparison of
                  two runs (scripts/qwen_b1/ref_stats_b.py cmp: max |delta|, KL, first divergence, the lead there).
  <s>.mtp.json    (--mtp-depth K) the draft head's acceptance on the anchor's tokens (below).
--repeat R writes the R runs into <out>/r<i>/.

The draft head (--mtp-depth K; Transformers drops mtp.*, so its layer is assembled here from Transformers' own modules with the
checkpoint's mtp.* weights, after vLLM's models/qwen4_exp/nvidia/mtp.py: X = bf16(fc_hidden((1 + w) RMSNorm over the 4 x 2560
values of H) per stream + fc_embedding((1 + w) RMSNorm(e))), a Qwen4ExpTextDecoderLayer of type full_attention (QSA with its
indexer, the MoE with its own 512 experts through the same LRU), its hyper_connection_mixer and the main output head). Depth 1
at position p reads the main model's streams after its last layer (the decoder layer 47 output, before the final mixer) at p
and the embedding of token p + 1; depth k reads depth k - 1's output streams at p and the embedding of token p + k. Each depth is
one teacher-forced pass over the sequence (its attention sees its own depth's keys of the earlier positions): the conditional
acceptance a_k = P(draft k right | drafts 1 .. k - 1 right) over the generated positions, the expected tokens per round for
1 .. K drafts, and each draft's top-1 probability and top-two lead (the DraftCalib fit). vLLM's chain instead lets a later draft
step see the earlier steps' keys and the anchor's selection; the rates are the same kind, not the same numbers.

Memory (inference from the tensor headers, not measured): resident weights 8.8 GB; the expert buffers 5.0 GB; the LRU --lru x
9.83 MB (4000: 39 GB); per forward of L positions the 4 streams 20 KiB a position (BF16) a few times over, the MoE's routed rows
L x 10 x (2560 + 1280) x 2 B, the attention (sdpa with the indexer's boolean mask: memory-efficient, no L x L weights; eager:
24 x L x L x 4 B in fp32, 46 GB at L = 22,000, so eager only for short prompts or with --prefill-chunk); the indexer's
selection mask L x (past + L) bool. Peak about 55-65 GB with the default LRU at 22,000 positions in 2048-token chunks.
Speed (inference): a fed position touches about 480 experts; with the LRU's hits a decode-form step about 1-2 s, a prefill chunk
reads nearly every expert of every layer it routes (225 GiB at most, about 0.5-1.5 min).
"""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time

FORMAT = "stbl-qwen-ref-v1"
PFX = "model.language_model."


def fail(code, msg):
    print(f"run_ref_qwen_bf16: {msg}", file=sys.stderr)
    sys.exit(code)


# ---------------------------------------------------------------- the checkpoint's headers (standard library only)
class Shards:
    """The safetensors shards of a checkpoint: name -> (path, dtype, shape, absolute file offset, bytes)."""

    def __init__(self, ckpt):
        idx = os.path.join(ckpt, "model.safetensors.index.json")
        if not os.path.isfile(idx):
            fail(2, f"no {idx}")
        files = sorted(set(json.load(open(idx))["weight_map"].values()))
        self.t = {}
        for f in files:
            p = os.path.join(ckpt, f)
            with open(p, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                h = json.loads(fh.read(n))
            for name, v in h.items():
                if name == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.t[name] = (p, v["dtype"], v["shape"], 8 + n + a, b - a)

    def need(self, name, dtype=None, shape=None):
        if name not in self.t:
            fail(2, f"checkpoint: no tensor {name}")
        p, dt, sh, off, nb = self.t[name]
        if (dtype and dt != dtype) or (shape is not None and list(sh) != list(shape)):
            fail(2, f"checkpoint: {name} is {dt} {sh}, expected {dtype} {shape}")
        return self.t[name]


def load_samples(a):
    out = []
    for name in [s for s in a.samples.split(",") if s]:
        if os.sep in name or name.startswith("."):
            fail(2, f"bad sample name {name!r}")
        ip, ap = os.path.join(a.bench, "inputs", f"{name}.json"), os.path.join(a.anchor, f"{name}.ids.json")
        if not os.path.isfile(ip) or (not a.generate and not os.path.isfile(ap)):
            fail(2, f"{name}: no prompt {ip} or anchor {ap}")
        try:
            prompt = [int(x) for x in json.load(open(ip))["turns"][0]["ids"]]
            if a.generate:  # no anchor: the reference's own greedy tokens (generate_greedy) take its place
                out.append((name, prompt, None))
                continue
            anc = json.load(open(ap))
            gen = [int(x) for x in anc["gen_ids"][0][:a.tokens]]
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            fail(2, f"{name}: unreadable prompt / anchor: {e!r}")
        fed = anc.get("fed_ids")
        if fed and [int(x) for x in fed[0]] != prompt:
            fail(2, f"{name}: anchor fed_ids[0] differs from the prompt of {ip}")
        if not prompt or len(gen) < 2:
            fail(2, f"{name}: prompt of {len(prompt)} tokens, {len(gen)} anchor tokens (need >= 1 and >= 2)")
        out.append((name, prompt, gen))
    if not out:
        fail(2, "no samples")
    return out


def check_inputs(a, sh, cfg, samples):
    """Every tensor the run reads is there with its dtype and shape; the n-gram parts; the outputs are free."""
    t = cfg["text_config"]
    L, E, D, I = t["num_hidden_layers"], t["num_experts"], t["hidden_size"], t["moe_intermediate_size"]
    pre = [f"{PFX}layers.{l}.mlp.experts." for l in range(L)] + (["mtp.layers.0.mlp.experts."] if a.mtp_depth else [])
    for p in pre:
        sh.need(p + "gate_up_proj", "BF16", [E, 2 * I, D])
        sh.need(p + "down_proj", "BF16", [E, D, I])
    parts = sorted(n for n in sh.t if ".ngram_embedding.shard_" in n)
    rows = {tuple(sh.t[n][2]) for n in parts}
    if len(parts) != t["split_ngram_parts"] or len(rows) != 1 or list(rows)[0][1] != 160:
        fail(2, f"checkpoint: {len(parts)} n-gram parts of shapes {rows}")
    dense = [n for n in sh.t if not n.startswith("model.visual.") and ".experts." not in n and ".ngram_embedding.shard_" not in n
             and (a.mtp_depth or not n.startswith("mtp."))]
    for name, prompt, gen in samples:
        if os.path.exists(os.path.join(a.out, f"{name}.ref.json")):
            fail(2, f"{name}: {a.out}/{name}.ref.json exists (outputs are not overwritten)")
        if max(prompt + (gen or [])) >= t["vocab_size"]:
            fail(2, f"{name}: a token past the vocabulary")
    return dense, parts, list(rows)[0][0]


# ---------------------------------------------------------------- the model (torch, transformers)
def build(a, sh, cfgj, dense, parts, part_rows, log):
    import numpy as np
    import torch
    import transformers
    from transformers.models.qwen4_exp import configuration_qwen4_exp as C
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M

    dev = torch.device(a.device)
    cfg = C.Qwen4ExpConfig.from_pretrained(a.ckpt)
    text = cfg.text_config
    text._attn_implementation = a.attn
    text._experts_implementation = a.experts_impl
    torch.set_default_dtype(torch.bfloat16)  # the checkpoint's dtype (config dtype bfloat16, as from_pretrained takes it)
    with torch.device("meta"):
        model = M.Qwen4ExpForCausalLM(text)
    torch.set_default_dtype(torch.float32)
    model.eval()
    E, I, D = text.num_experts, text.moe_intermediate_size, text.hidden_size
    experts = [m for m in model.modules() if isinstance(m, M.Qwen4ExpTextExperts)]
    for m in experts:  # their weights come from the hook below: no full-size parameters
        del m._parameters["gate_up_proj"], m._parameters["down_proj"]
    ngram_mods = [m for m in model.modules() if isinstance(m, M.Qwen4ExpTextNGramEmbedding)]

    class Rows(torch.nn.Module):  # the n-gram table read by rows (see the file's head)
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device=dev), persistent=False)
            self.maps = []
            for n in sorted(parts, key=lambda s: int(s.rsplit("shard_", 1)[1].split(".")[0])):
                p, _, shape, off, _ = sh.t[n]
                self.maps.append(np.memmap(p, dtype=np.uint16, mode="r", offset=off, shape=tuple(shape)))
            self.reads = 0

        def forward(self, ids):
            i = ids.detach().cpu().numpy().astype(np.int64)
            out = np.empty(i.shape + (160,), np.uint16)
            part, row = i // part_rows, i % part_rows
            for k in np.unique(part):
                sel = part == k
                out[sel] = self.maps[int(k)][row[sel]]
            self.reads += i.size
            return torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).to(dev)

    for m in ngram_mods:
        m.ngram_embedding = Rows()
    model.to_empty(device=dev)
    # the checkpoint's tensors by name; the non-persistent buffers computed again (to_empty left them uninitialized)
    want = {}
    for name, _ in list(model.named_parameters()) + list(model.named_buffers()):
        if name.endswith("ngram_embedding.weight"):
            continue
        ck = PFX + name[len("model."):] if name.startswith("model.") else name
        want[name] = ck
    import safetensors

    by_file = collections.defaultdict(list)
    for name, ck in want.items():
        if ck in sh.t:
            by_file[sh.t[ck][0]].append((name, ck))
    params = dict(model.named_parameters())
    bufs = dict(model.named_buffers())
    got = set()
    with torch.no_grad():
        for p, lst in sorted(by_file.items()):
            with safetensors.safe_open(p, framework="pt", device="cpu") as f:
                for name, ck in lst:
                    x = f.get_tensor(ck)
                    tgt = params.get(name, bufs.get(name))
                    if tuple(tgt.shape) != tuple(x.shape) or tgt.dtype != x.dtype:
                        fail(2, f"{ck}: {x.dtype} {tuple(x.shape)}, the model's {name} is {tgt.dtype} {tuple(tgt.shape)}")
                    tgt.copy_(x)
                    got.add(name)
            drop_cache(p)
        for m in model.modules():
            if isinstance(m, M.Qwen4ExpTextRotaryEmbedding):
                inv, _ = m.compute_default_rope_parameters(text, device=dev) if m.rope_type == "default" else (None, None)
                if inv is None:
                    fail(2, f"rope_type {m.rope_type}: not the default")
                m.inv_freq.copy_(inv), m.original_inv_freq.copy_(inv)
                got.update(n for n, b in model.named_buffers() if b is m.inv_freq or b is m.original_inv_freq)
    missing = sorted(n for n in list(params) + list(bufs) if n not in got and not n.endswith("ngram_embedding.weight"))
    if missing:
        fail(2, f"not filled from the checkpoint: {missing[:5]} ({len(missing)})")
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        fail(2, "lm_head tied to the embedding (config says untied)")
    # the n-gram constants: as read, and as Transformers computes them from config
    ng = []
    for m in ngram_mods:
        comp = M._build_layer_multipliers(m.unigram_vocab_size, m.ngram_size, m.ple_layer_index, m.seed).tolist()
        ng.append({"layer_multipliers": m.layer_multipliers.tolist(), "computed": comp, "vocab_sizes": m.ngram_heads_vocab_sizes.tolist(),
                   "computed_vocab_sizes": list(m.head_vocab_sizes), "offsets": m.ngram_heads_offsets.tolist(),
                   "computed_offsets": list(m.head_offsets)})
    lru = ExpertLRU(a, sh, text, dev, torch, log)
    for il, m in enumerate(experts):
        lru.attach(m, f"{PFX}layers.{il}.mlp.experts.")
    # what the modules read and dispatch to (tf_moe use_experts_implementation's forward; the attention's get_interface)
    moe_mod = sys.modules[M.use_experts_implementation.__module__]
    attn = next(m for m in model.modules() if isinstance(m, M.Qwen4ExpTextAttention))
    x_impl, a_impl = experts[0].config._experts_implementation, attn.config._attn_implementation
    x_fn = moe_mod.ALL_EXPERTS_FUNCTIONS.get_interface(x_impl, None) if x_impl != "eager" else None
    a_fn = M.ALL_ATTENTION_FUNCTIONS.get_interface(a_impl, M.eager_attention_forward)
    if len({m.config._experts_implementation for m in experts}) != 1:
        fail(1, "the experts modules read different _experts_implementation values")
    info = {"transformers": transformers.__version__, "transformers_file": M.__file__, "torch": torch.__version__,
            "experts_implementation": x_impl, "experts_forward": x_fn.__name__ if x_fn else "eager (the module's own forward)",
            "attn_implementation": a_impl, "attn_forward": a_fn.__name__,
            "expert_bytes_check": verify_experts(a, sh, lru, text, torch) if a.verify_experts else None,
            "ngram": ng, "ngram_agree": all(x["layer_multipliers"] == x["computed"] and x["vocab_sizes"] == x["computed_vocab_sizes"]
                                            and x["offsets"] == x["computed_offsets"] for x in ng)}
    return model, lru, info, M, torch, np


def verify_experts(a, sh, lru, text, torch):
    """--verify-experts: N (prefix, expert) pairs through the LRU against safetensors' own read of the same expert, byte for byte."""
    import random

    import safetensors

    r = random.Random(1203)
    L, E = text.num_hidden_layers, text.num_experts
    groups = [f"{PFX}layers.{l}.mlp.experts." for l in [0, L - 1] + [r.randrange(1, L - 1) for _ in range(max(0, a.verify_experts - 2))]]
    if a.mtp_depth:
        groups[-1] = "mtp.layers.0.mlp.experts."
    pairs, differ = [], []
    for pre in groups[:a.verify_experts]:
        e = r.randrange(E)
        got = lru.get(pre, e)
        for name, t in zip(("gate_up_proj", "down_proj"), got):
            with safetensors.safe_open(sh.t[pre + name][0], framework="pt", device="cpu") as f:
                want = f.get_slice(pre + name)[e]
            if t.cpu().view(torch.int16).numpy().tobytes() != want.view(torch.int16).numpy().tobytes():
                differ.append([pre + name, e])
        pairs.append([pre, e])
    return {"pairs": pairs, "checked": len(pairs), "differ": differ}


def drop_cache(path, off=0, n=0):
    if hasattr(os, "posix_fadvise"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


class ExpertLRU:
    """The routed experts' bytes on the device by (prefix, expert), least recently used out first; one pair of shared full-size
    buffers that a module's routed rows are copied into before its forward (a forward pre-hook)."""

    def __init__(self, a, sh, text, dev, torch, log):
        self.sh, self.dev, self.torch, self.cap, self.log = sh, dev, torch, a.lru, log
        E, I, D = text.num_experts, text.moe_intermediate_size, text.hidden_size
        self.E, self.gu_shape, self.dn_shape = E, (2 * I, D), (D, I)
        self.buf_gu = torch.empty((E, 2 * I, D), dtype=torch.bfloat16, device=dev)
        self.buf_dn = torch.empty((E, D, I), dtype=torch.bfloat16, device=dev)
        self.c = collections.OrderedDict()
        self.hits = self.reads = 0
        self.fds = {}
        self.poison = a.poison_unrouted
        import concurrent.futures

        self.pool = concurrent.futures.ThreadPoolExecutor(8)  # pread releases the GIL: the misses of a call read side by side

    def _read(self, name, e, shape):
        p, _, _, off, nb = self.sh.t[name]
        seg = nb // self.E
        fd = self.fds.get(p)
        if fd is None:
            fd = self.fds[p] = os.open(p, os.O_RDONLY)
        b = os.pread(fd, seg, off + e * seg)
        if len(b) != seg:
            raise RuntimeError(f"{name}: short read of expert {e}")
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, off + e * seg, seg, os.POSIX_FADV_DONTNEED)
        return self.torch.frombuffer(bytearray(b), dtype=self.torch.bfloat16).view(shape).to(self.dev)

    def get(self, pre, e):
        k = (pre, e)
        if k in self.c:
            self.c.move_to_end(k)
            self.hits += 1
            return self.c[k]
        v = (self._read(pre + "gate_up_proj", e, self.gu_shape), self._read(pre + "down_proj", e, self.dn_shape))
        self.reads += 1
        self.c[k] = v
        while len(self.c) > self.cap:
            self.c.popitem(last=False)
        return v

    def prefetch(self, pre, ids):
        """The experts of ids not in the LRU read on the pool, then put in (in ids' order)."""
        miss = [e for e in ids if (pre, e) not in self.c]
        got = list(self.pool.map(lambda e: (self._read(pre + "gate_up_proj", e, self.gu_shape), self._read(pre + "down_proj", e, self.dn_shape)), miss))
        for e, v in zip(miss, got):
            self.c[(pre, e)] = v
            self.reads += 1
            self.hits -= 1  # get() counts it a hit just after

    def attach(self, m, pre):
        lru = self

        def hook(mod, args, kwargs):
            idx = args[1] if len(args) > 1 else kwargs["top_k_index"]
            with lru.torch.no_grad():
                ids = [e for e in lru.torch.unique(idx).tolist() if 0 <= e < lru.E]
                if lru.poison:  # --poison-unrouted: every row NaN first, so a read of an unrouted expert's row would show
                    lru.buf_gu.fill_(float("nan")), lru.buf_dn.fill_(float("nan"))
                for i in range(0, len(ids), lru.cap // 2 or 1):  # the call's experts stay in the LRU while it fills the buffers
                    part = ids[i:i + lru.cap // 2 or 1]
                    lru.prefetch(pre, part)
                    for e in part:
                        gu, dn = lru.get(pre, e)
                        lru.buf_gu[e].copy_(gu), lru.buf_dn[e].copy_(dn)
            mod.gate_up_proj, mod.down_proj = lru.buf_gu, lru.buf_dn
            return None

        m.register_forward_pre_hook(hook, with_kwargs=True)


# ---------------------------------------------------------------- one sample
def generate_greedy(a, model, torch, prompt, n):
    """--generate: n tokens by greedy decoding in the decode form (the prompt in --prefill-chunk forwards, then one position a
    forward), the argmax on the BF16 logits widened (the lower id at a tie), stopping after an end token (248046, 248044)."""
    from transformers.cache_utils import DynamicCache

    cache, out = DynamicCache(config=model.config), []
    cuts = list(range(0, len(prompt), a.prefill_chunk)) if a.prefill_chunk else [0]
    with torch.no_grad():
        for i, c0 in enumerate(cuts):
            c1 = cuts[i + 1] if i + 1 < len(cuts) else len(prompt)
            lg = model(input_ids=torch.tensor([prompt[c0:c1]], device=a.device), cache=cache, use_cache=True, logits_to_keep=1).logits
        for _ in range(n):
            t = int(torch.argmax(lg[0, -1].float()))
            out.append(t)
            if t in (248046, 248044) or len(out) == n:
                break
            lg = model(input_ids=torch.tensor([[t]], device=a.device), cache=cache, use_cache=True, logits_to_keep=1).logits
    return out


def run_sample(a, model, M, torch, np, name, prompt, gen, out, info, lru):
    from transformers.cache_utils import DynamicCache

    if gen is None:
        gen = generate_greedy(a, model, torch, prompt, a.generate)
        if len(gen) < 2:
            return {"sample": name, "seconds": 0, "first_diff": None, "ties": [], "skipped": "fewer than 2 generated tokens"}
        with open(os.path.join(out, f"{name}.ids.json"), "w") as f:
            json.dump({"fed_ids": [prompt], "gen_ids": [gen], "by": "run_ref_qwen_bf16.py --generate"}, f)

    text = model.config
    L, P, G = text.num_hidden_layers, len(prompt), len(gen)
    seq = prompt + gen[:G - 1]
    S = len(seq)
    T = G - 1
    rec = np.zeros((T, L, text.hc_count * text.hidden_size), np.float32) if T else None
    routes_all = np.full((S, L, text.num_experts_per_tok), -1, np.int16)
    rw = np.zeros((T, L, text.num_experts_per_tok), np.float32)
    h_last = {}  # the decoder layer 47 output (the draft head's input), by position, when --mtp-depth
    state = {"p0": 0, "n": 0}
    hooks = []
    layers = model.model.layers

    def layer_hook(il):
        def f(mod, args, kwargs, output):
            x = output[0] if isinstance(output, tuple) else output
            p0, n = state["p0"], x.shape[1]
            for j in range(n):
                t = p0 + j - P  # the fed position of gen[t]
                if 0 <= t < T:
                    rec[t, il] = x[0, j].float().cpu().numpy()
            if il == L - 1 and a.mtp_depth:
                for j in range(n):
                    h_last[p0 + j] = x[0, j].detach().clone()
        return f

    def router_hook(il):
        def f(mod, args, output):
            _, scores, idx = output
            p0 = state["p0"]
            ids, w = idx.cpu().numpy(), scores.float().cpu().numpy()
            for j in range(ids.shape[0]):
                routes_all[p0 + j, il] = ids[j]
                t = p0 + j - P
                if 0 <= t < T:
                    rw[t, il] = w[j]
        return f

    for il, lay in enumerate(layers):
        hooks.append(lay.register_forward_hook(layer_hook(il), with_kwargs=True))
        hooks.append(lay.mlp.gate.register_forward_hook(router_hook(il)))
    cache = DynamicCache(config=text)
    logits = []  # BF16 logits of the G predictions, as fp32 rows (exact)

    def fwd(ids, keep):
        state["p0"] = fwd.pos
        x = torch.tensor([ids], dtype=torch.long, device=a.device)
        with torch.no_grad():
            o = model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=keep)
        fwd.pos += len(ids)
        return o.logits[0]

    fwd.pos = 0
    t0 = time.time()
    mode, chunk = a.mode, a.prefill_chunk
    if mode == "tf" and chunk == 0:
        logits.append(fwd(seq, G))
    else:
        cuts = list(range(0, P, chunk)) if chunk else [0]
        for i, c0 in enumerate(cuts):
            c1 = cuts[i + 1] if i + 1 < len(cuts) else P
            lg = fwd(prompt[c0:c1], 1)
        logits.append(lg[-1:])
        rest = gen[:G - 1]
        step = len(rest) if mode == "tf" else 1 if mode == "step" else int(mode.split(":")[1])
        for i in range(0, len(rest), max(1, step)):
            part = rest[i:i + step]
            logits.append(fwd(part, len(part)))
    lg = torch.cat(logits, 0).float()  # [G][vocab]: BF16 values widened (exact)
    for h in hooks:
        h.remove()
    secs = time.time() - t0
    top = torch.topk(lg, 5, dim=-1)
    am = torch.argmax(lg, dim=-1).tolist()  # the first maximum: the lower id at a tie, as generate's argmax on the fp32 copy
    v = top.values.cpu().numpy()
    ties = [i for i in range(G) if v[i, 0] == v[i, 1]]
    first = next((i for i in range(G) if am[i] != gen[i]), None)
    rep = {"sample": name, "mode": a.mode, "prefill_chunk": a.prefill_chunk, "prompt_ids": prompt, "anchor_gen": gen,
           "argmax": am, "top5_ids": top.indices.tolist(), "top5_logits_bf16": v.tolist(), "first_diff": first,
           "ties": ties, "lead": (v[:, 0] - v[:, 1]).tolist(), "seconds": secs, **info,
           "expert_reads": lru.reads, "expert_hits": lru.hits}
    tmp = f".tmp.{os.getpid()}"
    hdr = {"format": FORMAT, "sample": name, "layers": L, "hc": text.hc_count, "dim": text.hidden_size,
           "topk": text.num_experts_per_tok, "prompt_len": P, "positions": list(range(P, P + T)), "tokens": gen[:T],
           "routes": f"{name}.ref.routes", "weights": f"{name}.ref.rw", "anchor_gen": gen,
           "notes": {"reference": "transformers", "mode": a.mode, "prefill_chunk": a.prefill_chunk}}
    for suf, arr in (("ref.routes", routes_all[P:P + T].astype(np.int32)), ("ref.rw", rw)):
        arr.astype(arr.dtype.newbyteorder("<")).tofile(os.path.join(out, f"{name}.{suf}{tmp}"))
        os.replace(os.path.join(out, f"{name}.{suf}{tmp}"), os.path.join(out, f"{name}.{suf}"))
    np.save(os.path.join(out, f"{name}.routes.npy"), routes_all)
    if a.save_logits:
        bits = lg.to(torch.bfloat16).view(torch.int16).cpu().numpy().view(np.uint16)
        np.save(os.path.join(out, f"{name}.logits.npy"), bits)
    with open(os.path.join(out, f"{name}.ref.bin{tmp}"), "wb") as f:
        f.write((json.dumps(hdr, separators=(",", ":")) + "\n").encode())
        if T:
            rec.astype("<f4").tofile(f)
    os.replace(os.path.join(out, f"{name}.ref.bin{tmp}"), os.path.join(out, f"{name}.ref.bin"))
    if a.mtp_depth:
        rep["mtp"] = run_mtp(a, model, M, torch, name, seq, prompt, gen, h_last, out, lru)
    with open(os.path.join(out, f"{name}.ref.json{tmp}"), "w") as f:
        json.dump(rep, f)
    os.replace(os.path.join(out, f"{name}.ref.json{tmp}"), os.path.join(out, f"{name}.ref.json"))
    return rep


# ---------------------------------------------------------------- the draft head (see the file's head)
def build_mtp(model, M, torch, sh, lru, dev):
    text = model.config
    import copy

    import safetensors

    cfg = copy.deepcopy(text)
    cfg.layer_types = ["full_attention"]
    cfg.ple_layer_ids = []
    D, H = text.hidden_size, text.hc_count * text.hidden_size
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        mod = torch.nn.Module()
        mod.pre_fc_norm_embedding = M.Qwen4ExpTextRMSNorm(D, eps=text.rms_norm_eps)
        mod.pre_fc_norm_hidden = M.Qwen4ExpTextRMSNorm(H, eps=text.rms_norm_eps)  # one group over the 4 x 2560 values
        mod.fc_embedding = torch.nn.Linear(D, D, bias=False)
        mod.fc_hidden = torch.nn.Linear(D, D, bias=False)
        mod.layer = M.Qwen4ExpTextDecoderLayer(cfg, 0)
        mod.hyper_connection_mixer = M.Qwen4ExpTextGatedResidual(text, use_combine=False)
    torch.set_default_dtype(torch.float32)
    del mod.layer.mlp.experts._parameters["gate_up_proj"], mod.layer.mlp.experts._parameters["down_proj"]
    mod.to_empty(device=dev)
    names = {n: ("mtp.layers.0." + n[len("layer."):] if n.startswith("layer.") else "mtp." + n) for n, _ in mod.named_parameters()}
    with torch.no_grad():
        for n, p in mod.named_parameters():
            ck = names[n]
            if ck not in sh.t:
                fail(2, f"checkpoint: no tensor {ck}")
            with safetensors.safe_open(sh.t[ck][0], framework="pt", device="cpu") as f:
                x = f.get_tensor(ck)
                if x.dtype != p.dtype or tuple(x.shape) != tuple(p.shape):
                    fail(2, f"{ck}: {x.dtype} {tuple(x.shape)}, the draft head's {n} is {p.dtype} {tuple(p.shape)}")
                p.copy_(x)
    lru.attach(mod.layer.mlp.experts, "mtp.layers.0.mlp.experts.")
    mod.eval()
    return mod, cfg


def run_mtp(a, model, M, torch, name, seq, prompt, gen, h_last, out, lru):
    from transformers.masking_utils import create_causal_mask

    if not hasattr(run_mtp, "mod"):
        run_mtp.mod, run_mtp.cfg = build_mtp(model, M, torch, a.shards, lru, torch.device(a.device))
    mod, cfg = run_mtp.mod, run_mtp.cfg
    text = model.config
    emb, head = model.model.embed_tokens, model.lm_head
    P, S, D, HC = len(prompt), len(seq), text.hidden_size, text.hc_count
    full = seq + [gen[-1]]
    Hs = torch.stack([h_last[p] for p in range(S)])[None]  # [1][S][4 D]: the main model's streams at every position
    rot = model.model.rotary_emb
    correct = {}  # (depth, p) -> draft at p for token p + 1 + depth right
    probs, leads = collections.defaultdict(list), collections.defaultdict(list)
    for k in range(1, a.mtp_depth + 1):
        n = min(S - (k - 1), len(full) - k - 1)  # positions p = 0 .. n - 1: input token p + k, the draft predicts token p + k + 1
        if n <= 0:
            break
        with torch.no_grad():
            e = emb(torch.tensor([full[k:k + n]], device=a.device))
            x = mod.fc_hidden(mod.pre_fc_norm_hidden(Hs[:, :n]).unflatten(-1, (HC, D))).flatten(-2)
            x = (x.unflatten(-1, (HC, D)) + mod.fc_embedding(mod.pre_fc_norm_embedding(e)).unsqueeze(-2)).flatten(-2)
            pos = torch.arange(k - 1, k - 1 + n, device=a.device)
            pid = pos.view(1, 1, -1).expand(3, 1, -1)
            pe = rot(x, pid)
            mask = create_causal_mask(config=cfg, inputs_embeds=x[..., :D], attention_mask=None, cache=None, position_ids=pos[None],
                                      allow_is_causal_skip=False)
            y = mod.layer(x, position_embeddings=pe, attention_mask=mask, conv_mask=None, cache=None)
            lg = head(mod.hyper_connection_mixer(y)).float()[0]  # [n][vocab]
            pr = torch.softmax(lg, -1)
            t2 = torch.topk(pr, 2, -1)
        am = torch.argmax(lg, -1).tolist()
        for p in range(max(0, P - 1), n):
            correct[(k, p)] = am[p] == full[p + k + 1]
            probs[k].append(float(t2.values[p, 0])), leads[k].append(float(t2.values[p, 0] - t2.values[p, 1]))
        Hs = y
    rates = {}
    for k in range(1, a.mtp_depth + 1):
        num = sum(1 for (kk, p), ok in correct.items() if kk == k and ok and all(correct.get((j, p), False) for j in range(1, k)))
        den = sum(1 for (kk, p), ok in correct.items() if kk == k and all(correct.get((j, p), False) for j in range(1, k)))
        rates[k] = num / den if den else None
    exp = {}
    acc, tot = 1.0, 1.0
    for k in range(1, a.mtp_depth + 1):
        acc *= rates[k] or 0.0
        tot += acc
        exp[k] = tot
    r = {"depth": a.mtp_depth, "conditional_acceptance": rates, "expected_tokens_per_round": exp,
         "top1_prob": dict(probs), "top2_lead": dict(leads), "positions": len([1 for (kk, _) in correct if kk == 1]),
         "note": "teacher-forced depth passes (see the file's head), not vLLM's draft chain"}
    with open(os.path.join(out, f"{name}.mtp.json"), "w") as f:
        json.dump(r, f)
    return {"conditional_acceptance": rates, "expected_tokens_per_round": exp}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--anchor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--mode", default="tf")
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--experts-impl", default="grouped_mm", choices=["grouped_mm", "eager"])
    ap.add_argument("--verify-experts", type=int, default=0)
    ap.add_argument("--lru", type=int, default=int(os.environ.get("STBL_REF_EXPERTS", "4000")))
    ap.add_argument("--save-logits", action="store_true")
    ap.add_argument("--mtp-depth", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--poison-unrouted", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if not (a.mode in ("tf", "step") or (a.mode.startswith("blocks:") and a.mode[7:].isdigit() and int(a.mode[7:]) > 0)):
        fail(2, f"--mode {a.mode}: tf, step or blocks:N")
    if a.prefill_chunk < 0 or a.mtp_depth < 0 or a.mtp_depth > 7 or a.lru < 1 or a.repeat < 1:
        fail(2, "--prefill-chunk >= 0, --mtp-depth 0 .. 7, --lru >= 1, --repeat >= 1")
    cfgp = os.path.join(a.ckpt, "config.json")
    if not os.path.isfile(cfgp):
        fail(2, f"no {cfgp}")
    cfg = json.load(open(cfgp))
    if cfg.get("model_type") != "qwen4_exp" or "quantization_config" in cfg:
        fail(2, f"{cfgp}: not the BF16 qwen4_exp checkpoint")
    samples = load_samples(a)
    os.makedirs(a.out, exist_ok=True)
    sh = Shards(a.ckpt)
    a.shards = sh
    dense, parts, part_rows = check_inputs(a, sh, cfg, samples)
    print(f"run_ref_qwen_bf16: inputs ok: {len(samples)} samples, {len(dense)} dense tensors, {len(parts)} n-gram parts of {part_rows:,} "
          f"rows, config sha256 {hashlib.sha256(open(cfgp, 'rb').read()).hexdigest()[:16]}")
    if a.check_only:
        return 0
    log = []
    try:
        model, lru, info, M, torch, np = build(a, sh, cfg, dense, parts, part_rows, log)
        for r in range(a.repeat):
            out = a.out if a.repeat == 1 else os.path.join(a.out, f"r{r}")
            os.makedirs(out, exist_ok=True)
            for name, prompt, gen in samples:
                rep = run_sample(a, model, M, torch, np, name, prompt, gen, out, info, lru)
                print(f"{name}: {len(prompt)} + {len(gen)} tokens, {rep['seconds']:.0f} s, first off the anchor {rep['first_diff']}, "
                      f"ties {len(rep['ties'])}, expert reads {lru.reads} hits {lru.hits}", flush=True)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        fail(1, f"runtime failure: {e!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
