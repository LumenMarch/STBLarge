"""V1 (generic-engine migration): a tiny synthetic DeepSeek-V4.1-shaped checkpoint for load_order.cpp, no GPU.

    tiny_ckpt.py OUT_DIR

Writes OUT_DIR/config.json, model.safetensors.index.json, one shard (all values zero) with every tensor the engine's load
reads for the main layers (no draft head), a stand-in tokenizer.json and OUT_DIR/tiny.engram: the Engram layout file the
engine reads and checks (STBL_ENGRAM_META; ckpt_meta.py --write's format, its primes laid out as EngramLayout does). The shapes are
DeepSeek-V4.1's names and dtypes at small sizes; both trees load the same files, so only the order and the sizes of what
they allocate are compared, not the model's.
"""

import hashlib
import json
import os
import struct
import sys

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
V, D, I, L, E, K, HC = 512, 256, 128, 4, 16, 4, 4
H, HD, ROPE, QR, OR, OG = 4, 128, 64, 64, 64, 2
IH, ID = 4, 128
ENG_LAYERS, NGRAM, ENG_HEADS, ENG_ROWS, ENG_VOCAB, ENG_CV = [1, 2], 4, 8, 64, 1000, 400


def is_prime(x):
    return x > 1 and all(x % d for d in range(2, int(x ** 0.5) + 1))


PRIMES, seen = [], set()  # EngramLayout.from_args: per layer, n-gram size and head the smallest unused prime >= ENG_VOCAB
for _ in ENG_LAYERS:
    for _ in range(NGRAM - 1):
        cur = ENG_VOCAB - 1
        for _ in range(ENG_HEADS):
            cur += 1
            while not is_prime(cur) or cur in seen:
                cur += 1
            seen.add(cur)
            PRIMES.append(cur)
PER = (NGRAM - 1) * ENG_HEADS
text = {
    "model_type": "deepseek_v41_text", "vocab_size": V, "hidden_size": D, "moe_intermediate_size": I, "num_hidden_layers": L,
    "num_attention_heads": H, "num_key_value_heads": 1, "head_dim": HD, "qk_rope_head_dim": ROPE, "q_lora_rank": QR,
    "o_lora_rank": OR, "o_groups": OG, "swiglu_limit": 10.0, "rms_norm_eps": 1e-20, "max_position_embeddings": 1048576,
    "rope_theta": 10000, "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                                          "original_max_position_embeddings": 65536},
    "n_routed_experts": E, "n_shared_experts": 1, "num_experts_per_tok": K, "routed_scaling_factor": 1.5,
    "sliding_window": 16, "compress_ratios": [0, 4, 1, 0], "compress_rope_theta": 160000, "kv_source_layer_ids": [1, 2],
    "index_source_layer_ids": [1, 2, 3], "index_n_heads": IH, "index_head_dim": ID, "index_topk": 32,
    "candidate_source_layer_id": 2, "candidate_topk_blocks": 64, "candidate_block_size": 8, "hc_mult": HC,
    "hc_sinkhorn_iters": 20, "hc_eps": 1e-06, "engram_layer_ids": ENG_LAYERS, "engram_compressed_vocab_size": ENG_CV,
    "engram_pad_token_id": 2, "engram_max_ngram_size": NGRAM, "engram_vocab_size": ENG_VOCAB, "engram_n_heads": ENG_HEADS,
    "engram_num_embeddings": [sum(PRIMES[i * PER:(i + 1) * PER]) for i in range(len(ENG_LAYERS))],
}
config = {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "text_config": text}

tensors = []  # (name, dtype, shape)


def t(name, dtype, *shape):
    tensors.append((name, dtype, list(shape)))


def fp8(name, rows, k):
    t(name + ".weight", "F8_E4M3", rows, k)
    t(name + ".scale", "F8_E8M0", (rows + 31) // 32, (k + 31) // 32)


t("embed.weight", "BF16", V, D)
t("head.weight", "BF16", V, D)
t("norm.weight", "BF16", D)
for il in range(L):
    b = f"layers.{il}."
    for s in ("attn", "ffn"):
        t(b + f"hc_{s}_fn", "F32", (2 + HC) * HC, HC * D)
        t(b + f"hc_{s}_scale", "F32", 3)
        t(b + f"hc_{s}_base", "F32", (2 + HC) * HC)
        t(b + f"{s}_norm.weight", "BF16", D)
    t(b + "attn.attn_sink", "F32", H)
    t(b + "attn.q_norm.weight", "BF16", QR)
    t(b + "attn.kv_norm.weight", "BF16", HD)
    fp8(b + "attn.wq_a", QR, D)
    fp8(b + "attn.wq_b", H * HD, QR)
    fp8(b + "attn.wkv", HD, D)
    fp8(b + "attn.wo_a", OG * OR, H * HD // OG)
    fp8(b + "attn.wo_b", D, OG * OR)
    ratio = text["compress_ratios"][il]
    if il in text["kv_source_layer_ids"]:
        fp8(b + "attn.compressor.wkv", HD * (2 if ratio > 1 else 1), D)
        t(b + "attn.compressor.norm.weight", "BF16", HD)
        fp8(b + "attn.indexer.wk", ID, D)
        t(b + "attn.indexer.k_norm.weight", "BF16", ID)
        if ratio > 1:
            fp8(b + "attn.compressor.wgate", HD * 2, D)
    if il in text["index_source_layer_ids"]:
        fp8(b + "attn.indexer.wq_b", IH * ID, QR)
        t(b + "attn.indexer.weights_proj.weight", "BF16", IH, D)
    t(b + "ffn.gate.weight", "BF16", E, D)
    t(b + "ffn.gate.bias", "F32", E)
    fp8(b + "ffn.shared_experts.w1", I, D)
    fp8(b + "ffn.shared_experts.w3", I, D)
    fp8(b + "ffn.shared_experts.w2", D, I)
    for e in range(E):
        for w, rows, k in (("w1", I, D), ("w3", I, D), ("w2", D, I)):
            t(b + f"ffn.experts.{e}.{w}.weight", "I8", rows, k // 2)
            t(b + f"ffn.experts.{e}.{w}.scale", "F8_E8M0", rows, k // 32)
    if il in ENG_LAYERS:
        fp8(b + "engram.wkv", (HC + 1) * D, 256)
        t(b + "engram.q_weight", "F32", D)
        t(b + "engram.k_weight", "F32", D)
        t(b + "engram.embed.weight", "F8_E4M3", ENG_ROWS, 256)
        t(b + "engram.embed.scale", "F8_E8M0", ENG_ROWS, 8)

size = {"F32": 4, "BF16": 2, "I8": 1, "F8_E4M3": 1, "F8_E8M0": 1}
header, at = {}, 0
for name, dtype, shape in tensors:
    n = size[dtype]
    for x in shape:
        n *= x
    header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
    at += n
hb = json.dumps(header).encode()
hb += b" " * (-len(hb) % 8)
with open(os.path.join(out, "model-00001-of-00001.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hb)) + hb)
    f.truncate(8 + len(hb) + at)
with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
    json.dump({"weight_map": {name: "model-00001-of-00001.safetensors" for name, _, _ in tensors}}, f)
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(config, f)

# tokenizer.json (only its sha256 is used) and the Engram layout file
tok = b'{"tiny": true}\n'
with open(os.path.join(out, "tokenizer.json"), "wb") as f:
    f.write(tok)
rec = {"tokenizer.sha256": hashlib.sha256(tok).hexdigest()}
rec.update({k: text[k] for k in ("vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id", "engram_layer_ids",
                                 "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_num_embeddings")})
rec["engram.layer_ids"] = ENG_LAYERS
rec["engram.primes"] = PRIMES
rec["engram.multipliers"] = [3 + 2 * i for i in range(len(ENG_LAYERS) * NGRAM)]
rec["engram.pad_id"] = 2
rec["engram.token_map"] = [i % ENG_CV for i in range(V)]
with open(os.path.join(out, "tiny.engram"), "w") as f:
    f.write("# tiny_ckpt.py\n" + "".join(" ".join([k, *map(str, v if isinstance(v, list) else [v])]) + "\n" for k, v in rec.items()))
