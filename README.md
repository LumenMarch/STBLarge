<!-- README.zh-CN.md is this page in 简体中文: change them together.
     ARXIV_ID below is filled in (twice) when arXiv has announced the report. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>Compressing a model compresses its quality.</b></p>

<p align="center">STBLarge pushes the hardware of the machine as far as engineering and innovation can take it,<br>without hurting the quality of the output.</p>

<p align="center">
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/arXiv-2612.XXXXX-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for three models on one DGX Spark" width="880">
  </picture>
</p>

<p align="center"><sub>Models several times larger than the memory, on one NVIDIA DGX Spark.</sub></p>

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

Decoding is greedy. The engine always takes the most likely token, so `temperature` and the other sampling settings cannot be changed.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

### The three models

A model is named by its Hugging Face repo or by a local directory. Hy4-flash and GLM-5.3-Flash need copies that are made once: download the model into a directory of your own, `CKPT` below, written without a `/` at the end.

**DeepSeek-V4.1-Flash-1017** (branch `main`; 510 GB download, nothing to prepare)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**Hy4-flash** (branch `hy4-final-1123`; 441 GB download, then about 13 minutes and 234 GB for the copies)

```bash
git checkout hy4-final-1123 && make -C stbl && make -C stbl f12conv f12resconv
CKPT=~/models/Hy4-flash
hf download tencent/Hy4-flash --local-dir "$CKPT"
stblarge f12-convert "$CKPT"
stbl/f12resconv --model-type hy_v4_flash "$CKPT" "$CKPT.f12res" \
  'model.layers.{L}.self_attn.linear_gate.weight' 'model.layers.{L}.self_attn.q_b_proj.weight' \
  'model.layers.{L}.self_attn.o_proj.weight' 'model.layers.{L}.mlp.shared_experts.gate_proj.weight' \
  'model.layers.{L}.mlp.shared_experts.up_proj.weight' 'model.layers.{L}.mlp.shared_experts.down_proj.weight' \
  'model.layers.{L}.mlp.routed_expert_down_proj.weight' 'model.layers.{L}.mlp.routed_expert_up_proj.weight' \
  'model.layers.{L}.mlp.gate_proj.weight' 'model.layers.{L}.mlp.up_proj.weight' \
  'model.layers.{L}.engram_layer.key_projs.0.weight' 'model.layers.{L}.engram_layer.key_projs.1.weight' \
  'model.layers.{L}.engram_layer.key_projs.2.weight' 'model.layers.{L}.engram_layer.key_projs.3.weight' \
  'model.layers.{L}.engram_layer.value_proj.weight' 'model.dfly_layers.{L}.self_attn.q_b_proj.weight' \
  'model.dfly_layers.{L}.self_attn.linear_gate.weight' 'model.dfly_layers.{L}.self_attn.o_proj.weight' \
  'model.dfly_layers.{L}.mlp.gate_proj.weight' 'model.dfly_layers.{L}.mlp.up_proj.weight' \
  'model.dfly_layers.{L}.mlp.down_proj.weight' 'model.dfly_layers.mtp_fusion.eh_proj.weight' \
  'model.dfly_layers.hidden_correction.gate_proj.weight' 'model.dfly_layers.hidden_correction.up_proj.weight' \
  'model.dfly_layers.hidden_correction.down_proj.weight'
stblarge run "$CKPT"
```

**GLM-5.3-Flash** (branch `glm-final-1123`; 328 GB download, then about 32 minutes and 266 GB for the copies)

```bash
git checkout glm-final-1123 && make -C stbl && make -C stbl entconv entxconv f12resconv
CKPT=~/models/GLM-5.3-Flash
hf download zai-org/GLM-5.3-Flash --local-dir "$CKPT"
stblarge ent-convert "$CKPT" && stblarge entx-convert "$CKPT"
python -B stbl/kc10_index.py --ckpt "$CKPT" --x64 "$CKPT.entx64"
stbl/f12resconv --model-type glm5_next --not-bf16 pass "$CKPT" "$CKPT.f12res" \
  'model.language_model.layers.{L}.self_attn.q_proj.weight' 'model.language_model.layers.{L}.self_attn.k_proj.weight' \
  'model.language_model.layers.{L}.self_attn.v_proj.weight' 'model.language_model.layers.{L}.self_attn.o_proj.weight'
stblarge run "$CKPT"
```

The conversion needs about 370 GB of free space. `$CKPT.ent` (257 GB) can be deleted afterwards. If the load log shows a copy as `off`, its path did not match. The engine still runs from the original weights, but more slowly.

### `stblarge run`

- `-p, --prompt TEXT`: one prompt; the answer is printed and the command exits. Without it you get a chat.
- `-n, --max-tokens N`: tokens per answer at most (default 4096).
- `--system TEXT`: system prompt.
- `--think`: thinking mode; the reasoning is printed too.
- `--ctx N`: context length in tokens (default 32768).
- `--reserve GIB`: memory left to other programs (default 0, the fastest). The answers stay the same.
- `--revision REV`: revision of the Hugging Face repo.
- `--state-dir DIR`: where the engine keeps its measurements of the machine (default `~/.cache/stblarge`).

### `stblarge serve`

`stblarge serve MODEL` speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`) and the Anthropic API (`/v1/messages`), with streaming and tools. It also answers `/v1/models`, `/health` and `/metrics`. It serves one request at a time. Decoding is greedy, so `temperature` and `top_p` in a request are accepted and have no effect. Until the model is loaded it answers 503.

- `--host ADDR`: address to listen on (default 127.0.0.1; 0.0.0.0 for all interfaces).
- `--port N`: port (default 8008).
- `--api-key KEY`: require this key on every endpoint except `/health`.
- `--ctx N`: context length in tokens (default 65536).
- `--reserve GIB`: memory left to other programs (by default the server leaves 15 GiB free in all).
- `--headroom GIB`: memory left free when the expert cache is sized, in place of the engine's own headroom (`--reserve` adds to it).
- `--served-model-name NAME`: model name in `/v1/models` and in responses.
- `--cache-max-gib GIB`: upper bound of the expert cache.
- `--session-budget-gib GIB`: memory for saved sessions (default 2).
- `--max-prefixes N`, `--prefix-min N`: how many system-prompt prefixes are kept (default 8), and the shortest one worth keeping in tokens (default 64).
- `--no-warm`: do not reload the expert cache of the last run at start.
- `--revision REV`, `--state-dir DIR`: as above.
