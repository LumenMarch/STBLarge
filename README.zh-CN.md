<!-- README.md 是这一页的英文版: change them together.
     ARXIV_ID below is filled in (twice) when arXiv has announced the report. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>压缩模型，也压缩了它的质量。</b></p>

<p align="center">STBLarge 致力于把机器硬件性能通过各种工程手段和创新拉满，<br>与此同时不伤害输出质量。</p>

<p align="center">
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/arXiv-2612.XXXXX-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center"><sub><a href="README.md">English</a>&ensp;·&ensp;<b>简体中文</b></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.zh-CN.png">
    <img src=".github/assets/speed.zh-CN.png" alt="三个模型在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>

<p align="center"><sub>在一台 NVIDIA DGX Spark 上，运行比机器内存大好几倍的模型。</sub></p>

## 用法

需要一台 NVIDIA DGX Spark（CUDA 13）和 Python 3.12 或更高版本。

解码是贪心的。引擎每一步都取概率最高的 token，所以 `temperature` 等采样参数不能调。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

### 三个模型

模型用 Hugging Face 仓库名或本地目录来指定。Hy4-flash 和 GLM-5.3-Flash 需要先做几份副本，只做一次：把模型下载到你自己的目录，即下面的 `CKPT`，末尾不要带 `/`。

**DeepSeek-V4.1-Flash-1017** (分支 `main`；下载 510 GB，不需要准备)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**Hy4-flash** (分支 `hy4-final-1123`；下载 441 GB，做副本约 13 分钟、234 GB)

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

**GLM-5.3-Flash** (分支 `glm-final-1123`；下载 328 GB，做副本约 32 分钟、266 GB)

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

转换时盘上要有约 370 GB 空闲。做完后 `$CKPT.ent`（257 GB）可以删掉。载入日志里某份副本显示 `off`，说明路径没对上。引擎仍能跑，读的是原始权重，会慢一些。

### `stblarge run`

- `-p, --prompt TEXT`: 只问这一句，打印回答后退出。不写就进入对话。
- `-n, --max-tokens N`: 每次回答最多生成多少 token（默认 4096）。
- `--system TEXT`: 系统提示词。
- `--think`: 思考模式，推理过程也会打印。
- `--ctx N`: 上下文长度，单位 token（默认 32768）。
- `--reserve GIB`: 给别的程序留多少内存（默认 0，最快）。回答不变。
- `--revision REV`: Hugging Face 仓库的版本。
- `--state-dir DIR`: 引擎存放本机测量结果的目录（默认 `~/.cache/stblarge`）。

### `stblarge serve`

`stblarge serve 模型` 支持 OpenAI 接口（`/v1/chat/completions`、`/v1/completions`）和 Anthropic 接口（`/v1/messages`），支持流式输出和工具调用。另有 `/v1/models`、`/health`、`/metrics`。一次处理一个请求。解码是贪心的，请求里的 `temperature` 和 `top_p` 会被接受，但不起作用。模型载入完成前返回 503。

- `--host ADDR`: 监听地址（默认 127.0.0.1；0.0.0.0 表示所有网卡）。
- `--port N`: 端口（默认 8008）。
- `--api-key KEY`: 除 `/health` 外的接口都要带这个密钥。
- `--ctx N`: 上下文长度，单位 token（默认 65536）。
- `--reserve GIB`: 给别的程序留多少内存（服务默认一共留出 15 GiB）。
- `--headroom GIB`: 定专家缓存大小时留出的空闲内存，替代引擎自己的留白（`--reserve` 在它之上再加）。
- `--served-model-name NAME`: `/v1/models` 和响应里显示的模型名。
- `--cache-max-gib GIB`: 专家缓存的上限。
- `--session-budget-gib GIB`: 保存会话用的内存（默认 2）。
- `--max-prefixes N`, `--prefix-min N`: 保留多少个系统提示词前缀（默认 8），以及值得保留的最短长度，单位 token（默认 64）。
- `--no-warm`: 启动时不读回上次运行的专家缓存。
- `--revision REV`、`--state-dir DIR`: 同上。
