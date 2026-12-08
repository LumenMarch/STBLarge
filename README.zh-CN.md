<!-- README.md 是这一页的英文版: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD 串流推理引擎，消除等盘时间，把机器性能拉到极限。</b></p>

<p align="center"><a href="docs/STBLarge-technical-report.pdf">技术报告</a></p>

<p align="center"><sub><a href="README.md">English</a>&ensp;·&ensp;<b>简体中文</b></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.zh-CN.png">
    <img src=".github/assets/speed.zh-CN.png" alt="各个模型在一台 DGX Spark 上每个样本的速度与平均" width="880">
  </picture>
</p>

## 单台 DGX Spark 之外

由于经费有限，引擎目前只在一台 NVIDIA DGX Spark 上开发和测试过。我很乐意和有其他机器的人合作，把这套方法用到别的机器上。

## 用法

需要一台 NVIDIA DGX Spark（CUDA 13）和 Python 3.12 或更高版本。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**（下载 510 GB）

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)**（下载 441 GB；转换只做一次，约 4 分钟，盘上要有约 335 GB 空闲）

```bash
stblarge convert tencent/Hy4-flash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**（下载 328 GB；转换只做一次，约 32 分钟，盘上要有约 625 GB 空闲；其中 257 GB 是中间副本，做完可以删掉）

```bash
stblarge convert zai-org/GLM-5.3-Flash
stblarge run zai-org/GLM-5.3-Flash
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**（下载 360 GB；转换只做一次，盘上要有约 287 GB 空闲）

```bash
stblarge convert Qwen/Qwen3.8-Flash-Next
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next，NVFP4 权重](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)**（下载 106 GB；第三方发布的 4 位权重）

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

`stblarge convert` 结束时会列出这份副本的路径，中途停下后可以接着做。

<details>
<summary>全部参数与服务</summary>

### `stblarge run`

- `-p, --prompt TEXT`: 只问这一句，打印回答后退出。不写就进入对话（`/quit` 或 Ctrl+D 结束）。
- `-n, --max-tokens N`: 每次回答最多生成多少 token（默认 4096）。
- `--system TEXT`: 系统提示词。
- `--thinking`: 思考模式，推理过程也会打印。
- `--ctx N`: 上下文长度，单位 token（默认 32768）。
- `--reserve GIB`: 给别的程序留多少内存（默认 0，最快）。回答不变。
- `--revision REV`: Hugging Face 仓库的版本。
- `--state-dir DIR`: 引擎存放本机测量结果的目录（默认 `~/.cache/stblarge`）。

### `stblarge serve`

`stblarge serve 模型` 提供 HTTP 接口（`/v1/chat/completions`、`/v1/completions`、`/v1/messages`），支持流式输出和工具调用。另有 `/v1/models`、`/health`、`/metrics`。一次处理一个请求。解码是贪心的，请求里的 `temperature` 和 `top_p` 会被接受，但不起作用。模型载入完成前返回 503。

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

</details>

## 为什么要转换？

权重只是重新打包，没有量化。转换后的文件解码出来与官方权重逐位相同。文件更小，所以从 SSD 读得更少，内存里能放更多专家。输出与用原始文件时相同。

## 许可证

STBLarge 以 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0）发布。欢迎商业合作。

## 联系

邮箱：joyzhang144@gmail.com<br>
Discord：`joyzhang14`
