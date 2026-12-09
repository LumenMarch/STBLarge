<!-- README.md 是这一页的英文版: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD 串流推理引擎，消除等盘时间，把机器性能拉到极限。</b></p>

<p align="center">
  <a href="docs/STBLarge-technical-report.pdf"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-blue" alt="文档：技术报告"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-AGPL--3.0-green" alt="许可证：AGPL-3.0"></a>
</p>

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

`stblarge run 模型` 一步到位。第一次运行时，它先下载模型，需要转换的就转换，然后进入对话。以后再运行，直接用本机已有的；下载或转换中途停下，再运行会接着做。

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**（下载 510 GB）

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)**（下载 441 GB；转换只做一次，约 4 分钟；盘上一共要有约 776 GB 空闲）

```bash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**（下载 328 GB；转换只做一次，约 30 分钟；盘上一共要有约 954 GB 空闲，其中 257 GB 是中间副本，做完可以删掉）

```bash
stblarge run zai-org/GLM-5.3-Flash
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**（下载 360 GB，转换只做一次；盘上一共要有约 657 GB 空闲）

```bash
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next，NVFP4 权重](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)**（下载 106 GB；第三方发布的 4 位权重）

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

`stblarge run` 开始前会先检查盘上的空闲空间。`stblarge list` 列出本机已有的模型，以及那份中间副本的路径。对需要转换的模型，`stblarge convert 模型` 只下载和转换，不进入对话。

<details>
<summary>全部参数与服务</summary>

### `stblarge run`

`stblarge run 模型` 会下载模型、做好转换后的副本（缺的才做），然后在终端里进入对话。模型后面写了提示词、用了 `-p` 或从管道读入文字时，只打印这一个回答就退出。管道里的文字放在提示词前面。

- `-p, --prompt TEXT`: 只问这一句，打印回答后退出。
- `-n, --max-tokens N`: 每次回答最多生成多少 token（默认 4096）。
- `--system TEXT`: 系统提示词。
- `--think[=LEVEL]`、`--thinking`: 思考模式，推理过程也会打印。`LEVEL` 是模型接受的思考力度，比如 `low`，或 `off`。
- `--hidethinking`: 不打印推理过程。
- `--verbose`: 每次回答后打印首个 token 的等待时间，以及预填和生成速度。
- `--log`: 把引擎自己的日志行打在终端上。不加时，在终端里这些行写进历史文件旁边的 `run.log`（`~/.local/state/stblarge/`）；出错退出时会打出最后 12 行。
- `--format json`: 用 JSON 回答。
- `--ctx N`: 上下文长度，单位 token（默认 32768）。
- `--reserve GIB`: 给别的程序留多少内存（默认 0，最快）。回答不变。
- `--prefill-chunk-s S`: 对话里的长提示词按约 S 秒一块分块预填，按 Ctrl+C 约 S 秒内就能停下。回答与一次喂完相同，但每块多一点固定开销，预填会略慢（默认 3；0 表示一次喂完）。用 `-p`、写在模型后面或从管道读入的提示词总是一次喂完。
- `--revision REV`: Hugging Face 仓库的版本（默认是这一版引擎检查过的版本；本机只有另一个完整版本时，直接用那一份并打一行提示，不下载；上游有新版本时只提示）。
- `--no-download`: 本机没有这个模型就报错，不下载。
- `--no-convert`: 缺的副本不做，直接用原始权重运行，较慢。
- `--state-dir DIR`: 引擎存放本机测量结果的目录（默认 `~/.cache/stblarge`）。

对话里输入 `/?` 列出全部命令。

- `/set temperature|top_k|top_p|seed 值`: 采样设置。
- `/set think [on|off|力度]`、`/set nothink`: 思考模式。
- `/set system 文字`: 系统提示词（多行用 `"""`）。
- `/set accept R`: `draft_accept_ratio`（见下文）。
- `/set format json`、`/set noformat`: 用 JSON 回答，或自由回答。
- `/set verbose`、`/set quiet`: 每次回答后打印速度，或不打印。
- `/set hidethinking`、`/set showthinking`: 隐藏或显示推理过程。
- `/set contextshift on|off`: `context_shift`（见下文）。
- `/set history`、`/set nohistory`: 输入过的行记入输入历史，或不记。
- `/show info|parameters|system|context`: 显示模型信息、当前设置、系统提示词，或对话用了多少上下文。
- `/save 名字`、`/load 名字`: 保存或读回对话，连同引擎状态，文件与 `/slots`（见下文）是同一种。别的引擎构建存的文件只读回对话，下一句会把整段对话重新预填。
- `/clear`: 清空对话。`/bye`、`/quit`、`/exit`: 退出。
- 以 `"""` 开头写多行消息。Ctrl+C 停下当前这个回答；在提示符处连按两次 Ctrl+C 退出，Ctrl+D 也退出。

### `stblarge list`

`stblarge list` 列出本机的模型：各在哪里、多大、转换后的副本，以及能不能运行。

### `stblarge serve`

`stblarge serve 模型` 提供 HTTP 接口（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/messages`），支持流式输出和工具调用。另有 `/v1/models`、`/health`、`/metrics`、`POST /slots/{id}`。不带 `--parallel` 时一次处理一个请求；带 `--parallel N` 时同时处理 N 个，只有 NVFP4 权重的 Qwen3.8-Flash-Next 支持。请求里的 `temperature` 大于 0 时按采样生成，`top_p`、`top_k`、`seed` 同时生效；其余情况（不带 `temperature` 或为 0）用贪心解码。与 `stblarge run` 一样，它会下载并转换模型需要的文件。这期间端口已经打开，模型载入完成前所有接口返回 503。客户端断开时，生成在下一步就停下。

- `--host ADDR`: 监听地址（默认 127.0.0.1；0.0.0.0 表示所有网卡）。
- `--port N`: 端口（默认 8008）。
- `--api-key KEY`: 除 `/health` 外的接口都要带这个密钥。
- `--ctx N`: 上下文长度，单位 token（默认 65536）。
- `--parallel N`: 同时处理几个请求，每个请求占一个 `--ctx` 个 token 的槽（默认 1，取值 1 到 64）。每个请求的输出与它单独跑时相同（贪心，或带 `seed` 的采样）。预填不合批，与别的请求的生成轮流进行。N 大于 1 只有 NVFP4 权重的 Qwen3.8-Flash-Next 支持，并且要所有专家都在内存里、多出的 N − 1 个槽在模型载入后的空闲内存里放得下（另留 1 GiB）。模型不支持或条件不满足时，服务退出并说明原因。这一版之前编译的引擎库要重新编译（`make -C stbl`）。
- `--max-queue N`: 配合 `--parallel`：所有槽都忙时，新请求排队等候；排队的已有 N 个时，新请求返回 503（默认 0，不限）。排队中的流式请求照常收到心跳行。
- `--reserve GIB`: 给别的程序留多少内存（服务默认一共留出 15 GiB）。
- `--headroom GIB`: 定专家缓存大小时留出的空闲内存，替代引擎自己的留白（`--reserve` 在它之上再加）。
- `--served-model-name NAME`: `/v1/models` 和响应里显示的模型名。
- `--cache-max-gib GIB`: 专家缓存的上限。
- `--session-budget-gib GIB`: 保存会话用的内存（默认 2）。
- `--max-prefixes N`, `--prefix-min N`: 保留多少个系统提示词前缀（默认 8），以及值得保留的最短长度，单位 token（默认 64）。
- `--no-warm`: 启动时不读回上次运行的专家缓存。
- `--default-chat-template-kwargs JSON`: 请求没写思考设置时用的默认值（默认不思考）。
- `--override-generation-config JSON`: 请求没写 `temperature`、`top_k`、`top_p`、`min_p` 以及 XTC、mirostat 的设置时用的默认值（默认不设，这类请求用贪心解码）。模型自带的 `generation_config.json` 里的默认值不生效。
- `--thinking-budget N`、`--draft-accept-ratio R`、`--context-shift`: 请求参数 `thinking_budget`、`draft_accept_ratio`、`context_shift` 的默认值（默认分别为不限、1、关）。
- `--context-shift-ratio F`: 开了 context shift 时，丢掉早先的轮次，直到提示词最多占上下文的 1 − F（默认 0.25）。
- `--repetition-stop PERIOD,SPAN`: 生成的最后 SPAN 个 token 在重复一段不超过 PERIOD 个 token 的内容时就停止，此时 `finish_reason` 为 `length`（默认 64,1024；0 表示关闭）。
- `--heartbeat-s S`: 流式输出等待期间，每 S 秒发一行注释（默认 15）。
- `--prefill-chunk-s S`: 流式请求的长提示词按约 S 秒一块分块预填，客户端断开时在下一块就停下。输出不变，但预填会略慢。不带 `stream` 的请求一次喂完（默认 0，不分块）。
- `--no-prompt-checkpoint`: 不在每段提示词的历史末尾保存对话状态（默认保存）。
- `--message-checkpoints`: 在更早的消息边界上也保存对话状态，这样改了中段历史时，只从改动之前最近的边界起重新预填。它与会话共用 `--session-budget-gib`。第一份同时用来量状态大小；预算放不下三份满上下文的状态时，之后不再存，日志会写明（默认关）。
- `--responses-store N`: 在内存里保留 `/v1/responses` 最近的 N 个回答，供 `previous_response_id` 与 `GET /v1/responses/{id}` 使用。最久没用的先丢，重启后全部丢失（默认 256；0 表示不留）。
- `--responses-strict-tools`: 在 `/v1/responses` 上，由 OpenAI 服务器执行的工具返回 400，而不是跳过（默认关）。
- `--slot-save-path DIR`: `/slots` 存盘与读回文件用的目录（默认不设，此时存盘与读回返回 501）。
- `--no-download`、`--no-convert`: 同 `stblarge run`。
- `--revision REV`、`--state-dir DIR`: 同上。

#### 各接口

- `/v1/completions` 不接受输出约束。带约束的请求（JSON 的 `response_format`、`structured_outputs`、`guided_choice`、正则或文法）返回 400，报错里说明改把提示词发到 `/v1/chat/completions`。
- `/v1/responses` 是 OpenAI 的 Responses 接口。输入可以是字符串或消息、工具调用、工具结果、思考项；输出是 reasoning、message、function_call 项，流式事件照 OpenAI 的格式。`previous_response_id` 接着一个存下的回答继续；`GET`、`DELETE /v1/responses/{id}` 读取或删除一个；`"store": false` 的回答不存。工具可以是 `function`、`custom`（以 `custom_tool_call` 返回）或 `namespace`（其中的函数以 `<namespace>__<name>` 交给模型）。由 OpenAI 服务器执行的工具，如 `web_search`、`file_search`、`mcp`，会被跳过并记日志。`background`、`conversation`、`prompt`、`tool_choice` 里的 `allowed_tools`、`input_file` 返回 400。JSON 格式可以写在 `text.format` 里（`json_object` 或 `json_schema`），`structured_outputs` 与 `guided_choice` 在这里同样可用。
- `/v1/messages`（Anthropic 的 Messages 接口）接受 `thinking`（`{"type": "enabled", "budget_tokens": N}` 思考满 N 个 token 就收尾作答；`adaptive` 开思考；`disabled` 关思考）、`tool_choice`（`auto`、`any`、`tool` 或 `none`）与 `disable_parallel_tool_use`、`stop_sequences`（此时 `stop_reason` 为 `stop_sequence`）、`temperature`、`top_p`、`top_k`。不检查 Anthropic 自己的限值，如 `budget_tokens` 至少 1024、`temperature` 最多 1。流式输出时，`message_start` 里的 usage 给出真实的输入 token 数。
- `/v1/responses` 与 `/v1/messages` 也接受 `/v1/chat/completions` 的这些参数，名字与校验都相同：`seed`、`top_k`、`min_p`、`stop_token_ids`、三种惩罚、`logit_bias`、`min_tokens`、`bad_words`、DRY、XTC、mirostat、`draft_accept_ratio`、`context_shift`，以及用于输出约束的 `structured_outputs` 和 `guided_choice`。`/v1/responses` 另接受 `stop`、`chat_template_kwargs`、`thinking_budget`；在 `/v1/messages` 上，这些由 `stop_sequences` 与 `thinking` 来表达。
- `POST /slots/{会话 id}?action=save|restore|erase` 把一个会话的引擎状态存进文件、从文件读回，或丢掉，做法同 llama.cpp 的服务器。存盘与读回要带 `{"filename": 名字}`，并要开 `--slot-save-path`；丢掉不需要。名字只能用字母、数字、`.`、`_`、`-`，最多 64 个字符，不以 `.` 开头。文件只能在同一个引擎构建、同一个模型上读回；别的构建存的文件（包括上一版发布的）返回 400。文件不存在或读不了时返回 404 或 400 并说明原因，会话保持原样。带 `--parallel` 时，这个请求要等到有空槽、且这个会话上正在跑的请求做完。
- `/metrics` 以 Prometheus 文本格式输出。新增直方图，前缀为 `stblarge:`：首个 token 的等待时间、排队时间、端到端时间、每轮的预填与解码时间和速度、每轮的提示与生成 token 数、每次验证确认的 token 数。另有投机解码的计数：草稿数、草稿 token 数、接受的 token 数，以及各草稿位置的接受数与接受率。原有的行保留前缀 `stblarge_`；带 `--parallel` 时多一行 `stblarge_requests_running`。

#### 请求里可带的参数

OpenAI 接口或 vLLM 里有的参数，名字与含义与它们相同。`thinking_mode`、`thinking_budget`、`draft_accept_ratio`、`context_shift`、`conversation_id` 是本引擎自己的。

有些请求生成得较慢，输出不变。GLM-5.3-Flash 上采样较慢；`top_k` 大于 128，或 `top_p` 小于 1 而不带 `top_k` 时，采样也较慢。要 `logprobs`、输出约束、强制调用工具、`min_p`、惩罚类参数、DRY、XTC、mirostat、`logit_bias`、`min_tokens` 或 `bad_words` 时，生成也会变慢。

**采样。** `top_k`、`top_p`、`min_p`、`seed`、XTC、mirostat 只在采样时起作用；其余情况下只检查取值，不起作用。`repetition_penalty`、`frequency_penalty`、`presence_penalty`、`logit_bias`、`min_tokens`、`bad_words`、DRY 在贪心解码时也起作用。DRY、XTC、mirostat 只在给了各自的参数时起作用。

| 参数 | 作用 | 不带时 |
|---|---|---|
| `temperature` | 大于 0：按这个温度采样。0：贪心。 | 贪心，或 `--override-generation-config` 的值 |
| `top_k` | 只在概率最高的 K 个 token 里采样；-1 或 0 表示不限。 | 不限 |
| `top_p` | 在概率最高的 token 里采样，累计概率到 P 为止，取值 (0, 1]。 | 1 |
| `min_p` | 去掉概率低于「最高者 × `min_p`」的 token；取值 [0, 1]。 | 0 |
| `seed` | 同一个 seed 得到同样的输出。 | 每次新取一个，响应里的 `stbl.seed` 给出用的是哪个 |
| `n` | 回答的个数，依次生成。 | 1 |
| `repetition_penalty` | 提示词或输出里出现过的 token：正的 logit 除以 r，负的乘以 r。 | 1 |
| `frequency_penalty`、`presence_penalty` | 减去 f ×（该 token 在输出里出现的次数）+ p ×（出现过为 1）。 | 0 |
| `logit_bias` | `{token id: 值}`，把值加到该 token 的 logit 上。 | 无 |
| `min_tokens` | 生成满 N 个 token 之前不会结束。 | 0 |
| `bad_words` | 不生成这些词。 | 无 |
| `dry_multiplier`、`dry_base`、`dry_allowed_length`、`dry_penalty_last_n`、`dry_sequence_breakers` | DRY：会把「与前文重复的一段」再延长的 token 在 n ≥ a 时被罚 m × b^(n − a)，其中 m 是 `dry_multiplier`，b 是 `dry_base`（须大于 1），n 是这一段的长度，a 是 `dry_allowed_length`。`dry_penalty_last_n` 是只看最后多少个 token（-1：整个上下文）；重复的一段不跨过 `dry_sequence_breakers` 里的字符串。 | 关（`dry_multiplier` 为 0）；1.75、2、-1、`["\n", ":", "\"", "*"]` |
| `xtc_probability`、`xtc_threshold` | XTC：以概率 p 去掉概率不低于阈值的 token，只留其中最不可能的那个。与小于 1 的 `draft_accept_ratio` 同用时返回 400。 | 关（`xtc_probability` 为 0）；0.1 |
| `mirostat`、`mirostat_tau`、`mirostat_eta` | Mirostat 1 或 2：截断候选，让意外度保持在目标 τ 附近，按速率 η 调整。与 `top_k`、小于 1 的 `top_p`、`min_p`、`xtc_probability`、小于 1 的 `draft_accept_ratio` 或输出约束同用时返回 400。 | 关（`mirostat` 为 0）；5.0、0.1 |

**输出与工具。** 一个请求最多带一种输出约束：`response_format`、强制调用的 `tool_choice`，或 `structured_outputs` 的一种（或对应的 `guided_*` 写法）。两种同用时返回 400。

| 参数 | 作用 | 不带时 |
|---|---|---|
| `max_tokens` | 最多生成多少 token。 | 上下文剩下的长度（`/v1/models` 里的 `max_model_len` 是 `--ctx` 减 8） |
| `stop`、`stop_token_ids` | 遇到其中任何一个就停；停止字符串可以跨 token。`finish_reason` 为 `stop`，`stop_reason` 给出命中的那个。 | 无 |
| `logprobs`、`top_logprobs` | 每个输出 token 的对数概率，取模型在温度之前的原值；`top_logprobs` 最多 20。`/v1/completions` 也接受 `logprobs`。 | 无 |
| `response_format` | `json_object` 或 `json_schema`：内容限定在 schema 允许的 JSON 里。schema 用了不支持的关键字时返回 400；支持哪些见 `stbl/json_constraint.py`。思考模式下从思考结束处开始约束。 | 不约束 |
| `structured_outputs.json`、`guided_json`、`json_schema` | 内容限定在这个 schema 允许的 JSON 里；空 schema 表示任意对象。 | 无 |
| `structured_outputs.json_object` | `true`：内容是一个 JSON 对象。 | 无 |
| `structured_outputs.choice`、`guided_choice` | 回答限定为给出的几个字符串之一。 | 无 |
| `structured_outputs.regex`、`guided_regex` | 整个回答匹配这个正则表达式（Rust 风格；`.` 也匹配换行；首尾的 `^`、`$` 会被去掉）。反向引用、前后断言、`\b`、`(?i)` 这类行内修饰等不支持的写法返回 400，并点名是哪一处。 | 无 |
| `structured_outputs.grammar`、`guided_grammar`、`grammar` | 回答遵循一份 GBNF 文法，或 vLLM 默认后端那种 EBNF 文法，从 `root` 开始。直接左递归可以用。Lark 文法、lookahead、间接左递归等不支持的写法返回 400，并点名是哪一处。 | 无 |
| `tool_choice` | `auto`、`none`、`required` 或指定一个函数。后两种按工具的 schema 把回答限定为 JSON，作为 `tool_calls` 返回。 | `auto` |
| `parallel_tool_calls` | `false`：强制调用工具时只出一个调用。 | — |
| 工具调用的参数 | 类型按工具的 schema 定；流式输出时分段送出。 | — |
| `continue_final_message` | 把最后一条 assistant 消息当作回答的开头，接着往下写。 | 关 |

**思考与引擎选项。**

| 参数 | 作用 | 不带时 |
|---|---|---|
| `chat_template_kwargs.enable_thinking`、`reasoning_effort`、`thinking_mode` | 思考开关与力度，按各模型聊天模板接受的写法。`reasoning_effort` 写在请求顶层也认。 | 不思考，或 `--default-chat-template-kwargs` 的值 |
| `thinking_budget` | 思考满 N 个 token 就收尾，接着生成回答。 | 不限，或 `--thinking-budget` 的值 |
| `draft_accept_ratio` | 小于 1 时，草稿 token（引擎猜的、由模型核对的 token）的概率不低于最高者的 R 倍也会被接受。这时输出可能与模型自己的不同；`usage.lenient_tokens` 给出这样接受的 token 数。贪心解码下实测更快；`temperature` 大于 0 时没有量过，可能更慢。等于 1 时输出不变。 | 1，或 `--draft-accept-ratio` 的值 |
| `context_shift` | `true`：对话放不下时丢掉最早的几轮（系统提示词和工具保留），而不是返回 400。此时的回答针对的是缩短后的对话。 | 关，或 `--context-shift` |
| `conversation_id`（或请求头 `X-Conversation-Id`） | 接着这个对话的引擎状态继续。不带时，引擎从与提示词开头相符的最长已存会话接着做。 | — |

</details>

## 为什么要转换？

权重只是重新打包，没有量化。转换后的文件解码出来与官方权重逐位相同。文件更小，所以从 SSD 读得更少，内存里能放更多专家。输出与用原始文件时相同。

## 许可证

STBLarge 以 [GNU Affero 通用公共许可证第 3 版](LICENSE)（AGPL-3.0）发布。欢迎商业合作。

## 联系

邮箱：joyzhang144@gmail.com<br>
Discord：`joyzhang14`
