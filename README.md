<!-- README.zh-CN.md is this page in 简体中文: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><b>SSD-streaming inference engine that eliminates waiting on the disk and pushes the machine to its limit.</b></p>

<p align="center"><a href="docs/STBLarge-technical-report.pdf">Technical report</a></p>

<p align="center"><sub><b>English</b>&ensp;·&ensp;<a href="README.zh-CN.md">简体中文</a></sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/speed-dark.png">
    <img src=".github/assets/speed.png" alt="Speed of each sample and the average, for each supported model on one DGX Spark" width="880">
  </picture>
</p>

## Beyond the Single DGX Spark

Due to limited funding, I have so far developed and tested the engine on only one NVIDIA DGX Spark. If you have other machines, I would be glad to work with you to bring this method to them.

## Use it

It needs an NVIDIA DGX Spark (CUDA 13) and Python 3.12 or later.

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e . && make -C stbl
```

`stblarge run MODEL` does everything in one step. The first time, it downloads the model and converts it if the model needs that, and then it opens a chat. Later runs start from what is already on the machine, and a download or a conversion that was stopped goes on from where it stopped.

**[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (510 GB download)

```bash
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017
```

**[Hy4-flash](https://huggingface.co/tencent/Hy4-flash)** (441 GB download; the one-time conversion takes about 4 minutes; about 776 GB of free space in all)

```bash
stblarge run tencent/Hy4-flash
```

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (328 GB download; the one-time conversion takes about 30 minutes; about 954 GB of free space in all, of which 257 GB is an intermediate copy that can be deleted afterwards)

```bash
stblarge run zai-org/GLM-5.3-Flash
```

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (360 GB download and a one-time conversion; about 657 GB of free space in all)

```bash
stblarge run Qwen/Qwen3.8-Flash-Next
```

**[Qwen3.8-Flash-Next, NVFP4 weights](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4)** (106 GB download; 4-bit weights published by a third party)

```bash
stblarge run local-inference-lab/Qwen3.8-Flash-Next-NVFP4
```

`stblarge run` checks the free space before it starts. `stblarge list` shows the models on this machine and the path of that intermediate copy. For a model that needs conversion, `stblarge convert MODEL` downloads and converts it without opening a chat.

<details>
<summary>All parameters and server</summary>

### `stblarge run`

`stblarge run MODEL` downloads the model and makes its converted copies when they are missing, then opens a chat in the terminal. With a prompt after the model, with `-p`, or with text from a pipe, it prints one answer and exits. Piped text goes before the prompt.

- `-p, --prompt TEXT`: one prompt; the answer is printed and the command exits.
- `-n, --max-tokens N`: tokens per answer at most (default 4096).
- `--system TEXT`: system prompt.
- `--think[=LEVEL]`, `--thinking`: thinking mode; the reasoning is printed too. `LEVEL` is an effort the model takes, such as `low`, or `off`.
- `--hidethinking`: do not print the reasoning.
- `--verbose`: after each answer, print the time to the first token and the prefill and generation speeds.
- `--log`: show the engine's own lines in the terminal. Without it, on a terminal, they go to `run.log` beside the history file (`~/.local/state/stblarge/`), and after an error, the last 12 lines are printed.
- `--format json`: answer in JSON.
- `--ctx N`: context length in tokens (default 32768).
- `--reserve GIB`: memory left to other programs (default 0, the fastest). The answers stay the same.
- `--revision REV`: revision of the Hugging Face repo (default: the revision this release was checked with; when only another complete revision is on this machine, that one is used, with a note, and nothing is downloaded; a newer upstream revision is only reported).
- `--no-download`: a model that is not on this machine is an error; nothing is downloaded.
- `--no-convert`: missing copies are not made; the model runs from its original weights, more slowly.
- `--state-dir DIR`: where the engine keeps its measurements of the machine (default `~/.cache/stblarge`).

In the chat, `/?` lists every command.

- `/set temperature|top_k|top_p|seed VALUE`: sampling settings.
- `/set think [on|off|EFFORT]`, `/set nothink`: thinking mode.
- `/set system TEXT`: system prompt (`"""` for several lines).
- `/set accept R`: `draft_accept_ratio` (see below).
- `/set format json`, `/set noformat`: answer in JSON, or freely.
- `/set verbose`, `/set quiet`: print the speeds after each answer, or not.
- `/set hidethinking`, `/set showthinking`: hide or show the reasoning.
- `/set contextshift on|off`: `context_shift` (see below).
- `/set history`, `/set nohistory`: keep typed lines in the input history, or not.
- `/show info|parameters|system|context`: the model, the settings, the system prompt, or how much of the context is used.
- `/save NAME`, `/load NAME`: save or load the conversation, with its engine state.
- `/clear`: clear the conversation. `/bye`, `/quit`, `/exit`: exit.
- `"""` starts a message of several lines. Ctrl+C stops the current answer; at the prompt, Ctrl+C twice in a row exits, as Ctrl+D does.

### `stblarge list`

`stblarge list` shows the models on this machine: where each one is, its size, its converted copies, and whether it can run.

### `stblarge serve`

`stblarge serve MODEL` serves an HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`), with streaming and tools. It also answers `/v1/models`, `/health`, and `/metrics`. It serves one request at a time. A request is decoded greedily unless it sets `temperature` above 0. With `temperature` above 0, it is sampled, and `top_p`, `top_k`, and `seed` apply. Like `stblarge run`, it downloads and converts what the model needs. Meanwhile, the port is already open, and every endpoint answers 503 until the model is loaded. When a client disconnects, its generation stops at the next step.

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
- `--default-chat-template-kwargs JSON`: thinking settings for requests that do not set them (default: no thinking).
- `--override-generation-config JSON`: `temperature`, `top_k`, `top_p`, and `min_p` for requests that do not set them (default: none, so those requests are greedy). The defaults in a model's `generation_config.json` are not used.
- `--thinking-budget N`, `--draft-accept-ratio R`, `--context-shift`: defaults for the request parameters `thinking_budget`, `draft_accept_ratio`, and `context_shift` (default: no budget, 1, and off).
- `--context-shift-ratio F`: with context shift on, turns are dropped until the prompt fills at most 1 − F of the context (default 0.25).
- `--repetition-stop PERIOD,SPAN`: end a generation once its last SPAN tokens repeat a stretch of at most PERIOD tokens; `finish_reason` is then `length` (default 64,1024; 0 turns it off).
- `--heartbeat-s S`: while a stream waits, send a comment line every S seconds (default 15).
- `--no-prompt-checkpoint`: do not save a conversation's state where each prompt's history ends (saved by default).
- `--no-download`, `--no-convert`: as in `stblarge run`.
- `--revision REV`, `--state-dir DIR`: as above.

#### Parameters in a request

Names and meanings follow the OpenAI API and vLLM, except for `thinking_mode`, `thinking_budget`, `draft_accept_ratio`, `context_shift`, and `conversation_id`, which are this engine's own.

Some requests are generated more slowly, with the same output. Sampling is slower on GLM-5.3-Flash, and with a `top_k` above 128 or a `top_p` below 1 without a `top_k`. Asking for `logprobs`, a `response_format`, `guided_choice`, a forced tool call, `min_p`, a penalty, `logit_bias`, `min_tokens`, or `bad_words` also slows generation, greedy or sampled.

**Sampling.** `top_k`, `top_p`, `min_p`, and `seed` act only when the request is sampled; otherwise, they are checked and ignored. `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `logit_bias`, `min_tokens`, and `bad_words` apply to greedy decoding too.

| Parameter | What it does | Not set |
|---|---|---|
| `temperature` | Above 0: sample at this temperature. 0: greedy. | Greedy, or `--override-generation-config` |
| `top_k` | Sample only among the K most likely tokens; -1 or 0 means no limit. | No limit |
| `top_p` | Sample among the most likely tokens up to a total probability of P, in (0, 1]. | 1 |
| `min_p` | Drop tokens whose probability is below `min_p` times the top token's; in [0, 1]. | 0 |
| `seed` | The same seed gives the same output. | A new seed each time, returned in the response's `stbl.seed` |
| `n` | Number of answers, generated one after another. | 1 |
| `repetition_penalty` | For tokens in the prompt or the output, divides a positive logit by r and multiplies a negative one by r. | 1 |
| `frequency_penalty`, `presence_penalty` | Subtract f × (times the token is in the output) + p × (1 if it is in the output). | 0 |
| `logit_bias` | `{token id: value}`; the value is added to that token's logit. | None |
| `min_tokens` | The answer cannot end before N tokens. | 0 |
| `bad_words` | These words are never generated. | None |

**Output and tools.**

| Parameter | What it does | Not set |
|---|---|---|
| `max_tokens` | Tokens to generate at most. | The rest of the context (`max_model_len` in `/v1/models` is `--ctx` minus 8) |
| `stop`, `stop_token_ids` | Generation stops at any of these; a stop string may span tokens. `finish_reason` is `stop`, and `stop_reason` gives the match. | None |
| `logprobs`, `top_logprobs` | The log probability of each output token, from the model before temperature; `top_logprobs` is at most 20. `/v1/completions` takes `logprobs` too. | None |
| `response_format` | `json_object` or `json_schema`: the content is JSON that the schema allows. A schema keyword that is not supported is a 400; `stbl/json_constraint.py` lists the supported ones. In thinking mode, the constraint starts where the thinking ends. | Free text |
| `guided_choice` | The answer is one of the given strings. | None |
| `tool_choice` | `auto`, `none`, `required`, or a named function. With the last two, the reply is JSON that the tool's schema allows, returned as `tool_calls`; together with `response_format`, they are a 400. | `auto` |
| Tool-call arguments | Their types follow the tool's schema; they are streamed in pieces. | — |
| `continue_final_message` | The last assistant message is the start of the answer, and the model continues it. | Off |

**Thinking and engine options.**

| Parameter | What it does | Not set |
|---|---|---|
| `chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_mode` | Thinking on or off, and its effort, as each model's chat template takes them. `reasoning_effort` also works at the top level of the request. | No thinking, or `--default-chat-template-kwargs` |
| `thinking_budget` | After N thinking tokens, the thinking is closed and the answer is generated. | No limit, or `--thinking-budget` |
| `draft_accept_ratio` | Below 1, a draft token (a guess that the model checks) is also accepted when its probability is at least R times the top token's. The output may then differ from the model's own; `usage.lenient_tokens` counts such tokens. It was measured faster with greedy decoding; with `temperature` above 0, it has not been measured and may be slower. At 1, the output is unchanged. | 1, or `--draft-accept-ratio` |
| `context_shift` | `true`: a conversation that does not fit drops its earliest turns (the system prompt and tools stay) instead of returning a 400. The answer is then to the shorter conversation. | Off, or `--context-shift` |
| `conversation_id` (or the `X-Conversation-Id` header) | Continues this conversation's engine state. Without it, the engine resumes from the longest saved session that matches the start of the prompt. | — |

</details>

## Why convert?

The weights are repacked, not quantized. The converted files decode to the exact bits of the released weights. Because they are packed smaller, less is read from the SSD and more experts fit in memory. The output is the same as with the original files.

## License

STBLarge is licensed under the [GNU Affero General Public License v3.0](LICENSE). I am open to commercial partnerships.

## Contact

Email: joyzhang144@gmail.com<br>
Discord: `joyzhang14`
