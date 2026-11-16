# STBLarge

单台 DGX Spark（GB10，121 GiB 统一内存，一块 NVMe）原精度运行 DeepSeek-V4.1-Flash-1017：路由专家放 SSD 串流，输出与官方模型逐 token 相同（贪心解码）。

## 快速开始

前置条件：

- DGX Spark（GB10，`sm_121`），CUDA 13 工具包（`nvcc`；不在 `PATH` 时自动用 `/usr/local/cuda/bin/nvcc`）
- Python 3.12
- 约 500 GB 磁盘放官方权重（476 GB，放在 NVMe 上）

先取代码，以下命令都在仓库根目录执行：

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
```

1. 安装 `stblarge` 命令和 Python 依赖（虚拟环境；PyPI 上 ARM64 的 torch 自带 CUDA）：

   ```bash
   python3 -m venv .venv && . .venv/bin/activate && pip install -e .
   ```

2. 编译引擎（生成 `stbl/libstbl.so`）：

   ```bash
   make -C stbl
   ```

3. 下载官方权重（Hugging Face 原版，存进 Hugging Face 缓存，和 vLLM 一样；中断后重跑接着下）：

   ```bash
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1017
   ```

   这步可以跳过：下一步第一次用仓库名时会自动下载。

4. 起 OpenAI 兼容服务（默认 `127.0.0.1:8008`、agent 模式；载入约 1 分钟，期间请求返回 503「Loading model」，日志出现 `listening on` 后可用）：

   ```bash
   stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017
   ```

   整机只跑 STBLarge 时加 `--mode turbo` 最快；`--host`、`--port`、`--ctx`（默认 65536）同 vLLM / llama-server 的用法。

5. 另开一个终端，看服务里的模型：

   ```bash
   curl -s http://127.0.0.1:8008/v1/models
   ```

6. 发一个对话请求：

   ```bash
   curl -s http://127.0.0.1:8008/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "你好"}], "max_tokens": 64}'
   ```

7. 不起服务，直接在终端里对话（带 `-p` 时只答这一句就退出）：

   ```bash
   stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 -p "用一句话介绍你自己。"
   ```

说明：

- 模型参数可以是 Hugging Face 仓库名（下载到缓存），也可以是本地目录（例如 `stblarge serve ~/models/DeepSeek-V4.1-Flash-1017`）；不写时用环境变量 `STBL_OFFICIAL`，再没有就用 `~/models/DeepSeek-V4.1-Flash-1017`。测过的权重版本是 `1bae0e1`（之后的版本只多了 `chat_template.jinja`，权重相同），要钉住就加 `--revision 1bae0e1088993b9b82de08f59de5be5a34e42170`。
- 专家缓存大小按空闲内存自动定，不用设任何环境变量；两种模式的区别见下面「两种运行模式」。
- 服务端点：OpenAI 兼容 `POST /v1/chat/completions`（`stream`、`tools`）、`POST /v1/completions`（文本原样作提示）；Anthropic 兼容 `POST /v1/messages`（`stream`、`tools`、`thinking`）与 `POST /v1/messages/count_tokens`；另有 `GET /health`、`GET /v1/models`、`GET /metrics`（Prometheus 文本格式）、`POST /tokenize`、`POST /detokenize`。OpenAI SDK 用 `base_url="http://127.0.0.1:8008/v1"`，Anthropic SDK 用 `base_url="http://127.0.0.1:8008"`。
- `--api-key KEY`（默认不开，不开时 key 随便填）：除 `/health` 外都要带 `Authorization: Bearer KEY`（Anthropic 客户端的 `x-api-key` 也认）；用 `--host 0.0.0.0` 对外监听时建议开。
- 流式响应只在请求带 `"stream_options": {"include_usage": true}` 时，最后单独发一块 `choices` 为空的 usage（OpenAI 的规则）。
- 只做贪心解码（输出与官方模型逐 token 相同）：`temperature`、`top_p` 收下但不起作用，`n` 只能是 1。
- 停服务按 Ctrl+C（或发 SIGTERM），退出前存专家缓存清单，下次启动读回。

## 用法

下载官方检查点目录（safetensors 分片、`config.json`、`tokenizer.json`、`inference/`、`encoding/`），直接指给引擎，不转换、不生成中间文件：

```bash
cd stbl && PATH=/usr/local/cuda/bin:$PATH make
STBL_OFFICIAL=/path/to/DeepSeek-V4.1-Flash-1017 python run.py out.pt --prompt "你好" --tokens 256
```

`stbl_open` 从这个目录读权重和 `config.json`；Engram 哈希布局由目录里官方的 `inference/engram.py` 现算（`stbl/ckpt_meta.py`，在调用方的 Python 进程里跑），所以 Python 环境要有官方推理代码的依赖（torch、transformers、tokenizers、numpy、sympy）。

## 优化点

- 直读官方 safetensors，按原生 FP8 / BF16 / MXFP4 计算，不转格式、不压缩
- 路由专家放 SSD，io_uring 读盘跑满约 12.3 GB/s；按官方布局原样拷进缓存槽，专家 kernel 直接解码，落地不再做 GPU 重排
- 专家缓存按空闲内存自动定大小，尾部按衰减频率淘汰
- 长输出稳态淘汰（`STBL_EVICT_LONG=0` 关）：上次预填（或开头）之后生成满 1024 个位置起，淘汰改在最久未用的 4096 个里挑衰减用量最低的、半衰期 256 个位置（缓存已满、缺失多是被挤出的专家），切换时先按原半衰期把用量衰减到当下；决策重放 A/B lbw-en-98 +1.80%、lbw-zh-95 +0.40%（缺失 7.39 → 6.90、5.62 → 5.38 / token），其余 4 个样本（生成不到 1024 个位置）不切换、不受影响
- 草稿头专家并入共享缓存、词嵌入表按需读行，内存让给专家缓存
- Engram 行一次 io_uring 批量提交
- 官方 DSpark 草稿头投机解码，按置信度和在线拟合的验证代价定验证长度
- 草稿头惰性求值：先算置信度、逐个决定验不验，不验的草稿不读输出头和 markov 头
- 验几个草稿按草稿数分别计价（草稿块是各草稿数都要付的已花成本，验 1 个起才加输出头和每步 markov，各段在线计时），接受概率再加草稿第 1、2 名分差（margin）：原 5 提示词 × 512 token 同次快 1.4%（5/5）
- 草稿全中的轮之后改用 7 位置草稿块，每轮最多验 7 个草稿（代码 / 工具类每轮多出约 0.3～0.9 个 token）：13 样本 +3.3%，主要来自两个离群样本，增益未确定
- 主输出头带证明筛选：FP8 副本打分 + 逐行误差界圈出候选，只对候选行按原版 BF16 算 argmax，结果逐位不变
- 草稿输出头筛选（`STBL_DS_SCREEN=0` 关）：草稿读的 FP8 副本再做一份 MXFP4 副本（多占 335 MiB）先打分，只在第 1、2 名误差界的 0.1 倍窗口内按 FP8 精确算（草稿与 margin 与全量 FP8 头相同，5 提示词 4601 个草稿 0 处不同；草稿只决定验哪些，输出不受影响）：读头每轮 3.2 → 2.1 ms，原 5 提示词同次 +0.56%（4/5，散文 +0.6～1.2%）
- 预读：下一层路由器猜每个位置前 5，没选中的立刻停读，预读提前发出；猜测的输入用对齐的路由器透镜（本层注意力后的流按下一层注意力侧 mHC 系数重算合并，再过下一层 FFN 归一化），在本层路由之后排队、发完需求读时才取，覆盖 59.9 → 61.6%（`STBL_LENS=0` 改回用本层 FFN 输入）
- 等读盘猜测：预计等读盘够久时，趁 GPU 空着先算下一层路由，预读各位置前 6 名里的缓存外专家，门槛在线自调；猜测在算时暂缓旧路由器预读，等在途预读时也收猜测结果
- 等读盘时先算下一层（`STBL_WAVE=0` 关）：猜测拿到下一层路由后，对第一个缺专家位置之前的位置（流已精确）先在旁路流算下一层的缓存内专家；到下一层时 GPU 逐位比对输入行、主机比对路由权重，相同就直接取结果、从专家批里去掉这一列，期间这些缓存槽不淘汰
- 需求读在飞时仍放行最多 8 片预读（`STBL_PF_WITH_DEMAND=0` 关）
- 需求读在飞时读盘线程忙轮询完成队列（`STBL_IO_SPIN=0` 关）：不睡在 io_uring_enter 里，读盘核就不会进深睡眠，完成中断到来时不用先等它醒（单条读起步约 0.45 → 0.30 ms）；只在有需求读时多占一个核；4 短样本决策重放确认 +0.81%（4/4）
- 已被本层路由选中、还在读的预读，未开始的余片转入需求队列，和本层需求读一起读（`STBL_PF_PROMOTE=0` 关）；与透镜、专家核乘加融合 / 分组表三项合计 8 样本决策重放 A/B +0.55～0.92%
- 缺失专家按矩阵落地即发核（`STBL_EXPERT_EARLY=0` 关）：等读盘时某个缺失专家的 gate / up 片一落地就发它的 gate+up 核，down 片落地再发 down，不再等本层全部读完；结果逐位不变；6 样本决策重放 A/B 平均 +1.20%（6/6 更快）
- 落地托儿所：`STBL_NURSERY=64` 开，默认关（13 样本全套 −0.66%）。新读的专家（需求读与预读）由 io_uring 直接读进锁页内存槽（按文件的页内偏移放，O_DIRECT 原地落地），专家 kernel 就地算；主机等读盘、GPU 空着时再把用过的拷进缓存槽，没被选中的预读直接丢弃不拷。锁页槽占同一份内存预算（缓存少约 70 槽）。en-story 每次验证前向别的流上的落地拷贝 26.8 → 9.2 ms，逐位不变；原 5 提示词 × 512 token 同次快 1.8%（5/5）
- 分段 CUDA Graph 重放层内定形段，压掉 kernel 启动空档
- 程序化依赖启动（PDL，`STBL_PDL=0` 关）：每个核先读权重首块，再等前一个核完成后才读它的输出，图内与图外的核间接缝重叠掉；每次验证前向核间小间隙 en-story 2.1 → 0.6 ms、c-hashtable 3.8 → 1.0 ms，逐位不变；原 5 提示词同次快 0.45%（4/5）
- 同输入的 GEMV 合一次启动（`STBL_GEMV_MERGE=0` 关）：本层与下一层预看路由器、共享专家 w1 + w3、wq_a + wkv、压缩器 wkv + wgate 各并成一次启动（每行加法顺序不变，逐位相同），装满 SM、少一半启动：代码每次验证前向这四组 15.97 → 10.48 ms；原 5 提示词同次 +0.54%（4/5）
- hc 链融合（`STBL_HC_FUSE=0` 关）：每层两处的 hc 点积、Sinkhorn 混合系数（最后完成的块在同一核尾部算）与 hc_pre + RMSNorm + FP8 量化（与点积块并行）合成一次启动，每个值的加法顺序不变（逐位相同）：每次验证前向 hc 链在关键路径上的时间 en-story 2.91 → 2.23 ms、c-hashtable 3.61 → 2.92 ms，启动 328 → 169；原 5 提示词同次 +0.58%（5/5）
- GEMV / 专家 kernel 整行 16 字节读入，贴近内存带宽，结果逐位不变
- 专家 MXFP4 核加法树首层乘加融合（输入已 FP8 量化，乘积精确、加法顺序不变，逐位相同；`STBL_MX_FMA=0` 关），并按矩阵数与每矩阵列数改用 mx3 分组表（每矩阵 ≥ 6 列时 2 组 × 2 行；`STBL_MX_G=0` 回到原表）
- 专家 MXFP4 核的缩放因子每块一次用 16 字节读整块搬进共享内存，不再每个 lane 逐字节读（`STBL_MX_SSM=0` 关）：逐位相同；微基准显存上快 2～4%，4 短样本决策重放 A/B 平均 +0.99%（4/4 更快）
- 各位置稀疏注意力一次启动并入图
- 注意力打分核每块 16 头 × 32 位置、8 个头的 warp 规约一起做（加法树不变，逐位相同）：每次验证前向打分核合计 en-story 1.30 → 0.55 ms、c-hashtable 4.18 → 1.48 ms
- 验证前向的索引器走预填的 GPU 批量核（任何上下文长度，单位置前向也走；`STBL_IDX_BATCH=0` 关）：n 个查询一次打分、选候选块（过 16384 位置的门槛后）与 top-k，去掉每位置每层的启动、回传与同步；门槛以下每次验证前向的索引器 τ-bench 2.74 → 0.62 ms、15.8k token 输入 3.90 → 1.03 ms；17.2 万 token 的书每轮验证 226～264 → 193～228 ms，5 轮平均生成 13.21 → 14.99 tok/s，逐 token 不变
- 候选层之后的索引层（24/28/32/36）只给保留的候选块打分（`STBL_IDX_CAND=0` 关；解码与预填充都走）：过 16384 位置的门槛后，每个查询只算 2048 块 × 8 = 16384 个键的分数并在其中选 top-k，再映射回原位置，与「全量打分 + 块外置 −inf」逐位相同；解码 256k 14.90 → 16.08 tok/s（+7.9%）、128k +3.5%，预填充 128k → 192k 553 → 417 s（−25%），预填存出的会话状态逐字节不变
- 长上下文索引器两项（解码 1M 13.46 → 14.78 tok/s，+9.8%，逐 token 不变）：长行 top-k 分段多 block（`STBL_IDX_TOPK_MB=0` 关；解码与预填充都走）——超过 32768 个分数的行按 16384 一段各自选 top-k、再合并，结果与单 block 逐位相同，1M 键 3 个查询 1.87 → 0.27 ms，单开 +2.4%；解码一次验证的几个位置打分时各键只读一次（`STBL_IDX_SHARE=0` 关），分数逐位相同，1M 键 3 个查询 10.4 → 3.5 ms，单开 +6.4%
- 小核融合（`STBL_FUSE=0` 关）：hc_pre + RMSNorm + FP8 量化、q / kv 范数连 RoPE 与量化、输出 RoPE + 量化、SwiGLU + 量化各合成一个核，专家输入的量化随 ffn 范数一起在图内算好，路由分数由核直接写进锁页内存（去掉图内拷贝和它两侧的接缝）；每次验证前向的 GPU 事件 2157 → 1553、核间小间隙 3.0 → 2.1 ms，逐位不变；原 5 提示词 × 512 token 同次快 1.0%（4/5）；13 样本全套 +1.35%
- 逐层预填充：每层权重读一次、专家按 token 分组，长输入快 5～6 倍
- 预填充读进来的专家按用量留在缓存（只占空槽和冷槽），工作缓冲临时借缓存槽、用完归还
- 逐层预填充的专家池按需从缓存取槽，短于 512 位置的遍不预读下一层：117 轮智能体会话的预填总时间少 4.5%（64～511 token 的段快 6～8%）
- 预填充 GEMM 用 cp.async 把下一段权重预取进共享内存，稀疏注意力打分每线程算四条链、输出每线程两维，路由 top-k 8 线程，加法顺序不变、逐位相同；15.8k token 预填快 17%
- 常驻服务（`stbl/serve.py`）：模型与专家缓存常驻进程；会话切换时把序列状态（滑窗 KV、压缩 KV 与索引键、压缩器半块、Engram 历史、草稿窗口，每位置 6.4 KB + 约 11 MiB）在设备与主机内存之间拷进拷出，CUDA Graph 记住的地址不变，续写与不切换逐位相同；存档前先由 CPU 碰一遍目标页（新分配的主机内存否则在拷贝时逐页缺页），存一次约 35 MiB 的会话 约 200 → 2 ms；系统提示 + 工具表的前缀状态只算一次存成快照，新会话拷入后只预填后缀（τ-bench 首轮 3823 token 预填约 25 s → 后缀 22 token 约 2 s）；退出时存专家缓存清单，重启后在请求间隙读回（约 5.7k 个专家 9 s）
- 淘汰用的衰减计数改用跨会话单调的时钟（同一序列内与位置一致，切换会话或 `stbl_reset` 后接着走），换会话后新用到的专家照常计数
- 淘汰热度加路由名次软计数（`STBL_HEAT_SOFT=0` 关，默认 `0.5,12`）：没选中的第 7～12 名按 0.5^(名次−6) 记一点热度，常排在门口的专家更不容易被赶走；每 token 缺失 −2.2～−3.9%（6 个样本全降），速度持平，逐 token 不变
- 载入后先解除权重分片的映射、丢掉页缓存，再分配专家缓存：载入时的换出从每次 0.6～0.9 GiB 降到多数几十 MiB，载入也快约 10 s；留白按上下文自动定（4 GiB + 每位置 4 KiB）

## 速度

生成速度（tok/s）不含预填充，预填充时间单列。测于提交 b68f9a7（极速模式、默认设置），每个样本单独进程冷启动、跑到自然长度、各跑一次；13 个样本全部与已保存的输出逐 token 相同。

| 类别 | 样本 | 提示词 token | 预填充 s | 生成 token | 生成 tok/s |
| --- | --- | --- | --- | --- | --- |
| 代码 | c-hashtable | 37 | 5.2 | 910 | 29.04 |
| 代码 | py-lru | 31 | 4.6 | 1024 | 25.10 |
| 散文 | en-story | 29 | 4.5 | 1024 | 16.58 |
| 散文 | zh-essay | 24 | 4.0 | 632 | 16.79 |
| 聊天 | chat | 28 | 4.1 | 736 | 18.92 |
| 工具调用（BFCL v4） | simple_python_0 | 365 | 15.3 | 82 | 24.60 |
| 工具调用（BFCL v4） | multiple_0 | 685 | 18.8 | 95 | 19.81 |
| 工具调用（BFCL v4） | parallel_0 | 357 | 15.8 | 114 | 23.00 |
| 多轮智能体（τ-bench，22 轮） | airline-113 | 5267 | 59.4 | 3549 | 20.47 |
| 长输入（LongBench v2） | 66f39aa7 | 15834 | 79.4 | 512 | 18.08 |
| 长输入（LongBench v2） | 66fcf2f2 | 22435 | 114.4 | 512 | 18.88 |
| 长输出（LongBench-Write） | en-98 | 15 | 3.1 | 4594 | 17.37 |
| 长输出（LongBench-Write） | zh-95 | 40 | 5.0 | 3272 | 17.08 |

- 13 个样本平均：**20.44** tok/s；代码 / 散文 / 聊天 5 个提示词平均：21.28 tok/s
- 上一次全套（提交 fa28c06）13 样本平均 20.20 tok/s，同口径 +1.2%（13/13 变快）
- 每个样本只跑一次，单个样本两次之间的波动可超过 ±5%
- 内存：专家缓存按空闲内存自动定大小（约 103 GiB），留白默认 4 GiB + 每位置 4 KiB（极速模式）；`STBL_CACHE_HEADROOM_GIB` 可多留：留 20 / 35 / 50 GiB 时 13 样本平均生成速度 -8% / -18% / -29%（代码与工具调用掉得最多，长篇散文最少），输出不变

## 其他口径（单列）

以下数字口径与主表不同，不进上面的主表。

- agent 模式（留白 15 GiB），同一批 13 样本：平均 17.79 tok/s（比极速模式 −5.9%）
- 常驻服务跑 117 轮智能体会话（会话存取与前缀复用）：极速 / agent 模式生成 17.81 / 16.19 tok/s，每轮引擎耗时 p50 10.2 / 11.4 s、p90 21.8 / 23.9 s，117/117 轮与参考逐 token 相同
- 1M 上下文（`scripts/stress.py` 的 self-1m 模式：用本项目源码、开发记录与提交历史填满 100 万 token，极速模式）：预填充 66.9 tok/s（约 4.15 h），填满后生成 7.2 tok/s，5 道细节检索题全对（提交 7c65d0a）；提交 d746fda 上同类 100 万 token 输入预填充 110.6 tok/s（约 2.5 h），在 1M 处生成 13.45 tok/s，与刚预填完的参照逐 token 相同

## 两种运行模式

`run.py --mode turbo|agent`、`serve.py --mode turbo|agent`，模式自动带上全部设置，不用手调；两种模式输出相同。

| 模式 | 专家缓存留白 | 用途 |
| ---- | ------------ | ---- |
| 极速模式（turbo，`run.py` 默认） | 4 GiB + 每位置 4 KiB（ctx 64k 约 4.3 GiB，1M 约 8 GiB） | 整机只跑 STBLarge，速度最快；上面的速度表就是这个模式 |
| agent 模式（`serve.py` 默认） | 15 GiB（`--headroom` 可改，建议 10～15） | 可作为常驻服务运行，给其他服务留出内存 |

- 极速模式假定机器上没有别的大服务（vLLM 等其他大模型服务不同时运行）；留白取实测最快的一档：c-hashtable / en-story / lbv2-66f39aa7 同次对照，留 5 / 4 / 3 / 2 GiB 平均生成 16.77 / 17.05 / 16.87 / 15.77 tok/s（4 GiB 比 5 GiB 快 1.7%，偶有少量换页；2 GiB 运行中频繁换页、慢 6%）；每位置 4 KiB 给上下文与会话缓冲留量
- agent 模式：原 5 提示词（每轮 256 token，每样本一个新进程）留 10 GiB 16.19 tok/s、留 15 GiB 16.04 tok/s（极速模式 16.34 tok/s）；运行中系统可用内存最低 8.4 / 13.6 GiB
- `serve.py` 另把会话预算（`--session-budget-gib`，默认 2 GiB）留在留白之外，存下的会话不挤占留给别人的内存

## 常驻服务

```
cd stbl
python serve.py                      # agent 模式，127.0.0.1:8008，ctx 65536
python serve.py --mode turbo --ctx 131072
```

- OpenAI 兼容 `POST /v1/chat/completions`（`stream`、`tools`、`max_tokens`），只做贪心；用官方 encoding 编码、按 DSML 解析工具调用；另有 `POST /v1/completions`（文本原样作提示）与 Anthropic 兼容 `POST /v1/messages`；默认只监听 127.0.0.1（`--host` 可改），一次跑一个请求
- 会话：请求里带 `conversation_id`（或 `X-Conversation-Id` 头；回复里带回用的 id）。下一次请求重复上一次的消息、加一条助手消息和新消息时只预填新增的一段，上下文里是模型自己生成的 token；不符合就从头算
- 闲置会话存在主机内存里，超出 `--session-budget-gib` 先丢最久没用的；系统提示 + 工具表的前缀快照与专家缓存清单存在 `--state-dir`（默认 `~/.cache/stblarge`），重启后读回
- 其他：`GET /health`、`/v1/models`、`/metrics`、`/v1/stbl/stats`，`POST /tokenize`、`/detokenize`；先开端口再载入，载入完之前都返回 503；`--api-key` 开鉴权；`--headroom`、`--cache-max-gib` 可覆盖模式的缓存大小；SIGTERM 正常退出（先写清单）

常驻进程的热缓存数字（单列，不进上面的主表；主表是每样本一个新进程的冷启动）：agent 模式，原 5 提示词每轮 256 token，同一服务进程接连跑两遍，生成 16.54 / 16.26 tok/s、预填 3.1～3.3 s，每样本一个新进程 16.04 tok/s、预填 4.5 s，另省每次 35～50 s 的载入；全部与已保存的输出逐 token 相同。服务重启后读回专家清单（约 5.7k 个专家 9 s），第一个请求 20.3 tok/s（c-hashtable；冷启动约 20.2）。
