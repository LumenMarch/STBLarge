<!-- README.md is this page in English: change them together. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.png">
    <img src=".github/assets/logo.png" alt="STBLarge" width="440">
  </picture>
</p>

<p align="center"><sub><a href="README.md">English</a>&ensp;·&ensp;<b>简体中文</b></sub></p>

单台 DGX Spark（GB10，121 GiB 统一内存，一块 NVMe）原精度运行 DeepSeek-V4.1-Flash-1017：路由专家放 SSD 串流，输出（贪心解码）与官方实现的差别在官方代码自身换求和顺序的范围内（见[正确性](#正确性)）。

引擎由一份所有模型共用的核心加上每个模型各自的配方（`stbl/models/<model_type>/`）组成。DeepSeek-V4.1-Flash-1017 的配方在 main 上；Hy4-flash 与 GLM-5.3-Flash 的配方在各自的分支上。

## 实测速度

提交 678a1b9，默认的内存用法（不设 `--reserve`：专家缓存用尽能用的内存），每个样本冷启动跑到自然长度，**每一遍都与引擎锚点逐 token 相同**。生成速度取默认配置三遍里的最高值，不含预填充。表中三遍测于 c0a2531；678a1b9 上的三遍跑完后替换此表。678a1b9 相对 c0a2531 加了：驱逐时跳过仍在用的缓存槽；小缓存下逐层预填的专家池不够时先腾槽再分批算，不再报错；预读处置计数；载入与启动检查（核启动失败、缓存槽不够一次前向、输出头不是 BF16 时明确报错）；与其他模型配方共用的核心；草稿头的接受曲线与长块偏移改用速度样本以外的提示重新拟合。默认配置下跳过、小缓存路径与各项检查都不触发，输出逐 token 不变；4 个样本各两遍，新拟合值与前一版的差别在 0.2% 以内，平均 +0.01%。

| 类别 | 样本 | 输入 token | 生成 token | 每次前向出 token | 生成 tok/s |
| --- | --- | --- | --- | --- | --- |
| 代码 | `c-hashtable` | 37 | 910 | 6.3 | 30.0 |
| 代码 | `py-lru` | 31 | 1024 | 4.6 | 25.4 |
| 工具调用（BFCL v4） | `bfcl-simple_python_0` | 365 | 82 | 5.8 | 22.6 |
| 工具调用（BFCL v4） | `bfcl-parallel_0` | 357 | 114 | 5.7 | 21.9 |
| 多轮智能体（τ-bench） | `tau-airline-113` | 5267 | 3549 | 3.4 | 20.9 |
| 工具调用（BFCL v4） | `bfcl-multiple_0` | 685 | 95 | 5.2 | 20.7 |
| 长输入（LongBench v2） | `lbv2-66fcf2f2` | 22435 | 512 | 2.8 | 19.9 |
| 聊天 | `chat` | 28 | 736 | 2.1 | 19.8 |
| 长输入（LongBench v2） | `lbv2-66f39aa7` | 15834 | 512 | 2.5 | 18.5 |
| 长输出（LongBench-Write） | `lbw-en-98` | 15 | 4594 | 1.9 | 17.9 |
| 长输出（LongBench-Write） | `lbw-zh-95` | 40 | 3272 | 1.6 | 17.6 |
| 散文 | `zh-essay` | 24 | 632 | 1.7 | 17.4 |
| 散文 | `en-story` | 29 | 1024 | 1.6 | 17.1 |
| **13 样本平均** |  |  |  |  | **20.76** |

- 三遍各自的 13 样本平均是 20.728 / 20.690 / 20.720（平均 20.71），都测于开机一天以上的稳定平台期。
- 「每次前向出 token」是每次前向平均产出的 token 数：草稿头一次猜几个 token、主模型一次前向验证，猜中几个就出几个。代码、工具调用这类格式固定的输出猜得准，每次出 5～6 个，所以最快（`c-hashtable` 30.0 tok/s）；散文用词自由，每次只出约 1.6 个，最慢。
- 波动：同一配置重复跑，各遍之间单个样本一般相差 1～2%，长输入样本约 ±2.5%；只有几十个 token 的短样本，草稿多接受或少接受一个 token 就差一轮，可差到约 8%。
- 长时间开机：机器连续开很多天后，同一份代码可能慢约 5%（开机 12 天时见过，重启后恢复）。速度只在相近时间的两次运行之间比较；数字偏低时先重启再测。长上下文和设了 `--reserve`（专家缓存更小）本来就更慢，不属于这种情况。
- 预填充：2 万 token 左右约 196 tok/s（`lbv2-66fcf2f2` 2.2 万 token 用 114 s）。
- 100 万 token 上下文：预填充平均约 110 tok/s，共约 2.5 小时（提交 d746fda）；越往后越慢（前 51 万 token 约 141 tok/s，最后 23 万约 81 tok/s），因为稀疏注意力的索引器（挑出要看哪些历史块的打分器）每个位置都要扫一遍已有上下文。填满后生成最高 14.6 tok/s（提交 52089ff）。

## 正确性

- 13 个测速样本与引擎锚点（引擎记下的参照输出）逐 token 相同（贪心解码，全长）。
- 引擎是对着官方模型的纯 PyTorch 参考实现（`ref/`）逐层对拍的。参考实现与官方实现（官方 `model.py` 加官方 TileLang 核）之间的差别，和官方代码只换求和顺序时的差别同一量级。`en-story` 教师强制 128 个位置：锚点 token 的 logit 差中位 0.52（只换求和顺序：0.57），最高分 token 不同的位置 12 / 128（只换求和顺序：13 / 128）。两套核的算术相同，求和顺序带来的微小差别经 FP8 激活量化和路由翻转逐层放大。

## 优化点

所有优化都不改变输出（逐位或逐 token 相同）。多数可用 `STBL_*` 环境变量单独关闭。

- **SSD 串流 + 专家缓存**：io_uring 读专家 11～12 GB/s，专家按官方布局原样落进缓存槽；按衰减用量淘汰，长输出时切换淘汰策略。DeepSeek-V4.1-Flash 的淘汰尾长默认取缓存槽数的一半（`STBL_DS_EVICT_FRAC`，默认 0.5；设 0 回到按权重派生的尾长，长输出 1024 / 4096）。可选（`STBL_DIRECT_SLOT=1`，默认关）：缓存槽放在主机 NUMA 内存，io_uring 用 O_DIRECT 把专家直接读进槽，省掉一次落地拷贝；默认关是因为每次读都要现钉目标内存的页，这部分内核开销随载入时这段内存的映射方式变化，实测解码比读进已注册的中转区更慢、也更不稳定。不用 io_uring 时（`STBL_URING=0`），由一组读盘线程用普通 O_DIRECT 读同样的片。
  - Hy4-flash 配方默认打开它（`STBL_DIRECT_SLOT=0` 关掉）。在 `STBL_F12=1 STBL_F12_RES=1` 下实测：解码 tok/s en-story +0.70%、zh-essay +0.85%、c-hashtable +1.45%，来自专家核与常驻核不再和落地拷贝抢内存带宽。代价：载入多约 8 s；缓存槽少约 36～52 个；页表约 15 → 207 MB，每次运行进程内核态时间多 10～17 s（每次读都要钉页）；内存碎片多时，载入偶尔会把引擎自己的页换出（最近一次对比的计速载入 12 次里 1 次，18 MB，速度无可见差）。DeepSeek、GLM 保持关（GLM 的熵编码存储拒绝与它同开）。
- **预测与调度**：下一层路由器提前猜要用的专家并预读，猜错立刻停读；需求读优先，预读按需让路。
- **把等待用起来**：等读盘时先算下一层路由、先算已在缓存的专家；缺失专家的 gate / up 一落地就开算。
- **动态 MTP（草稿头）**：官方 DSpark 草稿头一次猜多个 token，按置信度和在线测得的代价决定验几个；没把握的草稿不算。草稿要用的专家不在缓存时不等读盘，本次按零算、后台补读（`STBL_DS_NOWAIT=0` 关）。
- **输出头先筛后算**：低精度副本（MXFP6，载入时由官方 BF16 头生成，主头与草稿头共用）粗算打分，用误差界证明候选范围，只对候选行精确计算（`STBL_HEAD_MX6=0` 改回 FP8 副本）。
- **GPU 核**：小核融合、分段 CUDA Graph、程序化依赖启动，专家核与 GEMV 贴近内存带宽；mHC 下一子层系数（点积 + Sinkhorn）搭车进后面大 GEMV 的网格，移出关键路径（`STBL_HC_RIDE=0` 关；开 `STBL_KOLD`（旧版核）时自动关）。
- **长输入与长上下文**：逐层预填充（长输入快 5～6 倍），预填和解码读 Engram 表都走 O_DIRECT、不占页缓存，引擎自身的页不会被挤进 swap（`STBL_ENG_DIRECT=0` 关，`=1` 只预填）；索引器批量打分、只给候选块打分。
  - Hy4-flash 的配方默认让逐层预填里的矩阵乘走批量核（`STBL_PF_XBATCH`）：路由专家（F12）、打包的常驻矩阵（共享专家、routed_expert_down / up_proj、第 0 层稠密的 gate / up）与注意力的 linear_gate、q_a_proj、kv_a_proj_with_mqa、q_b_proj、o_proj，每个矩阵的权重读一遍算最多 64 个位置（原来每 8 个位置读一遍）；每个输出与解码核逐位相同（全词表 logits 也逐位相同）。开关：`STBL_PF_XBATCH` 1 = 批量核（配方默认），0 = 解码核每 8 个位置一发，2 = 核对（用解码核的输出，再拿批量核的输出逐位比）；`STBL_PF_XBATCH_MASK` 选范围，第 1 位专家、第 2 位打包的常驻矩阵、第 4 位注意力（配方默认 7）。显式设的值照用；配方设了默认值时载入打一行。少于 16 个位置的专家项、不超过 8 个位置的常驻与注意力乘留在解码核（这时解码核也只读一遍权重）。实测（开发期，`lbv2-66f39aa7`，17,411 个位置，预填秒数，各两遍）：专家 + 常驻矩阵 230.3 / 231.9 → 164.8 / 167.5 s，再加注意力 164.6 / 166.0 → 116.5 / 116.7 s，合起来约 231 → 117 s；`tau-airline-113`（前 3 轮）63.6 → 58.3 → 46.4 s、`bfcl-multiple_0` 18.3 → 17.8 → 16.2 s（各一遍）；解码 tok/s 不变。DeepSeek 与 GLM 各走自己的路径。跨步预填新核 `STBL_PF_STRIDED` 在构建里、Hy4-flash 上默认关（这里它只接路由器与第 0 层的 down_proj，约占 231 s 里的 1.4 s）。
- **常驻服务**：会话状态在显存与主机内存间换入换出，续写与不切换逐位相同。

## 用法

需要 DGX Spark（CUDA 13，`sm_121`）、Python 3.12、约 520 GB NVMe 空间放官方权重（475 GiB，510 GB）。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e .   # 安装 stblarge 命令
make -C stbl                                                        # 编译引擎 stbl/libstbl.so
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 -p "用一句话介绍你自己。"
```

- 模型参数可以是 Hugging Face 仓库名（第一次用时自动下载）或本地目录；直接读官方 safetensors，不转换格式。
- `pip install -e .` 只装运行需要的包（tokenizers、numpy、huggingface_hub，不装 PyTorch）。引擎自己读 `config.json`，Engram 哈希布局从 `stbl/meta/` 读，由官方分词器预先算好（换别的检查点：`python stbl/ckpt_meta.py DIR --write`）。测试、测速和官方参考实现要装开发依赖：`pip install -e ".[dev]"`（含 PyTorch 等）。
- 给其他程序留内存，输出相同：`--reserve GIB` 在引擎自己的留白（4 GiB 加上下文每个位置 4 KiB）之外再空出这么多 GiB。默认 0，整机只跑 STBLarge，最快；`serve` 默认一共空出 15 GiB（它默认的上下文 65536 下即 `--reserve 10.75`）。旧写法 `--mode turbo`（= `--reserve 0`）与 `--mode agent`（= 11 GiB 减去上下文每个位置 4 KiB）照样能用。专家缓存按空闲内存自动定大小。
- 每台机器第一次载入时实测一次 SSD 读盘速度、读盘起步延迟和 GPU 读带宽（约 0.8 秒），存进状态目录（`~/.cache/stblarge`，或 `--state-dir`）的 `calib.json`，以后载入直接读这个文件。盘速用 2 MiB 的 O_DIRECT 读、在专家里随机取位置、按 io_uring 的深度测，每遍 1 GiB、测 5～10 遍；测量期间盘上有别的读写、或各遍相差太大时，这个值只用于本次载入，下次载入重测。预读深度等开关按这些数和模型的形状推出（`STBL_CALIB=redo` 重测；`STBL_DISK_GBPS` 固定盘速，单位是这个自测法下的 GB/s：参考机 10.72）。

### 无损专家存储（可选）

两个模型可以从盘上一份更小的副本读路由专家，解码后与官方字节逐位相同（输出逐 token 相同，全词表 logits 逐位相同）。每份检查点转换一次，之后用开关启用；不设开关时照旧读官方权重，设了而副本与检查点对不上时载入报错退出。

| 模型 | 存储 | 生成 | 启用 | 占盘 |
|---|---|---|---|---|
| Hy4-flash（BF16 专家） | 12 位打包，专家核内解码；缓存里存打包形式（约多放 32% 的专家） | `make -C stbl f12conv && stblarge f12-convert tencent/Hy4-flash` | `STBL_F12=1` | 约专家字节的 0.76 倍（225 GB） |
| GLM-5.3-Flash（FP8 专家） | 指数熵编码，片落地时由 CPU 线程解码 | `make -C stbl entconv && stblarge ent-convert zai-org/GLM-5.3-Flash` | `STBL_ENT=1` | 约专家字节的 0.83 倍（约 259 GB，稀疏文件） |

- 副本放在检查点旁（`<检查点>.f12`、`<检查点>.ent`；别处用 `--out` 与 `STBL_F12=<目录>` / `STBL_ENT=<目录>`），另外保留 100 GB 空闲（`--min-free-gb`）。转换器每层写完都回读、与官方字节逐字节比对后才保留，中断后可续跑，最后才写清单（记着检查点的身份）；载入时核对清单，并随机抽几个专家解码后与官方比对。一次载入只用一种。
- 拷贝 `.ent` 目录请用 `cp` 或 `rsync -S`（它是稀疏文件）。

#### Hy4-flash：专家 12 位打包（`STBL_F12`）

- **显式开启：** `STBL_F12=1`（或 `STBL_F12=<目录>`），默认永远不开。
- **做了什么：** BF16 专家权重存成 12 位码加一份转义表（152.7 MB，放在设备上）；专家核边读边解码，缓存里存打包形式，约多放 32% 的专家。输出逐 token 相同，全词表 logits 逐位相同。
- **实测（开发期，两样本，同一构建，自然长度）：** en-story ×1.42、c-hashtable ×1.81（解码 tok/s）；每 token 读的冷字节降到约 0.48 倍。
- **专家核（`STBL_F12_NCOL`，默认 2）：** 打包专家的乘积走 `kc5_f12`：每种列数一个核（列数是模板常量），激活先放进共享内存；列数不一的一次启动走它的 NC 0 实例，各矩阵按自己的列数算。输出与原核 `k_gemv_f12_cols` 逐位相同（全词表 logits 也逐位相同）。开着时，第一次发专家核时打一行 `stbl: STBL_F12_NCOL: on, 2 (...)`。`STBL_F12_NCOL=0` 回到 `k_gemv_f12_cols`；`=1` 用 `k_gemv_f12_n<NC>`（以一次启动的最大列数为模板常量）。
  - **实测（开发期，五样本，截 512 或自然长度，对 `k_gemv_f12_cols`，同一配置）：** 解码 tok/s en-story +1.36%、c-hashtable +1.26%、zh-essay +1.59%、lbw-en-98 +1.31%、bfcl-simple_python_0 +0.65%；没有变慢的样本。
- 载入时派生的预读个数与 `SPEC_CAP` 按官方专家字节算，不随存储变（DGX Spark 上是 7 / 44，与不开时相同）。
- **局限：** 只在 Hy4-flash 的 BF16 专家上验证过。

#### Hy4-flash：常驻矩阵打包（`STBL_F12_RES`）

- **生成副本**（每个检查点一次，只用 CPU，约 5 分钟）：`make -C stbl f12resconv`，然后 `stbl/f12resconv --model-type hy_v4_flash <检查点> <检查点>.f12res 'model.layers.{L}.self_attn.linear_gate.weight' 'model.layers.{L}.self_attn.q_b_proj.weight' 'model.layers.{L}.self_attn.o_proj.weight' 'model.layers.{L}.mlp.shared_experts.gate_proj.weight' 'model.layers.{L}.mlp.shared_experts.up_proj.weight' 'model.layers.{L}.mlp.shared_experts.down_proj.weight' 'model.layers.{L}.mlp.routed_expert_down_proj.weight' 'model.layers.{L}.mlp.routed_expert_up_proj.weight' 'model.layers.{L}.mlp.gate_proj.weight' 'model.layers.{L}.mlp.up_proj.weight' 'model.layers.{L}.engram_layer.key_projs.0.weight' 'model.layers.{L}.engram_layer.key_projs.1.weight' 'model.layers.{L}.engram_layer.key_projs.2.weight' 'model.layers.{L}.engram_layer.key_projs.3.weight' 'model.layers.{L}.engram_layer.value_proj.weight' 'model.dfly_layers.{L}.self_attn.q_b_proj.weight' 'model.dfly_layers.{L}.self_attn.linear_gate.weight' 'model.dfly_layers.{L}.self_attn.o_proj.weight' 'model.dfly_layers.{L}.mlp.gate_proj.weight' 'model.dfly_layers.{L}.mlp.up_proj.weight' 'model.dfly_layers.{L}.mlp.down_proj.weight' 'model.dfly_layers.mtp_fusion.eh_proj.weight' 'model.dfly_layers.hidden_correction.gate_proj.weight' 'model.dfly_layers.hidden_correction.up_proj.weight' 'model.dfly_layers.hidden_correction.down_proj.weight'`。每块先从盘回读、解码后与官方字节比对再保留；清单（检查点身份、每个矩阵的位置、形状与 CRC32C）最后写。
- **默认开：** `<检查点>.f12res`（带 res.manifest）在就用；`STBL_F12_RES=0` 关，`STBL_F12_RES=<目录>` 用别的目录。开不开 `STBL_F12` 都可以，拒绝与 `STBL_HY_SCOUT_Q4` 同开。
- **做了什么：** 每层的 linear_gate、q_b_proj、o_proj 以按宽行 GEMV 读法排布的 12 位形式常驻（约为 BF16 字节的 0.75 倍）；GEMV 核边读边解码，结果与 BF16 矩阵逐位相同。载入时核每块的 CRC32C 与行记录，并随机解码几个矩阵与官方字节比对（`STBL_F12_RES_SAMPLE`，默认 4）。
- **实测（开发期，三样本，开 `STBL_F12=1`，打包全部 126 个矩阵）：** 解码 tok/s en-story +8.02%、zh-essay +8.36%、c-hashtable +5.92%；常驻 14.9 → 12.9 GB；载入 56.7 → 45.0 s；专家缓存槽多约 220 个。
- **打包哪些：** 上面的模式除每层的 linear_gate / q_b_proj / o_proj 外，还打包共享专家的 gate / up / down、routed_expert_down_proj / up_proj、Engram 的 key_projs 与 value_proj、第 0 层稠密的 gate_proj / up_proj，以及 DFly 草稿头的 q_b_proj / linear_gate / o_proj、MLP、mtp_fusion.eh_proj 与 hidden_correction（共 387 个）。不带 `{L}` 的模式就是那一个张量。
  - 清单写明哪些矩阵打包了：载入把这些按 wv12 形式读进来，其余照旧 BF16，所以少给一个模式，那一类就留 BF16。只用注意力三个模式做出的目录（126 个矩阵）载入与运行和以前完全一样。
  - 草稿头的矩阵由它自己的载入（`STBL_DSPARK`）取走并在那里核对；不开草稿头就不载。q_a_proj / kv_a_proj_with_mqa（主模型与草稿头）、kv_b_proj、路由、输出头与第 0 层的 down_proj 仍是 BF16。
  - 乘积与 BF16 逐位相同（同一个 wv12 核）。两个 BF16 矩阵合并一发（STBL_GEMV_MERGE）的，打包后每个矩阵各一发；逐层预填里打包矩阵的乘积每 8 列一段算，开批量核（`STBL_PF_XBATCH`，见上）时最多 64 列一发。

#### GLM-5.3-Flash：专家熵编码（`STBL_ENT`）

- **生成副本**（每份检查点一次，只用 CPU）：`make -C stbl entconv && stblarge ent-convert zai-org/GLM-5.3-Flash`。
  - 在检查点旁写 `<检查点>.ent`：312 GB 的专家字节在盘上占 257 GB（0.825，稀疏文件）。
  - 开始前要有至少 0.86 × 专家字节 + 100 GB 空闲（`--min-free-gb`）；每层写之前再查一次：至少还放得下一层原样大小 + 这份余量。
  - DGX Spark 上约 4 分钟（16 线程；`--threads`，默认用全部 CPU）。
  - 每层写完都回读、解码后与官方字节逐字节比对才保留；中断后可续跑；最后才写清单（检查点的身份、索引与码表的 CRC32C）。
- **显式开启：** `STBL_ENT=1`（或 `STBL_ENT=<目录>`），默认永远不开。
  - 载入时核对清单与检查点，并随机解码 4 个专家与官方比对（`STBL_ENT_SAMPLE`），对不上就报错退出。
  - 需要 io_uring 读盘（默认）；拒绝 `STBL_URING=0`、`STBL_NURSERY`、`STBL_DIRECT_SLOT`、`STBL_PF_DEFER`。
- **做了什么：** 盘上读编码后的片，CPU 线程在每个 2 MiB 片落地时解码，缓存和 GPU 看到的是官方 FP8 字节；输出逐 token 相同，全词表 logits 逐位相同。
- **实测（开发期，两样本，同一构建，自然长度）：** en-story ×1.084、c-hashtable ×1.162（解码 tok/s）。
  - 收益来自只读 0.825 倍字节，扣掉需要的片等解码的时间（实读是不开时的 0.94～0.96）。
  - 另有每个前向确认的 token 变多：验证长度的在线拟合看到每个位置更便宜了。
- **解码线程在载入时定。**
  - 核：进程允许的核里 `cpu_capacity` 最低的一类，快核留给引擎自己的线程（至少留 3 个核）。
  - 个数：按标定盘速、利用率 70% 算够用的数，每核吞吐由载入时在这些核上用真实解码函数解 8 片实测（载入时间 41～51 ms，偶发约 100 ms；属于载入，不在生成计时内）。
  - DGX Spark 上是 A725 小核上的 9 个线程。
  - 测量时可用 `STBL_ENT_THREADS` / `STBL_ENT_CPUS` 覆盖；`STBL_ENT_STATS=1` 在结束时打印每片的各段时间。
- **局限：** 只在 GLM-5.3-Flash 的 FP8 专家上验证过；最低一类核跟不上盘速时，线程数封顶在这一类的核数（不借用更快的核）。

#### GLM-5.3-Flash：常驻注意力矩阵打包（`STBL_F12_RES`）

- **生成副本**（每个检查点一次，只用 CPU，不到 1 分钟）：`make -C stbl f12resconv`，然后 `stbl/f12resconv --model-type glm5_next --not-bf16 pass <检查点> <检查点>.f12res 'model.language_model.layers.{L}.self_attn.q_proj.weight' 'model.language_model.layers.{L}.self_attn.k_proj.weight' 'model.language_model.layers.{L}.self_attn.v_proj.weight' 'model.language_model.layers.{L}.self_attn.o_proj.weight'`。
  - `--not-bf16 pass`：匹配到但不是 2 维 BF16 的张量跳过并计数——MLA 层与草稿头的 `o_proj` 是 FP8，和 KDA 层 BF16 的同名（跳过 12 个）。不加时遇到第一个就停，同原行为。
  - 写 136 个矩阵：9.13 GB → 6.89 GB（0.755）。核对与清单同 Hy4-flash。
- **显式开启：** `STBL_F12_RES=1`（或 `STBL_F12_RES=<目录>`），与 Hy4-flash 同一个开关、同一套目录规则；默认永远不开；开不开 `STBL_ENT` 都可以。
- **做了什么：** KDA 注意力的 q / k / v / o 投影以 12 位宽行形式常驻，走与 Hy4-flash 相同的 GEMV 核，结果与 BF16 矩阵逐位相同。分层预填每遍把每层的四个矩阵解回 BF16 一次，放在预填期间从专家缓存借的 268 MB 里，再走与官方矩阵相同的预填 GEMM。
- **实测（开发期，三样本，512 token，对比同样开 `STBL_ENT=1 STBL_EVICT_TAIL=3072 STBL_EVICT_LONG=1024,3072,256` 而不开打包）：** 解码 tok/s en-story +5.26%、zh-essay +5.06%、c-hashtable +4.39%；专家缓存槽多约 100 个（常驻 9.13 → 6.89 GB），打包后的注意力核每 token 读得更少。
- **GLM-5.3-Flash 推荐配置：** `STBL_ENT=1 STBL_F12_RES=1 STBL_EVICT_TAIL=3072 STBL_EVICT_LONG=1024,3072,256`。两种存储都是显式开关。淘汰尾长 3072 是本机槽数下的实测值（约 0.73 × 槽数；按权重派生的默认是 768）；按槽数比例定尾长目前只是 DeepSeek-V4.1-Flash 的默认（0.5）；GLM-5.3-Flash 与 Hy4-flash 上共用的比例实测没有更好，GLM 仍用这个值。

## 服务

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017   # 默认 127.0.0.1:8008，ctx 65536
```

- OpenAI 兼容：`/v1/chat/completions`（`stream`、`tools`）、`/v1/completions`；Anthropic 兼容：`/v1/messages`（`stream`、`tools`、`thinking`）。另有 `/health`、`/v1/models`、`/metrics`、`/tokenize`、`/detokenize`。
- 多轮会话（`conversation_id`）只预填新增部分；系统提示 + 工具表的前缀只算一次；重启后读回专家缓存清单。
- `--host`、`--port`、`--ctx`、`--api-key` 用法同 vLLM / llama-server。只做贪心解码（`temperature`、`top_p` 收下但不起作用），一次处理一个请求。
