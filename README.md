# STBLarge

单台 DGX Spark（GB10，121 GiB 统一内存，一块 NVMe）原精度运行 DeepSeek-V4.1-Flash-1017：路由专家放 SSD 串流，输出与官方模型逐 token 相同（贪心解码）。

## 实测速度

提交 5e3a183，极速模式（`--mode turbo`），13 个样本各一次冷启动跑到自然长度，**全部与官方输出逐 token 相同**。生成速度不含预填充。

| 类别                                      | 样本数 | 生成 tok/s |
| ----------------------------------------- | ------ | ---------- |
| 代码                                      | 2      | 27.7       |
| 工具调用（BFCL v4）                       | 3      | 21.9       |
| 多轮智能体（τ-bench，22 轮）              | 1      | 20.7       |
| 聊天                                      | 1      | 20.1       |
| 长输入（LongBench v2，1.6～2.2 万 token） | 2      | 19.1       |
| 长输出（LongBench-Write，3～4.6k token）  | 2      | 17.9       |
| 散文                                      | 2      | 17.4       |
| **13 样本平均**                           | 13     | **20.82**  |

- 波动：同一配置重复跑，单个样本一般相差 1～2%，长输入样本约 ±2.5%；只有几十个 token 的短样本，草稿多接受或少接受一个 token 就差一轮，可差到约 8%。
- 100 万 token 上下文：预填充约 110 tok/s（约 2.5 小时），填满后生成约 14.6 tok/s（提交 52089ff）。

## 优化点

所有优化都不改变输出（逐位或逐 token 相同）。多数可用 `STBL_*` 环境变量单独关闭。

- **SSD 串流 + 专家缓存**：io_uring 读盘约 12.3 GB/s，专家按官方布局原样落进缓存槽；按衰减用量淘汰，长输出时切换淘汰策略。缓存槽放在主机 NUMA 内存，io_uring 用 O_DIRECT 把专家直接读进槽，省掉一次落地拷贝（`STBL_DIRECT_SLOT=0` 关）。
- **预测与调度**：下一层路由器提前猜要用的专家并预读，猜错立刻停读；需求读优先，预读按需让路。
- **把等待用起来**：等读盘时先算下一层路由、先算已在缓存的专家；缺失专家的 gate / up 一落地就开算。
- **动态 MTP（草稿头）**：官方 DSpark 草稿头一次猜多个 token，按置信度和在线测得的代价决定验几个；没把握的草稿不算。草稿要用的专家不在缓存时不等读盘，本次按零算、后台补读（`STBL_DS_NOWAIT=0` 关）。
- **输出头先筛后算**：低精度副本（MXFP6，载入时由官方 BF16 头生成，主头与草稿头共用）粗算打分，用误差界证明候选范围，只对候选行精确计算（`STBL_HEAD_MX6=0` 改回 FP8 副本）。
- **GPU 核**：小核融合、分段 CUDA Graph、程序化依赖启动，专家核与 GEMV 贴近内存带宽；mHC 下一子层系数（点积 + Sinkhorn）搭车进后面大 GEMV 的网格，移出关键路径（`STBL_HC_RIDE=0` 关）。
- **长输入与长上下文**：逐层预填充（长输入快 5～6 倍），预填读 Engram 表走 O_DIRECT、不占页缓存，引擎自身的页不会被挤进 swap（`STBL_ENG_DIRECT=0` 关）；索引器批量打分、只给候选块打分。
- **常驻服务**：会话状态在显存与主机内存间换入换出，续写与不切换逐位相同。

## 用法

需要 DGX Spark（CUDA 13，`sm_121`）、Python 3.12、约 500 GB NVMe 空间放官方权重（476 GB）。

```bash
git clone https://github.com/joyzhang14-14/STBLarge.git && cd STBLarge
python3 -m venv .venv && . .venv/bin/activate && pip install -e .   # 安装 stblarge 命令
make -C stbl                                                        # 编译引擎 stbl/libstbl.so
stblarge run deepseek-ai/DeepSeek-V4.1-Flash-1017 -p "用一句话介绍你自己。"
```

- 模型参数可以是 Hugging Face 仓库名（第一次用时自动下载）或本地目录；直接读官方 safetensors，不转换格式。
- 两种模式，输出相同：`--mode turbo`（整机只跑 STBLarge，最快）；`--mode agent`（留 15 GiB 内存给其他服务，`serve` 默认）。专家缓存按空闲内存自动定大小。

## 服务

```bash
stblarge serve deepseek-ai/DeepSeek-V4.1-Flash-1017   # 默认 127.0.0.1:8008，ctx 65536
```

- OpenAI 兼容：`/v1/chat/completions`（`stream`、`tools`）、`/v1/completions`；Anthropic 兼容：`/v1/messages`（`stream`、`tools`、`thinking`）。另有 `/health`、`/v1/models`、`/metrics`、`/tokenize`、`/detokenize`。
- 多轮会话（`conversation_id`）只预填新增部分；系统提示 + 工具表的前缀只算一次；重启后读回专家缓存清单。
- `--host`、`--port`、`--ctx`、`--api-key` 用法同 vLLM / llama-server。只做贪心解码（`temperature`、`top_p` 收下但不起作用），一次处理一个请求。
