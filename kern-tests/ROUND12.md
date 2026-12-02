# Round 12 · GLM kc10 上机验收

本轮基于 `1e89678`。合入比较基准是 **`dc3a144`**。Round 10 测到的是权重已经在槽内的 GEMV（矩阵向量乘）；Round 12 的落槽、吞吐和 GCC 机器码仍待 Spark 验收。布局、每片单写者、侧带容量公式和上轮数据见 [ROUND11.md](ROUND11.md)。本页替代其验收命令。

## 运行顺序与回传物

在工作树根目录，沿用台架已有的 Python、CUDA 13.0、sm_121 和普通引擎账户。把模型、另一种模型、原 CUPTI 两条提示词的路径改为台架实际路径。每次用新的输出目录。

```sh
CKPT="$PWD/GLM-5.3-Flash"
X64="$CKPT.entx64"
OUT="$PWD/round12-results/first"
mkdir -p "$OUT"
bash scripts/cmp_build.sh build dc3a144 "$OUT/base"
bash scripts/cmp_build.sh build "$PWD" "$OUT/candidate"
```

1. 先在台架用原 **fn_cmp** 受保护名单跑 main、Hy4、GLM 三组，对两份生产库逐 host 函数及旧 kernel SASS（GPU 指令）比较。评审所指 `scripts/lossless/merge-tasks/stblarge-merge-fncmp-1124/` 未随本树提供，本树的 `cmp_build.sh` 可构建两份库。全库 .text 长度会因新功能改变。允许新增的生产核为 6 个 `k_kc10_cols` 和 `k_kc11_pack/back`。检查下节列出的旧符号及所有原有核。回传三组报告、编译器版本和下列符号表；这一步不需要推理。
2. 运行 kernel 验收，再运行 engine 验收。前者重建当前目录的 `stbl/libstbl.so`。后者先只建一个真实层，检查权限，再测缺层回退、建全量索引、跑反例与正例。转换期间不要计速。引擎验证默认给索引和槽共 8 GiB，以触发淘汰。若用不同预算，须同时满足 prefill 工作区和实际淘汰条件。

```sh
nm -anC "$OUT/candidate/stbl/libstbl.so" > "$OUT/candidate.nm"
python -B kern-tests/khot/run.py round11 --ckpt "$CKPT" --out "$OUT/kernel"
python -B kern-tests/khot/engine12.py --ckpt "$CKPT" --x64 "$X64" \
    --other-model "$PWD/Hy4-flash" --out "$OUT/engine" --cache-gib 8
```

3. 通过后，按原两份 512-token 样本测墙钟，同时采 CUPTI（CUDA 时间线）。可用原台架工具；本树另提供 `profile12.py`，用已装的 Nsight Systems 在 generation 区间采集，顺序为样本一 0/10、样本二 10/0。下面的 `PROFILE_GIB` 应设为两个样本共同的实际生产缓存预算（GiB）。使用原运行环境的路由、MTP 和图设置，关闭 cache check。正式墙钟判据用相同设置的不带 profiler 重放；采集器开销可从两组带采样用时中独立看出。

```sh
python -B kern-tests/khot/profile12.py --ckpt "$CKPT" --x64 "$X64" \
    --index-dir "$OUT/engine/index" --out "$OUT/profile" --cache-gib "$PROFILE_GIB" \
    --prompts "$PWD/sample1.txt" "$PWD/sample2.txt"
```

回传 `kernel/{summary.md,glm.json,glm.out,trap.log,make.log,khot-build.log,kc11-ptxas.txt,kc11.sass,nvsmi.csv}`、`engine/engine.json`、单层及全量 index 日志、所有正反例日志。保留 NPZ 里的 prompt 和输出 token ID 供定位。profiling 回传每组 JSON、日志、.nsys-rep 或 SQLite，以及无 profiler 的 ms/token。JSON 区分熵解码、P7 fused/pack 和 kc10 pack 的时长总和，给出与 pack/fused 重叠及未重叠的整次 GEMV 均值。reader CPU 时间取同一 generation 区间的 Linux 线程 CPU ticks，按实际发射 landing 的 CUPTI thread ID 关联。需求片 read→landed 直方图在 engine 日志。并发 kernel 时长不能直接相加当作墙钟。

## 加载、权限、路由和内存

- `STBL_P7C_LAYOUT` 接受未设置、`0`、`10`。10 要求 GLM x64、P7 和 GPU decode；`STBL_PF_PIECE` 使用默认 2 MiB（显式写 `2048` KiB）。关于评审的 `GDEC=0` 推断：`stbl/p7c.cu` 的 `stbl_p7c_decide` 在设置 P7 时把 `gd==1` 计入 `g_want`；`gdec_p7_open` 会拒绝这个组合。保留这条检查并加负例。
- 每个 sidecar 用同目录独占新建、0666 经 umask/ACL 过滤，继承 setgid 目录的组。先 fsync 文件，再 replace 和 fsync 目录。普通用户缺读权限会报具体路径与系统错误；尺寸、内容/身份 CRC、base 和组前缀有各自的报错。若任意需要的文件缺失，打印一次路径并回退整模型 P7。部分读入的索引释放；验证完成之前不改槽表或算子。MTP 草稿头与各层引用同一个 ExpertOp，全部索引有效后才在 kFiles 阶段改其中两个函数指针。
- 已有只读 x64 目录可用 `python -B stbl/kc10_index.py --ckpt "$CKPT" --x64 "$X64" --index-dir "$OUT/index"`。加载设 `STBL_P7C_INDEX_DIR="$OUT/index"`。新转换用现有 `stbl/cli.py entx-convert`；显式设 layout 10 时，x64 转换成功后自动调用索引生成器，接受同一目录变量。默认仍写在 x64 文件旁。引擎加载不会触发约 0.3 TB 的后台扫描。
- gate/down 样本上限仍为 **7,575,296 / 7,589,632 B** 每段。若 up 与 gate 同上限，一个槽 **22,740,992 B**，约为 FP8 槽的 **0.90343**。真实容量取全部层、全部专家逐段最大 side。三段索引每专家 20,492 B，288 专家的层约 5.63 MiB；模型总数从文件 payload 计算。自动模式先分配索引再采 `MemAvailable`，避免双扣。指定上限 C 时另限为 `floor((C-index_bytes)/slot_bytes)`；显式传 N 个槽时以 N 个本布局槽的字节数为预算，扣 `ceil(index_bytes/slot_bytes)` 个槽。跨布局 A/B 使用相同**字节上限**；验收逐次断言 `0 ≤ C − (slots×slot + index) < slot`，并检查日志与索引文件账面字节吻合。
- 每个 GPU 熵解码 launch 最多 4 片、8 MiB 中间数据，随后依序提交每片 pack、伴随尺度和该片 event。对原来一次候选队列的 n 片，成功路径有 `ceil(n/4)` 次 entropy launch 和 n 次 pack，n=64 时共 **80 次**，上轮 65 次。第一片仍等其小批 entropy 和自己的 pack。多个 stream 可同时持有小批，L2 是否命中以及多 15 次发射是否划算需实测。GPU→kc10 的 scratch 写读仍为每片 4 MiB，未做融合。维持上轮单片 FP8→kc10 的预测，gate 30–65 µs、down 30–70 µs；旧 P7 单片 45–110 µs，均未实测。
- GPU 提交出错时，已成功记录 event 的前缀继续正常完成。仅在错误路径等该 stream 已提交的工作结束，再将剩余片交回 x64 CPU 队列；上下文无法继续或 CPU 起不来时用 `uring_done(false)` 结束该请求。CPU/raw 片没有 device alias 时走临时 device buffer 加普通 H2D 复制，成功路径仅在这种退路承担分配开销。异步 trap 会报告 landing event 错误；已经失效的 CUDA context 需要重启进程。诊断对拍不符计入 `cc_bad` 并使该片失败。

## 验收如何证明跑到了

`run.py round11` 保留原有四臂分片计时、16 个实际矩阵和 edge 的字节级参考以及 40 个生产 GEMV 核对。新增完成后重试一片、毒化并复用槽、在同一矩阵里混合 GPU x64、已解码 FP8 和无映射 host FP8。侧带负例在新进程给合法形状喂错误组前缀：要求 launch 成功、同步返回指定设备错误、日志有专用标记且子进程以 73 退出。常规测试进程拥有干净 CUDA context。

`engine12.py` 用 `stbl/run.py --spec --conf 0` 的实际 token ID 和 draft/verify 记录；三个提示词各跑两种布局。长提示必须实测 ≥300 tokens，两个布局都要出现 `prefill N positions:`，layout 10 还要有正 expert 数量的 `entered glm_expert_batch_10`。每次要求有核对过的片且零差异，比较全部 prompt/output ID。跨样本检查 MTP 有实际提案和接受、淘汰、CPU/GPU 两条路、多片小批和 overlap 路由。第二条提示词另开预取放弃/延迟并设 HOLD=8。日志和 JSON 记录 raw、取消、每种小批与 pack SM 上限。真实模型没有 as-is 片或未观测到取消时会明确报告覆盖空缺；核级无映射用例单独验收。若不传 `--other-model` 也会报告跳过非 GLM 反例。权限反例要求普通用户；不修改模型目录里的原文件。

cache check 的 `stbl_kc11_back` 仍有全设备同步和默认 stream。正确性脚本显式关 CUDA graph，以免诊断回读干扰 capture；吞吐脚本关 cache check、允许原图配置。cache check 和 graph 同时开尚未验收。GPU 路由代价模型仍从原 entropy selftest 起步；是否因未计 pack 而偏向 GPU，需结合 CUPTI 和路由直方图判断。

## 现有函数和机器码闸

行号指本轮工作树。相对 `dc3a144`，生产上允许改变的 host 函数限于以下 load/open/close 项。相对 Round 11 另列测试入口变化。源码回到原状不能保证 GCC 机器码一致。

| 位置 | 改动和关开关时的行为 |
|---|---|
| `stbl/p7c.cu:264` 的 `stbl_p7c_decide` | load 时解析、校验 layout。旧 P7 启用规则照常执行。|
| `stbl/core/gdec_store.cu:474,580,609–614,1941,2108` | `gdec_xopen` 分配带尾部索引所有权的 owner；`gdec_p7_open` 检查配置、可选加载/回退；`gdec_open` 为旧 P7 保留原调参日志；`gdec_close` 按真实类型销毁。GdecStore、GdecEnt、Uring::Buf、GdecBuf、ExpertOp 均保持原字段布局。新增的 `kc11_index_bytes/gdec_reader_for/gdec_kc11_open` 是 cold helper。|
| `stbl/core/engine_load.cu:139,164–178` 的 `load` | 仅定槽时扣显式预算并输出实际槽数；默认模式走原公式。|
| `stbl/core/io_uring.cu:623` 的 `uring_open` | 创建线程时选择 reader，旧函数地址的选择从这里移至 cold helper。旧 reader 内没有 layout 分发。声明在 `core/gdec_decl.h:12–14`。|
| `stbl/models/glm5_next/load.cu:318–329` 的 `GlmRecipe::load` | 权重阶段建立 P7 算子，文件阶段按已经生效的索引绑定 kc10；普通 P7、缺索引回退、MTP 引用一致。|
| `models/glm5_next/prefill.cu:172–179`、`batch_p7.cuh:2–9` | 旧 `glm_expert_batch_p7` 实例无 trace。只有 `glm_expert_batch_10` 的 cache-check 模式打印一次实际进入标记。原 `glm_expert_gemv_p7` 继续直接调旧 P7 入口，`experts.cu:48` 起是专用 adapter。|
| `stbl/model.cu:235`、`core/p7c_api.h:27` 起 | 引入布局、声明专用 ABI；仅新 reader、kc10 算子或 test 使用。|
| `stbl/gdec.cu:178`、文件末尾 | 普通构建预处理后生产代码与 dc3a144 相同。`launch7:127` 在生产 TU（编译单元）仍只有 `stbl_gdec_launch7:624` 调用。测试 TU `khot/landing.cu` 只编自己的内核与 launcher，链接在 libkhot，普通 `stbl_gdec_launch` 也没有新增 TU 内调用点。|
| `stbl/p7c.cu:406–445,515–548` | 测试入口 `stbl_kc10_p7c` 及生产 kc10 共用 dispatch。旧 `stbl_gemv_fp8b_cols_p7c:293` 的函数体不变。无映射退路复用 pack 核。dc3a144 没有 Round 9 的八个设备实例，已把历史 kc9 及其测试 ABI 移到 `khot/kc9.cu`；所有历史对照臂继续测，Round 9 的 SASS 从 libkhot 提取。|

**原 reader 的调用图。** 从 `gdec_cpu_busy:904` 到 `gdec_open:1885` 前的连续源码与 dc3a144 逐字相同，包括函数原顺序。旧 `gdec_uring_loop:1540` 仍调自己的 `bufs:1508 / take:964 / pump:1156 / done:1213 / cpu_busy:904 / start:1403 / land:1038`；`take` 仍调 `take3:922`，`pump` 仍调 `launch:1106`，`done` 仍调 `cache_check:1466`，后者仍调 `versus_cpu:1196 / p7_back:1086`；`bufs` 仍用原 `worker:1301` 作为线程入口。新 reader 对这些原函数均无调用。它在 `core/gdec_reader.cuh` 和 `core/kc11_reader.cuh` 有自己的 take、计时、寻址、解码线程、spin/wait、start、收尾和队列类型。GCC 9+ 对同形的**新**函数用 `noipa`（含 no_icf、noinline、noclone），旧函数不加属性。检查候选 `kc11_take3/take/versus_cpu/cpu_busy/worker` 有独立符号和地址；单看某个符号消失不能区分内联与 ICF。

**仍需比较三模型。** model.cu 共享的 `uring_done/uring_next/cache_check`、CUDA API 和 STL 模板在新 reader 中仍有使用；GCC 的 TU 大小、全局内联预算、常量池/重定位都可能变。p7c.cu 也增加了真正的新功能。Apple clang 的结果不替代 Spark GCC 的 fn_cmp。旧 host 热函数或旧 SASS 不符即停，先回传差异，不能用 token 一致放行。

**测试与工具文件。** `kc10_index.py:main` 管权限、单层筛选和目录发布；`cli.py:entx_convert` 管显式 10 的转换后建索引。测试侧改动为 `khot.py:cmd_glm`、`round11.py:land`、`run.py:round_kernel`、`khot.cu:kh11_sync_error`，新增 `kc11_trap.py/engine12.py/profile12.py/landing.cu/kc9.cu`。原 `p7host.cpp:kh_x64_piece` 继续生成真实值的 x64 分片。恢复 `check_gdec_copy.py` 对原文件的七项检查；hostcheck stub 追加 CUDA 参数错误枚举。

## 本机核对与采纳线

macOS 通过 engine hostcheck、七项 GDEC copy 检查、Python 语法、生产 gdec.cu 和旧 reader 的基线源码对照。用生产 C++ 索引及 CRC 算术生成两层合成文件，验证单层/全量、原子替换、umask 0027 得到 0640、payload 校验及错误 FP8 被拒。profiling 的 SQL 归类用小型 SQLite fixture 验过。这里没有 nvcc、Spark GPU、台架 fn_cmp 工具和真实 checkpoint，GPU 逐位、真实权限跨账户、负向载入、性能与三模型机器码仍待实测。

任一已有受保护函数/SASS 变化、token 或缓存字节不一致、负例错误放行、预算超限，都不能采纳。两份原样本均应在相同整机内存预算下改善未采样 ms/token；上一轮 −12.0% / −10.1% 是回放预测。若每个 GEMV 保住 0.701 而侧流抵消整机收益，优先用本轮分片和重叠证据判断融合的价值。
