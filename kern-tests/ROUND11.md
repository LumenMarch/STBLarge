# Round 11 · GLM 的 kc10 落槽

`2c835ba` 已有 GPU 分片转码、转换期索引、生产 GEMV（矩阵向量乘）和 khot 驱动。当时缺少交接文档，旧 reader 还含有布局判断。续作把 reader 的选择移到线程创建处。**Round 10 的 GEMV 数字是实测，本文 Round 11 的落槽时间是预测。Spark 尚未验收本轮。**

## 在 Spark 上运行

在本 worktree 根目录用 Round 10 的 Python、CUDA 13.0 和 sm_121。下面假设本地 checkpoint 和已转换的 x64 目录用这些名字；也可以将两个变量设为台架的实际目录。输出目录必须是新目录。

```sh
CKPT="$PWD/GLM-5.3-Flash"
X64="$CKPT.entx64"
OUT="$PWD/round11-results/first"
python -B kern-tests/khot/run.py round11 --ckpt "$CKPT" --out "$OUT"
```

这一步自己执行 `make -C stbl libstbl.so`，微基准无需整模型索引。然后在已有 x64 转换的末尾运行一次下面的 CPU 扫描。它逐片校验现有 `index.bin` 中官方字节的 CRC32C（校验和），每层用同目录临时文件原子发布一个 `L*.ent.kc10`。原 x64 文件及 `entx.manifest` 可以继续供两个布局共用。

```sh
python -B stbl/kc10_index.py --ckpt "$CKPT" --x64 "$X64" --lib "$PWD/stbl/libstbl.so" > "$OUT/index.log"
for layout in 0 10; do
    STBL_ENT="$X64" STBL_GDEC=1 STBL_GDEC_P7=1 STBL_P7C_LAYOUT="$layout" STBL_CACHE_CHECK=1 \
        python -B stbl/cli.py run "$CKPT" --lib "$PWD/stbl/libstbl.so" \
        --state-dir "$OUT/state-$layout" -p "Introduce yourself in one sentence." -n 32 \
        > "$OUT/engine-$layout.out" 2> "$OUT/engine-$layout.log" || exit 1
done
```

`STBL_P7C_LAYOUT` 未设或为 `0` 时走原布局。`10` 要求 GLM、x64、GPU decode 和 P7 均启用，沿用原 P7 对 nursery、direct slot 和 reader 的限制。确认日志有 `STBL_P7C_LAYOUT=10 slot ...`、各段实际最大 side 字节数、cache check 零差异。用相同的确定性输入比对 token ID，覆盖 layer-wise prefill、正常 decode 和 MTP（草稿预测）路径。随后关闭 cache check，用原 CUPTI（CUDA 时间线分析接口）两份 512-token 样本、相同 cache 内存预算和路由参数交错跑 0/10。调试回读会同步设备，不能用于吞吐比较。

请回传整个 `$OUT` 的日志和数据，重点是 `summary.md`、`glm.json`、`glm.out`、`make.log`、`kc11-ptxas.txt`、`kc11.sass`、`nvsmi.csv`、两份 engine 日志及 token 比对。另请回传相对 **42b3d47** 的原有函数机器码比较，以及每样本 ms/token、主流 expert 时间、side stream 时间、每类 landing 分片数和实际 slots。若构建或检查中断，保留出错步骤已生成的日志。

## 同一字节格式，分片独立写入

一个 gate 或 down 有 8 MiB 官方 FP8 码和 2,048 B 原始 FP32 尺度。读盘分片为 2 MiB，gate 每片 512 行，down 每片 1,024 行，都是完整的八行组。以 `pc.off % expert_stride - segment_disk_start` 定位矩阵内第一字节，按文件、段和专家选索引。每次写的都是 Round 10 标准矩阵，字节规范见 [ROUND10.md](ROUND10.md)。

转换期为每一行按 `p10_encode` 的平手规则选八指数窗口，再为每 **8 个 tile（8 × 1,024 个值）** 记录修正流的绝对前缀。每个层文件的索引头是 8 B ASCII `KC10IDX1`，随后三个 little-endian uint32，依次是完整 x64 manifest、层文件 basename、索引 payload 的 CRC32C。payload 以 segment 为外层，expert 为内层。每矩阵先存 `rows` 个 uint8 base，再存 `tiles/8+1` 个 uint32 前缀，最后一个就是 side 实占。加载检查长度、三个校验值、每行 base ∈ {0,8,…,64}、首前缀为零、相邻增量在 0…1,024 B。索引跟随本次模型分配；GPU landing 只读索引，GEMV 只读 slot。

一个 CUDA block（线程块）处理一组八个 tile，每个 warp（32 线程）负责一个 tile。每 lane 取八个原生 32-bit 字，生成七个 carrier 和 bit-6 修正掩码；两个 ballot 得到目录模式，popcount 得到 0/1/2/4 B 的记录长度。八个 warp 在 shared memory 交换长度，组首前缀加组内偏移得到每个 tile 的最终位置。写 side 之前比对组尾及容量，错误触发设备 trap。短记录按字节写，避免两个分片在非对齐边界相互覆盖。各行 base、对齐填充和末尾八个零字节都有唯一写者。片零通过原伴随复制写尺度；任一分片可以最先或最后到达。重试同片写出相同字节，reader 的 event 仍控制缓冲复用与数据就绪。

三条实际 landing 路径如下。

- CPU 已解码的 coded 片从原 mapped pinned buffer（GPU 可寻址的页锁定缓冲）pack。SSD 原样 FP8 片直接从 stage 的相应偏移 pack。
- GPU 路由的 coded 片先用现有批量 x64 解码，把 FP8 写到该 reader buffer 独占的现有 decode scratch；然后在同一条低优先级 stream 逐片 pack，接着复制尺度并记录原完成 event。最多 64 片共享一次熵解码 launch，当前每片有一次 pack launch。提交 GPU 解码前检查该片 scratch 映射；pack 遵守 reader 的 idle/overlap block 上限。
- decode、prefill 和 MTP 都由 load 阶段选定的 ExpertOp 到达同一个压缩 kc10 GEMV。参数、原 FP8 字节、累加顺序、round_out 和 PDL（程序化依赖启动）沿用 Round 10 已测 kernel。cache check 回读时按该片解包，对照 checkpoint；GPU 路由还沿用 CPU x64 复解比较。

## 容量与代价

令 `T = rows*K/1024`，`S = 4*(rows/128)*(K/128)`。每段在所有已载入层及专家中取该段末前缀的最大值 M，段容量为 **align256(align128(S+rows) + 908*T + M + 8)**。908 包括 896 B carrier 和 12 B 目录。整专家 slot 为各段容量之和向上对齐 4 KiB。每片或每 tile 预留的侧带空洞为 **0 B**。过时的索引、异常前缀或容量不符会报错；更换模型需重建索引。槽内只有一种解码格式，不能把超限专家静默写成 raw FP8 或旧 P7。

| Round 10 样本 | 每矩阵最大 side | 256 B 对齐段容量 | 相对 FP8 段 8,390,656 B | 每矩阵落槽索引 |
|---|---:|---:|---:|---:|
| gate，2048×4096 | 132,656 B | 7,575,296 B | 0.90283 | 6,148 B |
| down，4096×2048 | 145,064 B | 7,589,632 B | 0.90453 | 8,196 B |

若 up 上限等于样本 gate，则 gate+up+down 槽为 **22,740,992 / 25,171,968 B = 0.90343**。up 和全模型最大值尚未测得。转换索引按全部 expert 常驻，每组三个矩阵 20,492 B，即 288 个专家的层约 5.63 MiB；这笔内存计入整机预算。每个 cache slot 不再重复这笔索引，已有 reader scratch 也不需扩容。

## 分片计时与侧流预算

`glm.json → groups → gate/down → kc11 → pieces` 给出每片四臂原始五次 µs、中位数、同片 x64 路径时间差、x64 长度、两种 pack 的逻辑读写字节以及新路径 scratch 写入和读回的字节数。两臂共用 mapped FP8 输入，计时前普通读 96 MiB 冲 L2；首遍预热，随后交替发射顺序。旧 pack 是实际 `gdec_k7<256,1>`。x64 两臂用同一份真实官方值重新熵编的 x64 分片及解码表，两个熵核都用 512 线程，单片各发 4 个 block；随后 kc11 pack 上限 8 个 block。微基准单片、无并行 GEMV；实际 engine 的批量、动态上限、表和竞争情况由 CUPTI 补测。

| 每 2 MiB 片，尺度复制另计 | 读 | 写 |
|---|---|---|
| FP8 → kc10 | 2,097,152 B + 此片行数 R + 1,028 B 前缀 | 2,048 × 908 + R + 此片 side 实占 + 最后一片 8 B，约 1.89 MB |
| FP8 → P7 | 2,097,152 B + R + 384 B 被用到的 x64 header 字段 | 1,835,008 B + 5R + escape 字节 + 最后一片 4 B，约 1.89–1.90 MB |
| x64 → kc10 对比 x64 → P7 fused | 新路径在压缩输入与最终槽之间多写、再读 **2,097,152 B** FP8 | 合计 **额外 4 MiB/片** 的逻辑流量，具体 DRAM 字节受 L2 影响 |

估算取 ~200–230 GB/s，全带宽下约 4 MB pack 流量需 17–20 µs，加上 gather、侧带写、同步及发射，我预测 **kc10 gate 30–65 µs/片，down 30–70 µs/片**。旧 P7 只有八个 256-thread block 处理一整片，估计 **45–110 µs/片**，这个区间缺单片实测支撑。你们测出的混合侧流 12–13 GB/s 折合 **161–175 µs/片**，包含路由、并发和批量条件，不能直接拿来当旧 pack 单核时间。在相同熵解码资源下，两段式相对旧 fused 的时间差应直接读 `x64_kc11 - x64_p7`；加写读的理想带宽成本约 18–21 µs/片，缓存命中和省掉旧 P7 编码都会改变净差。

GEMV 用原字节格式及同一设备实例。H 条件下预测 c1/c2/c4/c8，n8 gate 约 270 µs，down 约 265–266 µs，n1 约 37–39 µs。若生产入口 n8 连续偏离同轮 kc10 超过 5%，排查 layout、stride 或调用路由。

**融合可行。** x64 warp 每步解出的 32 个 FP8 字节在同一行，kc10 warp 的 32 个 lane 跨八行，修正前缀还需要同组八个 tile 的长度。可以给一个 CTA 负责完整、对齐的 x64 子块或半子块，用 shared memory 暂存行序 FP8，转置给 kc10 写者，在同 CTA 内组前缀和写槽。这样能省掉全局 scratch 的写读和第二次 launch。需要重新测 Huffman（熵编码）解码 warp 数、shared memory 占用、occupancy（驻留线程块数）和与主流共跑的延迟。当前交付采用可核对的两段式。

从用户提供的两组时间线，单靠 GEMV 可少 `53.6×0.299 = 16.0` 和 `50.0×0.299 = 15.0` ms/token；实际墙钟预算按回放约 **16.5 / 15.5 ms/token**。43–234 个本轮新落专家若整套三矩阵均落，对应 516–2,808 片/forward；部分命中、预取及跨 forward 需要按实际事件计数。336–1,088 个 distinct experts **不能全算作落槽**。用各路由片数乘配对时间差，再按已确认 token 数折算；重叠部分不能直接加到墙钟。GPU 已有 97% 忙，必须同时看侧流延长和主流被争带宽的延长。

**采纳线。** 任一错字节、哨兵覆盖、错误 token 或旧热函数机器码不符，停止启用。两份样本都要求固定内存预算下 ms/token 下降。若 GEMV 保住收益但侧流吃光上述预算，保留 kc10 槽格式，把下一轮放在 fused landing；不据单核结果改默认。

## 修改清单与关开关审计

行号指此工作树，相对基线 `42b3d47`。以下列出 production 侧涉及的所有既有函数。源码相同可排除显式分支；新增调用者仍可能改变编译器内联、寄存器分配或链接地址，机器码结论以同工具链逐函数比较为准。

| 文件和行 | 函数或改动 | 关开关时的路径 |
|---|---|---|
| `stbl/p7c.cu:264–265` | `stbl_p7c_decide` 在 load 读取环境，187、280 是新状态及 accessor | 原四个 GDEC 开关照常解析，GEMV 内无环境读取 |
| `stbl/models/glm5_next/load.cu:310–312,323` | `GlmRecipe::load` 仅在构造 P7 ExpertOp 时选择两个函数指针 | 原 gemv/batch 指针 |
| `stbl/core/gdec_store.cu:468,558–559,587,1299,1466` | 依次是 `gdec_xopen`、`gdec_p7_open`（两处）、`gdec_open`、`gdec_close` | x64 store 的 load/close 持有一个额外的空所有权指针；走旧 P7 扫描、容量和调参日志。原 GdecStore、GdecEnt 和所有分片、reader buffer、ExpertOp 结构保持原定义 |
| `stbl/core/io_uring.cu:623` | `uring_open` 创建线程前选 reader；`gdec_decl.h` 第 12–13 行追加声明 | 普通 x64 指向原 `gdec_uring_loop`，每片没有函数指针分发 |
| `stbl/core/gdec_reader.cuh:5,45,106,124,155,196,236,278` | **优先比对的旧热路径**：`gdec_take3/take/versus_cpu/bufs/pump/done/cache_check/uring_loop` 八个原定义移入共用 include（均以 `gdec_` 起头） | 第一次包含得到原函数及原调用。第二次在 `kc11_reader.cuh` 中静态绑定专用 landing，另用独立 callable 和 staged 队列类型，避免抢占旧 reader 的模板内联。也请比对其 callees，特别是 `gdec_land/launch/start/take/bufs/p7_back` |
| `stbl/models/glm5_next/prefill.cu:172–177`、`batch_p7.cuh:2` | 原 `glm_expert_batch_p7` 定义共用，第二份静态绑定 `glm_expert_gemv_10` | 普通 prefill 直接调用原 `glm_expert_gemv_p7` |
| `stbl/p7c.cu:579–609` | Round 10 的**测试**入口 `stbl_kc10_p7c` 与新生产入口共用参数组装及 launch | 旧生产 `stbl_gemv_fp8b_cols_p7c`、原 P7 和 kc10 设备 GEMV 函数体沿用基线 |
| `stbl/model.cu:235`、`stbl/core/p7c_api.h:27`、`stbl/models/glm5_next/experts.cu:48` | layout 头、追加 API、GLM 新 GEMV adapter | 新入口由 opt-in ExpertOp 到达 |
| `stbl/core/kc11_meta.h`、`stbl/kc10_index.py`、`stbl/core/gdec_store.cu:480`、`stbl/core/kc11_reader.cuh`、`stbl/p7c.cu:610 起` | 新转换工具、索引加载、GPU pack、cache check 与生产入口 | 新布局专用 |
| `stbl/gdec.cu:637 起` | 两个测试导出复用现有 entropy/pack 核 | 无 engine 调用 |

测试侧 `kern-tests/khot/khot.py:313–314,390–392,444–446` 的 `cmd_glm` 追加 landing 和生产入口，`main:502` 增加参数。`run.py:45,392–393,400,443,458–479,487–488` 增加 statistics import、`round_kernel` 的 ptxas 实例识别和报告、模块入口分派。追加 `round11.py:land`、`khot.cu:132` 起的映射与 stream 辅助函数、`p7host.cpp:164` 的真实 x64 编码辅助函数。`scripts/gdec/check_gdec_copy.py:12` 也读取移出的 reader 定义，保留七项源比较规则。

台架逐函数比较请用同版本 nvcc/GCC 及相同 flags 构建两棵树。新入口会增加库大小，关注已有 host 热符号的调用目标和指令，以及已有 kernel 的 SASS（GPU 机器指令）。优先看上表的旧 reader、batch 与 GEMV，并覆盖其内联到的调用者。

```sh
bash scripts/cmp_build.sh build 42b3d47 "$OUT/base"
bash scripts/cmp_build.sh build "$PWD" "$OUT/candidate"
```

## 本地验收边界

macOS ARM64 clang -O2 对基线和候选编译了同一份 model.cu 测试入口（CUDA API 为外部声明，保留调用）。归一化局部标签后，旧 `gdec_uring_loop` 的 4,059 条、`glm_expert_batch_p7` 的 1,276 条及 `glm_expert_gemv_p7` 的 36 条指令逐条相同。`gdec_land/start/worker/launch` 四个符号也匹配。这项主机检查覆盖不到 Spark 的 GCC、nvcc 或 SASS。

macOS 已做完整 engine hostcheck（用仓库 CUDA stub 的主机语法检查）和七项 GDEC 源比较。此前用真实 pack 算术模拟 warp/CTA，在合成 gate、down 和 128×1152 edge 上匹配 `p10_encode`，检查越界哨兵，并测试过索引 CRC 和非法 base/前缀拒绝。台架脚本对 16 个真实矩阵和 edge 使用独立毒化槽，双 stream 乱序写入，核对有效字节、尾部、回读和 40 个生产 GEMV case，再输出计时。待 Spark 确认 nvcc、真实字节和 token、并发、旧代码机器码以及墙钟收益。
