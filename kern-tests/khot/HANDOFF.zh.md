# 热输入核级对照（khot-1129）交接

第一任，2026-11-29（Mac 时钟 00:30～）。只备任务、Mac 干跑；没上机、没部署、没入队。

## 1. 要回答的
kspread2（11-28）证实：每次计时前用普通读或 torch 的 FLUSH.sum() 冲 L2，会把输入向量 x 一起挤出去，逐 lane 读 x 的核因此被测慢。本任务给两个用同类测法得到的旧结论各补一格「热输入」对照，与旧冲法并排。
- ① **Hy4 常驻核 k_gemv_wv_f12**：旧数是 o_proj 3072 × 16384 的 1 / 2 / 4 / 8 列 366.6 / 387.1 / 456.7 / 583.7 µs，只读 338.9。来源是 chk 步 2b，经 f12n_test wv 调 kc_test 的 FLUSH.sum()。这个核同样每 lane 每列从全局内存读 x（gemv_wv_f12.cu 第 111 / 272 行）。
- ② **GLM 7 位缓存专家核**：旧结论「比 FP8 慢约 31%」。来源是 stblarge-glm-p7-kbench（11-24，测量分支 glm-p7-kb 7741b97）的 stbl/bench_p7k.py，每次计时前 `flush.fill_(1.0)`（普通写 96 MiB，x 冷）。
  - 测法我是从 `scripts/glm/p7/glm-p7-kb-c0013d7.patch` 里拆出来读的：8 个矩阵共用同一组 8 列 QA128。
  - 这个核已进引擎：dflt-glm dc3a144 的 stbl/p7c.cu `stbl_gemv_fp8b_cols_p7c`，即 7741b97 的 k_fp8b_p7_cols<1, 0> 改了名，其余原样。
  - 对照核是 `stbl_gemv_fp8b_cols`（dot 1，STBL_FP8B_DEC 默认 2 = k_fp8b_mmad_cols<1>）。两核读 x 的方式相同，差在权重暂存那一步。

## 2. 设计
任务目录 `scripts/generic/khot-1129/stblarge-khot-1129/`；判读线、步、估时都写在 run.py 文件头。

**四种冲法**（每次计时前一次，khot.cu 的 kh_pre）：
| 冲法 | 做法 | 用途 |
|---|---|---|
| C | 普通读 96 MiB | 旧测法，x 冷 |
| W | 普通写 96 MiB | GLM 旧 kbench 的做法 |
| H | 普通读冲掉一切，再把 x 从原件重写一遍 | 权重冷、x 热，即引擎的条件；判读用它 |
| E | evict-first 读 | kspread 的冲法；单专家这种小矩阵的权重可能留在 L2，只报 |

- 冲 L2 的核（以及 H 的重写核）入队后记起点事件，再用 ctypes 发被测核，然后终点事件、同步。起点前 GPU 一直在忙。
- 四种冲法逐遍轮换先后。每个（冲法, 格）先暖 3 次，再 21 次、各臂逐次反序；5 遍各取中位，报中位的中位。

**Hy4 一半**
- 库：chk2 的 f9fee11f8（sha256 e1583cee…）。
- 矩阵：`~/models/Hy4-flash.f12res-all` 的 res.manifest 里每种形状的第一个矩阵（= chk 步 2b 的取法），res.bin 原样字节放设备内存。
- 臂：NC 1 / 2 / 4 / 8，对 chk2 的 kcread.cu 的 k_rd_wv12（原样一份）。
- 核对：只读臂校验和对 CPU；各 NC 的前 c 列与 NC 8 的前 c 列逐位相同。

**GLM 一半**
- 库：dflt-chk 的 dc3a14467（sha256 54e40240…，等于构建目录里的 sha256 文件）。
- 矩阵：第 3 / 11 / 19 / 28 / 36 / 44 层里随机 8 个专家的 gate_proj（2048 × 4096）与 8 个的 down_proj（4096 × 2048），种子 1129，官方分片原样字节。
- 两种存放：
  - FP8 槽 = 码 + 块尺度紧接（= 引擎槽的段）；
  - 7 位区按 lib 导出的 stbl_p7c_lay 布局，用 p7host.cpp 编进去。p7host.cpp 只是把构建树里 core/p7_format.h 的参考编码器 / 解码器包成 C 入口，一字不改。编好后 CPU 解回逐字节核对，尺度放进伴随段；stbl_p7c_shape 登记形状，转义上限 ecap = 这 8 个里的最多转义数 + 64。
  - 同形状的 8 个槽 / 区背靠背放一块设备内存。
- x：8 列 QA128，由 lib 的 stbl_act_quant_b128 量化，8 个矩阵共用，= 旧 kbench 的做法。
- 格：2 种形状 × 8 个一批 / 单专家 × 1 / 2 / 4 列。
- 核对：每格 7 位核对 FP8 核逐位相同。
- 纯读臂：khot.cu 的 grid-stride 纯读，读同一段字节；它不是两核的读法。

**判读线**（事前写定）
- Hy4：H 下 o_proj 3072 × 16384 的 8 列 ÷ 只读。≤ 1.15 → 判「测法造成，重写不值得」；≥ 1.4 → 判「真的」；介于两者之间只报数。linear_gate、q_b_proj 等其余形状同法逐格判。另报 C 对旧数的比，±15% 内算复现旧数。
- GLM：H 下 8 个一批、1 列，(t7(gate) + t7(down)) ÷ (tFP8(gate) + tFP8(down))。≤ 1.10 → 判「31% 主要是测法」；≥ 1.25 → 判「是真的」；介于两者之间只报数。W 下同一比在 1.2～1.45 内算复现旧数。
- GLM 一半的前提在步 1 不全时，步 3 跳过、rc 0，Hy4 照判。

**步与时长**：步 1 CPU，预检并编三个小库（nvcc 两个、c++ 一个）；步 2 Hy4；步 3 GLM；步 4 汇总。估 4～9 min（推断），每步 ≤ 15 min，timeout 20m。内存只用几百 MB；不计速，但占 GPU。

## 3. Mac 干跑（实测）
- 工具在 `dry/`：
  - drive.py：跑用例并带独立核对；
  - 假库：hy4_fake.c、glm_fake.cpp、khot_fake.c、kcread_khot.c；
  - fake_cuda.py；fake_nvsmi.py（kern-1128 原样）；cudastub/ + cudasyntax.sh。
  - 真实的部分：kcread_khot.c 包着 kcread.cu 的逐行 CPU 转写（独立核对 Hy4 校验和的式子）；glm_fake.cpp 用 dflt-glm 真的 p7_format.h 解码器解 7 位区（核对区的排布与尺度位置）；p7host.cpp 用 Mac 的 c++ 对真头文件编（= 第 1 步的真命令）。
- 产物在 `/private/tmp/claude-501/-Users-joyzhang14/5a622c60-bc85-4726-8dec-cc3db6f79a2b/scratchpad/khot/dry1`，9.6 MB。
- 7 个用例全部 PASS（FAIL 0），没有 __pycache__，没有遗留进程：
  - artifact / real / mid：Hy4 与 GLM 两半的主判分别得到「测法 / 真的 / 只报」三种，每例的主判都由 drive.py 从原始遍值独立重算一遍、结果一致；C 冲法下 8 列 ÷ 只读约 1.73（假模型写定），W 下 GLM 主比约 1.31，即复现旧数的分支也走到了。
  - glmdiff：2 列格不逐位相同 → 只有这些格作废，主判照出。
  - noglm：GLM 前提不在 → 步 3 跳过，Hy4 照判。
  - badsha → 步 1 拒跑；nostep1 → 步 2 拒跑。
- clang 的 CUDA 前端检查 khot.cu 与 kcread.cu：主机、设备两遍都是 rc 0。
- 在 Sparky 上做过的只读核对（都是单条 ls / cat / grep / head，先单独看 runner.json，当时在跑的是不计速的 hy4-width-1128）：
  - 常驻打包 res.manifest 的行格式；
  - dflt-chk 构建目录里有 stbl/ 源码、p7_format.h 与 sha256 文件；
  - GLM 检查点的 config.json / index.json 在，专家张量名对得上（`model.language_model.layers.{L}.mlp.experts.{e}.{gate|down}_proj.weight` 及其 `_scale_inv`）。

## 4. 文件与 md5
任务文件夹与扁平部署副本 `/private/tmp/claude-501/-Users-joyzhang14/5a622c60-bc85-4726-8dec-cc3db6f79a2b/scratchpad/khot/deploy/stblarge-khot-1129/` 逐文件相同：

| 文件 | md5 |
|---|---|
| task.yaml | 3592bf9549d30121b54748bb1c16348d |
| run.py | a3ec034304c5d442c68599e7bab6bb85 |
| khot.py | 304b191531eb45692c981e41940e18ce |
| khot.cu | 2f58411d0b6740026c9d03979c47d190 |
| p7host.cpp | ce193c9ce0e1c32b1505cabf88cff1a1 |
| kcread.cu | d33da0ac7a6c7d229648b7c4dd7d9655 |
| gtel.py | 9148b3602f39c71415c9b158dee79113 |

部署：`stb task add` 只拷 task.yaml，另外 6 个文件要 cp 进任务目录。

## 5. Mac 上测不到的风险
- 真 nvcc 编 khot.cu；真 c++ 对 GLM 构建树编 p7host.cpp。Mac 上用 Apple clang 对同一份头文件编过；Sparky 上 __ARM_NEON 分支是否同样编得过，第 1 步才知道。
- stbl_p7c_shape 在不经引擎载入（没有 stbl_p7c_set_on）时能否直接登记、核能否直接用。按 p7c.cu 源码只查形状表，应该可以，但没上机验证。
- GLM 分片里专家张量的 dtype 名（"F8_E4M3"）与尺度形状 [rows / 128, k / 128]。写法照旧 kbench，旧 kbench 上过机。
- 普通读的冲刷核会不会被编译器换成别的缓存提示：kspread2 里普通读与 torch 原样两条的结果一致。
- E 冲法下单专家（8.4 MB）的权重可能部分留在 L2，所以只报。

## 6. 要主会话定的
- 什么时候入队。它不计速但占 GPU，要排在计速任务之外。
