# Round 5 · Hy4 F12

从 worktree 根目录运行，沿用 Round 4 的 Hy4 基线、checkpoint、libf12host 和 Python 环境。

```sh
export KC4_OUT="$PWD/round5-results"
python3 kern-tests/round4.py build5 sass5 f125
```

`build5` 只构建 Hy4 的 libstbl.so，使用 CUDA 13、sm_121、原优化选项和 `-Xptxas=-v`。`sass5` 提取新 kernel、production、Round 4 的 one 和 read。`f125` 使用上一轮同一份独立 production 库作基准。

## 改动与读数

| 文件 | 改动 |
|---|---|
| `stbl/ops/expert_f12.cu` | 唯一新增 C 入口 `stbl_kc5_f12(mode,w,nc,x,y,n,rows,k,esc,round_out,stream)`。GPU 入口 `kc5_f12<NC,Mode>` 共 27 个。成功排入一次 launch 返回 1，形状或模式不支持返回 0。 |
| `kern-tests/kc_test.py`, `kern-tests/kc_round4.py` | `f125` 验收、冷权重交错计时和结果筛选。 |
| `kern-tests/round4.py` | `build5`、`sass5`、`f125` 三步。 |
| `kern-tests/ROUND5.md` | 本次运行和判读说明。 |

- **fixed**（mode 2）用 Round 4 的 layout A、标量解码和预取，只把内层列数固定。NC1 另跑原 Round 4 **one4**，可直接检验新入口的影响。
- **direct**（mode 0）每个 lane（线程束内的线程）一次解四个 BF16 位型。整数按字节并行合成指数，`PRMT` 选出符号和尾数字节。四个 escape 共用一个掩码，`popc` 给出其在原表中的次序，每组只更新一次游标。每个权重供所有列复用。首个完整 segment 在 PDL（前序 kernel 依赖）等待点之前读入，随后按半个 segment 流水预取。
- **shared**（mode 1）在 direct 上只改 activation 取法。每个线程块搬一次每列 256 个 FP32；16 行复用，分配每列 1 KiB 共享内存。对照 direct 可以判定节省的地址计算和 global load 是否盖过 barrier 与驻留成本。
- 同宽 batch 由 host 直接选 NC1…8。混合 batch 用 NC0 入口，各线程块按自己的 expert 一次性选择固定 NC。每个 expert 仍可并行使用多个线程块；窄 expert 只做实际列数的 FMA。混合入口的寄存器分配以整个 kernel 为单位，shared 的空间按最宽 expert 预留。因此另外测 `12121212` 与 `18362745`。
- `f125` 在 HOST_NUMA 引擎槽位、device 和 pinned 上覆盖每个 NC 与 mixed。真实数据为第 1 层两种投影的 expert 0…7；另有 20×512 有限值尾块和 36×1024 全 BF16 位域随机尾块。两种 round_out 都按 uint32 比对全部输出，包含 NaN 载荷。额外的 `[0,3]` 检查 inactive expert。只读臂对 CPU 按行 checksum。
- 两个真实投影共 60 个计时格。每次发射前读 96 MiB，5 遍 × 21 次，轮换正反顺序。每个格内所有臂读同一批地址；`arms` 对 production，`vs_read` 对同一组只读样本，`raw_ms` 保留逐次计时。只读 GB/s 的分子为 dense + row records，dot 按原约定加上 escape 与块 padding。三种放置都将 activation 和 escape 表留在 device。

## Round 4 机器码给出的约束

下表按 warp（32 个线程）执行一次 segment 迭代计数，每行 512 个值，一个 warp 覆盖四行。区间包括回边，保留 predicate 为假的指令位置，排除列分支跳过的区间。六个 dense 预取位置在末段可被谓词关闭。

| R4 实例、热循环 PC | 寄存器/线程 | frame / spill store / spill load | 指令位置 | FFMA / activation LDG.128 |
|---|---:|---|---:|---|
| production，0xa90…0x9bd0 | 111 | 0 / 0 / 0 | 静态 2325；NC1/2/4/8 路径分别 1253/1413/1733/2325 | 64×NC / 16×NC 有效 |
| one，0x990…0x4d20 | 80 | 0 / 0 / 0 | 1082 | 64 / 16 |
| read，0x670…0x900 | 46 | 0 / 0 / 0 | 两段展开的主体 42；奇数段另有尾部 | 0 / 0 |

这三个实例的反汇编均无 LDL/STL。production 每个 segment 有 16 组跳过后续列的分支。中间一列典型路径如 0x11e0…0x1270，有一次 LDC.64 指针读取、两次 IMAD.WIDE 地址计算、一次 LDG.128、四次 FFMA、一次比较和一次分支，共 10 条，每段重复 16 次。NC1→4 每增加一列约 79.5 µs，NC4→8 为 60.4 µs。权重解码已被各列共享。仅凭静态代码无法把等待周期分摊给取指、load、发射或寄存器限制的驻留度。

one 的 1082 条含 250 条 LOP3、144 条 IADD3、104 条右移 SHF、64 个带谓词的 U16 escape load 位置。可见 `LDC.64 → IMAD.WIDE → LDG.U16` 的依赖和按元素更新的游标。down 的 18,874,368 个权重中有 945,004 次 escape（5.007%），gate_up 的 37,748,736 个里有 5,228 次（0.01385%）。read 跳过解码、escape、activation 和 dot。down 额外的 escape payload 有 1.89 MB，且是间接寻址；gate_up 几乎全走普通值。这个差异与 134/99 和 249/222 的时间比一致，静态指令数无法独立解释这两个比值。

## 事前预测与去留

下表是 HOST_NUMA、八个真实 down expert、最快正确候选的**中位时间预测**。区间低端是本轮的乐观工程目标。99 µs 是上一轮只读对照。表中倍数只对这一组权重成立，新的 `vs_read` 使用同格实测分母。

| NC | 预测 µs | 相对 99 µs |
|---:|---:|---:|
| 1 | 105–135 | 1.06–1.36× |
| 2 | 120–175 | 1.21–1.77× |
| 3 | 140–205 | 1.41–2.07× |
| 4 | 160–245 | 1.62–2.47× |
| 5 | 180–285 | 1.82–2.88× |
| 6 | 200–320 | 2.02–3.23× |
| 7 | 220–350 | 2.22–3.54× |
| 8 | 240–390 | 2.42–3.94× |

预期 NC1/2 的 direct 更有利，NC4…8 的 shared 更有机会；gate_up NC1 预期 220–250 µs。即使整数解码完全隐藏，要在 99 µs 内完成 down 的 NC1/2/4/8，也要同时持续提供 0.38/0.76/1.53/3.05 TFLOP/s 的有序 FP32 FMA 与相应的 activation。这组吞吐要求可从矩阵形状推得；精确的时间下界还需要该指令混合的可持续发射率。

按宽度和投影分别选臂。先要求所有放置、两个 round_out 的输出逐位通过、热循环无 spill。HOST_NUMA 五遍中至少四遍更快，中位速度收益 ≥5% 才保留较复杂版本；NC1 与 one4 比，其他宽度先将 fixed 与 production 比，再将 direct 与 fixed、shared 与最快的直接读取版本比。窄列 mixed 也要独立胜过 production 才值得用于解码。若 shared 只赢宽列，保留其宽列结果。本步只需要 CUDA event 和离线反汇编。

这套成本模型也适用于 GLM 的 7-bit FP8 cache。只计码流，8→7 bit 节省 12.5% 字节，理想带宽加速上限为 8/7；目前每次用时是 plain FP8 的 1.31 倍，打平需要把现有总时间缩短 23.7%。看同地址只读、解码、完整 dot 三组的时间，再决定是按字打包解码、在列间复用，还是为反复命中的 expert 支付一次展开成本。若换 Tensor Core 或改归约树，须重新逐位验证整个输出。occupancy（驻留线程束数）、指令间独立性与访存延迟的关系见 [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。

## 请回传

将 `$KC4_OUT/build5/<时间>/`、`sass5/<时间>/`、`f125/<时间>/` 三个步骤目录回传即可。最重要的是 `f125-ptxas.json` 和完整 `make-hy4.err`，`f125.sass`、`f125-loops.json`、`f125-resources.out`，以及 `result.json`、`f125.out/.err/.rc`、`nvsmi.csv`、`tel.json`。任一步有错，请保留原始错误和命令。需要 Spark 确认的是 nvcc 对 `__grid_constant__` 大参数、三个 mixed 入口内联分支的代码大小/寄存器峰值，以及 ptxas 是否把栈或 local 访问带进热循环；CPU 模拟不覆盖这些性质。
