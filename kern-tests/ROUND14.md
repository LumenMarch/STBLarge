# Round 14 · GLM x64 直接落入 kc10 槽

GPU 路径现在可以用一个 kernel 将一片 2 MiB x64 编码输入解成 kc10。省去的是中间 FP8 的 2 MiB global 写和 2 MiB global 读，以及单片的第二次 kernel launch。单片计时预测为 gate **160 µs**、down **163 µs**，各约 ±20 µs；这是待证伪的预测。Spark 的上一轮两阶段实测为 196.5 / 195.5 µs，fused P7 为 161.6 / 163.7 µs。

## 开关与实现边界

先设 `STBL_P7C_LAYOUT=10`。载入 kc10 index 时锁定 `STBL_KC10_LAND`。值 `1` 选择 fused，`2` 或 unset 选择通过 Round 13 逐位验收的 two-stage；其他值报错。默认沿用 two-stage，待并发时间线和正确性一起通过后再考虑切换。layout 0 完全沿用基准选择。CPU 解码和 as-is FP8 仍走原 pack，上一轮为 22.4 µs/片。生产 GEMV、cache 格式、encoder、side 容量规则均沿用基准。

相对 `b3453bf`，**没有修改任何 baseline 编译单元或其输入头文件**，也没有改 Makefile。生产改动只有 `stbl/kc10_gpu.cu`、`stbl/kc10_engine.cu` 和只由后者包含的 `stbl/core/kc11_reader.cuh`。新 GPU 导出为 `stbl_kc14_fused` 和测试资源查询 `stbl_kc14_resources`。预期仅新增一个 device kernel `k_kc14_fused`；Round 13 的 8 个 kc10 kernel 仍在。host 代码通过私有 helper 从原 `ent::Table` 构造 device 表。没有复制或跨 TU 强转私有 `GdecDev`。测试改动为 `kern-tests/khot/{round11.py,run.py,kc11_trap.py,engine12.py}` 及本文。

## 四个设计决定

1. **CTA（线程块）按连续 entropy stream 分工。** 一个 CTA 为 256 threads、8 warps。每 warp 负责一个 32 KiB x64 part，每个 lane 的 entropy cursor 连续走 32 步。一个 CTA 处理连续 256 KiB 物理输出的位置，一片共 8 个 stripe。若路由给的 block 上限小于 8，CTA 按 grid stride 复用。熵解码和增广表直接 include 原 `core/gdec_core.h / core/gdec_gt.h`，在新 GPU TU 内使用私有名称 `kc14_entropy / kc14_build_gt`。调用与 FP8 路径一致的 `x_init<64>` 和 `x_dec<64,0>`。取代 `x_put<0>` 的代码在每步末将 `pv` 加 1024。
2. **交接在 shared memory（块内共享内存）完成。** 每一步的 4 个相邻 entropy lane 给出一行中的连续 128 个 FP8 值。每个 warp 用 1 KiB 的转置区把 8 个 word/生产 lane 排成 kc10 的消费次序。两次 warp 同步隔开写、读和下一步覆盖，XOR bank 编址。7 个 carrier word 直接写最终位置。剩下的每组 32 个值只保留一个 32-bit flip mask，供 CTA 后半段使用。完整 FP8 片不会写入 global scratch。
3. **side band 的地址只取决于原 index。** CTA 的 stripe 在两个生产 K 宽度上都覆盖整数个 8-tile prefix group。每个 group 由一个 warp 按序处理 8 个 tile，ballot/popcount 给出每 lane 的 0/1/2/4 字节以及该 tile 的长度。逐 tile 检查不越下一 prefix，最后一 tile 要求精确相等，失败即 device trap。行首 lane 写 base，首 tile 写 padding，末 tile 写原有 8 字节尾垫。scales 仍在该片的 stream 上复制，随后记录 completion event。不同片没有共享可写字节，完成后重放同片会重建同一内容。
4. **与主 stream 的并发沿用当前 route 决策。** 只支持 S=64、K=2048/4096 的合规 GPU coded pieces。不满足条件或 fused 资源建立失败，使用已有 two-stage。私有表额外占 `8192 × ntab` device 字节，启动日志给出实际数值；它不计入原 slot/index 字节报告。私有 stream 的数量通过公开 `stbl_gdec_info` 取得，与原 decode pool 相同，均为最低优先级、nonblocking。每个最多 4 片的小批轮转一次 stream，同批依次提交每片的 fused kernel、scales 和 event。SM cap 取原 idle/overlap 值，单片实际至多 8 CTA；多片时上限是每个在途 kernel 的上限。对 N 片小批，two-stage 为 1 次 decode 加 N 次 pack，fused 为 N 次 kernel。CPU 路径继续保留可用的 FP8 暂存给 fallback。提交错误保留已记录 event 的成功前缀，排空该 stream 后仅将剩余片交回 CPU；event 完成错误沿用现有失败处理。

## 资源和预测依据

静态 shared 为 **49,152 B/CTA**，其中 decode 表 8 KiB、warp 转置区共 8 KiB、flip masks 32 KiB。预测约 80–112 registers/thread，期望无 spill。在允许 96 KiB shared 并驻且寄存器文件为 64K 个 32-bit register 的情况下，预期可驻 2 CTA/SM（16 warps）；若实际可用 shared carveout 只够一块，则是 8 warps。单片只发至多 8 CTA，不能把理论 occupancy 当作整卡利用率。harness 直接记录该设备的 registers、static shared、active blocks/SM 及理论 occupancy；另看 ptxas 和 SASS 的 spill。

省去的 4 MiB 若按 200 GB/s 串行搬运约合 21 µs；实际中间区是 mapped pinned memory，L2 命中、事务合并以及解码重叠都会改变这笔账。其余预测收益来自省一次 launch、256-thread 版可把单片的 64 个 entropy warps 分到最多 8 个 SM（512-thread 基准最多 4 个）。反向成本是每步转置、两次 warp 同步和末段 side 写入。两阶段与 P7 的 32–35 µs 差距不会仅靠少发一次 launch 自动消失。

## Spark 验收

用原台架先复跑 switch-off 的 S1，保留原有 24 个 hot 函数、372 个 baseline SASS 和 28 个 `pdl_on` 实例的判据。本轮新增允许项仅 `k_kc14_fused`。随后在本工作树根目录运行，输出目录取新名字。

```sh
OUT="$PWD/round14-results/first"
mkdir -p "$OUT"
python3 -B kern-tests/khot/run.py round11 --ckpt "$CKPT" --out "$OUT/kernel"
```

沿用 **round11** 子命令，它强制重编两个 kc10 object，提取 9 个实例的 ptxas 和 SASS。每个真实矩阵的每片有独立、不可变的 x64 编码与增广表，乱序交替提交到两条 nonblocking stream，中间不逐片同步，先同步并核对，再在另一 stream 重放已完成片，再次核对。以 poison 初始化输出，和 `p10_encode` 比较全部有效字节、闲置槽尾与额外 256 B guard。保留原 two-stage 的整槽对照及 40 个 GEMV 核对。edge 原为 128×1152，无法作为标准满 2 MiB、幂二行宽的 x64 输入；仅在编码端填充到物理 K=2048 的完整片，执行相同 fused 实例，落槽仍为原 128×1152，与原 reference 比较。两个独立子进程分别给 pack、fused 送错 prefix，要求提交成功、同步收到指定 device 错误、退出码 73。

每个真实片同时测 fused kc10、fused P7、two-stage kc10，以及原来的两个纯 pack 臂。使用同一 mapped 输入、表、默认 stream、原 flush 和 CUDA events；x64 比较均 cap=8。6 轮中首轮预热，余下 5 轮轮换先后顺序。JSON 中的 logical bytes 按唯一输入/表/元数据和输出计数；warp 的重复读取、CTA 重载表、缓存命中和 transaction padding 均需从性能计数器另看。回传 `summary.md / glm.json / glm.out / make.log / kc11-ptxas.txt / kc11.sass / trap.log / fused-trap.log / nvsmi.csv`。资源见 `glm.json → groups → gate → kc14_resources`。

引擎可直接在原 GLM replay 环境里只改 `STBL_KC10_LAND`，或用既有长 prompt、MTP、逐 token/cache check 验收。这个脚本会清理继承的 STBL 环境变量，故提供显式参数。

```sh
python3 -B kern-tests/khot/engine12.py --ckpt "$CKPT" --x64 "$X64" --cache-gib 8 --kc10-land 1 --out "$OUT/engine-fused"
python3 -B kern-tests/khot/engine12.py --ckpt "$CKPT" --x64 "$X64" --cache-gib 8 --kc10-land 2 --out "$OUT/engine-two"
```

回传 `engine.json`、有 GPU landing 的正例日志和原 prose/code 两个样本的 CUPTI 与无 profiler 墙钟。开启 cache check 时，实际 GPU 批次日志中的 `land 1/2` 区分路由。比较时记录实际 table bytes、slot 数和 main stream 时间。

**放弃或保留的判据。** 任一 byte、guard、trap 或 token 核对失败立即停止。若任一投影 fused 的同片中位数不快于 two-stage，则该投影放弃；若达不到两投影均在 fused P7 的 1.05 倍以内（约 170 / 172 µs），保留为实验项，除非真实时间线显示明确墙钟收益。即使单片达标，若相同路由和缓存条件下 code 或 prose 墙钟稳定退化，也保留 two-stage 默认。

**本地验证。** Apple clang hostcheck、七项 GDEC copy 与 TU 归属、Python 语法均已检查。将实际 kernel 函数体的 shared memory、warp ballot 与 CTA barrier 用 256 个 CPU 线程模拟，再用真实 x64 encoder 与 `p10_encode` 核对；128×1152 的逻辑边界、1024×4096 和 2048×2048 合成矩阵的反序落槽、重试与完整 guard 均通过。此处没有 nvcc 或 Spark，CUDA 编译、真实权重的 17 组 fused 字节对照、两 stream 同时执行、device trap、occupancy 和计时均待上机。
