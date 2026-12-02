# Round 13 · GLM kc10 编译单元隔离

目标是让布局开关关闭时的 Spark 机器码通过原合入门槛。比较基准为 `dc3a144`，上一份实测候选为 `9d0adb2`。上次已有的 372 个 kernel 的 SASS（GPU 机器指令）全部一致，19 个指定 host 热函数中 17 个一致。本轮尚无 Spark 机器码或性能结果。

## 三处差异与修复

| 符号 | 上次比较说明了什么 | 本轮消除的输入差异 |
|---|---|---|
| `stbl_gemv_fp8b_cols_p7c` | 在原 device stub guard 为锚点的寻址中，载入偏移 32 变为 188，取地址偏移 40 变为 192。一次比较不能将位移分别归因到某个 guard 和 `g_layout10`。 | 整个 `stbl/p7c.cu` 与基准逐字节相同。新增 kernel、CUDA 注册、launch stub（启动桩）全部在 `kc10_gpu.o`，布局选择状态在 `kc10_engine.o`。原 TU（编译单元）及其私有头文件恢复基准原文。 |
| `gdec_start` | prologue、frame 和 `__stack_chk_guard` 变了。还有一条独立证据，`fn_class.txt` 只在候选中列出了 `deque<GdecWork>::emplace_back<GdecWork>` 的函数实体。两个 start 在同一 TU 调用同一个模板，与 GCC 将插入操作移出调用者、栈上临时 work item 的地址逃逸相符。没有 GCC inline dump，不能断定是哪项内联决策触发了保护。 | 原函数、它的两个调用点、它用的队列类型和插入代码均在原位。kc10 reader 的 start、worker 和它们持有的 deque 在独立 host object，元素类型是该 object 自己的私有 `GdecWork`。旧队列模板不再有 kc10 调用点。 |
| `pdl_on` | 原有 28 个实例，上次为 29 个。新 launch 使用了原 PDL（Programmatic Dependent Launch）host helper。 | 基准 p7c 的 launch 调用图恢复。在新 GPU TU 复用 `ops/common.cuh` 时，只在 include 的作用域内把这个内部函数命名为 `kc10_pdl_enabled`。它有自己的 guard，环境变量语义、launch attribute、device wait/trigger 均沿用原实现。预期旧名仍为 28 个。 |

H6 中的 `kc11_launch::seen`（逐线程记录已打印的小批规格）与 prefill 的 `traced` guard 均随实现进入 `kc10_engine.o`。预期 Spark 的 `model.cu` 恢复原有的 0 个 `.tbss`、5 个受查 `.bss` 符号及相对偏移。最终共享库仍须容纳新增代码与数据，链接器的页位置和 GOT（全局偏移表）可能移动。用原台架对照旧符号及其目标，保留原分类和门槛。

## 编译边界与 touched-function 审计

以下行号指本轮源码。相对 `dc3a144`，原 `model.cu` 全文仍是当前文件的前缀。所有需要认识匿名 engine 类型的 adapter（类型适配函数）都追加在其结尾。对原函数体的必要改动限于下面的 load/open/close 调用点。

| 位置 | 原函数或新增适配 | 为什么在这里 |
|---|---|---|
| `core/gdec_store.cu:603` | `gdec_decide` | 在读权重之前快照并校验布局开关，然后调用原 P7 决策。实际开关状态属于新 host TU。 |
| `core/gdec_store.cu:466,494` | `gdec_p7_open` | 只在请求 10 时验证前提并尝试 kc10 index。缺 index 返回 0 后接原 P7 路径。 |
| `core/gdec_store.cu:1822,1987` | `gdec_open`、`gdec_close` | 已选 kc10 的槽跳过旧 P7 kernel 配置，关闭时在 worker join 后释放对应模型的私有状态。原 `gdec_xopen` 和 `new/delete GdecStore` 恢复原样。 |
| `core/engine_load.cu:139,164` | `load` | 保留显式槽预算的标志，实际 index 扣减和日志在新 host TU。 |
| `core/io_uring.cu:623` | `uring_open` | 创建线程时选择入口。分片循环没有布局判断。 |
| `models/glm5_next/load.cu:322` | `GlmRecipe::load(kFiles)` | index 成功载入才替换共享 ExpertOp 的两个函数指针，主层与 MTP 共用。 |
| `model.cu:342–380` | `kc11_index_bytes / gdec_reader_for / kc13_open_store / glm_expert_gemv_10 / glm_expert_batch_10` | 把新 TU 返回的槽偏移写回匿名 `ExpertLayout`、层的 op 与 store。两个 arithmetic adapter 只传递原模型的 stream、buffer 和形状；prefill 的遍历、日志、GEMV 以及 SwiGLU 调用在新 TU。 |
| `model.cu:385–421` | `kc13::next / done / drop / count_io / trace / check_piece / demand_empty / original / bind_buffer` | 只有原 TU 能合法访问真实的 `UrReq`、`Piece`、job 和 ring。adapter 调用原 `uring_next / uring_done / io_piece / trace_ev / cache_check`。这五个函数，以及 `drop` 用到的 shared_ptr 释放、vector 插入，是额外调用者仍可能影响 GCC 内联的首查点。 |
| `model.cu:423` | 私有线程入口 `kc11_uring_loop` | 启动时一次性借用原字段，并进入新 TU 的 reader。文件末尾的函数不定义静态存储。 |
| `core/gdec_decl.h`、`core/engine.h` 末尾 | 前置声明 | 在上述冷调用点提供签名。后者只引入 `core/kc10_api.h`，原 P7 API 头已逐字节恢复。完整接口是 `core/kc10_engine.h` 和 `core/kc10_reader_view.h`，完整 reader view 仅在 native TU 末尾需要。 |

`kern-tests/khot/landing.cu` 改从 `core/kc10_api.h` 取得相同的测试依赖声明。新增 `stbl/kc10_gpu.cu` 包含六个 `k_kc10_cols`、`k_kc11_pack/back`、index encoder、生产/测试 C 入口。新增 `stbl/kc10_engine.cu` 包含 index 校验、按模型持有的 landing、容量预算、prefill 及 reader。只有这个对象包含 `core/kc11_reader.cuh`、其下的 `core/gdec_reader.cuh` 和 `models/glm5_next/batch_p7.cuh`。原 `p7c.cu`、`models/glm5_next/experts.cu` 和 `prefill.cu` 三个文件已恢复为基准原文。原 `gdec.cu` 继续使用上一轮只供测试 DSO 的预处理分支，生产 `launch7` 的调用者未变。

真实请求的 shared_ptr 始终保存在 native ring buffer 的 `UrReq`。kc10 持有 reader 私有的分片状态、CPU 队列和 scratch，借用请求在途时的 job 原子字段、原模型的统计与同步对象。生产中原 reader 与 kc10 reader 每模型只启动一个。小批上限仍为 4，按原顺序 decode、逐片 pack、复制 scales、记录该片 event；成功前缀和失败后 CPU 重试的边界沿用 Round 12。关闭顺序是 reader 退出、通知并 join 原 store 持有的 CPU 线程、释放私有 buffer 和 index。slot 格式、任一分片的字节地址和 GEMV 浮点算术均沿用 Round 12。

`stbl/Makefile` 独立 `-c` 编译两个对象，按基准输入顺序之后链接，沿用 FLAGS，无 LTO（跨编译单元优化）。`scripts/hostcheck/check.sh` 分别检查两个 host TU。`scripts/gdec/check_gdec_copy.py` 保留原七项逐行检查，并检查私有 include 的唯一宿主和 P7 源码隔离。`kern-tests/khot/run.py` 重建两个独立对象，保留生产库的 ptxas/SASS 提取与既定判读。

## Spark 运行顺序

先用原 S1 wrapper，候选取本工作树，基准取 `dc3a144`。也可这样准备两份库。下面的 OUT 必须是新目录，CKPT 和 X64 指向台架原有目录。

```sh
OUT="$PWD/round13-results/first"
mkdir -p "$OUT"
python3 -B scripts/gdec/check_gdec_copy.py .
bash scripts/cmp_build.sh build dc3a144 "$OUT/base"
bash scripts/cmp_build.sh build "$PWD" "$OUT/candidate"
nm -anC "$OUT/candidate/stbl/kc10_gpu.o" > "$OUT/kc10_gpu.nm"
nm -anC "$OUT/candidate/stbl/kc10_engine.o" > "$OUT/kc10_engine.nm"
```

用原受保护名单在 main、Hy4、GLM 上比对。优先核对 19/19、`pdl_on` 的 28 个实例、H6 各段、原 372 个 SASS 一致且仅新增指定的 8 个 kernel。任一原 gate 失败即停，回传 `gate.json / fn_cmp.txt / fn_class.txt / h6.txt / hotdiff.txt / hot/`、两对象 nm 和 build.log。若仅 `gdec_start` 不同，另请保留两份该函数的完整反汇编，以及用相同 GCC 对两边 model TU 生成的 `-fdump-ipa-inline-details`。检查 deque 插入是否被 outline、哪里首次将栈地址传出。冷 adapter 即使在文件末尾也可能改变同一 TU 的内联预算，不能从源码证明 GCC 机器码一致。

gate 通过后运行已有 **round11** 子命令和 engine12 验收。生产开关仍为 `STBL_P7C_LAYOUT=10`，unset/0 走原路径。

```sh
python3 -B kern-tests/khot/run.py round11 --ckpt "$CKPT" --out "$OUT/kernel"
python3 -B kern-tests/khot/engine12.py --ckpt "$CKPT" --x64 "$X64" \
  --other-model "$PWD/Hy4-flash" --cache-gib 8 --out "$OUT/engine"
```

回传 kernel 整目录（含 `source-ownership.log`、ptxas、SASS、分片计时）和 engine 日志/JSON。沿用 ≥300-token 实测 prefill、MTP、逐 token、cache check、index 反例和等总内存 A/B；墙钟与 CUPTI 两样本的命令见 ROUND12.md。这里未实测 Spark 编译、分片成本或整机速度。


## 本地核对

Apple clang 的 hostcheck、七项 GDEC copy 核对与源码归属检查通过。用 Linux/CUDA stub 分开编译并链接 native 和 kc10 host 对象，在 CPU 上核对开关快照、缺 index 回退、有效 index、按模型选 reader、demand 失败计数、prefetch 放弃释放真实 job、启动一个实际 CPU worker 并在 close 时 join。两对象的 nm 符号表确认 seen 和 traced 只在 kc10 host 对象。这个 smoke 没有提交实际 io_uring 读，也没有执行 GPU 分片。
