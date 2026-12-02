# 挑错：kc10 接进引擎（GLM-5.3-Flash，`STBL_P7C_LAYOUT=10`）

被审树：worktree `kern-astra-glm-1129`，头 `1e89678`；生产侧对引擎现头 `dc3a144` 比，本轮对 `42b3d47` 比。只读核对源码，没上机、没编译整库。Mac 上没有 GCC（`gcc` 是 Apple clang），所以凡是"GCC 会不会生成不同机器码"的判断都标"核不了"，要上机证实。

**结论（按严重程度排）**
1. **数据路径没看出会让输出出错的问题。** 落槽（权重写进缓存槽的那一步）每个字节都只有一个写者；索引和模型对不上时，要么照样无损，要么设备 trap（GPU 上的硬中止）。trap 之后主机能知道，不会静默继续。生产 GEMV（矩阵向量乘）和 Round 10 测过的是同一个设备实例。
2. **【不修不能上机 · 测试命令】** ROUND11 给的引擎核对只用一句短提示词跑 32 个 token。提示词不到 64 个 token 时不走 layer-wise prefill（逐层预填充），见 `prefill_pass.cu:525`，所以新的 `glm_expert_batch_10` 根本跑不到。不改命令就上机，"prefill 逐 token 一致"这条验收不成立。
3. **【不修不能上机 · 视运行用户而定】** `kc10_index.py:65` 用 `tempfile.NamedTemporaryFile` 建临时文件再改名，生成的 `L*.ent.kc10` 权限是 0600（只有属主能读）。如果写索引的用户和跑引擎的用户不是同一个，加载时会报 "missing or wrong size"，报的原因还是错的。
4. **【高 · 合入闸大概率不过】** GCC -O2 默认开 `-fipa-icf`（把内容完全相同的函数合并成一份）。第二次包含得到的 `kc11_take3`、`kc11_take`、`kc11_versus_cpu` 和原函数逐 token 相同，会被合并。合并后原来"只有一个调用者"的 `gdec_take`、`gdec_versus_cpu` 变成两个调用者，可能不再内联进 `gdec_uring_loop` 和 `gdec_cache_check`，这两个受保护函数的机器码就变了。ROUND11 拿 macOS clang 证明"逐条相同"，但 clang -O2 不做这种合并，证明不了 GCC 的情况。
5. **【高 · 合入闸大概率不过】** `gdec.cu` 的 `launch7` 在基线里只有生产函数 `stbl_gdec_launch7` 一个调用者（`gdec.cu:623`）。本轮在同一个编译单元里加了两个测试导出也调它（`gdec.cu:643,653`）。开关关时走的 P7 发核函数因此可能失去"只调用一次"的内联，机器码改变。
6. **【中 · 性能】** `kc11_launch` 先把最多 64 片的熵解码（把 x64 压缩码还原成 FP8）一起发出去，再逐片发 pack（转成 kc10 格式），最后才统一记各片的完成 event（`kc11_reader.cuh:47-55`）。结果是第一片也要等全部 n 次 pack 做完才算落槽，需求片（主线程正在等的片）的延迟会多出 n 次 pack 的时间。另外，64 片熵解码的输出（128 MiB）早已超出 L2，先解完再 pack，暂存读回基本命不中 L2。
7. **【中 · 稳健性】** 落槽出错时，新 reader 一律 `gdec_fail`，也就是在 reader 线程里抛异常，进程直接 `std::terminate` 退出。原 reader 遇到这种情况会退回 CPU 路径，或者让这一片失败后由主线程报错。这条路径在 kc10 下没有了。
8. **【中 · 开箱即用】** 索引要手动跑 `kc10_index.py` 才有：x64 转换器和 `cli.py` 都不生成它，x64 目录只读时也没有别的地方可放。另外，缓存槽数用固定值（`expert_slots`）或设了 `STBL_CACHE_MAX_GIB` 时，约 0.24 GiB 的常驻索引是额外占用，0/10 两组的内存预算就不一样了。
9. 低：`STBL_P7C_LAYOUT` 填 "10" 以外的值一律静默按关处理；`STBL_PF_PIECE` 改了片大小时，加载阶段不会拒绝，要到 reader 线程里才崩；cache check（逐片回读核对）的回读用 `cudaDeviceSynchronize` 加默认流，和 CUDA graph（预先录好的一串 GPU 操作）的录制同时发生时有冲突风险。

---

## 1. 开关关时是否真的不变

**八个热函数的搬家：源码层面没看出问题。** 我把基线 `gdec_store.cu` 删掉的四段（797–839、842–901、1030–1125、1339–1756，共 617 行）和 `gdec_reader.cuh` 第一次包含时预处理后的文本对比。逐函数比较，`gdec_take3 / take / versus_cpu / bufs / pump / done / cache_check / uring_loop` 八个函数体逐字相同。差别只有三处：顺序变了（`versus_cpu`、`bufs` 挪了位置）、文件头多一行注释、`uring_loop` 里多了一个 `#ifdef STBL_KC11_READER`，第一次包含时取 `#else` 分支，就是原来那行 `std::deque<uint16_t>`（`gdec_reader.cuh:309-313`）。我也查了：搬家前后在这些函数里能看到的同名函数没有重载，函数挪位置不会改变它们调到谁。宏、模板参数、`inline`、可见性、调用目标都没变。第一次包含得到的函数和原函数语义等价。这八个函数在 `gdec_reader.cuh` 里外也没有别的调用者，见 grep 结果。

**机器码层面：有问题，Mac 上核不了。** 整个库只有一个 `libstbl.so`，`model.cu` 是一个大编译单元，`gdec_store.cu` 包在它末尾的匿名命名空间里（`model.cu:336-341`），所以里面所有函数都是内部链接，GCC 可以随意内联、合并、克隆。有四个地方可能让 GCC 生成不同的机器码，可能性从高到低：

| 机制 | 触发点 | 可能变的受保护函数 |
|---|---|---|
| IPA-ICF（GCC -O2 默认开的同码合并） | `kc11_take3 == gdec_take3`、`kc11_versus_cpu == gdec_versus_cpu`，两对都逐 token 相同；take3 合并后 `kc11_take == gdec_take` 也跟着相同 | `gdec_uring_loop`（原来把只有一个调用者的 take 内联进来；合并后 take 有两个调用者）、`gdec_cache_check`（versus_cpu 同理） |
| "只被调用一次"的内联 | `gdec.cu` 的 `launch7`：调用者从 1 个变成 3 个 | `stbl_gdec_launch7`（开关关时 P7 落槽的发核入口，在热路径上） |
| 同上 | `gdec_cpu_busy`：调用点从 1 个变成 2 个（`gdec_reader.cuh:455` 被包含两次） | `gdec_uring_loop` |
| 新增的直接调用 | `#define gdec_worker [](…){ gdec_worker(…); }`（`kc11_reader.cuh:78`）：原来只通过函数指针调用，现在多了一个直接调用者 | `gdec_worker`（可能被拆成外壳加克隆，11-26 有先例） |
| 编译单元变大 | `model.cu`、`p7c.cu`、`gdec.cu` 都加了代码，GCC 的内联预算会跟着变（11-24 有先例，当时改的是 `DsRecipe::meta`、`ds_weights`） | DeepSeek / Hy4 / GLM 三组的所有受保护函数 |

还有一批函数源码改了，机器码必然不同，好在都只在载入期跑，要列进例外表：`gdec_xopen`（`:468`，改成 `new GdecAllocation`）、`gdec_p7_open`（`:558-559,587`）、`gdec_open`（`:1299`）、`gdec_close`（`:1466`）、`uring_open`（`io_uring.cu:623`）、`GlmRecipe::load`（`load.cu:323`）、`stbl_p7c_decide`（`p7c.cu:264-265`）。`stbl_kc10_p7c`（`p7c.cu:604`）是测试入口，也改了。

`glm_expert_batch_p7` 是从 `batch_p7.cuh` 第一次包含得到的，文本和原来逐字相同。第二份 `glm_expert_batch_10` 调的 GEMV 不一样，不会被合并。它们共用的 `std::vector<…>::push_back` 这类模板实例，基线里已经被 `glm_expert_batch` 用过，本来就不止一个调用者，风险低，但仍要比对。

**结构体：没看出问题。** `GdecStore`、`GdecEnt`、`Uring::Buf`、`GdecBuf`、`ExpertOp`、`ExpertLayout` 的定义都没动。新状态放在派生类 `GdecAllocation final : GdecStore` 末尾，是一个 `unique_ptr<Kc11Store>`（`gdec_store.cu:166-170`）。所有 `GdecStore` 都由 `gdec_xopen` 用 `new GdecAllocation` 分配，库里只有这一处分配、一处释放，所以 `static_cast` 向下转型是安全的。要说明的是，`p7_ecap` 字段在 kc10 下换了含义：原来是 P7 的转义容量，现在是 side 段（每个 tile 的修正记录）的容量。`gdec_close` 打的统计日志仍按 P7 的含义标注，只是标签不对。

**DeepSeek / Hy4：** 它们和 GLM 用的是同一个库，这些文件全都编进去了，所以机器码比较必须覆盖三组。运行期影响：没有新的全局对象或静态初始化。`p7c.cu` 新加的 `g_layout10` 是零初始化的 int，但会让后面几个全局变量的地址往后挪。每次载入都会多读一次环境变量 `STBL_P7C_LAYOUT`（`p7c.cu:264`）。如果这个变量设成 10 时去载入 DeepSeek / Hy4，`gdec_p7_open` 会拒绝载入并报 "requires a GLM x64 store"，属于开关开时才有的行为。

## 2. 正确性

| 项 | 结论 | 依据 |
|---|---|---|
| 分片乱序、多 stream 并发、同一片重试时每个字节只有一个写者 | 没看出问题 | `kc11_group`（`p7c.cu:623-670`）：codes / 目录归各自的 tile；每行 base 只由该 8 行组里 kb=0 的 tile 的 lane%4==0 写；base 后的对齐填充只由 tile 0 写；末尾 8 个零字节只由最后一个 tile 的 lane 0–7 写；各组 side 区间是 `[prefix[g], prefix[g+1])`，彼此首尾相接、互不重叠；尺度只由每段第一片的伴随复制写（`expert_store.cu:86-89`）。写入完全由数据决定，同一片重做一遍写出的字节相同。两段 `__syncthreads` 之间对共享内存 `sizes[]` 的读写不会跨组串扰 |
| 侧带前缀与容量检查 | 没看出问题 | 载入时：长度、manifest / 文件名 / 内容三个 CRC、首个前缀为 0、前缀单调、每组增量 ≤ 1024（`gdec_store.cu:506-528`）。设备上：每组末尾的前缀必须等于实际长度之和，否则 trap（`p7c.cu:646`）。`cap` 取全部专家的最大值，所以 `:643` 那条检查按构造永远不会触发 |
| 片边界不在 8 行组或 tile 边界上 | 默认配置下没看出问题；改片大小时会崩 | 载入时要求 `ent::kPiece % (8k) == 0`（`:497`），P7 原有检查要求段长是片长的整数倍、行数是 128 的倍数（`:577`）。gate 每片 512 行、down 每片 1024 行都是推出来的，不是写死的。别的形状要么在载入时被拒，要么被 `stbl_kc11_pack` 的参数检查拦下。但如果设了 `STBL_PF_PIECE`（`engine_load.cu:331`，粒度是 KiB），预取片可能不满足 8k / 8192 对齐，这时会在 reader 线程里 `gdec_fail`，进程 `terminate`，而不是在载入阶段拒绝 |
| 最后一片不满 | 不会出现 | 段长是片长的整数倍时，`expert_pieces` 不会切出短片 |
| MTP 草稿头 | 没看出问题 | 草稿头走 `d->moe.xop = m->p7_xop`（`mtp.cu:221`），用的是同一张 x64 段表。kc10 和 P7 一样，假设所有组的形状都一样，"以第一组为准" |
| trap 之后 | 没看出静默继续；报错不清楚 | 粘滞错误会让 `cudaEventQuery` 失败，接着 `gdec_done(ok=false)`、`uring_done(false)`（`gdec_reader.cuh:375-387`），主线程拿到失败。之后任何核都跑不成功，不可能用半写的槽算出结果。但日志里只有通用的 launch failure，看不出是 kc10 的索引不一致 |
| base ≤ 64 | 主机核了，设备信任主机 | `gdec_store.cu:512-514` 在载入时逐行检查；转换工具的窗口取 0–8，乘 8 后最大 64。设备端的 SWAR（一个 32 位寄存器里并行处理四个字节）只在 base ≤ 64 时不进位，这一点我核过 |
| 索引和模型不匹配 | 必然会被拦下 | manifest 里有 `index_crc32c`，而 index.bin 记着每片官方字节的 CRC。重转 x64 或换检查点时 manifest 的 CRC 会变，载入时拒绝（`:505`）。退一步，就算 CRC 碰巧相同：任一行 base 怎么取，编码都是无损的（我核过 `u+base` 只可能在 bit 6 上和原字节不同）；而每组前缀和实际长度对不上时会 trap |
| 生产 GEMV 和测试入口 | 没看出问题 | 两者都走 `kc10_dispatch<false>`，再到 `kc10_launch<false>`（`p7c.cu:605,619`）；`kc10_words` 是 `__forceinline__`，新加的 `k_kc11_back` 也用它，但不会改变它在 GEMV 核里的内联。生产调用固定 round_out=1、`m->st`，和 P7 一样 |
| cache check、回滚、预取取消、槽淘汰后复用 | 没看出悬垂或重复释放 | 槽里没有逐槽的描述符；索引对整个 store 只读、常驻，`gdec_close` 时由 unique_ptr 释放一次（reader 已经停了，`cudaFree` 会隐式同步）。槽的复用和放弃照旧由 `job->inflight` 和 event 管 |
| 线程间共享 | 没看出数据竞争 | 索引和 `p7_ecap` 在 reader 线程创建之前就写好了（`engine_load.cu:102` 早于 `:385`），之后只读；新加的计数只在 reader 线程里改 |
| prefill / MTP 走到新 GEMV | 源码上走到了；测试没覆盖 prefill | prefill 走 `xo.batch`（`prefill_pass.cu:287`），层的 `xop` 已在 `gdec_store.cu:543-547` 换成 kc10 版本；见第 5 节 |
| 原始片（x64 里原样存放的 FP8 片） | 有条件的隐患 | `kc11_land` 直接拿 `stbl_gdec_devptr(bf.stage)`，不检查是否为空（`kc11_reader.cuh:19-21`）。拿不到设备地址时，pack 会收到空指针，返回参数错误，接着 `terminate`。原 P7 是在 CPU 上编码再复制进去，不需要 stage 能被 GPU 寻址 |
| `STBL_GDEC=0` 加 layout 10 | 能跑，但文档和代码不一致，也没测 | 代码只要求开 P7（`:558`），不要求 GPU 解码。这时所有片都走 CPU 解码，pack 用的 `g.sms` 为 0，会铺满 256 个 block。ROUND11 第 28 行写的却是"要求 GPU decode" |

## 3. 开箱即用与通用性

- **和 manifest / 身份核对的关系：没看出问题。** 脚本先核 `stbl-entx 1 / x64` 和 index.bin 的 CRC，再逐片核官方 FP8 的 CRC（`kc10_index.py:25-58`）。不改 manifest，也不改 x64 文件。
- **原子性和并发：每层文件是原子替换的，但缺一次目录 fsync。** 引擎只在载入时读一次索引，脚本和正在跑的引擎同时进行不影响正确性。只是脚本要单线程读完全部专家（约 288 × 3 × 8 MiB × 42 层，约 0.3 TB）并逐矩阵算索引，会占 SSD 带宽和页缓存，不能和计速任务同时跑。进程如果被 kill -9 或 OOM（内存耗尽）杀掉，`finally` 不会执行，会留下 `L*.ent.kc10.xxxx` 临时文件。引擎不遍历目录，所以无害，但会占盘。
- **权限：有问题**（见结论第 3 条）。
- **目录只读：有问题。** 脚本只能写进 x64 目录本身，引擎也只认 `s.paths[f] + ".kc10"`（`gdec_store.cu:499`），没有别的放法。
- **开关开而索引不在：** 载入时明确报错并提示去跑 `kc10_index.py`（`:500`）。不会静默退回旧格式，但也不会自动生成，不算开箱即用。
- **写死的常数：生产路径没看出问题。** rows、K、专家数、片长都从段表和 `ent::kPiece` 读取；128 和 1024 是格式本身定义的。脚本里 `piece = 2 << 20`（`kc10_index.py:33`）写死了，和 `ent::kPiece` 相同，引擎会用文件长度把关。`round11.py` 里也写死了 2 MiB，测试代码可以接受。
- **内存账：自动定槽数时没看出问题，固定槽数时有问题。** 索引在定槽数之前就 `cudaMalloc` 了（`gdec_store.cu:495`），而槽数按 `MemAvailable` 计算（`engine_load.cu:136-160`），在 GB10 上这笔分配会自动从缓存里扣掉。但如果 `stbl_open` 传入固定的 `expert_slots`，或者设了 `STBL_CACHE_MAX_GIB`，索引（42–43 层 × 5.63 MiB，约 0.24 GiB）就是额外占用。

## 4. 性能隐患（只指出，不估收益）

1. **两段式的额外流量。** 每个 GPU 路由片要多写再读 2 MiB 的 FP8 暂存，暂存在 `cudaMallocHost` 分配的映射页锁定内存里（`gdec_reader.cuh:144`）。按 ROUND11 自己给的 516–2,808 片 / forward 作上限，每个 forward 最多多出 2–11 GiB 的逻辑流量。实际只算 GPU 路由的那部分片，具体比例要看事件计数。微基准用的也是映射暂存，这一点和生产一致。但微基准一次只测一片、紧接着 pack，暂存能命中 L2；生产是 64 片解完才 pack，命不中 L2。
2. **完成 event 记得太晚。** 见结论第 6 条（`kc11_reader.cuh:49-55`）。pack 在同一条流上串行，单个 pack 最多只用 `g.sms` 个 block。
3. **发核次数。** 每批多出最多 64 次 pack 发射，都由 reader 线程（也负责 io_uring 收发）来发，会挤占它处理 io_uring 的时间。
4. **争 SM 和带宽。** pack 在低优先级流上，但低优先级不能抢占已经在跑的 block。GPU 已有 97% 的时间在忙，pack 要等 SM 空出来，落槽延迟会变长；pack 的读写又会和主流的 GEMV 争内存带宽。CPU 路径上的 pack 在 `bf.st` 上，和原 P7 一样。
5. **路由模型没算 pack。** 决定"这一片交给 GPU 还是 CPU"的路由（`stbl_gdec_route4`）用的是自检时只测熵解码得出的 `t_g1 / t_gp`，没把 pack 的耗时算进去，所以 GPU 路由的代价被低估。
6. **pack 的 block 数没调过。** 生产用 `g.sms`，即熵解码自检选出来的 SM 数；微基准的 kc11 臂用整机 SM 数，x64 臂固定 8 个，两者都不是生产配置。
7. **新的同步点。** 非调试路径上没有新加的 event 同步、stream 同步或主机等待。每片一次的 `cudaGetLastError` 不会同步。调试回读（`stbl_kc11_back`）每片做一次 `cudaDeviceSynchronize` 加 `cudaMalloc` / `cudaFree`，只在 cache check 时发生。

## 5. 测试够不够

`round11.py` 覆盖到的：16 个真实矩阵加 edge 矩阵的乱序、双 stream 落槽；毒化槽（预先填满标记字节）和越界哨兵；逐片回读和官方字节对拍；x64 到 kc10、x64 到 P7 两种落槽和各自编码器逐字节一致；生产入口在 40 个 GEMV 格上的时间。

覆盖不到的：
- 引擎内的整条路径：`gdec_kc11_open` 解析索引文件、`gdec_reader_for` 选 reader、`kc11_launch` 一批最多 64 片、overlap 的 SM 上限、HOLD、CPU 和 GPU 混合落同一个矩阵。这些只靠 ROUND11 里手动的那条引擎命令。
- layer-wise prefill：命令里的提示词太短，跑不到。
- MTP：命令里没确认草稿头开着、有接受率。
- 淘汰和槽复用、预取放弃：32 个 token 太少，缓存转不起来。
- 负向用例：索引过时、缺文件、权限不对、设备 trap，这些在载入时和运行时的表现都没测。
- 原始片路径：GLM 的 x64 目录里有没有这种片未知，`n_p7_raw` 可能是 0。
- `STBL_GDEC=0` 加 layout 10 的组合。
- 关开关时机器码不变：只在 macOS clang 上做过。
- `kc10_index.py`：没在真实的 x64 目录上跑过。
- 在 GPU 已满载时的落槽延迟和对主流的拖慢。

## 6. ROUND11 自己承认没做或没测的事项

| # | 事项 | 出处（ROUND11.md 行） |
|---|---|---|
| 1 | 整轮没在 Spark（DGX Spark，跑引擎的机器）上验收；落槽时间是预测 | 3 |
| 2 | nvcc 编译、真实字节、token、并发、墙钟收益都要等 Spark | 107 |
| 3 | 关开关的机器码只在 macOS clang 上比过，覆盖不到 GCC、nvcc、SASS（GPU 机器指令） | 105 |
| 4 | up 投影和全模型的最大 side 没测；0.90343 是假设 up 和 gate 一样算出来的 | 55 |
| 5 | 旧 P7 单片 pack 的 45–110 µs 没有实测支撑 | 67 |
| 6 | kc10 每片 30–70 µs、生产 GEMV 各格时间都是预测 | 67, 69 |
| 7 | 融合落槽没做，交付的是两段式 | 71 |
| 8 | 每片一次 pack 发射，没批量 | 43 |
| 9 | 16.5 / 15.5 ms/token 是回放估算；实际落槽片数要按事件计数；侧流变长和主流争带宽要靠 CUPTI（CUDA 时间线分析接口）补测 | 73 |
| 10 | 微基准一次只测一片、没有并行的 GEMV | 59 |
| 11 | 换模型要重建索引；超出容量的专家不能降级存成旧格式（设计如此） | 48 |
| 12 | 调试回读会同步设备，不能用来比吞吐 | 28 |

---

## 上机验收必须加的核对（给包装任务的人）

1. **机器码比较**：用 fn_cmp（`scripts/lossless/merge-tasks/stblarge-merge-fncmp-1124/` 那一套），基准是 `dc3a144`，不是 `42b3d47`。三组（main / Hy4 / GLM）都要比，受保护名单按原规则。重点盯这几个符号：`gdec_uring_loop`、`gdec_cache_check`、`gdec_take`、`gdec_take3`、`gdec_versus_cpu`、`gdec_worker`、`gdec_cpu_busy`、`gdec_land`、`gdec_launch`、`gdec_p7_back`、`gdec_start`、`stbl_gdec_launch7`、`stbl_gdec_launch`、`stbl_gemv_fp8b_cols_p7c`、`glm_expert_batch_p7`、`glm_expert_gemv_p7`。另外查 `nm` 里 `kc11_take*`、`kc11_versus_cpu` 是不是不见了：不见了就说明被同码合并了。所有已有核的 SASS 必须不变；只在新树里出现的核只允许是 `k_kc10_cols` 的 6 个实例加 `k_kc11_pack`、`k_kc11_back`。约 30–45 min。
2. **索引**：先只跑一层，测时长、看文件权限（必须是跑引擎的用户能读）、看 `index.log`。全量估计 0.5–1 h，跑的时候 SSD 上不能有计速任务。
3. **负向载入**（各 1–3 min）：缺一层的 `.kc10`、拷一份 x64 目录改一字节 manifest、设 `STBL_GDEC=0`、对非 GLM 模型设 `STBL_P7C_LAYOUT=10`。每种都要确认报的是明确的错，不能崩溃也不能静默退回。
4. **引擎逐 token 一致（0 对 10，cache check 开）**：至少三条提示词，其中一条 ≥ 300 token 以触发 layer-wise prefill 并跨过 `STBL_PF_SUB=256`。日志要确认 MTP 开着、有接受率。生成长度要够让缓存发生淘汰（可以小设 `STBL_CACHE_MAX_GIB` 逼它淘汰）。核对：token ID 完全相同、`cc_bad = 0`、日志里 GPU 路由片数 `n_p7_gpu`、CPU pack 片数 `n_p7_pack`、原始片数 `n_p7_raw` 都大于 0（原始片为 0 时注明这条路径没覆盖到）、没有 `terminate`。约 1–1.5 h。
5. **定内存预算的 A/B**：两组的 `slots × slot + 索引` 要相等，不能只让 slots 相等。日志要记下实际槽数和索引字节。
6. **CUPTI 计时**：除了 ms/token，还要分开报：熵解码核和 pack 核各自的时间、需求片从读完到落槽的直方图（`gdec_h` 的各段，0 对 10）、reader 线程的 CPU 占用、主流 GEMV 在 pack 同时运行期间的时间。两份 512 token 样本交错跑，约 1–2 h。
7. **trap 演练**：单独开一个进程跑微基准，给 pack 喂一份错的 meta，确认返回非零错误码、进程按出错退出码结束。不在引擎里演练。

上机总时长约 3.5–6 h；机器码比较那一步不用 GPU，可以最先跑。

## 建议改法（只说要求）

1. 第二份 reader 里和原函数逐 token 相同的函数（take3 / take / versus_cpu）不能和原函数被同码合并。要么只给第二份加 GCC 的 `no_icf` 属性（第一次包含时这个属性要展开为空，保证原函数的预处理文本不变），要么让第二份的内容和原函数不同。然后以 fn_cmp 的结果为准。
2. `gdec_cpu_busy`、`gdec_worker` 这种"基线里只有一个调用者"的辅助函数，第二份 reader 要用自己的副本，让原函数的调用者数保持不变。
3. 测试导出（`stbl_kc11_test_pack7 / test_x64`）不能放在 `gdec.cu` 里调 `launch7`。要么挪到测试自己的编译单元，要么改调对外的 `stbl_gdec_launch7`。
4. `kc11_launch` 每片 pack 完紧接着记这一片的尺度复制和完成 event。另外考虑一次发核就 pack 完一整批的片。
5. 落槽出错时不要在 reader 线程里抛异常：要么像原来一样退回 CPU 路径或让这一片失败，要么至少先记下 kc10 的出错原因，再让主线程报错。设备上的一致性检查最好先写一个错误标志，主机检查到再报，而不是只靠 trap。
6. `kc11_land` 对 `stbl_gdec_devptr` 拿不到地址的情况要有退路，或者在载入时就拒绝。载入时还要检查所有可能出现的片大小（含 `STBL_PF_PIECE`）是否满足 8k 和 8192 对齐。
7. `STBL_P7C_LAYOUT` 只接受未设、0、10 三种值，别的值一律报错。文档和代码对 `STBL_GDEC` 的要求要统一。
8. 索引文件的权限按 umask 来，和 x64 目录里其他文件一致；改名之后要 fsync 目录。索引的生成要能被自动触发（比如并进 x64 转换，或者第一次载入时自动生成），并且允许另指一个可写目录。
9. 0/10 的 A/B 按总内存预算对齐，不按槽数对齐。
