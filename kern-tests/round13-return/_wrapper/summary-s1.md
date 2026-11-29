# stblarge-kc13-s1-1129 结果（2026-11-29T13:31:55-0800）

kc10 接进引擎（b3453bf，基线 dc3a144）的第一阶段：机器码闸 + 核级落槽与生产入口 GEMV。读法见 run.py 文件头（事前写定）。µs = 每次发射。
它的 round11：rc 0、146.8 s；结果目录 /home/sparky/workspace/stblarge-kc13-s1-1129/tree/round13-results/20261129-132914/kernel。

## 结论

- **第一阶段：通过**。
- ② 机器码闸：没过，主会话裁定放行（G1 True、G2 True、G3 False）。
- ③ L1 落槽逐字节：全过
- ③ L2 生产入口 GEMV 逐位（40 项）：全过
- ③ L3 设备 trap 反例：在（trap.log 有标记）

## ② 机器码闸（步 1）

- cmp_build：V0 DIFFER（整段 .text 必然不同，只报）
- G1 受保护 275 个（含发核包装 153 个与 HOT 24 个）；代码不同的：无
- HOT：gdec_take3 same；gdec_take same；gdec_versus_cpu same；gdec_bufs same；gdec_pump same；gdec_done same；gdec_cache_check same；gdec_uring_loop same；gdec_worker same；gdec_cpu_busy same；gdec_land same；gdec_launch same；gdec_start same；gdec_p7_back same；stbl_gdec_launch7 same；stbl_gdec_launch same；glm_expert_batch_p7 same；glm_expert_gemv_p7 same；stbl_gemv_fp8b_cols_p7c same；uring_next same；uring_done same；io_piece same；trace_ev same；cache_check same
- G2 核（cmp_build）：372 / 380 个，不同 0；只在 B 且在 --new-kernel 名单里的 8 个：通过；只在 B 的核 {'k_kc10_cols': 6, 'k_kc11_pack': 1, 'k_kc11_back': 1}；原核两边在 {'k_fp8b_p7c_colsILi1ELi0E': [True, True], 'k_fp8b_mmad_colsILi1E': [True, True]}
- G3 名单外：['代码变：__cudaUnregisterBinaryUtil']
- 名单内：代码变（名单内）：['DsRecipe::meta', '__sti____cudaRegisterAll', 'ds_weights', 'void std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >::_M_construct<char*>']；只在 B（名单内）：['__device_stub__ZN<id>11k_kc11_backENS_5P7MatEPhijj', '__device_stub__ZN<id>11k_kc11_packEPKhPhS1_N4kc106LayoutEiijjj', '__gnu_cxx::__enable_if<std::__is_random_access_iter<kc13::GdecWork*, std::iterator_traits<kc13::GdecWork*>::iterator_category>::__value, std::_Deque_iterator<kc13::GdecWork, kc13::GdecWork&, kc13::GdecWork*> >::__type std::__copy_move_a1<true, kc13::GdecWork*, kc13::GdecWork>', '__gnu_cxx::__enable_if<std::__is_random_access_iter<kc13::GdecWork*, std::iterator_traits<kc13::GdecWork*>::iterator_category>::__value, std::_Deque_iterator<kc13::GdecWork, kc13::GdecWork&, kc13::GdecWork*> >::__type std::__copy_move_backward_a1<true, kc13::GdecWork*, kc13::GdecWork>', '__gnu_cxx::__enable_if<std::__is_random_access_iter<unsigned long*, std::iterator_traits<unsigned long*>::iterator_category>::__value, std::_Deque_iterator<unsigned long, unsigned long&, unsigned long*> >::__type std::__copy_move_a1<true, unsigned long*, unsigned long>', '__gnu_cxx::__enable_if<std::__is_random_access_iter<unsigned long*, std::iterator_traits<unsigned long*>::iterator_category>::__value, std::_Deque_iterator<unsigned long, unsigned long&, unsigned long*> >::__type std::__copy_move_backward_a1<true, unsigned long*, unsigned long>', 'gdec_reader_for', 'glm_expert_batch_10', 'glm_expert_gemv_10', 'int kc10_dispatch<false>', 'int kc10_dispatch<true>', 'k_kc11_back'] …；只在 A（库模板实例）：[]；布局（只差地址，不计）：['bw_probe', 'dslot_alloc', 'fp8b_dec', 'libcudart_static_0e26f8b6ad65a6ac108673730de43f628fb25dde', 'libcudart_static_10dac524d435aadb0bb1119bd5c2fe1ba79a73e8', 'libcudart_static_131de3d22801e6f51aef26f7f5b515a2888ba816', 'libcudart_static_5c0fad71aca78682d184d5aa16f443bac9d9cafa', 'libcudart_static_84455ef645bd64118bdb5d7187c33a7e3780ec53', 'libcudart_static_9068284ac9e284ca7803061182f13214c6829713', 'libcudart_static_af8378cefa168ec3238f4713bbf80b38355065cd', 'stbl_gdec_awake_role', 'stbl_gdec_awake_wait'] …
- --allow 七个的代码一列：{'gdec_decide': 'differ', 'gdec_p7_open': 'differ', 'gdec_open': 'differ', 'gdec_close': 'differ', 'load': 'differ', 'uring_open': 'differ', 'GlmRecipe::load': 'differ'}
- 只报 H6：相同——model.cu 的全局变量布局 .tbss（从段锚点起 0 / 0 个符号）：相同；model.cu 的全局变量布局 .tdata（从段锚点起 0 / 0 个符号）：相同；model.cu 的全局变量布局 .data（从段锚点起 0 / 0 个符号）：相同；model.cu 的全局变量布局 .bss（从段锚点起 5 / 5 个符号）：相同；.data.rel.ro（只报告）：101 / 103 个符号；只在 B 2 个、只在 A 0 个、位移的 68 个
- 只报 同码合并检查（nm 里在 = 没被合并）：{'kc11_take3': False, 'kc11_take': False, 'kc11_versus_cpu': False, 'kc11_cpu_busy': False, 'kc11_worker': False}
- 只报 pdl_on / kc10_pdl_enabled 段数（A, B）：{'pdl_on': [28, 28], 'kc10_pdl_enabled': [0, 0]}；两个新对象定义的函数 88 个；model.cu 末尾适配函数有符号的 15 / 15

## ③ 每片落槽（2 MiB，32 片中位数的中位数，µs）

| 矩阵 | FP8→kc10 | FP8→P7 | x64→kc10 | x64→P7 fused | kc10 ÷ P7 | x64_kc11 − x64_p7 中位 | kc10 对预测 | P7 对预测 |
|---|---|---|---|---|---|---|---|---|
| gate | 22.4 | 44.9 | 196.5 | 161.6 | 0.498 | 34.8 | 低于下限（30～65） | 低于下限（45～110） |
| down | 22.4 | 44.9 | 195.5 | 163.7 | 0.498 | 32.7 | 低于下限（30～70） | 低于下限（45～110） |

## ③ 生产入口 GEMV（H，µs）

| 格 | 生产入口 kc11 | kc10 测试臂 | 生产 ÷ kc10 | 原 P7C | 生产 ÷ P7C | 逐位 ro1 / ro0 | 对 ROUND11 预测 |
|---|---|---|---|---|---|---|---|
| gate n8 c1 | 270.2 | 264.2 | 1.023 | 387.1 | 0.698 | ✓ / ✓ | 区间内（265～275） |
| gate n8 c2 | 269.6 | 264.1 | 1.021 | 389.1 | 0.693 | ✓ / ✓ | 区间内（265～275） |
| gate n8 c4 | 270.3 | 265.0 | 1.020 | 389.0 | 0.695 | ✓ / ✓ | 区间内（265～275） |
| gate n8 c8 | 268.3 | 264.2 | 1.016 | 386.9 | 0.694 | ✓ / ✓ | 区间内（265～275） |
| gate n1 c1 | 37.7 | 36.9 | 1.023 | 56.2 | 0.672 | ✓ / ✓ | 区间内（37～39） |
| gate n1 c2 | 37.7 | 36.9 | 1.023 | 56.2 | 0.671 | ✓ / ✓ | 区间内（37～39） |
| gate n1 c4 | 37.7 | 37.7 | 1.001 | 57.2 | 0.660 | ✓ / ✓ | 区间内（37～39） |
| gate n1 c8 | 38.8 | 38.7 | 1.001 | 57.2 | 0.678 | ✓ / ✓ | 区间内（37～39） |
| down n8 c1 | 265.0 | 266.1 | 0.996 | 379.9 | 0.698 | ✓ / ✓ | 区间内（265～266） |
| down n8 c2 | 264.1 | 264.9 | 0.997 | 377.7 | 0.699 | ✓ / ✓ | 低于下限（265～266） |
| down n8 c4 | 264.1 | 265.2 | 0.996 | 376.8 | 0.701 | ✓ / ✓ | 低于下限（265～266） |
| down n8 c8 | 264.3 | 265.2 | 0.997 | 376.7 | 0.702 | ✓ / ✓ | 低于下限（265～266） |
| down n1 c1 | 36.7 | 37.0 | 0.992 | 54.1 | 0.678 | ✓ / ✓ | 低于下限（37～39） |
| down n1 c2 | 36.7 | 37.7 | 0.975 | 54.5 | 0.674 | ✓ / ✓ | 低于下限（37～39） |
| down n1 c4 | 36.7 | 36.9 | 0.997 | 54.1 | 0.678 | ✓ / ✓ | 低于下限（37～39） |
| down n1 c8 | 36.7 | 36.9 | 0.997 | 55.1 | 0.666 | ✓ / ✓ | 低于下限（37～39） |

只报：其余臂逐位全过 {'kc10': True, 'kc10_raw': True, 'kc9_direct': True, 'kc9_shared': True}；基线核对（FP8 对 P7C、纯读校验和）不过的 无。

## 设备实例的资源（它的 make.log 的 ptxas -v、kc11.sass）

| 实例 | 寄存器 | 静态 smem B | stack B | spill 存 / 取 B | SASS LDL / STL |
|---|---|---|---|---|---|
| k_kc10_cols<kc10,0> | 46 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc10_cols<kc10,16> | 40 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc10_cols<kc10,32> | 40 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc10_cols<raw,0> | 48 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc10_cols<raw,16> | 42 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc10_cols<raw,32> | 42 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc11_back | 32 | None | 0 | 0 / 0 | 0 / 0 |
| k_kc11_pack | 40 | 32 | 0 | 0 / 0 | 0 / 0 |

GPU 遥测（它的 nvsmi.csv，100 ms）：SM 时钟 {'n': 198, 'min': 2398.0, 'p05': 2431.0, 'p50': 2489.0, 'p95': 2502.0, 'max': 2509.0, 'mean': 2478.91}；功耗 {'n': 198, 'min': 12.76, 'p05': 13.03, 'p50': 28.22, 'p95': 30.51, 'max': 30.62, 'mean': 25.49}；降速计数增量 {'SW Power Capping': 26517, 'Sync Boost': 0, 'SW Thermal Slowdown': 0, 'HW Thermal Slowdown': 0, 'HW Power Braking': 0}
