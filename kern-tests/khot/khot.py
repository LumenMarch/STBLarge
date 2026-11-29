"""stblarge-khot-1129 的 GPU 程序（~/venvs/stblarge 的 python：numpy + ctypes，不用 torch）。判读线在 run.py 文件头；本程序只出数（json + 文本行）。

  hy4 --lib L --rd R --kh K --res D --out J    Hy4 常驻核 k_gemv_wv_f12（stbl_gemv_wv_f12，NC = 1 / 2 / 4 / 8）对只读臂 kc_rd_wv12（= chk2 的 kcread.cu）。
        矩阵：常驻打包目录 D 的 res.manifest 里每种形状的第一个矩阵（= chk 步 2b 的取法；含 o_proj 3072 × 16384、linear_gate 16384 × 3072、
        q_b_proj 16384 × 1024），res.bin 原样字节放设备内存（引擎的常驻权重也在设备内存）。x = 8 列 BF16 值的正态数（xs = k），y = 8 × rows。
  glm --lib L --p7 H --kh K --ckpt C --out J   GLM 的 7 位缓存专家核 stbl_gemv_fp8b_cols_p7c 对普通 FP8 专家核 stbl_gemv_fp8b_cols（dot 1、STBL_FP8B_DEC
        默认 2 = k_fp8b_mmad_cols<1>：7 位核照它原样，只换暂存那一步）。矩阵：第 3 / 11 / 19 / 28 / 36 / 44 层里随机 8 个专家的 gate_proj（2048 × 4096）
        与 8 个的 down_proj（4096 × 2048）（种子 1129），官方分片原样字节；FP8 槽 = 码 + 块尺度紧接（= 引擎槽的段），7 位区 = p7c::lay（stbl_p7c_lay）
        里用 libp7host（dc3a144 的 core/p7_format.h 参考编码器，格式 1）编进去、CPU 解回逐字节核过，尺度放进它的伴随段；同形状的 8 个槽 / 区背靠背
        放一块设备内存（= 缓存里连着的槽）。转义上限 ecap = 这 8 个里的最多转义数 + 64，stbl_p7c_shape 登记。x = 8 列 QA128（stbl_act_quant_b128 由
        randn × exp(0.7 randn) 量化，= p7 kbench 的做法；8 个矩阵共用同一组 8 列，= 解码时 1 个位置的情形）。
四种冲法（kh_pre 的 mode；每次计时前一次）：C = 普通读 96 MiB（旧测法：x 冷）；W = 普通写 96 MiB（GLM 旧 kbench 的 flush.fill_(1.0)）；
  H = 普通读 96 MiB 后把输入向量从原件重写一遍（权重冷、输入热：引擎里 x 是上一个核刚写出的）；E = __ldcs 读 96 MiB（kspread 的冲法；小矩阵的权重
  可能留在 L2，只报）。每遍里四种冲法轮换先后；每（冲法, 格）先暖 3 次，再 21 次、臂逐次反序；5 遍各取中位，报中位的中位（µs / 次发射）。
核对（测之前）：hy4——只读臂校验和对 CPU、各 NC 的前 c 列与 NC 8 的前 c 列逐位相同；glm——7 位核对 FP8 核逐位相同（每格的 n、列数）、
  7 位区 CPU 解回 == 原码、纯读臂的校验和对 CPU。不过的格不测。本程序不删任何文件、不改任何设置。"""
import argparse
import ctypes
from functools import partial
import json
import os
import random
import struct
import sys
import time

import numpy as np

P, I, U64, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t
PASSES, REPS, WARM = 5, 21, 3
MODES = ("C", "W", "H", "E")
MODE_ID = {"C": 1, "W": 2, "H": 1, "E": 3}
KH = None


def say(s):
    print(s, flush=True)


def med(xs):
    s = sorted(x for x in xs if isinstance(x, (int, float)))
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2 if s else None


def bf16(a):
    u = a.view(np.uint32)
    u[:] = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return a


def setup_kh(path):
    global KH
    KH = ctypes.CDLL(path)
    KH.kh_err.restype = ctypes.c_char_p
    KH.kh_init.restype = I
    KH.kh_dev.argtypes, KH.kh_dev.restype = [U64], U64
    KH.kh_h2d.argtypes, KH.kh_h2d.restype = [U64, P, U64], I
    KH.kh_d2h.argtypes, KH.kh_d2h.restype = [P, U64, U64], I
    KH.kh_d2d.argtypes, KH.kh_d2d.restype = [U64, U64, U64], I
    KH.kh_sync.restype = I
    KH.kh_pre.argtypes, KH.kh_pre.restype = [I, U64, U64, U64], None
    KH.kh_post.restype = ctypes.c_float
    KH.kh_read.argtypes, KH.kh_read.restype = [U64, U64], I
    KH.kh_read_reset.restype = None
    KH.kh_read_sum.restype = ctypes.c_uint32
    if not KH.kh_init():
        raise SystemExit(f"kh_init：{KH.kh_err().decode()}")


def up(a, n=256):
    return (a + n - 1) // n * n


def dev_put(arr):
    arr = np.ascontiguousarray(arr)
    d = KH.kh_dev(arr.nbytes)
    if not d or not KH.kh_h2d(d, arr.ctypes.data, arr.nbytes):
        raise SystemExit(f"设备内存：{KH.kh_err().decode()}")
    return d


def timing(cells, out):
    """cells: {格名: {"arms": {臂: 无参发射函数（返回真 = 发射成功）}, "x": (dst, src, 字节) 或 None, "pre_arm": {臂: 在 kh_pre 之前做的事}}}。
    out[格名][冲法][臂] = [每遍中位 µs]。"""
    names = list(cells)
    for p in range(PASSES):
        order = list(MODES[p % 4:] + MODES[:p % 4])
        for mode in order:
            for cn in names:
                c = cells[cn]
                arms = list(c["arms"]) if p % 2 == 0 else list(c["arms"])[::-1]
                if mode != "H":
                    arms = [arm for arm in arms if arm not in c.get("h_only", ())]
                if not arms:
                    continue
                dst, src, nb = c["x"] if mode == "H" and c.get("x") else (0, 0, 0)

                def one(arm):
                    if arm in c.get("pre_arm", {}):
                        c["pre_arm"][arm]()
                    KH.kh_pre(MODE_ID[mode], dst, src, nb)
                    ok = c["arms"][arm]()
                    t = KH.kh_post()
                    if c.get("strict") and not (ok and t > 0):
                        raise RuntimeError(f"{cn} {mode} {arm} 计时失败 {KH.kh_err()}")
                    return t * 1e3 if ok and t > 0 else None
                if p == 0:
                    for arm in arms:
                        for _ in range(WARM):
                            one(arm)
                got = {a: [] for a in arms}
                for r in range(REPS):
                    for arm in (arms if r % 2 == 0 else arms[::-1]):
                        t = one(arm)
                        if t is not None:
                            got[arm].append(t)
                for arm in arms:
                    out.setdefault(cn, {}).setdefault(mode, {}).setdefault(arm, []).append(med(got[arm]))
        say(f"第 {p + 1} / {PASSES} 遍测完")


def summarize(raw):
    return {cn: {m: {a: {"pass_us": v, "median_us": round(med(v), 3) if med(v) else None} for a, v in ms.items()} for m, ms in modes.items()}
            for cn, modes in raw.items()}


# ================================================================ Hy4 常驻核
def cmd_hy4(a):
    t0 = time.time()
    L, RD = ctypes.CDLL(a.lib), ctypes.CDLL(a.rd)
    setup_kh(a.kh)
    L.stbl_gemv_wv_f12.restype = I
    L.stbl_gemv_wv_f12.argtypes = [P, P, P, P, P, Z, I, I, I, I, P]
    RD.kc_rd_wv12.restype = I
    RD.kc_rd_wv12.argtypes = [P, P, I, I, P, P]
    res = {"kind": "khot-hy4", "args": vars(a), "t0": t0, "mats": [], "verify": {}}
    mats, seen, cnt = [], set(), {}
    for ln in open(os.path.join(a.res, "res.manifest"), errors="replace"):
        f = ln.split()
        if len(f) >= 9 and f[0] == "mat":
            rows, k, at, nb, esc = int(f[4]), int(f[5]), int(f[6]), int(f[7]), int(f[8])
            cnt[f"{rows}x{k}"] = cnt.get(f"{rows}x{k}", 0) + 1
            if (rows, k) not in seen:
                seen.add((rows, k))
                mats.append((f[1], rows, k, at, nb, esc))
    res["shape_count"] = cnt
    fd = os.open(os.path.join(a.res, "res.bin"), os.O_RDONLY)
    rng = np.random.default_rng(1129)
    cells = {}
    try:
        for name, rows, k, at, nb, esc in mats:
            raw = np.frombuffer(os.pread(fd, nb, at), dtype=np.uint8).copy()
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, at, nb, os.POSIX_FADV_DONTNEED)
            db = rows * k // 2 * 3
            blk = dev_put(raw)
            dense, rec, escp = blk, blk + db, blk + db + rows * 48
            xs = bf16(rng.standard_normal((8, k)).astype(np.float32))
            x_src, x_live = dev_put(xs), dev_put(xs)
            ys = {nc: KH.kh_dev(8 * rows * 4) for nc in (1, 2, 4, 8)}
            rdo = KH.kh_dev(rows // 4 * 4)
            # 核对：只读臂校验和对 CPU（= f12n_test cmd_wv 的式子）；各 NC 的前 c 列 = NC 8 的前 c 列
            ok_rd = RD.kc_rd_wv12(P(dense), P(rec), I(rows), I(k), P(rdo), None) == 1 and KH.kh_sync()
            got = np.zeros(rows // 4, dtype=np.uint32)
            KH.kh_d2h(got.ctypes.data, rdo, got.nbytes)
            ns = k // 512
            d = raw[:db].view(np.uint32).reshape(rows // 4, 4 * ns * 192).astype(np.uint64).sum(axis=1)
            r_ = raw[db:db + rows * 48].reshape(rows, 48)
            rs = r_[:, 16:48].astype(np.uint64).sum(axis=1) + 32 * (r_[:, 0:4].copy().view(np.uint32).ravel().astype(np.uint64) + r_[:, 4].astype(np.uint64))
            want = ((d + rs.reshape(rows // 4, 4).sum(axis=1)) % (1 << 32)).astype(np.uint32)
            rbad = int((want != got).sum()) if ok_rd else -1
            outs = {}
            for nc in (1, 2, 4, 8):
                okc = L.stbl_gemv_wv_f12(P(ys[nc]), P(dense), P(rec), P(escp), P(x_live), Z(k), I(rows), I(k), I(1), I(nc), None) == 1 and KH.kh_sync()
                h = np.zeros(8 * rows, dtype=np.float32)
                KH.kh_d2h(h.ctypes.data, ys[nc], h.nbytes)
                outs[nc] = (okc, h.view(np.uint32)[:nc * rows].copy())
            ncbad = sum(int((outs[nc][1] != outs[8][1][:nc * rows]).sum()) for nc in (1, 2, 4)) if all(o[0] for o in outs.values()) else -1
            tag = f"{name.split('.')[-2]} {rows}x{k}"
            res["verify"][tag] = {"read_bad": rbad, "nc_bad": ncbad, "ok": rbad == 0 and ncbad == 0}
            res["mats"].append({"tag": tag, "name": name, "rows": rows, "k": k, "bytes": nb, "esc": esc})
            say(f"{tag}（{name}）：只读臂校验和不符 {rbad}、各 NC 列对 NC 8 不同 {ncbad}")
            if not res["verify"][tag]["ok"]:
                continue
            arms = {f"nc{nc}": (lambda nc=nc, dense=dense, rec=rec, escp=escp, xl=x_live, y=ys[nc], rows=rows, k=k:
                                L.stbl_gemv_wv_f12(P(y), P(dense), P(rec), P(escp), P(xl), Z(k), I(rows), I(k), I(1), I(nc), None) == 1)
                    for nc in (1, 2, 4, 8)}
            arms["read"] = lambda dense=dense, rec=rec, rows=rows, k=k, rdo=rdo: RD.kc_rd_wv12(P(dense), P(rec), I(rows), I(k), P(rdo), None) == 1
            cells[tag] = {"arms": arms, "x": (x_live, x_src, xs.nbytes)}
    finally:
        os.close(fd)
    raw_t = {}
    timing(cells, raw_t)
    res["cells"] = summarize(raw_t)
    res["t1"] = time.time()
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1, default=str)
    for tag, modes in res["cells"].items():
        say(f"{tag}：" + "；".join(f"{m} " + " / ".join(str(v['median_us']) for v in ms.values()) for m, ms in modes.items()) + "（nc1 / nc2 / nc4 / nc8 / read µs）")


# ================================================================ GLM 7 位对 FP8
GLM_LAYERS = (3, 11, 19, 28, 36, 44)
GLM_SHAPES = {"gate": (2048, 4096), "down": (4096, 2048)}
if os.environ.get("KH_GLM_SHAPES"):  # 只给 Mac 干跑（缩小的假检查点），上机时不设：例如 "gate:256x512,down:512x256"
    GLM_SHAPES = {kv.split(":")[0]: tuple(int(x) for x in kv.split(":")[1].split("x")) for kv in os.environ["KH_GLM_SHAPES"].split(",")}


def shard_tensor(ckpt, idx, name, cache):
    sh = idx[name]
    if sh not in cache:
        with open(os.path.join(ckpt, sh), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            cache[sh] = (8 + n, json.loads(f.read(n)))
    base, h = cache[sh]
    t = h[name]
    return os.path.join(ckpt, sh), base + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0], t["dtype"], tuple(t["shape"])


def read_tensor(ckpt, idx, name, cache):
    path, off, nb, dt, shape = shard_tensor(ckpt, idx, name, cache)
    fd = os.open(path, os.O_RDONLY)
    try:
        b = os.pread(fd, nb, off)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, off, nb, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    if len(b) != nb:
        raise SystemExit(f"{name} 只读到 {len(b)} 字节")
    return np.frombuffer(b, dtype=np.uint8 if dt == "F8_E4M3" else np.float32).reshape(shape).copy(), dt


def kc9_edge_weights():
    # Nine K blocks exercise the short final slab. The encoder still chooses the bases.
    pos = np.arange(9 * 128)
    w = np.empty((128, pos.size), np.uint8)
    w[0::4] = (pos % 7 + 9) * 8 + (pos % 7) + (pos % 2) * 128  # base 9, no escapes
    w[1::4] = (pos % 7) * 8 + (pos % 8)
    w[1::4, np.isin(pos % 32, (10, 21)) | (pos == 1023)] = 0xf8  # both cross-word triplets
    w[2::4] = (pos % 16) * 8 + (pos % 7)  # finite, >256 escapes per row
    w[3::4] = (pos % 2) * 128  # both zeros; one full chunk of escape payloads
    w[3::4, 96:128] = np.arange(32) + 224
    w[-1] = pos % 256  # all byte values, including e4m3 NaNs
    return w


def kc9_sass_slots(w, base):
    """Round-9 NC1 direct, converged 32-lane slabs. Source PCs in ROUND10.md."""
    e = (w >> 3) & 15
    chunks = ((e < base[:, None]) | (e > base[:, None] + 6)).reshape(-1, 32, 32)
    slots = np.full(len(chunks), 226, np.int32)
    for start in (0, 11):
        n = chunks[:, :, start:start+11].sum(axis=2, dtype=np.int32)
        maximum = n.max(axis=1)
        tail = (n % 4).max(axis=1)
        slots += 10*(maximum > 0) + 15*(tail > 0) + 16*(tail > 1) + 14*(tail > 2)
        slots += 52*(maximum // 4)
        if start == 0:
            slots += maximum >= 4
    slots += 13*chunks[:, :, 22:].sum(axis=2, dtype=np.int32).max(axis=1)
    return float(slots.mean())


def kc10_regions(H, weights, scales, fp8_slot, g, report):
    rows, k = g["rows"], g["k"]
    for raw, name in enumerate(("kc10", "kc10_raw")):
        bound = H.p10_bound(rows, k, raw)
        if not bound:
            raise ValueError("kc10 shape")
        regions, info = [], []
        for w, scale in zip(weights, scales):
            temp = np.empty(bound, np.uint8)
            size = H.p10_encode(w.ctypes.data, scale.ctypes.data, rows, k, raw, temp.ctypes.data, bound)
            if not 0 < size <= bound:
                raise RuntimeError(f"{name} encode failed")
            back, back_scale = np.empty_like(w), np.empty_like(scale)
            ok = H.p10_decode(temp.ctypes.data, size, rows, k, raw, back.ctypes.data, back_scale.ctypes.data)
            record = {"bytes": size, "weights_bad": int(np.count_nonzero(w != back)),
                      "scales_bad": int(np.count_nonzero(scale.view(np.uint32) != back_scale.view(np.uint32)))}
            if not ok or record["weights_bad"] or record["scales_bad"]:
                raise ValueError(f"{name} matrix {len(info)} round-trip: {record}, rc={ok}")
            if not raw:
                tiles = rows * k // 1024
                codes = up(scale.nbytes + rows, 128)
                h = np.frombuffer(temp, np.uint32, 3 * tiles, codes + 896 * tiles).reshape(-1, 3)
                a, b = h[:, 1], h[:, 2]
                record["lane_modes"] = [int(np.unpackbits(bits.view(np.uint8)).sum()) for bits in
                                        (~(a | b), a & ~b, b & ~a, a & b)]
                base = temp[scale.nbytes:scale.nbytes+rows, None]
                pred = ((w & 128) | ((w-base) & 63)) + base
                record["flip_rate"] = int(np.count_nonzero((pred ^ w) & 64)) / w.size
            info.append(record)
            regions.append(temp[:size].copy())
        slot = up(max(len(z) for z in regions))
        slots = np.zeros((len(regions), slot), np.uint8)
        for j, region in enumerate(regions):
            slots[j, :len(region)] = region
        report[name] = {"matrices": info, "slot": slot, "slot_over_fp8": slot / fp8_slot}
        g[name], g[name+"_slot"], g[name+"_host"] = dev_put(slots), slot, slots.ravel()
        say(f"{name} {rows}x{k}：{len(info)} 个矩阵逐字节通过，槽 {slot} B，÷ FP8 {slot / fp8_slot:.5f}")


def cmd_glm(a):
    t0 = time.time()
    L, H = ctypes.CDLL(a.lib), ctypes.CDLL(a.p7)
    setup_kh(a.kh)
    L.stbl_qa128_floats.argtypes, L.stbl_qa128_floats.restype = [I], Z
    L.stbl_act_quant_b128.argtypes, L.stbl_act_quant_b128.restype = [P, Z, P, Z, I, I, P], None
    L.stbl_gemv_fp8b_cols.argtypes = [P, P, P, P, I, I, I, I, I, P]
    L.stbl_gemv_fp8b_cols.restype = I
    L.stbl_gemv_fp8b_cols_p7c.argtypes = [P, P, P, P, I, I, I, I, P]
    L.stbl_gemv_fp8b_cols_p7c.restype = I
    variants = ("kc9_direct", "kc9_shared") if (a.round9 or a.round10 or a.round11) else ()
    new = ("kc10", "kc10_raw", "kc11") if a.round11 else ("kc10", "kc10_raw") if a.round10 else ()
    if new:
        L.stbl_kc10_p7c.argtypes = L.stbl_gemv_fp8b_cols_p7c.argtypes + [I]
        L.stbl_kc10_p7c.restype = I
        H.p10_bound.argtypes, H.p10_bound.restype = [I, I, I], U64
        H.p10_encode.argtypes, H.p10_encode.restype = [P, P, I, I, I, P, U64], U64
        H.p10_decode.argtypes, H.p10_decode.restype = [P, U64, I, I, I, P, P], I
    if variants:
        KH.stbl_kc9_p7c.argtypes = L.stbl_gemv_fp8b_cols_p7c.argtypes + [I]
        KH.stbl_kc9_p7c.restype = I
        KH.kh9_shape.argtypes = [I,I,U64,U64]
        L.stbl_fp8b_set_dec.argtypes = [I]
        L.stbl_fp8b_set_dec.restype = None
        L.stbl_fp8b_set_dec(2)
    L.stbl_p7c_shape.argtypes, L.stbl_p7c_shape.restype = [I, I, U64, U64], I
    L.stbl_p7c_lay.argtypes, L.stbl_p7c_lay.restype = [U64, U64, U64, U64, ctypes.POINTER(U64)], None
    L.stbl_p7c_begin.restype = None
    H.p7h_count.argtypes, H.p7h_count.restype = [P, I, I], ctypes.c_ulonglong
    H.p7h_encode.argtypes, H.p7h_encode.restype = [P, I, I, P, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_ulonglong], ctypes.c_uint
    H.p7h_decode.argtypes, H.p7h_decode.restype = [P, I, I, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_ulonglong, P], None
    res = {"kind": "khot-glm", "args": vars(a), "t0": t0, "verify": {}, "groups": {}}
    cfg = json.load(open(os.path.join(a.ckpt, "config.json")))
    tc = cfg.get("text_config", cfg)
    idx = json.load(open(os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]
    rng = random.Random(1129)
    cache = {}
    L.stbl_p7c_begin()
    groups = {}
    shapes = dict(GLM_SHAPES)
    if variants:
        shapes["edge"] = (128, 9 * 128)
    for kind, (rows, k) in shapes.items():
        picks = [] if kind == "edge" else [(rng.choice(GLM_LAYERS), rng.randrange(tc["n_routed_experts"])) for _ in range(8)]
        ws, ss = [], []
        if kind == "edge":
            ws.append(kc9_edge_weights())
            ss.append(np.ones((rows // 128, k // 128), np.float32))
        for Ly, e in picks:
            nm = f"model.language_model.layers.{Ly}.mlp.experts.{e}.{kind}_proj.weight"
            w, dt = read_tensor(a.ckpt, idx, nm, cache)
            s, _ = read_tensor(a.ckpt, idx, nm + "_scale_inv", cache)
            if dt != "F8_E4M3" or w.shape != (rows, k) or s.shape != ((rows + 127) // 128, k // 128):
                raise SystemExit(f"{nm}：dtype {dt}、形状 {w.shape} / 尺度 {s.shape} 不是写定的 {(rows, k)}")
            ws.append(w)
            ss.append(s)
        esc = [int(H.p7h_count(w.ctypes.data, rows, k)) for w in ws]
        cs = ss[0].nbytes
        ecap = (max(esc) + 64 + 15) // 16 * 16
        lay = (U64 * 5)()
        L.stbl_p7c_lay(rows, k, ecap, cs, lay)
        lay = list(lay)  # base, rowoff, exc, cs, end
        if not L.stbl_p7c_shape(rows, k, ecap, cs):
            raise SystemExit(f"stbl_p7c_shape({rows}, {k}, {ecap}, {cs}) 被拒")
        if variants and not KH.kh9_shape(rows,k,ecap,cs):
            raise RuntimeError("kc9 test shape registry")
        fp8_slot, p7_slot = up(rows * k + cs), up(lay[4])
        fp8_host, p7_host = np.zeros(len(ws) * fp8_slot, np.uint8), np.zeros(len(ws) * p7_slot, np.uint8)
        dec_bad = 0
        old_slots = []
        for j, (w, s) in enumerate(zip(ws, ss)):
            fp8_host[j * fp8_slot:j * fp8_slot + rows * k] = w.ravel()
            fp8_host[j * fp8_slot + rows * k:j * fp8_slot + rows * k + cs] = s.view(np.uint8).ravel()
            reg = p7_host[j * p7_slot:(j + 1) * p7_slot]
            got = H.p7h_encode(w.ctypes.data, rows, k, reg.ctypes.data, lay[0], lay[1], lay[2])
            if new and k % 1024 == 0:
                old_slots.append(kc9_sass_slots(w, reg[lay[0]:lay[0]+rows]))
            reg[lay[3]:lay[3] + cs] = s.view(np.uint8).ravel()
            back = np.zeros((rows, k), np.uint8)
            H.p7h_decode(reg.ctypes.data, rows, k, lay[0], lay[1], lay[2], back.ctypes.data)
            dec_bad += int(got != esc[j]) + int(not np.array_equal(back, w))
        fp8_d, p7_d = dev_put(fp8_host), dev_put(p7_host)
        groups[kind] = {"rows": rows, "k": k, "fp8": fp8_d, "p7": p7_d, "fp8_slot": fp8_slot, "p7_slot": p7_slot, "fp8_host": fp8_host, "p7_host": p7_host}
        res["groups"][kind] = {"rows": rows, "k": k, "picks": picks, "escapes": esc, "esc_rate": [round(x / (rows * k), 5) for x in esc], "ecap": ecap,
                               "lay": lay, "fp8_slot": fp8_slot, "p7_slot": p7_slot, "p7_over_fp8_bytes": round(lay[4] / (rows * k + cs), 4), "decode_bad": dec_bad}
        say(f"{kind} {rows}x{k}：专家 {picks}；转义率 {min(res['groups'][kind]['esc_rate'])}～{max(res['groups'][kind]['esc_rate'])}；ecap {ecap}；"
            f"7 位区 ÷ FP8 槽 {res['groups'][kind]['p7_over_fp8_bytes']}；编码 / 解回不符 {dec_bad}")
        if new:
            res["groups"][kind]["kc9_direct_nc1_modeled_slots_per_warp_slab"] = old_slots
            kc10_regions(H, ws, ss, fp8_slot, groups[kind], res["groups"][kind])
            if a.round11:
                from round11 import land
                land(L, H, KH, dev_put, ws, ss, groups[kind], res["groups"][kind])
        if dec_bad:
            raise SystemExit("7 位编码解不回原码")
        if variants and not esc[0]:
            raise SystemExit(f"{kind} 的单专家样本没有 escape")
    # x：每个 k 一组 8 列 QA128
    nr = np.random.default_rng(1129)
    qa = {}
    lengths = sorted({k for _, k in GLM_SHAPES.values()})
    if variants and shapes["edge"][1] not in lengths:
        lengths.append(shapes["edge"][1])  # keep the original two real x samples
    for k in lengths:
        nf = L.stbl_qa128_floats(k)
        xf = (nr.standard_normal((8, k)) * np.exp(nr.standard_normal((8, k)) * 0.7)).astype(np.float32)
        xf_d = dev_put(xf)
        q_src = KH.kh_dev(8 * nf * 4)
        L.stbl_act_quant_b128(P(q_src), Z(nf), P(xf_d), Z(k), I(k), I(8), None)
        q_live = KH.kh_dev(8 * nf * 4)
        if not KH.kh_sync() or not KH.kh_d2d(q_live, q_src, 8 * nf * 4):
            raise RuntimeError(f"QA128 初始化失败 {KH.kh_err()}")
        qa[k] = (q_src, q_live, nf)
    cells = {}
    for kind, g in groups.items():
        rows, k = g["rows"], g["k"]
        q_src, q_live, nf = qa[k]
        for n in ((1,) if kind == "edge" else (8, 1)):
            ycap = {impl: KH.kh_dev(n * 8 * rows * 4) for impl in ("fp8", "p7", *variants, *new)}
            for cols in ((1, 2, 4, 8) if variants else (1, 2, 4)):
                NC = (I * n)(*([cols] * n))
                X = (P * (8 * n))(*([q_live + c * nf * 4 for c in range(8)] * n))
                Y = {impl: (P * (8 * n))(*[ycap[impl] + (j * 8 + c) * rows * 4 for j in range(n) for c in range(8)]) for impl in ycap}
                W8 = (P * n)(*[g["fp8"] + j * g["fp8_slot"] for j in range(n)])
                W7 = (P * n)(*[g["p7"] + j * g["p7_slot"] for j in range(n)])
                W10 = {name: (P * n)(*[g[name] + j * g[name+"_slot"] for j in range(n)]) for name in new}
                cn = f"{kind} n{n} c{cols}"
                f8 = partial(L.stbl_gemv_fp8b_cols, W8, NC, X, Y["fp8"], n, rows, k)
                f7 = partial(L.stbl_gemv_fp8b_cols_p7c, W7, NC, X, Y["p7"], n, rows, k)
                arms = {"fp8": partial(f8, 1, 1, None), "p7": partial(f7, 1, None)}
                valid = {name: True for name in arms}
                ref = np.empty((n, 8, rows), np.uint32)
                buf = np.empty_like(ref)
                for ro in ((1, 0) if variants else (1,)):
                    ok7 = bool(f7(ro, None) and KH.kh_sync() and KH.kh_d2h(ref.ctypes.data, ycap["p7"], ref.nbytes))
                    # A skipped active store must differ, even when y was used by a previous launch.
                    # Inactive columns must retain their sentinel.
                    ref[:, cols:] = 0xdeadbeef
                    launchers = {"fp8": partial(f8, ro, 1, None)}
                    for v, name in enumerate(variants):
                        launchers[name] = partial(KH.stbl_kc9_p7c, W7, NC, X, Y[name], n, rows, k, ro, None, v)
                        if ro == 1:
                            arms[name] = launchers[name]
                    for v, name in enumerate(new, 2):
                        args = (W10[name], NC, X, Y[name], n, rows, k, ro, None)
                        launchers[name] = (partial(L.stbl_gemv_fp8b_cols_kc10, *args) if name == "kc11"
                                           else partial(L.stbl_kc10_p7c, *args, v))
                        if ro == 1:
                            arms[name] = launchers[name]
                    for name, launch_one in launchers.items():
                        buf[:] = ref
                        buf[:, :cols] ^= np.uint32(0xffffffff)
                        ok = bool(ok7 and KH.kh_h2d(ycap[name], buf.ctypes.data, buf.nbytes) and launch_one()
                                  and KH.kh_sync() and KH.kh_d2h(buf.ctypes.data, ycap[name], buf.nbytes))
                        bad = int(np.count_nonzero(buf != ref)) if ok else -1
                        valid[name] = valid.get(name, True) and bad == 0
                        tag = cn if name == "fp8" and ro == 1 else f"{cn} {name} ro{ro}"
                        result = {"rc": [ok, ok7], "diff": bad, "n": n * cols * rows, "ok": bad == 0}
                        if bad > 0:
                            j, c, r = (int(i) for i in np.argwhere(buf != ref)[0])
                            result["first"] = [j, c, r, hex(int(ref[j, c, r])), hex(int(buf[j, c, r]))]
                        if bad:
                            say(f"核对 {tag}：{result}")
                        res["verify"][tag] = result
                if kind == "edge" or not valid["fp8"]:
                    continue
                arms = {name: fn for name, fn in arms.items() if valid[name]}
                pre = {}
                if cols == 1 or variants:  # 同一段连续的槽，校验后才能进计时
                    sources = [("rfp8", "fp8"), ("rp7", "p7")]
                    if new:
                        sources.append(("rkc10", "kc10"))
                    for impl, key in sources:
                        base, slot, host = g[key], g[key+"_slot"], g[key+"_host"]
                        nbytes = n * slot // 16 * 16
                        KH.kh_read_reset()
                        read_ok = KH.kh_read(base, nbytes) and KH.kh_sync()
                        want = int(host[:nbytes].view(np.uint32).sum(dtype=np.uint64)) % (1 << 32)
                        read_ok = bool(read_ok and KH.kh_read_sum() == want)
                        res["verify"][f"{cn} {impl}"] = {"ok": read_ok}
                        if read_ok:
                            arms[impl] = lambda base=base, nbytes=nbytes: KH.kh_read(base, nbytes) == 1
                            pre[impl] = KH.kh_read_reset
                h_only = set((*variants, *new, "rkc10"))
                if cols != 1:
                    h_only.update(("rfp8", "rp7"))
                if cols == 8:
                    h_only.update(arms)
                cells[cn] = {"arms": arms, "x": (q_live, q_src, 8 * nf * 4), "pre_arm": pre, "h_only": h_only, "strict": bool(variants)}
    say(f"核对：{sum(1 for v in res['verify'].values() if v.get('ok'))} / {len(res['verify'])} 项过")
    raw_t = {}
    timing(cells, raw_t)
    res["cells"] = summarize(raw_t)
    res["t1"] = time.time()
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1, default=str)
    for cn, modes in res["cells"].items():
        say(f"{cn}：" + "；".join(f"{m} " + " / ".join(f"{a_} {v['median_us']}" for a_, v in ms.items()) for m, ms in modes.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hy4", "glm"])
    ap.add_argument("--round11", action="store_true", help="乱序 GPU 落槽、生产入口与分片转码计时")
    ap.add_argument("--round10", action="store_true", help="追加新缓存格式、同布局 FP8 和新格式纯读臂")
    ap.add_argument("--round9", action="store_true", help="GLM 步骤追加 kc9 逐位核对与 H 计时臂")
    for nm in ("lib", "rd", "kh", "res", "p7", "ckpt", "out"):
        ap.add_argument("--" + nm)
    a = ap.parse_args()
    {"hy4": cmd_hy4, "glm": cmd_glm}[a.cmd](a)


if __name__ == "__main__":
    main()
