"""stblarge-khot-1129：给两个用「普通读冲 L2」测法得到的旧结论各补一格「热输入」对照（不计速、核级；不出 tok/s）。Hy4 专家核线 11-29 写定；判读线事前写定、
事后不改，只在文件末尾追加带时刻的执行记录。

起因：stblarge-hy4-kspread2-1128 证实——每次计时前用普通读（或 torch FLUSH.sum()）冲 L2，会把输入向量 x 一起挤出去；逐 lane 从全局内存反复读 x 的核
  （Hy4 原专家核）因此按列数直线变慢，而引擎里 x 是上一个核刚写出的、在 L2 里。两个旧结论用的是同一类测法：
  ① Hy4 常驻核 k_gemv_wv_f12（同样逐 lane 每列从全局读 x）o_proj 3072 × 16384 的 1 / 2 / 4 / 8 列 366.6 / 387.1 / 456.7 / 583.7 µs、同读法只读 338.9
    （stblarge-hy4-f12n-chk-1128 步 2b，f12n_test wv → kc_test.timed_arms 的 FLUSH.sum()；出处 scripts/generic/hy4f12n-1128/交接.md 第 11 节）；
  ② GLM 定宽 7 位缓存专家核比普通 FP8 专家核慢约 31%（stblarge-glm-p7-kbench，11-24，glm-p7-kb 7741b97 的 stbl/bench_p7k.py：每次计时前
    flush.fill_(1.0) 写 96 MiB；结果页 scripts/glm/p7/结果-p7kbench-2026-11-24.md：7 位核在设备内存上是现行核的 0.75～0.77 倍、加权 +31.3%）。
  这一核现在进了引擎：dflt-glm dc3a144 的 stbl/p7c.cu stbl_gemv_fp8b_cols_p7c（= 7741b97 的 k_fp8b_p7_cols<1, 0> 原样改名），对照的
  stbl_gemv_fp8b_cols（dot 1、STBL_FP8B_DEC 默认 2 = k_fp8b_mmad_cols<1>）。两核的 x（QA128）读法相同，差在权重暂存一步。

做法（= kspread2 的条件 K 与 F1 / F2 的对照，扩到这两个核）：权重冷、输入热、GPU 连续在忙。每次计时前四种冲法之一（khot.cu kh_pre）：
  C = 普通读 96 MiB（= 旧测法，x 冷）；W = 普通写 96 MiB（= 旧 GLM kbench 的 flush.fill_(1.0)）；
  H = 普通读 96 MiB 冲掉一切后，把输入向量从原件重写一遍（权重冷、x 热——引擎的条件；判读用它）；
  E = __ldcs（evict-first）读 96 MiB（= kspread 的冲法；小矩阵的权重可能留在 L2，只报）。
  冲 L2 与重写的核先入队，起点事件，再发被测核（ctypes），终点事件、同步：起点前 GPU 在跑冲 L2 / 重写的核，不空闲。四种冲法逐遍轮换先后，每（冲法, 格）
  先暖 3 次，再 21 次、臂逐次反序，5 遍各取中位、报中位的中位。细节见 khot.py 文件头。
被测（只读，不重编）：Hy4 = chk2 的 f9fee11f8 库（sha256 = HY4_SHA）；GLM = dflt-chk 的 dc3a14467 库（sha256 = GLM_SHA，= 构建目录里的 sha256 文件）。
  只读臂：Hy4 = chk2 的 kcread.cu 的 k_rd_wv12（常驻核的网格与读法，原样一份）；GLM = khot.cu 的纯读核（16 B __ldcs、grid-stride，读同一段字节；不是两核的
  几何）。本任务自带 khot.cu 与 p7host.cpp（GLM 构建树里 core/p7_format.h 的参考编码器 / 解码器包成 C 入口，不改一字），第 1 步用 Sparky 现有的编译器编：
  `/usr/local/cuda/bin/nvcc -O2 -std=c++17 -arch=<库的 sm> -Xcompiler -fPIC -shared -Xptxas=-v <khot.cu | kcread.cu> -o <库>`、
  `/usr/bin/c++ -O2 -std=c++17 -shared -fPIC -I <GLM 构建>/stbl p7host.cpp -o libp7host.so`。不改引擎源码、不改任何设置；不用 sudo。

步（每步 ≤ 15 min）：1（CPU，估 1～2 min）预检与编译——Hy4 一半（库 sha256、chk2 verdict ok、常驻打包目录 res.manifest / res.bin、kcread.cu md5）不过 → rc 1；
  GLM 一半（库 sha256、构建树的 p7_format.h、检查点 config.json / index、p7host 编得过、库导出 stbl_gemv_fp8b_cols_p7c 等）不过 → 只记 glm_ok false，
  步 3 跳过；2（GPU，估 1～3 min）Hy4 常驻核；3（GPU，估 1～3 min）GLM 7 位对 FP8；4（CPU，< 1 min）汇总。合计估 4～9 min；timeout 20m。
  步 2 / 3：步 1 没过 → rc 1；khot.py 没留 json → rc 1；有 json → rc 0。步 4：Hy4 的判读出得来 → rc 0。

读法（事前写定；t = 每次发射的 µs，5 遍中位的中位；主判用 H）：
  Hy4（每种形状一格，主格 = o_proj 3072 × 16384，另报 linear_gate 16384 × 3072、q_b_proj 16384 × 1024 与其余形状）：R8 = t_H(8 列) ÷ t_H(只读)。
    R8 ≤ 1.15 →「旧的多列变慢是测法造成的，重写这个核不值得」；R8 ≥ 1.4 →「多列变慢是真的」；其间 → 只报数。另报每格 1 / 2 / 4 列 ÷ 只读，
    C 对旧数（366.6 / 387.1 / 456.7 / 583.7、338.9）的比（±15% 内算「C 复现旧数」），H ÷ C。
  GLM（主比 = 8 个一批、1 列，gate 与 down 两格加起来：R = (t_H(7 位, gate) + t_H(7 位, down)) ÷ (t_H(FP8, gate) + t_H(FP8, down))）：
    R ≤ 1.10 →「31% 主要是测法」；R ≥ 1.25 →「是真的」；其间 → 只报数。另报每格（2 种形状 × 8 个 / 单专家 × 1 / 2 / 4 列）的 7 位 ÷ FP8、
    W 与 C 下的同一主比（旧测法下应接近 1 / 0.76 ≈ 1.31：W 的主比在 1.2～1.45 内算「W 复现旧数」），两种纯读的时间（7 位区比 FP8 槽多 / 少多少字节）。
  只报：E 的各格；各格的有效性与核对；整步 GPU 遥测（SM 时钟、功耗、SW Power Capping 计数差）。
结果：ROOT = /home/sparky/workspace/stblarge-khot-1129（任务自建）：build/、s1～s3/（hy4.json / glm.json、*.out、tel/）、verdict-step<k>.json、verdict.json、
  summary.md、summary.txt。第 1 步开头把上一次的 s1～s3、verdict*.json、summary.md 改名挪进 ROOT/old-<时刻>/（不删任何文件）。
干跑（Mac）：KS_JHOME / KS_SHOME / KS_CUDA / KS_CXX / KS_PY / KS_HY4_SHA / KS_GLM_SHA / KS_HY4_MAIN（主格形状）与 khot.py 的 KH_GLM_SHAPES（GLM 形状）
  替路径与写定值（gtel 另用 GPUMAX_NVSMI），上机时不设。
执行记录（只追加）：
"""
import hashlib
import statistics
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gtel  # noqa: E402  gpumax 的 gtel.py 原样一份（md5 9148b360）

E = os.environ.get
TASK = "stblarge-khot-1129"
STEP = int(E("STB_STEP", "1") or 1)
JH, SH = E("KS_JHOME", "/home/joyzhang14"), E("KS_SHOME", "/home/sparky")
CUDA, CXX = E("KS_CUDA", "/usr/local/cuda/bin"), E("KS_CXX", "/usr/bin/c++")
PY = E("KS_PY", f"{JH}/venvs/stblarge/bin/python")
NVCC, CUOBJ = f"{CUDA}/nvcc", f"{CUDA}/cuobjdump"
ROOT = f"{SH}/workspace/{TASK}"
BUILD = f"{ROOT}/build"
S = {k: f"{ROOT}/s{k}" for k in (1, 2, 3)}
CHK2 = f"{SH}/workspace/stblarge-hy4-f12n-chk2-1128"
HY4_LIB = f"{CHK2}/build/f9fee11f8/stbl/libstbl.so"
HY4_SHA = E("KS_HY4_SHA", "e1583cee94fa39bdd97bf3c72c00e14bad48165687ae658e158f5e046ef58888")
RES = f"{JH}/models/Hy4-flash.f12res-all"
GLM_BUILD = f"{SH}/workspace/stblarge-dflt-chk-1128/build/dc3a14467"
GLM_LIB = f"{GLM_BUILD}/stbl/libstbl.so"
GLM_SHA = E("KS_GLM_SHA", "54e40240b9dc9a970c8816c9ec64fc61efd518f9f863b53b787738105b33c853")
GLM_CKPT = f"{JH}/models/GLM-5.3-Flash"
KCREAD, KHOT, P7HOST = f"{BUILD}/libkcread.so", f"{BUILD}/libkhot.so", f"{BUILD}/libp7host.so"
KCREAD_MD5 = "d33da0ac7a6c7d229648b7c4dd7d9655"
OLD_WV = {"nc1": 366.6, "nc2": 387.1, "nc4": 456.7, "nc8": 583.7, "read": 338.9}  # o_proj 3072 × 16384（chk 步 2b）
MAIN_WV = E("KS_HY4_MAIN", "3072x16384")  # 主格的形状（干跑的假常驻打包用缩小的形状时改它）
STEP_TIMEOUT = 12 * 60
REPLY = E("STB_REPLY_FILE", os.devnull)
WHAT = {1: "预检与编译，只用 CPU", 2: "Hy4 常驻核，GPU 不计速", 3: "GLM 7 位对 FP8 专家核，GPU 不计速", 4: "汇总与判读，只用 CPU"}
TITLE = f"{E('STB_TASK', TASK)} 步 {STEP} / 4（热输入的核级对照 · {WHAT.get(STEP, '?')}）"
LINES = []
ENV = {k: v for k, v in os.environ.items() if not k.startswith("STBL_")}
ENV.update(PATH=f"{CUDA}:{os.environ.get('PATH', '/usr/bin:/bin')}", PYTHONDONTWRITEBYTECODE="1")
os.umask(0o002)


def say(s):
    LINES.append(s)
    os.makedirs(ROOT, exist_ok=True)
    with open(f"{ROOT}/summary.txt", "a") as f:
        f.write(time.strftime("%F %T ") + f"[khot 步 {STEP}] " + s + "\n")


def finish(ok):
    with open(REPLY, "w") as f:
        f.write(f"STBLarge {TITLE}：\n" + "\n".join(LINES) + "\n")
    raise SystemExit(0 if ok else 1)


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def jdump(o, p):
    with open(p, "w") as f:
        json.dump(o, f, ensure_ascii=False, indent=1, default=str)


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, timeout=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=ENV, timeout=timeout)
    except subprocess.TimeoutExpired as x:
        return subprocess.CompletedProcess(cmd, "timeout", str(x.stdout or ""), str(x.stderr or ""))
    except OSError as x:
        return subprocess.CompletedProcess(cmd, f"oserror: {x}", "", str(x))


def verdict(ok, **kw):
    os.makedirs(ROOT, exist_ok=True)
    jdump({"task": TASK, "step": STEP, "ok": bool(ok), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}, f"{ROOT}/verdict-step{STEP}.json")


def probe(lib, names):
    r = run([PY, "-B", "-c", "import ctypes, sys; L = ctypes.CDLL(sys.argv[1]); m = [n for n in sys.argv[2:] if not hasattr(L, n)]; print(m); "
             "sys.exit(1 if m else 0)", lib, *names], 300)
    return r.returncode == 0, (r.stdout or r.stderr or "").strip()[-300:]


def step1():
    os.makedirs(ROOT, exist_ok=True)
    old = [p for p in (*S.values(), *(f"{ROOT}/verdict-step{k}.json" for k in range(1, 5)), f"{ROOT}/verdict.json", f"{ROOT}/summary.md") if os.path.exists(p)]
    if old:
        d = f"{ROOT}/old-{time.strftime('%Y%m%dT%H%M%S')}"
        while os.path.exists(d):
            d += "x"
        os.makedirs(d)
        for p in old:
            os.rename(p, f"{d}/{os.path.basename(p)}")
        say(f"上一次的 {[os.path.basename(p) for p in old]} 改名挪进 {os.path.basename(d)}/")
    os.makedirs(S[1], exist_ok=True)
    bad = [f"{t} 不可执行" for t in (NVCC, CUOBJ, PY) if not os.access(t, os.X_OK)]
    v2 = jload(f"{CHK2}/verdict.json")
    sha = digest(HY4_LIB) if os.path.isfile(HY4_LIB) else None
    if not v2.get("ok") or v2.get("sha256") != HY4_SHA or sha != HY4_SHA:
        bad.append(f"Hy4 库：chk2 ok {v2.get('ok')}、现算 sha256 {str(sha)[:16]}…（要 {HY4_SHA[:16]}…）")
    if not (os.path.isfile(f"{RES}/res.manifest") and os.path.isfile(f"{RES}/res.bin")):
        bad.append(f"{RES} 的 res.manifest / res.bin 不在")
    md = digest(f"{HERE}/kcread.cu", "md5") if os.path.isfile(f"{HERE}/kcread.cu") else None
    if md != KCREAD_MD5:
        bad.append(f"kcread.cu md5 {md}")
    r = run([PY, "-B", "-c", "import numpy; print(numpy.__version__)"], 120)
    if r.returncode != 0:
        bad.append("venv 的 python 载不了 numpy")
    glm_why = []
    gsha = digest(GLM_LIB) if os.path.isfile(GLM_LIB) else None
    rec = (open(f"{GLM_BUILD}/sha256").read().split() or [None])[0] if os.path.isfile(f"{GLM_BUILD}/sha256") else None
    if gsha != GLM_SHA or rec != GLM_SHA:
        glm_why.append(f"GLM 库现算 sha256 {str(gsha)[:16]}…、构建的 sha256 文件 {str(rec)[:16]}…（要 {GLM_SHA[:16]}…）")
    for p in (f"{GLM_BUILD}/stbl/core/p7_format.h", f"{GLM_CKPT}/config.json", f"{GLM_CKPT}/model.safetensors.index.json"):
        if not os.path.isfile(p):
            glm_why.append(f"{p} 不在")
    say(f"预检：Hy4 库 {str(sha)[:16]}…、常驻打包 {'在' if os.path.isfile(f'{RES}/res.manifest') else '不在'}、kcread.cu {md}；GLM 库 {str(gsha)[:16]}…；"
        f"{'GLM 一半的前提都在' if not glm_why else 'GLM 一半缺：' + '；'.join(glm_why)}")
    if bad:
        say(f"预检不过：{bad}：拒跑")
        verdict(False, built=False, why=bad)
        finish(False)
    r = run([CUOBJ, "--list-elf", HY4_LIB], 300)
    m = re.search(r"\bsm_(\d+[a-z]?)\b", r.stdout or "")
    arch = f"-arch=sm_{m.group(1)}" if m else "-arch=sm_121"
    os.makedirs(BUILD, exist_ok=True)
    comp = {}
    cmds = {"kcread.cu": [NVCC, "-O2", "-std=c++17", arch, "-Xcompiler", "-fPIC", "-shared", "-Xptxas=-v", f"{HERE}/kcread.cu", "-o", KCREAD],
            "khot.cu": [NVCC, "-O2", "-std=c++17", arch, "-Xcompiler", "-fPIC", "-shared", "-Xptxas=-v", f"{HERE}/khot.cu", "-o", KHOT]}
    if not glm_why:
        cmds["p7host.cpp"] = [CXX, "-O2", "-std=c++17", "-shared", "-fPIC", "-I", f"{GLM_BUILD}/stbl", f"{HERE}/p7host.cpp", "-o", P7HOST]
    for src, cmd in cmds.items():
        t0 = time.time()
        rr = run(cmd, 900)
        open(f"{S[1]}/build-{src}.txt", "w").write(" ".join(cmd) + "\n" + (rr.stdout or "") + (rr.stderr or "") + f"\nrc {rr.returncode}\n")
        comp[src] = {"rc": rr.returncode, "sec": round(time.time() - t0, 1)}
        say(f"编 {src}：rc {rr.returncode}（{comp[src]['sec']} s）")
    if comp["kcread.cu"]["rc"] != 0 or comp["khot.cu"]["rc"] != 0:
        verdict(False, built=False, why="nvcc", compile=comp)
        finish(False)
    if comp.get("p7host.cpp", {}).get("rc") not in (0, None):
        glm_why.append("p7host.cpp 编不过")
    ok_h, t_h = probe(HY4_LIB, ["stbl_gemv_wv_f12"])
    ok_r, t_r = probe(KCREAD, ["kc_rd_wv12"])
    ok_k, t_k = probe(KHOT, ["kh_init", "kh_pre", "kh_post", "kh_read", "kh_read_reset", "kh_read_sum", "kh_dev", "kh_h2d", "kh_d2h", "kh_d2d"])
    say(f"导出名：Hy4 库 {t_h}、kcread {t_r}、khot {t_k}（列出的是缺的）")
    if not (ok_h and ok_r and ok_k):
        verdict(False, built=False, why="symbols", compile=comp)
        finish(False)
    if not glm_why:
        ok_g, t_g = probe(GLM_LIB, ["stbl_gemv_fp8b_cols", "stbl_gemv_fp8b_cols_p7c", "stbl_p7c_shape", "stbl_p7c_lay", "stbl_p7c_begin",
                                    "stbl_act_quant_b128", "stbl_qa128_floats"])
        ok_p, t_p = probe(P7HOST, ["p7h_count", "p7h_encode", "p7h_decode"])
        say(f"导出名：GLM 库 {t_g}、p7host {t_p}（列出的是缺的）")
        if not (ok_g and ok_p):
            glm_why.append("GLM 库或 p7host 缺导出名")
    verdict(True, built=True, arch=arch, compile=comp, hy4_sha=sha, glm_sha=gsha, glm_ok=not glm_why, glm_why=glm_why,
            khot_md5=digest(f"{HERE}/khot.cu", "md5"), p7host_md5=digest(f"{HERE}/p7host.cpp", "md5"))
    say("步 1：通过" + ("" if not glm_why else "（GLM 一半跳过）"))
    finish(True)


def gpu_step(kind):
    v1 = jload(f"{ROOT}/verdict-step1.json")
    d = S[STEP]
    if os.path.exists(d):
        os.rename(d, f"{d}-old-{time.strftime('%Y%m%dT%H%M%S')}")
    if not v1.get("built"):
        say("预检：步 1 没过：拒跑")
        verdict(False, why="step1")
        finish(False)
    if kind == "glm" and not v1.get("glm_ok"):
        say(f"GLM 一半在步 1 被判缺前提（{v1.get('glm_why')}）：这一步跳过")
        verdict(False, why="glm_skipped", glm_why=v1.get("glm_why"))
        finish(True)
    lib, sha = (HY4_LIB, HY4_SHA) if kind == "hy4" else (GLM_LIB, GLM_SHA)
    if digest(lib) != sha:
        say(f"{lib} 的 sha256 变了：拒跑")
        verdict(False, why="sha")
        finish(False)
    os.makedirs(f"{d}/tel", exist_ok=True)
    q_pre = gtel.smi_q(f"{d}/tel/smiq.pre.txt")
    nv = gtel.NvSmi(f"{d}/tel/nvsmi.csv")
    t0 = time.time()
    cmd = [PY, "-B", f"{HERE}/khot.py", kind, "--lib", lib, "--kh", KHOT, "--out", f"{d}/{kind}.json"]
    cmd += ["--rd", KCREAD, "--res", RES] if kind == "hy4" else ["--p7", P7HOST, "--ckpt", GLM_CKPT]
    try:
        r = run(cmd, STEP_TIMEOUT)
    finally:
        nvrc = nv.stop()
    q_post = gtel.smi_q(f"{d}/tel/smiq.post.txt")
    rows = gtel.parse_csv(f"{d}/tel/nvsmi.csv")
    tel = {"nvsmi_rc": nvrc, "sm_mhz": gtel.dist([x["clk"] for x in rows]), "power_w": gtel.dist([x["power"] for x in rows]),
           "counters_delta_us": {k: q_post[k] - q_pre[k] for k in (q_post or {}) if k in (q_pre or {})}}
    jdump(tel, f"{d}/tel/tel.json")
    open(f"{d}/{kind}.out", "w").write((r.stdout or "") + (r.stderr or "") + f"\nrc {r.returncode}\n")
    j = jload(f"{d}/{kind}.json")
    say(f"khot.py {kind}：rc {r.returncode}、{time.time() - t0:.0f} s；格 {len(j.get('cells') or {})}；核对不过 "
        f"{[k for k, v in (j.get('verify') or {}).items() if not v.get('ok')] or '无'}" + ("" if r.returncode == 0 else f"；{((r.stderr or '') + (r.stdout or ''))[-400:]}"))
    say(f"GPU 遥测：SM 时钟 {tel['sm_mhz']}；功耗 {tel['power_w']}；计数增量 {tel['counters_delta_us']}")
    ok = bool(j.get("cells"))
    verdict(ok, rc=r.returncode, tel=tel)
    finish(ok)


def t(cells, cell, mode, arm):
    return (((cells.get(cell) or {}).get(mode) or {}).get(arm) or {}).get("median_us")


def ratio(a, b):
    return round(a / b, 4) if a and b else None


def fmt(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"


def judge_hy4(cells):
    out = {}
    for cell in cells:
        r8 = ratio(t(cells, cell, "H", "nc8"), t(cells, cell, "H", "read"))
        v = "缺数" if r8 is None else "测法" if r8 <= 1.15 else "真的" if r8 >= 1.4 else "只报"
        out[cell] = {"R8": r8, "verdict": v, "H_over_read": {nc: ratio(t(cells, cell, "H", nc), t(cells, cell, "H", "read")) for nc in ("nc1", "nc2", "nc4", "nc8")},
                     "H_over_C": {a: ratio(t(cells, cell, "H", a), t(cells, cell, "C", a)) for a in ("nc1", "nc2", "nc4", "nc8", "read")}}
    main = next((c for c in cells if c.endswith(MAIN_WV) and "o_proj" in c), None)
    rep = None
    if main:
        rep = {a: ratio(t(cells, main, "C", a), v) for a, v in OLD_WV.items()}
        out[main]["C_over_old"] = rep
        out[main]["C_reproduces_old"] = all(x is not None and abs(x - 1) <= 0.15 for x in rep.values())
    return main, out


def judge_glm(cells):
    def R(mode):
        a = [t(cells, f"{s} n8 c1", mode, "p7") for s in ("gate", "down")]
        b = [t(cells, f"{s} n8 c1", mode, "fp8") for s in ("gate", "down")]
        return round(sum(a) / sum(b), 4) if all(a) and all(b) else None
    main = {m: R(m) for m in ("H", "C", "W", "E")}
    v = "缺数" if main["H"] is None else "测法" if main["H"] <= 1.10 else "真的" if main["H"] >= 1.25 else "只报"
    per = {cell: {m: ratio(t(cells, cell, m, "p7"), t(cells, cell, m, "fp8")) for m in ("H", "C", "W", "E")} for cell in cells}
    return {"R": main, "verdict": v, "W_reproduces_old": main["W"] is not None and 1.2 <= main["W"] <= 1.45, "per_cell": per}


WORDS_HY4 = {"测法": "旧的多列变慢是测法造成的，重写这个核不值得", "真的": "多列变慢是真的", "只报": "只报数，不下结论", "缺数": "缺数"}
WORDS_GLM = {"测法": "31% 主要是测法", "真的": "31% 是真的", "只报": "只报数，不下结论", "缺数": "缺数"}


def step4():
    hy, gl = jload(f"{S[2]}/hy4.json"), jload(f"{S[3]}/glm.json")
    res = {"task": TASK, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    md = [f"# {TASK} 结果（{res['time']}）", "", "读法见 run.py 文件头（事前写定）。µs = 每次发射，5 遍各自中位的中位。冲法：C 普通读、W 普通写、H 普通读 + 重写输入（判读用）、"
          "E evict-first 读。", "", "## 结论", ""]
    if hy.get("cells"):
        main, J = judge_hy4(hy["cells"])
        res["hy4"] = {"main_cell": main, "cells": J, "verdict": J.get(main, {}).get("verdict") if main else None}
        if main:
            m = J[main]
            md.append(f"- **Hy4 常驻核（{main}）：8 列 ÷ 只读 = {m['R8']}（H）→ {WORDS_HY4[m['verdict']]}**；C 对旧数 {m.get('C_over_old')}"
                      f"（{'复现' if m.get('C_reproduces_old') else '没复现'}旧数）")
        for cell, m in J.items():
            if cell != main:
                md.append(f"- {cell}：8 列 ÷ 只读 {m['R8']}（H）→ {WORDS_HY4[m['verdict']]}")
    else:
        md.append("- Hy4 一半没有结果")
        res["hy4"] = None
    if gl.get("cells"):
        G = judge_glm(gl["cells"])
        res["glm"] = G
        md.append(f"- **GLM 7 位 ÷ FP8（8 个一批、1 列，gate + down）：H {G['R']['H']} → {WORDS_GLM[G['verdict']]}**；C {G['R']['C']}、W {G['R']['W']}（"
                  f"{'复现' if G['W_reproduces_old'] else '没复现'}旧的约 1.31）、E {G['R']['E']}")
    else:
        md.append(f"- GLM 一半没有结果（{jload(f'{ROOT}/verdict-step3.json').get('why')}；{jload(f'{ROOT}/verdict-step1.json').get('glm_why')}）")
        res["glm"] = None
    md += ["", "## Hy4 常驻核（每格 1 / 2 / 4 / 8 列与只读，µs）", "", "| 形状 | 冲法 | nc1 | nc2 | nc4 | nc8 | read | nc8 ÷ read |", "|---|---|---|---|---|---|---|---|"]
    for cell in (hy.get("cells") or {}):
        for mode in ("H", "C", "W", "E"):
            v = [t(hy["cells"], cell, mode, a) for a in ("nc1", "nc2", "nc4", "nc8", "read")]
            md.append(f"| {cell} | {mode} | " + " | ".join(fmt(x) for x in v) + f" | {fmt(ratio(v[3], v[4]), 3)} |")
    md += ["", f"旧数（o_proj 3072 × 16384，chk 步 2b）：{OLD_WV}", "", "## GLM 7 位 ÷ FP8（每格，µs）", "",
           "| 格 | 冲法 | FP8 | 7 位 | 7 位 ÷ FP8 | 纯读 FP8 槽 | 纯读 7 位区 |", "|---|---|---|---|---|---|---|"]
    for cell in (gl.get("cells") or {}):
        for mode in ("H", "C", "W", "E"):
            a, b = t(gl["cells"], cell, mode, "fp8"), t(gl["cells"], cell, mode, "p7")
            md.append(f"| {cell} | {mode} | {fmt(a)} | {fmt(b)} | {fmt(ratio(b, a), 3)} | {fmt(t(gl['cells'], cell, mode, 'rfp8'))} | {fmt(t(gl['cells'], cell, mode, 'rp7'))} |")
    if gl.get("groups"):
        md += ["", "GLM 的矩阵：" + "；".join(f"{k} {g['rows']}x{g['k']} 专家 {g['picks']}、转义率 {min(g['esc_rate'])}～{max(g['esc_rate'])}、7 位区 ÷ FP8 槽 {g['p7_over_fp8_bytes']}"
                                       for k, g in gl["groups"].items())]
    inv = [f"hy4 {k}" for k, v in (hy.get("verify") or {}).items() if not v.get("ok")] + [f"glm {k}" for k, v in (gl.get("verify") or {}).items() if not v.get("ok")]
    md += ["", "## 核对与遥测", "", f"- 核对不过的：{inv or '无'}"]
    for k in (2, 3):
        tl = jload(f"{S[k]}/tel/tel.json")
        md.append(f"- 步 {k} GPU 遥测：SM 时钟 {tl.get('sm_mhz')}；功耗 {tl.get('power_w')}；计数增量 {tl.get('counters_delta_us')}")
    res["invalid"] = inv
    open(f"{ROOT}/summary.md", "w").write("\n".join(md) + "\n")
    jdump(res, f"{ROOT}/verdict.json")
    for ln in md[5:9]:
        say(ln)
    say(f"结果页 {ROOT}/summary.md")
    finish(bool(res["hy4"]))


def round_kernel(number):
    """Build this worktree and run the augmented GLM step independently of the archived jobs."""
    repo = Path(HERE).parents[1]
    ap = argparse.ArgumentParser(prog=f"run.py round{number}")
    ap.add_argument("--ckpt", required=True, type=Path, help="原 khot 使用的 GLM checkpoint 目录")
    ap.add_argument("--out", type=Path, default=repo / f"round{number}-results" / time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args(sys.argv[2:])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"Round {number} 结果目录 {out}", flush=True)

    def logged(name, cmd):
        with (out / name).open("w") as f:
            print(cmd, file=f, flush=True)
            subprocess.run(cmd, cwd=repo, env=ENV, stdout=f, stderr=subprocess.STDOUT, check=True)

    if number == 11:
        logged("source-ownership.log", [sys.executable, "-B", repo / "scripts/gdec/check_gdec_copy.py", repo])
    lib = repo / "stbl/libstbl.so"
    # Rebuild the private objects with the same architecture and ptxas flags as the baseline TUs.
    logged("make.log", ["make", "-C", "stbl", "-W", "p7c.cu", "-W", "kc10_gpu.cu", "-W", "kc10_engine.cu", "libstbl.so", f"NVCC={NVCC}",
                        "FLAGS=-O2 -std=c++17 -arch=sm_121 -Xcompiler -fPIC -I. -Xptxas=-v"])
    kh, p7 = out / "libkhot.so", out / "libp7host.so"
    logged("khot-build.log", [NVCC, "-O2", "-std=c++17", "-arch=sm_121", "-Xcompiler", "-fPIC",
                              "-shared", "-Xptxas=-v", f"{HERE}/khot.cu", f"{HERE}/kc9.cu", "-I", repo / "stbl",
                              *([f"{HERE}/landing.cu", lib] if number == 11 else []), "-o", kh])
    tag = f"kc{number}"
    names, refs = set(), set()
    take = False
    with (out / ("khot-build.log" if number == 9 else "make.log")).open() as src, (out / f"{tag}-ptxas.txt").open("w") as dst:
        for line in src:
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m:
                take = ("k_kc9_p7c" if number == 9 else "k_kc10_cols") in m[1]
                if number == 11:
                    take = take or "k_kc11_pack" in m[1] or "k_kc11_back" in m[1] or "k_kc14_fused" in m[1]
                if number == 10 and ("k_fp8b_p7c_colsILi1ELi0E" in m[1] or "k_fp8b_mmad_colsILi1E" in m[1]):
                    refs.add(m[1])
                if take:
                    names.add(m[1])
            if take and ("ptxas" in line or "bytes" in line):
                dst.write(line)
    expected = 6 if number == 10 else 9 if number == 11 else 8
    if len(names) != expected:
        raise RuntimeError(f"ptxas 报告识别到 {len(names)}/{expected} 个实例，请回传 make.log")
    logged(f"{tag}.sass", [CUOBJ, "--dump-sass", "--function", ",".join(sorted(names)), kh if number == 9 else lib])
    seen = set(re.findall(r"(?:Function\s*:\s*|\.text\.)([\w.$]+)", (out / f"{tag}.sass").read_text()))
    if not names <= seen:
        raise RuntimeError(f"SASS 缺少 {names - seen}，请回传 {tag}.sass 与 make.log")
    if number == 10:
        if len(refs) != 2:
            raise RuntimeError(f"基准符号数异常 {refs}")
        logged("reference.sass", [CUOBJ, "--dump-sass", "--function", ",".join(sorted(refs)), lib])
        headers = set(re.findall(r"Function\s*:\s*(\S+)", (out / "reference.sass").read_text()))
        if not refs <= headers:
            raise RuntimeError(f"基准 SASS 缺少 {refs - headers}")
    logged("p7host-build.log", [CXX, "-O2", "-std=c++17", "-shared", "-fPIC", "-I", repo / "stbl",
                                f"{HERE}/p7host.cpp", "-o", p7])
    if number == 11:
        for filename, args, marker in [("trap.log",[lib,kh],"kc10"),("fused-trap.log",[lib,kh,p7],"kc14")]:
            with (out / filename).open("w") as f:
                trap = subprocess.run([sys.executable,"-B",f"{HERE}/kc11_trap.py",*args],cwd=repo,env=ENV,
                                      stdout=f,stderr=subprocess.STDOUT)
            if trap.returncode != 73 or f"{marker}: inconsistent prefix trapped on device" not in (out / filename).read_text():
                raise RuntimeError(f"设备 trap 反例未按预期返回，见 {filename}")
    nv = gtel.NvSmi(out / "nvsmi.csv")
    try:
        logged("glm.out", [sys.executable, "-B", f"{HERE}/khot.py", "glm", f"--round{number}", "--lib", lib, "--kh", kh,
                           "--p7", p7, "--ckpt", args.ckpt.resolve(), "--out", out / "glm.json"])
    finally:
        nv.stop()
    gl = jload(out / "glm.json")
    cells = gl["cells"]
    old = judge_glm(cells)
    lines = [f"# Round {number} · GLM", "", f"libstbl.so SHA256（库指纹） `{digest(lib)}`", "",
             f"原主比 H {old['R']['H']}（{WORDS_GLM[old['verdict']]}），C/W/E {old['R']['C']} / {old['R']['W']} / {old['R']['E']}。",
             "", "H（每次发射 µs，五遍中位的中位）", "",
             "|格|plain FP8|P7C|纯读 FP8|纯读 P7C|direct|shared|direct / 纯读 P7C|shared / 纯读 P7C|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    missing = []
    for kind in ("gate", "down"):
        for n in (8, 1):
            for c in (1, 2, 4, 8):
                cell = f"{kind} n{n} c{c}"
                values = [t(cells, cell, "H", arm) for arm in ("fp8", "p7", "rfp8", "rp7", "kc9_direct", "kc9_shared")]
                if not all(values):
                    missing.append(cell)
                values += [ratio(v, values[3]) for v in values[-2:]]
                lines.append(f"|{cell}|" + "|".join(fmt(v, 3) for v in values) + "|")
    if number >= 10:
        lines += ["", "|H 格|新格式 µs|新格式纯读 µs|同布局 FP8 µs|新格式 / 纯读|新格式 / 原 P7C|",
                  "|---|---:|---:|---:|---:|---:|"]
        for kind in ("gate", "down"):
            group = gl["groups"][kind]["kc10"]
            lines.append(f"|{kind} 槽 / FP8 = {group['slot_over_fp8']:.5f}||||||")
            for n in (8, 1):
                for c in (1, 2, 4, 8):
                    cell = f"{kind} n{n} c{c}"
                    packed, read, raw, old_p7 = [t(cells, cell, "H", arm) for arm in ("kc10", "rkc10", "kc10_raw", "p7")]
                    if not all((packed, read, raw)):
                        missing.append(f"{cell} kc10")
                    values = [packed, read, raw, ratio(packed, read), ratio(packed, old_p7)]
                    lines.append(f"|{cell}|" + "|".join(fmt(v, 3) for v in values) + "|")
    failed = [k for k, v in gl["verify"].items() if not v["ok"]]
    if number == 11:
        lines += ["", "|矩阵|分片数|转码 kc11 / P7 µs|从 x64 落槽 kc11 / P7 µs|同片 kc11 − P7 µs（中位）|x64 fused kc14 µs|",
                  "|---|---:|---:|---:|---:|---:|"]
        for kind in ("gate","down","edge"):
            matrices = gl["groups"][kind]["kc11"]
            pieces = [p for m in matrices for p in m["pieces"]]
            if len(matrices) != (1 if kind == "edge" else 8) or not all(
                    m["shuffled_bytes_ok"] and m["cache_check_ok"] and m["fused_bytes_ok"] and m["fused_retry_ok"] for m in matrices):
                failed.append(kind+" landing")
            if kind == "edge":
                continue
            if len(pieces) != 32:
                missing.append(kind+" pieces")
            times = [fmt(statistics.median(p["median_us"][a] for p in pieces)) for a in
                     ("kc11","p7","x64_kc11","x64_p7","x64_fused")]
            delta = statistics.median(p["x64_delta_us"] for p in pieces)
            lines.append(f"|{kind}|{len(pieces)}|{times[0]} / {times[1]}|{times[2]} / {times[3]}|{delta:+.1f}|{times[4]}|")
        lines += ["", "|H 格|生产入口 µs|生产 / kc10|", "|---|---:|---:|"]
        for cell in cells:
            v = t(cells,cell,"H","kc11")
            if not v: missing.append(cell+" kc11")
            lines.append(f"|{cell}|{fmt(v)}|{fmt(ratio(v,t(cells,cell,'H','kc10')),3)}|")
    lines += ["", f"核对失败 {failed}，H 缺数 {missing}。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return int(bool(failed or missing))


if __name__ == "__main__":
    if sys.argv[1:2] in (["round9"], ["round10"], ["round11"]):
        sys.exit(round_kernel(int(sys.argv[1][5:])))
    say(f"===== {TITLE} 开始（{time.strftime('%F %T')}）")
    {1: step1, 2: lambda: gpu_step("hy4"), 3: lambda: gpu_step("glm"), 4: step4}.get(STEP, lambda: finish(False))()
