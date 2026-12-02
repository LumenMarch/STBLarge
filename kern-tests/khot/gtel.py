"""gpumax 的遥测件（stblarge-gpumax-1128 用；只读 nvidia-smi 的查询输出与 /sys，不改任何设置）。
- NvSmi：子进程 `nvidia-smi --query-gpu=<QUERY> --format=csv -lms 100`，stdout 写 <out>.nvsmi.csv；stop() 只按这个 Popen 对象的 PID
  先 SIGTERM、5 s 不退再 SIGKILL（不按名字找进程）。
- smi_q(path)：跑一次 `nvidia-smi -q`，原文存 path，返回「Clocks Event Reasons Counters」一节的 {名字: 微秒}（读不到是 {}）。
- HostSampler：1 Hz 记 /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq（kHz）与 /sys/class/hwmon/*/temp*_input（毫摄氏度 → 摄氏度）
  到 <out>.host.jsonl；开头写 <out>.host.meta.json（各 CPU 的 cpuinfo_max_freq、各温度传感器的 hwmon 名与标签）。
- LogWatch：50 ms 看一次引擎日志，记「loaded in」行与「suite: turn 0」行第一次出现的墙钟时刻（解码段的两端，见 decode_window）。
- analyze(...)：解码段的时钟 / 功耗 / 温度 / 利用率分布、降速原因、逐秒盘读代理；口径见 run.py 文件头的判读线。
环境变量（只给 Mac 干跑）：GPUMAX_NVSMI 替 /usr/bin/nvidia-smi，ADIAG_SYS 替 /sys。本模块不删任何文件。"""
import glob
import json
import os
import re
import signal
import statistics
import subprocess
import threading
import time

NVSMI = os.environ.get("GPUMAX_NVSMI", "/usr/bin/nvidia-smi")
SYS = os.environ.get("ADIAG_SYS", "/sys")
FIELDS = ["timestamp", "utilization.gpu", "power.draw", "temperature.gpu", "clocks.current.graphics", "clocks.max.graphics", "pstate",
          "clocks_event_reasons.active", "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown",
          "clocks_event_reasons.sw_power_cap", "clocks_event_reasons.hw_power_brake_slowdown"]
QUERY = ",".join(FIELDS)
# clocks_event_reasons.active 的位（nvidia-smi --help-query-gpu 的 clocks_event_reasons.* 各项）
BITS = {0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost",
        0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting"}


def _read(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return None


def probe():
    """一次性查询（5 s 超时）：返回 (ok, 原文)。用来在步开头确认 nvidia-smi 在、查询字段都认得。"""
    if not os.path.exists(NVSMI):
        return False, f"{NVSMI} 不在"
    try:
        r = subprocess.run([NVSMI, f"--query-gpu={QUERY}", "--format=csv"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as x:
        return False, f"{NVSMI} 跑不起来：{x}"
    txt = (r.stdout + r.stderr).strip()
    return r.returncode == 0 and len(txt.splitlines()) >= 2, txt[-600:]


class NvSmi:
    def __init__(self, out):
        self.out = out
        self.f = open(out, "w")
        self.t_start = time.time()
        self.p = subprocess.Popen([NVSMI, f"--query-gpu={QUERY}", "--format=csv", "-lms", "100"], stdout=self.f, stderr=subprocess.STDOUT)

    def stop(self):
        """只对自己起的这个子进程（self.p 的 PID）发信号。返回退出码。"""
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait(timeout=5)
        self.f.close()
        return self.p.returncode


def smi_q(path):
    try:
        r = subprocess.run([NVSMI, "-q"], capture_output=True, text=True, timeout=30)
        txt = r.stdout
    except (OSError, subprocess.TimeoutExpired) as x:
        txt = f"(nvidia-smi -q 失败：{x})"
    open(path, "w").write(txt)
    return counters(txt)


def counters(txt):
    """「Clocks Event Reasons Counters」（旧版叫 Clocks Throttle Reasons Counters）一节里缩进更深的「名字 : N us」行。"""
    out, ind = {}, None
    for ln in txt.splitlines():
        if not ln.strip():
            continue
        lead = len(ln) - len(ln.lstrip())
        if re.search(r"Clocks (Event|Throttle) Reasons Counters", ln):
            ind = lead
            continue
        if ind is not None:
            if lead <= ind:
                break
            m = re.match(r"\s*(.+?)\s*:\s*(\d+)\s*us\s*$", ln)
            if m:
                out[m.group(1)] = int(m.group(2))
    return out


class HostSampler(threading.Thread):
    def __init__(self, out, period=1.0):
        super().__init__(daemon=True)
        self.out, self.period = out, period
        self.stop = threading.Event()
        self.cpus = sorted(glob.glob(f"{SYS}/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"),
                           key=lambda p: int(re.search(r"cpu(\d+)/cpufreq", p).group(1)))
        self.temps = []
        for h in sorted(glob.glob(f"{SYS}/class/hwmon/hwmon*")):
            nm = (_read(f"{h}/name") or "?").strip()
            for t in sorted(glob.glob(f"{h}/temp*_input")):
                lab = (_read(t[:-6] + "_label") or os.path.basename(t)[:-6]).strip()
                self.temps.append((t, f"{os.path.basename(h)}/{nm}/{lab}"))

    def run(self):
        json.dump({"cpus": [re.search(r"(cpu\d+)/cpufreq", p).group(1) for p in self.cpus],
                   "cpu_max_khz": [(_read(p.replace("scaling_cur_freq", "cpuinfo_max_freq")) or "").strip() or None for p in self.cpus],
                   "temps": [lab for _, lab in self.temps]}, open(self.out[:-6] + ".meta.json", "w"))
        with open(self.out, "a") as f:
            while not self.stop.is_set():
                r = {"t": round(time.time(), 3),
                     "cpu_khz": [int(v) if v and v.strip().isdigit() else None for v in (_read(p) for p in self.cpus)],
                     "temp_c": [(int(v) / 1000 if v and v.strip().lstrip("-").isdigit() else None) for v in (_read(t) for t, _ in self.temps)]}
                f.write(json.dumps(r) + "\n")
                f.flush()
                self.stop.wait(self.period)


class LogWatch(threading.Thread):
    def __init__(self, log):
        super().__init__(daemon=True)
        self.log = log
        self.stop = threading.Event()
        self.t_loaded = self.t_turn = None
        self.late = False  # 「suite: turn 0」行是在 stop 之后的最后一读才看到的（进程已退出，时刻偏晚）

    def run(self):
        while self.t_turn is None:
            last = self.stop.is_set()
            t = _read(self.log) or ""
            now = time.time()
            if self.t_loaded is None and " loaded in " in t:
                self.t_loaded = now
            if "suite: turn 0 " in t:
                self.t_turn, self.late = now, last
            if last:
                break
            self.stop.wait(0.05)


# ---- 解析与统计
def _num(s):
    m = re.search(r"-?\d+(\.\d+)?", s or "")
    return float(m.group(0)) if m and "N/A" not in s else None


def _ts(s):
    s = s.strip()
    try:
        base, ms = (s.split(".") + ["0"])[:2]
        return time.mktime(time.strptime(base, "%Y/%m/%d %H:%M:%S")) + int(ms) / 10 ** len(ms)
    except ValueError:
        return None


def parse_csv(path):
    rows = []
    for ln in (_read(path) or "").splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) != len(FIELDS) or p[0] == "timestamp" or _ts(p[0]) is None:
            continue
        act = p[7]
        rows.append({"t": _ts(p[0]), "util": _num(p[1]), "power": _num(p[2]), "temp": _num(p[3]), "clk": _num(p[4]), "clk_max": _num(p[5]),
                     "pstate": p[6], "active": int(act, 16) if re.fullmatch(r"0x[0-9a-fA-F]+", act) else None,
                     "sw_thermal": p[8], "hw_thermal": p[9], "sw_power_cap": p[10], "hw_power_brake": p[11]})
    return rows


def dist(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    q = lambda f: xs[min(len(xs) - 1, int(f * (len(xs) - 1) + 0.5))]  # noqa: E731
    return {"n": len(xs), "min": xs[0], "p05": q(0.05), "p50": q(0.5), "p95": q(0.95), "max": xs[-1], "mean": round(sum(xs) / len(xs), 2)}


def decode_window(lw, prefill_s):
    """解码段的墙钟两端：[「loaded in」行出现 + 预填秒, 「suite: turn 0」行出现]（日志 50 ms 看一次，两端各有 ≤ 0.05 s 的误差；
    多轮样本不用这个函数）。读不到是 None。"""
    if lw.t_loaded is None or lw.t_turn is None or prefill_s is None:
        return None
    a, b = lw.t_loaded + prefill_s, lw.t_turn
    return (a, b) if b > a else None


def analyze(csv, host, proc, win, q_pre, q_post):
    rows = parse_csv(csv)
    seg = [r for r in rows if win[0] <= r["t"] <= win[1]] if win else rows  # 解码段没定出时用全程（scope 写明）
    out = {"samples_all": len(rows), "samples_decode": len(seg) if win else 0, "window": [round(win[0], 3), round(win[1], 3)] if win else None,
           "scope": "解码段" if win else "全程（解码段没定出）"}
    if rows and len(rows) > 1:
        out["hz_actual"] = round((len(rows) - 1) / max(rows[-1]["t"] - rows[0]["t"], 1e-9), 2)
    mx = max((r["clk_max"] for r in rows if r["clk_max"]), default=None)
    out["clk_max_mhz"] = mx
    clk = [r["clk"] for r in seg if r["clk"] is not None]
    out["clock"] = dist(clk)
    if mx and clk:
        out["at_max_frac"] = round(sum(1 for c in clk if c >= mx) / len(clk), 4)
        out["below95_frac"] = round(sum(1 for c in clk if c < 0.95 * mx) / len(clk), 4)
    out["power_w"] = dist([r["power"] for r in seg])
    out["util_pct"] = dist([r["util"] for r in seg])
    tt = [(r["t"], r["temp"]) for r in seg if r["temp"] is not None]
    out["temp_c"] = dist([x for _, x in tt])
    if tt:  # 温度轨迹：每 5 s 一个点（段内相对秒、该 5 s 的最高温度）
        tr = {}
        for t, x in tt:
            k = int((t - tt[0][0]) // 5) * 5
            tr[k] = max(tr.get(k, x), x)
        out["temp_track"] = [[k, v] for k, v in sorted(tr.items())]
    out["pstates"] = sorted({r["pstate"] for r in seg})
    act = {}
    for r in seg:
        a = r["active"]
        if a is None:
            continue
        for b, nm in BITS.items():
            if a & b:
                act[nm] = act.get(nm, 0) + 1
    out["reasons_active_samples"] = act  # 每个原因在解码段里有几个样本是 Active（gpu_idle 是「GPU 空闲」位，不是降速）
    out["named_active"] = {k: sum(1 for r in seg if r[k] == "Active") for k in ("sw_thermal", "hw_thermal", "sw_power_cap", "hw_power_brake")}
    out["counters_pre"], out["counters_post"] = q_pre, q_post
    out["counters_delta_us"] = {k: q_post[k] - q_pre[k] for k in q_post if k in q_pre}
    # 逐秒代理：解码段里每秒的 GPU 时钟中位 对 同一秒的整盘读 GB/s（adiag2 的逐秒采样；不是逐轮的等读盘）
    try:
        import adiag2
        ps = [s for s in adiag2.per_second(proc) if win and win[0] < s["t"] <= win[1] + 0.5] if os.path.exists(proc) else []
    except Exception:  # noqa: BLE001  逐秒采样坏了不影响前面的数
        ps = []
    pair = []
    for s in ps:
        cs = [r["clk"] for r in seg if s["t"] - s["dt"] < r["t"] <= s["t"] and r["clk"] is not None]
        if cs and s.get("rd_gbps") is not None:
            pair.append((statistics.median(cs), s["rd_gbps"]))
    if len(pair) >= 4:
        pair.sort(key=lambda x: x[1])
        h = len(pair) // 2
        out["clock_vs_disk"] = {"seconds": len(pair), "low_disk_half": {"disk_gbps": round(statistics.median(x[1] for x in pair[:h]), 2),
                                                                        "clock_p50": statistics.median(x[0] for x in pair[:h])},
                                "high_disk_half": {"disk_gbps": round(statistics.median(x[1] for x in pair[h:]), 2),
                                                   "clock_p50": statistics.median(x[0] for x in pair[h:])}}
        if hasattr(statistics, "correlation") and len({x[0] for x in pair}) > 1 and len({x[1] for x in pair}) > 1:
            out["clock_vs_disk"]["pearson"] = round(statistics.correlation([x[0] for x in pair], [x[1] for x in pair]), 3)
    # CPU 频率与 hwmon 温度（解码段）
    try:
        hr = [json.loads(x) for x in open(host) if x.strip()]
    except OSError:
        hr = []
    hs = [r for r in hr if win[0] <= r["t"] <= win[1]] if win else hr
    if hs:
        meta = json.load(open(host[:-6] + ".meta.json")) if os.path.exists(host[:-6] + ".meta.json") else {}
        cpus, labs = meta.get("cpus", []), meta.get("temps", [])
        out["cpu_mhz_by_core"] = {c: dist([r["cpu_khz"][i] / 1000 for r in hs if i < len(r["cpu_khz"]) and r["cpu_khz"][i]])
                                  for i, c in enumerate(cpus)}
        out["cpu_max_mhz"] = {c: (int(v) / 1000 if v else None) for c, v in zip(cpus, meta.get("cpu_max_khz", []))}
        out["hwmon_c"] = {lab: {"first": hs[0]["temp_c"][i], "max": max((r["temp_c"][i] for r in hs if r["temp_c"][i] is not None), default=None),
                                "last": hs[-1]["temp_c"][i]} for i, lab in enumerate(labs) if i < len(hs[0]["temp_c"])}
    return out
