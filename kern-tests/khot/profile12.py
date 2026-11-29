"""Capture the generation portion of the two original 512-token workloads on Spark."""
import argparse
from bisect import bisect_left
import builtins
import ctypes
import json
import os
from pathlib import Path
import re
import runpy
import sqlite3
import subprocess
import sys
import time

HERE = Path(__file__).resolve()
STBL = HERE.parents[2]/"stbl"


def ticks():
    result = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            fields = (task/"stat").read_text().rsplit(") ",1)[1].split()
            result[int(task.name)] = int(fields[11])+int(fields[12])
        except FileNotFoundError:
            pass
    return result


def worker(out, argv):
    # Existing runner prints these delimiters outside the forward loops. Restrict
    # both CUPTI and Linux thread CPU counters to this interval.
    cudart = ctypes.CDLL("libcudart.so")
    original = builtins.print
    before = None
    def phase(*args, **kwargs):
        nonlocal before
        msg = str(args[0]) if args else ""
        if msg.startswith("stbl: prefill ") and msg.endswith(" tok/s"):
            before = ticks()
            if cudart.cudaProfilerStart(): raise RuntimeError("cudaProfilerStart")
        if msg.startswith("stbl: generation ") and before is not None:
            if cudart.cudaProfilerStop(): raise RuntimeError("cudaProfilerStop")
            after = ticks()
            hz = os.sysconf("SC_CLK_TCK")
            out.write_text(json.dumps({i:(v-before.get(i,0))/hz for i,v in after.items()}))
        original(*args,**kwargs)
    sys.path.insert(0,str(STBL))
    sys.argv = [str(STBL/"run.py"),*argv]
    builtins.print = phase
    try:
        runpy.run_path(sys.argv[0],run_name="__main__")
    finally:
        builtins.print = original


def summarize(db, thread_cpu):
    con = sqlite3.connect(f"file:{db}?mode=ro",uri=True)
    sql = """SELECT k.start,k.end,s.value,r.globalTid
             FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
             LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId=r.correlationId
             ORDER BY k.start"""
    sums, counts, reader, busy, gemvs = {}, {}, set(), [], []
    for a,b,name,gtid in con.execute(sql):
        arm = ("kc10_pack" if "k_kc11_pack" in name else "x64_decode" if "gdec_kx" in name else
               ("p7_pack" if re.search(r"gdec_k7(?:<256,\s*1>|ILi256ELi1E)",name) else "p7_fused") if "gdec_k7" in name else None)
        if "k_kc10_cols" in name or "k_fp8b_p7c_cols" in name:
            gemvs.append((a,b))
        if arm:
            sums[arm] = sums.get(arm,0)+(b-a)
            counts[arm] = counts.get(arm,0)+1
            if gtid is not None: reader.add(str(gtid & 0xffffff))
            if arm!="x64_decode":
                if busy and busy[-1][1]>=a: busy[-1][1]=max(busy[-1][1],b)
                else: busy.append([a,b])
    con.close()
    ends = [b for _,b in busy]
    groups = {"overlap":[],"alone":[]}
    for a,b in gemvs:
        i = bisect_left(ends,a+1)
        groups["overlap" if i<len(busy) and busy[i][0]<b else "alone"].append((b-a)/1000)
    if not sums or not gemvs or not reader or not reader <= thread_cpu.keys():
        raise RuntimeError(f"{db}: missing GPU kernels or reader CPU counters")
    return {"kernel_sum_ms":{k:v/1e6 for k,v in sums.items()},"launches":counts,
            "reader_tid_cpu_seconds":{k:thread_cpu[k] for k in reader},
            "gemv":{k:{"launches":len(v),"mean_us":sum(v)/len(v) if v else None} for k,v in groups.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("ckpt","x64","index-dir","out"):
        ap.add_argument("--"+key,required=True,type=Path)
    ap.add_argument("--prompts",nargs=2,required=True,type=Path)
    ap.add_argument("--cache-gib",type=float,required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    env = os.environ.copy()
    env.update(STBL_CACHE_MAX_GIB=str(a.cache_gib),STBL_P7C_INDEX_DIR=str(a.index_dir.resolve()),
               STBL_ENT=str(a.x64.resolve()),STBL_CACHE_CHECK="0",STBL_GDEC="1",STBL_GDEC_P7="1",STBL_DSPARK="1")
    import numpy as np
    for j,prompt in enumerate(a.prompts):
        ref = None
        for layout in ((0,10) if j==0 else (10,0)):
            base = a.out/f"sample{j}-layout{layout}"
            cmd = ["nsys","profile","--capture-range=cudaProfilerApi","--capture-range-end=stop",
                   "--trace=cuda,osrt","--sample=none","--cpuctxsw=none","-o",base,sys.executable,"-B",HERE,
                   "--worker",base.with_suffix(".cpu"),base.with_suffix(".npz"),"--model",a.ckpt,"--spec",
                   "--ctx","4096","--tokens","512","--prompt",prompt.read_text()]
            with base.with_suffix(".log").open("w") as log:
                subprocess.run(cmd,env=env|{"STBL_P7C_LAYOUT":str(layout)},stdout=log,stderr=subprocess.STDOUT,check=True)
            with np.load(base.with_suffix(".npz")) as z: ids=z["ids"]
            if len(ids)!=512 or (ref is not None and not np.array_equal(ids,ref)):
                raise RuntimeError(f"{base}: expected identical 512-token output")
            ref = ids
            text = base.with_suffix(".log").read_text()
            if layout and "kc10 budget:" not in text: raise RuntimeError("kc10 fallback during profiling")
            rate = float(re.search(r"generation ([0-9.]+) tok/s",text)[1])
            db = base.with_suffix(".sqlite")
            subprocess.run(["nsys","export","--type=sqlite","-o",db,base.with_suffix(".nsys-rep")],check=True)
            data = summarize(db,json.loads(base.with_suffix(".cpu").read_text()))
            data["profiled_ms_per_token"] = 1000/rate
            base.with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]: worker(Path(sys.argv[2]),sys.argv[3:])
    else: main()
