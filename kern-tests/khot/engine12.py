"""Spark engine acceptance. All fixtures and logs go under a fresh output directory."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time



def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--x64", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--other-model", type=Path, help="non-GLM checkpoint for recipe rejection")
    ap.add_argument("--cache-gib", type=int, default=8)
    ap.add_argument("--kc10-land", type=int, choices=(1,2), help="layout 10 的 GPU route：1 fused，2 two-stage")
    args = ap.parse_args()
    import numpy as np
    if os.geteuid() == 0:
        ap.error("run as the ordinary engine user for the EACCES counterexample")
    repo = Path(__file__).resolve().parents[2]
    stbl = repo/"stbl"
    out, x64, ckpt = (v.resolve() for v in (args.out,args.x64,args.ckpt))
    out.mkdir(parents=True,exist_ok=False)
    index = out/"index"
    index.mkdir()
    env = {k:v for k,v in os.environ.items() if not k.startswith("STBL_")}
    env.update(STBL_ENT=str(x64),STBL_GDEC="1",STBL_GDEC_P7="1",STBL_DSPARK="1",
               STBL_P7C_INDEX_DIR=str(index),STBL_CACHE_MAX_GIB=str(args.cache_gib),
               STBL_CACHE_CHECK="1",STBL_PREFILL_LAYERWISE="1",STBL_PF_MIN="64",STBL_PF_SUB="256",
               STBL_PF_TIMING="1",STBL_GRAPH="0",STBL_GDEC_OV="1",LC_ALL="C")
    if args.kc10_land:
        env["STBL_KC10_LAND"] = str(args.kc10_land)
    def run(name, cmd, extra=None, expected=None):
        log = out/(name+".log")
        print(name,flush=True)
        with log.open("w") as f:
            result = subprocess.run(cmd,env=env | (extra or {}),cwd=repo,stdout=f,stderr=subprocess.STDOUT)
        text = log.read_text(errors="replace")
        if expected:
            require(result.returncode > 0 and expected in text and "terminate called" not in text,
                    f"{log}: expected clean rejection {expected!r}, rc={result.returncode}")
        else:
            require(result.returncode==0,f"{log}: rc={result.returncode}")
        return text

    def engine(name, layout, prompt="Continue counting from one.", n=4, model=ckpt, extra=None, error=None):
        return run(name,[sys.executable,"-B",stbl/"run.py",out/(name+".npz"),"--model",model,"--prompt",prompt,
                         "--spec","--conf","0","--tokens",str(n),"--ctx","4096"],
                   {"STBL_P7C_LAYOUT":str(layout)} | (extra or {}),error)

    layers = [s.split()[1:] for s in (x64/"entx.manifest").read_text().splitlines() if s.startswith("layer ")]
    require(len(layers)>1,"expected multi-layer x64 store")
    cmd = [sys.executable,"-B",stbl/"kc10_index.py","--ckpt",ckpt,"--x64",x64,"--index-dir",index]
    start = time.monotonic()
    run("index-first",[*cmd,"--layer",layers[0][0]])
    first = index/(layers[0][1]+".kc10")
    info = first.stat()
    probe = index/"creation-mode.probe"
    with probe.open("xb"):
        expected = probe.stat()
    require((stat.S_IMODE(info.st_mode),info.st_gid)==(stat.S_IMODE(expected.st_mode),expected.st_gid),
            "index mode/group differs from ordinary file creation in the same directory")
    require(os.access(first,os.R_OK),"engine user cannot read first sidecar")
    print(f"first index: {time.monotonic()-start:.1f}s mode={stat.S_IMODE(info.st_mode):04o} gid={info.st_gid}",flush=True)
    missing = engine("missing",10)
    require(missing.count("falling back to P7")==1 and "kc10 budget:" not in missing,"missing index fallback")
    engine("missing-control",0)
    with np.load(out/"missing.npz") as fallback, np.load(out/"missing-control.npz") as control:
        require(np.array_equal(fallback["ids"],control["ids"]),"P7 fallback changed generated token IDs")
    run("index-all",cmd)
    # Negative tests use independent files. Never chmod a production index or symlink target.
    fixture = out/"damaged"
    fixture.mkdir()
    for _,name,_ in layers:
        target = index/(name+".kc10")
        if target != first:
            (fixture/target.name).symlink_to(target)
    bad = fixture/first.name
    shutil.copyfile(first,bad)
    changed = {"STBL_P7C_INDEX_DIR":str(fixture)}
    with bad.open("r+b") as f:
        f.seek(8)
        byte = f.read(1)
        f.seek(8)
        f.write(bytes([byte[0]^1]))
    engine("stale",10,extra=changed,error="index identity/CRC")
    bad.chmod(0)
    try:
        engine("unreadable",10,extra=changed,error="Permission denied")
    finally:
        bad.chmod(0o600)
    engine("bad-layout",11,error="STBL_P7C_LAYOUT must be")
    engine("piece",10,extra={"STBL_PF_PIECE":"512"},error="STBL_PF_PIECE=2048")
    engine("gdec-off",10,extra={"STBL_GDEC":"0"},error="requires a GLM x64")
    if args.other_model:
        engine("non-glm",10,model=args.other_model.resolve(),extra={"STBL_ENT":"0","STBL_DSPARK":"0"},error="requires a GLM x64")

    if not args.other_model:
        print("non-GLM rejection not exercised (no --other-model)",flush=True)

    prompts = ["List the first hundred prime numbers, one per line.",
               "Write a Python implementation of long division and explain each step.",
               "Read these observations.\n"+"".join(f"Observation {i}: the measured temperature increased by one degree.\n" for i in range(42))
               +"Summarize the changes and list all observations in reverse order."]
    reports = []
    for j,prompt in enumerate(prompts):
        reference = None
        for layout in (0,10):
            tag = f"prompt{j}-layout{layout}"
            log = engine(tag,layout,prompt,256,extra={"STBL_PF_ABANDON":"1","STBL_PF_DEFER":"8","STBL_GDEC_HOLD":"8"} if j==1 else {})
            with np.load(out/(tag+".npz")) as z:
                prompt_ids,ids,passes = z["prompt_ids"],z["ids"],json.loads(z["passes"].item())
            if reference is None:
                reference = prompt_ids,ids
            else:
                require(all(np.array_equal(x,y) for x,y in zip(reference,(prompt_ids,ids))),tag+": token IDs")
            if j==2:
                require(len(prompt_ids)>=300 and f"prefill {len(prompt_ids)} positions:" in log,tag+": layer-wise prefill")
                if layout==10:
                    require("entered glm_expert_batch_10" in log,tag+": batch trace")
            require("kc10: GPU landing (" not in log and "kc10: landing event failed" not in log,tag+": GPU recovery")
            batches = [tuple(map(int,m)) for m in re.findall(r"kc10: reader batch (\d+) ov (\d+) pack_cap (\d+) hold (\d+)",log)]
            cc = re.search(r"cache check (\d+) pieces, (\d+) differ",log)
            require(cc and int(cc[1])>0 and int(cc[2])==0,tag+": cache check")
            landing = re.search(r"landed gpu (\d+) transcoded (\d+) failed (\d+) as-is (\d+).*?\(slot (\d+) bytes",log)
            require(landing and int(landing[3])==0,tag+": landing status")
            gpu,cpu,_,raw,slot = map(int,landing.groups())
            if layout and args.kc10_land and gpu:
                require(re.search(r"reader batch [^\n]* land "+str(args.kc10_land)+r"\b",log),
                        tag+": requested landing route was not observed")
            slots = int(re.search(r"expert cache (\d+) slots",log)[1])
            index_bytes = 0
            if layout:
                budget = re.search(r"kc10 budget: slots (\d+) slot (\d+) index (\d+) total (\d+)",log)
                require(budget and int(budget[2])==slot,tag+": budget")
                slots,index_bytes = int(budget[1]),int(budget[3])
                require(index_bytes==sum(p.stat().st_size-20 for p in index.glob("*.kc10")),tag+": resident index")
            total = slots*slot+index_bytes
            require(0 <= (args.cache_gib<<30)-total < slot,tag+": common cap did not bind")
            require(passes and sum(p[1] for p in passes)>0,tag+": no MTP verification")
            reports.append(dict(tag=tag,layout=layout,prompt=len(prompt_ids),tokens=len(ids),gpu=gpu,cpu=cpu,raw=raw,
                                slots=slots,slot=slot,index=index_bytes,total=total,passes=len(passes),
                                batch_routes=batches,accepted=sum(p[2] for p in passes),proposed=sum(p[1] for p in passes),
                                evicted=bool(re.search(r"evict scans [1-9]",log)),
                                cancelled=int(m[1]) if (m:=re.search(r"cancelled (\d+)",log)) else 0))
    (out/"engine.json").write_text(json.dumps(reports,indent=2)+"\n")
    for layout in (0,10):
        rows = [r for r in reports if r["layout"]==layout]
        for metric in ("gpu","cpu","accepted","evicted"):
            require(any(r[metric] for r in rows),f"layout {layout}: no coverage for {metric}")
        if layout:
            batches = [b for r in rows for b in r["batch_routes"]]
            require(any(b[0]>1 for b in batches) and any(b[1]==1 for b in batches),"no multi-piece or overlap route observed")
        for metric in ("raw","cancelled"):
            if not any(r[metric] for r in rows):
                print(f"layout {layout}: {metric} not observed",flush=True)
    print("PASS: three prompt/output ID arrays, prefill batch, MTP, landing and cache budgets",flush=True)


if __name__ == "__main__":
    main()
