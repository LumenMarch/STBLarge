"""Qwen3.8-Flash-Next's MTP draft head (models/qwen4_exp/mtp.cu) on the real model: drafts never change the output, and how
often they are accepted at each position next to the vLLM build's own count.

usage: test_qwen_draft.py CKPT REF_DIR OUT.json [--tokens N] [--samples a,b,...] [--ctx N]
REF_DIR holds the reference's <sample>.vllm.json (turns[0].prompt_ids, turns[0].gen_ids, and the speculative decoding counters of
that turn in turns[0].metrics, else the sample's metrics: the drafts and the accepted tokens per position). For each sample (the
first turn's prompt fed as token ids):
  1. plain greedy decoding, drafts unused (stbl_step), up to N tokens or the vLLM output's length, ending at an eos id;
  2. speculative greedy decoding as run.py --spec without a rule: draft the head's block after the newest token (stbl_draft),
     verify it in one forward of 1 + block positions (stbl_step_n), keep the agreeing prefix (stbl_rollback), a full block every
     round to the end as vLLM schedules it; its tokens must be 1's;
  3. every 16th round the same draft twice at one state: the ids must be the same (a draft leaves nothing a later draft reads
     differently).
OUT.json: per sample the token comparison, the rounds and the accepted count per draft position, the repeat check, the vLLM
counters; the totals. Exits 0 when every sample ran (the verdict is the caller's), 1 on an engine error or missing input.
"""
import argparse
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def vllm_counts(metrics, block):
    """(drafts, accepted per position) from a reference's metrics: vLLM's spec_decode_num_drafts and
    spec_decode_num_accepted_tokens_per_pos (a list by position, or a {position: count} map)."""
    drafts = per = None
    for k, v in (metrics or {}).items():
        if k.endswith("num_drafts"):
            drafts = int(v)
        elif k.endswith("accepted_tokens_per_pos"):
            per = [int(v[str(i)] if str(i) in v else v.get(i, 0)) for i in range(block)] if isinstance(v, dict) else [int(x) for x in v]
    return drafts, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("ref_dir")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--samples", default="")
    ap.add_argument("--ctx", type=int, default=8192)
    a = ap.parse_args()
    names = [s for s in a.samples.split(",") if s] or sorted(f[:-len(".vllm.json")] for f in os.listdir(a.ref_dir) if f.endswith(".vllm.json"))
    if not names:
        sys.exit(f"no <sample>.vllm.json in {a.ref_dir}")
    gen_cfg = json.load(open(os.path.join(a.ckpt, "generation_config.json")))
    eos = gen_cfg.get("eos_token_id")
    eos = set(eos if isinstance(eos, list) else [eos])

    os.environ.setdefault("STBL_DSPARK", "1")
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_reset.argtypes = [ctypes.c_void_p]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(a.ckpt.encode(), a.ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")

    def check(rc):
        if rc < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return rc

    def prefill(ids):
        lib.stbl_reset(m)
        return check(lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), None))

    res, tot_rounds, tot_acc, tot_vd, tot_va, block = {}, 0, None, 0, None, None
    for s in names:
        ref = json.load(open(os.path.join(a.ref_dir, s + ".vllm.json")))
        t0 = ref["turns"][0]
        prompt = list(t0["prompt_ids"])
        n_tok = min(a.tokens, len(t0.get("gen_ids") or [])) or a.tokens
        # 1. plain greedy
        plain = [prefill(prompt)]
        while len(plain) < n_tok and plain[-1] not in eos:
            plain.append(check(lib.stbl_step(m, plain[-1], None)))
        # 2. speculative, 3. the repeat check
        spec = [prefill(prompt)]
        d, d2, conf = (ctypes.c_int * 8)(), (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
        rounds, rep, rep_same = 0, 0, 0
        acc = None
        while len(spec) < n_tok and spec[-1] not in eos:
            nb = check(lib.stbl_draft(m, spec[-1], d, conf))
            if acc is None:
                acc = [0] * nb
            if rounds % 16 == 15:
                check(lib.stbl_draft(m, spec[-1], d2, conf))
                rep += 1
                rep_same += list(d)[:nb] == list(d2)[:nb]
            v = [spec[-1]] + list(d)[:nb]
            nx = (ctypes.c_int * len(v))()
            check(lib.stbl_step_n(m, (ctypes.c_int * len(v))(*v), len(v), None, nx))
            k = 0
            while k < nb and d[k] == nx[k]:
                acc[k] += 1
                k += 1
            check(lib.stbl_rollback(m, k + 1))
            rounds += 1
            for q in range(k + 1):
                spec.append(nx[q])
                if nx[q] in eos:
                    break
        spec = spec[:n_tok]
        first = next((i for i, (x, y) in enumerate(zip(plain, spec)) if x != y), None if len(plain) == len(spec) else min(len(plain), len(spec)))
        block = block or (len(acc) if acc else 0)
        vd, va = vllm_counts(t0.get("metrics") or ref.get("metrics"), block)
        res[s] = {"tokens": len(plain), "tokens_same": first is None, "first_diff": first, "rounds": rounds,
                  "accepted_per_pos": acc or [], "repeat": rep, "repeat_same": rep_same, "vllm_drafts": vd, "vllm_accepted_per_pos": va}
        print(f"{s}: {len(plain)} tokens, spec {'same' if first is None else f'differs at {first}'}; {rounds} rounds, accepted per "
              f"position {acc}; repeats {rep_same}/{rep} same; vLLM drafts {vd} accepted {va}", flush=True)
        tot_rounds += rounds
        tot_acc = [x + y for x, y in zip(tot_acc, acc)] if tot_acc and acc else (acc or tot_acc)
        if vd is not None and va is not None:
            tot_vd += vd
            tot_va = [x + y for x, y in zip(tot_va, va)] if tot_va else list(va)
    hits, misses = ctypes.c_uint64(), ctypes.c_uint64()
    lib.stbl_draft_stats(m, ctypes.byref(hits), ctypes.byref(misses))
    rate = [x / tot_rounds for x in tot_acc] if tot_rounds and tot_acc else []
    vrate = [x / tot_vd for x in tot_va] if tot_vd and tot_va else []
    out = {"samples": res, "block": block, "rounds": tot_rounds, "accept_rate_per_pos": rate, "vllm_drafts": tot_vd,
           "vllm_accept_rate_per_pos": vrate, "draft_expert_hits": hits.value, "draft_expert_misses": misses.value}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"accept rate per position: engine {[round(x, 3) for x in rate]}, vLLM {[round(x, 3) for x in vrate]}", flush=True)


if __name__ == "__main__":
    main()
