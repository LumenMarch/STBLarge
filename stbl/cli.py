"""stblarge: one command for the server and for chatting in the terminal (installed by `pip install -e .`).

  stblarge serve [MODEL] [--host H] [--port P] [--reserve GIB] [--ctx N] [other serve.py options]
  stblarge run   [MODEL] [-p PROMPT] [-n N] [--reserve GIB] [--ctx N] [--system TEXT] [--think]
  stblarge ent-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge f12-convert [MODEL] [--out DIR] [--threads N] [--min-free-gb G]
  stblarge entx-convert [MODEL] [--src DIR] [--out DIR] [--threads N] [--min-free-gb G]

MODEL is a local checkpoint directory or a Hugging Face repo id (downloaded into the Hugging Face cache on first use, as
`vllm serve` does); without it, STBL_OFFICIAL or the default model's directory (model_registry.py: ~/models/DeepSeek-V4.1-Flash-1017). `run` without -p is an interactive
chat (/quit or Ctrl+D ends it). Both use the engine as serve.py does: greedy, with the DSpark draft head.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def resolve(model, revision=None):
    """(checkpoint directory, served name): a local directory as is; a repo id is fetched into the Hugging Face cache."""
    import run
    if model is None:
        return run.CKPT, None
    path = os.path.expanduser(model)
    if os.path.isdir(path) or model.startswith((".", "/", "~")) or model.count("/") != 1:
        return path, None
    from huggingface_hub import snapshot_download
    import model_registry
    size = next((v["download"] for v in model_registry.MODELS.values() if v["repo"] == model), "all of its weights")
    print(f"stblarge: fetching {model} from Hugging Face ({size} the first time; a rerun resumes)", file=sys.stderr, flush=True)
    return snapshot_download(model, revision=revision), model


def serve(argv):
    ap = argparse.ArgumentParser(prog="stblarge serve", add_help=False)
    ap.add_argument("model", nargs="?")
    ap.add_argument("--revision")
    a, rest = ap.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print("usage: stblarge serve [MODEL] [--revision REV] [the serve.py options below]\n")
    path, name = resolve(a.model, a.revision)
    import serve as srv
    sys.argv = ["stblarge serve", "--model", path, *(["--served-model-name", name] if name else []), *rest]
    srv.main()


CONVERTERS = {  # the derived expert stores (core/derived_store.cu): converter, directory suffix, switch, what it holds
    "f12": ("f12conv", ".f12", "STBL_F12", "The f12 form of a checkpoint's BF16 routed experts (stbl/f12conv.cpp)"),
    "ent": ("entconv", ".ent", "STBL_ENT", "The entropy-coded form of a checkpoint's FP8 routed experts (stbl/entconv.cpp)"),
}


def convert(kind, argv):
    exe_name, ext, sw, what = CONVERTERS[kind]
    prog = f"stblarge {kind}-convert"
    ap = argparse.ArgumentParser(prog=prog, description=f"{what} ({sw}), in a directory beside it by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--out", help=f"output directory (default: the checkpoint directory + {ext}, what {sw}=1 reads and a load without {sw} looks for, on the recipes that default to it)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model)
    import model_registry
    t = model_registry.model_type(path)
    pats = model_registry.MODELS[t].get("expert_tensors")
    if not pats:
        raise SystemExit(f"{prog}: {t} declares no expert_tensors in its model.json")
    exe = os.path.join(HERE, exe_name)
    if not os.path.isfile(exe):
        raise SystemExit(f"{prog}: {exe} is not built: make -C {HERE} {exe_name}")
    import subprocess
    tag = subprocess.run(["git", "-C", HERE, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = a.out or os.path.abspath(path).rstrip("/") + ext
    os.execv(exe, [exe, "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb), "--tag", tag or "unknown", "--model-type", t,
                   path, out, *pats])


def entx_convert(argv):
    ap = argparse.ArgumentParser(prog="stblarge entx-convert", description="The x64 layout of a checkpoint's STBL_ENT directory "
                                 "(stbl/entxconv.cpp), which STBL_GDEC and STBL_GDEC_P7 read; in a directory beside it by default.")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--src", help="the STBL_ENT directory it converts (default: the checkpoint directory + .ent, ent-convert's)")
    ap.add_argument("--out", help="output directory (default: the checkpoint directory + .entx64, what a GLM-5.3-Flash load without STBL_ENT looks for first)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--min-free-gb", type=float, default=100, help="free space to keep besides the output (default 100)")
    a = ap.parse_args(argv)
    path, _ = resolve(a.model)
    exe = os.path.join(HERE, "entxconv")
    if not os.path.isfile(exe):
        raise SystemExit(f"stblarge entx-convert: {exe} is not built: make -C {HERE} entxconv")
    base = os.path.abspath(path).rstrip("/")
    dest = a.out or base + ".entx64"
    cmd = [exe, "--layout", "x64", "--threads", str(a.threads), "--min-free-gb", str(a.min_free_gb), a.src or base + ".ent", dest]
    if os.environ.get("STBL_P7C_LAYOUT") == "10":
        import subprocess
        subprocess.run(cmd, check=True)
        index = [sys.executable, "-B", os.path.join(HERE,"kc10_index.py"), "--ckpt", base, "--x64", dest]
        if os.environ.get("STBL_P7C_INDEX_DIR"):
            index += ["--index-dir",os.environ["STBL_P7C_INDEX_DIR"]]
        os.execv(sys.executable,index)
    os.execv(exe,cmd)


def chat(argv):
    import run
    ap = argparse.ArgumentParser(prog="stblarge run")
    ap.add_argument("model", nargs="?", help="checkpoint directory or Hugging Face repo id")
    ap.add_argument("--revision")
    ap.add_argument("-p", "--prompt", help="one prompt, print the answer and exit (default: interactive chat)")
    ap.add_argument("-n", "--max-tokens", type=int, default=4096, help="tokens per answer at most")
    mem = ap.add_mutually_exclusive_group()
    mem.add_argument("--reserve", type=run.reserve_arg, metavar="GIB",
                     help="GiB of memory left to other programs beyond the engine's own headroom (default 0: the largest expert cache)")
    mem.add_argument("--mode", choices=["turbo", "agent"], help="older form of --reserve: turbo = 0, agent = 11 less 4 KiB per position of ctx")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--system", default="", help="system prompt")
    ap.add_argument("--think", action="store_true", help="thinking mode (the reasoning is printed too)")
    ap.add_argument("--lib", default=os.path.join(HERE, "libstbl.so"))
    ap.add_argument("--state-dir", default=os.path.expanduser("~/.cache/stblarge"))
    a = ap.parse_args(argv)
    path, _ = resolve(a.model, a.revision)
    import serve as srv
    srv.CKPT = run.use_model(path)
    srv.MODEL = os.path.basename(srv.CKPT.rstrip("/"))
    run.apply_reserve(a.reserve, a.mode, a.ctx)
    os.environ.setdefault("STBL_CACHE_RESERVE_GIB", "2")
    eng = srv.Engine(argparse.Namespace(lib=a.lib, ctx=a.ctx, state_dir=a.state_dir, session_budget_gib=2.0,
                                        max_prefixes=8, prefix_min=64))
    think = "thinking" if a.think else "chat"
    msgs = [{"role": "system", "content": a.system}] if a.system else []

    def answer(text):
        msgs.append({"role": "user", "content": text})
        sm, shown = srv.Streamer(eng, think), set()

        def emit(out):
            for k, v in sm.deltas(out):
                if k == "reasoning_content" and k not in shown:
                    shown.add(k)
                    print("[thinking] ", end="")
                if k == "content" and "reasoning_content" in shown and k not in shown:
                    shown.add(k)
                    print("\n[answer] ", end="")
                print(v, end="", flush=True)
        out, st = eng.chat({"messages": msgs, "max_tokens": a.max_tokens, "thinking_mode": think}, "cli", emit)
        emit(out + ([] if out[-1] in eng.eos_ids else [eng.eos]))
        msg = eng.parse(out, think)
        print(flush=True)
        print(f"stblarge: {st['gen_tokens']} tokens, {st['decode_tok_s'] or 0} tok/s, prefill {st['prefill_tokens']} tokens "
              f"{st['prefill_s']} s", file=sys.stderr, flush=True)
        msgs.append({"role": "assistant", "content": msg.get("content") or "", **({"reasoning_content": msg["reasoning_content"]}
                                                                                  if msg.get("reasoning_content") else {})})

    if a.prompt is not None:
        answer(a.prompt)
    else:
        print("stblarge: chat (/quit or Ctrl+D to end)", file=sys.stderr)
        while True:
            try:
                text = input("> ")
            except EOFError:
                print()
                break
            if text.strip() == "/quit":
                break
            if text.strip():
                answer(text)
    eng.lib.stbl_close(eng.m)


def main():
    cmds = {"serve": serve, "run": chat, "f12-convert": lambda a: convert("f12", a), "ent-convert": lambda a: convert("ent", a),
            "entx-convert": entx_convert}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    cmds[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
