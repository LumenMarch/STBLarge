"""serve.py's image_load_env (the environment a model's vision_serve.py asks for before its load when the server takes images on it)
and its call in serve.Engine before stbl_open, on test_serve.py's stand-ins (no GPU, no weights).

usage: test_image_load_env.py [CHECKPOINT_DIR]   (as test_serve.py: config.json and chat_template.jinja; default STBL_QWEN or
       testdata/Qwen3.8-Flash-Next)
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each breaks one rule and must make a check fail):
  with load_env     a vision module whose load_env gives {"STBL_TEST_IMAGES": "1"}: image_load_env returns it, with the checkpoint
  without load_env  a vision module without one (models/qwen4_exp's): {}
  refused           images_refused gives a reason (no images_checked, no vision part): {} whatever the module has
  parallel          --parallel 2: {} (images are a 400 there)
  engine            serve.Engine sets it before stbl_open: the stand-in library's stbl_open sees STBL_TEST_IMAGES=1; with the
                    hook giving {} it does not
Exit status 0 only when every check passes and every counter-example is caught."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_registry  # noqa: E402
import serve  # noqa: E402
import test_serve as TS  # noqa: E402

R = {"fail": 0, "uncaught": 0}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    R["fail"] += not ok


def caught(name, ok):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}", flush=True)
    R["uncaught"] += not ok


def with_registry(mod, why, fn):
    vm, ir = model_registry.vision_module, model_registry.images_refused
    model_registry.vision_module, model_registry.images_refused = (lambda ck: mod), (lambda ck: why)
    try:
        return fn()
    finally:
        model_registry.vision_module, model_registry.images_refused = vm, ir


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STBL_QWEN") or os.path.join(HERE, "testdata", "Qwen3.8-Flash-Next")
    seen = []
    with_env = types.SimpleNamespace(load_env=lambda ck: (seen.append(ck), {"STBL_TEST_IMAGES": "1"})[1])
    without = types.SimpleNamespace()
    got = with_registry(with_env, None, lambda: serve.image_load_env("/ck", 1))
    check("with load_env", got == {"STBL_TEST_IMAGES": "1"} and seen == ["/ck"], f"{got}, called with {seen}")
    got = with_registry(without, None, lambda: serve.image_load_env("/ck", 1))
    check("without load_env", got == {}, f"{got}")
    got = with_registry(with_env, "this checkpoint takes text only", lambda: serve.image_load_env("/ck", 1))
    check("refused", got == {}, f"{got}")
    got = with_registry(with_env, None, lambda: serve.image_load_env("/ck", 2))
    check("parallel", got == {}, f"{got}")
    # the real Qwen module (no load_env) with images taken: {}
    q = model_registry._module("qwen4_exp", "vision_serve")
    check("qwen4_exp has no load_env", not hasattr(q, "load_env") and with_registry(q, None, lambda: serve.image_load_env(ckpt, 1)) == {})

    # serve.Engine: the hook's environment is there when stbl_open runs
    def open_env(hook):
        orig_hook, orig_open = serve.image_load_env, TS.FakeLib.stbl_open
        box = {}

        def spy(self, *a):
            box["env"] = os.environ.get("STBL_TEST_IMAGES")
            return orig_open(self, *a)
        serve.image_load_env, TS.FakeLib.stbl_open = hook, spy
        os.environ.pop("STBL_TEST_IMAGES", None)
        try:
            TS.make_engine(ckpt)
        finally:
            serve.image_load_env, TS.FakeLib.stbl_open = orig_hook, orig_open
            os.environ.pop("STBL_TEST_IMAGES", None)
        return box.get("env")
    e1 = open_env(lambda ck, p=1: {"STBL_TEST_IMAGES": "1"})
    check("engine sets it before the load", e1 == "1", f"stbl_open saw {e1!r}")
    e0 = open_env(lambda ck, p=1: {})
    check("engine with none", e0 is None, f"stbl_open saw {e0!r}")
    # counter-examples
    real = serve.image_load_env

    def no_parallel_rule(ck, parallel=1):
        fn = getattr(model_registry.vision_module(ck), "load_env", None)
        return dict(fn(ck)) if fn and model_registry.images_refused(ck) is None else {}
    caught("the --parallel rule left out", with_registry(with_env, None, lambda: no_parallel_rule("/ck", 2)) != {})

    def no_refusal_rule(ck, parallel=1):
        fn = getattr(model_registry.vision_module(ck), "load_env", None)
        return dict(fn(ck)) if fn and parallel <= 1 else {}
    caught("the images_refused rule left out", with_registry(with_env, "no", lambda: no_refusal_rule("/ck", 1)) != {})
    caught("the hook after the load", open_env(lambda ck, p=1: {}) != "1")
    serve.image_load_env = real
    print(f"fails {R['fail']}, uncaught {R['uncaught']}")
    return 0 if not R["fail"] and not R["uncaught"] else 1


if __name__ == "__main__":
    sys.exit(main())
