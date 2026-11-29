"""STBL_GDEC: the copies in stbl/core/gdec_store.cu must be their originals in stbl/core/ent_store.cu line for line outside their
hooks. A copy starts after its line "// GDEC copy of <name>" and ends at the first line "}"; a hook is a block between "// GDEC {"
and "// GDEC }": its "//G " lines are the original lines it replaces (none: an insertion), its other lines are new. The original
starts at the copy's first "//G " line and ends at the first line "}" after it. Prints each copy's result; exits 1 on the first
difference.
  check_gdec_copy.py [REPO]"""
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
orig_src = open(f"{root}/stbl/core/ent_store.cu").read().split("\n")
copy_src = open(f"{root}/stbl/core/gdec_store.cu").read().split("\n")
copy_src += open(f"{root}/stbl/core/gdec_reader.cuh").read().splitlines()
NAMES = ["ent_hist", "ents::worker", "ent_read_bytes", "ent_start", "ent_cache_check", "ent_bufs", "uring_loop_ent"]
bad = 0
for name in NAMES:
    head = f"// GDEC copy of {name}"
    if copy_src.count(head) != 1:
        print(f"{name}: {copy_src.count(head)} lines '{head}' in gdec_store.cu")
        sys.exit(1)
    i = copy_src.index(head) + 1
    j = next(k for k in range(i, len(copy_src)) if copy_src[k] == "}")
    copy = copy_src[i:j + 1]
    out, inb, hooks = [], False, 0
    for ln in copy:
        t = ln.strip()
        if t == "// GDEC {":
            inb, hooks = True, hooks + 1
        elif t == "// GDEC }":
            inb = False
        elif inb:
            if t.startswith("//G "):
                out.append(ln.replace("//G ", "", 1))
        else:
            out.append(ln)
    sig = out[0]
    if orig_src.count(sig) != 1:
        print(f"{name}: its first line '{sig}' is in ent_store.cu {orig_src.count(sig)} times")
        sys.exit(1)
    a = orig_src.index(sig)
    b = next(k for k in range(a, len(orig_src)) if orig_src[k] == "}")
    orig = orig_src[a:b + 1]
    for k, (x, y) in enumerate(zip(orig, out)):
        if x != y:
            print(f"{name}: the copy differs at line {k + 1} of the function:\n  original: {x}\n  copy:     {y}")
            sys.exit(1)
    if len(orig) != len(out):
        print(f"{name}: the copy has {len(out)} lines outside its hooks, the original {len(orig)}")
        sys.exit(1)
    print(f"{name}: copy = original outside its {hooks} hooks ({len(orig)} lines)")
print(f"all {len(NAMES)} copies in step")
