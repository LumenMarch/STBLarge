"""STBL_ENT: uring_loop_ent (stbl/core/ent_store.cu) must be uring_loop (stbl/core/io_uring.cu) line for line outside its hooks.
A hook is a block between "// ENT {" and "// ENT }": its "//O " lines are the lines of uring_loop it replaces (none: an
insertion), its other lines are new. Prints the first difference and exits 1; exits 0 when the copy is in step.
  check_loop_copy.py [REPO]"""
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."


def body(path, head):
    s = open(f"{root}/{path}").read().split("\n")
    i = next(k for k, l in enumerate(s) if l == head)
    j = next(k for k in range(i, len(s)) if s[k] == "}")
    return s[i:j + 1]


orig = body("stbl/core/io_uring.cu", "// STBL_URING: the reader thread.")
copy = body("stbl/core/ent_store.cu", "// ENT {")
out, inb, hooks = [], False, 0
for l in copy:
    t = l.strip()
    if t == "// ENT {":
        inb, hooks = True, hooks + 1
    elif t == "// ENT }":
        inb = False
    elif inb:
        if t.startswith("//O "):
            out.append(l.replace("//O ", "", 1))
    else:
        out.append(l)
for k, (a, b) in enumerate(zip(orig, out)):
    if a != b:
        print(f"uring_loop_ent differs from uring_loop at line {k + 1} of the function:\n  uring_loop:     {a}\n  uring_loop_ent: {b}")
        sys.exit(1)
if len(orig) != len(out):
    print(f"uring_loop_ent has {len(out)} lines outside its hooks, uring_loop {len(orig)}")
    sys.exit(1)
print(f"uring_loop_ent = uring_loop outside its {hooks} hooks ({len(orig)} lines)")
