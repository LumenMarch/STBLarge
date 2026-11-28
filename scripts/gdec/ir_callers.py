"""STBL_GDEC machine-code pre-check on a Mac (clang / libc++, not Sparky's GCC / libstdc++): from the -O0 LLVM IR of stbl/model.cu
(no inlining, so a call is a use), the direct callers of the template instances and functions the protected f12_open / ent_open /
DsRecipe::load share with the new code. Prints, per watched name, its callers; exits 1 when a gdec_* function calls one.
  ir_callers.py MODEL.ll
  MODEL.ll: clang++ -S -emit-llvm -O0 -std=c++17 -w -I<hostcheck>/inc -I<hostcheck>/inc-mac -include <hostcheck>/prelude.h -x c++ model.cu"""
import re
import subprocess
import sys

WATCH = [  # (label, a regular expression on the demangled callee)
    ("ExpertLayout copy assignment", r"ExpertLayout::operator=\(.*ExpertLayout const&\)"),
    ("vector<vector<unsigned int>> members", r"std::__1::vector<std::__1::vector<unsigned int"),
    ("vector<int> fill constructor / assign / append", r"std::__1::vector<int, std::__1::allocator<int> ?>::(vector(\[abi:\w+\])?\(unsigned long, int const&\)|assign|__append|__construct_at_end(\[abi:\w+\])?\(unsigned long, int const&\))"),
    ("vector<ExpertLayout> members", r"std::__1::vector<ExpertLayout"),
]
text = open(sys.argv[1]).read()
funcs = {}  # mangled name -> set of callee mangled names
cur = None
for ln in text.split("\n"):
    m = re.match(r"define .*@(\"?[\w.$]+\"?)\(", ln)
    if m:
        cur = m.group(1).strip('"')
        funcs[cur] = set()
    elif ln.startswith("}"):
        cur = None
    elif cur:
        for c in re.findall(r"(?:call|invoke) [^@]*@(\"?[\w.$]+\"?)\(", ln):
            funcs[cur].add(c.strip('"'))
names = sorted(set(funcs) | {c for v in funcs.values() for c in v})
dem = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
D = dict(zip(names, dem))
bad = 0
for label, rx in WATCH:
    hits = [n for n in names if re.search(rx, D[n])]
    hit = set(hits)
    callers = sorted({D[f] for f, cs in funcs.items() if f not in hit and cs & hit})  # (not the instances' calls among themselves)
    callers = [re.sub(r"\(.*", "", c.replace("(anonymous namespace)::", "")) for c in callers]
    callers = [c for c in callers if not re.search(rx, c)]
    gd = [c for c in callers if "gdec" in c.lower()]
    bad += bool(gd)
    print(f"{label}: {len(hits)} instance(s); callers {sorted(set(callers))}{'  <- gdec code calls it' if gd else ''}")
print("FAIL: new code calls a watched instance" if bad else "PASS: no gdec function calls a watched instance")
sys.exit(1 if bad else 0)
