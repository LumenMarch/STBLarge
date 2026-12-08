"""A derived copy against the checkpoint it was made from, by content (core/content_id.h, core/derived_store.cu), on the Mac:
no GPU, no engine library. A small stand-in checkpoint (two shards: three main layers' experts and attention matrices, a draft
head's experts and one more matrix) is converted by this tree's f12conv and f12resconv; then the checks the load makes:
  - content_id.h itself (a C++ driver built against it): a shard's sha256 from a Hugging Face cache link (a 40-digit git blob
    id not taken), from `hf download --local-dir`'s note (taken while the file is not newer; a git etag not taken), none in a
    plain directory; the converter writes it into the manifest where it is known;
  - a shard whose contents changed (same name, size and header) is refused by its sha256 where both are known, and by the cover
    check (every layer: one block's official bytes against the CRC32C of them the converter noted, as core/f12_store.cu does)
    where they are not; a copy whose shards did not change, the main model's matrices here, is still taken;
  - a manifest without the sha256s (an old one) is checked by the cover, then written back with them (into the manifest, or a
    side file in the state directory when the copy's directory cannot be written), after which a changed shard is refused.
Counter-examples: each check turned off must let a changed checkpoint through.
usage: python3 stbl/test_copy_source.py   (exit 0 when all hold; c++ builds the converters and the driver: CXX overrides it)"""
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CXX = os.environ.get("CXX", "c++")
RESULTS = {"fail": 0, "uncaught": 0}
P = "model.language_model."
EXPERT_PATS = [P + "layers.{L}.mlp.experts.gate_up_proj", P + "layers.{L}.mlp.experts.down_proj",
               "mtp.layers.{L}.mlp.experts.gate_up_proj", "mtp.layers.{L}.mlp.experts.down_proj"]
RES_PATS = [P + "layers.{L}.self_attn.q_proj.weight"]
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")

DRIVER = r'''
#include "core/content_id.h"
#include <fstream>
#include <iostream>
// sha CKPT NAME | check CKPT MANIFEST STATE | writeback CKPT MANIFEST STATE: what core/derived_store.cu does with them
int main(int argc, char **argv) {
    const std::string cmd = argv[1];
    if (cmd == "sha") return std::cout << stblid::content_sha256(argv[2], argv[3]) << "\n", 0;
    const std::string ckpt = argv[2], man = argv[3], state = argv[4];
    std::ifstream in(man);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::istringstream ls0(text);
    std::map<std::string, std::string> shas;
    std::vector<std::string> names;
    for (std::string line; std::getline(ls0, line);) {
        std::istringstream ls(line);
        std::string key, name, size, crc, sha;
        ls >> key >> name >> size >> crc >> sha;
        if (key != "shard") continue;
        names.push_back(name);
        if (stblid::is_sha256(sha)) shas[name] = sha;
    }
    std::map<std::string, std::string> add;
    std::string now, was;
    const std::string diff = stblid::check_contents(ckpt, shas, stblid::read_side(state, man), names, &now, &was, &add);
    if (cmd == "check") return std::cout << (diff.empty() ? "same " + std::to_string(add.size()) : "differs " + diff) << "\n", 0;
    if (!diff.empty()) return std::cout << "differs " << diff << "\n", 0;
    if (stblid::write_through(man, stblid::with_shas(text, add))) return std::cout << "manifest\n", 0;
    return std::cout << (stblid::write_side(state, man, add) ? "side" : "none") << "\n", 0;
}
'''


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}", flush=True)
    RESULTS["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {detail}", flush=True)
    RESULTS["uncaught"] += not ok


def crc32c(data, crc=0):
    if not hasattr(crc32c, "t"):
        t = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
            t.append(c)
        crc32c.t = t
    t, c = crc32c.t, crc ^ 0xFFFFFFFF
    for b in data:
        c = t[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def bf16(a):
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def tensors():
    main = []
    for L in range(3):
        main += [(P + f"layers.{L}.mlp.experts.gate_up_proj", (4, 64, 1024)), (P + f"layers.{L}.mlp.experts.down_proj", (4, 32, 1024)),
                 (P + f"layers.{L}.self_attn.q_proj.weight", (64, 512))]
    draft = [("mtp.layers.0.mlp.experts.gate_up_proj", (4, 64, 1024)), ("mtp.layers.0.mlp.experts.down_proj", (4, 32, 1024)),
             ("mtp.fc.weight", (32, 512))]
    return main, draft


def write_shard(path, ts, seed):
    """A safetensors file of ts (name, shape) with values of seed: the same names, shapes and so header for any seed."""
    r = np.random.default_rng(seed)
    hdr, off, blobs = {}, 0, []
    for name, shape in ts:
        b = bf16(r.normal(0, 0.02, size=shape)).tobytes()
        hdr[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def checkpoint(d, seeds=(1, 2)):
    os.makedirs(d)
    main, draft = tensors()
    for name, ts, seed in zip(SHARDS, (main, draft), seeds):
        write_shard(os.path.join(d, name), ts, seed)
    wm = {n: SHARDS[0] for n, _ in main}
    wm.update({n: SHARDS[1] for n, _ in draft})
    json.dump({"weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump({"model_type": "qwen4_exp"}, open(os.path.join(d, "config.json"), "w"))


def sha256_file(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def hf_snapshot(root, src):
    """src's files as a Hugging Face cache snapshot: each a link to blobs/<sha256> (the small files to a 40-digit name, as git
    files are). Returns the snapshot directory."""
    snap = os.path.join(root, "snapshots", "0" * 40)
    os.makedirs(snap)
    os.makedirs(os.path.join(root, "blobs"), exist_ok=True)
    for f in os.listdir(src):
        p = os.path.join(src, f)
        name = sha256_file(p) if f.endswith(".safetensors") else sha256_file(p)[:40]
        shutil.copy(p, os.path.join(root, "blobs", name))
        os.symlink(os.path.join("..", "..", "blobs", name), os.path.join(snap, f))
    return snap


def run(cmd, **kw):
    r = subprocess.run(["nice", "-n", "15", *cmd], capture_output=True, text=True, timeout=600, **kw)
    return r.returncode, r.stdout + r.stderr


def convert(bins, ckpt):
    rc1, o1 = run([bins["f12conv"], "--threads", "1", "--min-free-gb", "0", "--model-type", "qwen4_exp", "--tag", "t", ckpt, ckpt + ".f12", *EXPERT_PATS])
    rc2, o2 = run([bins["f12resconv"], "--min-free-gb", "0", "--model-type", "qwen4_exp", "--tag", "t", ckpt, ckpt + ".f12res", *RES_PATS])
    if rc1 or rc2:
        sys.exit(f"the converters failed: {o1[-600:]} {o2[-600:]}")


def manifest(path):
    return open(path).read().splitlines()


def cover_f12(ckpt, copy, rng):
    """core/f12_store.cu's cover check: every layer file, one block's official bytes now against index.bin's CRC32C of them.
    Returns the first layer that differs (None: all the same)."""
    lines = manifest(os.path.join(copy, "f12.manifest"))
    kv = {w[0]: w[1:] for w in (ln.split() for ln in lines) if w}
    experts, blocks = int(kv["experts"][0]), int(kv["blocks"][0])
    layers, src = [], {}
    for w in (ln.split() for ln in lines):
        if w and w[0] == "layer":
            layers.append(int(w[1]))
        elif w and w[0] == "src":
            src[int(w[1]), int(w[2])] = (w[4], int(w[5]), int(w[6]), int(w[7]))
    idx = open(os.path.join(copy, "index.bin"), "rb").read()
    for ordinal, L in enumerate(layers):
        e, p = rng.randrange(experts), rng.randrange(blocks)
        shard, off, rows, k = src[L, p]
        with open(os.path.join(ckpt, shard), "rb") as f:
            f.seek(off + e * rows * k * 2)
            now = crc32c(f.read(rows * k * 2))
        was = struct.unpack_from("<I", idx, ((ordinal * experts + e) * blocks + p) * 16 + 4)[0]
        if now != was:
            return L
    return None


def cover_res(ckpt, copy, made_from):
    """The residual stores' cover check: for each shard the matrices come from, its smallest one decoded and compared with the
    checkpoint's bytes now. Decoded, a matrix gives the bytes it was made from (made_from, the checkpoint at conversion): so the
    comparison is of those with the bytes now. Returns the first matrix that differs."""
    pick = {}
    for w in (ln.split() for ln in manifest(os.path.join(copy, "res.manifest"))):
        if w and w[0] == "mat":
            name, shard, off, rows, k = w[1], w[2], int(w[3]), int(w[4]), int(w[5])
            if shard not in pick or rows * k < pick[shard][3] * pick[shard][4]:
                pick[shard] = (name, shard, off, rows, k)
    for name, shard, off, rows, k in pick.values():
        a = open(os.path.join(ckpt, shard), "rb").read()[off:off + rows * k * 2]
        b = open(os.path.join(made_from, shard), "rb").read()[off:off + rows * k * 2]
        if a != b:
            return name
    return None


def header_check(ckpt, man):
    """The check before this one (core/derived_store.cu): every shard line's size and header CRC32C."""
    for w in (ln.split() for ln in manifest(man)):
        if w and w[0] == "shard":
            p = os.path.join(ckpt, w[1])
            raw = open(p, "rb").read()
            hl = struct.unpack_from("<Q", raw)[0]
            if len(raw) != int(w[2]) or f"{crc32c(raw[:8 + hl]):08x}" != w[3]:
                return False
    return True


def link_dir(src, dst):
    """dst: src's files as hard links (a new directory made of the old one's files)."""
    os.makedirs(dst)
    for f in os.listdir(src):
        os.link(os.path.join(src, f), os.path.join(dst, f))


def main():
    root = tempfile.mkdtemp(prefix="stbl-copy-source-")
    print(f"work: {root}", flush=True)
    bins = {}
    for name, srcs in (("f12conv", ["f12conv.cpp", "safetensors.cpp"]), ("f12resconv", ["f12resconv.cpp", "safetensors.cpp"])):
        crc = ["-march=armv8-a+crc"] if os.uname().machine in ("aarch64", "arm64") else ["-msse4.2"]
        rc, out = run([CXX, "-O2", "-std=c++17", "-pthread", *crc, "-I.", *srcs, "-o", os.path.join(root, name)], cwd=HERE)
        if rc:
            sys.exit(f"{name} does not build: {out[-1500:]}")
        bins[name] = os.path.join(root, name)
    open(os.path.join(root, "driver.cpp"), "w").write(DRIVER)
    rc, out = run([CXX, "-O1", "-std=c++17", "-I", HERE, os.path.join(root, "driver.cpp"), "-o", os.path.join(root, "driver")])
    if rc:
        sys.exit(f"the driver does not build: {out[-1500:]}")
    drv = os.path.join(root, "driver")
    state = os.path.join(root, "state")

    def d(*a):
        return run([drv, *a])[1].strip()

    # 1: where a shard's sha256 comes from
    plain = os.path.join(root, "plain")
    checkpoint(plain)
    hf = hf_snapshot(os.path.join(root, "hub", "models--x--y"), plain)
    want = sha256_file(os.path.join(plain, SHARDS[0]))
    local = os.path.join(root, "local")
    link_dir(plain, local)
    meta = os.path.join(local, ".cache", "huggingface", "download")
    os.makedirs(meta)
    for f in SHARDS:
        open(os.path.join(meta, f + ".metadata"), "w").write(f"{'1' * 40}\n{sha256_file(os.path.join(plain, f))}\n{os.stat(os.path.join(local, f)).st_mtime + 5}\n")
    open(os.path.join(meta, "config.json.metadata"), "w").write(f"{'1' * 40}\n{'2' * 40}\n{os.stat(os.path.join(local, 'config.json')).st_mtime + 5}\n")
    got = {"cache link": d("sha", hf, SHARDS[0]), "git blob link": d("sha", hf, "config.json"), "local-dir note": d("sha", local, SHARDS[0]),
           "git etag note": d("sha", local, "config.json"), "plain": d("sha", plain, SHARDS[0])}
    say("source.sha256_where_known", got == {"cache link": want, "git blob link": "", "local-dir note": want, "git etag note": "", "plain": ""}, f"{got}")
    newer = os.path.join(root, "local-newer")
    link_dir(plain, newer)
    os.makedirs(os.path.join(newer, ".cache", "huggingface", "download"))
    open(os.path.join(newer, ".cache", "huggingface", "download", SHARDS[0] + ".metadata"), "w").write(f"{'1' * 40}\n{want}\n{os.stat(os.path.join(newer, SHARDS[0])).st_mtime - 60}\n")
    caught("source.note_older_than_the_file", d("sha", newer, SHARDS[0]) == "", "a note written before the file changed is not taken")

    # 2: the converters write the sha256 where it is known, not where it is not
    convert(bins, hf)
    convert(bins, plain)
    hf_lines = [ln.split() for ln in manifest(hf + ".f12/f12.manifest") if ln.startswith("shard ")]
    pl_lines = [ln.split() for ln in manifest(plain + ".f12/f12.manifest") if ln.startswith("shard ")]
    say("source.converter_writes_it", all(len(w) == 5 and w[4] == sha256_file(os.path.join(plain, w[1])) for w in hf_lines) and all(len(w) == 4 for w in pl_lines),
        f"cache: {[w[4][:12] if len(w) == 5 else None for w in hf_lines]}; plain: {[len(w) for w in pl_lines]} fields")

    # 3: a checkpoint updated in place: a new plain directory of the draft head's shard changed (same name, size, header) and the main one linked,
    # its copies the old ones linked: the f12 copy (it holds the draft head's experts) refused by the cover, the res copy (the
    # main model's matrices) still taken
    new = os.path.join(root, "new")
    os.makedirs(new)
    for f in os.listdir(plain):
        if f != SHARDS[1]:
            os.link(os.path.join(plain, f), os.path.join(new, f))
    write_shard(os.path.join(new, SHARDS[1]), tensors()[1], 99)
    link_dir(plain + ".f12", new + ".f12")
    link_dir(plain + ".f12res", new + ".f12res")
    rng = random.Random(7)
    hdr_ok = header_check(new, new + ".f12/f12.manifest")
    f12_bad, res_bad = cover_f12(new, new + ".f12", rng), cover_res(new, new + ".f12res", plain)
    say("source.changed_draft_head_refused", hdr_ok and f12_bad == 3, f"names, sizes and headers the same {hdr_ok}; the cover check stops at layer {f12_bad}")
    say("source.unchanged_main_model_taken", res_bad is None and cover_f12(plain, plain + ".f12", rng) is None, f"res copy: {res_bad or 'the same'}")
    caught("source.header_check_alone", header_check(new, new + ".f12/f12.manifest"), "the earlier check (sizes and headers) takes the changed checkpoint")
    main_changed = os.path.join(root, "new-main")
    os.makedirs(main_changed)
    for f in os.listdir(plain):
        if f != SHARDS[0]:
            os.link(os.path.join(plain, f), os.path.join(main_changed, f))
    write_shard(os.path.join(main_changed, SHARDS[0]), tensors()[0], 98)
    say("source.changed_main_model_refused_by_res", cover_res(main_changed, plain + ".f12res", plain) is not None, "the res copy's cover finds the main shard changed")

    # 4: the cache layout: a blob replaced by other contents of the same size and header is refused by its sha256; the res copy,
    # whose manifest names only the main shard, is still taken
    hub2 = os.path.join(root, "hub2", "models--x--y")
    snap2 = hf_snapshot(hub2, plain)
    convert(bins, snap2)
    other = os.path.join(root, "other-draft.safetensors")
    write_shard(other, tensors()[1], 99)
    blob = os.path.join(hub2, "blobs", sha256_file(other))
    shutil.copy(other, blob)
    os.unlink(os.path.join(snap2, SHARDS[1]))
    os.symlink(os.path.join("..", "..", "blobs", os.path.basename(blob)), os.path.join(snap2, SHARDS[1]))
    f12 = d("check", snap2, snap2 + ".f12/f12.manifest", state)
    res = d("check", snap2, snap2 + ".f12res/res.manifest", state)
    say("source.cache_changed_blob_refused", f12 == f"differs {SHARDS[1]}" and res.startswith("same"), f"f12: {f12}; res: {res}")
    caught("source.sha256_not_compared", header_check(snap2, snap2 + ".f12/f12.manifest"), "without the sha256 the changed blob passes the earlier check")
    # stblarge run's view (cli.py _stale): the same copy is stale, so it is made again before the load
    sys.path.insert(0, HERE)
    import cli
    step = {"copy": ".f12", "done": "f12.manifest", "format": "stbl-f12 1"}
    why, fine = cli._stale(step, snap2), cli._stale(step, hf)
    say("source.cli_sees_it", why is not None and "contents" in why and fine is None, f"changed: {why}; unchanged: {fine}")
    keep = cli.content_sha256
    cli.content_sha256 = lambda ckpt, name: None
    try:
        caught("source.cli_without_contents", cli._stale(step, snap2) is None, "without the sha256 the CLI takes the stale copy")
    finally:
        cli.content_sha256 = keep

    # 5: an old manifest (no sha256): the cover check, then written back; after that a changed blob is refused by its sha256
    hub3 = os.path.join(root, "hub3", "models--x--y")
    snap3 = hf_snapshot(hub3, plain)
    convert(bins, snap3)
    man = snap3 + ".f12/f12.manifest"
    old = "\n".join(" ".join(ln.split()[:4]) if ln.startswith("shard ") else ln for ln in manifest(man)) + "\n"
    open(man, "w").write(old)
    before = d("check", snap3, man, state)
    cov = cover_f12(snap3, snap3 + ".f12", rng)
    wrote = d("writeback", snap3, man, state) if cov is None else "not written"
    after = [ln.split() for ln in manifest(man) if ln.startswith("shard ")]
    say("source.old_manifest_written_back", before == "same 2" and cov is None and wrote == "manifest" and all(len(w) == 5 for w in after),
        f"before: {before}; cover {cov or 'the same'}; written to the {wrote}; now {[len(w) for w in after]} fields")
    blob3 = os.path.join(hub3, "blobs", sha256_file(other))
    shutil.copy(other, blob3)
    os.unlink(os.path.join(snap3, SHARDS[1]))
    os.symlink(os.path.join("..", "..", "blobs", os.path.basename(blob3)), os.path.join(snap3, SHARDS[1]))
    say("source.after_write_back_refused", d("check", snap3, man, state) == f"differs {SHARDS[1]}", "")
    # the same with a copy directory that cannot be written: the side file in the state directory
    hub4 = os.path.join(root, "hub4", "models--x--y")
    snap4 = hf_snapshot(hub4, plain)
    convert(bins, snap4)
    man4 = snap4 + ".f12/f12.manifest"
    old4 = "\n".join(" ".join(ln.split()[:4]) if ln.startswith("shard ") else ln for ln in manifest(man4)) + "\n"
    open(man4, "w").write(old4)
    os.chmod(snap4 + ".f12", 0o555)
    try:
        wrote4 = d("writeback", snap4, man4, state)
        blob4 = os.path.join(hub4, "blobs", sha256_file(other))
        shutil.copy(other, blob4)
        os.unlink(os.path.join(snap4, SHARDS[1]))
        os.symlink(os.path.join("..", "..", "blobs", os.path.basename(blob4)), os.path.join(snap4, SHARDS[1]))
        side = d("check", snap4, man4, state)
        nostate = d("check", snap4, man4, os.path.join(root, "no-state"))
    finally:
        os.chmod(snap4 + ".f12", 0o755)
    say("source.side_file_when_not_writable", wrote4 == "side" and side == f"differs {SHARDS[1]}", f"written to the {wrote4}; then {side}")
    caught("source.side_file_not_read", nostate.startswith("same"), f"without the side file: {nostate}")
    print(f"test_copy_source: {RESULTS['fail']} failed, {RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if RESULTS["fail"] or RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
