"""A conversation's engine state on disk, for the terminal chat's /save and /load and serve's POST /slots/{id}?action=save /
restore (llama.cpp server's slot save / restore). A save is two files beside each other: <name>.json (the conversation and its
session's tokens) and <name>.state (the engine state, stbl_state_save's bytes). A state is read back only by the same engine build
(lib md5) and model; otherwise the record alone is read (the conversation is then prefilled again)."""

import json
import os
import re
import time
from array import array

import numpy as np

FORMAT = "stblarge-chat 1"
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")  # no path separator, no leading dot


def path_of(d, name):
    """The base path of save `name` in directory d; ValueError for a name that is not one plain file name inside d."""
    if not NAME_RX.fullmatch(name or ""):
        raise ValueError(f"invalid file name {name!r} (letters, digits, '.', '_', '-'; at most 64, not starting with '.')")
    base = os.path.join(os.path.realpath(d), name)
    if os.path.dirname(os.path.realpath(base + ".json")) != os.path.realpath(d):
        raise ValueError(f"invalid file name {name!r}")
    return base


def save(eng, sess, base, record):
    """Writes the record (a dict: what the caller keeps, e.g. its messages and settings) and, when sess has an engine state (it is
    the engine's or saved in memory), that state and the session's tokens. Returns (tokens saved, state bytes written)."""
    os.makedirs(os.path.dirname(base), exist_ok=True)
    data = {"format": FORMAT, "model": os.path.abspath(eng.ckpt_path), "lib_md5": eng.lib_md5, "ctx": eng.ctx, "time": time.time(), **record}
    n, nbytes = 0, 0
    if sess is not None and sess.turns and (eng.cur is sess or sess.state is not None):
        buf = eng.save_state() if eng.cur is sess else sess.state
        buf.tofile(base + ".state.part")
        os.replace(base + ".state.part", base + ".state")
        data["session"] = {"msgs": sess.msgs, "tools": sess.tools, "think": sess.think, "pending": list(sess.pending),
                           "hist": list(sess.hist), "state_bytes": int(buf.nbytes)}
        if getattr(sess, "imgs", None):  # the images among its tokens (their positions: the state holds none)
            data["session"]["imgs"] = [[s, n, key, list(grid)] for s, n, key, grid in sess.imgs]
        n, nbytes = len(sess.hist), int(buf.nbytes)
    with open(base + ".json.part", "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(base + ".json.part", base + ".json")
    return n, nbytes


def load(eng, base, Session, sid):
    """(record, session or None, why not): the saved record; with its state readable by this engine, a Session `sid` holding it
    (put in eng's store: the conversation goes on from there). OSError / ValueError when there is no such save or it is not one."""
    with open(base + ".json") as f:
        data = json.load(f)
    if data.get("format") != FORMAT:
        raise ValueError("not a session file of this version")
    if data["model"] != os.path.abspath(eng.ckpt_path):
        raise ValueError(f"it was saved with {os.path.basename(str(data['model']).rstrip('/'))}, not this model: restore it where that "
                         "model is served")
    ses = data.get("session")
    if not ses:
        return data, None, "no engine state saved"
    if data["lib_md5"] != eng.lib_md5:
        return data, None, "saved by another engine build"
    buf = np.fromfile(base + ".state", np.uint8) if os.path.isfile(base + ".state") else None
    if buf is None or buf.nbytes != ses["state_bytes"]:
        return data, None, "its state file is missing or of another size"
    if len(ses["hist"]) >= eng.max_len():
        return data, None, "longer than this server's context"
    eng.drop(sid)  # only now: a save that cannot be restored leaves the conversation sid as it was
    sess = eng.store.put(Session(sid))
    sess.msgs, sess.tools, sess.think = ses["msgs"], ses["tools"], ses["think"]
    sess.pending, sess.hist, sess.state, sess.turns = list(ses["pending"]), array("i", ses["hist"]), buf, 1
    sess.imgs = [(int(s), int(n), str(key), tuple(int(v) for v in grid)) for s, n, key, grid in ses.get("imgs", [])]
    return data, sess, None
