"""stblarge run's answers and its chat in the terminal, as `ollama run` has them, on serve.py's Engine (no HTTP): each answer is
one Engine.chat turn, so the sampling, thinking, response_format and draft_accept_ratio code is serve's.

One answer: a prompt on the command line (-p, or the words after MODEL, with stdin's text before them when stdin is not a
terminal), or stdin's text alone. Without a prompt and with stdin a terminal: the chat. Its line editing and history are
readline's (the history file: $XDG_STATE_HOME/stblarge/history, else ~/.local/state/stblarge/history); a line starting with
three double quotes starts a message of several lines, a line ending with them ends it. Ctrl+C while an answer streams stops
the engine at its next verify forward (the answer so far stays in the conversation, closed as a cut answer) and goes back to the
prompt; at the prompt Ctrl+C drops what was typed, and a Ctrl+C right after a Ctrl+C ends the chat, as Ctrl+D and /bye do. /? lists the
commands: /set (sampling, thinking, system prompt, draft_accept_ratio, verbose, format json), /show, /clear, /save and /load
(the conversation and its engine state on disk, under the state directory's chats/, resumed with only the new turn prefilled).
On a terminal what the engine writes to stderr (the library's own lines, serve's log) goes to run.log beside the history file, not
between the words of an answer (--log shows it here); an error that ends the run shows its text, then the log's path and last lines.
"""

import faulthandler
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
from array import array

import numpy as np

GREY, BOLD, RESET = "\033[90m", "\033[1m", "\033[0m"
HELP = """Available Commands:
  /set            Set session variables
  /show           Show model information
  /load <name>    Load a saved session (without a name: list them)
  /save <name>    Save the session (its engine state too)
  /clear          Clear session context
  /bye            Exit
  /?, /help       Help for a command
  /? shortcuts    Help for keyboard shortcuts

Use \"\"\" to begin a multi-line message."""
HELP_SET = """Available Commands:
  /set temperature <T>     Sample at temperature T (0 or none: greedy, the model's own tokens)
  /set top_k <K>           Keep the K most likely tokens when sampling (none: all)
  /set top_p <P>           Keep the most likely tokens up to probability P when sampling (none: all)
  /set seed <N>            Sampling seed (none: a new one each answer)
  /set think [on|off|<effort>]  Thinking mode (an effort the model's chat format takes, e.g. low)
  /set nothink             Thinking off
  /set system <text>       Set the system message (\"\"\" for several lines; /set system none drops it)
  /set accept <R>          draft_accept_ratio: also accept drafts at least R times as likely as the top token (1: off)
  /set format json         Answer in JSON
  /set noformat            Answer freely
  /set verbose             Show the speed after each answer
  /set quiet               Do not show it
  /set hidethinking        Do not show the reasoning
  /set showthinking        Show it (grey)
  /set contextshift on|off Drop the earliest turns when the conversation no longer fits
  /set history|nohistory   Keep typed lines in the history or not
  /set parameter <name> <value>  Same as /set <name> <value> (temperature, top_k, top_p, seed)"""
HELP_SHOW = """Available Commands:
  /show info         Show details for this model
  /show parameters   Show the session's settings
  /show system       Show the system message
  /show context      Show how much of the context the conversation uses"""
HELP_KEYS = """Available keyboard shortcuts:
  Ctrl + a            Move to the beginning of the line (Home)
  Ctrl + e            Move to the end of the line (End)
  Alt + b / Alt + f   Move back / forward one word
  Ctrl + k            Delete the text after the cursor
  Ctrl + u            Delete the text before the cursor
  Ctrl + w            Delete the word before the cursor
  Up / Down           Earlier / later lines from the history
  Ctrl + r            Search the history

  Ctrl + l            Clear the screen
  Ctrl + c            Stop the answer; at the prompt: drop the line (again right after: exit)
  Ctrl + d            Exit (/bye)"""
SAMPLING = ("temperature", "top_k", "top_p", "seed")
NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def history_path():
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "stblarge", "history")


def log_path():
    """The engine's log of stblarge run on a terminal: beside the history file."""
    return os.path.join(os.path.dirname(history_path()), "run.log")


TERM = None  # the terminal while Quiet holds stderr: our own messages go here


class Quiet:
    """stblarge run on a terminal: file descriptor 2 (where the library writes its own lines, and Python's sys.stderr with
    serve's log) goes to a log file, so nothing lands between the words of an answer. TERM, a copy of the terminal's descriptor,
    takes our own messages (say), the load's progress line and Python's fatal-error reports (faulthandler); an error that ends
    the run is shown there with the log's last lines and its path (failed)."""

    def __init__(self, path):
        self.path, self.log = path, None

    def start(self):
        global TERM
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.log = open(self.path, "w", buffering=1, errors="backslashreplace")
        except OSError as e:
            say(f"the engine's log not kept ({self.path}: {e.strerror}): its lines show here")
            return False
        sys.stderr.flush()
        TERM = os.fdopen(os.dup(2), "w", buffering=1, encoding=sys.stderr.encoding, errors="backslashreplace")
        os.dup2(self.log.fileno(), 2)
        faulthandler.enable(file=TERM)
        return True

    def failed(self, e, n=12):
        """The run ends with e: its message (a SystemExit's text, else the traceback), then the log's last n lines and its path."""
        if isinstance(e, KeyboardInterrupt) or (isinstance(e, SystemExit) and e.code in (None, 0, 130)):
            return
        if isinstance(e, SystemExit):
            if isinstance(e.code, str):
                print(e.code, file=TERM, flush=True)
        else:
            traceback.print_exception(e, file=TERM)
        sys.stderr.flush()
        try:
            with open(self.path, errors="replace") as f:
                lines = f.read().splitlines()[-n:]
        except OSError:
            lines = []
        say(f"the engine's log: {self.path}" + (", its last lines:" if lines else ""))
        if lines:
            print("\n".join(lines), file=TERM, flush=True)


def think_mode(level):
    """The engine's thinking_mode for --think / /set think: on, off or an effort; None for a value that names none."""
    v = str(level).strip().lower()
    if v in ("", "on", "true", "yes", "1"):
        return "thinking"
    if v in ("off", "false", "no", "0"):
        return "chat"
    return f"thinking:{v}" if re.fullmatch(r"[a-z]+", v) else None


class Printer:
    """An answer's text on stdout as it grows (serve's Streamer: what may still turn into a stop string or a special token
    waits): the reasoning between "Thinking..." and "...done thinking." (grey on a terminal; none with hide)."""

    def __init__(self, srv, eng, think, hide):
        self.sm, self.hide, self.state, self.t_first = srv.Streamer(eng, think), hide, None, None
        self.tty = sys.stdout.isatty()
        self.n_answer = 0

    def grey(self, s):
        return f"{GREY}{s}{RESET}" if self.tty else s

    def emit(self, out):
        if self.t_first is None:
            self.t_first = time.monotonic()
        for k, v in self.sm.deltas(out):
            if k == "reasoning_content":
                if self.hide:
                    continue
                if self.state is None:
                    sys.stdout.write(self.grey("Thinking...\n"))
                    self.state = "r"
                sys.stdout.write(self.grey(v))
            else:
                if self.state == "r":
                    sys.stdout.write(self.grey("\n...done thinking.\n\n"))
                    self.state = "lead"
                if self.state == "lead":  # the newlines the answer starts with after the reasoning: the line above has them
                    v = v.lstrip("\n")
                    if not v:
                        continue
                self.state = "c"
                self.n_answer += len(v)
                sys.stdout.write(v)
            sys.stdout.flush()


class Stop:
    """Ctrl+C while an answer streams: the turn ends at the engine's next verify forward. t: when Python's handler ran (the turn
    stops from then); key: when the signal arrived. Python runs a handler only once the C call in progress returns (a verify
    forward, or a whole prefill), so the key's time is taken apart: signal.set_wakeup_fd has the signal's C handler write its
    number to a pipe at once, and a thread reading the pipe notes the time."""

    def __init__(self):
        self.t = self.key = None

    def __enter__(self):
        self.old = signal.signal(signal.SIGINT, self.on)
        self.r, self.w = os.pipe()
        os.set_blocking(self.w, False)
        self.old_fd = signal.set_wakeup_fd(self.w, warn_on_full_buffer=False)
        self.reader = threading.Thread(target=self.watch, daemon=True)
        self.reader.start()
        return self

    def watch(self):
        try:
            while b := os.read(self.r, 1):
                if b[0] == signal.SIGINT and self.key is None:
                    self.key = time.monotonic()
        except OSError:
            pass

    def on(self, *_):
        if self.t is None:
            self.t = time.monotonic()
            if self.key is None:
                self.key = self.t

    def alive(self):
        return self.t is None

    def __exit__(self, *exc):
        signal.set_wakeup_fd(self.old_fd)
        signal.signal(signal.SIGINT, self.old)
        os.close(self.w)  # the reader's read returns empty: it ends
        self.reader.join(timeout=1)
        os.close(self.r)


class Chat:
    """The conversation (messages, settings) on one engine: answer() runs a turn, repl() the chat."""

    def __init__(self, srv, eng, ckpt, a, think):
        self.srv, self.eng, self.ckpt, self.a = srv, eng, ckpt, a
        self.msgs = [{"role": "system", "content": a.system}] if a.system else []
        self.s = {"temperature": None, "top_k": None, "top_p": None, "seed": None, "think": think, "accept": None,
                  "format": a.format, "verbose": a.verbose, "hidethinking": a.hidethinking, "contextshift": False}
        self.n_sid, self.sid = 0, "cli"
        self.pos = 0  # tokens of the conversation in the engine after the last turn (st["pos"])
        self.armed = False  # the last key at the prompt (or the one that stopped the last answer) was Ctrl+C
        self.rl = None

    # ---- one turn
    def request(self, cap):
        """The Engine.chat request of the settings: no key for a setting left as it is (the request one prompt always sent)."""
        s = self.s
        r = {"messages": self.msgs, "max_tokens": cap, "thinking_mode": s["think"]}
        r.update({k: s[k] for k in SAMPLING if s[k] is not None})
        if s["accept"] is not None:
            r["draft_accept_ratio"] = s["accept"]
        if s["format"] == "json":
            r["response_format"] = {"type": "json_object"}
        if s["contextshift"]:
            r["context_shift"] = True
        return r

    def answer(self, text, stop=None):
        """One turn: the answer streamed on stdout; False when it could not run (the reason said on stderr)."""
        eng, think = self.eng, self.s["think"]
        self.msgs.append({"role": "user", "content": text})
        cap, pr = self.a.max_tokens, None
        t0 = time.monotonic()
        while True:
            pr = Printer(self.srv, eng, think, self.s["hidethinking"])
            try:
                out, st = eng.chat(self.request(cap), self.sid, pr.emit, True, stop.alive if stop else None)
                break
            except ValueError as e:  # the request (checked before the engine is touched): a full context, a bad value
                if cap is not None and str(e).startswith("'max_tokens'"):
                    cap = None  # what the context leaves (less than -n)
                    continue
                self.msgs.pop()
                full = str(e).startswith("This model's maximum context length")
                say(f"{e}" + (" /clear starts a new conversation; /set contextshift on drops its earliest turns instead." if full and stop else ""))
                return False
            except RuntimeError as e:  # the engine's error: this conversation's state is dropped, its messages are kept
                self.msgs.pop()
                eng.drop(self.sid)
                self.new_sid()
                say(f"{e}" + (" (the conversation is fed again with the next message)" if stop else ""))
                return False
        pr.emit(out + ([] if out[-1] in eng.eos_ids else [eng.eos]))  # what was held back, now final
        msg = eng.parse(out, think)
        print(flush=True)
        self.pos = st["pos"]
        if stop is None:  # one prompt: the line scripts read
            say(f"{st['gen_tokens']} tokens, {st['decode_tok_s'] or 0} tok/s, prefill {st['prefill_tokens']} tokens {st['prefill_s']} s")
        if self.s["verbose"]:
            say(self.stats(st, pr, t0, stop))
        elif stop is not None and stop.t is not None:
            say(f"stopped (Ctrl+C) after {st['gen_tokens']} tokens")
        self.msgs.append({"role": "assistant", "content": msg.get("content") or "", **({"reasoning_content": msg["reasoning_content"]}
                                                                                        if msg.get("reasoning_content") else {})})
        if stop is not None and self.pos >= 0.9 * eng.max_len():
            say(f"the conversation uses {self.pos} of the {eng.max_len()} tokens of context: /clear starts a new one"
                + ("" if self.s["contextshift"] else "; /set contextshift on drops its earliest turns when it no longer fits"))
        return True

    def stats(self, st, pr, t0, stop):
        """--verbose's line: the time to the first token, prefill and generation speeds, tokens per verify forward."""
        pf = st["prefill_tokens"] / st["prefill_s"] if st["prefill_s"] else 0.0
        per = (st["gen_tokens"] - 1) / st["passes"] if st["passes"] else 0.0
        line = (f"first token after {(pr.t_first or time.monotonic()) - t0:.2f} s; prefill {st['prefill_tokens']} tokens in "
                f"{st['prefill_s']:.2f} s ({pf:.1f} tok/s, {st['how']}); generation {st['gen_tokens']} tokens at "
                f"{st['decode_tok_s'] or 0:.2f} tok/s, {per:.2f} tokens per verify forward ({st['passes']} forwards); "
                f"context {st['pos']} of {self.eng.max_len()}")
        if "lenient_tokens" in st:
            line += f"; {st['lenient_tokens']} tokens accepted leniently (accept {st['draft_accept_ratio']:g})"
        if st.get("context_shift"):
            line += f"; context shift dropped {st['context_shift']['dropped_messages']} messages"
        if stop is not None and stop.t is not None:
            line += f"; stopped (Ctrl+C) {(time.monotonic() - stop.key) * 1000:.0f} ms after the key"
        return line

    def new_sid(self):
        self.n_sid += 1
        self.sid = f"cli-{self.n_sid}"

    # ---- input
    def setup_readline(self):
        try:
            import readline
        except ImportError:
            return
        self.rl = readline
        self.hist = history_path()
        try:
            readline.read_history_file(self.hist)
        except OSError:
            pass
        readline.set_history_length(1000)

    def save_history(self):
        if self.rl is None:
            return
        try:
            os.makedirs(os.path.dirname(self.hist), exist_ok=True)
            self.rl.write_history_file(self.hist)
        except OSError as e:
            say(f"history not saved ({self.hist}: {e.strerror})")

    def read(self):
        """The next message or command; None to end the chat: Ctrl+D, or Ctrl+C right after a Ctrl+C (one that stopped an answer,
        or dropped what was typed: the line buffer is not asked, editline's keeps the line before)."""
        lines, head, prompt = None, "", ">>> "
        while True:
            old = signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                line = input(prompt)
            except EOFError:
                print()
                return None
            except KeyboardInterrupt:
                print()
                if self.armed and lines is None:
                    return None
                self.armed, lines, head, prompt = True, None, "", ">>> "
                print("Use Ctrl + c again, Ctrl + d or /bye to exit.")
                continue
            finally:
                signal.signal(signal.SIGINT, old)
            self.armed = False
            if lines is None:
                m = re.match(r'(/set system +)?"""(.*)\Z', line, re.S)
                if not m:
                    if line.strip():
                        return line
                    continue
                head, body = m.group(1) or "", m.group(2)
                if body.endswith('"""'):
                    return head + body[:-3]
                lines, prompt = [body], "... "
            elif line.endswith('"""'):
                lines.append(line[:-3])
                return head + "\n".join(lines)
            else:
                lines.append(line)

    # ---- the chat
    def repl(self):
        self.setup_readline()
        say(f"{os.path.basename(self.ckpt.rstrip('/'))}: send a message (/? for help, Ctrl+D or /bye to exit)")
        try:
            while True:
                text = self.read()
                if text is None:
                    return
                if text.startswith("/") and not text.startswith("/set system \n"):
                    if self.command(text.strip()) == "bye":
                        return
                    continue
                with Stop() as stop:
                    self.answer(text, stop)
                self.armed = stop.t is not None
        finally:
            self.save_history()

    def command(self, line):
        w = line.split(None, 2)
        cmd, rest = w[0], line[len(w[0]):].strip()
        if cmd in ("/bye", "/exit", "/quit"):
            return "bye"
        if cmd in ("/?", "/help"):
            print({"set": HELP_SET, "show": HELP_SHOW, "shortcuts": HELP_KEYS}.get(rest, HELP))
        elif cmd == "/set":
            self.set(rest)
        elif cmd == "/show":
            self.show(rest)
        elif cmd == "/clear":
            self.eng.drop(self.sid)  # its saved state; the system prompt's prefix snapshot stays
            self.new_sid()
            self.msgs = [m for m in self.msgs[:1] if m["role"] == "system"]
            self.pos = 0
            print("Cleared session context")
        elif cmd == "/save":
            self.save(rest)
        elif cmd == "/load":
            self.load(rest)
        else:
            print(f"Unknown command '{cmd}'. Type /? for help")
        return None

    def set(self, rest):
        if rest.startswith("parameter "):
            rest = rest[len("parameter "):].strip()
        w = rest.split(None, 1)
        if not w:
            return print(HELP_SET)
        key, val = w[0].lower(), (w[1].strip() if len(w) > 1 else "")
        s = self.s
        flags = {"verbose": ("verbose", True), "quiet": ("verbose", False), "hidethinking": ("hidethinking", True),
                 "showthinking": ("hidethinking", False), "noformat": ("format", None), "nothink": ("think", "chat")}
        if key in flags and not val:
            k, v = flags[key]
            s[k] = v
            return print(f"Set '{key}' mode.")
        if key in ("history", "nohistory") and not val:
            if self.rl:
                self.rl.set_auto_history(key == "history")
            return print(f"Set '{key}' mode.")
        if key == "verbose" and val in ("on", "off"):
            s["verbose"] = val == "on"
            return print(f"Set 'verbose' {val}.")
        if key == "contextshift" and val in ("on", "off"):
            s["contextshift"] = val == "on"
            return print(f"Set 'contextshift' {val}.")
        if key == "format":
            if val != "json":
                return print("Invalid or missing format. For 'json' mode use '/set format json'")
            s["format"] = "json"
            return print("Set format to 'json' mode.")
        if key == "think":
            mode = think_mode(val)
            try:
                if mode is None:
                    raise ValueError(f"{val!r} is not on, off or an effort")
                self.eng.E.encode([{"role": "user", "content": "x"}], mode)  # the model's chat format takes it
            except Exception as e:  # noqa: BLE001  (the chat format's own words)
                return print(f"Couldn't set think: {e}")
            s["think"] = mode
            return print("Set 'think' mode" + (f" to '{mode.partition(':')[2]}'." if ":" in mode else " off." if mode == "chat" else "."))
        if key == "system":
            self.msgs = [m for m in self.msgs if m["role"] != "system"]
            if val and val.lower() != "none":
                self.msgs.insert(0, {"role": "system", "content": val})
            return print("Set system message." if val and val.lower() != "none" else "Removed the system message.")
        if key in SAMPLING or key == "accept":
            v = None
            if val.lower() not in ("none", "default"):
                try:
                    v = int(val) if key in ("top_k", "seed") else float(val)
                except ValueError:
                    return print(f"Couldn't set parameter: {key} takes a {'whole ' if key in ('top_k', 'seed') else ''}number, not {val!r}")
            try:  # serve's own checks of the values
                if key == "accept":
                    self.eng.ratio_of({"draft_accept_ratio": 1.0 if v is None else v})
                else:
                    self.srv.Sampler.of({**{k: s[k] for k in SAMPLING}, key: v})
            except ValueError as e:
                return print(f"Couldn't set parameter: {e}")
            s[key] = v
            return print(f"Set parameter '{key}' to '{'none' if v is None else val}'")
        print(f"Unknown command '/set {key}'. Type /? for help")

    def show(self, rest):
        eng, s = self.eng, self.s
        parts = {"info": [f"  model       {os.path.basename(self.ckpt.rstrip('/'))} ({eng.E.model_type})",
                          f"  path        {self.ckpt}",
                          f"  context     {eng.ctx} tokens ({eng.max_len()} for prompt and answer)",
                          f"  per answer  at most {self.a.max_tokens} tokens (-n)",
                          f"  engine      {self.a.lib} (md5 {eng.lib_md5[:8]}), loaded in {eng.load_s:.0f} s"],
                 "parameters": [f"  {k:<13}{'none' if s[k] is None else s[k]}" for k in SAMPLING]
                 + [f"  {'think':<13}{'off' if s['think'] == 'chat' else s['think']}",
                    f"  {'accept':<13}{1 if s['accept'] is None else s['accept']}",
                    f"  {'format':<13}{s['format'] or 'none'}", f"  {'verbose':<13}{'on' if s['verbose'] else 'off'}",
                    f"  {'hidethinking':<13}{'on' if s['hidethinking'] else 'off'}",
                    f"  {'contextshift':<13}{'on' if s['contextshift'] else 'off'}"],
                 "system": [f"  {m['content']}" for m in self.msgs[:1] if m["role"] == "system"] or ["  No system message was set."],
                 "context": [f"  {self.pos} of {eng.max_len()} tokens ({100 * self.pos / eng.max_len():.0f}%), "
                             f"{sum(m['role'] == 'user' for m in self.msgs)} messages sent; saved states in memory "
                             f"{eng.stored_bytes() / 2**20:.0f} of {eng.budget / 2**20:.0f} MiB"]}
        if rest and rest not in parts and rest != "settings":
            return print(f"Unknown command '/show {rest}'. Type /? for help")
        for k in ([rest if rest != "settings" else "parameters"] if rest else list(parts)):
            print(f"{k.capitalize()}:\n" + "\n".join(parts[k]))

    # ---- /save, /load
    def chats_dir(self):
        return os.path.join(self.a.state_dir, "chats")

    def save(self, name):
        if not NAME_RX.fullmatch(name or ""):
            return print("Usage:\n  /save <name>   (letters, digits, '.', '_', '-')")
        eng, d = self.eng, self.chats_dir()
        os.makedirs(d, exist_ok=True)
        data = {"format": "stblarge-chat 1", "model": os.path.abspath(self.ckpt), "lib_md5": eng.lib_md5, "ctx": eng.ctx,
                "messages": self.msgs, "settings": self.s, "time": time.time()}
        sess, n = eng.store.get(self.sid), 0
        if sess is not None and sess.turns and (eng.cur is sess or sess.state is not None):
            buf = eng.save_state() if eng.cur is sess else sess.state
            buf.tofile(os.path.join(d, name + ".state.part"))
            os.replace(os.path.join(d, name + ".state.part"), os.path.join(d, name + ".state"))
            data["session"] = {"msgs": sess.msgs, "tools": sess.tools, "think": sess.think, "pending": list(sess.pending),
                               "hist": list(sess.hist), "state_bytes": int(buf.nbytes)}
            n = len(sess.hist)
        with open(os.path.join(d, name + ".json.part"), "w") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(os.path.join(d, name + ".json.part"), os.path.join(d, name + ".json"))
        print(f"Saved session '{name}' ({len(self.msgs)} messages, {n} tokens) in {d}")

    def load(self, name):
        d = self.chats_dir()
        if not name:
            have = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []
            return print("Usage:\n  /load <name>" + (f"\nSaved sessions: {', '.join(have)}" if have else f"\nNo saved sessions in {d}"))
        try:
            with open(os.path.join(d, name + ".json")) as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            return print(f"Couldn't load session '{name}': {getattr(e, 'strerror', None) or e}")
        if data.get("format") != "stblarge-chat 1":
            return print(f"Couldn't load session '{name}': not a session file of this version")
        if data["model"] != os.path.abspath(self.ckpt):
            return print(f"Couldn't load session '{name}': it was saved with {data['model']}, not this model")
        eng, ses = self.eng, data.get("session")
        eng.drop(self.sid)
        self.new_sid()
        self.msgs = data["messages"]
        self.s.update({k: v for k, v in data["settings"].items() if k in self.s and k not in ("verbose", "hidethinking")})
        self.pos, how = 0, "the whole conversation is fed with the next message"
        if ses and data["lib_md5"] == eng.lib_md5:
            path = os.path.join(d, name + ".state")
            buf = np.fromfile(path, np.uint8) if os.path.isfile(path) else None
            if buf is not None and buf.nbytes == ses["state_bytes"]:
                sess = eng.store.put(self.srv.Session(self.sid))
                sess.msgs, sess.tools, sess.think = ses["msgs"], ses["tools"], ses["think"]
                sess.pending, sess.hist, sess.state, sess.turns = list(ses["pending"]), array("i", ses["hist"]), buf, 1
                self.pos, how = len(sess.hist), "it goes on from its saved state"
        elif ses:
            how = "saved by another engine build: " + how
        print(f"Loaded session '{name}' ({len(self.msgs)} messages, {self.pos} tokens): {how}")


def say(text):
    print(f"stblarge: {text}", file=TERM or sys.stderr, flush=True)


def prompt_of(a):
    """The one prompt to answer, or None for the chat: -p as given; else the words after MODEL, with stdin's text before them
    (joined by a space, as ollama run) when stdin is not a terminal; else stdin's text when it is not a terminal ("" when it
    is empty: the model is made ready, nothing is answered)."""
    if a.prompt is not None:
        return a.prompt
    words = " ".join(a.words)
    if sys.stdin is None or sys.stdin.isatty():
        return words or None
    text = sys.stdin.read()
    return " ".join(x for x in (text, words) if x) if (text + words).strip() else ""


def run(srv, eng, ckpt, a, think, prompt):
    c = Chat(srv, eng, ckpt, a, think)
    if prompt is not None:
        ok = c.answer(prompt)
        eng.lib.stbl_close(eng.m)
        if not ok:
            sys.exit(1)
        return
    try:
        c.repl()
    finally:
        eng.lib.stbl_close(eng.m)
