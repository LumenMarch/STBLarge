"""serve.py's /metrics histograms and speculative-decoding counters, in the Prometheus text format (no dependency).

Names follow vLLM's ("vllm:time_to_first_token_seconds" -> "stblarge:time_to_first_token_seconds"; vLLM's names as remembered,
not checked against its source), label model_name as vLLM's (serve's older stblarge_* metrics on the same page keep their
label model); the ones vLLM has no counterpart of are marked "ours":
  stblarge:time_to_first_token_seconds        request arrival to its first token (waiting for the engine included)
  stblarge:request_queue_time_seconds         request arrival to the engine taking it
  stblarge:e2e_request_latency_seconds        request arrival to its reply written
  stblarge:request_prefill_time_seconds, stblarge:request_decode_time_seconds   a turn's prefill / decode
  stblarge:request_prompt_tokens, stblarge:request_generation_tokens            a turn's prompt (whole) / generated tokens
  stblarge:prefill_tokens_per_second          (ours) a turn's tokens prefilled / its prefill time
  stblarge:decode_tokens_per_second           (ours) a turn's tokens after the first / its decode time
  stblarge:spec_decode_tokens_per_verify      (ours) tokens kept by each verify forward (accepted drafts + 1, a kept leaf's path)
  stblarge:spec_decode_num_drafts_total, ..._num_draft_tokens_total, ..._num_accepted_tokens_total,
  stblarge:spec_decode_num_accepted_tokens_per_pos_total{position}, stblarge:spec_decode_num_draft_tokens_per_pos_total{position}
                                              counters as vLLM's (and llama.cpp's llamacpp:spec_decode_*); position 0 = the
                                              first draft. The leaf column is not a draft position here
  stblarge:spec_decode_draft_acceptance_rate{position}   (gauge) accepted / drafted at each position, since start
"""

import threading

S_BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0,
             640.0, 2560.0)  # vLLM's time_to_first_token buckets (as remembered)
RATE_BUCKETS = (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000, 50000)
TOKEN_BUCKETS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000)
VERIFY_BUCKETS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)


class Histogram:
    def __init__(self, name, help_, buckets):
        self.name, self.help, self.buckets = name, help_, tuple(buckets)
        self.counts, self.sum, self.n = [0] * len(self.buckets), 0.0, 0

    def observe(self, v):
        for i, b in enumerate(self.buckets):
            if v <= b:
                self.counts[i] += 1
        self.sum += v
        self.n += 1

    def text(self, label):
        out = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        out += [f'{self.name}_bucket{{{label},le="{b:g}"}} {c}' for b, c in zip(self.buckets, list(self.counts))]
        out += [f'{self.name}_bucket{{{label},le="+Inf"}} {self.n}', f"{self.name}_sum{{{label}}} {round(self.sum, 6)}",
                f"{self.name}_count{{{label}}} {self.n}"]
        return out


class Metrics:
    """The histograms and counters a serve process keeps; observed inside the engine's exclusive section, read by /metrics
    without it (one lock of their own: a scrape sees each observation whole)."""

    def __init__(self):
        H = Histogram
        self.h = {k: H(f"stblarge:{k}", h, b) for k, h, b in (
            ("time_to_first_token_seconds", "request arrival to its first token", S_BUCKETS),
            ("request_queue_time_seconds", "request arrival to the engine taking it", S_BUCKETS),
            ("e2e_request_latency_seconds", "request arrival to its reply", S_BUCKETS),
            ("request_prefill_time_seconds", "a turn's prefill time", S_BUCKETS),
            ("request_decode_time_seconds", "a turn's decode time", S_BUCKETS),
            ("request_prompt_tokens", "a turn's prompt tokens (reused ones included)", TOKEN_BUCKETS),
            ("request_generation_tokens", "a turn's generated tokens", TOKEN_BUCKETS),
            ("prefill_tokens_per_second", "a turn's prefilled tokens per second of prefill", RATE_BUCKETS),
            ("decode_tokens_per_second", "a turn's generated tokens (after the first) per second of decode", RATE_BUCKETS),
            ("spec_decode_tokens_per_verify", "tokens kept by each verify forward", VERIFY_BUCKETS))}
        self.drafts, self.draft_tokens, self.accepted = 0, 0, 0
        self.pos_drafted, self.pos_accepted = [], []
        self.lock = threading.Lock()

    def observe(self, name, v):
        with self.lock:
            self.h[name].observe(v)

    def verify(self, n_drafts, n_accepted, kept):
        """One verify forward: n_drafts drafts (positions 0 ..), the first n_accepted of them accepted, kept tokens kept."""
        with self.lock:
            self.h["spec_decode_tokens_per_verify"].observe(kept)
            if n_drafts <= 0:
                return
            while len(self.pos_drafted) < n_drafts:
                self.pos_drafted.append(0)
                self.pos_accepted.append(0)
            for p in range(n_drafts):
                self.pos_drafted[p] += 1
                self.pos_accepted[p] += p < n_accepted
            self.drafts += 1
            self.draft_tokens += n_drafts
            self.accepted += n_accepted

    def text(self, model):
        label = f'model_name="{model}"'
        out = []
        with self.lock:
            for h in self.h.values():
                out += h.text(label)
            drafted, acc = list(self.pos_drafted), list(self.pos_accepted)
            counters = (("spec_decode_num_drafts", "verify forwards with drafts", self.drafts),
                        ("spec_decode_num_draft_tokens", "draft tokens verified", self.draft_tokens),
                        ("spec_decode_num_accepted_tokens", "draft tokens accepted", self.accepted))
        for n, h, v in counters:
            out += [f"# HELP stblarge:{n}_total {h}", f"# TYPE stblarge:{n}_total counter", f"stblarge:{n}_total{{{label}}} {v}"]
        for n, h, vals in (("spec_decode_num_draft_tokens_per_pos", "draft tokens verified at each position", drafted),
                           ("spec_decode_num_accepted_tokens_per_pos", "draft tokens accepted at each position", acc)):
            out += [f"# HELP stblarge:{n}_total {h}", f"# TYPE stblarge:{n}_total counter"]
            out += [f'stblarge:{n}_total{{{label},position="{p}"}} {v}' for p, v in enumerate(vals)]
        out += ["# HELP stblarge:spec_decode_draft_acceptance_rate draft tokens accepted / verified at each position, since start",
                "# TYPE stblarge:spec_decode_draft_acceptance_rate gauge"]
        out += [f'stblarge:spec_decode_draft_acceptance_rate{{{label},position="{p}"}} {round(a / d, 6)}' for p, (d, a) in enumerate(zip(drafted, acc)) if d]
        return "\n".join(out) + "\n"
