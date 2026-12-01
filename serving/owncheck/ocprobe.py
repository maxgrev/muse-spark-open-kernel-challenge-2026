#!/usr/bin/env python3
"""Input log-probability probe (lab only; off unless owncheck.py gets --input-logprob-probe N).

The ladder never asks for log-probabilities of the PROMPT. The judge's correctness requests may. In a file where such a batch runs
outside a CUDA graph (patch FLT's replay gate), the batch takes a few GB that the allocator keeps. This probe sends N such requests,
one at a time, and reads device memory around them. Notes: research/2026-11-18/ocp.md.

Body (SGLang native /generate at base 297e54fd10, python/sglang/srt/managers/io_struct.py, GenerateReqInput):
  return_logprob (line 230), logprob_start_len (233; 0 = from the first prompt token), top_logprobs_num (235), input_ids, sampling_params.
Log line counted (python/sglang/srt/managers/scheduler_components/metrics_reporter.py:754-782):
  "Prefill batch, #new-seq: S, #new-token: T, ... cuda graph: False, input throughput ..."   (False = the batch ran outside a graph)
The reply's log-probability lists are read and dropped: only status, seconds, prompt tokens and the reply's byte size are kept.
"""
import json
import os
import random
import re
import time

import ocserver

EAGER_BIG_TOKENS = 8000          # the keep line counts an eager prefill of more than this many new tokens
DEFAULT_VOCAB = 100000           # ids of the random fallback prompt are drawn below this; override with --probe-vocab
SMI_QUERY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"   # the command ocserver.gpu_used_mib runs
PREFILL_RE = re.compile(r"Prefill batch.*?#new-token:\s*(\d+).*?cuda graph:\s*(True|False)")


def parse_smi(text):
    """'1024\\n2048\\n' to [1024, 2048]; [] for text with no number (a blank line is skipped, a word is not a reading)."""
    out = []
    for line in str(text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            out.append(int(s))
        except ValueError:
            return []
    return out


def body_bytes(ids, top_logprobs_num=20):
    """The probe's request body: first-turn ids, greedy, one new token, log-probabilities of the whole prompt."""
    return json.dumps({"input_ids": list(ids), "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                       "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": top_logprobs_num},
                      separators=(",", ":")).encode()


def probe_ids(convs, i, first_turn, vocab=DEFAULT_VOCAB, seed=20261118):
    """First-turn ids of conversation i as the ladder sends them; a seeded random list of `first_turn` ids when the trace has none."""
    if convs:
        c = convs[i % len(convs)]
        first = c.get("first")
        if first:
            return list(first if c.get("varied") else first[:first_turn])
    rng = random.Random(seed + i)
    return [rng.randrange(1, vocab) for _ in range(first_turn)]


def count_eager(log_text, big=EAGER_BIG_TOKENS):
    """Prefill lines of a server log: {prefills, eager, eager_tokens (new tokens of each eager batch), eager_max, eager_big}."""
    eager_tokens, total = [], 0
    for m in PREFILL_RE.finditer(log_text or ""):
        total += 1
        if m.group(2) == "False":
            eager_tokens.append(int(m.group(1)))
    return {"prefills": total, "eager": len(eager_tokens), "eager_tokens": eager_tokens, "eager_max": max(eager_tokens, default=0),
            "eager_big": sum(1 for t in eager_tokens if t > big)}


def log_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def read_log_from(path, offset):
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def one_request(base, body, timeout=1800.0):
    """POST /generate, read the reply, drop it. Returns (status, seconds, reply_bytes, error)."""
    t0 = time.time()
    try:
        status, data = ocserver.http(base + "/generate", timeout, data=body)
        return status, round(time.time() - t0, 2), len(data), None
    except Exception as e:  # noqa: BLE001  (an HTTP error carries a status)
        return getattr(e, "code", None), round(time.time() - t0, 2), 0, "%s: %s" % (type(e).__name__, str(e)[:200])


def mem_reading(read=None):
    mib = (read or ocserver.gpu_used_mib)()
    return {"max_mib": max(mib), "per_gpu_mib": list(mib)} if mib else None


def run_probe(srv, convs, n, first_turn, when="after", vocab=DEFAULT_VOCAB, top_logprobs_num=20, timeout=1800.0, read=None, send=None,
              flush=False):
    """N requests one at a time, with memory read before, after each request and (the last reading) after the last; then, with `flush`,
    /flush_cache. `read` and `send` are test stand-ins for nvidia-smi and the POST."""
    send = send or one_request
    off = log_size(srv.log_path)
    out = {"n": n, "when": when, "query": SMI_QUERY, "top_logprobs_num": top_logprobs_num, "before": mem_reading(read), "requests": []}
    for k in range(n):
        ids = probe_ids(convs, k, first_turn, vocab)
        status, secs, nbytes, err = send(srv.base, body_bytes(ids, top_logprobs_num), timeout)
        out["requests"].append({"k": k + 1, "status": status, "seconds": secs, "prompt_tokens": len(ids), "reply_bytes": nbytes, "error": err,
                                "memory": mem_reading(read)})
    eager = count_eager(read_log_from(srv.log_path, off))
    out["server_log"] = eager
    out["server_log_note"] = "lines 'Prefill batch ... cuda graph: False' written while the probe ran (metrics_reporter.py:754-782)"
    if flush:
        ok, secs, tries = ocserver.flush_cache(srv.base)
        out["flush"] = {"ok": ok, "seconds": secs, "tries": tries}
    return out


def summary_lines(p):
    """One line as the task states it, then one detail line."""
    b = p["before"]["max_mib"] if p.get("before") else None
    parts = ["before %s MiB" % ("n/a" if b is None else b)]
    for r in p["requests"]:
        m = (r.get("memory") or {}).get("max_mib")
        if m is None or b is None:
            parts.append("after request %d: n/a" % r["k"])
        else:
            parts.append("after request %d: %d MiB (%+d)" % (r["k"], m, m - b))
    L = ["input-logprob probe: %s; server log eager prefills: %d" % ("; ".join(parts), p["server_log"]["eager"])]
    bad = [r for r in p["requests"] if r["status"] != 200]
    L.append("input-logprob probe detail: %s, %d requests, statuses %s, seconds %s, prompt tokens %s, reply bytes %s; largest eager prefill %d new tokens "
             "(%d over %d)%s" % (p["when"], p["n"], [r["status"] for r in p["requests"]], [r["seconds"] for r in p["requests"]],
                                 [r["prompt_tokens"] for r in p["requests"]], [r["reply_bytes"] for r in p["requests"]], p["server_log"]["eager_max"],
                                 p["server_log"]["eager_big"], EAGER_BIG_TOKENS,
                                 "" if not p.get("flush") else "; flush after: %s" % ("ok" if p["flush"]["ok"] else "FAILED")))
    if bad:
        L.append("WARNING: input-logprob probe: %d of %d requests did not answer 200 (first: %s)" % (len(bad), p["n"], bad[0].get("error")))
    return L
