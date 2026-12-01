#!/usr/bin/env python3
"""Load driver for an SGLang server.

Runs multi-turn conversations at fixed concurrency and measures each request.
Every request asks for exactly 220 tokens: max_tokens 220, temperature 0 and
"ignore_eos": true. Each turn sends the conversation so far, including the
model's earlier replies.

Endpoints:
  chat      POST /v1/chat/completions, stream true (default)
  generate  POST /generate (SGLang native; returns token ids). The prompt is
            plain text built from the messages, with no chat template. Use it
            for token ids, not to match the judge's prompts.

Conversation file: a JSON list. Each item is a list of user turns, or an
object {"system": "...", "turns": [...]}. A top-level object with a
"conversations" list also works (workload.py writes that).

Output JSON: {"meta": {...}, "metrics": {"c16": {...}}, "runs": {"c16": [request, ...]}}.
"metrics" uses the expdb field names.

Example:
  python3 loadgen.py convs.json --url http://localhost:30000 --concurrency 1,4,16,32 \\
      --model meta-models/Muse-Spark-Open-816B-A42B-NVFP4 --out run1.json

Fixed prompts: with --history-from OTHER_RUN.json, each turn's history uses the
replies from that run, not this server's replies, so two runs see identical
prompts (teacher forcing). Use this to compare a candidate with stock.
"""
import argparse
import http.client
import json
import queue
import sys
import threading
import time
import urllib.parse

TOKENS = 220


def percentile(vals, q):
    """Linear-interpolated percentile, q in 0..100. None for an empty list."""
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def load_conversations(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data["conversations"]
    out = []
    for c in data:
        if isinstance(c, dict):
            out.append({"system": c.get("system"), "turns": list(c["turns"])})
        else:
            out.append({"system": None, "turns": list(c)})
    return out


def messages_to_prompt(msgs):
    return "".join("%s: %s\n" % (m["role"], m["content"]) for m in msgs) + "assistant:"


class Client:
    def __init__(self, url, endpoint, model, timeout, cumulative=False):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.endpoint, self.model, self.timeout = endpoint, model, timeout
        self.cumulative = cumulative

    def request(self, msgs):
        """Stream one request. Return a dict of measurements."""
        if self.endpoint == "chat":
            path = "/v1/chat/completions"
            body = {"model": self.model, "messages": msgs, "max_tokens": TOKENS,
                    "temperature": 0, "stream": True, "ignore_eos": True,
                    "stream_options": {"include_usage": True}}
        else:
            path = "/generate"
            body = {"text": messages_to_prompt(msgs), "stream": True,
                    "sampling_params": {"max_new_tokens": TOKENS, "temperature": 0,
                                        "ignore_eos": True}}
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        t_first = t_last = None
        text, ids, usage_n, chunks = [], [], None, 0
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError("HTTP %d: %s" % (resp.status, resp.read(300)))
            while True:
                raw = resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                got = False
                if self.endpoint == "chat":
                    if ev.get("usage"):
                        usage_n = ev["usage"].get("completion_tokens")
                    for ch in ev.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content") or ""
                        if piece:
                            text.append(piece); got = True
                            chunks += 1
                        if ch.get("token_ids"):
                            ids.extend(ch["token_ids"])
                else:
                    piece, new_ids = ev.get("text") or "", ev.get("output_ids") or []
                    if self.cumulative:
                        text, ids = [piece], list(new_ids)
                    else:
                        text.append(piece); ids.extend(new_ids)
                    n = (ev.get("meta_info") or {}).get("completion_tokens")
                    if n is not None:
                        usage_n = n
                    got = bool(piece or new_ids)
                    chunks += got
                if got:
                    t_last = time.perf_counter()
                    if t_first is None:
                        t_first = t_last
            t_end = time.perf_counter()
        finally:
            conn.close()
        n_tok = usage_n if usage_n is not None else (len(ids) if ids else chunks)
        out = {"ttft": (t_first - t0) if t_first else None, "total": t_end - t0,
               "n_tokens": n_tok, "text": "".join(text), "token_ids": ids or None,
               "n_source": "usage" if usage_n is not None else "count"}
        out["tpot"] = ((t_last - t_first) / (n_tok - 1)) if t_first and n_tok > 1 else None
        return out


def run_load(client, convs, concurrency, n_convs, history=None, on_request=None):
    """Run n_convs conversations on `concurrency` slots. Return (requests, wall seconds)."""
    work = queue.Queue()
    for i in range(n_convs):
        work.put(i)
    results, lock = [], threading.Lock()

    def slot():
        while True:
            try:
                ci = work.get_nowait()
            except queue.Empty:
                return
            conv = convs[ci % len(convs)]
            msgs = [{"role": "system", "content": conv["system"]}] if conv["system"] else []
            for ti, turn in enumerate(conv["turns"]):
                msgs.append({"role": "user", "content": turn})
                rec = {"run_conv": ci, "conv": ci % len(convs), "turn": ti}
                try:
                    r = client.request(msgs)
                    rec.update(r)
                    rec["error"] = None
                except Exception as e:
                    rec.update({"ttft": None, "total": None, "n_tokens": 0, "text": "",
                                "token_ids": None, "tpot": None, "error": repr(e)})
                with lock:
                    results.append(rec)
                if on_request:
                    on_request(rec)
                if rec["error"]:
                    break
                reply = rec["text"]
                if history is not None:
                    reply = history.get((ci, ti), reply)
                msgs.append({"role": "assistant", "content": reply})

    t0 = time.perf_counter()
    threads = [threading.Thread(target=slot) for _ in range(concurrency)]
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: (r["run_conv"], r["turn"]))
    return results, wall


def summarize(reqs, wall, gpu_count):
    ok = [r for r in reqs if not r["error"]]
    toks = sum(r["n_tokens"] for r in ok)
    ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
    rates = [1.0 / r["tpot"] for r in ok if r["tpot"]]
    e2e = [r["n_tokens"] / r["total"] for r in ok if r["total"]]
    return {
        "tokens_per_s_per_gpu": toks / wall / gpu_count if wall else None,
        "tokens_per_s_per_user": sum(rates) / len(rates) if rates else None,
        "ttft_p50": percentile(ttfts, 50), "ttft_p90": percentile(ttfts, 90),
        "agreement": None, "requests": len(reqs),
        "errors": len(reqs) - len(ok), "output_tokens": toks, "wall_s": wall,
        "wrong_token_count": sum(1 for r in ok if r["n_tokens"] != TOKENS),
        "tokens_per_s_per_user_e2e": sum(e2e) / len(e2e) if e2e else None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conversations")
    ap.add_argument("--url", default="http://localhost:30000")
    ap.add_argument("--endpoint", choices=("chat", "generate"), default="chat")
    ap.add_argument("--model", default="default")
    ap.add_argument("--concurrency", default="16", help="one value or a comma list, e.g. 1,4,16,32")
    ap.add_argument("--per-slot", type=int, default=2, help="conversations per slot (default 2, as the judge)")
    ap.add_argument("--gpu-count", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--cumulative", action="store_true", help="/generate returns cumulative text, not deltas")
    ap.add_argument("--history-from", help="earlier run JSON whose replies fill the history")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    convs = load_conversations(a.conversations)
    client = Client(a.url, a.endpoint, a.model, a.timeout, a.cumulative)
    hist_all = None
    if a.history_from:
        with open(a.history_from) as f:
            hist_all = json.load(f)["runs"]
    out = {"meta": {"url": a.url, "endpoint": a.endpoint, "gpu_count": a.gpu_count,
                    "conversations_file": a.conversations, "per_slot": a.per_slot,
                    "history_from": a.history_from,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "metrics": {}, "runs": {}}
    for c in [int(x) for x in a.concurrency.split(",")]:
        key = "c%d" % c
        hist = None
        if hist_all is not None:
            hist = {(r["run_conv"], r["turn"]): r["text"] for r in hist_all.get(key, [])}
        reqs, wall = run_load(client, convs, c, c * a.per_slot, hist)
        out["runs"][key] = reqs
        out["metrics"][key] = summarize(reqs, wall, a.gpu_count)
        m = out["metrics"][key]
        print("%s: %d requests, %d errors, %.1f tok/s/gpu, %.1f tok/s/user, ttft p50 %.3fs p90 %.3fs" % (
            key, m["requests"], m["errors"], m["tokens_per_s_per_gpu"] or 0,
            m["tokens_per_s_per_user"] or 0, m["ttft_p50"] or 0, m["ttft_p90"] or 0), file=sys.stderr)
    with open(a.out, "w") as f:
        json.dump(out, f)
    return 0




if __name__ == "__main__":
    sys.exit(main())
