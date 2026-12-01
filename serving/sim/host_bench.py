"""Time the host work SGLang does per chat turn, on this CPU (no GPU).

What one /v1/chat/completions turn costs the server process before the
scheduler sees it (serving_chat.py `_apply_jinja_template` ->
`_render_and_encode_chat_template`, then tokenizer_manager.py `_tokenize_texts`
when the prompt goes on as text):

  1. orjson.dumps of the whole message list (the chat-template cache key,
     serving_chat.py:2273, taken because Muse counts as multimodal)
  2. the Jinja render of the whole conversation (apply_chat_template, tokenize=False)
  3. encoding the rendered text (parallel_prompt_encode; here one thread and
     encode_batch over 64 pieces)
  4. decoding the ids back to text (serving_chat.py:2335, cache_key set)
  5. a second encode if the prompt is sent on as text (tokenizer_manager.py:1068)

The Muse tokenizer sits in a gated repo, so this uses the public Llama-4 Scout
tokenizer (same 202,048-token vocabulary) from unsloth's mirror and the Llama-4
chat template. Text: SGLang's own Python source, which is close to an agentic
coding transcript. Usage:

  python host_bench.py --tok DIR --src /home/user/sglang-297e54fd/python/sglang \
      [--first 74160 --new 753 --reply 220 --turns 13] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time


def load_corpus(src: str, limit_chars: int) -> str:
    parts, n = [], 0
    for root, _, files in sorted(os.walk(src)):
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            try:
                t = open(os.path.join(root, f), encoding="utf-8").read()
            except Exception:
                continue
            parts.append(t)
            n += len(t)
            if n >= limit_chars:
                return "".join(parts)
    return "".join(parts)


class Cutter:
    """Hands out consecutive text pieces of a given token count."""

    def __init__(self, tok, text: str):
        self.tok = tok
        self.ids = tok.encode(text, add_special_tokens=False)
        self.pos = 0

    def take(self, n: int) -> str:
        seg = self.ids[self.pos : self.pos + n]
        self.pos += n
        if len(seg) < n:
            raise SystemExit("corpus too small")
        return self.tok.decode(seg)


def build_conversation(cut: Cutter, first: int, new: int, reply: int, turns: int):
    msgs = [{"role": "user", "content": cut.take(first)}]
    convo = []
    for t in range(turns):
        if t > 0:
            msgs.append({"role": "user", "content": cut.take(new)})
        convo.append([dict(m) for m in msgs])
        msgs.append({"role": "assistant", "content": cut.take(reply)})
    return convo


def timeit(fn, reps: int):
    out = []
    r = None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--first", type=int, default=74160)
    ap.add_argument("--new", type=int, default=753)
    ap.add_argument("--reply", type=int, default=220)
    ap.add_argument("--turns", type=int, default=13)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import orjson
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tok)
    corpus = load_corpus(a.src, 2_000_000)
    cut = Cutter(tok, corpus)
    convo = build_conversation(cut, a.first, a.new, a.reply, a.turns)
    backend = tok._tokenizer
    nthreads = os.cpu_count()

    rows = []
    for t in (0, 6, 12):
        msgs = convo[t]
        ts = {}
        ts["orjson_s"], _ = timeit(lambda: orjson.dumps(msgs), a.reps)
        ts["render_s"], text = timeit(
            lambda: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
            a.reps,
        )
        ts["encode_1thread_s"], ids = timeit(
            lambda: tok.encode(text, add_special_tokens=False), a.reps
        )
        step = max(1, len(text) // 64)
        pieces = [text[i : i + step] for i in range(0, len(text), step)]
        ts["encode_batch64_s"], _ = timeit(
            lambda: backend.encode_batch(pieces, add_special_tokens=False), a.reps
        )
        ts["decode_s"], _ = timeit(lambda: tok.decode(ids), a.reps)
        ts["turn"] = t + 1
        ts["prompt_tokens"] = len(ids)
        ts["chars"] = len(text)
        ts["serial_total_s"] = (
            ts["orjson_s"] + ts["render_s"] + 2 * ts["encode_1thread_s"] + ts["decode_s"]
        )
        ts["parallel_total_s"] = (
            ts["orjson_s"] + ts["render_s"] + 2 * ts["encode_batch64_s"] + ts["decode_s"]
        )
        rows.append(ts)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ts.items()}))
    res = {"cpu_count": nthreads, "rows": rows, "tokenizer": "unsloth/Llama-4-Scout-17B-16E-Instruct"}
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
