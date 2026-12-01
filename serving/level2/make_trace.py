#!/usr/bin/env python3
"""Write a trace file for SGLang's agentic-trace benchmark.

SGLang's `python -m sglang.benchmark.serving --dataset-name agentic-trace`
reads JSON shaped like this (python/sglang/benchmark/datasets/agentic_trace.py
at a55ab7d5):

    {"metadata": {...},
     "conversations": [
        [ {"messages": [{"role": "system", "content": "..."},
                        {"role": "user", "content": "..."}],
           "prompt_tokens": 7000},
          {"messages": [{"role": "user", "content": "..."}],
           "prompt_tokens": 10500},
          ... ],
        ... ]}

Each turn holds only the new messages for that round; the benchmark adds the
server's own reply as the assistant message before the next round. The
benchmark keeps only "role" and "content", and "prompt_tokens" is for show.

Two sources:

  synthetic   our made-up coding sessions (../harness/workload.py)
      python3 make_trace.py synthetic --out trace.json --conversations 32 --turns 12

  chat        real chat logs: JSON or JSONL, each conversation a list of
              {"role", "content"} messages, or an object with "messages".
              Rounds split at assistant messages; their text is dropped,
              since the server writes its own.
      python3 make_trace.py chat --in sessions.jsonl --out trace.json

The judge's conversations are hidden. Speculative decoding speed depends on
the text, so a trace of real coding sessions predicts the judge better than
the synthetic one.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harness"))

import workload  # noqa: E402  (../harness/workload.py)

CHARS_PER_TOKEN = 4
REPLY_TOKENS = 220


def rough_tokens(text):
    return max(1, len(text) // CHARS_PER_TOKEN)


def from_synthetic(convs, tool_role="user"):
    """convs: workload.build() output, [{"system": str, "turns": [str]}]."""
    out = []
    for c in convs:
        rounds, total = [], rough_tokens(c["system"])
        for i, text in enumerate(c["turns"]):
            msgs = []
            if i == 0:
                msgs.append({"role": "system", "content": c["system"]})
            msgs.append({"role": "user" if i == 0 else tool_role, "content": text})
            total += rough_tokens(text) + (REPLY_TOKENS if i else 0)
            rounds.append({"messages": msgs, "prompt_tokens": total})
        out.append(rounds)
    return out


def text_of(content):
    """OpenAI content may be a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and p.get("type", "text") == "text")
    return "" if content is None else str(content)


def split_rounds(messages, tool_role="user", max_turns=None):
    """Cut one chat log into rounds of non-assistant messages."""
    rounds, cur, total = [], [], 0
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            if cur:
                rounds.append(cur)
                cur = []
            continue
        if role not in ("system", "user", "tool"):
            continue
        text = text_of(m.get("content"))
        if not text:
            continue
        cur.append({"role": tool_role if role == "tool" else role, "content": text})
    if cur:
        rounds.append(cur)
    if max_turns:
        rounds = rounds[:max_turns]
    out = []
    for i, msgs in enumerate(rounds):
        total += sum(rough_tokens(x["content"]) for x in msgs) + (REPLY_TOKENS if i else 0)
        out.append({"messages": msgs, "prompt_tokens": total})
    return out


def read_chat_file(path):
    with open(path) as f:
        text = f.read()
    try:
        data = json.loads(text)
        items = data if isinstance(data, list) else data.get("conversations", [])
    except ValueError:
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    convs = []
    for it in items:
        msgs = it.get("messages") if isinstance(it, dict) else it
        if isinstance(msgs, list):
            convs.append(msgs)
    return convs


def write_trace(path, conversations, meta):
    lens = [len(c) for c in conversations]
    last = [c[-1]["prompt_tokens"] for c in conversations if c]
    meta = dict(meta, conversations=len(conversations),
                turns_min=min(lens) if lens else 0, turns_max=max(lens) if lens else 0,
                last_prompt_tokens_max=max(last) if last else 0,
                chars_per_token_guess=CHARS_PER_TOKEN)
    with open(path, "w") as f:
        json.dump({"metadata": meta, "conversations": conversations}, f)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="src", required=True)
    p = sub.add_parser("synthetic", help="made-up coding sessions")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--conversations", type=int, default=32,
                   help="32 covers the judge's largest load (16 users x 2, 32 x 1)")
    p.add_argument("--turns", type=int, default=12)
    p.add_argument("--system-tokens", type=int, default=6000)
    p.add_argument("--turn-tokens", type=int, default=3000)
    p.add_argument("--tool-role", choices=("user", "tool"), default="user")
    p = sub.add_parser("chat", help="real chat logs")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-turns", type=int)
    p.add_argument("--min-turns", type=int, default=2)
    p.add_argument("--limit", type=int, help="keep at most this many conversations")
    p.add_argument("--tool-role", choices=("user", "tool"), default="user",
                   help="role for tool output; 'user' is safe with any chat template")
    a = ap.parse_args(argv)
    if a.src == "synthetic":
        convs = from_synthetic(workload.build(a.seed, a.conversations, a.turns,
                                              a.system_tokens, a.turn_tokens), a.tool_role)
        meta = {"source": "synthetic (serving/harness/workload.py), not the judge's data",
                "seed": a.seed, "system_tokens": a.system_tokens, "turn_tokens": a.turn_tokens}
    else:
        convs = [split_rounds(m, a.tool_role, a.max_turns) for m in read_chat_file(a.inp)]
        convs = [c for c in convs if len(c) >= a.min_turns]
        if a.limit:
            convs = convs[:a.limit]
        meta = {"source": "chat logs from %s" % os.path.basename(a.inp)}
    if not convs:
        print("error: no usable conversations", file=sys.stderr)
        return 1
    meta = write_trace(a.out, convs, meta)
    print("wrote %d conversations, %d to %d turns, last prompt up to about %d tokens, to %s" % (
        meta["conversations"], meta["turns_min"], meta["turns_max"],
        meta["last_prompt_tokens_max"], a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
