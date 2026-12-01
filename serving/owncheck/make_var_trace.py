#!/usr/bin/env python3
"""Own check: a varied-length copy of the token-id trace (lab only). Standard library only.

  python3 serving/owncheck/make_var_trace.py --in $KEEP/lab/owncheck_trace.json --out $KEEP/lab/owncheck_trace_var.json [--seed 1]

The judge's lengths vary around its means (74,160 ids in a first turn, 753 new ids in a later turn, 220 out); make_ids_trace.py writes
them fixed. This writes each conversation again with its own lengths, from the same ids:
  first   74,160 + d ids, d drawn per conversation in [-2,000, +2,000] (seeded; distinct across conversations while possible).
          Shorter: ids are cut just after the first 4,096 (as make_ids_trace.py cuts an excess). Longer: the ids just after the head
          are repeated there. The head (the system prompt) stays whole, so first turns share no more than the texts already share.
  pieces  the conversation's 12 x 753 later ids, joined and cut again into 12 pieces of 753 + e ids, e in [-150, +150], all
          lengths different within the conversation, summing to 12 x 753 (the same mean as now).
Outputs stay as the harness handles them (max_new_tokens 220, ignore_eos) unless --out-spread S is given: then each conversation
gets "outs", 13 output lengths drawn in [220 - S, 220 + S] that sum to 13 x 220, and ocload.py asks for outs[turn] in turn `turn`.
The judge's result says `output: None, output_mean: 220, lengths: varied`; its spread is not known. Fixed outputs keep all users in
step (every turn ends after the same number of tokens); varied outputs do not. Texts are dropped: use --body ids (the default).
Each conversation gets "varied": true; ocload.py then sends its prompts whole instead of cutting them to the fixed shape.
"""
import argparse
import json
import os
import random
import sys

FIRST, PIECE, PIECES, HEAD = 74160, 753, 12, 4096
D_FIRST, D_PIECE = 2000, 150
OUT, TURNS = 220, 13


def out_lengths(rng, spread, n=TURNS, mean=OUT):
    """n output lengths in [mean - spread, mean + spread] summing to n * mean; None when spread is 0."""
    if not spread:
        return None
    if spread >= mean:
        raise ValueError("--out-spread must be under %d" % mean)
    total = n * mean
    for _ in range(100000):
        ls = [rng.randint(mean - spread, mean + spread) for _ in range(n - 1)]
        last = total - sum(ls)
        if mean - spread <= last <= mean + spread:
            return ls + [last]
    raise RuntimeError("no draw of output lengths")


def piece_lengths(rng, n=PIECES, mean=PIECE, spread=D_PIECE):
    """n distinct lengths in [mean - spread, mean + spread] summing to n * mean."""
    total = n * mean
    for _ in range(10000):
        ls = rng.sample(range(mean - spread, mean + spread + 1), n - 1)
        last = total - sum(ls)
        if mean - spread <= last <= mean + spread and last not in ls:
            return ls + [last]
    raise RuntimeError("no draw of distinct piece lengths")


def first_lengths(rng, n, mean=FIRST, spread=D_FIRST):
    pool = list(range(mean - spread, mean + spread + 1))
    if n <= len(pool):
        return rng.sample(pool, n)
    return [rng.choice(pool) for _ in range(n)]


def vary_first(ids, length, head=HEAD):
    ids = list(ids)
    if length <= len(ids):
        cut = len(ids) - length
        return ids[:head] + ids[head + cut:]
    extra = length - len(ids)
    out = ids[:head]
    while extra > 0:
        take = ids[head:head + min(extra, len(ids) - head)]
        out += take
        extra -= len(take)
    return out + ids[head:]


def vary(doc, seed=1, out_spread=0):
    rng = random.Random(seed)
    orng = random.Random(seed * 7919 + 13)  # its own stream: the prompt lengths of a seed do not move when outputs vary
    convs = doc["conversations"]
    firsts = first_lengths(rng, len(convs))
    out = []
    for c, fl in zip(convs, firsts):
        stream = [t for p in c["pieces"][:PIECES] for t in p]
        ls = piece_lengths(rng)
        need = sum(ls)
        if len(stream) < need:
            stream = (stream * (need // max(1, len(stream)) + 1))[:need]
        pieces, at = [], 0
        for n in ls:
            pieces.append(stream[at:at + n])
            at += n
        conv = {"first": vary_first(c["first"], fl), "pieces": pieces, "varied": True}
        outs = out_lengths(orng, out_spread)
        if outs:
            conv["outs"] = outs
        out.append(conv)
    meta = dict(doc.get("metadata") or {})
    meta.update(var_builder="serving/owncheck/make_var_trace.py", var_seed=seed, lengths="varied",
                first_turn_mean=round(sum(len(c["first"]) for c in out) / len(out), 1),
                new_per_turn_mean=round(sum(len(p) for c in out for p in c["pieces"]) / (len(out) * PIECES), 1),
                first_turn_range=[FIRST - D_FIRST, FIRST + D_FIRST], new_per_turn_range=[PIECE - D_PIECE, PIECE + D_PIECE], text=False,
                output_range=[OUT - out_spread, OUT + out_spread] if out_spread else [OUT, OUT])
    return {"metadata": meta, "conversations": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-spread", type=int, default=0, help="vary each turn's output length in [220 - S, 220 + S] (0: fixed at 220)")
    a = ap.parse_args(argv)
    with open(a.inp) as f:
        doc = json.load(f)
    res = vary(doc, a.seed, a.out_spread)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, separators=(",", ":"))
    os.replace(tmp, a.out)
    m = res["metadata"]
    print("make_var_trace: %d conversations to %s; first-turn mean %.1f, new-per-turn mean %.1f" % (
        len(res["conversations"]), a.out, m["first_turn_mean"], m["new_per_turn_mean"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
