#!/usr/bin/env python3
"""Lab only. Own-check results side by side: python3 serving/owncheck/compare_runs.py REF/result.json ARM/result.json ...

One block per rung: tok/s per GPU (median over repetitions, with each repetition when the file has them), decode tok/s per
user (p50), pooled end-to-end tok/s per user, accepted tokens a step, first-token times, cache hit; then each arm's ratio to
the first file at that rung. With --judge it also prints the judge's scored run of Nov 15 (8121d0177f88415d) for the same
rungs. Runs on one node only compare with each other: the same file moves 2.59-2.72 between nodes."""
import argparse
import json
import os
import sys

JUDGE = {1: (11357, 373.3, 246.6, 3.8, 3.569, 0.163), 4: (20619, 210.6, 113.6, 4.0, 8.016, 0.176),
         16: (27815, 83.9, 39.8, 4.0, 31.809, 0.255), 32: (32675, 83.8, 23.8, 4.1, 71.004, 0.994)}


def acc(v):
    if isinstance(v, dict):
        for k in ("accepted_per_step", "mean", "tokens_per_step", "per_step"):
            if k in v:
                return v[k]
        return None
    return v


def rungs_of(path):
    d = json.load(open(path))
    r = d.get("result", d)
    out = {}
    for g in r.get("rungs") or []:
        out[int(g.get("concurrency"))] = g
    return out, r


def fmt(x, nd=1):
    return "-" if x is None else ("%.*f" % (nd, x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    runs = []
    for f in a.files:
        try:
            g, r = rungs_of(f)
        except (OSError, ValueError) as e:
            print("cannot read %s: %s" % (f, e))
            continue
        name = (r.get("owncheck") or {}).get("name") or os.path.basename(os.path.dirname(f))
        runs.append((name, g, r))
    if not runs:
        return 1
    allc = sorted({c for _, g, _ in runs for c in g})
    for c in allc:
        print("== %d users" % c)
        print("  %-12s %10s %8s %8s %6s %9s %9s %6s  %s" % ("run", "tok/s/GPU", "dec p50", "e2e", "acc", "ttft1 p90", "ttftL p90", "hit", "reps (tok/s/GPU)"))
        if a.judge and c in JUDGE:
            j = JUDGE[c]
            print("  %-12s %10.0f %8.1f %8.1f %6.1f %9s %9.3f %6s" % ("judge Nov15", j[0], j[1], j[2], j[3], fmt(j[4], 3), j[5], "0.92"))
        ref = None
        for name, g, r in runs:
            x = g.get(c)
            if not x:
                continue
            t = x.get("tok_s_per_gpu")
            reps = x.get("rep_tok_s_per_gpu") or [p.get("tok_s_per_gpu") for p in (x.get("reps_detail") or x.get("per_rep") or []) if isinstance(p, dict)]
            line = "  %-12s %10s %8s %8s %6s %9s %9s %6s  %s" % (
                name[:12], fmt(t, 0), fmt(x.get("tok_s_per_user_p50")), fmt(x.get("tok_s_per_user_e2e")), fmt(acc(x.get("acceptance")), 2),
                fmt(x.get("ttft_first_p90_s"), 3), fmt(x.get("ttft_later_p90_s"), 3), fmt(x.get("cache_hit"), 3),
                " ".join(fmt(v, 0) for v in reps if v is not None) or ("spread %s" % x.get("spread")))
            if ref is None:
                ref = x
            elif t and ref.get("tok_s_per_gpu"):
                line += "  | x%.4f tok/s/GPU" % (t / ref["tok_s_per_gpu"])
                if x.get("tok_s_per_user_p50") and ref.get("tok_s_per_user_p50"):
                    line += ", x%.4f dec" % (x["tok_s_per_user_p50"] / ref["tok_s_per_user_p50"])
            print(line)
    for name, g, r in runs:
        extra = {k: r.get(k) for k in ("startup_s", "status", "passed") if k in r}
        mem = r.get("gpu_memory")
        print("%s: %s%s" % (name, extra, (" memory %s" % json.dumps(mem)[:160]) if mem else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
