#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Score gain from a time saving, priced by the judge's frontier as the scored records show it (lane FRONT, Nov 19).

Same arguments as gain_calc.py (--unit, --ms, --share), same counts and walls (imported from it), but the weight of
each load comes from the frontier rule itself, at the rungs of a scored record, instead of gain_calc's fixed WEIGHT.

The rule (research/2026-11-19/front.md section 1): our four rungs are points (per-user e2e speed, tok/s per GPU),
joined by straight lines in log-log; each stock load is read at STOCK's per-user speed; below our slowest rung the
reading is that rung's tok/s; ratio = reading / stock tok/s; score = geometric mean of the four ratios. On the four
scored records it is exact at 16 and 32 users, within 0.21% at 4 users and within 2.1% at 1 user (rep pairing, which
the record does not hold). Here each point carries a fixed factor (judge reading / rule reading) so the base score
is the judge's to the digit; only the change is taken from the rule.

How a saving maps onto a rung: a load's wall falls by f = saved / wall; tok/s per GPU rises by 1/(1-f) (same tokens,
less time); per-user e2e rises by the same factor times --e2e-share (default 1: GPU time every user waits on; the
node's d60 run shows sum of latencies = 0.95-0.97 x users x wall at 4 / 16 / 32 users, so the loads are closed loops
with almost no tail). Use --e2e-share 0 for a change that only shortens the load's makespan.

    python3 serving/bench/gain_front.py --unit chunk --ms 1
    python3 serving/bench/gain_front.py --unit verify_step --ms 0.5 --walls judge19
    python3 serving/bench/gain_front.py --sens              # the 8 numbers: +1% tok/s and +1% e2e, each rung
    python3 serving/bench/gain_front.py --dtok 0,0,0,1      # direct: +1% tok/s on the 32-user rung
    python3 serving/bench/gain_front.py --unit chunk --ms 1 --drop 16   # as if the 16-user rung were excluded
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gain_calc import COUNT, USERS, WALL_S, WEIGHT, four  # noqa: E402

RECORD = "results/judge/nov19/scored/job.ad494f061932452c.json"
# Judge-scale walls for the d60 gate file: node walls of results/nebius/s20-2/s19_d60 (17.0 / 38.7 / 103.9 / 92.7 s)
# times node tok/s over the Nov 19 judge rung's tok/s (same workload shape) [E from M].
WALLS = {"calc": dict(WALL_S), "judge19": {1: 20.96, 4: 46.5, 16: 124.4, 32: 112.3}}


def reading(ours, x_e2e):
    """ours: {users: (tok, e2e)}. Log-log line through our rungs, read at x_e2e; capped at our slowest rung."""
    pts = sorted((math.log(e), math.log(t)) for t, e in ours.values())
    x = math.log(x_e2e)
    if x <= pts[0][0]:
        return math.exp(pts[0][1])
    seg = (pts[-2], pts[-1])
    for a, b in zip(pts, pts[1:]):
        if a[0] <= x <= b[0]:
            seg = (a, b)
            break
    a, b = seg
    t = (x - a[0]) / (b[0] - a[0])
    return math.exp(a[1] + t * (b[1] - a[1]))


class Front:
    def __init__(self, path=RECORD, drop=()):
        r = json.load(open(path))["result"]
        self.judge = r["frontier"]["score"]
        self.ours = {g["concurrency"]: (g["tok_s_per_gpu"], g["tok_s_per_user_e2e"]) for g in r["rungs"]
                     if g["concurrency"] not in drop}
        self.pts = [(p["concurrency"], p["tok_s_per_user"], p["stock_tok_s_per_gpu"], p["tok_s_per_gpu"])
                    for p in r["frontier"]["points"]]
        full = {g["concurrency"]: (g["tok_s_per_gpu"], g["tok_s_per_user_e2e"]) for g in r["rungs"]}
        # per-point factor fixed on the full ladder, so the base equals the judge's reading
        self.cal = {u: jt / reading(full, se) for u, se, st, jt in self.pts}

    def score(self, ours=None):
        ours = ours or self.ours
        lr = [math.log(self.cal[u] * reading(ours, se) / st) for u, se, st, _ in self.pts]
        return math.exp(sum(lr) / len(lr))

    def scaled(self, ftok, fe2e):
        return {u: (t * ftok.get(u, 1.0), e * fe2e.get(u, 1.0)) for u, (t, e) in self.ours.items()}


def sens(F):
    s0 = F.score()
    print("score at the record's rungs: %.4f (judge %.4f)" % (s0, F.judge))
    print("users   +1%% tok/s   +1%% e2e   both    gain_calc WEIGHT")
    for u in sorted(F.ours):
        a = F.score(F.scaled({u: 1.01}, {})) / s0 - 1
        b = F.score(F.scaled({}, {u: 1.01})) / s0 - 1
        c = F.score(F.scaled({u: 1.01}, {u: 1.01})) / s0 - 1
        print("%5d   %+8.4f%%  %+8.4f%%  %+7.4f%%   %.3f" % (u, 100 * a, 100 * b, 100 * c, WEIGHT[u]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", choices=sorted(COUNT))
    ap.add_argument("--ms")
    ap.add_argument("--share", default="1.0")
    ap.add_argument("--e2e-share", default="1.0", help="part of a wall cut that reaches per-user e2e (one or four)")
    ap.add_argument("--walls", default="calc", choices=sorted(WALLS))
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--drop", default="", help="rungs to leave out (excluded), e.g. 16")
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--dtok", help="direct %% change in tok/s per GPU, four values")
    ap.add_argument("--de2e", help="direct %% change in per-user e2e, four values")
    a = ap.parse_args()
    drop = tuple(int(x) for x in a.drop.split(",") if x)
    F = Front(a.record, drop)
    if drop:
        print("rungs left out: %s; score %.4f against %.4f with all (%+.2f%%)" % (
            drop, F.score(), F.judge, 100 * (F.score() / F.judge - 1)))
    if a.sens:
        sens(F)
        return
    s0 = F.score()
    if a.dtok or a.de2e:
        dt = four(a.dtok or "0", "--dtok")
        de = four(a.de2e or "0", "--de2e")
        s1 = F.score(F.scaled({u: 1 + dt[u] / 100 for u in USERS}, {u: 1 + de[u] / 100 for u in USERS}))
        print("score %.4f -> %.4f: %+.3f%%" % (s0, s1, 100 * (s1 / s0 - 1)))
        return
    if not (a.unit and a.ms):
        raise SystemExit("give --unit and --ms, or --sens, or --dtok/--de2e")
    ms, share, es = four(a.ms, "--ms"), four(a.share, "--share"), four(a.e2e_share, "--e2e-share")
    wall = WALLS[a.walls]
    ftok, fe2e, old = {}, {}, 0.0
    print("unit: %s   walls: %s   record: %s" % (a.unit, a.walls, os.path.basename(a.record)))
    print("users  units  share  ms/unit  s saved  wall s  load's gain  old weight  old score  front alone")
    for u in USERS:
        saved = COUNT[a.unit][u] * share[u] * ms[u] / 1e3
        f = saved / wall[u]
        ftok[u] = 1 / (1 - f)
        fe2e[u] = 1 + (ftok[u] - 1) * es[u]
        old += f * WEIGHT[u]
        alone = F.score(F.scaled({u: ftok[u]}, {u: fe2e[u]})) / s0 - 1
        print("%5d  %5s  %5.2f  %7.3f  %7.3f  %6.1f  %10.3f%%  %10.3f  %8.3f%%  %+9.3f%%" % (
            u, COUNT[a.unit][u], share[u], ms[u], saved, wall[u], 100 * f, WEIGHT[u], 100 * f * WEIGHT[u],
            100 * alone))
    s1 = F.score(F.scaled(ftok, fe2e))
    print("gain_calc price: +%.3f%%   frontier price: %+.3f%%  (score %.4f -> %.4f) [E, from measured counts]" % (
        100 * old, 100 * (s1 / s0 - 1), s0, s1))


if __name__ == "__main__":
    main()
