#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Score gain from a time saving, from the measured counts of one run: the only place this arithmetic is done.

Why it exists (Nov 17): the orchestrator multiplied a saving per FORWARD by a count of REQUESTS and quoted one
load's gain as score; the estimate sent to the user was 2.4 to 6 times too high. Every score estimate that leaves the
session comes from this script, with the unit named.

Counts: research/2026-11-16/floor-table.md section 0 [M: results/queue/e9/s9_lpo/lpo/requests.jsonl and the prefill
lines of results/queue/e9/s7_j3iwc]. One repetition a load on our node, file J3iWc.

    python3 serving/bench/gain_calc.py --unit later_forward --ms 4,7,12,12
    python3 serving/bench/gain_calc.py --unit verify_step --ms 0.5
    python3 serving/bench/gain_calc.py --unit chunk --ms 58 --share 0.6

--unit   what the saving is counted per: chunk (a 16,384-row first-turn forward), later_forward (a forward of later
         turns: it holds 1.0 / 1.0 / 2.2 / 6.6 requests at 1 / 4 / 16 / 32 users), later_request, verify_step, first_turn,
         conversation
--ms     ms saved per unit: one value for all loads, or four for 1,4,16,32 users
--share  the part of the units the saving applies to (default 1.0), one value or four

Warning (lane NET, Nov 17): these units price GPU time, which every user shares. A delay that sits outside the GPU
(the client, the network) only stretches each user's own chain of turns: price it per later-turn request with
--share 1,0.25,0.0625,0.03125 (one chain's share of the load's requests at 1, 4, 16, 32 users). With share 1 the
later_request unit would overstate such a delay 32 times at 32 users.
"""
import argparse

USERS = (1, 4, 16, 32)
WALL_S = {1: 20.5, 4: 44.2, 16: 122.8, 32: 106.7}
WEIGHT = {1: 0.110, 4: 0.428, 16: 0.229, 32: 0.500}  # throughput + per-user weight of a load's wall
COUNT = {
    "chunk": {1: 8.7, 4: 34.4, 16: 137.0, 32: 137.0},
    "later_forward": {1: 24, 4: 95, 16: 185, 32: 58},
    "later_request": {1: 24, 4: 96, 16: 384, 32: 384},
    "verify_step": {1: 1355, 4: 1300, 16: 1300, 32: 741},
    "first_turn": {1: 2, 4: 8, 16: 32, 32: 32},
    "conversation": {1: 2, 4: 8, 16: 32, 32: 32},
}


def four(text, name):
    v = [float(x) for x in text.split(",")]
    if len(v) == 1:
        v = v * 4
    if len(v) != 4:
        raise SystemExit("%s takes one value or four (1,4,16,32 users)" % name)
    return dict(zip(USERS, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit", required=True, choices=sorted(COUNT))
    ap.add_argument("--ms", required=True)
    ap.add_argument("--share", default="1.0")
    a = ap.parse_args()
    ms, share = four(a.ms, "--ms"), four(a.share, "--share")
    total = 0.0
    print("unit: %s   (counts a run of one load: %s)" % (a.unit, ", ".join("%s at %d" % (COUNT[a.unit][u], u) for u in USERS)))
    print("users  units  share   ms/unit   s saved  of wall s   load's gain   weight   score")
    for u in USERS:
        saved = COUNT[a.unit][u] * share[u] * ms[u] / 1e3
        rung = saved / WALL_S[u]
        sc = rung * WEIGHT[u]
        total += sc
        print("%5d  %5s  %5.2f  %8.2f  %8.2f  %9.1f  %11.2f%%  %7.3f  %5.2f%%" % (
            u, COUNT[a.unit][u], share[u], ms[u], saved, WALL_S[u], 100 * rung, WEIGHT[u], 100 * sc))
    print("score gain [E, from measured counts]: +%.2f%%" % (100 * total))


if __name__ == "__main__":
    main()
