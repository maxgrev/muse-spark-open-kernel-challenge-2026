"""Nov 13 refit: stock, the Nov 12 build and the Nov 13 build fitted together on both scored runs and the checks.

  cd serving && python3 -m sim.refit2 [--fit-out sim/fitted_nov13.json] [--variant base|...]

Method. Each rung (a load of one job) has a decode step, one number a load and build, solved so the
simulated tokens a second per GPU equals the judge's (those residuals are zero by construction). The few
shared and per-build numbers (chunk, later-turn forward, host and output delays, a client gap) are then
fitted by least squares to everything the step does not pin: per-user end-to-end speed, per-user decode
speed, first-token p90 of first and of later turns, and tokens a second at the checks.

Marks used in the notes: measured = judge's; fitted = here; inferred = derived from measured and fitted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

from .data import KV, LOADS, OURS, STOCK_CHECKS, STOCK_RUNGS
from .fit import simulate
from .params import Params

HERE = os.path.dirname(os.path.abspath(__file__))
FIT2_FILE = os.path.join(HERE, "fitted_nov13.json")

SEEDS = (1, 2, 3, 4)
# stock acceptance per load: not reported for stock; taken equal to our Nov 12 rungs (as the Nov 12 fit did)
STOCK_ACC = {1: 4.0, 4: 3.8, 16: 4.0, 32: 4.0}
SIGMA = {"e2e": 0.02, "p50": 0.03, "first": 0.04, "later": 0.15, "tok": 0.02}

# Which free numbers each variant has (value = start). Log-scale search; "think" is added, so it is raw.
BASE_FREE = {
    "pf_tok": 80e-6, "pf_fixed": 0.01, "host_per_tok": 0.3e-6, "host_fixed": 0.005, "out_lat": 0.003,
    "cA": 0.73, "lA": 0.78, "cD": 0.41, "lD": 0.6, "cD5": 0.45,
}


def default_theta() -> dict:
    th = dict(BASE_FREE)
    th.update(think=0.0, client_gap=0.0, swaD=1.0, jitter=0.0, stagger=0.0)
    th["d"] = {"stock": [0.0174, 0.0298, 0.0736, 0.0986], "A": [0.0173, 0.0285, 0.0523, 0.0701],
               "D5T1": [0.0123, 0.0204, 0.0381, 0.0626]}
    return th


def params_for(th: dict, build: str, kv_key: str, acc: float) -> Params:
    """build: stock | A | D5T1 | D5 (D5 = D5T1 without the T1 chunk path: same decode, same later turn)."""
    kvf, kvs = KV[kv_key]
    base = Params(pf_tok=th["pf_tok"], pf_fixed=th["pf_fixed"], host_per_tok=th["host_per_tok"],
                  host_fixed=th["host_fixed"], out_lat=th["out_lat"], think=th["think"],
                  client_gap=th.get("client_gap", 0.0), dec_scale=1.0,
                  kv_full=kvf, kv_swa=kvs)
    if build == "stock":
        return base.replace(dec_table=tuple(zip(LOADS, th["d"]["stock"])), accept_mean=acc)
    if build == "A":
        c, l, d = th["cA"], th["lA"], th["d"]["A"]
    elif build == "D5T1":
        c, l, d = th["cD"], th["lD"], th["d"]["D5T1"]
    elif build == "D5":
        c, l, d = th["cD5"], th["lD"], th["d"]["D5T1"]
    else:
        raise ValueError(build)
    win = bool(th.get("swaD", 1.0)) and build in ("D5T1", "D5")
    return base.replace(dec_table=tuple(zip(LOADS, d)), fwd_mult_large=c, fwd_mult_small=l, accept_mean=acc,
                        swa_running_window=win)


STAGGER = 0.0  # seconds between user starts (module-level so the solver and the residuals share it)
JITTER = 0.0  # +- fraction on first-turn and new-turn lengths


def apply_load(th: dict) -> None:
    """Load-shape numbers that are fitted (stagger, jitter) go to module level, where sim() reads them."""
    global STAGGER, JITTER
    STAGGER = th.get("stagger", 0.0)
    JITTER = th.get("jitter", 0.0)


def sim(p: Params, users: int, seeds=None, jitter: float = 0.0) -> Dict[str, float]:
    return simulate(p, users, seeds=seeds or SEEDS, jitter=JITTER, stagger=STAGGER)


def solve_d(th: dict, build: str, i: int, tok_target: float, kv_key: str, acc: float,
            jitter: float = 0.0, iters: int = 6) -> float:
    """Set th['d'][build][i] so the simulated tok/s per GPU at LOADS[i] users equals the target."""
    u = LOADS[i]
    key = "D5T1" if build in ("D5", "D5T1") else build
    d = th["d"][key]

    def f(x: float) -> float:
        d[i] = x
        m = sim(params_for(th, build, kv_key, acc), u, jitter=jitter)
        return math.log(m["tok_s_per_gpu"] / tok_target)

    x0 = d[i]
    f0 = f(x0)
    x1 = x0 * (1.08 if f0 > 0 else 0.92)
    f1 = f(x1)
    for _ in range(iters):
        if abs(f1) < 0.003:
            break
        if f1 == f0:
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x2 = min(max(x2, 0.002), 0.4)
        x0, f0, x1 = x1, f1, x2
        f1 = f(x1)
    d[i] = x1
    return x1


def solve_all_d(th: dict, jitter: float = 0.0) -> None:
    apply_load(th)
    for i, u in enumerate(LOADS):
        solve_d(th, "stock", i, STOCK_RUNGS[u]["tok"], "stock", STOCK_ACC[u], jitter)
    for i, u in enumerate(LOADS):
        o = OURS[("A", u)]
        if u == 32:
            # Nov 12's 32-user rung ran KV-bound (1.32M tokens): its step is not pinned. Scale stock's by our
            # 16-user ratio, as the Nov 12 fit did; the rung stays in the residuals as a test.
            th["d"]["A"][i] = th["d"]["stock"][i] * th["d"]["A"][2] / th["d"]["stock"][2]
            continue
        solve_d(th, "A", i, o["tok"], o["kv"], o["acc"], jitter)
    for i, u in enumerate(LOADS):
        o = OURS[("D5T1", u)]
        solve_d(th, "D5T1", i, o["tok"], o["kv"], o["acc"], jitter)


def residuals(th: dict, jitter: float = 0.0, detail: bool = False):
    """Log residuals (sim over measured) with their sigma. Returns (list of (name, res, sigma), sims)."""
    apply_load(th)
    out = []
    sims = {}

    def add(name, simv, meas, kind):
        out.append((name, math.log(simv / meas), SIGMA[kind]))

    # stock: scored rungs pin tok; e2e is a test. Checks give first/later p90 and a tok repeat.
    for u in LOADS:
        m = sim(params_for(th, "stock", "stock", STOCK_ACC[u]), u, jitter=jitter)
        sims[("stock", u)] = m
        add(f"stock {u}u e2e", m["tok_s_per_user_e2e"], STOCK_RUNGS[u]["e2e"], "e2e")
    for name, c in STOCK_CHECKS.items():
        u = c["users"]
        m = sim(params_for(th, "stock", "stock", STOCK_ACC[u]), u, jitter=jitter)
        sims[("stock_chk", name)] = m
        add(f"stock {name} first", m["ttft_first_p90_s"], c["first"], "first")
        add(f"stock {name} later", m["ttft_later_p90_s"], c["later"], "later")
        add(f"stock {name} tok", m["tok_s_per_gpu"], c["tok"], "tok")
    # ours
    for (job, u), o in OURS.items():
        build = {"A": "A", "A_chk": "A", "D5T1": "D5T1", "D5T1_chk": "D5T1", "D5": "D5", "D5_bv": "D5"}[job]
        m = sim(params_for(th, build, o["kv"], o["acc"]), u, jitter=jitter)
        sims[(job, u)] = m
        pinned = job in ("A", "D5T1")
        if not pinned:
            add(f"{job} {u}u tok", m["tok_s_per_gpu"], o["tok"], "tok")
        add(f"{job} {u}u e2e", m["tok_s_per_user_e2e"], o["e2e"], "e2e")
        add(f"{job} {u}u p50", m["tok_s_per_user_p50"], o["p50"], "p50")
        if u != 1:  # the 1-user first-turn p90 is the max of 6 samples and holds a cold start: not fitted
            add(f"{job} {u}u first", m["ttft_first_p90_s"], o["first"], "first")
        add(f"{job} {u}u later", m["ttft_later_p90_s"], o["later"], "later")
    return out, sims


def objective(th: dict, jitter: float = 0.0) -> float:
    solve_all_d(th, jitter)
    res, _ = residuals(th, jitter)
    return sum((r / s) ** 2 for _, r, s in res)


# ---------------- Nelder-Mead (no scipy here) ----------------
def nelder_mead(f, x0: List[float], step: float = 0.15, iters: int = 250, tol: float = 1e-4):
    n = len(x0)
    pts = [list(x0)]
    for i in range(n):
        x = list(x0)
        x[i] += step
        pts.append(x)
    vals = [f(p) for p in pts]
    for it in range(iters):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (abs(vals[0]) + 1e-9) and it > 30:
            break
        c = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [c[j] + (c[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [c[j] + 2 * (c[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            if fe < fr:
                pts[-1], vals[-1] = xe, fe
            else:
                pts[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [c[j] + 0.5 * (pts[-1][j] - c[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
    i = min(range(n + 1), key=lambda k: vals[k])
    return pts[i], vals[i]


def fit(free: Sequence[str], th0: dict = None, jitter: float = 0.0, iters: int = 250, verbose=True, step: float = 0.15) -> dict:
    th = json.loads(json.dumps(th0 or default_theta()))
    lin = {"think"}  # fitted on a linear scale (can be 0)

    def decode(x):
        t = json.loads(json.dumps(th))
        for k, v in zip(free, x):
            t[k] = v if k in lin else math.exp(v)
        return t

    x0 = [th[k] if k in lin else math.log(th[k]) for k in free]
    cache = {}

    def f(x):
        key = tuple(round(v, 7) for v in x)
        if key in cache:
            return cache[key]
        t = decode(x)
        v = objective(t, jitter)
        cache[key] = v
        return v

    solve_all_d(th, jitter)
    x, v = nelder_mead(f, x0, iters=iters, step=step)
    out = decode(x)
    solve_all_d(out, jitter)
    out["objective"] = objective(json.loads(json.dumps(out)), jitter)
    out["free"] = list(free)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", default=",".join(BASE_FREE))
    ap.add_argument("--think", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--step", type=float, default=0.15)
    ap.add_argument("--set", default="", help="start values / fixed values, k=v,k=v")
    a = ap.parse_args()
    global SEEDS
    SEEDS = tuple(range(1, a.seeds + 1))
    free = a.free.split(",")
    th0 = default_theta()
    if a.think is not None:
        th0["think"] = a.think
    for kv in filter(None, a.set.split(",")):
        k, v = kv.split("=")
        th0[k] = float(v)
    th = fit(free, th0, iters=a.iters, step=a.step)
    res, _ = residuals(th)
    print(json.dumps({k: v for k, v in th.items() if k != "d"}, indent=1))
    print(json.dumps(th["d"], indent=1))
    for n, r, s in res:
        print(f"{n:28s} {r*100:+6.1f}%  ({r/s:+.1f} sigma)")
    if a.out:
        json.dump(th, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
