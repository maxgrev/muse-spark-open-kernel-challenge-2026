"""Refit on the Nov 12 scored run and forecast the judge's score for a build.

Scored run 58ff2e72c29940a2 (patch_A_sr2m, serving/patches/runs/patch_A_sr2m.58ff2e72c29940a2.json).
Score rule (fits the judge within 0.6%, research/2026-11-13/checks.md): our four rungs as points
(per-user end-to-end speed, tok/s per GPU), joined by straight lines in log-log, read at stock's
per-user speed; below our slowest rung the reading is our slowest rung's tok/s (cap); above our
fastest, the last segment is extended (untested). Score = geometric mean of the four
reading / stock tok/s ratios.

  python -m sim.score refit            # refit; writes sim/fitted_nov12.json
  python -m sim.score build [--chunk 0.88 --later 1 --dec 1,1,1,1 --acc 1 --kv 3160000 --swa-window]
  python -m sim.score candidates       # the Nov 13 candidate table and per-point values (Nov 12 fit)

Two fits are callable (Nov 13 refit, research/2026-11-13/refit-2.md):
  --fit nov13 (default)  sim/fitted_nov13.json: stock, Nov 12 build and Nov 13 build fitted together; `build` then
                         means multipliers on the Nov 13 scored file (patch_D5GSznR2T1), anchored on its measured
                         rungs (sim/forecast2.py). Extra flags: --dec-ms a,b,c,d (ms off the step at 1/4/16/32).
  --fit nov12            the old fit (fitted_nov12.json): multipliers on the Nov 12 build, as before.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

from .fit import simulate
from .params import Params

HERE = os.path.dirname(os.path.abspath(__file__))
FIT_FILE = os.path.join(HERE, "fitted_nov12.json")
LOADS = (1, 4, 16, 32)

# measured, scored run of Nov 12
STOCK = {  # users: (tok/s per GPU, per-user end-to-end tok/s)
    1: (6418.9, 139.7), 4: (9926.2, 55.9), 16: (12244.0, 17.4), 32: (12695.2, 9.0)}
OURS = {  # users: measured rung of patch_A_sr2m
    1: dict(tok=7123.6, dec_p50=228.7, acc=4.0, first=6.427, later=0.174, e2e=157.0),
    4: dict(tok=11899.0, dec_p50=122.8, acc=3.8, first=14.995, later=0.185, e2e=67.0),
    16: dict(tok=16662.1, dec_p50=56.6, acc=4.0, first=59.869, later=0.447, e2e=23.6),
    32: dict(tok=16636.4, dec_p50=59.2, acc=4.0, first=133.274, later=4.608, e2e=11.8)}
SCORE_MEASURED = 1.2826
OURS_KV = (1_317_259, 1_053_807)
STOCK_KV = (1_889_034, 1_511_227)


# ---------------- score rule ----------------
def frontier(ours: Dict[int, Tuple[float, float]], stock=STOCK) -> Tuple[float, Dict[int, float]]:
    pts = sorted((math.log(e), math.log(t)) for t, e in ours.values())
    ratios = {}
    for u, (ts, es) in stock.items():
        x = math.log(es)
        if x <= pts[0][0]:
            y = pts[0][1]
        else:
            seg = None
            for a, b in zip(pts, pts[1:]):
                if a[0] <= x <= b[0]:
                    seg = (a, b)
                    break
            if seg is None:
                seg = (pts[-2], pts[-1])
            (x0, y0), (x1, y1) = seg
            y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        ratios[u] = math.exp(y) / ts
    score = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
    return score, ratios


# ---------------- build description ----------------
def stock_params(fit: dict) -> Params:
    return Params(pf_tok=fit["pf_tok"], pf_fixed=fit["pf_fixed"], host_per_tok=fit["host_per_tok"],
                  dec_scale=1.0, dec_table=tuple(zip(LOADS, fit["stock_dec"])))


def build_params(fit: dict, chunk=1.0, later=1.0, dec=(1.0, 1.0, 1.0, 1.0), acc=1.0,
                 kv=None, swa_kv=None, swa_window=False) -> Params:
    """Tonight's measured build (fitted) times multipliers."""
    table = tuple((u, d * m) for u, d, m in zip(LOADS, fit["ours_dec"], dec))
    kvf, kvs = OURS_KV if kv is None else (kv, swa_kv if swa_kv is not None else int(kv * 0.25))
    return stock_params(fit).replace(
        dec_table=table, fwd_mult_large=fit["ours_chunk_mult"] * chunk,
        fwd_mult_small=fit["ours_later_mult"] * later, accept_mean=4.0 * acc,
        kv_full=kvf, kv_swa=kvs, swa_running_window=swa_window)


def run_build(p: Params, seeds=(1, 2, 3), acc_by_load=None) -> Dict[int, dict]:
    out = {}
    for u in LOADS:
        q = p if acc_by_load is None else p.replace(accept_mean=p.accept_mean * acc_by_load[u] / 4.0)
        out[u] = simulate(q, u, seeds=seeds)
    return out


def score_of(res: Dict[int, dict]) -> Tuple[float, Dict[int, float]]:
    return frontier({u: (m["tok_s_per_gpu"], m["tok_s_per_user_e2e"]) for u, m in res.items()})


# ---------------- refit ----------------
def _bisect(f, lo, hi, target, iters=14):
    # f increasing in x? we pass f decreasing (tok/s falls as step grows)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if f(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


ACC_OURS = {u: OURS[u]["acc"] for u in LOADS}


def refit(seeds=(1, 2, 3)) -> dict:
    fit = {"pf_tok": 80e-6, "pf_fixed": 0.01, "host_per_tok": 0.3e-6,
           "stock_dec": [0.026, 0.031, 0.066, 0.095], "ours_dec": [0.024, 0.027, 0.048, 0.063],
           "ours_chunk_mult": 0.75, "ours_later_mult": 0.78}
    # 1) our chunk time from the 16-user first-turn p90 (16 first turns back to back, no decode
    # in between). The 1-user p90 (6.43 s) is not used: it sits 2.3 s above 5 chunks + host and
    # does not fit the 1-user wall time (see sched-map.md section 11).
    def first16(mult):
        f = dict(fit, ours_chunk_mult=mult)
        return simulate(build_params(f), 16, seeds=(1,))["ttft_first_p90_s"]
    fit["ours_chunk_mult"] = _bisect(lambda m: -first16(m), 0.4, 1.2, -OURS[16]["first"])
    # 2) decode step per load, in order (a run at u uses the table points at and below u)
    for i, u in enumerate(LOADS):
        def tok_stock(d):
            f = dict(fit, stock_dec=fit["stock_dec"][:i] + [d] + fit["stock_dec"][i + 1:])
            p = stock_params(f).replace(accept_mean=ACC_OURS[u])
            return simulate(p, u, seeds=seeds)["tok_s_per_gpu"]
        fit["stock_dec"][i] = _bisect(tok_stock, 0.005, 0.3, STOCK[u][0])
        if u == 32:
            # our 32-user rung runs at ~15 requests (KV-bound), so its 32-request step is not
            # pinned; scale stock's by our 16-request ratio.
            fit["ours_dec"][i] = fit["stock_dec"][i] * fit["ours_dec"][2] / fit["stock_dec"][2]
            continue

        def tok_ours(d):
            f = dict(fit, ours_dec=fit["ours_dec"][:i] + [d] + fit["ours_dec"][i + 1:])
            p = build_params(f).replace(accept_mean=ACC_OURS[u])
            return simulate(p, u, seeds=seeds)["tok_s_per_gpu"]
        fit["ours_dec"][i] = _bisect(tok_ours, 0.005, 0.3, OURS[u]["tok"])
    return fit


def check(fit: dict, seeds=(1, 2, 3)) -> dict:
    rows = {}
    st = run_build(stock_params(fit), seeds, acc_by_load=ACC_OURS)
    ou = run_build(build_params(fit), seeds, acc_by_load=ACC_OURS)
    for u in LOADS:
        rows[u] = {"stock_sim": {k: st[u][k] for k in ("tok_s_per_gpu", "tok_s_per_user_e2e", "ttft_first_p90_s",
                                                       "ttft_later_p90_s", "share_prefill_first", "share_prefill_later",
                                                       "share_decode", "share_idle")},
                   "stock_meas": {"tok_s_per_gpu": STOCK[u][0], "tok_s_per_user_e2e": STOCK[u][1]},
                   "ours_sim": {k: ou[u][k] for k in ("tok_s_per_gpu", "tok_s_per_user_e2e", "tok_s_per_user_p50",
                                                      "ttft_first_p90_s", "ttft_later_p90_s", "share_prefill_first",
                                                      "share_prefill_later", "share_decode", "share_idle")},
                   "ours_meas": OURS[u]}
    s_meas, r_meas = frontier({u: (OURS[u]["tok"], OURS[u]["e2e"]) for u in LOADS})
    s_sim, r_sim = score_of(ou)
    return {"rows": rows, "score_rule_on_measured": s_meas, "ratios_rule_on_measured": r_meas,
            "score_sim": s_sim, "ratios_sim": r_sim}


def load_fit() -> dict:
    return json.load(open(FIT_FILE))


# ---------------- candidates ----------------
def candidates(fit: dict, seeds=(1, 2, 3)) -> dict:
    kv = 3_160_000
    base = dict(kv=kv)
    specs = {
        "tonight_sr2m (calibration)": dict(),
        "a: sr2n + swa 0.25": dict(base),
        "b: a + R2 + NVLS": dict(base, chunk=0.88),
        "c4: b + block verify +4%": dict(base, chunk=0.88, acc=1.04),
        "c8: b + block verify +8%": dict(base, chunk=0.88, acc=1.08),
        "c12: b + block verify +12%": dict(base, chunk=0.88, acc=1.12),
        "d10: b + decode step -10%": dict(base, chunk=0.88, dec=(0.9,) * 4),
        "d20: b + decode step -20%": dict(base, chunk=0.88, dec=(0.8,) * 4),
        "d30: b + decode step -30%": dict(base, chunk=0.88, dec=(0.7,) * 4),
    }
    out = {}
    for name, kw in specs.items():
        cell = {}
        for mode in (False, True):  # SWA: running request holds every token / only a window
            res = run_build(build_params(fit, swa_window=mode, **kw), seeds, acc_by_load=None if "acc" in kw
                            else ACC_OURS)
            s, r = score_of(res)
            cell["window" if mode else "every_token"] = {
                "score": s, "ratios": r,
                "ttft_first_vs_stock_max": max(res[u]["ttft_first_p90_s"] / ref for u, ref in
                                               ((1, 6.5), (4, 21.4), (16, 82.7), (32, 188))),
                "ttft_later": {u: res[u]["ttft_later_p90_s"] for u in LOADS},
                "tok": {u: res[u]["tok_s_per_gpu"] for u in LOADS}}
            if not kw:
                break  # calibration: tonight's pool, SWA mode moot
        out[name] = cell
    return out


def per_point(fit: dict, seeds=(1, 2, 3), base_kw=None) -> dict:
    """Score change for 1% less time (or 1% more acceptance / KV) in one knob, around candidate a."""
    base_kw = base_kw or dict(kv=3_160_000, swa_window=True)
    s0, _ = score_of(run_build(build_params(fit, **base_kw), seeds, acc_by_load=ACC_OURS))
    out = {"base_score": s0}
    step = 0.05  # a 5% move, reported per 1%
    def d(kw):
        s, _ = score_of(run_build(build_params(fit, **{**base_kw, **kw}), seeds,
                                  acc_by_load=None if "acc" in kw else ACC_OURS))
        return (s - s0) / s0 * 100 / (step * 100)
    out["chunk_time"] = d(dict(chunk=1 - step))
    out["later_forward_time"] = d(dict(later=1 - step))
    for i, u in enumerate(LOADS):
        dec = [1.0] * 4
        dec[i] = 1 - step
        out[f"decode_step_{u}u"] = d(dict(dec=tuple(dec)))
    out["decode_step_all"] = d(dict(dec=(1 - step,) * 4))
    out["acceptance"] = d(dict(acc=1 + step))
    out["kv_tokens"] = d(dict(kv=int(3_160_000 * (1 + step))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refit", "build", "candidates"])
    ap.add_argument("--chunk", type=float, default=1.0)
    ap.add_argument("--later", type=float, default=1.0)
    ap.add_argument("--dec", default="1,1,1,1")
    ap.add_argument("--acc", type=float, default=1.0)
    ap.add_argument("--kv", type=int, default=None)
    ap.add_argument("--swa-window", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fit", choices=["nov12", "nov13"], default="nov13")
    ap.add_argument("--dec-ms", default="0,0,0,0")
    ap.add_argument("--raw", action="store_true", help="nov13: unanchored simulator rungs")
    a = ap.parse_args()
    if a.cmd == "build" and a.fit == "nov13":
        from . import forecast2 as FC
        th = FC.load_theta()
        f = FC.forecast(th, raw=a.raw, chunk=a.chunk, later=a.later, dec=tuple(float(x) for x in a.dec.split(",")),
                        dec_ms=tuple(float(x) for x in a.dec_ms.split(",")), acc=a.acc, kv=a.kv)
        res = {"fit": "nov13", "score": f["score"], "ratios": f["ratios"],
               "rungs": {u: {"tok_s_per_gpu": t, "tok_s_per_user_e2e": e} for u, (t, e) in f["rungs"].items()}}
        json.dump(res, sys.stdout, indent=1, default=float)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1, default=float)
        return
    if a.cmd == "refit":
        fit = refit()
        chk = check(fit)
        fit["calibration"] = SCORE_MEASURED / chk["score_sim"]
        json.dump(fit, open(FIT_FILE, "w"), indent=1)
        res = {"fit": fit, "check": chk}
    elif a.cmd == "build":
        fit = load_fit()
        p = build_params(fit, chunk=a.chunk, later=a.later, dec=tuple(float(x) for x in a.dec.split(",")),
                         acc=a.acc, kv=a.kv, swa_window=a.swa_window)
        r = run_build(p, acc_by_load=ACC_OURS if a.acc == 1.0 else None)
        s, ratios = score_of(r)
        res = {"score": s, "score_calibrated": s * fit.get("calibration", 1.0), "ratios": ratios,
               "rungs": {u: {k: r[u][k] for k in ("tok_s_per_gpu", "tok_s_per_user_e2e", "ttft_first_p90_s",
                                                  "ttft_later_p90_s")} for u in LOADS}}
    else:
        fit = load_fit()
        res = {"candidates": candidates(fit), "per_point": per_point(fit),
               "per_point_every_token": per_point(fit, base_kw=dict(kv=3_160_000, swa_window=False))}
    json.dump(res, sys.stdout, indent=1, default=float)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
