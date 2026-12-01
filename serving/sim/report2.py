"""Build research/2026-11-13/refit-2.json from a fitted theta (sim/fitted_nov13.json) and its alternates.

  cd serving && python3 -m sim.report2 [--alt a.json,b.json] [--out ../research/2026-11-13/refit-2.json]

Everything printed is simulator output (fitted or inferred); the measured numbers are in sim/data.py.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from types import SimpleNamespace
from typing import Dict, List

from . import forecast2 as FC
from . import refit2 as R
from .data import JUDGE_FRONTIER, LOADS, OURS, STOCK_RUNGS
from .engine import Sim
from .frontier import crossings, frontier, regimes, weights
from .workload import Load

SEEDS = (1, 2, 3, 4, 5, 6)
LAB_CHUNK_S = 0.594  # dense-tail.md: Nov 13 file, H200, 16,384-token chunk (inferred from the lab run)


# ---------------- fitted parts ----------------
def forward_seconds(p, n: int, prefix: int) -> float:
    s = Sim(p, Load.judge(1))
    r = SimpleNamespace(loaded=0, prefix=prefix)
    return s.prefill_time([(r, n, prefix)], 0)


def parts(th: dict) -> dict:
    out = {}
    for build, label in (("stock", "stock"), ("A", "nov12"), ("D5T1", "nov13")):
        kv = "stock" if build == "stock" else OURS[(build, 1)]["kv"]
        p = R.params_for(th, build, kv, 4.0)
        chunks = [forward_seconds(p, 16384, k * 16384) for k in range(4)] + [forward_seconds(p, 74160 - 65536, 65536)]
        later = forward_seconds(p, 753, 80000)
        later_batch16 = forward_seconds(p, 16 * 753, 80000)
        out[label] = {
            "chunk_s_each_of_5": chunks, "chunk_s_mean_full": sum(chunks[:4]) / 4,
            "first_turn_prefill_s": sum(chunks), "later_turn_forward_s_1req": later,
            "later_forward_s_16req_batch": later_batch16,
            "decode_step_ms": {u: th["d"]["stock" if build == "stock" else build][i] * 1000 for i, u in enumerate(LOADS)},
            "chunk_mult_vs_stock": 1.0 if build == "stock" else {"A": th["cA"], "D5T1": th["cD"]}[build],
            "later_mult_vs_stock": 1.0 if build == "stock" else {"A": th["lA"], "D5T1": th["lD"]}[build],
        }
    out["host"] = {"host_fixed_s": th["host_fixed"], "host_s_per_token": th["host_per_tok"],
                   "host_s_per_turn_at_86k": th["host_fixed"] + th["host_per_tok"] * 86000, "out_lat_s": th["out_lat"],
                   "client_gap_s": th.get("client_gap", 0.0), "think_s": th.get("think", 0.0),
                   "pf_tok_us": th["pf_tok"] * 1e6, "pf_fixed_s": th["pf_fixed"]}
    return out


def interleave(th: dict) -> dict:
    out = {}
    for build, label in (("stock", "stock"), ("D5T1", "nov13")):
        out[label] = {}
        for u in LOADS:
            if build == "stock":
                p = R.params_for(th, "stock", "stock", R.STOCK_ACC[u])
            else:
                o = OURS[("D5T1", u)]
                p = R.params_for(th, "D5T1", o["kv"], o["acc"])
            m = R.simulate(p, u, seeds=SEEDS)
            pure = interp_step(p, m["mean_decode_bs"])
            acc = p.accept_mean
            out[label][u] = {
                "share_first_turn_prefill": m["share_prefill_first"], "share_later_prefill": m["share_prefill_later"],
                "share_decode": m["share_decode"], "share_idle": m["share_idle"], "mean_decode_batch": m["mean_decode_bs"],
                "pure_step_ms_at_mean_batch": pure * 1000,
                "sim_user_step_ms_from_p50": acc / m["tok_s_per_user_p50"] * 1000,
                "forwards_prefill_per_decode_step": m["prefill_forwards"] / max(1, m["decode_steps"]),
                "later_reqs_per_forward": m["reqs_per_later_forward"], "retracts": m["retracts"],
                "loaded_tokens": m["loaded_tokens"],
            }
            if build == "D5T1":
                out[label][u]["measured_user_step_ms_from_p50"] = OURS[("D5T1", u)]["acc"] / OURS[("D5T1", u)]["p50"] * 1000
    return out


def interp_step(p, bs: float) -> float:
    from .engine import interp
    return interp(p.dec_table, bs) * p.dec_scale


# ---------------- residuals ----------------
def residual_table(th: dict) -> List[dict]:
    R.SEEDS = SEEDS
    res, sims = R.residuals(th)
    pinned = {f"{j} {u}u tok" for j in ("A", "D5T1") for u in LOADS}
    rows = [{"name": n, "log_residual": r, "pct": 100 * (math.exp(r) - 1), "sigma_units": r / s} for n, r, s in res]
    for j in ("A", "D5T1"):
        for u in LOADS:
            rows.append({"name": f"{j} {u}u tok", "log_residual": 0.0, "pct": 0.0, "sigma_units": 0.0,
                         "note": "pinned: the decode step is solved to hit it"})
    return rows


# ---------------- value table ----------------
def value_table(th: dict, base=None, step: float = 0.05) -> dict:
    base = base or FC.simulate_all(th, seeds=SEEDS)
    s0 = FC.forecast(th, base=base)["score"]

    def d(**kw):
        s = FC.forecast(th, base=base, **kw)["score"]
        return (s - s0) / s0 * 100 / (step * 100)

    out = {"base_score": s0}
    out["first_turn_chunk_time"] = d(chunk=1 - step)
    out["later_turn_forward_time"] = d(later=1 - step)
    for i, u in enumerate(LOADS):
        m = [1.0] * 4
        m[i] = 1 - step
        out[f"decode_step_{u}u"] = d(dec=tuple(m))
    out["decode_step_all_loads"] = d(dec=(1 - step,) * 4)
    out["accepted_tokens"] = d(acc=1 + step)
    out["first_token_time"] = 0.0  # a limit (2x stock's), not a score term
    # per millisecond off the decode step at each load (the unit the decode lane works in)
    per_ms = {}
    for i, u in enumerate(LOADS):
        ms = [0.0] * 4
        ms[i] = 1.0
        s = FC.forecast(th, base=base, dec_ms=tuple(ms))["score"]
        per_ms[u] = (s - s0) / s0 * 100
    out["pct_score_per_ms_decode"] = per_ms
    return out


# ---------------- forecasts ----------------
def chunk_s(th: dict) -> float:
    return parts(th)["nov13"]["chunk_s_mean_full"]


def stacks(th: dict) -> Dict[str, dict]:
    """Each stack: low / centre / high as kwargs for forecast()."""
    T = chunk_s(th)
    VA2_MS = (0.26, 0.37, 1.10, 2.30)
    RS_MS = (0.97, 1.01, 0.67, 0.56)

    def e1(share):
        return 1 - 0.06 * share

    def place(share, ratio):
        return 1 - share * (1 - ratio)

    def t23(ms_layer):
        return 1 - 62 * ms_layer / 1000.0 / T

    def sc(x, k):
        return tuple(k * v for v in x)

    S = {}
    S["a: VA2 + E1"] = {
        "low": dict(chunk=e1(0.35), dec_ms=sc(VA2_MS, 0.6)),
        "centre": dict(chunk=e1(0.40), dec_ms=VA2_MS),
        "high": dict(chunk=e1(0.45), dec_ms=VA2_MS)}
    S["b: expert placement"] = {
        "low": dict(chunk=place(0.35, 1.15 / 1.36), later=1 - 0.5 * (1 - place(0.35, 1.15 / 1.36))),
        "centre": dict(chunk=place(0.40, 1.10 / 1.36), later=1 - 0.5 * (1 - place(0.40, 1.10 / 1.36)),
                       dec=(0.99,) * 4),
        "high": dict(chunk=place(0.45, 1.10 / 1.36), later=1 - 0.5 * (1 - place(0.45, 1.10 / 1.36)),
                     dec=(0.98,) * 4)}
    S["c: T2 + T3"] = {
        "low": dict(chunk=t23(0.2)), "centre": dict(chunk=t23(0.55)), "high": dict(chunk=t23(0.9))}
    S["d: R + S (decode items)"] = {
        "low": dict(dec_ms=sc(RS_MS, 0.6)), "centre": dict(dec_ms=RS_MS), "high": dict(dec_ms=sc(RS_MS, 1.15))}
    # all: product of the chunk factors, sum of the ms, product of the step factors
    allk = {}
    for k in ("low", "centre", "high"):
        parts_ = [S[n][k] for n in S]
        chunk = later = 1.0
        dec = [1.0] * 4
        ms = [0.0] * 4
        for q in parts_:
            chunk *= q.get("chunk", 1.0)
            later *= q.get("later", 1.0)
            for i in range(4):
                dec[i] *= q.get("dec", (1, 1, 1, 1))[i] if "dec" in q else 1.0
                ms[i] += q.get("dec_ms", (0, 0, 0, 0))[i]
        allk[k] = dict(chunk=chunk, later=later, dec=tuple(dec), dec_ms=tuple(ms))
    S["e: all of them"] = allk
    return S


def run_forecasts(th: dict, alts: List[dict]) -> dict:
    base = FC.simulate_all(th, seeds=SEEDS)
    out = {}
    s0 = FC.forecast(th, base=base)["score"]
    for name, bands in stacks(th).items():
        res = {}
        for k, kw in bands.items():
            f = FC.forecast(th, base=base, **kw)
            res[k] = {"score": f["score"], "ratios": f["ratios"], "gain_pct": 100 * (f["score"] / s0 - 1),
                      "rungs": f["rungs"], "regime": {u: v["rungs"] for u, v in f["regimes"].items()}, "kw": kw}
        # model band: the same stack under each alternative fit (centre inputs)
        alt_scores = []
        for a in alts:
            bb = FC.simulate_all(a, seeds=SEEDS)
            s0a = FC.forecast(a, base=bb)["score"]
            ka = stacks(a)[name]["centre"]
            alt_scores.append(FC.forecast(a, base=bb, **ka)["score"] / s0a * s0)
        res["alt_fit_centre_scores"] = alt_scores
        out[name] = res
    return out


# ---------------- ceiling scenarios ----------------
def ceiling(th: dict, alts: List[dict]) -> dict:
    """Scenarios of ceiling.md redone. Multipliers are on the Nov 13 file's fitted parts; "Nov 12's" parts come from
    the same fit (cA, lA, d['A'])."""
    p = parts(th)
    dD, dA = th["d"]["D5T1"], th["d"]["A"]
    c_now = th["cD"]
    base = FC.simulate_all(th, seeds=SEEDS)
    s0 = FC.forecast(th, base=base)["score"]

    def run(chunk=1.0, later=1.0, dec=(1, 1, 1, 1), acc=1.0):
        f = FC.forecast(th, base=base, chunk=chunk, later=later, dec=dec, acc=acc)
        return {"score": f["score"], "ratios": f["ratios"], "rungs": f["rungs"]}

    dec_top = tuple(0.62 * dA[i] / dD[i] for i in range(4))  # step 0.62 of Nov 12's at every load
    chunk_top = 0.445 * th["cA"] / c_now  # chunk 0.445 of Nov 12's
    later_top = min(1.0, 0.75 * th["lA"] / th["lD"])  # later turns 0.75 of Nov 12's (never slower than now)
    d_floor = 9.0 / (dD[0] * 1000)
    chunk_floor = 0.36 / LAB_CHUNK_S  # floor and today's chunk both on the lab's scale (0.594 s a 16,384 chunk)
    sc = {
        "Nov 13 scored file (measured)": run(),
        "decode at top level (step 0.62 of Nov 12's, every load)": run(dec=dec_top),
        "prefill at top level (chunk 0.445 of Nov 12's, later 0.75)": run(chunk=chunk_top, later=later_top),
        "both": run(chunk=chunk_top, later=later_top, dec=dec_top),
        "both, and 6% more accepted tokens": run(chunk=chunk_top, later=later_top, dec=dec_top, acc=1.06),
        "every part at its floor (chunk 0.36 s, 1-user step 9.0 ms, all loads in proportion, 6% more accepted)":
            run(chunk=chunk_floor, later=chunk_floor, dec=(d_floor,) * 4, acc=1.06),
    }
    sc["_inputs"] = {"dec_top_mult_vs_now": dec_top, "dec_top_ms": [dD[i] * dec_top[i] * 1000 for i in range(4)],
                     "chunk_top_mult_vs_now": chunk_top, "chunk_top_s": p["nov13"]["chunk_s_mean_full"] * chunk_top,
                     "later_top_mult_vs_now": later_top, "dec_floor_mult": d_floor, "chunk_floor_mult": chunk_floor}
    for name, v in sc.items():
        if not name.startswith("_"):
            v["regimes"] = {u: {"rungs": r["rungs"], "capped": r["capped"]} for u, r in regimes(v["rungs"]).items()}
            v["rungs_e2e"] = {u: v["rungs"][u][1] for u in LOADS}
    # alternative fits
    for name in list(sc):
        if name.startswith("_"):
            continue
        sc[name]["alt_fit_scores"] = []
    for a in alts:
        bb = FC.simulate_all(a, seeds=SEEDS)
        s0a = FC.forecast(a, base=bb)["score"]
        dDa, dAa = a["d"]["D5T1"], a["d"]["A"]
        kws = {
            "Nov 13 scored file (measured)": {},
            "decode at top level (step 0.62 of Nov 12's, every load)": dict(dec=tuple(0.62 * dAa[i] / dDa[i] for i in range(4))),
            "prefill at top level (chunk 0.445 of Nov 12's, later 0.75)": dict(chunk=0.445 * a["cA"] / a["cD"],
                                                                                later=min(1.0, 0.75 * a["lA"] / a["lD"])),
        }
        kws["both"] = {**kws["prefill at top level (chunk 0.445 of Nov 12's, later 0.75)"],
                       **kws["decode at top level (step 0.62 of Nov 12's, every load)"]}
        kws["both, and 6% more accepted tokens"] = {**kws["both"], "acc": 1.06}
        pa = parts(a)
        kws["every part at its floor (chunk 0.36 s, 1-user step 9.0 ms, all loads in proportion, 6% more accepted)"] = dict(
            chunk=0.36 / LAB_CHUNK_S, later=0.36 / LAB_CHUNK_S,
            dec=(9.0 / (dDa[0] * 1000),) * 4, acc=1.06)
        for name, kw in kws.items():
            sc[name]["alt_fit_scores"].append(FC.forecast(a, base=bb, **kw)["score"] / s0a * s0)
    return sc


# ---------------- regime switches ----------------
def switch_points(th: dict) -> dict:
    """For each of our rungs: the per-user speed that passes stock's next speed, the factor over today's, and the score
    if it got there with its tok/s unchanged (a ceiling for the jump: the real gain also needs the tok/s)."""
    ours = {u: (OURS[("D5T1", u)]["tok"], OURS[("D5T1", u)]["e2e"]) for u in LOADS}
    s0, _ = frontier(ours)
    out = {}
    stock_e2e = {u: STOCK_RUNGS[u]["e2e"] for u in LOADS}
    for u in (1, 4, 16, 32):
        e = ours[u][1]
        # stock speeds a rung can pass upward: the first stock speed above its own
        above = sorted(v for v in stock_e2e.values() if v > e)
        below = sorted((v for v in stock_e2e.values() if v < e), reverse=True)
        item = {"e2e_now": e}
        if above:
            tgt = above[0] * 1.0001
            o2 = dict(ours)
            o2[u] = (ours[u][0], tgt)
            s1, r1 = frontier(o2)
            item["up"] = {"stock_speed": above[0], "factor": above[0] / e, "score_at_same_tok": s1 * FC.CAL,
                          "gain_pct": 100 * (s1 / s0 - 1), "ratios": r1}
        if below:
            tgt = below[0] * 0.9999
            o2 = dict(ours)
            o2[u] = (ours[u][0], tgt)
            s1, r1 = frontier(o2)
            item["down"] = {"stock_speed": below[0], "factor": below[0] / e, "score_at_same_tok": s1 * FC.CAL,
                            "gain_pct": 100 * (s1 / s0 - 1)}
        out[u] = item
    return out


# ---------------- frontier check and the Nov 13 morning miss ----------------
def frontier_check() -> dict:
    out = {}
    for job in ("A", "D5T1"):
        o = {u: (OURS[(job, u)]["tok"], OURS[(job, u)]["e2e"]) for u in LOADS}
        s, r = frontier(o)
        j = JUDGE_FRONTIER[job]
        out[job] = {"judge_score": j["score"], "rule_score": s, "judge_ratio": j["ratio"], "rule_ratio": r,
                    "gap_pct": {u: 100 * (r[u] / j["ratio"][u] - 1) for u in LOADS}}
    return out


# Old structure, measured inputs added one at a time (scratch run of Nov 13; 3.4M-token pool, every-token SWA).
MISS_CASCADE = [
    {"step": "0 old forecast", "score": 2.120, "ratios": [1.915, 2.007, 2.336, 2.253]},
    {"step": "1 + measured acceptance", "score": 2.187, "ratios": [2.059, 2.061, 2.364, 2.280]},
    {"step": "2 + chunk 0.41 of stock's", "score": 2.238, "ratios": [2.097, 2.109, 2.425, 2.338]},
    {"step": "3 + decode steps solved to measured tok/s", "score": 2.296, "ratios": [2.349, 2.231, 2.346, 2.262]},
    {"step": "judge", "score": 2.3025, "ratios": [2.358, 2.243, 2.347, 2.264]},
]


# ---------------- identification ----------------
def profile(th: dict, names=("cD", "lD", "cA", "lA", "out_lat", "host_fixed", "host_per_tok", "pf_tok", "pf_fixed",
                             "client_gap", "stagger"), factors=(0.7, 0.85, 1.0, 1.2, 1.5, 2.0)) -> dict:
    """Objective (sum of squared sigma-scaled residuals, decode steps re-solved) with one number moved at a time."""
    R.SEEDS = (1, 2)
    out = {}
    for n in names:
        if n not in th or not th[n]:
            continue
        out[n] = {}
        for f in factors:
            t = json.loads(json.dumps(th))
            t[n] = th[n] * f
            out[n][str(f)] = R.objective(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default=FC.FIT2_FILE)
    ap.add_argument("--alt", default="")
    ap.add_argument("--out", default="../research/2026-11-13/refit-2.json")
    ap.add_argument("--no-profile", action="store_true")
    a = ap.parse_args()
    th = json.load(open(a.fit))
    alts = [json.load(open(p)) for p in filter(None, a.alt.split(","))]
    R.SEEDS = SEEDS
    ours = {u: (OURS[("D5T1", u)]["tok"], OURS[("D5T1", u)]["e2e"]) for u in LOADS}
    rep = {
        "fit": {k: v for k, v in th.items()},
        "frontier_check": frontier_check(),
        "miss_cascade": MISS_CASCADE,
        "parts": parts(th),
        "interleave": interleave(th),
        "residuals": residual_table(th),
        "regimes_today": {u: {"rungs": v["rungs"], "ratio": v["ratio"], "capped": v["capped"]} for u, v in regimes(ours).items()},
        "rung_weights_in_score": weights(ours),
        "crossings": crossings(ours),
        "value_table": value_table(th),
        "switch_points": switch_points(th),
        "forecasts": run_forecasts(th, alts),
        "ceiling": ceiling(th, alts),
    }
    if not a.no_profile:
        rep["profile"] = profile(th)
    json.dump(rep, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
