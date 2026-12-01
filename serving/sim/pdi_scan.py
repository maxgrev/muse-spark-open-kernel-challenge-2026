"""Scan --prefill-decode-interval N and --prefill-decode-interval-min-bs M on the Nov 13 build, under each cost model
of a small prefill forward (sim/smallfwd.py). Research note: research/2026-11-13/prefill-interval.md.

  python3 -m sim.pdi_scan run  --out /path/scan.json [--seeds 6] [--models linear,flat,mid,lab]
  python3 -m sim.pdi_scan show --in /path/scan.json [--model lab]

Every number is a model forecast. A rung is anchored the way sim/forecast2.py does it: the judge's measured rung of
the scored Nov 13 file times (variant / base), where base is the same cost model at N = 0. So a model's own bias
cancels, and the table shows what the flag changes under that model. `drift` is that model's N = 0 tokens a second
over the measured one (0 = the model reproduces the judge's rung without help).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from multiprocessing import Pool
from typing import Dict, List

from . import forecast2 as FC
from . import refit2 as R
from .data import LOADS, OURS, STOCK_CHECKS, STOCK_RUNGS
from .engine import Sim
from .frontier import frontier
from .metrics import summarize
from .workload import Load

NS = (0, 1, 2, 4, 8, 16, 32)
MS = (0, 8, 12, 16, 20, 24, 28)
MODELS = ("linear", "flat", "mid", "lab")
KEYS = ("tok_s_per_gpu", "tok_s_per_user_e2e", "ttft_first_p90_s", "ttft_later_p90_s", "mean_decode_bs",
        "reqs_per_later_forward", "prefill_forwards", "decode_steps", "share_prefill_first", "share_prefill_later",
        "share_decode", "retracts")


def one(args):
    model, u, n, m, seed, th = args
    R.apply_load(th)
    p = FC.variant_params(th, u).replace(pf_small_model=model, prefill_decode_interval=n,
                                          prefill_decode_interval_min_bs=m, seed=seed)
    s = Sim(p, Load.judge(u, stagger=R.STAGGER)).run()
    mm = summarize(s)
    st = s.stats
    mm["mean_prefill_batch"] = sum(k * v for k, v in st.prefill_reqs_hist.items()) / max(1, st.n_prefill)
    return (model, u, n, m, seed), {k: mm[k] for k in KEYS + ("mean_prefill_batch",)}


def configs(models, seeds):
    th = FC.load_theta()
    jobs = []
    for model in models:
        for u in LOADS:
            jobs += [(model, u, 0, 0, sd, th) for sd in seeds]
            for n in NS[1:]:
                for m in MS:
                    jobs += [(model, u, n, m, sd, th) for sd in seeds]
    return jobs


def run(models, seeds, out):
    jobs = configs(models, seeds)
    res: Dict[str, dict] = {}
    with Pool(4) as pool:
        for i, (key, m) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            res["|".join(map(str, key))] = {k: float(f"{v:.6g}") for k, v in m.items()}
            if i % 500 == 0:
                print(i, len(jobs), file=sys.stderr, flush=True)
    json.dump({"seeds": list(seeds), "res": res}, open(out, "w"), separators=(",", ":"))


# ---------------- reading ----------------
def agg(res, model, u, n, m, seeds, key):
    xs = [res[f"{model}|{u}|{n}|{m}|{sd}"][key] for sd in seeds]
    return statistics.fmean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)


def mean_over(res, model, u, n, m, seeds):
    return {k: agg(res, model, u, n, m, seeds, k)[0] for k in KEYS + ("mean_prefill_batch",)}


def key_of(n, m):
    return (0, 0) if n == 0 else (n, m)


def stock_p90():
    """Stock's first-token p90 a load. 16 and 32: the judge's paired check (measured). 1 and 4: the fitted
    simulator's stock (inferred: the result files do not report stock's first-token time at 1 and 4 users)."""
    th = FC.load_theta()
    R.apply_load(th)
    out = {}
    for u in LOADS:
        if u == 32:
            c = STOCK_CHECKS["D5T1_32u"]
        elif u == 16:
            c = STOCK_CHECKS["D5_bv16_16u"]
        else:
            m = R.sim(R.params_for(th, "stock", "stock", R.STOCK_ACC[u]), u, seeds=(1, 2, 3, 4, 5, 6))
            out[u] = {"first": m["ttft_first_p90_s"], "later": m["ttft_later_p90_s"], "src": "fitted"}
            continue
        out[u] = {"first": c["first"], "later": c["later"], "src": "measured"}
    return out


def anchored(res, model, n, m, seeds, loads=LOADS):
    """Rungs and first-token p90s: measured x (variant / base), base = same model at N = 0."""
    rungs, first, later, sim_tok = {}, {}, {}, {}
    for u in loads:
        b = mean_over(res, model, u, 0, 0, seeds)
        v = mean_over(res, model, u, *key_of(n, m), seeds)
        o = OURS[("D5T1", u)]
        rungs[u] = (o["tok"] * v["tok_s_per_gpu"] / b["tok_s_per_gpu"],
                    o["e2e"] * v["tok_s_per_user_e2e"] / b["tok_s_per_user_e2e"])
        first[u] = o["first"] * v["ttft_first_p90_s"] / b["ttft_first_p90_s"]
        later[u] = o["later"] * v["ttft_later_p90_s"] / b["ttft_later_p90_s"]
    return rungs, first, later


def score(rungs):
    s, r = frontier(rungs)
    return s * FC.CAL, {u: v * FC.CAL for u, v in r.items()}


def table(data, model, seeds):
    res = data["res"]
    sp = stock_p90()
    rows = []
    for n in NS:
        for m in (MS if n else (0,)):
            rungs, first, later = anchored(res, model, n, m, seeds)
            s, ratios = score(rungs)
            row = {"N": n, "M": m, "score": s, "ratios": ratios, "rungs": rungs,
                   "first_ratio": {u: first[u] / sp[u]["first"] for u in LOADS},
                   "later_ratio": {u: later[u] / sp[u]["later"] for u in LOADS},
                   "first_p90": first, "later_p90": later}
            for u in LOADS:
                v = mean_over(res, model, u, *key_of(n, m), seeds)
                row[f"dec_bs_{u}"] = v["mean_decode_bs"]
                row[f"pf_bs_{u}"] = v["mean_prefill_batch"]
                row[f"later_bs_{u}"] = v["reqs_per_later_forward"]
                row[f"sim_tok_{u}"] = v["tok_s_per_gpu"]
            rows.append(row)
    return rows


def seed_noise(data, model, seeds, n, m):
    """Spread of the score over seeds: score of each seed alone against that seed's own base."""
    res = data["res"]
    out = []
    for sd in seeds:
        rungs = {}
        for u in LOADS:
            b = res[f"{model}|{u}|0|0|{sd}"]
            v = res[f"{model}|{u}|{n}|{m}|{sd}"] if n else b
            o = OURS[("D5T1", u)]
            rungs[u] = (o["tok"] * v["tok_s_per_gpu"] / b["tok_s_per_gpu"],
                        o["e2e"] * v["tok_s_per_user_e2e"] / b["tok_s_per_user_e2e"])
        out.append(score(rungs)[0])
    return statistics.fmean(out), statistics.stdev(out)


def show(data, model, seeds):
    rows = table(data, model, seeds)
    base = rows[0]["score"]
    print(f"model {model}, seeds {list(seeds)}; base score {base:.4f}")
    print("N  M  | score  gain% | 32u tok/s  e2e | 16u tok/s | 4u tok/s | 1u tok/s | 32u later x stock | first x | dec bs | pf bs")
    for r in rows:
        g = (r["score"] / base - 1) * 100
        print(f"{r['N']:2d} {r['M']:2d} | {r['score']:.4f} {g:+5.2f} | {r['rungs'][32][0]:8.0f} {r['rungs'][32][1]:5.2f} | "
              f"{r['rungs'][16][0]:8.0f} | {r['rungs'][4][0]:7.0f} | {r['rungs'][1][0]:7.0f} | "
              f"{r['later_ratio'][32]:.2f} {r['later_ratio'][16]:.2f} | {r['first_ratio'][32]:.2f} | "
              f"{r['dec_bs_32']:.1f} | {r['pf_bs_32']:.2f}")


# ---------------- sensitivity: other fits, other later-turn forward sizes ----------------
SENS = (("base", "fitted_nov13.json", 1.0), ("no start gap", "fitted_nov13_alt_no_stagger.json", 1.0),
        ("client thread", "fitted_nov13_alt_client_gap.json", 1.0),
        ("SWA every token", "fitted_nov13_alt_swa_every_token.json", 1.0),
        ("later forward x1.4", "fitted_nov13.json", 1.4), ("later forward x0.7", "fitted_nov13.json", 0.7))


def sens_one(args):
    label, path, lmult, model, u, n, m, seed = args
    import os
    th = FC.load_theta(os.path.join(FC.HERE, path))
    R.apply_load(th)
    p = FC.variant_params(th, u, later=lmult).replace(pf_small_model=model, prefill_decode_interval=n,
                                                       prefill_decode_interval_min_bs=m, seed=seed)
    mm = summarize(Sim(p, Load.judge(u, stagger=R.STAGGER)).run())
    return (label, model, u, n, m, seed), {k: mm[k] for k in KEYS}


def sens(cands, models, seeds, out):
    jobs = []
    for label, path, lm in SENS:
        for model in models:
            for u in LOADS:
                for n, m in [(0, 0)] + list(cands):
                    jobs += [(label, path, lm, model, u, n, m, sd) for sd in seeds]
    res = {}
    with Pool(4) as pool:
        for key, mm in pool.imap_unordered(sens_one, jobs, chunksize=8):
            res["|".join(map(str, key))] = mm
    table = {}
    for label, _, _ in SENS:
        for model in models:
            for n, m in cands:
                rungs, tok32 = {}, 0.0
                for u in LOADS:
                    def mean(nn, mm_, k):
                        return statistics.fmean(res[f"{label}|{model}|{u}|{nn}|{mm_}|{sd}"][k] for sd in seeds)
                    o = OURS[("D5T1", u)]
                    rungs[u] = (o["tok"] * mean(n, m, "tok_s_per_gpu") / mean(0, 0, "tok_s_per_gpu"),
                                o["e2e"] * mean(n, m, "tok_s_per_user_e2e") / mean(0, 0, "tok_s_per_user_e2e"))
                    if u == 32:
                        tok32 = rungs[u][0] / o["tok"] - 1
                        later32 = o["later"] * mean(n, m, "ttft_later_p90_s") / mean(0, 0, "ttft_later_p90_s")
                s_, _ = score(rungs)
                s0, _ = score({u: (OURS[("D5T1", u)]["tok"], OURS[("D5T1", u)]["e2e"]) for u in LOADS})
                table[f"{label}|{model}|{n}|{m}"] = {"score_gain_pct": (s_ / s0 - 1) * 100,
                                                     "tok32_gain_pct": tok32 * 100, "later32_s": later32}
    json.dump(table, open(out, "w"), indent=1)
    return table


def _tok32(model, scale, n, m, seeds, th):
    R.apply_load(th)
    p = FC.variant_params(th, 32)
    table = tuple((x, d * (scale if x == 32 else 1.0)) for x, d in p.dec_table)
    out = []
    for sd in seeds:
        q = p.replace(dec_table=table, pf_small_model=model, prefill_decode_interval=n,
                      prefill_decode_interval_min_bs=m, seed=sd)
        out.append(summarize(Sim(q, Load.judge(32, stagger=R.STAGGER)).run()))
    return {k: statistics.fmean(x[k] for x in out) for k in KEYS}


def recal(cands, seeds, out):
    """Re-solve the 32-user decode-step point under each cost model so that N = 0 gives the judge's 28,741 tok/s
    (the fit solved it under today's model), then read the candidates. Only the 32-user rung moves."""
    th = FC.load_theta()
    res = {}
    for model in MODELS:
        lo, hi = 0.85, 1.25
        for _ in range(12):
            mid = (lo + hi) / 2
            if _tok32(model, mid, 0, 0, seeds[:4], th)["tok_s_per_gpu"] > OURS[("D5T1", 32)]["tok"]:
                lo = mid
            else:
                hi = mid
        sc = (lo + hi) / 2
        base = _tok32(model, sc, 0, 0, seeds, th)
        res[model] = {"d32_scale": sc, "base_tok": base["tok_s_per_gpu"], "cands": {}}
        for n, m in cands:
            v = _tok32(model, sc, n, m, seeds, th)
            o = OURS[("D5T1", 32)]
            rungs = {u: (OURS[("D5T1", u)]["tok"], OURS[("D5T1", u)]["e2e"]) for u in LOADS}
            s0, _ = score(rungs)
            rungs[32] = (o["tok"] * v["tok_s_per_gpu"] / base["tok_s_per_gpu"],
                         o["e2e"] * v["tok_s_per_user_e2e"] / base["tok_s_per_user_e2e"])
            res[model]["cands"][f"{n}|{m}"] = {
                "tok32_gain_pct": (v["tok_s_per_gpu"] / base["tok_s_per_gpu"] - 1) * 100,
                "score_gain_pct": (score(rungs)[0] / s0 - 1) * 100,
                "later32_s": o["later"] * v["ttft_later_p90_s"] / base["ttft_later_p90_s"],
                "first32_s": o["first"] * v["ttft_first_p90_s"] / base["ttft_first_p90_s"]}
    json.dump(res, open(out, "w"), indent=1)
    return res


def to_csv(data, out):
    """One row a (model, N, M): the scan's every figure, anchored to the judge's measured Nov 13 rungs."""
    import csv
    seeds = data["seeds"]
    cols = ["model", "N", "M", "score", "score_gain_pct"]
    for k in ("tok_s_per_gpu", "tok_s_per_user", "first_p90_s", "first_x_stock", "later_p90_s", "later_x_stock",
              "mean_prefill_batch", "later_forward_batch", "mean_decode_batch", "sim_n0_drift"):
        cols += [f"{k}_{u}u" for u in LOADS]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for model in sorted({k.split("|")[0] for k in data["res"]}, key=MODELS.index):
            rows = table(data, model, seeds)
            base = rows[0]["score"]
            for r in rows:
                line = [model, r["N"], r["M"], round(r["score"], 4), round((r["score"] / base - 1) * 100, 2)]
                line += [round(r["rungs"][u][0]) for u in LOADS]
                line += [round(r["rungs"][u][1], 2) for u in LOADS]
                line += [round(r["first_p90"][u], 2) for u in LOADS]
                line += [round(r["first_ratio"][u], 3) for u in LOADS]
                line += [round(r["later_p90"][u], 3) for u in LOADS]
                line += [round(r["later_ratio"][u], 3) for u in LOADS]
                line += [round(r[f"pf_bs_{u}"], 2) for u in LOADS]
                line += [round(r[f"later_bs_{u}"], 2) for u in LOADS]
                line += [round(r[f"dec_bs_{u}"], 1) for u in LOADS]
                line += [round(mean_over(data["res"], model, u, 0, 0, seeds)["tok_s_per_gpu"] / OURS[("D5T1", u)]["tok"], 3)
                         for u in LOADS]
                w.writerow(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "show", "sens", "csv", "recal"])
    ap.add_argument("--out")
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--model", default="lab")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.models.split(","), tuple(range(1, a.seeds + 1)), a.out)
    elif a.cmd == "recal":
        r = recal([(4, 24), (8, 24), (16, 24), (8, 16), (8, 20), (8, 28)], tuple(range(1, a.seeds + 1)), a.out)
        for mdl, v in r.items():
            print(mdl, "d32 x", round(v["d32_scale"], 3), "base", round(v["base_tok"]))
            for k, c in v["cands"].items():
                print("  ", k, {x: round(y, 2) for x, y in c.items()})
    elif a.cmd == "csv":
        to_csv(json.load(open(a.inp)), a.out)
    elif a.cmd == "sens":
        cands = [(8, 24), (4, 24), (16, 24), (8, 16), (8, 28)]
        t = sens(cands, ("linear", "flat", "mid", "lab"), tuple(range(1, a.seeds + 1)), a.out)
        for k, v in t.items():
            print(k, {x: round(y, 2) for x, y in v.items()})
    else:
        d = json.load(open(a.inp))
        show(d, a.model, d["seeds"])


if __name__ == "__main__":
    main()
