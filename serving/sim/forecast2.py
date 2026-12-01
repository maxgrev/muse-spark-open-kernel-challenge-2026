"""Forecasts on top of the Nov 13 scored file, from the Nov 13 refit (sim/fitted_nov13.json).

A forecast is anchored: the simulator runs the measured file (base) and the variant; each rung of the variant is
the judge's measured rung times (variant / base) for tokens a second and for per-user end-to-end speed. So the
simulator's constant biases (it reads per-user speed 2-5% low at 4+ users) cancel, and the base reproduces the
judge's four rungs exactly. The frontier then reads those rungs; the result is scaled by 2.3025 / 2.3106 (the
frontier code's gap to the judge on the measured rungs: the judge pairs repetitions) so the base is 2.3025.

  python3 -m sim.forecast2 build [--chunk 1 --later 1 --dec 1,1,1,1 --dec-ms 0,0,0,0 --acc 1 --raw]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Optional, Sequence

from . import refit2 as R
from .data import KV, LOADS, OURS, JUDGE_FRONTIER
from .frontier import frontier, regimes
from .params import Params

HERE = os.path.dirname(os.path.abspath(__file__))
FIT2_FILE = os.path.join(HERE, "fitted_nov13.json")
BASE_JOB = "D5T1"
CAL = JUDGE_FRONTIER["D5T1"]["score"] / 2.3106407682103383  # judge / frontier code on the judge's own rungs


def load_theta(path: str = FIT2_FILE) -> dict:
    return json.load(open(path))


def variant_params(th: dict, u: int, chunk=1.0, later=1.0, dec=(1, 1, 1, 1), dec_ms=(0, 0, 0, 0), acc=1.0,
                   kv: Optional[int] = None, kv_swa: Optional[int] = None) -> Params:
    """The measured Nov 13 file at load u, with multipliers: chunk (forward time of batches over 2,048 tokens),
    later (2,048 tokens or fewer), dec (decode step a load), dec_ms (ms taken off the step a load), acc."""
    o = OURS[(BASE_JOB, u)]
    p = R.params_for(th, BASE_JOB, o["kv"], o["acc"] * acc)
    table = tuple((x, max(0.002, d * m - ms / 1000.0)) for (x, d), m, ms in zip(p.dec_table, dec, dec_ms))
    kvf, kvs = KV[o["kv"]]
    if kv is not None:
        kvf, kvs = kv, (kv_swa if kv_swa is not None else int(kv * 0.25))
    return p.replace(dec_table=table, fwd_mult_large=p.fwd_mult_large * chunk, fwd_mult_small=p.fwd_mult_small * later,
                     kv_full=kvf, kv_swa=kvs)


def simulate_all(th: dict, seeds=(1, 2, 3, 4, 5, 6), **kw) -> Dict[int, dict]:
    return {u: R.simulate(variant_params(th, u, **kw), u, seeds=seeds) for u in LOADS}


def anchored(th: dict, base: Dict[int, dict], var: Dict[int, dict]) -> Dict[int, tuple]:
    """Measured rungs scaled by the simulator's variant / base."""
    out = {}
    for u in LOADS:
        o = OURS[(BASE_JOB, u)]
        out[u] = (o["tok"] * var[u]["tok_s_per_gpu"] / base[u]["tok_s_per_gpu"],
                  o["e2e"] * var[u]["tok_s_per_user_e2e"] / base[u]["tok_s_per_user_e2e"])
    return out


def forecast(th: dict, raw: bool = False, base=None, **kw) -> dict:
    base = base or simulate_all(th)
    var = simulate_all(th, **kw)
    if raw:
        rungs = {u: (var[u]["tok_s_per_gpu"], var[u]["tok_s_per_user_e2e"]) for u in LOADS}
        s, r = frontier(rungs)
    else:
        rungs = anchored(th, base, var)
        s, r = frontier(rungs)
        s *= CAL
        r = {u: v * CAL for u, v in r.items()}
    return {"score": s, "ratios": r, "rungs": rungs, "regimes": regimes(rungs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--chunk", type=float, default=1.0)
    ap.add_argument("--later", type=float, default=1.0)
    ap.add_argument("--dec", default="1,1,1,1")
    ap.add_argument("--dec-ms", default="0,0,0,0")
    ap.add_argument("--acc", type=float, default=1.0)
    ap.add_argument("--kv", type=int, default=None)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--fit-file", default=FIT2_FILE)
    a = ap.parse_args()
    th = load_theta(a.fit_file)
    f = forecast(th, raw=a.raw, chunk=a.chunk, later=a.later, dec=tuple(float(x) for x in a.dec.split(",")),
                 dec_ms=tuple(float(x) for x in a.dec_ms.split(",")), acc=a.acc, kv=a.kv)
    json.dump({"score": f["score"], "ratios": f["ratios"], "rungs": f["rungs"]}, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
