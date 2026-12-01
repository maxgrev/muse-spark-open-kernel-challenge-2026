"""Fit the free parameters to stock's 16-user check, then test on Patch A.

Targets: check job 804f01baa75a4790 (serving/patches/runs/patch_A_sr2.*.json),
`vs_stock.rungs[0].stock` for stock and `rungs[0]` for our build.

Free: pf_tok (chunk cost), pf_fixed (cost of any prefill forward), dec_scale
(decode step), host_per_tok (tokenizer). Everything else stays at its tagged
value in params.py.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from typing import Dict, Iterable, List, Tuple

from .engine import Sim
from .metrics import summarize
from .params import Params, patch_a, stock
from .workload import Load

STOCK16 = {"tok_s_per_gpu": 12261.1, "ttft_first_p90_s": 82.665, "ttft_later_p90_s": 0.324,
           "tok_s_per_user_e2e": 17.3}
PATCHA16 = {"tok_s_per_gpu": 16170.0, "ttft_first_p90_s": 62.108, "ttft_later_p90_s": 1.85,
            "tok_s_per_user_e2e": 22.8, "tok_s_per_user_p50": 64.7, "tok_s_per_user_e2e_p50": 49.9}
WEIGHTS = {"tok_s_per_gpu": 2.0, "ttft_first_p90_s": 1.0, "ttft_later_p90_s": 1.0, "tok_s_per_user_e2e": 0.5}


def simulate(p: Params, users: int, seeds: Iterable[int] = (1,), **load_kw) -> Dict[str, float]:
    acc: Dict[str, float] = {}
    seeds = list(seeds)
    for sd in seeds:
        m = summarize(Sim(p.replace(seed=sd), Load.judge(users, **load_kw)).run())
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + v / len(seeds)
    return acc


def loss(m: Dict[str, float], target: Dict[str, float], weights=WEIGHTS) -> float:
    return sum(w * math.log(m[k] / target[k]) ** 2 for k, w in weights.items())


def grid(base: Params) -> List[Tuple[float, Params, Dict[str, float]]]:
    out = []
    for pf_tok, pf_fixed, dec_scale, host in itertools.product(
        (78e-6, 80e-6, 82e-6),
        (0.0, 0.01, 0.02, 0.04),
        (1.8, 2.0, 2.2, 2.4, 2.6),
        (0.3e-6,),
    ):
        p = base.replace(pf_tok=pf_tok, pf_fixed=pf_fixed, dec_scale=dec_scale, host_per_tok=host)
        m = simulate(p, 16)
        out.append((loss(m, STOCK16), p, m))
    out.sort(key=lambda x: x[0])
    return out


def show(p: Params) -> Dict[str, float]:
    return {k: getattr(p, k) for k in ("pf_tok", "pf_fixed", "dec_scale", "host_per_tok")}


def main():
    res = grid(stock())
    rows = []
    for l, p, m in res[:8]:
        ma = simulate(patch_a(p), 16)
        rows.append({"loss": round(l, 4), "params": show(p),
                     "stock16": {k: round(m[k], 3) for k in STOCK16},
                     "patchA16": {k: round(ma[k], 3) for k in PATCHA16},
                     "patchA_loss": round(loss(ma, PATCHA16, {**WEIGHTS, "tok_s_per_user_p50": 0.5}), 4)})
    json.dump(rows, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
