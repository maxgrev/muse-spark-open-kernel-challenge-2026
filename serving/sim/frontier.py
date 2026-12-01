"""The judge's frontier rule, with the regime it is in (which of our rungs set each ratio).

Rule (fits both scored runs: Nov 12 within 0.6% a ratio, Nov 13 within 1.0%; see refit-2.md section 1):
our four rungs are points (per-user end-to-end speed, tokens a second per GPU), joined by straight lines in
log-log; each ratio is the reading at stock's per-user speed over stock's tokens a second; below our slowest
rung the reading is that rung's tokens a second; above our fastest, the last segment is extended (untested).
Score = geometric mean of the four ratios.

`frontier` is the same code as score.frontier (kept there under that name for the Nov 12 forecasts);
`regimes` says which rungs set each reading and with what weight; `weights` is d ln score / d ln rung.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .data import STOCK_RUNGS

Rungs = Dict[int, Tuple[float, float]]  # users -> (tok/s per GPU, per-user e2e tok/s)


def _stock(stock=None) -> Dict[int, Tuple[float, float]]:
    s = stock or STOCK_RUNGS
    return {u: ((v["tok"], v["e2e"]) if isinstance(v, dict) else tuple(v)) for u, v in s.items()}


def reading(ours: Rungs, e2e: float) -> Tuple[float, List[Tuple[int, float]]]:
    """(tok/s read at the per-user speed e2e, [(rung users, weight in ln tok)]). Weights sum to 1."""
    pts = sorted(((math.log(e), math.log(t), u) for u, (t, e) in ours.items()))
    x = math.log(e2e)
    if x <= pts[0][0]:
        return math.exp(pts[0][1]), [(pts[0][2], 1.0)]
    seg = None
    for a, b in zip(pts, pts[1:]):
        if a[0] <= x <= b[0]:
            seg = (a, b)
            break
    if seg is None:
        seg = (pts[-2], pts[-1])  # above our fastest rung: the last segment, extended
    a, b = seg
    t = (x - a[0]) / (b[0] - a[0])
    y = a[1] + (b[1] - a[1]) * t
    return math.exp(y), [(a[2], 1.0 - t), (b[2], t)]


def frontier(ours: Rungs, stock=None, version: str = "v1") -> Tuple[float, Dict[int, float]]:
    """Score and the four ratios. version "v1" is the only rule so far; the name is for later rules."""
    if version != "v1":
        raise ValueError(version)
    st = _stock(stock)
    ratios = {u: reading(ours, es)[0] / ts for u, (ts, es) in st.items()}
    score = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
    return score, ratios


def regimes(ours: Rungs, stock=None) -> Dict[int, dict]:
    """For each stock load: which of our rungs set the reading, their weights, and the ratio."""
    st = _stock(stock)
    out = {}
    for u, (ts, es) in st.items():
        y, w = reading(ours, es)
        out[u] = {"stock_e2e": es, "reading": y, "ratio": y / ts, "rungs": [(r, wt) for r, wt in w if wt > 1e-12],
                  "capped": es <= min(e for _, e in ours.values())}
    return out


def weights(ours: Rungs, stock=None) -> Dict[int, float]:
    """d ln score / d ln tok of each of our rungs, holding every per-user speed fixed (sums to 1)."""
    st = _stock(stock)
    acc = {u: 0.0 for u in ours}
    for u, (ts, es) in st.items():
        for r, wt in reading(ours, es)[1]:
            acc[r] += wt / len(st)
    return acc


def crossings(ours: Rungs, stock=None) -> List[dict]:
    """Where the regime changes: for each of our rungs, the per-user speed (and factor over today's) at which
    it passes the next stock per-user speed above or below it, i.e. the reading's bracket changes."""
    st = _stock(stock)
    out = []
    pts = sorted(((e, u) for u, (t, e) in ours.items()))
    for e, u in pts:
        for us, (ts, es) in sorted(st.items(), key=lambda kv: kv[1][1]):
            out.append({"rung": u, "e2e_now": e, "stock_load": us, "stock_e2e": es, "factor": es / e,
                        "above": e > es})
    return out
