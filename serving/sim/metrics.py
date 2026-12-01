"""The judge's figures from a finished simulation (definitions fitted to the
check result: throughput counts prompt and output tokens over the rung's wall
time; end-to-end speed is output tokens over summed request time)."""

from __future__ import annotations

import statistics
from typing import Dict, List


def pct(xs: List[float], q: float) -> float:
    """numpy's default (linear) percentile."""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(sim, gpus: int = 8) -> Dict[str, float]:
    reqs = sim.done
    t0 = min(r.t_send for r in reqs)
    wall = sim.t_end - t0
    toks = sum(r.conv.spec.prompts[r.turn] + r.out for r in reqs)
    first = [r.t_first - r.t_send for r in reqs if r.turn == 0]
    later = [r.t_first - r.t_send for r in reqs if r.turn > 0]
    lat = [r.t_final - r.t_send for r in reqs]
    dec = [(r.out - 1) / (r.t_final - r.t_first) for r in reqs if r.t_final > r.t_first]
    st = sim.stats
    busy = sum(st.busy.values())
    out = {
        "wall_s": wall,
        "tok_s_per_gpu": toks / wall / gpus,
        "ttft_first_p90_s": pct(first, 0.9),
        "ttft_later_p90_s": pct(later, 0.9),
        "ttft_later_p50_s": pct(later, 0.5),
        "tok_s_per_user_e2e": sum(r.out for r in reqs) / sum(lat),
        "tok_s_per_user_e2e_p50": statistics.median(r.out / l for r, l in zip(reqs, lat)),
        "tok_s_per_user_p50": statistics.median(dec) if dec else float("nan"),
        "gpu_busy_frac": busy / wall,
        "share_prefill_first": st.busy["prefill_first"] / wall,
        "share_prefill_later": st.busy["prefill_later"] / wall,
        "share_decode": (st.busy["decode"] + st.busy["mixed_decode_rows"]) / wall,
        "share_idle": 1 - busy / wall,
        "prefill_forwards": st.n_prefill,
        "later_only_forwards": st.later_only_forwards,
        "reqs_per_later_forward": st.later_only_reqs / max(1, st.later_only_forwards),
        "decode_steps": st.n_decode,
        "mean_decode_bs": st.decode_bs_sum / max(1, st.n_decode),
        "host_busy_frac": st.host_busy / wall,
        "loaded_tokens": st.loaded_tokens,
        "retracts": st.retracts,
    }
    return out
