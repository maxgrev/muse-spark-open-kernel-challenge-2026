"""Forecasts at 1, 4, 16 and 32 users for stock, our builds, flags and patch
designs. Every number printed is a model forecast, not a measurement.

  python -m sim.run [--seeds 3] [--json out.json] [--only name,...]
"""

from __future__ import annotations

import argparse
import json
import sys

from .fit import simulate
from .params import fitted, patch_a, patch_a_memfix

LOADS = (1, 4, 16, 32)
KEYS = ("wall_s", "tok_s_per_gpu", "ttft_first_p90_s", "ttft_later_p90_s", "tok_s_per_user_e2e",
        "tok_s_per_user_p50", "share_prefill_first", "share_prefill_later", "share_decode", "share_idle",
        "prefill_forwards", "later_only_forwards", "reqs_per_later_forward", "decode_steps",
        "mean_decode_bs", "loaded_tokens", "retracts", "host_busy_frac")


def scenarios():
    b = fitted()
    kv = dict(kv_full=b.kv_full, kv_swa=b.kv_swa)
    s = {
        "stock": b,
        "patchA_checked": patch_a(b),
        "patchA_memfix": patch_a_memfix(b),
        # ---- flags on stock ----
        "mixed_chunk": b.replace(mixed_chunk=True),
        "pdi_1": b.replace(prefill_decode_interval=1),
        "pdi_3": b.replace(prefill_decode_interval=3),
        "chunk_8192": b.replace(chunk=8192, max_prefill_tokens=8192),
        "chunk_32768": b.replace(chunk=32768, max_prefill_tokens=32768),
        "policy_lpm": b.replace(policy="lpm"),
        "policy_spf": b.replace(policy="spf"),
        "min_free_off": b.replace(min_free_slots=None),
        "min_free_8": b.replace(min_free_slots=8),
        # memory flags: capacity changes from the startup log's split (sched-map.md section 4)
        "no_prefill_graph": b.replace(kv_full=int(kv["kv_full"] * 1.42), kv_swa=int(kv["kv_swa"] * 1.42),
                                      pf_tok=b.pf_tok * 1.03, pf_fixed=b.pf_fixed + 0.010),
        "mem_frac_0.88": b.replace(kv_full=int(kv["kv_full"] * 1.11), kv_swa=int(kv["kv_swa"] * 1.11)),
        "swa_ratio_0.25": b.replace(kv_full=int(kv["kv_full"] * 1.7), kv_swa=int(kv["kv_full"] * 1.7 * 0.25)),
        "host_x0.5": b.replace(host_per_tok=b.host_per_tok * 0.5),
        "host_as_this_cpu": b.replace(host_per_tok=2.7e-6),
        "loadback_x10": b.replace(lb_per_tok=b.lb_per_tok * 10),
        # ---- patch designs ----
        "P1_chunk_reserve": b.replace(chunk_reserve=True),
        "P2_decode_between_chunks_1": b.replace(decode_between_chunks=1),
        "P2_decode_between_chunks_2": b.replace(decode_between_chunks=2),
        "P3_batch_wait_0.15": b.replace(batch_wait=0.15, batch_min_tokens=4000),
        "P1+P2": b.replace(chunk_reserve=True, decode_between_chunks=1),
        "P1+P2_on_patchA_memfix": patch_a_memfix(b).replace(chunk_reserve=True, decode_between_chunks=1),
        "P_mixed_spec": b.replace(mixed_spec=True),
        "P_mixed_spec_extra0.7": b.replace(mixed_spec=True, mixed_spec_extra=0.7),
        "P_mixed_spec_on_patchA_memfix": patch_a_memfix(b).replace(mixed_spec=True),
        "P_evict_mru": b.replace(evict_order="mru_idle"),
        "P_evict_mru_lbx10": b.replace(evict_order="mru_idle", lb_per_tok=b.lb_per_tok * 10),
        "P_evict_mru_on_patchA_memfix": patch_a_memfix(b).replace(evict_order="mru_idle"),
        "patchA_memfix_lbx10": patch_a_memfix(b).replace(lb_per_tok=b.lb_per_tok * 10),
        "mixed_on_patchA_memfix": patch_a_memfix(b).replace(mixed_chunk=True),
    }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    sc = scenarios()
    if a.only:
        sc = {k: v for k, v in sc.items() if k in a.only.split(",")}
        sc.setdefault("stock", fitted())
    res = {}
    for name, p in sc.items():
        res[name] = {}
        for u in LOADS:
            m = simulate(p, u, seeds=range(1, a.seeds + 1))
            res[name][u] = {k: m[k] for k in KEYS}
    st = res["stock"]
    for name in res:
        for u in LOADS:
            r = res[name][u]
            r["vs_stock_tok_s"] = r["tok_s_per_gpu"] / st[u]["tok_s_per_gpu"]
            r["vs_stock_ttft_first"] = r["ttft_first_p90_s"] / st[u]["ttft_first_p90_s"]
            r["vs_stock_ttft_later"] = r["ttft_later_p90_s"] / st[u]["ttft_later_p90_s"]
            r["vs_stock_e2e"] = r["tok_s_per_user_e2e"] / st[u]["tok_s_per_user_e2e"]
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    for name in res:
        cells = []
        for u in LOADS:
            r = res[name][u]
            flag = "!" if (r["vs_stock_ttft_first"] > 2 or r["vs_stock_ttft_later"] > 2) else ""
            cells.append(f"{u}u {r['vs_stock_tok_s']:.3f} ttf {r['vs_stock_ttft_first']:.2f} ttl "
                         f"{r['vs_stock_ttft_later']:.2f}{flag}")
        print(f"{name:28s} " + " | ".join(cells))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
