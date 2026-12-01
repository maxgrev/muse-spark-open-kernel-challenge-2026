"""Every number the model uses, each tagged with where it came from.

Tags (PROVENANCE): "judge" = read off the judge's check result or launch args;
"code" = read in SGLang 297e54fd; "bench" = our benches (win-plan.md section 3,
stock-parts.md, patch-a-h200.md); "cpu" = timed on this CPU box
(host_bench.py); "fitted" = fitted to the stock check at 16 users (fit.py);
"guess" = no data, a stated guess.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Tuple

# The prefill graph sizes stock captures (startup log of check 1).
PREFILL_BUCKETS = (
    4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192,
    208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512, 576, 640, 704,
    768, 832, 896, 960, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072,
    3328, 3584, 3840, 4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192, 8704,
    9216, 9728, 10240, 10752, 11264, 11776, 12288, 12800, 13312, 13824, 14336,
    14848, 15360, 15872, 16384,
)


@dataclass
class Params:
    # ---- GPU: one prefill (extend) forward, seconds ----
    # t = pf_fixed + pf_per_req * n_reqs + pf_tok * bucket(N)
    #     + pf_attn * sum(ext * (prefix + ext / 2)) + load-back
    pf_fixed: float = 0.020
    pf_per_req: float = 0.001
    pf_tok: float = 70e-6
    pf_attn: float = 1.3e-10
    # Patch-style change to prefill: multiply the per-token cost at N tokens.
    # A tuple of (tokens, factor) points, log-interpolated; () means 1.0.
    pf_tok_factor: Tuple[Tuple[int, float], ...] = ()
    buckets: Tuple[int, ...] = PREFILL_BUCKETS
    # ---- GPU: one decode step (draft + verify), seconds, at ~80K contexts ----
    dec_table: Tuple[Tuple[int, float], ...] = ((1, 0.012), (4, 0.014), (16, 0.030), (32, 0.043))
    dec_scale: float = 1.0
    accept_mean: float = 4.0  # tokens committed a step, per request
    block: int = 8
    # ---- host: the HTTP/tokenizer process, one thread, FIFO ----
    host_fixed: float = 0.005
    host_per_tok: float = 2.7e-6  # seconds per prompt token, per turn
    out_lat: float = 0.003  # detokenizer + HTTP for one output
    think: float = 0.0  # client gap between reply and next turn
    client_gap: float = 0.0  # serial client thread: seconds of client work a request, FIFO across users (Nov 13 refit)
    # ---- scheduler (launch args and code defaults) ----
    chunk: int = 16384  # --chunked-prefill-size
    max_prefill_tokens: int = 16384
    max_running: int = 32
    min_free_slots: Optional[int] = 4  # DFlash auto: min(4, max(2, (32+5)//6))
    policy: str = "fcfs"  # fcfs | lpm | spf
    mixed_chunk: bool = False
    prefill_decode_interval: int = 0  # --prefill-decode-interval N: N decode rounds after each prefill batch
    prefill_decode_interval_min_bs: int = 0  # --prefill-decode-interval-min-bs M: the rule holds while running >= M
    overlap: bool = True
    # ---- patch knobs (not in stock) ----
    chunk_reserve: bool = False  # cap a chunked request's chunk to fit shorter waiting prefills (as spf does) under any order
    decode_between_chunks: int = 0  # decode steps after each chunk while a chunked request is in flight
    batch_wait: float = 0.0  # hold small prefills up to this long while decode runs...
    batch_min_tokens: int = 0  # ...until this many prompt tokens wait
    mixed_spec: bool = False  # mixed step whose decode rows carry their full verify block (patch design)
    mixed_spec_extra: float = 0.4  # added forward time, as a fraction of a standalone decode step (guess)
    # ---- build multipliers (score.py) ----
    fwd_mult_small: float = 1.0  # whole prefill forward time, batches of <= fwd_mult_threshold tokens
    fwd_mult_large: float = 1.0  # ... above it (first-turn chunks)
    fwd_mult_threshold: int = 2048
    # Cost of a small forward (sim/smallfwd.py): "linear" = the model above, unchanged; "lab" = parts from the lab's
    # figures; "mid" = mean of "flat" and "lab"; "flat" = linear without the step at 2,048 tokens.
    pf_small_model: str = "linear"
    pf_small_max: int = 16384  # the lab/mid/flat models price batches of later turns up to this many tokens
    swa_running_window: bool = False  # True: a running request holds only a window in the SWA pool
    evict_order: str = "lru"  # lru | mru_idle (evict the most recently finished idle conversation first)
    # ---- memory ----
    kv_full: int = 1_889_034
    kv_swa: int = 1_511_227
    swa_window: int = 2048
    lb_per_tok: float = 0.30e-6  # GPU seconds per token loaded back from host
    lb_fixed: float = 0.002
    reserve_ratio: float = 0.7  # SGLANG_INIT_NEW_TOKEN_RATIO
    seed: int = 1

    def replace(self, **kw) -> "Params":
        return dataclasses.replace(self, **kw)


PROVENANCE = {
    "pf_fixed": "fitted (stock 16-user wall and later-turn TTFT); prior 0.01-0.04",
    "pf_per_req": "guess (metadata and eager attention per request)",
    "pf_tok": "fitted (stock first-turn TTFT p90 = 16 first turns back to back); floor 21 us/token (muse_prefill_layer/TASK.md)",
    "pf_attn": "bench-derived: 2x the FA3 floor of TASK.md (16 full layers, 1.06 us a context token a 16K chunk)",
    "pf_tok_factor": "bench (patch-a-h200.md expert speedups) x expert share of a chunk (0.59 s, win-plan.md section 3)",
    "dec_table": "bench-derived forecast (win-plan.md section 3, checks.md: 12/14/30/43 ms stock)",
    "dec_scale": "fitted within 0.8-1.3",
    "accept_mean": "judge (acceptance 4.0 on our build at 16 users; assumed the same for stock)",
    "host_per_tok": "cpu (host_bench.py on this 2.1 GHz Xeon: 0.23-0.49 s a turn at 74-86K tokens); scaled",
    "host_fixed": "guess",
    "out_lat": "guess",
    "think": "judge (end-to-end speed x 26 turns matches the wall time: no gap)",
    "chunk": "judge launch args",
    "max_prefill_tokens": "judge startup log",
    "max_running": "judge launch args",
    "min_free_slots": "code (min_free_slots_delayer.py: DFlash auto)",
    "prefill_decode_interval": "code (scheduler.py:1351-1357, 1400-1426, 4015); the value is a scan variable",
    "prefill_decode_interval_min_bs": "code (same); the value is a scan variable",
    "pf_small_model": "linear = fitted; lab and mid = smallfwd.py (lab figures, inferred scaling)",
    "policy": "judge startup log (fcfs)",
    "kv_full": "judge (token_capacity, stock)",
    "kv_swa": "judge (token_capacity_swa, stock)",
    "swa_window": "model config (2,048)",
    "lb_per_tok": "guess from bytes: 4.1 KB full + 2.6 KB draft a token per GPU over ~22 GB/s",
    "lb_fixed": "guess",
    "reserve_ratio": "code (SGLANG_INIT_NEW_TOKEN_RATIO)",
}


def stock() -> Params:
    """Stock at the judge's launch args (before fitting)."""
    return Params()


# Fit to stock's 16-user check (fit.py, research/2026-11-13/sched-map.md section 3).
FITTED = dict(pf_tok=80e-6, pf_fixed=0.01, dec_scale=2.2, host_per_tok=0.3e-6)


def fitted() -> Params:
    return Params(**FITTED)


def _patch_a_factor(share: float) -> Tuple[Tuple[int, float], ...]:
    # patch-a-h200.md: sr2 against stock, expert layer, prefill sizes:
    # 512-1,024 tokens 1.59-2.35 (take 1.9), 2,048-16,384 1.98-3.02 (2.73 at 16K
    # from the 2.85 measured there x 0.958 for sr2's rounding).
    pts = ((768, 1.9), (2048, 2.2), (16384, 2.73))
    return tuple((n, 1.0 - share * (1.0 - 1.0 / s)) for n, s in pts)


def patch_a(base: Params, expert_share: float = 0.46) -> Params:
    """Patch A sr2 as checked on Nov 12: faster experts, lost KV capacity."""
    return base.replace(
        pf_tok_factor=_patch_a_factor(expert_share),
        dec_table=((1, 0.0109), (4, 0.0124), (16, 0.022), (32, 0.0285)),
        kv_full=1_089_931,
        kv_swa=871_944,
    )


def patch_a_memfix(base: Params, expert_share: float = 0.46) -> Params:
    """Patch A with stock's KV capacity (the 'm' files), a forecast."""
    return patch_a(base, expert_share).replace(kv_full=base.kv_full, kv_swa=base.kv_swa)
