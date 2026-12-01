"""Cost of a small prefill forward (2,048 tokens or fewer, later turns) as a function of the batch.

Today's engine (`pf_small_model = "linear"`): t = (fixed + per-request + per-token x padded tokens + attention) x
fwd_mult_small, with a fixed part of 12 ms of 85 ms before the multiplier. That is nearly linear in tokens.
Two more models, built from the lab's figures (H100 lab and H200 kernel models; every input below carries its
source), both scaled so that a lone 753-token turn at an 80K prefix costs what the fitted engine says (52 ms on
the Nov 13 build):

  lab   the sum of parts below, each a function of the rows in the batch
  mid   the mean of today's model (small multiplier kept on, see `flat`) and `lab`, batch by batch
  flat  today's model without the step at 2,048 tokens (diagnostic): the engine's `fwd_mult_large` applies above
        2,048 tokens, so a batch of three later turns (2,259 tokens) is today charged at the first-turn chunk's
        per-token rate. `flat` keeps `fwd_mult_small` for every batch of later turns up to `pf_small_max` tokens (16,384, the admission budget).

Parts of one forward, in lab milliseconds (62 layers), for a batch of n padded tokens in R requests:

  experts      62 x E(n)       E: ms a layer on the busiest rank, real routes, table below
                               (research/2026-11-13/prefill-experts.md section 11.1: 0.475 / 0.538 / 0.764 at
                               753 / 1,000 / 2,000 rows; 3.45 at 16,384 from refit-2.md section 7)
  collectives  62 x 6 x c(n)   c = 28 us + 21.5 ns x n: 50 us at 1,024 tokens, 72 at 2,048
                               (prefill-proj.md P2.1 measured; 392 us at 16,384 fits the same line); 6 collectives
                               a layer is inferred: the lab's 143 ms of collectives in a 516 ms chunk is 2.31 ms a
                               layer, 5.9 of the 392 us gathers
  dense GEMMs  62 x 8.4 x g(n) g: one row-share GEMM, us, table from prefill-proj.md P2.1 (30 us up to 1,024
                               tokens, 37 at 2,048, 182 at 16,384); 8.4 per layer is inferred from the lab's 94 ms
                               of GEMMs in a 516 ms chunk
  attention    A x max(1, tiles / 132)   A = 11.4 (P / 81,000) + 2.1 ms (full layers scale with the prefix P,
                               sliding layers do not); prefill-attn.md: 13.5 ms of the 94 ms at 1,019 queries and
                               an 81K prefix. A tile is 24 query tokens x 1 KV head, 2 KV heads a rank. One
                               request of 753 tokens is 64 tiles on 132 SMs, so it runs as long as a 1,019-token
                               one (about 86 tiles) and a second request fills the idle SMs. Inferred from FA3's
                               tile layout; not measured at two requests.
  rest         R0 + R1 x n     the glue (0.42 us a token, prefill-attn.md), the drafter's fc GEMM (0.9 us a token,
                               chunk-gap.md) and the fixed remainder R0, set so that the lab's 94 ms at 1,019
                               tokens and 81K prefix holds exactly.

Scale: lab ms x k, where k makes the lone 753-token turn equal the engine's own figure. On the Nov 13 build
k = 0.59 (the judge's H200 build is 41% faster than the lab's H100 forward at this size; the fit pins the 52 ms
only to +-15%).
"""

from __future__ import annotations

import bisect
from typing import Sequence, Tuple

LAYERS = 62
SMS = 132

# E(n): ms a layer, busiest rank (prefill-experts.md 11.1; the 16,384 point from refit-2.md section 7)
E_TABLE: Tuple[Tuple[int, float], ...] = ((753, 0.475), (1000, 0.538), (2000, 0.764), (16384, 3.45))
# g(n): us for one row-share GEMM (prefill-proj.md P2.1: pooler and unpooler, mean)
G_TABLE: Tuple[Tuple[int, float], ...] = ((1024, 29.65), (2048, 34.3), (4096, 47.55), (16384, 181.5))
COLL_FIXED_US = 28.0
COLL_PER_TOK_US = 0.0215
COLL_PER_LAYER = 6
GEMM_PER_LAYER = 8.4
ATTN_FULL_MS = 11.4  # full layers at 1,019 q, 81K prefix, lab H100 (prefill-attn.md)
ATTN_SLIDE_MS = 2.1
ATTN_PREFIX = 81000.0
TILE_TOKENS = 24
KV_HEADS_PER_RANK = 2
REST_PER_TOK_MS = (0.42 + 0.9) * 1e-3
LAB_TOTAL_MS = 94.0  # the lab's later turn: 1,019 tokens, 81K prefix, 62 layers (prefill-attn.md)
LAB_N, LAB_PREFIX = 1019, 81000.0

REF_TOKENS = 753
REF_PREFIX = 80000.0


def _lin(table: Sequence[Tuple[float, float]], x: float) -> float:
    xs = [a for a, _ in table]
    if x <= xs[0]:
        (x0, y0), (x1, y1) = table[0], table[1]
    elif x >= xs[-1]:
        (x0, y0), (x1, y1) = table[-2], table[-1]
    else:
        i = bisect.bisect_right(xs, x)
        (x0, y0), (x1, y1) = table[i - 1], table[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def experts_ms(n: float) -> float:
    return LAYERS * max(0.05, _lin(E_TABLE, n))


def collectives_ms(n: float) -> float:
    return LAYERS * COLL_PER_LAYER * (COLL_FIXED_US + COLL_PER_TOK_US * n) * 1e-3


def gemms_ms(n: float) -> float:
    return LAYERS * GEMM_PER_LAYER * max(29.0, _lin(G_TABLE, n)) * 1e-3


def tiles(ext: Sequence[int]) -> int:
    return sum(-(-e // TILE_TOKENS) * KV_HEADS_PER_RANK for e in ext)


def attention_ms(ext: Sequence[int], prefix: float) -> float:
    a = ATTN_FULL_MS * prefix / ATTN_PREFIX + ATTN_SLIDE_MS
    return a * max(1.0, tiles(ext) / SMS)


def _parts_no_rest(n: float, ext: Sequence[int], prefix: float) -> float:
    return experts_ms(n) + collectives_ms(n) + gemms_ms(n) + attention_ms(ext, prefix) + REST_PER_TOK_MS * n


# R0 closes the lab's 94 ms at 1,019 tokens (one request, 81K prefix)
REST_FIXED_MS = LAB_TOTAL_MS - _parts_no_rest(LAB_N, [LAB_N], LAB_PREFIX)


def lab_ms(n_padded: float, ext: Sequence[int], prefix: float) -> float:
    """Lab milliseconds of one forward: n_padded tokens (graph size), ext = new tokens of each request, prefix =
    mean tokens already cached."""
    return _parts_no_rest(n_padded, ext, prefix) + REST_FIXED_MS


def parts(n_padded: float, ext: Sequence[int], prefix: float) -> dict:
    return {"experts": experts_ms(n_padded), "collectives": collectives_ms(n_padded), "gemms": gemms_ms(n_padded),
            "attention": attention_ms(ext, prefix), "rest": REST_FIXED_MS + REST_PER_TOK_MS * n_padded}


def ref_lab_ms(bucket) -> float:
    """The lone 753-token turn at an 80K prefix (what the engine's fitted forward measures)."""
    return lab_ms(bucket(REF_TOKENS), [REF_TOKENS], REF_PREFIX)
