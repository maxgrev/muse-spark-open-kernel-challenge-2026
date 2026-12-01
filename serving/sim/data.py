"""The judge's measured numbers, copied from the result files in serving/patches/runs/.

Every number here is measured (the judge's own). Each rung is one concurrency of one job:
tok = tokens a second per GPU, e2e = per-user end-to-end speed (output tokens over summed
request time), p50 = per-user decode speed, median over requests, acc = accepted tokens a
step, first / later = first-token time p90 of first turns / later turns (s).

Kept apart from score.py so the Nov 12 fit (fitted_nov12.json, `--fit nov12`) stays as it was.
"""

from __future__ import annotations

LOADS = (1, 4, 16, 32)

# Stock's reference rungs: the same in both scored runs (frontier points, `stock_tok_s_per_gpu` and `tok_s_per_user`).
STOCK_RUNGS = {1: dict(tok=6418.9, e2e=139.7), 4: dict(tok=9926.2, e2e=55.9),
               16: dict(tok=12244.0, e2e=17.4), 32: dict(tok=12695.2, e2e=9.0)}
# Stock's paired runs inside the checks (same node as the check's rung): tok, e2e, first p90, later p90.
STOCK_CHECKS = {
    "A_sr2_16u": dict(users=16, tok=12261.1, e2e=17.3, first=82.665, later=0.324),
    "D5_bv16_16u": dict(users=16, tok=12314.4, e2e=17.4, first=83.5, later=0.343),
    "D5_32u": dict(users=32, tok=12695.2, e2e=9.0, first=183.35, later=2.81),
    "D5T1_32u": dict(users=32, tok=12637.9, e2e=9.0, first=185.878, later=3.257),
}

# Token pools, from each job's startup log (full, SWA).
KV = {
    "stock": (1_889_034, 1_511_227),
    "A_sr2m": (1_317_259, 1_053_807),  # Nov 12 scored
    "A_sr2": (1_089_931, 871_944),  # Nov 12 check (16 users)
    "D5": (3_410_084, 852_521),  # Nov 13 check 1 (32 users)
    "D5_bv": (3_066_304, 766_576),  # Nov 13 check 2 (16 users, block verification)
    "D5T1_check": (3_421_291, 855_322),  # Nov 13 check 3 (32 users)
    "D5T1": (3_790_412, 947_603),  # Nov 13 scored
}

# Our rungs. Key: (job label, users).
OURS = {
    # scored run of Nov 12, job 58ff2e72c29940a2, patch_A_sr2m, score 1.2826
    ("A", 1): dict(tok=7123.6, e2e=157.0, p50=228.7, acc=4.0, first=6.427, later=0.174, kv="A_sr2m"),
    ("A", 4): dict(tok=11899.0, e2e=67.0, p50=122.8, acc=3.8, first=14.995, later=0.185, kv="A_sr2m"),
    ("A", 16): dict(tok=16662.1, e2e=23.6, p50=56.6, acc=4.0, first=59.869, later=0.447, kv="A_sr2m"),
    ("A", 32): dict(tok=16636.4, e2e=11.8, p50=59.2, acc=4.0, first=133.274, later=4.608, kv="A_sr2m"),
    # check of Nov 12, job 804f01baa75a4790, patch_A_sr2 (16 users)
    ("A_chk", 16): dict(tok=16170.0, e2e=22.8, p50=64.7, acc=4.0, first=62.108, later=1.85, kv="A_sr2"),
    # scored run of Nov 13, job 6b003ad54ac64013, patch_D5GSznR2T1, score 2.3025
    ("D5T1", 1): dict(tok=10819.2, e2e=238.0, p50=356.7, acc=4.3, first=3.967, later=0.167, kv="D5T1"),
    ("D5T1", 4): dict(tok=18439.4, e2e=104.7, p50=194.2, acc=4.1, first=8.991, later=0.182, kv="D5T1"),
    ("D5T1", 16): dict(tok=25536.7, e2e=36.2, p50=79.2, acc=4.0, first=35.768, later=0.257, kv="D5T1"),
    ("D5T1", 32): dict(tok=28741.0, e2e=20.9, p50=64.6, acc=4.2, first=77.742, later=0.584, kv="D5T1"),
    # checks of Nov 13 (one repetition, one rung each)
    ("D5T1_chk", 32): dict(tok=28695.8, e2e=20.9, p50=63.8, acc=4.1, first=77.84, later=0.603, kv="D5T1_check"),
    ("D5", 32): dict(tok=26466.7, e2e=19.1, p50=61.0, acc=4.1, first=87.148, later=0.63, kv="D5"),
    ("D5_bv", 16): dict(tok=23551.8, e2e=33.4, p50=76.0, acc=3.9, first=38.48, later=0.278, kv="D5_bv"),
}

# The judge's frontier points (what it read off our rungs at stock's per-user speed): tok/s per GPU and ratio.
JUDGE_FRONTIER = {
    "A": dict(score=1.2826, tok={1: 7688.9, 4: 12589.4, 16: 16644.4, 32: 16636.4},
              ratio={1: 1.1979, 4: 1.2683, 16: 1.3594, 32: 1.3104}),
    "D5T1": dict(score=2.3025, tok={1: 15135.2, 4: 22265.6, 16: 28741.0, 32: 28741.0},
                 ratio={1: 2.3579, 4: 2.2431, 16: 2.3474, 32: 2.2639}),
}

# Rep spread the judge reports per rung (max over reps, relative).
SPREAD = {"A": {1: 0.0853, 4: 0.0539, 16: 0.0138, 32: 0.0}, "D5T1": {1: 0.0458, 4: 0.0518, 16: 0.0065, 32: 0.0}}

# Judge shape: tokens in a conversation, per conversation.
CONV_TOKENS = 1_039_974 + 13 * 220
