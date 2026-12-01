# Serving Track Artifacts & Verification Tooling (Team `maxgrev`)

Unified diffs, launch flags, standalone Hopper (`sm_90a`) CUDA kernels, compliance gates, shadow-judge tooling, and scheduler simulator from the Serving Track (November 12 – November 20, 2026; 8× NVIDIA H200 SXM serving `Muse-Spark-Open-816B-A42B-NVFP4` + `DFlash2` on SGLang `v0.5.23`, commit `297e54fd`).

## Shipped & Key Patches

| Name | File | Size | Score | Peak Mem vs Stock | Notes |
|---|---|---:|---:|---:|---|
| **`B8` (Final Scored)** | [`patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff`](patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff) | 409,432 B | **3.2341×** median (`#27` rerun; `#26 / 356` public `3.2143×`) | **`-0.01 GB`** rerun (`+0.6 GB` public; limit `+2.0`) | Full final stack: grouped/decode NVFP4 + `BX` BF16 MoE, `VJA`/`VA2` SM90 attention, `T1`/`OPF60`/`M4` multicast RS, `REPRT`+`D3Y`, `FLT2`, `D2`, `NARB`, `TAPS`/`TAPC`/`MEMT`, `PL4`/`PL5`, `PD0`, `TPS`, `R4` router shapes. Flags: [`flags/lab_swa012_lf_pdi16m24_mf8320_dl_soi_d60_nopad.json`](flags/lab_swa012_lf_pdi16m24_mf8320_dl_soi_d60_nopad.json). Technical notes: [`judge-notes-B8.md`](judge-notes-B8.md). |
| **`T2` (Post-Close Fix)** | [`patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff`](patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff) | 409,581 B | *(unsubmitted)* | *(eliminates `+5.1 GB` staircase)* | `B8` + one persistent `[16384, 40960]` `_taps_copy` buffer eliminating the variable-bucket `torch.cat` allocator staircase with zero speed loss. |
| **`gate` (Nov 19 Fallback)** | [`patches/patch_N3uFAT2cD60.diff`](patches/patch_N3uFAT2cD60.diff) | 404,657 B | **3.1034×** | **`-3.3 GB`** *(CLEAN)* | Cleanest memory-margin fallback (`FLT2` + `OPF60` + `DKS` + `XS2`). Flags: [`flags/lab_swa012_lf_pdi16m24_mf8320_dl_soi_d60.json`](flags/lab_swa012_lf_pdi16m24_mf8320_dl_soi_d60.json). |

## Applying a Patch to SGLang `297e54fd`

```bash
git clone --filter=blob:none https://github.com/sgl-project/sglang /tmp/sglang-297e54fd
git -C /tmp/sglang-297e54fd checkout 297e54fd105e974cdf401e5b4d20253a22c16f90
git -C /tmp/sglang-297e54fd apply --check /path/to/serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff
```

## Reusable Verification & Audit Tools

- **[`harness/rule_gate.py`](harness/rule_gate.py)** — Automated compliance gate checking the 409,600 B diff cap, 400-char line limit, allowed paths under `python/sglang/`, readable source rules, and denied flags against [`harness/rules_cache.json`](harness/rules_cache.json).
- **[`harness/expdb.py`](harness/expdb.py) & [`harness/experiments.jsonl`](harness/experiments.jsonl)** — Append-only experiment ledger holding 99 structured Serving Track experiment records (`E0001`–`E0099`).
- **[`tools/`](tools/)** — Mechanical equivalence & patch hygiene tools: `ast_equal.py`, `ctok_equal.py` (prove comment cuts alter zero Python AST or C/CUDA tokens), `check_credits.py` (verifies zero attribution/license lines are dropped), `delta_lines.py`, `diet5_apply.py`, `d3y_apply.py`, `m4_apply.py`.
- **[`bench/gain_calc.py`](bench/gain_calc.py) & [`bench/gain_front.py`](bench/gain_front.py)** — Calibrated per-part and whole-gap score pricers across the four concurrency rungs.
- **[`owncheck/`](owncheck/) + [`level2/`](level2/) + [`lab/`](lab/)** — Private 8-GPU shadow-judge harness (`owncheck.py`, `ocload.py`, `ocprobe.py`, `ocprofile.py`, `compare_runs.py`) replicating the judge's launch line, `uid 65534` sandbox check, 1 Hz telemetry, and input-logprob memory probe.
- **[`sim/`](sim/)** — Discrete-event serving scheduler simulator (`engine.py`, `frontier.py`, `pdi_scan.py`).
- **[`kernels/`](kernels/)** — Standalone Hopper CUDA kernel sources (`muse_spark_decode_moe.cu`, `muse_spark_router.cu`, `muse_spark_small_gemm.cu`, `muse_spark_slice_gemm.cu`, `muse_spark_verify_attn.cu`).
