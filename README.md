# Muse Spark Open Kernel Challenge 2026 (`maxgrev`)

Curated Hopper (`sm_90a`) CUDA kernels, 8×H200 SGLang serving patches, verification harness, and technical + operational postmortems from **Max Grev**'s 30-day run in the **Muse Spark Open Kernel Challenge** (October 22 – November 20, 2026), optimizing Meta's `Muse-Spark-Open-816B-A42B-NVFP4` model + `DFlash2` speculative drafter on NVIDIA H200 SXM GPUs.

**Solo entrant · `~$575` rented spot/preemptible GPUs · 30 days → Top 30 of 356 serving entries (`3.23×` on an 816B MoE, `38,302 tok/s/GPU`).** I directed strategy, hardware budgets, verification gates, and architecture calls while running an autonomous multi-agent coding rig (`Claude`, `Codex`, and external adversarial reviews from `GPT-6.1 Astra` and `Gemini`) to build the kernels, serving patches, and tooling.

---

## Highlights (15-Second Summary)

- **3.2341× held-out median (`-0.01 GB` vs. stock)** on an 816B MoE across 8×H200 in `409,432 bytes` -- custom Hopper NVFP4/BF16 MoE & attention kernels, runtime NVSwitch expert replication (`REPRT`+`D3Y`), 4-band multicast reduce-scatter (`M4`), sequence-split prefill (`OPF`), merged prefill+verify (`D2`), and Triton prompt lookup (`PL4`/`PL5`).
- **Exact ±8 MiB forensic proof of a PyTorch caching-allocator staircase:** How skipping a large eager `torch.cat` paradoxically added `+5.1 GB` peak VRAM via ascending bucket sizes, verified across 25/25 multi-GPU arms -- plus the 150-byte persistent-buffer fix ([`T2`](serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff)).
- **Hard data on agentic GPU economics:** Full audit of **11.49B AI tokens** (`$0` extra token spend on flat-rate subscriptions -- **`$4,149` illustrative API list-price equivalent**, `7.2×` our `~$575` rented GPU bill), isolating the exact `25%–33%` harness/cache leaks (5-min cache expiries, 72K launch prefixes, 900K context bloat, 94% single-tool-call chatter).
- **Side-by-side postmortem of official `#1` (`DongyunZou`, `4.4164×`, `-1.91 GB`) & the AgentX reality check:** How `#1` broke past the `~3.8×` ceiling with end-to-end fused SM90 attention, sequence-parallel NVFP4 MoE + dynamic CUDA-IPC guest experts, 8-node DFlash verify trees, and `humanize` + `NVlabs/kda` (merging two PRs into upstream SGLang and winning maintainer review over raw-speed leader `#4` `pjmullin3`'s `4.5130×`) -- plus why out-of-distribution AgentX sweeps flipped the leaderboard.

---

## Results at a Glance

### Serving Track (8×H200 SXM, SGLang `v0.5.23` / `297e54fd`)

![maxgrev vs. SGLang](docs/assets/maxgrev-vs-sglang.png)

- **Final Standing:** **`3.2341×`** held-out 3-run median (**`-0.01 GB`** vs. stock; **`#27`** of Paradigm's top-30 held-out reruns on the [`serving`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving) branch; **`#26 of 356`** on the public leaderboard at **`3.2143×`**, official submission [`PR #26`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/26), `job 3f3c62f4938a4a54`; final Dec 7 SGLang-reviewed standings published the prize-winning top 10, led by **`#1` `DongyunZou`** at `4.4164×` median)
- **32-User Throughput:** **`38,302 tok/s per GPU`** (vs. stock `12,594 tok/s/GPU`), cutting first-turn p90 TTFT from `~185 s` to `59 s` while holding `p50` decode interactivity at `108.9 tok/s/user` (`3.9×` stock)
- **Public Per-Load Speedup Ratios (`1 / 4 / 16 / 32` users):** `3.4208×` / `3.2855×` / `3.1230×` / `3.0412×` (`+0.6 GB` public, `-0.01 GB` across official held-out reruns vs. `+2.0 GB` cap; Nov 19 fallback `gate` at `3.1034×`, `-3.3 GB`)
- **Patch Footprint:** [`409,432 bytes`](serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff) across 42 files under `python/sglang/` (168 B under the 400 KiB cap), plus a post-close zero-staircase memory fix ([`T2`](serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff))

### Kernel Track (1×H200 SXM, Closed Nov 5, 2026 — Official [`kernels`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels) Branch)

| Board | Final Rank | Rerun Median | Public Score | Submission File |
|---|---:|---:|---:|---|
| **Decode layer (sets overall rank)** | **79 / 1,301** | **2.3084×** | 2.3138× | [`kernels/muse_decode_layer/ag43.py`](kernels/muse_decode_layer/ag43.py) |
| BF16 projections | 97 / 1,747 | 1.5802× | 1.5995× | [`kernels/muse_bf16_proj/kl_bf16.py`](kernels/muse_bf16_proj/kl_bf16.py) |
| Expert block (MoE W4A16) | 114 / 1,427 | 2.4124× | 2.4254× | [`kernels/muse_moe_w4a16/moe26.py`](kernels/muse_moe_w4a16/moe26.py) |
| Prefill layer | 216 / 900 | 1.7948× | 1.8042× | [`kernels/muse_prefill_layer/ag_p2.py`](kernels/muse_prefill_layer/ag_p2.py) |
| Attention decode | 284 / 1,381 *(close)* | 2.5466× | 2.6201× | [`kernels/muse_attention_decode/a2.py`](kernels/muse_attention_decode/a2.py) |

---

## Start Here: The Two-Part Postmortem

1. **[Part 1 — Technical Postmortem: From 79th Place to 3.23× on an 816B MoE](docs/postmortem/part1-technical-postmortem.md)**  
   The full GPU & serving systems arc across both tracks: Hopper `sm_90a` kernels, NVSwitch communication & hot-expert replication (`REPRT`+`D3Y`, `M4` 4-band multicast reduce-scatter, `OPF`), lossless unread-work cuts (`FLT2`, `D2`, `NARB`), our ±8 MiB forensic proof of the `TAPS + D2` PyTorch caching-allocator staircase, and an **Epilogue comparing our `#27` held-out rerun (`3.2341×`, `-0.01 GB`) against official `#1` (`DongyunZou`, `4.4164×` median, `-1.91 GB`), fastest raw rerun `#4` (`pjmullin3`, `4.5130×`), and Paradigm's AgentX sweep**.
2. **[Part 2 — Agentic Setup, Token/GPU Economics & Hard Invariants](docs/postmortem/part2-agentic-setup-and-lessons.md)**  
   How we ran autonomous AI agents on live H200/H100 clusters (`11.49B` tokens analyzed at illustrative API list-price scale vs. `~$575` rented GPUs, while running on flat-rate subscriptions), why whole-gap blindness and explore/exploit coupling limited our ceiling, **seven non-bypassable engineering invariants** for GPU coding agents, and an **Epilogue comparing our rig against `#1` `DongyunZou`'s `humanize` + `NVlabs/kda` workflow, zero-recompile/logprob-cap gates, and upstreamable SGLang stack** (plus `#4` `pjmullin3`'s atomic cut algebra and 8×H200 pre-flight gate).
3. **[Curated Tools, Skills & Technical References](docs/resources/links.md)**  
   The six high-leverage tools/skills our agent genuinely missed (SGLang's 27 `.agents/skills`, `ncu`/`nsys`/`sm-profiler`, `sybil` hill-climbing skill, `caoshiyi/EAT`, `TileLang`, and `InferenceX`/AgentX), top-entry write-ups (`#1` `DongyunZou`, `#2` `ZhimaoL`, `#4` `pjmullin3`), and the core Hopper/SGLang stack we built on.

---

## Repository Map

| Path | What It Contains |
|---|---|
| [`docs/postmortem/`](docs/postmortem/) | Flagship Part 1 (Technical) & Part 2 (Agentic Ops & Hard Invariants) postmortems with `#27` / `#1` & AgentX epilogues |
| [`docs/assets/`](docs/assets/) | Publication-grade throughput, 9-day climb, PyTorch allocator staircase, and agentic-economics charts |
| [`docs/resources/links.md`](docs/resources/links.md) | Curated reference of high-leverage agent misses, top-entry write-ups, Hopper/PTX docs, and attributed OSS code |
| [`serving/patches/`](serving/patches/) | Final Serving Track unified diffs against SGLang `297e54fd`: `B8` (`3.2341×` median / `3.2143×` public), post-close `T2` memory fix, and `gate` (`3.1034×`, `-3.3 GB`) |
| [`serving/flags/`](serving/flags/) | Final SGLang launch flag configs (`B8` and `gate`) |
| [`serving/kernels/`](serving/kernels/) | Standalone Hopper CUDA kernels (`decode_moe`, `router`, `small_gemm`, `slice_gemm`, `verify_attn`) |
| [`serving/judge-notes-B8.md`](serving/judge-notes-B8.md) | Concise technical & compliance notes submitted alongside `B8` |
| [`serving/harness/`](serving/harness/) | Automated rule compliance gate (`rule_gate.py`), experiment ledger (`expdb.py` + `experiments.jsonl`), agreement & loadgen utilities |
| [`serving/tools/`](serving/tools/) | AST / C-token equivalence provers (`ast_equal.py`, `ctok_equal.py`), attribution checker (`check_credits.py`), anchor-based patch tools |
| [`serving/owncheck/`](serving/owncheck/) | Private 8-GPU shadow-judge runner, profiler, input-logprob memory probe, and paired A/B comparator (with [`serving/level2/`](serving/level2/) & core [`serving/lab/`](serving/lab/) helpers) |
| [`serving/bench/`](serving/bench/) & [`serving/sim/`](serving/sim/) | Calibrated score / whole-gap pricers (`gain_calc.py`, `gain_front.py`) and serving scheduler simulator |
| [`kernels/`](kernels/) | Final readable-source submissions for all five Kernel Track boards (organizer starter files omitted) |
| [`tools/`](tools/) | Judge API client (`okc_api.py`) and HTTPS-only multi-cloud GPU fleet adapters ([`tools/gpu/`](tools/gpu/)) |

---

## Quick Verification (No GPU Required)

Validate the final Serving Track diffs against the cached contest rules and run the offline unit test suites:

```bash
# 1. Verify B8, T2, and gate patches pass byte-cap, line-length, path, and readability gates
for p in serving/patches/*.diff; do
  python3 serving/harness/rule_gate.py --rules-file serving/harness/rules_cache.json "$p"
done

# 2. Run offline verification & tooling unit tests
python3 -m unittest discover -s serving/harness/tests
PYTHONPATH=serving python3 -m unittest discover -s serving/sim/tests
python3 -m unittest tools/test_okc_api_notes.py
python3 -m unittest discover -s tools/gpu/tests  # (~4 min; includes retry/backoff tests)
```

See [`serving/README.md`](serving/README.md) for instructions on applying `B8` / `T2` to a clean SGLang `297e54fd` (`v0.5.23`) checkout.

---

## What's Next & Contact

I'm turning the operational lessons and hard invariants from [Part 2](docs/postmortem/part2-agentic-setup-and-lessons.md) into a standalone workbench for running coding agents reliably and cost-safely on real GPU clusters.

- **Building with coding agents on multi-GPU infra, investing in AI-systems tooling, or working on hard inference/ML-systems problems?** Reach out at **max@feanorlabs.com** (or find my links on [`github.com/maxgrev`](https://github.com/maxgrev)).

---

## License & Attribution

Original code and documentation by Max Grev (`maxgrev`) are licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Portions of our kernel and serving submissions build on public Apache-2.0 and MIT open-source contributions from the OKC community and upstream SGLang, with full copyright notices preserved in place and summarized in [`NOTICE`](NOTICE):
- [`vjeux/okc-2026`](https://github.com/vjeux/okc-2026) (Apache-2.0)
- [`alygg77/okc-muse-spark-kernels`](https://github.com/alygg77/okc-muse-spark-kernels) (Apache-2.0)
- [`keell0renz/muse-open-kernel-challenge`](https://github.com/keell0renz/muse-open-kernel-challenge) (Apache-2.0)
- [`NathenFernandes/muse-bf16-proj`](https://github.com/NathenFernandes/muse-bf16-proj) (MIT)
- [`rohanarun/Auto-research-agent`](https://github.com/rohanarun/Auto-research-agent) (MIT)
- [`gauravjain14/muse-okc-submissions`](https://github.com/gauravjain14/muse-okc-submissions) (Apache-2.0)
- [`hariappi/okc-muse-spark-kernels`](https://github.com/hariappi/okc-muse-spark-kernels) (Apache-2.0)
- `ZhimaoL/sglang`, `chenwainuo/okc`, `Madhavan113/ParadigmKernelChallenge`, Matsvei (`matvey`), `zhebrak`, and [`sgl-project/sglang`](https://github.com/sgl-project/sglang) `v0.5.23` (Apache-2.0)
