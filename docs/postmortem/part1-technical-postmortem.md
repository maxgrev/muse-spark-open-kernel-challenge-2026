# From 79th Place to 3.23× on an 816B MoE: A 30-Day Technical Postmortem of the Muse Spark Open Kernel Challenge

**Author:** Max Grev (`maxgrev`)  
**Window:** October 22 – November 20, 2026 (2 weeks Kernel Track + 1 week prep + 10 days Serving Track)  
**Hardware:** NVIDIA H200 SXM (141 GB HBM3e, 4.8 TB/s, NVSwitch 8-GPU nodes) & H100 SXM  
**Target Model:** Meta's `Muse-Spark-Open-816B-A42B-NVFP4` (62 layers, 256 routed experts, top-8 routing, 46 sliding-window + 16 full-attention layers, DFlash2 speculative drafter)  
**Final Serving Track Score:** **3.2341×** held-out 3-run median (`-0.01 GB` vs. stock; **`#27`** of Paradigm's top-30 held-out reruns on the `serving` branch; **`#26 / 356`** on the public leaderboard at `3.2143×`, `job 3f3c62f4938a4a54`; official Dec 7 SGLang-reviewed **`#1` `DongyunZou`** at `4.4164×` median / `-1.91 GB`, fastest raw rerun `#4` `pjmullin3` at `4.5130×`)  
**Companion Piece:** [Part 2 — Running Autonomous AI Agents on Real GPUs: Setup, Operational Lessons & Hard Invariants](./part2-agentic-setup-and-lessons.md)

---

> **How to read this postmortem**
>
> This write-up is layered for three audiences at once:
> - **New to GPUs / never written a kernel?** Start with the 60-Second Primer below, and follow the **Plain-English Mental Model** callouts throughout. You don't need to know CUDA to follow why our engine tripled in speed — or why a single innocent PyTorch `torch.cat` nearly blew our memory budget on the final night.
> - **Novice kernel or LLM-inference dev?** Focus on the roofline discipline ("count the bytes before touching code"), why naive fusions lose, how paired timing with null controls separates 0.1% wins from 5% machine noise, and what actually moved the needle at 1 vs. 32 concurrent users.
> - **CUDA / serving systems pro?** All Hopper SM90 numbers, PTX/NVSwitch/NCCL figures, exact patch-byte trade-offs inside the 409,600-byte diff limit, and our ±8 MiB forensic proof of the `TAPS + D2` PyTorch caching-allocator staircase are preserved directly from our logs.

---

## Executive Summary: Two Tracks, One Arc

Over 30 days, **1,433 git commits**, **~700+ Kernel Track judge runs**, **525 Serving Track unified diffs**, and **329 benchmark scripts**, our team went through one of the steepest engineering learning curves possible:

1. **Act I — The Kernel Track (Oct 22 – Nov 5): Humbling School.** We spent the first week optimizing a sub-board that didn't determine overall rank, tuned kernels before checking how many bytes moved, trusted slow manual loops, got hit by two rule disqualifications, and watched public Apache-2.0 kernels jump our decode score from `1.44×` to `2.21×` overnight. By the close we stacked ~30 proven changes to finish **79th of 1,301** overall (`2.3084×` 5-run rerun median; `2.3138×` public).
2. **The Pivot (Nov 5 – Nov 11): Turning Scars into Infrastructure.** Instead of rushing into the \$100,000 Serving Track, we wrote a brutally honest Kernel Track retrospective and built a real systems workbench before Day 1: a two-tier private judge (`owncheck`), paired A/B testing with mandatory null controls, an automated compliance gate (`rule_gate.py`), a workload score pricer (`gain_calc.py`), and an experiment ledger (`expdb`).
3. **Act II — The Serving Track (Nov 12 – Nov 20): Building a 3.23× Serving Engine in 409,432 Bytes.** Starting from stock SGLang (`1.00×`), we climbed across nine daily scored runs to **`3.2143×`** public (**`3.2341×`** held-out rerun median) — serving **38,302 tok/s per GPU** at 32 users on an 816-billion-parameter model — with genuinely original Hopper CUDA kernels, runtime hot-expert replication across NVSwitch (`REPRT` + `D3Y`), 4-band multicast reduce-scatter (`M4`), sequence-split prefill with replicated `o_proj` (`OPF`), merged prefill+verify batches (`D2`), confidence-gated narrow verification (`NARB`), Triton prompt-lookup drafting (`PL4`/`PL5`), and a host of zero-byte scheduling wins.
4. **Act III — The Three Near-Fatal Traps.** Even with a disciplined rig, three systems traps almost sank us: a 1-character Hopper/Blackwell rules bug (`>= 9` vs `>= 10`), an eager-prefill memory explosion on input-logprob requests (`+3.2 GB` over the `+2.0 GB` limit on Nov 18), and — on the very last night — a `tier-off` 32-user KV thrash followed by an emergency rebuild (`B8`) whose **`TAPS + D2` PyTorch caching-allocator staircase** jumped from `-4.5 GB` in its 1-load check to **`+0.6 GB`** in the 4-load public run (though in Paradigm's official 3× held-out reruns, `B8` ultimately ran cleanly at **`-0.01 GB`** vs. stock).

```mermaid
flowchart LR
    K1["Oct 28: Own Kernels (1.44x)"] --> K2["Oct 30: Public Base (2.21x)"]
    K2 --> K3["Nov 5: Kernel Close (2.31x, #79)"]
    K3 --> P["Nov 5-11: Postmortem & Private Judge"]
    P --> S1["Nov 12: Serving Day 1 (1.28x)"]
    S1 --> S2["Nov 13: Ported Kernels + SeqSplit (2.30x)"]
    S2 --> S3["Nov 14-16: BX + REPRT + Flags (2.72x)"]
    S3 --> S4["Nov 17-18: VJA/VA2 + D2 + PL + FLT (3.05x, +3.2GB fault)"]
    S4 --> S5["Nov 19: FLT2 + OPF60 + DKS (3.10x, -3.3GB clean)"]
    S5 --> S6["Nov 20: B8 = M4 + D3Y + NARB + TAPS + R4 + PL5 (3.2143x, +0.6GB)"]
```

---

## The 60-Second Primer (If You've Never Touched a GPU Kernel)

> [!NOTE]
> **Skip this section if you already live in PTX and SGLang.** If you're a regular software engineer wondering what we spent 30 days doing, here is the entire mental model in six concepts:

1. **What is a GPU kernel?** A GPU like NVIDIA's H200 has **132 independent mini-processors ("SMs")** and thousands of parallel threads. A **kernel** is a single function you launch onto those 132 cores at once (e.g., "multiply this matrix" or "compute attention"). Every time the CPU tells the GPU to launch a kernel, there's a tiny ~4.5 µs fixed startup cost — trivial for huge jobs, deadly when you launch 500 tiny kernels per token.
2. **Memory Bandwidth vs. Compute ("The Roofline").** An H200 can do ~950 trillion math operations per second, *but* it can only read **~4.6 terabytes per second** from its main memory (HBM). That means every byte you read from memory has to do ~200 math operations before the GPU's math units are actually busy. When serving a single user, the GPU reads gigabytes of model weights just to process *one token* — so the math units sit 99% idle waiting for memory. **Speed = moving fewer bytes, or keeping bytes in fast on-chip registers/SRAM.**
3. **Prefill vs. Decode (The Two Phases of an LLM).**
   - **Prefill** is reading the user's prompt (here, ~74,000 tokens of a coding repo!). It processes thousands of tokens in parallel (16,384 tokens per "chunk") — heavy on math and multi-GPU communication.
   - **Decode** is writing the answer one token at a time (~220 tokens per reply) — overwhelmingly limited by memory bandwidth and kernel launch latency.
4. **Mixture of Experts (MoE) & 8-GPU Parallelism.** Muse Spark has 816 billion parameters, which won't fit on one 141 GB GPU. It splits across **8 GPUs** connected by an ultra-fast NVSwitch fabric. Each layer has 256 small "expert" sub-networks (32 per GPU), and a **router** sends each token to only 8 of them. That keeps compute small (42B active parameters), but forces all 8 GPUs to constantly exchange activations ("all-reduce", "all-gather", "reduce-scatter").
5. **Speculative Decoding (`DFlash2`).** Instead of running the giant 816B model once per output token, a tiny fast "drafter" guesses **8 tokens ahead**, and the giant model **verifies all 8 in one parallel step** (usually accepting ~4.2 tokens per step). That turns decode into mini-batches of `8 × num_users` tokens (`8, 32, 128, 256`).
6. **KV Cache, Radix Cache & CUDA Graphs.** To avoid re-reading a 74,000-token conversation on every turn, the server caches past attention Keys and Values (**KV cache**) in GPU memory — and overflows older prefixes to **host CPU RAM** (**HiCache / hierarchical cache**). And to eliminate Python/CPU overhead, SGLang records fixed sequences of GPU kernel launches into **CUDA Graphs** at startup and replays them in one shot.

---

## Act I: The Kernel Track (October 22 – November 5)

### The Task & Final Scorecard
The Kernel Track timed **one single decoder layer** of Muse Spark on **one H200 GPU** (no multi-GPU communication), scored as the geometric mean speedup over stock SGLang across six loads: single-token decode (`d1, d16, d32`) and 8-token speculative verify (`v1, v16, v32`), weighted as 46 sliding-window layers + 16 full-attention layers at ~80K context.

| Board | Final Rank | Rerun Median | Public Score | 1st Place | 10th Place | 50th Place |
|---|---:|---:|---:|---:|---:|---:|
| **Decode layer (sets overall rank)** | **79 / 1,301** | **2.3084×** | 2.3138× | 2.6144× | 2.4986× | 2.3964× |
| BF16 projections | 97 / 1,747 | 1.5802× | 1.5995× | 1.7277× | 1.6702× | 1.6046× |
| Expert block (MoE) | 114 / 1,427 | 2.4124× | 2.4254× | 2.8438× | 2.6794× | 2.5269× |
| Prefill layer | 216 / 900 | 1.7948× | 1.8042× | 2.1471× | 2.0378× | 1.9505× |
| Attention | 284 / 1,381 *(close)* | 2.5466× | 2.6201× | 3.3389× | 3.0077× | 2.8093× |

And look at the brutal truth of our decode score progression:

| Date (UTC) | Score | Rank | What Happened |
|---|---:|---:|---|
| Oct 28 | `1.4424×` | 514 / 877 | Our own hand-built kernels assembled from sub-boards |
| Oct 30 | `2.2089×` | 99 | Credited copy of public Apache-2.0 kernels (`Vjeux` / `alygg77`) |
| Nov 1–2 | `2.2812×` | 69 | Stacked changes on the public base (`ag10`–`ag28`) |
| Nov 3, 23:45 | `2.2460×` | **229** | **Organizers removed `ag10`–`ag28` for zlib+base64 compressed CUDA source** |
| Nov 4, 04:25 | `2.2882×` | 117 | Rebuilt as plain readable source |
| Nov 5, 07:38 | `2.3138×` *(2.3084× median)* | **79** *(final)* | Last-night sprint: 30+ stacked lab-proven micro-wins (`ag43.py`, 5/5 rerun pass) |

### What Went Wrong in the Kernel Track (The Five Hard Lessons)

1. **We spent a full week on a board that didn't count.** The overall leaderboard had a **0.9966 rank correlation** with the decode-layer board alone. Adding a fourth sub-board moved us from 530th to 533rd. We spent Oct 22–26 almost exclusively on BF16 projections and didn't even enter the decode board until Oct 28 — five days after top competitors started there.
2. **We tuned kernels before counting what bytes had to move.** On Oct 27 our own notes declared `1.3–1.5×` the "decode ceiling" — while the leaderboard leader was already at `2.40×`! Why? At small batch sizes (`T ≤ 8`), an expert's weights are **28.3 MB** (`6.1 µs` at `4.65 TB/s`) while the tokens are only a few kilobytes. The public kernels held the **tokens stationary in registers** and streamed weights once, launching routing + both expert GEMMs + activation + norm + reduction as **one fused kernel** (`22.6 µs` at `d1` sliding). We had five separate kernels that re-read tokens at every step (`58.3 µs`!). Swapping just their expert kernel jumped our layer from `1.457×` to `1.89×`.
3. **Our own test loop was slow, manual, and initially unfaithful.** Our earliest RunPod benchmarks flushed L2 cache in *read-write* mode while the judge flushed *read-only*, invalidating entire batches of early tuning data (`cache-policy-findings.md`). Later, we treated the official judge (20 checks/day, 10–25 min queues) as our primary lab while the board climbed **~1% every single day** (a frozen `2.25×` row fell from 71st to 140th in 29 hours).
4. **Two rules violations cost us far more than any slow kernel.**
   - *Lower precision in prefill (Nov 2):* Keeping E4M3 copies of weights and activations took our prefill score to `2.0215×` (**3rd of 592**), but violated `TASK.md`'s lossless-weight / BF16-activation rules. We had asked the user for a "waiver" without realizing a participant cannot waive contest rules; all three runs were disqualified.
   - *Compressed source (Nov 3):* Packing CUDA source with `zlib + base64` to fit the 1 MB file cap caused an abrupt Nov 3 purge of `ag10`–`ag28`, dropping us from 69th to 229th until we rebuilt as clean source.
5. **Passing unit tests is weak proof — and single judge runs are noisy.** The same attention file scored `2.59×` on one judge machine and `2.72×` on another (**5% node spread**), while individual micro-wins were `0.05%–0.25%`. Meanwhile, a subtle barrier race in an 8-token kernel produced wrong values in 6 of 8 replays yet passed all 13 judge correctness tests and sat on our board row for over a day before an assembly/SASS race scan caught it!

### What Actually Worked on Hopper SM90 (And What Died)

**What worked:**
- **In-process paired labs with a *placebo* and a *twin*:** Every judge check built `[base, variant_1, ..., placebo (base again), twin (base compiled as a separate module with -fno-gnu-unique)]` inside one process, alternating order across multiple random seeds and multiple CUDA graph instances. A change only counted if it beat *both* controls across seeds.
- **Killing fixed launch & barrier costs at small `T`:** At `d1` sliding (`64.4 µs` total vs `42.0 µs` weight-read floor), a third of runtime was non-byte overhead (`~1.3 µs` per kernel boundary). Adding Hopper **Programmatic Dependent Launch (`PDL`, `griddepcontrol`)** so the next kernel starts loading weights before the previous one retires won `0.2–1.6 µs` in seven distinct places.
- **Exact token widths & register discipline:** Above 16 tokens, **4 warpgroups at 96 registers** (`498` clocks/stage) crushed 2 warpgroups at 232 registers (`717–835` clocks/stage). At small `T`, exact `8..64` token widths beat padding to 16+.
- **Last-night stacked micro-wins:** Routing plan on a side stream (`1.7–2.8 µs`), dynamic work-stealing tiles in full-layer attention (`POOL`, `1.0–2.3 µs`), lossless 12-bit BF16 unpooler weight compression at 128 tokens (`1.7–1.8 µs`), and a release-warp finisher (`1.3–1.4 µs`).
- **Hidden CUDA tax found and removed:** A 1-block cluster launch attribute slowed BF16 kernels by **8%–35%**; dropping it was free speed.

**The Graveyard of Seductive Dead Ends (all measured slower on H200):**
- **Deeper async load rings:** `-2.4%` to `-16.9%` at every depth (model was overfit to one cell).
- **Bitmap / entropy-coded weights:** 29% fewer bytes, **10×–40× slower** (bitstream decode overwhelmed HBM savings).
- **L2 weight prefetching:** `-0.6` to `-3 µs` slower (bursts contended with the running kernel; dribbles bought nothing).
- **Bolting fusion onto separate-kernel designs:** Folding routing into the 1-token expert kernel lost `2.7–6.5 µs`; folding attention finish into `o_proj` lost `0.7–1.8 µs`. *Lesson: fusion wins when the kernel is architected around it from scratch, not bolted onto a critical path.*
- **Misleading "oracles":** Skipping work in an oracle promised `2.7 µs` from splitting the `qkv` gate; every real implementation lost `1.3–5.6 µs` because the oracle never waited on its input dependency.

---

## The Pivot (November 5 – November 11): Rebuilding Before Day 1

Finishing 79th in the Kernel Track stung — and that sting was the best thing that happened to us. Before the Serving Track opened on Nov 12, we translated every Kernel Track lesson into hard engineering infrastructure (`serving-setup-plan.md`):

- **How the Serving Track changed the game:** Instead of 1 layer on 1 GPU, we had to patch **stock SGLang (`commit 297e54fd`)** serving the full **62-layer, 816B-A42B NVFP4 model + DFlash2 drafter across 8×H200 GPUs** on hidden, 13-turn agentic coding conversations (~74,160 first-turn tokens, ~753 new tokens/turn, 220 output tokens/reply).
- **The scoring function:** At concurrency **1, 4, 16, and 32 users**, the judge measures throughput (`tok/s/GPU`) at stock's per-user interactivity (`tok/s/user`), taking the **geometric mean** of the four ratios (stock = `1.00×`).
- **The five brutal constraints:**
  1. **Unified diff under `python/sglang/` ≤ 409,600 bytes (400 KB)**, no added line > 400 chars, no `model_loader/` edits, no rebuilding `sgl-kernel`, readable Apache-2.0 source (PR-grade code reviewed by SGLang maintainers).
  2. **Lossless precision:** NVFP4 weights, BF16 activations, FP8 KV cache, FP32 accumulation in attention/reductions, exact greedy agreement & KL/NLL bounds across first and later turns (`176` correctness references + `later_turns` check).
  3. **Memory ceiling:** Peak GPU memory ≤ **`stock + 2.0 GB`** per GPU.
  4. **TTFT cliff:** First-turn and later-turn time-to-first-token p90 ≤ **`2.0× stock`** (breach a load and it is excluded from the frontier!).
  5. **Scarce judge quota:** Only **1 scored run and 3 single-load checks per UTC day** (9 scored runs total across the whole track!).

---

## Act II: The Serving Track (November 12 – November 20)

### The 9-Day Climb: From `1.00×` to `3.2143×` [M]

![Nine-Day Serving Climb & Memory Headroom](../assets/serving-9day-climb.png)

| Day (UTC) | Score | `1 / 4 / 16 / 32u` tok/s per GPU | Mem vs Stock | Key Additions & Notes |
|---|---:|---|---:|---|
| Stock SGLang | `1.0000×` | ~3,700 / 7,100 / 10,800 / 12,600 *(node-dependent)* | `0.0 GB` | Marlin NVFP4 MoE, FA3, DFlash2 (width 8), HiCache on |
| **Nov 12** | `1.2826×` | 7,124 / 11,899 / 16,662 / 16,636 | `0.0 GB` | `patch_A_sr2m`: first grouped NVFP4 prefill expert kernel replacing Marlin |
| **Nov 13** | `2.3025×` | 10,819 / 18,439 / 25,537 / 28,741 | `0.0 GB` | `D5GSznR2T1`: Kernel-Track decode MoE (`b4`+`main`), small GEMM, router, sequence-split prefill (`T1`) |
| **Nov 14** | `2.5937×` | 11,800 / 20,264 / 27,828 / 31,948 | `0.0 GB` | `S2BXr`: BF16 dense-layer MoE (`BX`), verify attention (`VA2`), scheduling & KV-ratio flags |
| **Nov 15** | `2.6122×` | — | `0.0 GB` | Checked prefill-decode interval & SWA ratio flags (`swa025`, `pdi16m24`) |
| **Nov 16** | `2.7242×` | 11,495 / 20,413 / 28,600 / 34,166 | `-0.7 GB` | **`REPRT`** runtime hot-expert replication across GPUs + `TPC` |
| **Nov 17** | `2.8482×` | 10,923 / 21,294 / 31,098 / 35,253 | `+0.8 GB` | `J3iWc`: **`VJA`** prefill attention + **`D2`** merged prefill/verify + **`PL`** prompt lookup + prefill delayer (1u regressed -5% from host gather) |
| **Nov 18** | `3.0496×` | 12,406 / 22,940 / 32,291 / 37,043 | **`+3.2 GB`** *(BREACH)* | `N3r`: **Crossed 3.0×!** Rules-clean fix (`RFIX`), delayer empty-queue fix, **`FLT`/`FLA`** last-layer tail cut — *but `FLT` eager refusal broke `+2.0 GB` memory limit!* |
| **Nov 19** | `3.1034×` | 12,358 / 22,351 / 33,552 / 37,180 | **`-3.3 GB`** *(CLEAN)* | **`gate` (`N3uFAT2cD60`)**: **`FLT2`** fixed-shape slabs + **`OPF`** whole `o_proj` on 60 layers + **`DKS`** draft KV on SWA + **`XS2`**. Cleanest compliant fallback! |
| **Nov 20** | **`3.2143×`** | **12,673 / 23,315 / 33,830 / 38,302** | **`+0.6 GB`** *(PASS)* | **`B8`** (`409,432 B`, 168 B under cap): adds **`M4`** 4-band multicast RS + **`D3Y`** decode on REPRT copies + **`NARB`** narrow verify + **`TAPS`/`TAPC`/`MEMT`** + **`PL4`/`PL5`** + **`PD0`/`TPS`** + **`R4`** router shapes + `--disable-cuda-graph-padding` |

*(Per-load frontier ratios on Nov 20 `B8` vs Nov 19 `gate`: 1u **`3.4208`** vs `3.2422`, 4u **`3.2855`** vs `3.2165`, 16u **`3.1230`** vs `3.0335`, 32u **`3.0412`** vs `2.9321`; cache hit `0.92` everywhere; prefill KL `0.050`, decode KL `0.014`, later-turn agreement `0.96 / 0.97 / 1.0`.)*

### Architecture of the Final `B8` Stack (42 Files, 409,432 Bytes)

```mermaid
flowchart TD
    REQ["Incoming Multi-Turn Coding Requests (74K prompt + 12 later turns)"] --> SCHED["Scheduler + PrefillDelayer (PD0) + HiCache (layer_first, pinned indices, gather/MIN/bcast)"]
    SCHED -->|"First-turn 16K chunk"| PRE["Prefill CUDA Graph (74 buckets, 4..16384)"]
    SCHED -->|"Final chunk + running decode"| D2["D2 Merged Forward (Prefill + Verify in 1 Graph)"]
    SCHED -->|"Decode/Verify (bs 1..32 exact, nopad)"| VER["Target Verify CUDA Graph (8 rows/req, NARB narrow cut)"]

    PRE --> SS["Seq-Split (T1) + Head Norms on Own Rows (HN) + Whole o_proj (OPF, 60 layers) + CE pull3"]
    SS --> ATTN_P["VJA Full-Layer Prefill Attn (SM90 E4M3/FP32)"]
    ATTN_P --> MOE_P["Grouped NVFP4 MoE + BX BF16 MoE + REPRT Runtime Copies + RTG Route Gather"]
    MOE_P --> M4["M4: 4-Band Multimem FP32 Reduce-Scatter Overlapped w/ Unpooler"]
    M4 --> TAIL["FLT / FLA / FLT2 Last-Layer Tail Cut + TAPS / TAPC Own-Row Buffers"]

    VER --> ATTN_V["VA2 8-Row Verify Attn (SM90 E4M3/FP32)"]
    ATTN_V --> RTR["RR-M / R4 Multi-Tile Router (32/64/96-tok tiles, bit-identical)"]
    RTR --> MOE_V["Decode NVFP4 MoE + D3Y Decode on REPRT Copies (skips > NARB cut)"]
    MOE_V --> ACC["Greedy Accept (TPS no-bcast) + DFlash2 Drafter (DKS on SWA KV) + PL4/PL5 Triton Lookup"]
```

### What Actually Worked in the Serving Track (By Stack Layer)

#### 1. Custom Hopper CUDA Kernels (`~+1.3×` foundational lift)
- **Grouped NVFP4 MoE (`muse_spark_grouped_moe.cu`) + BF16 MoE (`BX`) + Decode MoE (`muse_spark_decode_moe.cu`):** Replaced Marlin's slow dequant/GEMM path across prefill (`16,384` tokens), later turns (`~753` tokens, `LT753` whole-K WGMMA), and decode/verify (`1..256` tokens, ported from our Kernel Track `b4` + `main` kernels, adapted from `rohanarun/Auto-research-agent` MIT kernels).
- **Custom SM90 Attention (`VJA` prefill + `VA2` 8-row verify):** Kept FA3's exact numerical formulation (`ex2.approx`, round-to-nearest E4M3 `P`, FP32 softmax & split partials), specialized to Muse Spark's exact `head_dim=64`, `16 Q / 2 KV` heads, page size 1.
- **Bit-identical Multi-Tile Router (`RR-M` / `R4`, `muse_spark_router.cu`) & Small GEMM:** Grouping decode/verify tokens into 32-, 64-, or 96-token tiles (`rr_launch`) while keeping cluster size fixed reused weight loads across 2–3 halves with **0 differing bits across all 248 row counts (9–256)** (`+0.27%` combined across two bands!).

#### 2. Multi-GPU Communication & Load Balancing (Where the Real 8-GPU Bottleneck Lives)
> [!TIP]
> **Plain-English Mental Model:** Once our single-GPU kernels got fast, our 8 GPUs started spending **22% of prefill** and **31% of 1-user decode** just waiting on each other over NVSwitch! The biggest Serving Track breakthroughs weren't math kernels — they were **communication and load-imbalance eliminators**.

- **Sequence-Split Prefill (`T1`), Copy-Engine Collectives (`CE pull3`), `RTG`, & Whole `o_proj` (`OPF`):** From `2,304` rows up, each GPU holds only `1/8` of the rows between collectives (cutting norm/residual traffic 8×), gathers compact int32 routes instead of FP32 router logits (`RTG`), and stores a full copy of `o_proj` on layers 0–59 (`7.5 GiB/GPU`, paid for by shrinking the oversized KV pool via `--swa-full-tokens-ratio 0.12 --mem-fraction-static 0.832`!) to eliminate 60 cross-GPU collectives per prefill chunk (`OPF`: `-6.2 ms/chunk`, `+0.79%`).
- **Runtime Hot-Expert Replication (`REPRT` + `D3Y`):** In an 8-GPU MoE, some experts are way hotter than others, so 7 GPUs sit idle waiting for the 1 GPU hosting a hot expert. `REPRT` reserves a `3.4 GB` copy pool per GPU *before* KV sizing (zero net device memory!), counts real routing frequencies during serving, and dynamically replicates hot experts across GPUs in up to 3 brief rounds. **`D3Y`** then extended decode/verify calls (`≤ 256` rows) to also dispatch onto those replicated copies (`+0.65%` on 8 ranks).
- **`M4` — 4-Band Multicast Reduce-Scatter Overlapped with Unpooler (`muse_spark_seq_split.py`):** On 16,384-row chunks, experts write their partials straight into a `128 MiB` symmetric multicast buffer (`_SymmetricMemory.empty_strided_p2p`). A high-priority side stream pulls each GPU's 2,048 rows in 4 bands of 512 using Hopper's hardware **`multimem.ld_reduce .acc::f32`** (FP32 sum, single BF16 rounding!) while the main stream runs the unpooler GEMM and FFN boundary on the previous band. Saved **144–146 µs/layer** on 8 real GPUs (`~+0.6%` to `+1.1%`).

#### 3. Skipping Provably Unread Work (Lossless Shortcuts)
- **Last-Layer Tail Cut (`FLT` / `FLA` / `FLT2`):** On a 16,384-token prefill chunk, only each request's *last* token produces an output logit (for normal prompts without input log-probs). Layer 61 still writes K and V for every row, then runs attention (`FLA`), `o_proj`, MoE, and final norm (`FLT`) on only the logit rows! Batches that *do* request input log-probs replay the exact same cut CUDA graph and run layer 61's tail in fixed-shape 32-row padded slabs into one persistent buffer (`FLT2`).
- **Merged Prefill + Verify (`D2`):** When a short later-turn prefill (~753 tokens) finishes its prompt while other requests are decoding, `D2` appends the running decode batch's verify rows (`8 × nr`) into the **same forward pass** — amortizing weight reads across both phases (`215 / 320` prefills merged at 16 users!).
- **Narrow Verify Cut (`NARB`):** DFlash always drafts 8 tokens, even when the drafter's own running confidence collapses after token 4. `NARB` keeps `max(5, 1 + n)` rows per request (where `n` counts leading drafts with running probability ≥ `0.20`), skipping expert work on the low-confidence tail and capping acceptance at the cut. Zero precision change; never keys on load.

#### 4. Speculative Decoding, KV Packing & Host-Side Hygiene
- **Draft KV on Target SWA Slots (`DKS`):** Co-located DFlash's 5-layer KV cache onto the target model's sliding-window slot mapping, saving memory and simplifying index translation.
- **Triton Prompt Lookup (`PL` / `PL4` / `PL5`):** Agentic coding conversations repeat identifiers, file paths, and code blocks constantly. Our fused Triton lookup scans each request's own prompt history (tiers `n=32, 16, 8`), scores candidate continuations against DFlash's own probability lattice (`PL4`), and boosts consensus continuations (`PL5`) — lifting accepted tokens per step at virtually zero latency (`~5 µs`).
- **Free Launch-Flag Leverage:** `--swa-full-tokens-ratio 0.12` (stock was `0.80` — massively over-allocating sliding-window KV for a 2,048-token window!), `--hicache-mem-layout layer_first`, `--prefill-decode-interval 16 --prefill-decode-interval-min-bs 24`, `--enable-prefill-delayer` (with `PD0` replacing rank all-gather by a single broadcast), `--disable-cuda-graph-padding` (exact decode graphs 1–32), and `--sleep-on-idle`.
- **Host-Side Cuts:** Blocking result events, fast-path int-list validation, `TPS` removing a redundant greedy-accept broadcast, and pinned host indices + gather/MIN/broadcast in `UnifiedRadixCache` (`hc.md`: saved `1.66 ms` per scheduler pass and `7–10 ms/chunk`).

---

### What Did NOT Work in the Serving Track (Equally Valuable Lessons!)

| Idea | Where Tested | Measured Result | Why It Died |
|---|---|---|---|
| **Row Bands (`RB` / `RBO`) via copy engine** | 2×H200 → **8×H200 (`s22-1`)** | **+185..243 µs/layer on 2 GPUs**, then **-134 / -244 µs/layer SLOWER on 8 GPUs!** | 8 ranks pulling 28 tiny blocks from 7 peers ran at **171 GB/s** vs NCCL's **308 GB/s**. *Never price 8-GPU communication on 2 GPUs!* |
| **Fixed draft width 16 (`--speculative-num-draft-tokens 16`)** | Judge `nov19/c2` (16u) | Accepted `4.2 → 5.0` (+19%), but **-4.1% score!** | Verify step cost rose `+17/+30/+36/+52%` across loads; break-even needed `5.0–6.5` accepted tokens. |
| **20K / 24K / 32K prefill chunks (`C24` / `CH32`)** | 8×H100 (`s26-3`) + 8×H200 | No net gain under load; **16u later-turn TTFT cliff** (`7.3–7.8%` over `0.686 s`, cliff at `10%`); 32K needed `+4.1 GB` we didn't have | One 24K chunk stalls waiting later turns long enough to blow the `2.0× stock` TTFT p90 rule at 16 users. |
| **Turning off host KV cache tier (`tier-off` / `nohic`)** | Cut model + **Judge `nov20/c2` (32u)** | Clean at 16u (`-4.7 GB`, `2.736×`), **catastrophic thrash at 32u** (`0.12` cache hit, `5,007 tok/s/GPU`, later-turn p90 **`8.47× stock`**!) | 3.015M GPU KV pool vs 2.75M active at 32u: one evicted 74K prefix re-prefills and cascades evictions. Cut model (22 layers) had 3× larger KV pool so it couldn't see it! |
| **Running decode alongside a prefill chunk on one GPU** | 1×H200 / 2×H200 | `0.99×` plain streams, `0.51×` capped grid, `0.45×` green contexts | Our decode MoE kernel is a cooperative grid that wants all 132 SMs; sharing SMs crippled both. |
| **`OWN` (own-rank scheduling pause)** | 8×H100 (`s26-3`, `s28-1`) | **-0.4% to -1.9% slower** at 32u in 5 of 5 pairings | First-turn p90 rose `21.6 → 24.0 s`; ripped out cleanly. |
| **8-stage layer pipeline (`pipesim`) & Weight Circulation (`WAVE`)** | Simulator + kill test | `-13%` to `-50%`; `WAVE` failed memory bound | Pipeline bubbles and weight-buffer memory couldn't clear the rules. |
| **Late-night kernel bets (`VJA` FMA-pipe exp, `TPI2`/`PVSPLIT` verify flags, `Db08` dual accumulators)** | 1×H200 (`$0.16–$0.25` each!) | Every single one **slower or noise** (`-0.01` to `-0.16 ms/step`) | `VJA` wasn't purely SFU-bound; verify attention was already at its tuning optimum; `Db08` gave nothing at 1–4u. |
| **FP8 Linear-Mantissa Exp (`EXPQ`) & Row-Sum Kernel (`FXR`)** | 1×H200 + Organizer Slack | `EXPQ` (`+1.2%` prefill) failed worst-case error (`7.5%` vs FA3's `5.9%`); **organizers reversed the entire FP8-exp allowance at 00:40 UTC Nov 20** | Saved by our own error gate and immediate reversal compliance; our shipped kernels stayed 100% FA3-formulation. |

---

## Act III: The Three Near-Fatal Traps (And the Forensic Proof of `+0.6 GB`)

### Trap 1: The 1-Character Rules Audit Catch (Nov 17)
On Nov 17, organizers clarified that *"what stock SGLang does"* means **on the judge's H200 configuration**, not anywhere in SGLang's codebase. Our hostile rules audit (`rules-audit.md`) caught that since Nov 13 we had changed a `>= 10` (Blackwell SM100) gate to `>= 9` (Hopper SM90) in `muse_spark_all_gather_norm_residual.py` — enabling stock's Blackwell-only cluster norm on H200. It was fixed in `patch_N3r.diff` before Nov 18; without that audit, our best runs could have been disqualified in post-close code review.

### Trap 2: The Nov 18 `+3.2 GB` Memory Breach (`FLT` Eager Refusal)
Our Nov 18 scored run crossed **`3.0496×`**, yet printed **`gpu_memory.over_stock_gb: +3.2`** (limit `+2.0 GB`) — even though the **exact same patch** had read **`+0.5 GB`** on a 16-user check hours earlier!
- **Root cause:** `FLT` captured prefill CUDA graphs with layer 61 cut. When the judge's correctness suite sent **input-logprob requests**, `prefill_graph_can_replay` refused the graph and ran an **eager 62-layer prefill** (`4–5 GB` of activations cached per batch shape in PyTorch's allocator). Checks only ran `32` references; the scored run ran **`176` references** (5.5× more distinct shapes!).
- **The clean fix (`FLT2`):** Replay the *cut* graph even for input-logprob batches, and run layer 61's tail in fixed 32-row padded slabs into one persistent `256 MiB` buffer. Result on Nov 19 (`gate`, `3.1034×`): memory plunged from `+3.2 GB` to **`-3.3 GB`** across all 4 loads and 176 references!

### Trap 3: The Nov 20 Final-Night Thriller — Proving the `+5.1 GB` `B8` Allocator Staircase

On the final night (Nov 20, `02:37 UTC`), after `nov20/c2` revealed that `tier-off` thrashed at 32 users (`0.12` cache hit), we hastily assembled **`B8`** (restoring our two `HiCache` hunks, dropping `P28`/`P07` for bytes, keeping `M4` + `D3Y` + `R4` + `PL5` + `TAPS`/`TAPC`/`MEMT`). With one check left, `nov20/c3` ran `B8` at 32 users: **clean (`38,135 tok/s/GPU`, memory `-4.5 GB`)**. We sent the final scored run: **`3.2143×`** — and then **`gpu_memory.over_stock_gb` came back `+0.6 GB` (`+5.1 GB` higher than its own 32-user check!)**, leaving `1.4 GB` of margin for post-close reruns.

**Where did `+5.1 GB` come from?** Startup logs of `nov20/c3` and `nov20/scored` were byte-identical (`available_gpu_mem = 23.11 GB`). `lane MEMR` pointed at `TAPS`'s `torch.cat` as the top suspect but couldn't prove it. By correlating `power.csv` second-by-second against `server.log` across all **25 16K-chunk arms** of `results/nebius/s25-1..s30-1`, an external review proved the exact mechanism to **±8 MiB**:

> [!WARNING]
> **Plain-English Mental Model (The PyTorch Allocator Staircase):** Imagine packing suitcases into storage lockers where you can never combine two small lockers into one big locker. `gate` (without `TAPS`) immediately requested one giant **1,280 MiB** locker on Chunk 1 (`16,384` tokens), and every smaller suitcase fit inside it forever. `B8` (with `TAPS`) cleverly skipped the giant locker on Chunk 1 -- so instead, whenever a merged `D2` final chunk or input-logprob correctness batch arrived with a *new record-high* bucket size `B` (say `6,144 → 8,192 → 10,240 → 12,800 → 14,848 → 16,384`), PyTorch couldn't fit `B × 80 KiB` into the smaller free lockers and rented a **brand-new CUDA locker every time**, stranding all of them simultaneously!

![The +5.1 GB PyTorch Allocator Staircase](../assets/allocator-staircase.png)

- **The code site:** [`MuseSparkTextForCausalLM._taps_out`](../../serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff#L7869-L7878) returns `[b]` (1 tensor → 0 bytes) on normal `16,384` chunks, but on `D2` batches and input-logprob batches splits `b` into 5 views → `pack_aux_hidden_states` runs `torch.cat` allocating **`B × 80 KiB`** (`[B, 40960]` BF16) for whichever of SGLang's 74 prefill buckets `B` that batch padded to.
- **Exact empirical validation across 25/25 Nebius arms (`s25-1..s30-1`) [M]:** The zero-parameter sum $\sum_{\text{record-high } B_k \text{ between flushes}} B_k \times 80\text{ KiB}$ matched every single measured `nvidia-smi` peak rise (`1,348` to `3,398 MiB`) with a **`+8 MiB` median residual**! On the *exact same patch and trace* (`s30-1/s26_b` vs `s26_b2`), random arrival order alone swung peak memory from `+1,404 MiB` (`[3328, 13824]`) to `+3,118 MiB` (`[896, 10240, 13824, 14848]`).
- **Why `c3` missed it and `scored` hit `+0.6 GB`:** `c3` ran 1 rep at 32u (where our own logs show prompts cluster tightly around `74,160 mod 16,384 = 8,624`, peaking far lower than 16u in 9 of 15 arms!) and only 32 correctness refs. `scored` ran **10 load windows + 176 correctness refs**, giving ~8× more chances to draw a 5–7 step staircase (~`5.3–5.7 GB` above `B8`'s `-4.7..-5.1 GB` zero-staircase floor → **`+0.6 GB`**).
- **Rerun risk & the 2-line fix built after close (`T2`):** Monte Carlo simulation over the 74-bucket staircase puts the median right at `+0.6 GB` and estimates a **~7%–16%** chance per rerun of crossing `+2.0 GB` under uniform remainder order (higher if held-out prompts skew ascending). Notice how trivial the zero-speed-loss fix was — built immediately after close as [`patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff`](../../serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff) (unsubmitted, quota exhausted): allocate **one persistent `[16384, 40960]` `_taps_copy` buffer**, copy `b` into `_taps_copy[:t]`, and return `[lm._taps_copy[:t]]` (1-element list → zero `torch.cat`, zero staircase, 100% of `TAPS + TAPC`'s `+0.85%` speed kept!).

---

## Key Technical Takeaways (By Experience Level)

### If You've Never Written a GPU Kernel
1. **Modern AI performance is mostly plumbing, not math.** On an H200, moving bytes between memory and cores — or between GPUs — dominates almost everything. Doing less work (skipping unread tail rows in `FLT`, reusing prompt text via `PL4`, merging tiny batches via `D2`) often beats heroic low-level arithmetic optimizations.
2. **Memory leaks aren't always leaks.** Our `+5.1 GB` mystery had *zero* leaked tensors. PyTorch's caching allocator holds freed blocks by size for speed; varying tensor sizes in ascending order can silently strand gigabytes of "free" memory.
3. **Configuration flags are free code.** Tuning `--swa-full-tokens-ratio` from `0.80` to `0.12` freed gigabytes of HBM for `OPF` and KV cache with zero lines of C++. Always exhaust flags before writing CUDA.

### If You're a Novice Kernel / LLM-Inference Developer
1. **Write the byte-movement roofline before writing line 1 of CUDA.** Ask: *which operand is tiny and which is huge?* Hold the tiny one stationary in registers; stream the huge one once.
2. **Never trust a single benchmark run.** Between-machine noise on identical H200s is `3%–5%`. Always run **paired A/B timing in one process/node** with alternating order (`A, B, B, A`) and an explicit **null control** (`A vs A`). If `A vs A` drifts, throw away the whole run.
3. **Never benchmark a trick with a fake oracle or a 2-GPU proxy for 8-GPU comms.** Oracles omit real data dependencies (`qkv` gate split), and 2-GPU NVLink benchmarks hide 7-peer NVSwitch contention (`RB` went from `+200 µs` on 2 GPUs to `-134 µs` on 8 GPUs).
4. **Every lazy/variable-shape eager allocation outside a CUDA graph is a ticking memory bomb.** Pre-allocate fixed max-shape buffers once (before KV sizing, or as persistent slabs like `FLT2` / `T2`) whenever a workload has variable prompt/batch lengths.

### If You're a Seasoned CUDA / Serving Systems Pro
1. **Optimize for the *actual* system bottleneck at each concurrency regime.** At `1u`, host-side Python/gloo syncs (`PD0`, `TPS`, blocking events) and kernel launch boundaries (`PDL`, graph padding) rival GPU math. At `16u–32u`, first-turn 16K prefill chunks (`54–62%` of wall time) and cross-GPU MoE load imbalance (`REPRT` + `D3Y` + `M4` multicast RS + `OPF`) dominate.
2. **Watch the `16u` later-turn TTFT cliff when tuning chunking/scheduling.** Larger chunks (`20K–32K`) look great on raw throughput, but stalling queued later turns past `2× stock` p90 invalidates the entire concurrency rung.
3. **Watch subtle CUDA-graph + PyTorch allocator interactions.** Skipping an eager `torch.cat` on `16,384`-token chunks (`TAPS`) *increased* peak memory relative to running it every chunk (`gate`), because running the max shape first acts as an implicit arena pre-warmer for PyTorch's segment allocator!
4. **Never certify full-model 4-load memory or KV capacity on a cut-layer model or a single-load check.** A 22-layer cut model triples KV token capacity per GB (hiding the 32u `tier-off` thrash), and a 1-rep 32u check misses both 16u remainder diversity and 176-ref correctness shape diversity.

---

## Epilogue: Final Standings (#27 Rerun), Us vs. Official #1 (DongyunZou), and the AgentX Reality Check

On November 28, 2026, Paradigm open-sourced submissions from both tracks ([`paradigmxyz/muse-spark-open-kernel-challenge`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge), **356 open-sourced Serving Track PRs**) and published official **3× held-out workload reruns** of the top 30 serving submissions alongside an independent **AgentX** sweep on the [`serving`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving) branch (`reruns.csv` and `agentx.csv`). On December 7, 2026, Paradigm posted the final prize-winning top-10 standings after completing review with **SGLang maintainers** (as announced on November 3, factoring in code cleanliness, modularity, and upstream mergeability): **`DongyunZou` ([`PR #2`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), `4.4164×` held-out median, `-1.91 GB`) won `#1` ($50,000 + H200)** with two PRs from the stack already merged into upstream `sgl-project/sglang`, while raw held-out speed leader `pjmullin3` ([`PR #1`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1), `4.5130×` median, `-0.63 GB`) placed `#4`.

### Our Standing: `#26` Public / `#27` Held-Out Rerun (`3.2341×`, `-0.01 GB`)

![maxgrev vs. SGLang](../assets/maxgrev-vs-sglang.png)

- **Official numbers (`maxgrev`, [`PR #26`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/26), run `3f3c62f4938a4a54`):**
  - **Public leaderboard:** **`#26 / 356`** at **`3.2143×`** (`+0.6 GB` memory vs. stock; Nov 19 fallback `gate` at `3.1034×`, `-3.3 GB`).
  - **Official held-out reruns (3× median):** **`3.2383×` / `3.1023×` / `3.2341×`** -> **median `3.2341×`**, **place `#27`** (Paradigm only published final maintainer-reviewed places for the prize-winning top 10, so `#26` public / `#27` held-out rerun remain our exact published standing).
  - **Rerun memory relief:** Across all three official held-out reruns, `B8` measured **`-0.01 GB` vs. stock**: our `TAPS + D2` allocator staircase never tripped the `+2.0 GB` cap (whereas `#21` hit `+2.94 GB` and `#29` hit `+2.22 GB`). The post-close zero-staircase fix (`T2`) is still included in [`serving/patches/`](../../serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff).
- **What `#26` public / `#27` rerun confirms:** Landing inside the top 30 *despite* our late memory-drift spiral (`+3.2 GB` on Nov 18, the final-night `tier-off` detour, and missed clean runs on the last two days) validates that the core `maxgrev` stack (custom Hopper NVFP4/BF16 MoE & attention kernels, `REPRT`+`D3Y` replication, `M4` multicast reduce-scatter, `OPF`, `FLT2`, `D2`, `NARB`, and `PL4`/`PL5`) had genuine **Top-10 potential**.

### Official `#1`: `DongyunZou` ([`PR #2`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), run `b0db5cc3aa5142eb`)
`DongyunZou`'s submission spans **`71` files (`+6,856 / -213` lines)** inside the 400 KiB contest diff limit against SGLang `297e54fd`, adds **zero new CLI flags**, and gates every fast path strictly to `MuseSparkForConditionalGeneration` on SM90 with clean fallbacks (FA3, Marlin, cuBLAS, stock SP). Two PRs from the stack already merged into upstream SGLang `main` ([`sglang#52182`](https://github.com/sgl-project/sglang/pull/52182) for the Hopper MoE + fused attention + SP prefill path, and [`sglang#52465`](https://github.com/sgl-project/sglang/pull/52465) for HiCache contiguous page write-back), with the generic SM90 W4A16 MoE op proposed in [`flashinfer#9837`](https://github.com/flashinfer-ai/flashinfer/pull/9837).

Unlike `pjmullin3`'s `57,344`-token chunks, `DongyunZou` stayed at stock **`--chunked-prefill-size 32768 --max-prefill-tokens 32768`**, adding `--enable-hierarchical-cache --hicache-size 120`, `--enable-mixed-chunk`, `--enable-prefill-delayer`, `--schedule-policy shortest-prefill-first`, `--swa-full-tokens-ratio 0.09`, `--disable-cuda-graph-padding`, and `--warmups concurrent_prefill`. On Paradigm's held-out reruns, `DongyunZou` jumped from `4.1233×` public to **`4.4164×` median** (`4.4420× / 4.4055× / 4.4164×`, **`-1.91 GB`** vs. stock). Per-load public breakdown vs. stock and our `B8`:

| Concurrency | Stock SGLang (tok/s/GPU) | `#1` `DongyunZou` (tok/s/GPU at stock user speed) | `#1` Ratio | Our `B8` Ratio |
|---|---:|---:|---:|---:|
| **1 user** | 6,440 | 30,400 | **4.72×** | 3.42× |
| **4 users** | 10,020 | 42,364 | **4.23×** | 3.29× |
| **16 users** | 12,302 | 47,432 | **3.86×** | 3.12× |
| **32 users** | 12,627 | 47,432 | **3.76×** | 3.04× |
| **Public Geomean / Held-Out Median** | **1.00×** | -- | **4.1233× / 4.4164×** | **3.2143× / 3.2341×** |

- **Quality & memory gates:** Peak memory **`-1.91 GB` under stock** across held-out reruns (`-1.8 GB` public), **Prefill KL `0.048`**, **Decode KL `0.012`**, first/later-turn agreement **`0.95 / 0.97`**, and **3 cold starts with 0 inference-time kernel recompiles**.

### Us (`B8`, `3.2341×`) vs. Official `#1` (`DongyunZou`, `4.4164×`): Where the `+36.6%` Gap Lives

What makes comparing `B8` against `DongyunZou` especially instructive is that `#1` broke past `4.4×` **without** `57K` chunks and **without** chat-template-inverted prompt lookup. The gap came down to four clean, orthogonal engineering upgrades where `DongyunZou` went end-to-end while our `B8` stopped halfway:

| Subsystem | Our `B8` (`3.2341×`, `-0.01 GB`) | Official `#1` `DongyunZou` (`4.4164×`, `-1.91 GB`) |
|---|---|---|
| **Prefill & verify attention** | Custom verify kernels only; stayed on stock FA3 for prefill (`54%–62%` of wall time) | End-to-end NVRTC SM90 **`attn_srv`** (verify) + **`pfa`** (4 PDL-chained stream-K kernels on 2-CTA clusters for extend/mixed), fusing QK RMSNorm + RoPE + FP8 KV write + E4M3 WGMMA + `o_norm` + sigmoid gate |
| **NVFP4 W4A16 MoE + SP** | Custom W4A16 decode MoE + 6-replica `REPRT`/`D3Y` + partial attention-split `OPF`; never shipped full SP big-M MoE | Exact 6-bit lossless scale repack + persistent W4A16 MoE (`moe_w4a16` + 2-CTA big-M **`pfm_main`**) + stock **`layernorm_sp`** SP with direct NVLink expert pushes + **per-batch dynamic CUDA-IPC guests** (`M >= 769`) |
| **Speculation & small-M dense** | Chain verify with narrow confidence gate (`NARB`) + Triton prompt lookup (`PL4`/`PL5`) + merged verify (`D2`) | **8-node best-first DFlash verify tree (`dflash_tree.py`)** + generalized **mixed extend+verify** + **TileLang small-M BF16 GEMM (`M <= 256`)** + single-GEMM `hi+lo` router + **in-place multicast AR (`mc_out`)** |
| **Scheduler & memory hygiene** | `lpm` policy, `16K` chunks, no HiCache; tripped by uncapped input-logprob eager peak (`+3.2 GB` Nov 18) and `TAPS + D2` allocator staircase | Stock `32K` chunks + **HiCache** (`--hicache-size 120`, coalesced write-back) + `shortest-prefill-first` + prefill delayer; explicit **`_LOGPROB_PREFILL_TOKENS = 16384`** cap + **largest-first `cuBLASLt` pre-warm** + `513`/`512` logprob warmup (`-1.91 GB`) |

Four specifics explain why those four rows compound cleanly from `3.23×` to `4.42×`:

1. **Full-block fused SM90 attention (`attn_srv` + `pfa`) eliminates the stock FA3 boundary tax:**
   - `attn_srv` executes an entire `B × 8` verify attention block in one launch per layer (two on full layers) straight from raw `qkv` output to gated BF16. Sliding layers split the 2,047-key window across `C ∈ {3..8}` CTAs per request and merge FP32 partials over `cp.async.bulk` `shared::cluster`; full layers (`vf_main` + `vf_comb`) prefix-scan per-request cost across all SMs with `setmaxnreg` register reallocation (`64 / 104`) between producers and WGMMA consumers.
   - `pfa` replaces FA3 on extend/mixed via four PDL-chained kernels (`pa_post` -> `pa_pack` -> `pa_fwd` -> `pa_cmb`): 2-CTA clusters share full-layer KV tiles via multicast copy, with stream-K work balanced across all SMs. Our `B8` left prefill attention completely on stock FA3.
2. **True Sequence Parallelism (`layernorm_sp`) + direct NVLink push MoE + dynamic CUDA-IPC guests:**
   - Both teams built custom Hopper W4A16 NVFP4 MoE kernels and 6 static replica slots per rank for small batches (`M <= 256` vs. our `REPRT`+`D3Y`).
   - Where we hit our 409 KB byte wall before finishing full SP MoE, `DongyunZou` turned on SGLang's stock `layernorm_sp` SP on SM90, pushed post-norm-scaled BF16 expert outputs straight over NVLink into each token owner's symmetric-memory buffer (`moe_w4a16_sp_fin` sums the 8 slots in FP32 in fixed order, avoiding gather + reduce-scatter round-trips), and added **per-batch dynamic guests (`M >= 769`)**: a deterministic greedy weighted by `%globaltimer` (`route_ns`) pulls up to 2 hot experts per rank over **CUDA IPC** on the fly. Weights repack losslessly into 35,840-byte blocks (32 KB FP4 codes + 3 KB exact 6-bit scales covering `[2.0, 448]` plus cleared zero-scale blocks) with zero-memset double-buffered parity counter pages.
3. **8-node DFlash verify tree + mixed extend/verify + TileLang small-M GEMM & in-place multicast AR:**
   - A one-warp-per-request kernel grows an **8-node best-first tree** from the draft lattice and verifies all 8 nodes inside `attn_srv` using ancestor bitmasks, gaining a strong 1u/4u multiplier (`4.72×` / `4.23×`) without relying on chat-template prompt lookup. Running requests also append their 8-token draft blocks onto chunked-prefill passes (**mixed extend + verify**, generalizing our `D2`).
   - Small-M projections (`M <= 256`) run a **TileLang BF16 GEMM** splitting K across CTA clusters with TMA weight loads issued before the PDL wait; `mc_out` writes decode/verify `o_proj`, MoE, and DFlash outputs straight into the multicast pull workspace for in-place all-reduce; SM90 gets 2-shot push custom AR v2 up to `1 MB`, custom-AR `reduce_scatter`, and fused all-gather + norm; and the last layer runs queries, `o_proj`, MLP, and final norm **only on logits rows** (integrating our `FLT2` unread-work cut directly inside `pfa` and `muse_spark.py`).
4. **Proactive memory & warmup hygiene (the exact antidote to our Nov 18–20 traps):**
   - `DongyunZou` explicitly engineered away both memory failures that cost us our final two days: capping eager input-logprob chunks at **`_LOGPROB_PREFILL_TOKENS = 16384`** (which would have prevented our Nov 18 `+3.2 GB` `FLT` blowup), pre-warming `cuBLASLt` **largest-first** (`max(chunked_prefill_size, 512)` down to `1` so one workspace block is reused rather than climbing a PyTorch/cuBLAS allocator staircase), running `--warmups concurrent_prefill` plus **`513` (unaligned) and `512` (aligned) input-logprob warmup requests**, setting `NCCL_CUMEM_ENABLE=1`, placing draft KV inside the target's SWA pool, and adding Triton `do_not_specialize` hints so zero kernels compiled during inference.

> **Two routes past `4.4×` (raw speed leader `#4` `pjmullin3` at `4.5130×`):** Fastest raw held-out rerun `pjmullin3` ([`PR #1`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1), `4.4944×` public / `4.5130×` median, `-0.63 GB`, final `#4` after SGLang maintainer review) took a complementary route `2.1%` faster on raw held-out traces (`5.40× / 4.66× / 4.08× / 3.97×` at `1 / 4 / 16 / 32` users) by pushing `--chunked-prefill-size 57344`, 64-token GPU prompt lookup + Muse chat-template inversion (`ChatReplies`), an 8-candidate `LatticeTree` verifier, `ShortPrefillHold`, `IN2_COMPACT` 3-pass SP MoE, and `211+` FP64-verified `cuBLASLt` pins. That `DongyunZou` (`4.4164×`, `-1.91 GB`, two upstream SGLang PRs merged) won `#1` in maintainer review underscores how strongly SGLang's maintainers valued clean, modular, flag-free upstreamability alongside top-tier Hopper kernel performance.

### The AgentX Reality Check (and Post-Contest Follow-Up)
On Paradigm's independent out-of-distribution SemiAnalysis **AgentX** sweep (`agentx.csv`, 30-minute sampled trace replays with no context limit and up to 128 concurrent sessions), contest-tuned builds hit a hard wall: `#1` `DongyunZou`'s contest PR OOM'd at boot (its 6 static replicas, resident full `o_proj` copies, and exact graphs were sized for `--context-length 131072` / 32 requests, leaving too little KV headroom at 1M context), `#4` `pjmullin3` dropped from `4.51×` to **`1.22×`**, and our `maxgrev` build did not finish (`the server streamed no content`), while `notnitsuj` (**`2.94×`**) and `zhijian-liu` (**`2.88×`**) led the contest-PR AgentX sweep.

Notably, once the 400 KiB limit was lifted post-contest in [`DongyunZou/muse-spark-h200-serving`](https://github.com/DongyunZou/muse-spark-h200-serving), adding a context-length-gated memory mode (dropping static replicas and streaming `o_proj` weights above `262,144` tokens), compressing layers 0 & 61 to lossless 12.5-bit BF12 (`-1.41 GB`/GPU), and adding sampled sparse verify + copy drafts + online proposal temperature calibration lifted `#1`'s stack to **`4.20×–4.24×` on AgentX** (vs. `4.03×–4.13×` for `pjmullin3`'s follow-up on paired runs). It is a clear reminder of two truths at once: optimizing for a fixed contest envelope and surviving 1M-context sampled production sweeps require separate memory/speculation modes, and a clean underlying kernel stack generalizes fast once those modes are decoupled.

*See [Part 2's Epilogue](./part2-agentic-setup-and-lessons.md#epilogue-final-standings-27-rerun-our-rig-vs-official-1-dongyunzou-and-the-agentx-reality-check) for how `#1` `DongyunZou`'s `humanize` + `NVlabs/kda` workflow, zero-recompile/logprob-cap gates, and upstreamable design (alongside `#4` `pjmullin3`'s atomic cut algebra) reinforce the seven hard invariants for agentic GPU workflows. Questions, inference/ML-systems roles, or GPU-agent infra chats: **max@feanorlabs.com**.*
