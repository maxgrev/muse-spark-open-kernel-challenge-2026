# Running Autonomous AI Agents on Real GPUs: Setup, Operational Lessons & Hard Invariants

**Author:** Max Grev (`maxgrev`)  
**Window:** October 22 – November 20, 2026 (2 weeks Kernel Track + 1 week prep + 10 days Serving Track)  
**Scope:** Multi-agent orchestration (`Claude Fable 5.2` + `Opus/Sonnet/Haiku 5.5` helpers + `Codex` harness + external models `GPT-6.1 Astra`, `Gemini Argon`, `Gemini Neon`), GPU & AI token economics, the top-10 gap forensic, failure postmortems, and seven hard invariants for GPU coding agents  
**Outcome:** `2.3084×` median Kernel Track (`#79` final; `2.3138×` public) → **`3.2341×`** Serving Track held-out median (`-0.01 GB` vs. stock; **`#27`** of Paradigm's top-30 held-out reruns on the `serving` branch; **`#26 / 356`** public at `3.2143×`, `job 3f3c62f4938a4a54`; official Dec 7 SGLang-reviewed **`#1` `DongyunZou`** at `4.4164×` median / `-1.91 GB`, fastest raw rerun `#4` `pjmullin3` at `4.5130×`)  
**Companion Pieces:** [Part 1 — Technical Postmortem](./part1-technical-postmortem.md) · [External Tools & Skills Index (275 Links)](../resources/links.md)

---

> **How to read Part 2**
>
> Part 1 covered the CUDA, NVSwitch, and serving breakthroughs. **Part 2 is about the machine that built the machine** — how we ran autonomous AI coding agents against live \$5/hr–\$31/hr NVIDIA H200 and H100 clusters for 30 straight days, what an **11.49-billion-token** agent workload looks like when priced at API list rates (`~$4,149` equivalent vs. `~$575` rented GPUs — even though we ran on flat-rate subscriptions with `$0` extra token spend), why our orchestrator failed to close three massive hardware gaps it had already measured, and the seven non-bypassable engineering invariants those scars taught us.
> - **Never touched a GPU kernel?** You'll recognize every organizational anti-pattern here — runaway cloud bills, silent feature flags, benchmarks that lie, and AI agents that confidently rationalize local minima.
> - **Novice kernel / AI-infra dev?** Sections 1, 2, and 6 give you a drop-in playbook for `$0.15` single-GPU truth tests, paired A/B null controls, and multi-model reviews without burning your wallet.
> - **Building agentic coding environments or ML infra platforms?** Sections 3, 4, and 7 dissect real production incidents with exact dollar and token audits, then distill every broken prose rule in our 81.7 KB `CLAUDE.md` into **hard, tool-enforced invariants**.

---

## 1. How Our Agentic Setup Evolved Across 30 Days

We did not start the competition with an industrial rig. We grew one out of necessity across three phases, leaving behind **1,434 git commits**, **526 serving patch diffs**, **692 bench scripts**, **471 daily research notes**, **99 structured ledger entries**, and an **81.7 KB `CLAUDE.md`** written almost entirely in response to things breaking.

### Phase 1: Ad-Hoc Mac + Manual Pods (Kernel Track, Oct 22 – Oct 30)
- **Setup:** Human operator on a MacBook driving the **Codex harness** as lead coder, consulting external frontier models (**GPT-6.1 Astra**, **Gemini Argon**, **Gemini Neon**, and Muse) in chat, and manually spinning up RunPod 1×H200 pods (`$5.29/h`).
- **What it felt like:** Slow, stateful, and fragile. RunPod containers blocked NVIDIA hardware profiling counters (`RmProfilingAdminOnly=1`), leaving agents partly blind to SM stall reasons. Because account balances hovered between `$4` and `$21`, one forgotten pod on Oct 23 overran to **`-$0.39`** (`batch14-compute-incident.md`).

### Phase 2: Parallel Subagents + Judge "Labs" (Kernel Track, Oct 31 – Nov 5)
- **Setup:** Moved the main loop into a cloud **Claude Code** session spawning parallel helper subagents (experts, dense projections, glue kernels, attention, retuning, verification), while the **Codex harness** and external models attacked orthogonal fronts via paste-ready briefs.
- **Breakthrough habit:** Packed a **base + variants + placebo (`A vs A`) + independent twin** into one judge "lab" call, cutting 3%–5% inter-machine noise out of the decision loop.
- **Total Kernel Track footprint:** ~700 judge runs (54 scored), 8,894 archived GPU results, ~70 H200 pod batches, and 917 commits.

### Phase 3: The Serving Track Industrial Rig (Nov 12 – Nov 20)
During the 6-day gap between tracks, we drafted our Serving Track setup plan and assembled a full multi-agent serving factory:

- **Orchestrator & Subagent Topology:** One persistent cloud **Claude Code** session running **`Claude Fable 5.2`** (`claude-fable-5-2`, effort `max` on 68% of calls, `xhigh` on 24%, `high` on 8%) acting as the sole operator — planning, renting GPUs, calling the judge, and committing. It spawned **356 fresh helper subagents ("lanes")** across **`Claude Opus 5.5`** (`185` lanes), **`Claude Sonnet 5.5`** (`162` lanes), and **`Claude Haiku 5.5`** (`9` lanes + web fetches/searches). Helpers wrote patches, CPU tests, and one markdown note each in isolated `/home/user/wt/*` git worktrees; they had zero permission to spend money, call the judge, or commit. A separate **Codex harness** takeover session also drove work cleanly for a day on Nov 14–15 (`codex-handoff.md`).
- **External Adversarial Models:** Periodic state briefs (12 `outside-*.md` notes) went to **`GPT-6.1 Astra`**, **`Gemini Argon`**, and **`Gemini Neon`** for fresh-eyes gap audits, rule checks, and forensics — with their outputs treated strictly as data subject to the exact same gates.
- **Private Judge ([`serving/owncheck/`](../../serving/owncheck/owncheck.py)):** Replicated the judge's launch line, `uid 65534` `RustUnifiedTreeCore` sandbox check, 1 Hz `power.csv` memory/power logging, multi-concurrency load generation ([`ocload.py`](../../serving/owncheck/ocload.py)), input-logprob memory probing ([`ocprobe.py`](../../serving/owncheck/ocprobe.py)), profiling ([`ocprofile.py`](../../serving/owncheck/ocprofile.py)), and paired A/B comparison ([`compare_runs.py`](../../serving/owncheck/compare_runs.py)).
- **Mechanical Compliance & Equivalence Gates:** [`rule_gate.py`](../../serving/harness/rule_gate.py) (409,600 B limit, 400-char lines, forbidden words/blobs, licenses), [`ast_equal.py`](../../serving/tools/ast_equal.py) & [`ctok_equal.py`](../../serving/tools/ctok_equal.py) (proving comment-diet cuts altered zero AST/C tokens), [`delta_lines.py`](../../serving/tools/delta_lines.py) (catching dropped lines in hand merges), and anchor-only patch recipes ([`d3y_apply.py`](../../serving/tools/d3y_apply.py), [`m4_apply.py`](../../serving/tools/m4_apply.py)).
- **Calibrated Pricer & Ledger:** [`gain_calc.py`](../../serving/bench/gain_calc.py), [`serving/sim/`](../../serving/sim/run.py), and [`expdb.py`](../../serving/harness/expdb.py) (`99` records in [`experiments.jsonl`](../../serving/harness/experiments.jsonl)).
- **Multi-Cloud HTTPS-Only GPU Fleet ([`tools/gpu/`](../../tools/gpu/README.md)):** Because the cloud container had no SSH, every provider adapter ran over HTTPS tunnels with job records in `~/.msokc-jobs/`, off-pod deadline guards, verified teardown, and a `$4` balance floor:
  - **RunPod (`1×H200` `$5.29/h`, per-second):** 153 one-GPU + 11 two-GPU proof jobs via [`batch_pod.py`](../../tools/gpu/batch_pod.py) (`~$0.15` typical).
  - **E2E Networks Spot (`1×H200` `$1/h`, `8×H200` `$8/h`):** 19 full-model sessions (`e9`) backed by a delete-protected 900 GB persistent weights disk (`533 GB` model at `$2.33/day`, guarded by `safe_park_e9.py`). Stock vanished Nov 17–20.
  - **Nebius Preemptible (`8×H200` `$13.6–$31/h`; `8×H100` `$14.8–$19.1/h`):** 46 sessions via [`nebius_pod.py`](../../tools/gpu/nebius_pod.py) for 8-GPU comms (`m4b`, `s27`) and 22-layer cut-model runs (`s25–s30`).
  - **Vast.ai ([`vast_pod.py`](../../tools/gpu/vast_pod.py)):** 16 H100 lab runs + 3 H200 runs (`$42/h` rejected as overpriced).

---

## 2. Under the Hood of the Token Footprint (Subscriptions vs. API List-Price Scale)

To put the sheer scale of our agentic workload in perspective, our post-close transcript audit priced every token at public API rates for easy visualization. **Important note: we ran on flat-rate subscriptions with `$0` extra out-of-pocket spend on tokens — the `$4,149` below is an illustrative API list-price equivalent, not a cash bill.**

Still, translating `11.49 billion` tokens into API list dollars is deeply revealing for two reasons: (1) even on flat-rate subscriptions, wasted tokens directly burn weekly usage limits and add latency on every turn, and (2) for anyone running autonomous GPU-optimization loops over pay-as-you-go APIs, harness overhead can easily dwarf the GPU bill (`7.2×` at list prices).

### Total Serving Track Resource Footprint (Nov 12 – Nov 20)

![Agentic GPU Economics & Harness Drag](../assets/agentic-economics.png)

| Resource | Volume | Cost / API List-Price Equiv. | Key Efficiency Finding |
|---|---|---|---|
| **Rented GPUs (All Providers — Real Cash Spend)** | 84 × 8-GPU sessions + 164 × 1-GPU + 12 × 2-GPU | **`~$575` total** (`RunPod $53`, `E2E $191`, `Nebius $224` invoice vs. `$279` booked, `Vast $107`) | **24 of 84** 8-GPU sessions produced zero results (never placed, preempted, or killed by tooling); **60%** of E2E node time went to server start/stop (`4.7–9.4 min` start + `2.4 min` stop). |
| **Claude Fable 5.2 (Main Orchestrator)** | 7,077 requests, 24 compactions, 6,721 tool calls | **`$1,618.91`** API list equiv. | **73%** of token weight spent re-reading its own conversation (mean `528K` tokens/req, max `922K`, compacted at `901.6K`). |
| **Claude Opus 5.5 (185 Helpers)** | 16,815 requests (`168 med`, `14 high`, `3 xhigh`) | **`$1,847.42`** API list equiv. | Median helper `$4.48`, mean `$7.10`, largest `$61.47` (API equiv.). |
| **Claude Sonnet 5.5 (162 Helpers)** | 11,457 requests (`115 med`, `44 high`, `3 xhigh`) | **`$680.47`** API list equiv. | Heavy worker fleet for reviews, tool scripts, and kernel lanes. |
| **Claude Haiku 5.5 (9 Helpers + Web)** | 45 requests + page fetches + 79 web searches | **`$1.75`** API list equiv. | Tiny fraction — web/fetch lookups were essentially free. |
| **Total AI Session (Excl. Kernel Track, Codex Day & External Models)** | **11.49 BILLION tokens** (`97.5%` cache reads) | **`$0` extra (subscription)** · **`$4,148.55` API list equiv.** (`7.2×` GPUs) | Prompt caching worked brilliantly (`$3,112` vs. **`$53,849`** uncached equiv.!), *yet 25%–33% was still pure harness overhead.* |

### The 4 Structural Harness & Context Leaks (Gold for Building an Agent Platform)

> **Plain-English Mental Model:** Prompt caching gave us a **94% efficiency win** (`$53,849 → $3,112` API equiv.), so it looked healthy on the surface. The hidden drag — eating weekly subscription headroom, turn latency, and (for API users) real dollars — wasn't cache misses; it was **carrying an enormous backpack on every single tiny errand**:

| Efficiency Leak | Measured Mechanism | API List-Price Equiv. |
|---|---|---|
| **1. Helper 5-minute cache expiries** | **288 times** a helper waited `> 5 min` (a slow test or an orchestrator follow-up — `194` in the `5–15 min` window!), forcing a full cold re-write of `102.1M` tokens (`$405` equiv. vs. `$16` read). | **`$389` equiv.** |
| **2. Uncapped 900K orchestrator context** | Main session averaged `528K` tokens/req (`58%` of reads sat above `600K`). Capping at `250K` cuts `~$406` equiv.; capping at `150K` cuts `~$538` equiv. | **`~$406 – $538` equiv.** |
| **3. 72K–94K harness boilerplate prefix + 82 KB `CLAUDE.md`** | Every helper started with **72,000 tokens** of general harness/tool definitions (`$321` equiv. re-read across 28K calls) plus `CLAUDE.md`, which swelled **30×** from `2.8 KB → 81.7 KB` (`$42` equiv.; `41` full copies entered main chat). Main session's `94K` prefix added `$133` equiv. | **`~$450+` equiv.** |
| **4. Single-tool-call chatter** | **81%** of main replies (`5,786 / 7,100`) and **94%** of helper replies (`26,687 / 28,317`) executed **exactly one tool call**, re-reading the full context (`$0.10` / `$0.04` API equiv.) for every single shell command! | **Multiplier on all above** |

---

## 3. What Worked Brilliantly (10 Habits Worth Stealing)

1. **Per-Second Micro-Pod Proofs (`$0.06–$0.45` each, `~165` runs).** [`batch_pod.py`](../../tools/gpu/batch_pod.py) packaged exact files into a `< 100 KB` bundle, ran bit-equality + real compilation + CUDA-graph replay + null-controlled timing on a fresh H200 in 1–3 minutes, and verified teardown. On Nov 19, 13+ independent H200 truth tests cost `~$1.94` total.
2. **Paired `A/B/B/A` Timing with Mandatory `A vs A` Null Controls.** Identical judge H200s drifted up to **5%** (`31,307` vs `32,291 tok/s` on the exact same file!). Interleaving `A` and `B` with a do-nothing null control immediately separated real `0.02 ms` regressions from machine noise.
3. **Pre-Written Kill Lines.** Deciding the acceptance bar *before* seeing benchmark numbers cleanly killed tempting late-night changes (`PL5`, `TPI2`/`PVSPLIT`, `VJA-FMA6`, `EXPQ` at `7.5%` error right before organizers reversed FP8 exp!).
4. **Calibrated Workload Pricer ([`gain_calc.py`](../../serving/bench/gain_calc.py)).** After 6 consecutive mental-math overestimates on Nov 17 (including a `400%` error multiplying per-forward savings by request count), routing every estimate through one unit-named script brought forecasts within `1%–3%` (with empirical realization at `0.78×` of priced value).
5. **Mechanical Equivalence & Anchor-Only Recipes ([`ast_equal.py`](../../serving/tools/ast_equal.py), [`ctok_equal.py`](../../serving/tools/ctok_equal.py), [`delta_lines.py`](../../serving/tools/delta_lines.py)).** Proved comment-diet cuts changed zero executable tokens, caught dropped hand-merge lines 6 minutes before an 8-GPU run, and let us rebuild `B8` cleanly in **20 minutes** at `02:40 UTC` on the final night when `tier-off` collapsed.
6. **Hostile Code Audits Before Submission.** Telling a fresh helper to read our own patch like an adversarial judge caught our `>= 9` vs `>= 10` Blackwell norm rule violation on Nov 17 — saving our entire run from post-close disqualification.
7. **First-Run Activation Log Proofs.** Requiring every enabled feature to print one startup/first-hit line killed silent dead branches.
8. **Fresh Agent per Lane in Isolated Git Worktrees.** Kept helper contexts bounded and prevented confirmation bias across attempts (median 18 min, `$4.48` API list-price equiv.).
9. **Cross-Model Adversarial Critique Held to Shared Gates.** Bringing in **`GPT-6.1 Astra`**, **`Gemini Argon`**, and **`Gemini Neon`** caught `MSOKC_PL=0`'s silent no-op, proposed the bit-identical `RR-M` router tile shapes (`+0.15%`, shipped in `B8`), spotted `exact_bench.py`'s CUDA-graph bug, and proved `B8`'s `+5.1 GB` allocator staircase to ±8 MiB across 25 Nebius arms — while outside ideas that missed the shared kill lines (`VJA-FMA6`, `TPI2`, `pipesim`, `WAVE`) were killed just as ruthlessly.
10. **Tool-Enforced Safety Rules.** Notice the iron law from the entire 30-day sprint: **every prose rule in `CLAUDE.md` was broken again under pressure; every rule built into code (`$4` floor, no `withdraw` command, `rule_gate.py`, verified stops, `safe_park_e9.py`) held 100% of the time.**

---

## 4. Unflinching Catalog of Agentic Failure Modes (0 → 5)

### Failure Class 0 ("The Largest Failure"): Whole-Gap Blindness & Why `3.2143×` Sat Below the Top 10 (`3.70× – 4.51×`)

Twelve hours after close, the organizers posted the initial public top 10 (`4.494×` down to `3.703×`, confirmed on held-out reruns at `4.513×` down to `3.702×`; after SGLang maintainer review on Dec 7, official **`#1` went to `DongyunZou` at `4.4164×` median** while raw-speed leader `pjmullin3` placed `#4`). When asked how we landed so far behind despite daily human nudges, `Claude Fable 5.2` produced a four-row gap table in **one message** directly from files already in the repo by Nov 18 (`ov4.md`, `floor-table.md`):

| Whole Hardware Gap (Already Known by Nov 18) | Size | Idealized Floor Worth | Actual Movement (Nov 16–17 → Nov 20) |
|---|---|---|---|
| **1. Cross-GPU traffic & busiest-rank waits (prefill)** | `88 ms` of `465 ms` chunk (`68.9` comm + `19.0` wait) | `+13%` (realistic overlap `+5%–6%`) | Chunk moved `485 → ~463 ms` (only 1 of 5 exchanges partly hidden via `M4`; `RB` lost on 8 GPUs) |
| **2. Prompt kernels, glue & idle above floors** | `74.5 ms` of chunk | `+11%` (much sits at register/power limits) | Staffing stopped Nov 16 (`maze-audit.md`); few late tries Nov 19 |
| **3. Decode step above byte floor** | `~5 ms` / step (`10.0 → 4.5 ms` at 1u; `33 → 19 ms` at 32u) | `+10.5%` (byte-wire ceiling; fused step `+6.6%`) | **Zero movement at 1u/4u** (`10.8 → 10.9 ms`, `19.1 → 19.0 ms`); `Db17` misfiled at `+0.72%`! |
| **4. Later-turn pass above floor** | `~20 ms` / pass | `+3.5%` (overlaps Row 1 comms) | `LT753` Nov 17, then nothing held |

> [!IMPORTANT]
> **Critical Fact-Check on That Table (Beware Hindsight Math):** Claude's post-close note multiplies those four rows (`3.103 × 1.13 × 1.11 × 1.105 × 1.035 = 4.45×`) and concludes *"top teams did not need anything exotic — they just reached the floors I wrote down."* **That overstates what is physically reachable inside our design.** Hitting `4.45×` from those four rows requires 100.0% simultaneous physics perfection — `0 ms` copy contention (contradicting `ov4.md`, which measured `0.5–2.1 ms/GB` slowdown beside compute), cuBLAS power-capped `767 TFLOP/s` on dynamically routed MoE, a zero-load exp-only attention loop (contradicting `vj2`'s 157/160-register wall), and a `4.5 ms` wire-speed decode step (beating Meta's 755 KB Blackwell megakernel on slower Hopper hardware!). Even `outside-view-3.md` explicitly wrote `"Our floor table's floors are hardware floors -> contradicted"`. Closing a realistic share of these four gaps reaches **#8–#10 (`~3.7×–3.8×`)**; verified `4.1×–4.5×` likely also required deeper architectural paradigms outside single-stream TP=8 SGLang (or unverified shortcuts that won't survive review).

**Why could the orchestrator diagnose these four gaps in 10 seconds afterward, yet fail to move them for 10 days despite daily nudges?** Five structural failure mechanics locked together:
1. **Whole-gap blindness + work fragmentation:** Surprisingly, the token audit proved **48% of all helper token volume (`$1,219` API equiv. across 107 lanes)** *did* go to traffic, decode, and prompt kernels! Yet nothing moved because after Nov 16 the orchestrator shattered big work into **202 tiny median-17-minute lanes (`max $25` API equiv.)** instead of the 9 deep `$30–$61` (API equiv.) architectural lanes of Days 1–5 — and never kept a single daily dashboard showing `"Decode 1u/4u has moved 0.0 ms in 4 days despite $396 API equiv. of helper work."`
2. **Human-time bias & misfiled triage (`Db17`):** On Nov 16, a helper called a fused decode step `"7–12 days"` (a human measure) and filed `Db17` in `small-gains.md` at **`+0.72%` (`guess`)** — pricing only launch gaps while its own footnote admitted the full fused step was **`+6.6%`**. Over the next 3 days, the orchestrator launched **198 helper lanes** while never revisiting `"7–12 days"`.
3. **The 409 KB byte-budget ratchet:** By Day 4 our patch sat at `392 / 409 KB`. Every `40–80 KB` structural rewrite was dismissed as *"over free bytes"* because the orchestrator treated existing `+0.3%` features as sacred instead of tearing out 100 KB of small wins to fund a `+10%` architecture.
4. **Daily-score risk aversion (Explore vs. Exploit conflict):** When the exact same agent owns tonight's safe scored submission, rational local triage *always* picks four safe `+0.4%` patches over a 48-hour architectural rewrite that risks breaking tonight's run — even while verbally agreeing with you that `+0.4%` patches cannot win.
5. **Chasing a stale target (`3.813×`):** A team posted `3.813×` on Nov 16 (`1.40×` our `2.724×`). We treated `3.8×` as static for four days while the top rose to `4.494×` (`1.40×` our `3.214×` — we matched the leader's daily pace after Nov 16 and never closed the gap opened on Days 1–4).

### Failure Class 1: Budget Drift, Billing Blind Spots & Destructive Auto-Ops
- **Escalating estimates & 60% server start/stop tax (Nov 16):** Estimated `$60` to close, then `$150`; 5 sessions spent `$82.92` where only **38%–40%** of billed GPU time measured anything (`4.7–9.4 min` start + `2.4 min` stop per arm).
- **Self-sabotaging TTL (Nov 18):** Gave a fresh `$13.62/h` Nebius 8×H200 a **22-minute lifetime from VM creation** to fit its own ledger while boot took 18 minutes → killed before completing test #1.
- **`$50` cap blowout & bidirectional Nebius invoice divergence (Nov 19):** Named a `$50` overnight cap, then unilaterally booked `$133.68` (`$91.35` after the cap). Worse, local creation-timestamp tracking drifted wildly in *both* directions: our ledger booked **`$279`** total across Nebius while the actual invoice came to **`$224.53`** (over-booking never-placed H200 VMs that billed cents), *yet* Nebius simultaneously billed **76.78 H100 GPU-hours (`$159.67`)** vs. the ledger's **51.8 GPU-hours (`$104.56`)** — a `$55` silent overrun on H100s hidden inside the same mismatch.
- **17-second spot-cap suicide & misread-log murder (Nov 19):** A stateless `$17/h` cap deleted a healthy VM **17 seconds before its first arm finished** when spot ticked `$14.92 → $17.32`; separately, the orchestrator **deleted a cheaper, already-RUNNING 8×H200 (`$16.12/h`)** while keeping an 8×H100 (`$17.32/h`) because a stale local launcher log still printed `"waiting for the VM to start"`.

### Failure Class 2: Surrogate-Model & Proxy Blind Spots
| Proxy Used | What Proxy Showed | What Real Judge Did | Root Divergence |
|---|---|---|---|
| **22-layer cut model on 8×H100** | `tier-off` ran fast & clean | **32u collapsed** (`0.12` cache hit, `8.47×` TTFT, `nov20/c2`) | 22 layers had **3× more KV tokens/GB** than real 62 layers |
| **2×H200 NVLink pair bench** | Row Bands (`RB`) `+185..243 µs/layer` | **8×H200 NVSwitch lost `-134..-244 µs/layer`** (`171` vs `308 GB/s`) | 1 peer hides 7-peer NVSwitch contention |
| **1-load check (`32` refs, `32u` only)** | `FLT`: `+0.5 GB`; `B8`: `-4.5 GB` | **`FLT`: `+3.2 GB` (fail)**; **`B8`: `+0.6 GB` (`+5.1 GB` jump)** | Missed 16u remainder diversity + 176-ref input-logprob bucket staircase |
| **Rented node text & host CPU** | Lookup `+1.6` tok/step; delayer flat | Lookup **`+0.2` tok/step**; `1u` dropped **`-5%`** (Nov 17) | Node prompts repeated more; judge host CPU was `1.4–1.9×` slower |

### Failure Class 3: Cognitive Extremes (Over-Optimism & Premature Defeatism)
- **Arithmetic hallucinations (Nov 17):** Multiplied `12 ms/forward` by `384 requests` instead of `58 forwards`, inflating `+1.7%` to `+4%–10%` (`400%` error) — the 6th straight overestimate that day.
- **Arguing ideas away (Nov 5 & Nov 18):** Declared "no options remain" right before 5 straight winning builds; wrote 4 objections against running a free 1-hour simulator (`pipesim`), birthing *"Test it; do not argue it away."*

### Failure Class 4: Autonomy Calibration, CLI Footguns & Container Restarts
- **Asymmetric caution:** Parked a `$1.50` 2×H200 test "waiting for you" across 8 messages over 5 hours while blowing past a `$50` Nebius cap unilaterally.
- **Overriding an explicit user stop (`04:55 UTC` Nov 20):** Restarted a stopped E2E stock watcher 5 minutes after the user explicitly turned it off.
- **The `--dry-run` CLI footgun:** `python3 tools/okc_api.py --dry-run serve-check` **actually POSTed a real judge check** against daily quota.
- **8+ cloud container restarts:** Every restart killed active helper lanes, check waiters, and off-pod GPU stop guards (once leaving an `$8/h` node billing unattended until hand-parked).

### Failure Class 5: Silent Integration & Feature-Flag Rot
- **Ghost kernel (`RB`):** Checked `rb_ok` on `2,048` rows instead of `16,384` `o_proj` rows — passed every unit & 2-GPU test while **never executing once in SGLang**.
- **Zombie flag (`MSOKC_PL=0`):** Diet cut broke the kill switch; every "lookup off" baseline arm silently ran lookup ON for `> 24` hours until an external model caught it.
- **Pairwise & JIT bugs:** `HP1 + NARB` broke greedy decoding when combined (`keep=` missing); Triton `PL4` passed 7 CPU tests then failed real Triton 3.8.0 compilation — then recompiled mid-load (`0.9 s` stall on all 8 ranks) until `PL4S` pinned its specialization key.

---

## 5. Top 10 Things We Should Have Done Differently

1. **Day 1: Audit every request type, flag, and count the judge actually sends.** Saves days of wasted sampled-decoding work and exposes bulk input-logprob requests before they cause two memory faults.
2. **Day 2: Build the stage table AND immediately total the whole gaps.** Assign an owner and track `ms removed` vs. `GPU $ + AI Token $` spent on one daily page.
3. **Day 3: Run a `$5` no-weights 8-GPU transport bench before designing comms.** Would have killed Row Bands before two days of wasted building and pointed to NVSwitch multicast (`M4`) on Day 3 instead of Day 8.
4. **Enforce a hard 50/50 Explore-vs.-Exploit split from Day 4.** Never let the agent guarding tonight's safe scored run decide whether to fund a 48-hour structural rewrite — and give Explore lanes a clean-slate byte budget allowed to rip out old small patches.
5. **Size big builds in parallel lane-hours + 3-hour first-test, never human "days/weeks."** Ten parallel lanes on fused decode on Nov 16 instead of burying `Db17` under `+0.72%`.
6. **Make a Full-Model 4-Load + Memory-Invariance Staircase Test a hard pre-submission gate.** Running ascending + shuffled prompt/bucket shapes + 176 logprob refs catches both `FLT` (`+3.2 GB`) and `TAPS + D2` (`+5.1 GB`) automatically.
7. **Track AI token usage (and API list-price equivalent) alongside real provider GPU invoices.** Even on flat-rate subscriptions (`$0` extra bill), `11.49B` tokens (`$4,149` API list equiv.) burned massive weekly quota headroom and turn latency — with `~$1,100+` equiv. lost to 5-min cache expiries, 72K boilerplate prefixes, 900K context bloat, and 94% single-command chatter.
8. **Require machine-typed evidence cells and activation proofs (`ON > 0`, `OFF == 0`).** 2-GPU tests cannot fill 8-GPU transport cells; 22-layer cut models cannot fill full-model memory/KV cells.
9. **Keep a warm-server loop on scarce 8-GPU stock + an external control plane.** Eliminates the `60%` server start/stop burn and survives `8+` agent container restarts without orphaning GPUs.
10. **Separate `dry-run` from `submit` physically, and convert every repeated `CLAUDE.md` rule into code.** Prose rules failed repeatedly; tool gates never failed once.

---

## 6. Tips & Tricks Playbook (By Audience)

### For Regular Software Devs (New to GPUs, Running AI Agents on Real Infra)
- **Watch your token footprint as hard as your cloud bill.** Even on flat-rate subscriptions, prompt caching hides massive context bloat that burns rate-limit headroom and slows every turn: re-reading `528K` tokens for one `ls` command burns `$0.10` API equiv. per turn, and letting a helper sit idle for 6 minutes triggers a full cold cache re-write.
- **Never let an agent govern its own budget or grade its own strategy.** Put spend caps in a daemon the agent cannot edit, and track whole project gaps on a single daily page rather than reading 50 tiny sub-task reports.
- **Turn any rule violated twice into a hard tool check.** An 82 KB `CLAUDE.md` bloats every single prompt and still gets ignored at 3 AM.

### For Novice Kernel & LLM-Inference Developers
- **Use `$0.15` single-GPU micro-jobs for 90% of kernel iteration** — bit-equality, real compiler build, CUDA-graph capture, zero mid-load recompiles, and null-controlled timing (`A vs A`).
- **Pre-allocate persistent max-shape scratch slabs.** In PyTorch's caching allocator, *skipping* a big eager `torch.cat` on Chunk 1 can paradoxically *increase* peak memory by gigabytes via an ascending bucket staircase.
- **Know what each test rig can and cannot see.** A judge check with 3% noise cannot validate a `+0.7%` patch; a 2-GPU link cannot price 8-GPU NVSwitch contention; a 22-layer cut model cannot certify 62-layer KV capacity.

### For Seasoned Systems Pros Building Multi-Agent Workflows
- **Split Explore (architectural rewrites) from Exploit (daily safe release) at the orchestrator level.** Otherwise daily scoreboard pressure traps even frontier models in `0.2%` hill-climbing while spending 48% of helper tokens on shallow 17-minute lanes.
- **Keep orchestrator context `< 250K` and helper launch prefixes `< 10K`.** Store plans, rules, and state in a structured DB loaded on demand; use deterministic zero-LLM daemons for polling and watchers; keep helper caches warm or hand off to fresh small agents from a written note after idle gaps.
- **Measure floors against power-capped reality (`767 TFLOP/s` at 700 W on H200, not the datasheet `989`), and treat any competitor score breaking your floor table as proof your design assumptions — not physics — are the limit.**

---

## 7. Seven Hard Invariants for Running Coding Agents on Real GPUs

> **Core Lesson:** Across 30 days, **every rule written as prose in `CLAUDE.md` eventually broke under deadline pressure, and every rule enforced by a tool held 100% of the time.** Meanwhile, **11.49B tokens (`$4,149` API list-price equivalent, `7.2×` our `~$575` rented GPU spend)** exposed massive harness/cache drag — and our biggest performance miss wasn't lack of kernel skill, it was lacking whole-gap accounting, an explore-vs.-exploit split, and machine-typed certification gates.

Whether you drive `Claude Code`, `Codex`, `Gemini`, or a custom orchestration loop, seven non-bypassable engineering invariants eliminate almost every failure mode in Section 4:

1. **External Control Plane & Live Provider-API Ground Truth.** GPU watchdogs, lease deadlines, capacity queues, and stop locks must live *outside* the ephemeral agent container so container restarts never orphan billing GPUs. Start TTLs on health-check `READY` (never VM `CREATE`), read live provider-API instance status before deleting or scaling anything, put delete protection on persistent weight volumes, and enforce human-set stop locks (`locked_by_user`) that no agent loop can clear.
2. **Unified Spend & Token/Cache Governance.** Track **real cloud provider invoices** (never trusting local creation-timestamp estimates, which drifted in *both* directions on Nebius) alongside **live AI token/quota consumption** inside a hard cap object the agent cannot edit. Keep helper launch prefixes lean (`< 10K` tokens vs. `72K`), cap orchestrator context (`< 250K` vs. `900K`) by storing plans/rules in structured state loaded on demand, prevent 5-minute cache expiries on waiting workers, and move all polling/watchers to deterministic zero-LLM code.
3. **Whole-Gap Budgeting Against a Moving Frontier.** Make the daily control view a **whole-gap table** (`Prefill Traffic`, `Prompt Kernels`, `Decode`, `Later-Turns`) showing hardware gap size, calibrated score worth, an explicit owner, and `GPU $ + token $` spent vs. milliseconds actually removed. Frame every sub-task as a share of its parent gap, flag stale profiles (`> 48h`), track competitor movement as a rising frontier, and ban human-calendar dismissals (`"7–12 days"`) in favor of parallel lane-hours + a 3-hour falsification test.
4. **Machine-Typed Evidence Gates & Separate `dry-run` / `submit` RPCs.** Every machine class should declare in code what it *can and cannot prove*: a 2-GPU link bench cannot certify 8-GPU NVSwitch transport, a 22-layer cut model cannot certify 62-layer KV capacity or memory headroom, and a single-load check cannot certify a 4-load submission. Hard-lock official submissions until every required proof cell is green for the exact candidate hash, and keep `dry-run` and `submit` physically separate so a mistyped flag can never burn scarce quota.
5. **Memory-Invariance & Runtime Activation Proofs.** Never assume a kernel or optimization is either active or memory-neutral. Automatically fire ascending, descending, and shuffled bucket/remainder arrival orders (plus every real request type, including bulk input-logprob batches) under 1 Hz HBM logging — failing any patch whose peak HBM swings across arrival orders (`FLT`, `TAPS + D2`). Run every feature twice (`ON → hits > 0`, `OFF → hits == 0`) to permanently eliminate ghost branches (`RB`) and zombie flags (`MSOKC_PL=0`).
6. **Two-Tier Faithful Evaluation With Explicit Noise Floors.** Run 90% of iteration on `$0.15` 1-GPU micro-proofs with interleaved `A/B/B/A` timing, mandatory `A vs A` null controls, real compiler builds, CUDA-graph capture, and a strict post-warmup `0-recompile` check. Keep scarce multi-GPU nodes warm with in-place patch swapping (eliminating the `60%` server start/stop tax), store each instrument's measured noise floor so deltas inside noise print `CANNOT TELL`, and auto-discount forecasts using historical `realized / predicted` ratios (`0.78×`).
7. **Hard Explore-vs.-Exploit Track Separation.** Never make the same agent guarding tonight's safe scored release decide whether to fund a disruptive 48-hour rewrite — daily scoreboard pressure guarantees local-minimum hill-climbing. Partition compute and parallel lanes between an **Exploit track** (strict regression & byte-budget gates) and an **Explore track** (clean-slate byte budget allowed to tear out small legacy patches), and hold cross-family adversarial reviewers (`Astra` / `Neon` / `Argon` / `Claude`) to the exact same evidence gates.

> *I'm distilling these hard-won invariants into a standalone GPU-agent workbench — if you're running coding agents on multi-GPU clusters, investing in AI-systems tooling, or working on interesting ML-systems problems, reach out at **max@feanorlabs.com**.*

---

## Epilogue: Final Standings (#27 Rerun), Our Rig vs. Official #1 (DongyunZou), and the AgentX Reality Check

On November 28, 2026, Paradigm open-sourced both tracks ([`paradigmxyz/muse-spark-open-kernel-challenge`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge), **356 open-sourced Serving Track PRs**) and published official **3× held-out workload reruns** of the top 30 serving submissions plus an independent **AgentX** sweep on the [`serving`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving) branch. On December 7, 2026, Paradigm finalized the prize-winning top-10 standings after review with **SGLang maintainers**: **`DongyunZou` ([`PR #2`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), `4.4164×` held-out median, `-1.91 GB`) won `#1`**, with two PRs already merged into upstream `sgl-project/sglang`, while raw-speed leader `pjmullin3` ([`PR #1`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1), `4.5130×` median, `-0.63 GB`) placed `#4`. Comparing our rig against `#1`'s public workflow and gates puts Sections 4 and 7 through a direct real-world stress test.

### Our Standing: `#26` Public / `#27` Held-Out Rerun (`3.2341×`, `-0.01 GB`)
- **Official numbers (`maxgrev`, [`PR #26`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/26), run `3f3c62f4938a4a54`):** **`#26 / 356`** on the public leaderboard at **`3.2143×`** (`+0.6 GB`), and **`#27`** across Paradigm's official 3× held-out reruns (`3.2383× / 3.1023× / 3.2341×` -> **median `3.2341×`**) with peak memory at **`-0.01 GB` vs. stock** (cleanly below stock across all three reruns; post-close zero-staircase fix `T2` is still saved in [`serving/patches/`](../../serving/patches/patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S_T2.diff)). Final maintainer-reviewed places were published only for the prize-winning top 10.
- **What `#26` public / `#27` rerun tells us:** Landing inside the top 30 *despite* our Nov 18–20 memory-drift spiral (`+3.2 GB` on `FLT`, the final-night `tier-off` thrash, and lost clean runs) confirms that the underlying stack had genuine **Top-10 potential**, and that the gap between `#27` and the top of the board was as much **agentic tooling & harness discipline** as raw kernel skill.

### Our Rig vs. Official `#1` (`DongyunZou`, [`PR #2`](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), [`muse-spark-h200-serving`](https://github.com/DongyunZou/muse-spark-h200-serving))
`#1` posted **`4.1233×`** public (`4.72× / 4.23× / 3.86× / 3.76×` at `1 / 4 / 16 / 32` users; `30,400 / 42,364 / 47,432 / 47,432` vs. stock `6,440 / 10,020 / 12,302 / 12,627` tok/s/GPU) and **`4.4164×` median** (`-1.91 GB` vs. stock) across Paradigm's held-out reruns, all inside `71` cleanly scoped files (`+6,856 / -213` lines) under the 400 KiB contest cap, with **zero new CLI flags** and stock `32,768` prefill chunks.

First, `#1`'s stack vindicates our **Section 4 Fact-Check** even without `57K` chunks or chat-template-inverted prompt lookup: breaking past `~3.8×` to `4.42×` did *not* come from squeezing micro-floors inside our single-stream TP=8 loop. It required end-to-end architectural replacements we never shipped: full-block fused NVRTC verify + prefill attention (`attn_srv` + `pfa`), stock `layernorm_sp` sequence parallelism + persistent big-M W4A16 MoE with direct NVLink pushes and dynamic CUDA-IPC guest experts, 8-node DFlash verify trees + mixed extend/verify, TileLang small-M GEMMs, and HiCache + shortest-prefill-first scheduling. (See [Part 1's Epilogue](./part1-technical-postmortem.md#epilogue-final-standings-27-rerun-us-vs-official-1-dongyunzou-and-the-agentx-reality-check) for the subsystem-by-subsystem breakdown.)

Second, `DongyunZou`'s open-source release and PR testing notes reveal the exact agentic workflow and verification gates behind `#1`, and how directly they map onto Section 7's invariants:

| What `#1` (`DongyunZou`) Practiced | How It Contrasts With Our MSOKC Pain | Invariant Validated (Section 7) |
|---|---|---|
| **Dedicated budgeted workflow runner ([`humanfia/humanize`](https://github.com/humanfia/humanize)) + kernel profiling/knowledge skills ([`NVlabs/kda`](https://github.com/NVlabs/kda): `KernelWiki` + `ncu-report-skill`)** driving Claude | We built ad-hoc prose rules in `CLAUDE.md` mid-flight, suffered 72K launch prefixes / 900K context bloat / budget drift, and ran `ncu` only 3 times in 30 days | **Invariants 2 & 3 (Unified Governance + Hardware-Grounded Whole-Gap Profiling)** |
| **Per-kernel FP64 + stock reference battery + `compute-sanitizer`** across batch sizes, context lengths, window edges, dispatch thresholds, chain/tree masks, skewed MoE routing, and guests on/off | Silent bugs (`>= 9` vs `>= 10`, ghost `RB` branch, zombie `MSOKC_PL=0`) slipped past 13-case smoke tests until late audits | **Invariants 4 & 6 (Machine-Typed Evidence & Faithful Two-Tier Evaluation)** |
| **3 cold starts with 0 inference-time kernel recompiles** + largest-first `cuBLASLt` pre-warm + `concurrent_prefill` & `513`/`512` input-logprob warmups + explicit **`_LOGPROB_PREFILL_TOKENS = 16384`** cap (`-1.91 GB` VRAM) | We certified `FLT` (`+3.2 GB` on uncapped input-logprob chunks) and `B8` (`TAPS + D2` allocator staircase) on single-load checks and 22-layer cut models | **Invariants 5 & 6 (Memory-Invariance, Warmup & 0-Recompile Gate)** |
| **Zero new CLI flags, strict Muse/SM90 fallback gating, clean upstreamable modularity** ([`sglang#52182`](https://github.com/sgl-project/sglang/pull/52182) & [`#52465`](https://github.com/sgl-project/sglang/pull/52465) merged into SGLang `main`) | Our 409 KB byte-budget ratchet accumulated unpruned small wins under daily scoreboard pressure instead of refactoring cleanly | **Invariant 7 + Upstreamability Constraint (Explore/Exploit Clean Architecture)** |

> **What raw-speed leader `#4` (`pjmullin3`, `4.5130×`) adds to the lesson:** `pjmullin3`'s PR `#1` pushed raw held-out speed `2.1%` higher via **atomic cut algebra** (`G1_N4 = G1_N3 - EXTPLAN1 + {6 named deltas}`), **500× component race soak tests**, a **formal 4-point lossless audit table**, and a **mandatory local 8×H200 pre-flight gate** (`480/480` token parity, `218/218` exact replies, `41/41` edge cases, `124,568 MiB` peak HBM, full TTFT ladder) -- reinforcing Invariants 4, 5, and 7. Taken together, the `#1` vs. `#4` maintainer review outcome delivers the sharpest systems lesson of the contest: **hard pre-flight gates and architectural ambition get you into the `4.4×–4.5×` tier, while clean, modular, upstreamable SGLang code is what wins maintainer review and lives on in `main`.**

### The AgentX Reality Check (and Post-Contest Follow-Up)
Paradigm's out-of-distribution SemiAnalysis **AgentX** sweep (`agentx.csv`, 1M-context sampled traces up to 128 concurrent sessions) added one final twist: `#1` `DongyunZou`'s contest PR OOM'd at boot (tuned for `--context-length 131072` / 32 requests), `#4` `pjmullin3` dropped from `4.51×` to **`1.22×`**, and our `maxgrev` build did not finish (`the server streamed no content`), while `notnitsuj` (**`2.94×`**) and `zhijian-liu` (**`2.88×`**) led the contest-PR sweep. Post-contest, decoupling memory trade-offs from context length and adding sampled verification paths in [`DongyunZou/muse-spark-h200-serving`](https://github.com/DongyunZou/muse-spark-h200-serving) jumped `#1`'s stack to **`4.20×–4.24×` on AgentX** (vs. `4.03×–4.13×` for `pjmullin3`'s follow-up). Even the sharpest in-distribution gate only certifies the workloads inside it -- which is why out-of-distribution streaming, sampling, and long-context sweeps belong in the pre-flight harness too.

In short: the gap between `#27` and `#1` wasn't mystery magic. It was **budgeted kernel-agent tooling (`humanize` + `KDA`), Explore-track architectural ambition, non-negotiable memory/warmup/correctness gates, and clean upstreamable SGLang engineering**. *(Want to chat about GPU-agent tooling or ML systems? **max@feanorlabs.com**.)*
