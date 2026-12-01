# Patch notes: Muse Spark serving on 8 x H200 (team maxgrev)

File `patch_N3uFAT2cD60TdCeNfPr2LMScPTdD3YM4R4S.diff`, 409,432 bytes, sha256 `5c6e3ccd30bfbc5ca5c72e4dd6803a88475860c8bcb21723b7624fa42a35a29f`. It touches 42 files under `python/sglang` (18 new, 24 changed). Tags in brackets below appear in the code comments, so you can search for them.

The patch speeds up prefill and speculative decode on H200. It changes where tensors live between layers, which kernel runs each multiply, which GPU computes which expert rows, and which rows a step computes at all. It does not change weights, precision, or which keys are attended.

## What stays as in stock

- Weights. NVFP4 experts keep their codes and block scales; BF16 weights stay BF16. A layer whose scale bytes our decode cannot read exactly keeps stock's Marlin path.
- Activations are BF16 wherever stock keeps BF16. Only the query, the attention probabilities and the KV cache are E4M3, as in stock's FA3 path. No FP8 activation enters an expert or dense multiply.
- The KV cache is FP8. K and V of every layer are written for every prompt row.
- Sums accumulate in FP32. No QK^T or P.V sum is in FP16. No split partial is held in BF16 or FP16.
- Every key a query may see is attended.
- Our attention kernels keep FA3's formulation: `ex2.approx`, round-to-nearest E4M3 for P, the row sum of P before rounding, the running max on every tile. None of the FP8 attention changes discussed in the challenge Slack on Nov 19-20 is in this file.
- A verify step commits a draft token only where it equals the target's own first choice, at a row that ran all its experts.

## What changes

| Part | What it does | Why it is the same computation |
|---|---|---|
| Expert kernels (grouped MoE, decode MoE, BX) | On SM90 the NVFP4 experts run in our kernels in place of Marlin. | Same codes and scales, BF16 inputs, FP32 sums. Only the order of FP32 additions inside a GEMM differs. |
| Attention kernels (VJA, VA2) | Prefill attention on full layers and 8-row verify attention run in our kernels. Other shapes use FA3. | QK^T and P.V on E4M3 with FP32 sums; FP32 softmax; split partials kept and joined in FP32. |
| Sequence-split prefill (T1, CE, OPF) | From 2,304 rows each GPU keeps 1/8 of the rows between collectives. Each GPU holds the whole o_proj weight for layers 0-59. | Gathers copy bytes. Cross-GPU sums are FP32 with one rounding, where stock's NCCL sum rounds to BF16 at each hop. |
| Expert sums through the switch (M4) | For a 16,384-row chunk, each GPU sums the eight GPUs' expert partials with stock's own `reduce_scatter_pull` kernel, in four bands that run beside the unpooler GEMM. | FP32 sum, one rounding. Each GPU's BF16 partial is the one stock writes today; M4 adds none. |
| Run-time expert copies (REPRT) | A GPU holds copies of a few busy experts owned elsewhere and computes some of their prefill rows. Copies are picked from the run's own routing counts, in at most three rounds. | Same weight bytes, checked by a sum after each transfer. Only which GPU's partial a term joins changes. |
| Decode on copies (D3Y) | In a call of at most 256 rows, a routed expert may run on a GPU that holds its copy, when its owner is busier. | Each (row, expert) term runs once, on equal bytes. Every GPU makes the same choice from the step's routes and the copy table. |
| Last-layer tail (FLT, FLA, FLT2) | At prefill, the last layer from its attention on runs only for the rows whose logits are read. A batch that reads other rows (input log probabilities) runs every row. | K and V are still written for all rows. A guard decides, and the code raises if the rule fails. |
| Merged step (D2) | A prefill batch that finishes its prompts carries the running decode batch's verify step in the same forward. | Nothing is skipped. The target accepts or refuses every verify row as before. |
| Prompt lookup (PL, PL4, PL5) | Fills draft slots from the request's own earlier tokens when its last tokens recur. Where several earlier passages match, it scores up a continuation whose next two tokens other matches share and scores down one that stands alone, and it takes the lookup's pick over the drafter's when that pick scores more than 1.25 under the drafter's own score, where the bar was 1.5 (PL5). | It changes what is proposed, never what is accepted. |
| Narrow verify cut (NARB) | A request keeps `max(5, 1 + n)` of its 8 verify rows, where n counts the leading drafts whose running product of the drafter's own confidence stays at or above 0.20 (the lookup can raise it). Rows past the cut skip expert work. | The accept stops at the cut, so no token past it is committed; those rows are drafted again in the next step. The width follows the request's own drafter scores, never the load. |
| Drafter KV and taps (DKS, TAPS, TAPC, MEMT) | The drafter's KV sits in the target's sliding-window slots. Drafter taps stay on each GPU's own rows and are gathered in place. | The same bytes, stored elsewhere. |
| Prefill delayer (PD0) | Under plain TP the delayer gets rank 0's six numbers by one broadcast. Stock all-gathers a row from every rank and reads only rank 0's. | The same decisions, pass by pass. |
| Greedy accept (TPS) | The greedy accept no longer broadcasts the top-1 tokens from rank 0. | Every rank already holds the same tensor at that point. |
| Router and small GEMM | Decode and verify projections with few rows run in our small-GEMM kernel; a router kernel serves 9 to 256 rows (stock's router below 9). The router groups a call's tokens into tiles of 32, 64 or 96 by the call's row count, so one weight tile load feeds one, two or three 32-token halves. | BF16 `wgmma`, FP32 sums, cluster partials added in rank order. Each half runs the same instructions and sums in every shape: the logits and routes are bit-identical to the 32-token shape at every row count. |
| Host side | Result events block. The request check takes a shortcut for a plain list of ints. In the host-memory cache tier, the radix cache's small MIN agreements between GPUs (at most 64 CPU ints) run as gather, local MIN, broadcast, and host-pool indices go to the GPU from pinned memory. | No model computation. The tier holds and returns the same KV bytes. |

Most parts have an environment switch that turns them off (`MSOKC_M4`, `MSOKC_D3Y`, `MSOKC_NARROW`, `MSOKC_D2`, `MSOKC_FLT`, `MSOKC_PL5` and others). All default to on, and the judge runs the defaults.

## Where the last bits can differ from stock

- The order of FP32 additions inside a GEMM or an attention split.
- Cross-GPU sums that round once in FP32 where stock rounds in BF16 at each hop (collectives, o_proj, M4).
- The grouping of expert terms across GPUs (REPRT in prefill, D3Y in small calls). The copies depend on earlier requests, and with D3Y the grouping also depends on which requests share a step. So a request's last bits can move with what the server served before it and beside it.
- The expert kernel does not add in one fixed order from run to run.

Greedy text can therefore differ from stock's where two candidates are nearly tied.

## Work a step skips

- The last layer at prefill, for rows whose logits nothing reads (FLT, FLA).
- Expert work for verify rows past the narrow cut (NARB). Attention, dense layers and norms still run on every row.
- A scatter block for a token with no route on this GPU.

Nothing reads any of these results. Everything else runs for every row.

## Launch flags

We send a flags file with the run. Every flag in it is a stock SGLang option.

- The host-memory cache tier stays on, as in the judge's base line (`--enable-hierarchical-cache` and `--hicache-size` untouched). The file adds `--hicache-mem-layout layer_first`, a layout of the host pool.
- `--disable-cuda-graph-padding`: stock captures a decode graph for every batch size from 1 to 32, so no batch is padded up to a larger graph.
- `--mem-fraction-static 0.832`, `--swa-full-tokens-ratio 0.12`, and scheduler options: `--prefill-decode-interval 16`, `--prefill-decode-interval-min-bs 24`, `--min-free-slots-delay 10`, `--enable-prefill-delayer`, `--prefill-delayer-queue-min-ratio 0.5`, `--prefill-max-requests 12`, `--prefill-delayer-max-delay-ms 100`, `--sleep-on-idle`.

## What we tested, and what we did not

- Each part has CPU tests that drive its real call site, several on 8 ranks. For example: M4 20 checks, D3Y 13, PD0 18 against stock's delayer pass by pass.
- The judge's checks of Nov 20. This file served 32 users with every test passing (check `75b48308d2184330`). A sibling of it (the same parts, without our two changes in the tier's files, launched with the tier off) served 16 users with every test passing (check `e92495f62fa64fb0`) and then lost its cache at 32 users (check `34114dd1208444ef`: with the tier off an evicted prefix is prefilled again). So this file keeps the tier on.
- Before that, this file without the router's tile shapes and PL5 served 1, 4, 16 and 32 users on 8 x H100 with a 22-layer cut of the model, with the tier off. The router shapes touch one kernel whose output is bit-identical; PL5 changes only which drafts are proposed.
- M4's sum on 8 real GPUs: of 67,108,864 sums per seed, at most one differs from the FP32 rank-order sum, by 1 ulp. A fill whose sums are exact in any order came back exact on every rank.
- D3Y's kernel was built and checked on one H200. The router's tile shapes were compared with the 32-token shape on one H200 at every row count from 9 to 256: 0 differing elements, also with graphs for 48 row counts held at once as the server holds them; a memory checker reported 0 errors.
- PL5 was built by the real Triton compiler on one H200. Its picks equal a CPU reference on recorded steps at 1, 4, 16 and 32 requests; with its switch off the lookup's output is bit-equal to the previous file's; no kernel compiles again after warm-up over 320 calls at batch sizes 1 to 32.
- Not tested: this file has no check of its own at 1, 4 or 16 users. M4, D3Y, TPS, PL5 and the router shapes first ran with the tier on in the 32-user check above. Its memory reading there was 4.5 GB under stock, at one load; the scored run itself, over four loads, read 0.6 GB over stock (limit 2.0). We have not placed where the difference comes from.

## Where we rely on our own reading of the rules

- REPRT picks copies in up to three rounds during serving. The Nov 17 answer we rely on names one exchange.
- D2 and the narrow cut apply only to all-greedy batches, since only greedy output is defined bit for bit. Every other batch takes stock's path.
- M4 runs only on forwards of exactly 16,384 rows. That is the chunk size, a launch flag, not a prompt length.
- The router picks its tile shape from the row count of the call, by what timed fastest on an H200: 32-token tiles with all eight weight loads issued up front at 9-32 rows, 32-token tiles at 33-103, 64-token tiles at 104-192, and 96-token tiles at 193-256. Every shape gives bit-identical logits and routes at every row count from 9 to 256, so the choice changes speed and nothing else. The rule is `rr_launch` in `muse_spark_router.cu`.
- No organizer answer names M4, D3Y, D2, PD0 or TPS. Each keeps stock's precision and FP32 accumulation and changes only the order of a sum, the grouping of terms, or host-side messages.
- With PD0, if ranks ever disagreed on whether the delayer was called in a pass, the server would stop. We found no rank-local input to that decision.

Answers we rely on, from the challenge Slack: Nov 11 (a kernel that keeps stock's precision and differs only in summation order is lossless), Nov 14 (expert copies picked from the run's own counts are fine; the prompt lookup is OK), Nov 14-15 (a step may verify fewer than 8 rows when the drafter's own scores say so, never by load), Nov 15-16 (the last layer's tail may run only on logit rows if the rule is general and provable; another tile, split or reduction order with FP32 accumulation is fine), Nov 17 (whole-expert moves that shift outputs by about 2 BF16 ulp are fine), Nov 18 (another team asked about `--chunked-prefill-size`, a free flag that changes the derived CUDA graph settings: it passes).

## Licences

New files carry a copyright and licence line. Each changed stock file carries a "Modified by team maxgrev" line. Kernels adapted from public Open Kernel Challenge submissions name their source and licence in the header. The MIT permission text is reproduced in `muse_spark_router.cu` and `muse_spark_small_gemm.cu`; `muse_spark_decode_moe.cu` and `muse_spark_grouped_moe.cu` cite the MIT licence of rohanarun/Auto-research-agent by name with its copyright line. We shortened comments in about 30 files to fit the size limit and removed no licence, copyright or attribution line.

We can send a longer account with the file and line behind each statement.
