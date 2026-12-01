# Level 2: the whole model, the judge's way

`level2.py` runs stock SGLang or one patch on one 8×H200 SXM node the way the judge does, and compares the two.
It takes the judge's flags, env and loads from the live contest API (`judge_api_cache.json` when the site does not
answer), applies the patch to a clean tree at the judge's commit, starts the server from that tree, drives it with
SGLang's own multi-turn benchmark, and stops it. Then `report` lines a candidate up against stock.

Set up the machine first with `../machine/setup.sh --level 2`: it checks the GPUs, downloads both models into the
HF cache and clones SGLang at the judge's commit. Run everything below with the image's Python, from this folder.

## A first comparison

    WORK=/workspace/work
    python3 make_trace.py synthetic --out $WORK/trace.json
    python3 level2.py run --stock --sglang-src $WORK/sglang --tree $WORK/trees/stock \
        --out $WORK/runs/stock-1 --trace $WORK/trace.json --rungs judge
    python3 level2.py run --tree $WORK/trees/stock \
        --out $WORK/runs/stock-2 --trace $WORK/trace.json --rungs judge
    python3 level2.py run --patch ../patches/patch_M.diff --sglang-src $WORK/sglang \
        --tree $WORK/trees/patch_M --out $WORK/runs/patch_M-1 --trace $WORK/trace.json --rungs judge
    python3 level2.py report --stock $WORK/runs/stock-1 --stock2 $WORK/runs/stock-2 \
        --cand $WORK/runs/patch_M-1 --lane experts --description "Patch M: Marlin tile height under EP" \
        --record $WORK/runs/patch_M-1/record.json
    python3 ../harness/expdb.py add $WORK/runs/patch_M-1/record.json

The second stock run starts a fresh server from the same tree: the gap between the two stock runs is the noise a
gain must beat, and their agreement is the bar the candidate's agreement must reach. Run all three on one node;
the same build moves several percent between nodes. RAM matters too: the judge's `--hicache-size 160` gives each
GPU 160 GB of host cache, so the server will not start with less than about 1.29 TB of free RAM, and needs about
1.6 TB with the drafter's pool (`../../research/2026-11-08/machine-findings.md`). `run.json` records RAM, and
`server_info.json` the server's settings.

## Commands

| Command | Does |
|---|---|
| `prepare --sglang-src CLONE --tree DIR [--patch FILE]` | `git worktree` of the judge's commit; runs the rule gate, then `git apply` |
| `serve --tree DIR --out RUN` | starts the server from the tree, waits for `/health` and one `/health_generate`, holds until Ctrl-C, then stops it |
| `bench --url URL --out RUN --trace FILE --rungs R` | benchmarks a running server |
| `run --tree DIR --out RUN --trace FILE --rungs R [--patch FILE \| --stock]` | `prepare` (with `--patch` or `--stock`), `serve`, `bench`, stop |
| `report --stock RUN --cand RUN [--stock2 RUN] [--record FILE]` | per-load numbers, agreement, rules, score estimate, verdict, expdb record |

`--rungs`: `judge` (1, 4 and 16 users with 3 reps of 2 conversations each, 32 users with 1 rep of 1: the scored
run), `check` or `check:N` (a free daily check at N = 1, 4, 16 or 32 users, planned as the judge plans it; 16 by
default), or a list such as
`16:1:1,32:1:1` (users, reps, conversations per user). Pass extra benchmark flags with `--bench-arg="--flag value"`
(with `=`, since the value starts with a dash).

To try many patches cheaply, start one server per tree with `serve`, and run `bench` from a second shell as often
as needed.

**Launch flags.** Since Nov 11 a submission may add, change or drop the judge's launch flags. `--flags FILE` takes
them as the API does, a JSON object: `{"--chunked-prefill-size": "8192", "--enable-mixed-chunk": "",
"--enable-hierarchical-cache": null}` (a value sets or adds, `""` adds a switch, `null` drops one of the judge's).
The runner refuses any flag the API's `launch_flags.denied` names, as the API's 422 would, and records the flags in
`run.json`.

## What it measures

- Tokens per second per GPU: output tokens over the benchmark's wall time, over 8.
- Tokens per second per user: the mean over requests of 1 / (time per output token). The benchmark keeps no
  per-request end time, so time per token is (last content chunk − first) / 219.
- First-token time: median and p90 per load.
- Agreement: `../harness/agreement.py` on the replies, paired by conversation and turn, in characters. A reply
  feeds the next turn's prompt, so after a conversation splits, its later turns differ too.
- Score estimate: at each load, the candidate's throughput at stock's interactivity (read off the candidate's
  four points, linear in log-log, extended past the ends) over stock's throughput; then the geometric mean over the
  loads, so stock scores 1.00. That is the judge's formula as `llms.txt` states it (Nov 11); how the judge reads
  the candidate's curve between loads is our guess. A load whose first-token time exceeds twice stock's (median or
  p90) counts as no gain. **The agreement test is our guess at the judge's.**
- Verdict: `broken` on any error, wrong reply length, failed rep, agreement shortfall or first-token breach;
  `keep` if the estimate beats both 2% and twice the worst stock noise; otherwise `drop`.

Each rep starts with one warm-up conversation, then `--flush-cache` empties the prefix cache, as SGLang's CI
does. Whether the judge warms up or flushes is unknown; `--warmup 0` and `--no-flush` change it.

## Run folder

`run.json` (tree and patch hash, server command, env names, node and GPU topology, start, ready and stop times,
GPU processes left after the stop), `server.log`, `server_info.json`, `gpu_samples.csv` (clocks, power, heat every
5 s), `bench/cC_rR.jsonl` and `.log` (SGLang's own result and output), `summary.json`, and `runs_rR.json` (rep R's
requests in loadgen's format).

## Time and cost (estimates, to replace with measured values)

Loading 533 GB of weights and capturing CUDA graphs: about 10 to 20 minutes per server start. The `judge` rungs on
the synthetic trace: about 15 minutes. One stock-stock-candidate set: about 75 to 100 minutes, so roughly
$50 to $70 at $40 an hour. The `check` rungs take about a fifth of that.

## Limits

- The synthetic trace (`make_trace.py synthetic`) has the judge's shape, not its text. DFlash's speed depends on
  how well the drafter guesses the text, so real coding sessions (`make_trace.py chat`) predict the judge better.
- `--server-arg` and `--server-env` exist for private tests. The judge's flags and env are fixed; a patch can
  change only code under `python/sglang/`.
- The server imports SGLang from the tree: the launcher puts the tree first on `sys.path` (an editable install's
  `.pth` file can beat `PYTHONPATH` alone), and spawned workers copy that path. `run.json` records the path a test
  import found, and the run stops if it is not the tree. The prebuilt `sgl-kernel` comes from the image, as on the
  judge.

## The first booking (session A)

`session_a.sh` runs the first whole-model booking as one batch job of `../../tools/gpu/batch_pod.py`. On the 8×H200
pod, inside the judge's image, it sets up the machine (`../machine/setup.sh --level 2 --weights`), writes the trace
(`make_trace.py synthetic`) and hands over to `session.py`. That runs the arms below in order, each on its own server
through `level2.py run`, and after each one `level2.py report` against S1, with S2 as `--stock2`.

| # | Arm | Tree | Flags after `../flags/diag.json` | Rungs |
|---|---|---|---|---|
| 1 | S1 | stock, made fresh | none | `judge` |
| 2 | S2 | stock | none | `judge` |
| 3 | patch_M2 | `../patches/patch_M2.diff` | none | ladder |
| 4 | capture, with `CAPTURE_ROUTES=1` | stock | `--enable-return-routed-experts`, no host cache | 8 conversations × 4 turns |
| 5 | set1 | stock | `set1_graphs_mixed.json` | ladder |
| 6 | set2 | stock | `set2_prefill_allreduce.json` | ladder |
| 7 | set3 | stock | `set3_width6.json` or `set3_width10.json`, or no boot | ladder |
| 8 | MM2 | `../patches/patch_MM2.diff` | none | ladder |

The order follows the Nov 12 H200 bench (`../../research/2026-11-12/patch-m-h200.md`): Patch M2 won at every size
and routing, so it runs right after stock; Patch M swung 0.46× to 1.87× with the routing, so the route capture that
decides it comes next, and M alone runs on the one-GPU bench with the captured ids, not here.

The ladder is `1:1:2,4:1:1,16:1:1,32:1:1`. The arms run in order of value, so a short booking loses the least
useful. Weights go to `/workspace/hf` and work to `/workspace/msokc-work` (`$WORK`, with the trace in
`$WORK/trace.json`), on the pod's 800 GB disk.

- **Set 3** applies `../../research/2026-11-11/flag-candidates.md` §3.5 to S1's accept lengths, the `accept_length`
  of each rep in `summary.json` (the benchmark's `--flush-cache` resets SGLang's count, so each value covers its own
  rep): width 6 if the median at 16 and 32 users is 3.2 or less; else width 10 if the median at 1 user is 4.5 or
  more; else no boot. When both hold it takes 6, the larger gain. Without S1 data it reads S2.
- **Time.** The job gets the pod's `--minutes` less the image pull and the runner's 5-minute margin. `session.py`
  takes that limit from `SESSION_DEADLINE` (epoch seconds) if set; else from the container's start env,
  `MSOKC_DEADLINE` less `MSOKC_MARGIN` in `/proc/1/environ` (the runner keeps both out of the job's env; session.py
  keeps no other value from there); else it allows 200 minutes from the job's start. It aims to end 2 minutes early.
  Before each arm it estimates the arm's time from the arms run so far: time outside the benchmark (tree, server
  start and stop, report) from the last two arms, and seconds per conversation per user slot at each load from
  every finished rep, plus 10% and 2 minutes. Until arms measure them it guesses: 63 minutes for S1, then about
  31 for a ladder arm and 34 for a patch arm. When an arm does not fit, it and every later arm are skipped with the
  reason, and the job ends early, so the pod stops sooner. An arm gets SIGINT 4 minutes before the end, or (after
  the first arm) at twice its estimate: `level2.py` then stops its server and writes what it has, and SIGKILL
  follows 4 minutes later. setup.sh gets a time limit that leaves S1 its estimate (150 minutes if session.py cannot
  tell).
- **Failures.** A failed arm does not stop the next. If neither S1 nor S2 gives data, the later arms have nothing to
  compare with and are skipped; if only S1 fails, S2 stands in as stock. Before each arm `session.py` kills leftover
  SGLang processes and waits until every GPU holds under 2 GiB. At its limit the runner sends the job SIGTERM:
  `session.py` then stops the running arm and saves `session.json` and that arm's files within the runner's
  15 seconds.
- **Secrets.** Nothing here reads `HF_TOKEN`: setup.sh hands it to checks.py, which keeps it out of output and files,
  and `session_a.sh` unsets it before the arms. Text logs copied to `$JOB_OUT` pass a filter that masks anything
  shaped like a Hugging Face or RunPod key.

**Outputs**, all under `$JOB_OUT`, which batch_pod.py downloads:

- `session.json`: the arm order, the end time and its source, setup's exit code and minutes, the set 3 choice, and
  per arm the status (`ok`, `partial`, `failed`, `cut`, `killed` or `skipped`), the reason, the estimate and its
  basis, start, end, minutes, server ready time, the command, GPU memory before it, per-load medians with accept
  lengths, and the report's verdict.
- `runs/ARM/`: the run folder, with `server.log.tail` (the last 200 lines) in place of the server log, which stays on
  the pod in `$WORK/session_a/ARM/`; `level2.log` holds level2.py's own output.
- `reports/ARM.json` (the whole report), `ARM.record.json` (for `../harness/expdb.py add`) and `ARM.txt` (the
  printed table), for every arm but S1. S2's report is stock against stock: its estimate is the noise.
- `setup/`: `machine_record.json` and the setup log.
- `routes/`, from the capture: `decode_layerNN.pt` and `prefill_layerNN.pt` for four MoE layers from the first to
  the last, each `{"topk_ids": int32 [N, 8]}` of global expert ids, the format `../bench/marlin_tile_ab.py
  --routing-file` reads. Decode rows are the output tokens, 8 from each request in turn, so the first 8k rows are
  what one verify step holds at k users; prefill rows are the last 1,024 prompt tokens of each turn, in order. Rows
  the bench would refuse (an id out of range, or one expert twice) are dropped and counted.
  `decode_all_layers.pt` keeps every layer as it came (`topk_ids_by_layer`, int16 [N, layers, 8]), and
  `routes_summary.json` gives each request's token counts and, per layer, the routes per expert and each GPU's share.

`capture_routes.py` asks for routes through SGLang `297e54fd`'s own switch, `--enable-return-routed-experts`
(`srt/arg_groups/fields/exec_.py:158`; the API's deny-list allows it), and the request fields `return_routed_experts`
and `routed_experts_start_len`. The answer, `meta_info["routed_experts"]`, is base64 int32 [prompt + output − 1 −
start, layers, 8] (`srt/state_capturer/base.py`, `get_topk`), and Muse records its router's global ids
(`srt/models/muse_spark.py:851-859`). Its server drops the judge's host cache: routes do not depend on it, and SGLang
pins a route buffer for every KV slot (62 layers × 8 ids, about 5 to 6 GB per GPU by our estimate) that would
compete with it for RAM. Run it by hand against a server that has the switch with
`python3 capture_routes.py capture --url URL --trace TRACE --routes DIR`.

**The command**, from the repo's top folder:

```sh
python3 tools/gpu/batch_pod.py run --gpu h200 --count 8 --minutes 230 --disk-gb 800 --min-ram-gb 1600 \
  --path serving/machine --path serving/level2 \
  --path serving/harness/agreement.py --path serving/harness/rule_gate.py \
  --path serving/harness/workload.py --path serving/harness/rules_cache.json \
  --path serving/patches/patch_M2.diff --path serving/patches/patch_MM2.diff \
  --path serving/flags/diag.json --path serving/flags/set1_graphs_mixed.json \
  --path serving/flags/set2_prefill_allreduce.json \
  --path serving/flags/set3_width6.json --path serving/flags/set3_width10.json \
  --env-secret HF_TOKEN=RUNPOD_SECRET_hf_token --out results/batch/level2-session-a \
  --cmd 'CAPTURE_ROUTES=1 bash serving/level2/session_a.sh'
```

Without `CAPTURE_ROUTES=1` the capture stays out. `--min-ram-gb 1600`, not the tool's 1,300 default: the judge's
160 GB host cache per GPU plus the drafter's pool need about 1.6 TB of free RAM
(`../../research/2026-11-08/machine-findings.md`, item 8). Run it with `--dry-run` first. On Nov 12 at 01:36 UTC the dry run
built a create request of 98,711 bytes (batch_pod.py sends at most 100,000; RunPod refuses more than 102,400) and
priced 8× H200 community at $28.83 an hour with the disk, $110.51 for 230 minutes. It refused: the balance was
$52.76, so the run needs a top-up of at least $61.76. RunPod also listed no on-demand 8× H200 offer at that moment.

The command names files, not whole folders: the five `serving/` folders in full make a 105,771-byte request. It
leaves out `harness/expdb.py`, `harness/loadgen.py`, `patches/patch_M.diff` and flag sets 2b, 4, 4b, 5 and 5b,
which the job never reads; batch_pod.py never bundles `tests/` or `.md` files. About 1.3 KB of room is left, so an
edit that grows a bundled file may need another cut.

Not settled:

- **RAM.** 1.6 TB is our estimate, not a measured need: setup.sh's `hw` step passes with 1,290.7 GB free, and the
  drafter's pool adds an unmeasured share (`../machine/README.md`). If no offer has 1.6 TB, `--min-ram-gb 1300`
  books a smaller node at the risk that S1 and S2 fail to start and the job ends early; S1's log then gives the
  real figure.
- **The time model** is a guess until S1 runs. `session.json` keeps each arm's estimate beside its real minutes, to
  set better guesses for the next booking.
- **Routes** have met only a fake server. In the first real answers, `rows` against `rows_expected` in
  `routes_summary.json` shows whether Muse's verify steps fill SGLang's route buffer the way `get_topk` reads it.

## Tests

    python3 -m unittest discover -s tests

A fake benchmark and a fake server stand in for SGLang, so the tests need no GPU. One test reads a trace with
SGLang's real loader from `/tmp/sglang-297e54fd` (the judge's base since Nov 10) or `/tmp/sglang-a55ab7d5`, when one exists.

`test_session.py` and `test_capture_routes.py` cover session A with `tests/fake_level2.py` and
`tests/fake_capture_server.py`: the arm order, the set 3 rule, the time model and the skips it causes, a failed arm,
no stock data, the cut at an arm's limit, SIGTERM, `session_a.sh` with a stand-in setup.sh (the token never shows),
route decoding and the files the capture writes, and the real level2.py and capture_routes.py behind session.py on
a fake SGLang tree. All 46 tests take about 50 seconds, of which that last test takes 28.

## Two gaps against the judge's load (found Nov 14)

- `make_trace.py synthetic` makes 12 turns of a 6,000-token system prompt and 3,000-token turns. The judge's shape is
  13 turns, a 74,160-token first turn and 753 new tokens a turn (`../patches/runs/patch_D5GSznR2T1.6b003ad54ac64013.json`).
  `../lab/lab_trace.py` sizes the trace to that shape with the model's own tokenizer; use it for any load that stands for the judge's.
- The benchmark sends `temperature: 0.0` unless told otherwise (`sglang/benchmark/serving.py`, the chat function, at 297e54fd).
  The judge's server log shows its requests use the model's defaults: temperature 1.0, top-k 64, top-p 1. Pass
  `--bench-arg='--extra-request-body={"temperature": 1.0, "top_k": 64, "top_p": 1.0}'` to match. Session B does this.

