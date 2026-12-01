# Serving Track harness

Tools for our private copy of the Serving Track judge. They need only Python 3
and its standard library. None starts a GPU server. Run every command from this
folder (`serving/harness/`).

The judge serves the model with SGLang on 8 H200 GPUs and runs multi-turn
coding conversations at 1, 4, 16 and 32 users. Each request returns exactly
220 tokens. We score tokens per second per GPU at stock's tokens per second per
user. Time to first token may be at most twice stock's. Outputs must agree with
stock nearly as well as stock agrees with itself.

## rule_gate.py: check a patch against the rules

    python3 rule_gate.py ../patch_A.diff

It fetches the live rules from `https://openkernelchallenge.dev/api/v1/serving`.
If the fetch fails, it reads `rules_cache.json` and prints `rules source: CACHE`
with the reason. A good fetch refreshes the cache. Look at the first line of
output to see which source it used. Flags: `--offline`, `--rules-file FILE`.

It fails on: a path outside `python/sglang/` or inside a forbidden prefix; a
suffix not allowed; a patch over the size limit; an added line over the length
limit; a forbidden word; a rename, copy, mode change or binary patch; and
encoded or packed code (long base64 or hex runs, base64, zlib, lzma or bz2
decoding, marshal). Each failure prints `FAIL file:line: reason`. Exit 0 passes,
1 fails, 2 means the file could not be read.

## expdb.py: experiment log

`experiments.jsonl` is the record, one JSON object per attempt, append only.
Queries build a throwaway SQLite index from it in memory.

    python3 expdb.py add attempt.json          # or: ... add < attempt.json
    python3 expdb.py list
    python3 expdb.py show E0007
    python3 expdb.py query --lane experts --verdict drop --text marlin --since 2026-11-10
    python3 expdb.py best                      # best kept record per lane and overall
    python3 expdb.py failed                    # one line per dropped idea, for agent briefs

Fields: `id` (set for you as E0001, E0002, ...), `time` (UTC, set for you),
`lane`, `description`, `patch_sha256`, `parent`, `git_commit`, `node`,
`metrics` (keys `c1`, `c4`, `c16`, `c32`, each with `tokens_per_s_per_gpu`,
`tokens_per_s_per_user`, `ttft_p50`, `ttft_p90`, `agreement`, `requests`),
`noise` (placebo spread, free form), `verdict` (`keep`, `drop`, `broken`),
`notes`, and optional `score`. `best` ranks kept records by `score`, or by mean
`tokens_per_s_per_gpu` over their loads if `score` is absent. The `metrics`
object from a loadgen file can go straight into a record.

## workload.py: stand-in conversations

    python3 workload.py --out convs.json --seed 1 --conversations 8 --turns 12

A made-up workload shaped like agentic coding sessions: a long system prompt
with tool descriptions, then turns of code and tool output. Context grows by
thousands of tokens a turn. It is not the judge's data; replace it when we have
better. Sizes are in rough tokens (4 characters each).

## loadgen.py: drive a server

    python3 loadgen.py convs.json --url http://localhost:30000 \
        --concurrency 1,4,16,32 --out stock1.json

Each load runs `c * 2` conversations on `c` slots (change with `--per-slot`),
turn by turn. Each request asks for 220 tokens with `ignore_eos`, temperature
0, streaming. `--endpoint generate` uses SGLang's `/generate` and records token
ids (its prompt is plain text with no chat template). The output file holds
`metrics` per load in the expdb field names, and every request under `runs`
(time to first token, time per token, total time, token count, text, token ids).

Tokens per second per user is the mean of 1 / (time per output token). Tokens
per second per GPU is output tokens / wall time / `--gpu-count` (default 8).
`wrong_token_count` and `errors` in each load must be 0.

To compare two servers fairly, run the second with `--history-from stock1.json`
so both see the same prompts.

## agreement.py: compare two runs

    python3 agreement.py compare stock1.json candidate.json
    python3 agreement.py check --stock1 stock1.json --stock2 stock2.json --candidate cand.json

`compare` prints exact-match rate and where outputs first differ. `check`
compares candidate against stock with stock against stock, and exits 0 only if
the candidate agrees nearly as well at every load (exact-match rate and mean
agreeing prefix each at most `--tol`, default 0.05, below the stock baseline).
That test is our guess at the judge's; its real test is unknown.

## Tests

    python3 -m unittest

The tests start a mock streaming server on localhost. They take about 15 seconds.
