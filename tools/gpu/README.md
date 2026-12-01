# GPU tools

- `batch_pod.py`, `batch_runner.py`: one batch job on a fresh RunPod pod, over HTTPS only (below).
- `runpod_control.py`: the GraphQL helper. It reads the API key from `runpod.env` beside it, or from env
  `RUNPOD_API_KEY` when that file is absent (a cloud session), and never prints it.
- `runpod_lab_deadline.py`: the off-pod guard that stops a pod at a deadline.
- `lab_*.py`: the kernel track's ssh tools. This cloud session cannot use them: its network allows no ssh.
- `nebius_pod.py` (Nov 14): the Nebius AI Cloud twin of `vast_pod.py`: one job on a fresh 8x H200 VM, REST only, serial-log
  back-channel, verified delete; design, owner steps and costs in `research/2026-11-14/nebius.md`; `nebius_pod.py --help`.
- `aws_pod.py` (Nov 14): the AWS EC2 Spot twin: one job on a fresh 8x H200 `p5en.48xlarge` Spot instance, SigV4 with the standard
  library, console back-channel (`GetConsoleOutput`), no AWS credential on the instance, verified terminate; design, owner steps, IAM
  policy and costs in `research/2026-11-14/aws.md`; `aws_pod.py --help`. `pod_shared.py` holds what it shares with `nebius_pod.py`.
- `vast_pod.py`, `vast_runner.py`: one job on a fresh Vast.ai instance; `queue_pod.py`, `queue_runner.py`,
  `pod_queue.py`: a Vast queue pod for many jobs (both below; design and tests in `research/2026-11-13/vast.md`).

## batch_pod.py: run a job on a fresh pod, fetch the results, stop the pod

This machine reaches the internet only over HTTPS, so nothing here uses ssh or uploads files. The job's code
travels in the pod's env. The pod's start command decodes `batch_runner.py` and starts it. The runner checks
and unpacks the code, runs the job, and serves its results through RunPod's HTTPS proxy,
`https://POD-8765.proxy.runpod.net`. `batch_pod.py` fetches them, stops the pod and checks the stop took.

### The Patch M bench, one command

From the repo's top folder (one H200 SXM, community cloud, at most 50 minutes and $3.00):

```sh
python3 tools/gpu/batch_pod.py run --gpu h200 --count 1 --minutes 50 \
  --path serving/bench --path serving/patches --path serving/machine \
  --out results/batch/patch-m-h200-1 \
  --cmd 'bash serving/machine/setup.sh --level 1; cp -r /workspace/msokc-work/machine_record.json /workspace/msokc-work/logs "$JOB_OUT"/; python3 serving/bench/marlin_tile_ab.py --out "$JOB_OUT/smoke.json" --tokens 8,256 --rounds 2 --replays 5 && python3 serving/bench/marlin_tile_ab.py --out "$JOB_OUT/marlin_h200.json"'
```

One pod runs the machine checks, the short pass and the full bench, so the 16 GB image downloads once. The bench
exits with the full run's code. Add `--dry-run` to build, size and price the job and create nothing.
`results/batch/patch-m-h200-1/` then holds `marlin_h200.json`, `smoke.json`, `machine_record.json`, `logs/`,
`job.log` (the job's stdout and stderr), `runner_status.json`, and this tool's records in `batch_pod/`:
`plan.json`, `pod.json`, `status.json`, `summary.json` (the cost, every file's SHA-256, the stop check), and the
guard's `guard.json` and `guard.log`.

Later, Level 2 on 8× H200 (the time and the commands after setup are a sketch, not a plan):

```sh
python3 tools/gpu/batch_pod.py run --gpu h200 --count 8 --minutes 180 \
  --path serving/machine --path serving/level2 --path serving/harness --path serving/patches \
  --env-secret HF_TOKEN=RUNPOD_SECRET_hf_token --out results/batch/level2-1 \
  --cmd 'bash serving/machine/setup.sh --level 2 --server-smoke && ... level2.py runs with --out "$JOB_OUT/..."'
```

With 8 GPUs the pod asks for at least 1,300 GB of RAM (`--min-ram-gb`) and an 800 GB container disk
(`--disk-gb`) for the 543 GB of weights. The container disk is wiped at each stop, so each Level 2 pod fetches the
weights again.

### What it costs

Live prices, Nov 11, 22:50 UTC, per hour, plus about $0.014 for each 100 GB of container disk:

| | community | secure |
|---|---|---|
| 1× H200 SXM | $3.59 | $5.29 |
| 1× H100 SXM | $2.69 | $3.99 |
| 8× H200 SXM | $28.72 | $42.32 |

RunPod bills by the second from creation to the stop, image download included (the kernel track's 24 GB image
took 10 to 15 minutes on a fresh host; this one is 16 GB). The tool reads the price again before each run and
prints the cost at the end.

### What you set up

1. **A top-up.** The balance was $4.24 on Nov 11, at the $4 floor, so nothing can run. A run needs
   $4 + its minutes at the hourly rate, and RunPod itself wants an hour of credit to start a pod. The Patch M
   command above needs $7.00: top up at least $2.77, more to allow a retry. A 3-hour Level 2 run on community
   8× H200 needs about $91.
2. **For Level 2, the Hugging Face read token** as a RunPod secret named `hf_token`: Credentials, Secrets tab,
   Add Secret. The pod's env names it as `{{ RUNPOD_SECRET_hf_token }}` and RunPod fills it in on the pod, so the
   token never passes through this machine, the repo or a chat.

Nothing else: no ssh key, template or volume.

### Safety rules

- **Money.** It refuses to run under `MIN_BALANCE` ($4, imported from `lab_create.py`; never lower it), or when
  the run's minutes at the offer's price would take the balance under it. Also refused: more than $5.60 per
  GPU-hour, more than `--max-price`, fewer than 10 or more than 240 minutes. After creation it checks the pod's
  real rate again.
- **Three stops.** At `--minutes` after creation the runner stops its own pod with the pod-scoped key RunPod puts
  in every pod. The off-pod guard (`runpod_lab_deadline.py`, armed within seconds of creation) stops it at the
  same time, if this machine is still up. `batch_pod.py` stops it as soon as the files are in, and on any error
  or Ctrl-C after creation. The runner kills the job 1 to 5 minutes before the deadline to leave time for the
  download.
- **Stop check.** A stop counts only when RunPod shows `EXITED` with no runtime and the runner no longer answers
  through the proxy. If either fails, the tool exits 3, leaves the guard armed and says so: check the RunPod
  console at once. `batch_pod.py stop POD` repeats the stop and the check.
- **No volume.** Pods get a container disk only, which RunPod does not bill once the pod stops. Stopped pods stay
  in the account at no cost; delete them in the console when you like.
- **Secrets.** A random 32-byte job secret, made per job, lives in this process's memory and in the pod's env;
  every HTTP request needs it in header `X-Job-Secret`. No endpoint runs code or takes uploads; `/files/` serves
  only regular files under the job's output folder. `RUNPOD_API_KEY` never goes into the pod, a file or a log;
  printed text masks it and the job secret. `--env-secret` passes secret names only. The bundle refuses files
  whose names or text look like keys or tokens. The job does not see the runner's variables or the pod key.
- **GPUs.** It stops the pod unless the runner sees exactly `--count` GPUs of the asked type (`NVIDIA H200`, so
  never an H200 NVL; or `NVIDIA H100 80GB HBM3`).

### RunPod's limits (read and measured Nov 11)

- **One create request carries at most 102,400 bytes**, env included. Measured on `api.runpod.io/graphql`:
  102,400 bytes passed, 102,401 gave HTTP 500. REST v2 takes a 1 MiB body, but its schema says a create request
  "or the request it expands into" must fit in 102,400 bytes, so it does not lift the limit; REST v1 retires
  Nov 15. `batch_pod.py` sends at most 100,000 bytes, which leaves about 90 KB of base64 for the bundle after
  the runner. So name only the paths the job needs: the default, `serving/` and `tools/gpu/`, comes to 145 KB
  and is refused with a list of sizes. Measured request sizes: the Patch M command above 78.9 KB, the Level 2
  paths above 89.2 KB. The bundle is tar.xz, about 15% smaller than tar.gz on these files.
- At most 50 env variables per pod (docs: Pods, Environment variables). The docs give no size for one value, for
  all of them or for the start command. Linux caps one env string at 128 KiB; the tool cuts the bundle into
  values of 32,000 characters.
- At most 10 HTTP ports per pod (docs: Expose ports). Requests pass through Cloudflare, which closes one that
  takes over 100 seconds, so downloads go in 16 MiB ranges. Anyone can reach the proxy URL, so every request
  needs the job secret.
- Every pod carries `RUNPOD_POD_ID` and a pod-scoped `RUNPOD_API_KEY`, and comes with `runpodctl` (docs: Pods,
  Environment variables; Manage Pods: `runpodctl pod stop $RUNPOD_POD_ID`). Whether the judge's image gets
  `runpodctl` too is unseen; the runner falls back to the GraphQL `podStop` call with the same key.
  `/status` reports which way the pod can stop itself.

### Other commands

```sh
python3 tools/gpu/batch_pod.py status POD   # RunPod's view and the runner's /status (job secret read from the pod's env)
python3 tools/gpu/batch_pod.py stop POD     # stop, then check as above; exits 3 if the stop does not check out
python3 tools/gpu/batch_pod.py list         # every pod in the account and the balance
```

`run` exit codes: 0 the job exited 0, the files are in, the stop checked out; 1 any other end with the stop
checked; 2 refused before creating anything; 3 the stop did not check out; 4 RunPod created no pod (no
capacity, or it refused the request).

### Tests

```sh
python3 -m unittest discover -s tools/gpu/tests -v
```

59 tests in about 15 seconds, with no network or GPU. They cover the bundle (file choice, secret refusal,
chunking, request size, the start command decoding the runner); the runner's HTTP server on a local port (the
secret on every endpoint, path tricks, ranges, no uploads); the job (time limit, checksum, the job's env); the
pod's self-stop; the money rules; and the whole run against a fake RunPod with the real runner behind the
"proxy": create, poll, download, stop, plus wrong GPUs, a failed job, a stop that does not check out, no
capacity, an unclear creation reply and Ctrl-C during the create call.

## Vast.ai: one job, or a queue pod (added Nov 13)

The Vast twin of `batch_pod.py` uses the same bundle, money and download helpers. No port opens: the runner
serves on 127.0.0.1 behind a Cloudflare quick tunnel and prints its address, with an HMAC tag, to the container
log, which the tools read through Vast's logs API. Each instance destroys itself at its deadline; an off-instance
guard and a verified destroy (no record, not in the account list, tunnel silent) back that up. Vast refuses env
over 32 KB, so bundles stay small; send big files with `--upload`, and git-ignored gated files with
`--upload-ignored results/lab-inputs/FILE`.

```sh
python3 tools/gpu/vast_pod.py offers --count 8                     # the market, and what the filters reject
python3 tools/gpu/vast_pod.py run --gpu h200 --minutes 20 --max-price 6 --out DIR --cmd '...' [--dry-run]
python3 tools/gpu/vast_pod.py list                                 # every instance and the credit; marks those with no job record
python3 tools/gpu/vast_pod.py attach --all                         # after a restart: finish each dead run (see serving/RUNBOOK.md)
```

A queue pod stays up for N minutes and runs agents' jobs one at a time. The operator starts and stops it (needs
`VAST_API_KEY`); agents submit with `pod_queue.py`, which needs no key and cannot create, extend or destroy a pod.

```sh
python3 tools/gpu/queue_pod.py start --name lab1 --gpu h200 --minutes 180 --max-price 6.1 [--dry-run]   # stays up
python3 tools/gpu/pod_queue.py submit --pod lab1 --minutes 2 --out DIR --cmd '...' [--path P] [--upload F] [--keep-sglang]
python3 tools/gpu/pod_queue.py list --pod lab1
python3 tools/gpu/queue_pod.py stop --name lab1
python3 tools/gpu/pod_queue.py fetch --pod lab1 --job j0001 --out DIR     # a finished job's files, after a dead submit
python3 tools/gpu/queue_pod.py adopt --name lab1                          # a pod whose controller died
```

Each job gets its own folder and limit; `$KEEP` (`/workspace/keep`) outlives jobs; `/sgl-workspace/sglang` is put
back as the image ships it before each job unless `--keep-sglang`. Jobs that would end past the pod's deadline are
refused. `results/queue/NAME/queue.log` holds one line per job, `results/queue/NAME/spend.md` the pod's spend
line. Tests: `tools/gpu/tests/test_vast_pod.py` and `test_queue.py` (138 in all with batch_pod's, about 70 s; `test_attach.py` adds 41 for the job records, `attach`, `fetch`, `adopt`).
