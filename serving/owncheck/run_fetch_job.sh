#!/usr/bin/env bash
# Lab only (never part of a contest patch). A queue-pod job that stages what the own check needs and proves it whole. Run it first on a fresh
# node; run it again at any time (it resumes, and skips what is done). Notes: research/2026-11-16/owncheck.md, "First session on a fresh node".
#
#   bash serving/owncheck/run_fetch_job.sh [--patch FILE]... [--flags FILE]...
#
# Steps (each prints its seconds):
#   1 hardware   nvidia-smi, NVLink topology, disk, RAM, user                      -> $JOB_OUT/hardware/
#   2 fetch      target and drafter into $KEEP/lab/target and $KEEP/lab/drafter    (ocfetch.py, which runs serving/lab/lab_model.py
#                fetch --full at the pinned commits, HF_HOME=$KEEP/hf, L2_FETCH_WORKERS=32 workers; resumes)
#   3 trace      the token-id trace $KEEP/lab/owncheck_trace.json                  (make_ids_trace.py; skipped when it is there and valid)
#   4 selfcheck  file counts and bytes of both model folders, GPUs and NVLink, disk, RAM, the image's SGLang commit, the native Rust tree
#                module (present and importable as uid 65534), the sandbox's needs, each --patch and --flags file     -> $JOB_OUT/selfcheck.json
# HF_TOKEN comes from the job's env or the container's start env. It reaches the fetch's env only; no line of output holds it. This script never
# prints the environment and never runs with -x. Env (all optional): OWNCHECK_FETCH_MAX_S (2700), L2_FETCH_WORKERS (32), OWNCHECK_TARGET_REVISION,
# OWNCHECK_DRAFT_REVISION, OWNCHECK_LAB (default $KEEP/lab), FORCE_TRACE=1 (build the trace again), OWNCHECK_FETCH_ARGS (more
# arguments for ocfetch.py; tests).
set -u
if [ -e .git ] && [ "${MSOKC_ALLOW_LOCAL:-0}" != 1 ]; then
  echo "refusing to run inside a git checkout (set MSOKC_ALLOW_LOCAL=1 for a stubbed dry run)"; exit 2
fi
B=${JOB_OUT:?JOB_OUT is not set}
keep=${KEEP:?KEEP is not set}
lab=${OWNCHECK_LAB:-$keep/lab}
export HF_HOME=${HF_HOME:-$keep/hf} L2_FETCH_WORKERS=${L2_FETCH_WORKERS:-32}
mkdir -p "$B/hardware" "$lab" "$HF_HOME"
T0=$(date +%s)
note() { echo "[$(( $(date +%s) - T0 )) s] $*" | tee -a "$B/job.log"; }
STEPS=""
step_done() {  # NAME START_EPOCH EXIT
  local s=$(( $(date +%s) - $2 ))
  STEPS="$STEPS$1 ${s}s (exit $3); "
  note "step $1: ${s} s, exit $3"
}
rc_all=0

# 1 hardware
t=$(date +%s)
nvidia-smi > "$B/hardware/nvidia_smi.txt" 2>&1
nvidia-smi topo -m > "$B/hardware/topo.txt" 2>&1
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$B/hardware/gpus.csv" 2>&1
df -h "$keep" / /tmp /dev/shm > "$B/hardware/df.txt" 2>&1
free -g > "$B/hardware/free.txt" 2>&1
nproc > "$B/hardware/nproc.txt" 2>&1
{ echo "uid $(id -u)"; python3 --version; } > "$B/hardware/user.txt" 2>&1
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version())" > "$B/hardware/torch.txt" 2>&1
step_done hardware "$t" 0

# 2 fetch
t=$(date +%s)
python3 serving/owncheck/ocfetch.py --lab "$lab" ${OWNCHECK_FETCH_ARGS:-} 2>&1 | tee -a "$B/fetch.log"
rc=${PIPESTATUS[0]}
step_done fetch "$t" "$rc"
[ "$rc" -ne 0 ] && rc_all=1

# 3 trace (no token: the data is public and the tokenizer is local)
t=$(date +%s)
trace=${OWNCHECK_TRACE:-$lab/owncheck_trace.json}
rc=0
if [ "$rc_all" -ne 0 ]; then
  note "trace skipped: the fetch failed"; rc=3
elif [ -z "${FORCE_TRACE:-}" ] && [ -s "$trace" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert len(d['conversations'])>=32" "$trace" 2>/dev/null; then
  note "trace present: $trace"
else
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN python3 serving/owncheck/make_ids_trace.py --tokenizer "$lab/target" --lab "$lab" --out "$trace" 2>&1 | tee -a "$B/trace.log"
  rc=${PIPESTATUS[0]}
fi
step_done trace "$t" "$rc"
[ "$rc" -ne 0 ] && rc_all=1

# 4 selfcheck
t=$(date +%s)
python3 serving/owncheck/ocselfcheck.py --lab "$lab" --keep "$keep" --trace "$trace" --out "$B/selfcheck.json" "$@" 2>&1 | tee -a "$B/selfcheck.log"
rc=${PIPESTATUS[0]}
step_done selfcheck "$t" "$rc"
[ "$rc" -ne 0 ] && rc_all=1

note "steps: $STEPS"
note "done in $(( $(date +%s) - T0 )) s, $([ "$rc_all" -eq 0 ] && echo READY || echo NOT READY)"
exit "$rc_all"
