#!/usr/bin/env bash
# Lab only (never part of a contest patch). The judge's serving check on a queue pod that holds the full weights in $KEEP
# ($KEEP/lab/target, $KEEP/lab/drafter, as the Nebius and Vast sessions left them). One or more own-check runs in one job, so the pod's
# start-up is paid once. Notes and commands: research/2026-11-16/owncheck.md.
#
#   bash serving/owncheck/run_owncheck_job.sh SPAN_SECONDS RUN1_ARGS... [--next RUN2_ARGS...]
#
# RUN_ARGS are the arguments of serving/owncheck/owncheck.py. A run without --out writes to $JOB_OUT/NAME. Two runs, stock then a build:
#   bash serving/owncheck/run_owncheck_job.sh 7200 --name stock --patch none --sandbox judge \
#     --next --name cand --patch serving/patches/patch_S2BXr.diff --flags serving/flags/swa025_lf_pdi16m24.json --sandbox judge \
#            --stock-result '$JOB_OUT/stock/result.json'
# ($JOB_OUT inside quotes: owncheck.py expands it.) The job sets SESSION_DEADLINE = start + SPAN; owncheck.py skips repetitions that do not
# fit and always kills its server and resets the SGLang tree at the end. A run that would start with under OWNCHECK_MIN_LEFT seconds (300)
# left is skipped.
# Env (all optional): OWNCHECK_TRACE (default $KEEP/lab/owncheck_trace.json), OWNCHECK_TOKENIZER (default $KEEP/lab/target), OWNCHECK_LAB.
# This script never prints the environment and never runs with -x.
set -u
span=${1:?span seconds}
shift
if [ -e .git ] && [ "${MSOKC_ALLOW_LOCAL:-0}" != 1 ]; then
  echo "refusing to run inside a git checkout: owncheck resets and patches the SGLang tree (set MSOKC_ALLOW_LOCAL=1 for a stubbed dry run)"; exit 2
fi
B=${JOB_OUT:?JOB_OUT is not set}
keep=${KEEP:?KEEP is not set}
lab=${OWNCHECK_LAB:-$keep/lab}
export OWNCHECK_TRACE=${OWNCHECK_TRACE:-$lab/owncheck_trace.json}
END=$(( $(date +%s) + span ))
export SESSION_DEADLINE=$END
mkdir -p "$B"
T0=$(date +%s)
note() { echo "[$(( $(date +%s) - T0 )) s] $*" | tee -a "$B/job.log"; }
nvidia-smi > "$B/nvidia_smi.txt" 2>&1
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" > "$B/versions.txt" 2>&1
python3 -c "import aiohttp" 2>/dev/null && echo "aiohttp present (not used)" >> "$B/versions.txt"
free -g > "$B/free.txt" 2>&1
note "owncheck job: span $span s, trace $OWNCHECK_TRACE"
if [ ! -s "$OWNCHECK_TRACE" ]; then
  note "no token-id trace: building it (make_ids_trace.py: the chat trace first when $lab/trace.json is missing)"
  python3 serving/owncheck/make_ids_trace.py --tokenizer "${OWNCHECK_TOKENIZER:-$lab/target}" --lab "$lab" --out "$OWNCHECK_TRACE" 2>&1 | tee -a "$B/trace.log"
  note "trace step done"
fi
if [ ! -s "$OWNCHECK_TRACE" ]; then note "no trace: stopping"; exit 3; fi
n=0
run_one() {
  n=$(( n + 1 ))
  local left=$(( END - $(date +%s) ))
  if [ "$left" -lt "${OWNCHECK_MIN_LEFT:-300}" ]; then note "run $n skipped: $left s left"; return 0; fi
  note "run $n starts, $left s left: $*"
  python3 serving/owncheck/owncheck.py "$@"
  note "run $n exit $?"
}
cur=()
for x in "$@"; do
  if [ "$x" = "--next" ]; then
    run_one ${cur[@]+"${cur[@]}"}
    cur=()
  else
    cur+=("$x")
  fi
done
run_one ${cur[@]+"${cur[@]}"}
note "done in $(( $(date +%s) - T0 )) s"
true
