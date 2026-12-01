#!/usr/bin/env bash
# Lab only (never part of a contest patch). One own-check run with samplers on the server's processes: where does host (non-GPU) time go
# in a decode step and in a later-turn prefill? Notes: research/2026-11-16/owncheck.md, section "Profiling job".
#
#   bash serving/owncheck/run_profile_job.sh SPAN_SECONDS RUN_ARGS...
#
# RUN_ARGS are the arguments of serving/owncheck/owncheck.py for one run (no --next). The job adds --timeline. Example:
#   bash serving/owncheck/run_profile_job.sh 3000 --name prof --patch serving/patches/patch_S2BXrREPRTon.diff \
#        --flags serving/flags/swa025_lf_pdi16m24.json --sandbox judge --rungs 16,32 --reps 1
# Output: $JOB_OUT/NAME/ (the usual own-check files, timing unchanged) and $JOB_OUT/profile/ (summary.md, summary.json, raw/*.gz, cpu.jsonl,
# gpu.csv, timeline.jsonl, meta.json, job log). py-spy comes from `pip install --target $JOB_OUT/profile/pyspy_pkg py-spy`; when that
# fails the load still runs, with the /proc stub sampler, and the summary says so.
# Env (optional): OWNCHECK_TRACE, OWNCHECK_TOKENIZER, OWNCHECK_LAB (as run_owncheck_job.sh); PROFILE_RANKS (default 0,4: scheduler TP ranks;
# the first also gets the GIL pass); PROFILE_HTTP_REGEX (the main process's command line, default launch_server); PROFILE_RATE (100 Hz); PROFILE_BLOCKING=1 (py-spy stops the target for each sample); PROFILE_NO_GIL=1.
# This script never prints the environment and never runs with -x.
set -u
span=${1:?span seconds}
shift
if [ -e .git ] && [ "${MSOKC_ALLOW_LOCAL:-0}" != 1 ]; then
  echo "refusing to run inside a git checkout: owncheck resets and patches the SGLang tree (set MSOKC_ALLOW_LOCAL=1 for a stubbed dry run)"; exit 2
fi
for x in "$@"; do
  if [ "$x" = "--next" ]; then echo "run_profile_job.sh profiles one run: no --next"; exit 2; fi
done
B=${JOB_OUT:?JOB_OUT is not set}
keep=${KEEP:?KEEP is not set}
lab=${OWNCHECK_LAB:-$keep/lab}
export OWNCHECK_TRACE=${OWNCHECK_TRACE:-$lab/owncheck_trace.json}
END=$(( $(date +%s) + span ))
export SESSION_DEADLINE=$END
P=$B/profile
mkdir -p "$P/raw"
T0=$(date +%s)
note() { echo "[$(( $(date +%s) - T0 )) s] $*" | tee -a "$P/job.log"; }
nvidia-smi > "$B/nvidia_smi.txt" 2>&1
free -g > "$B/free.txt" 2>&1
note "profile job: span $span s, trace $OWNCHECK_TRACE"
if [ ! -s "$OWNCHECK_TRACE" ]; then
  note "no token-id trace: building it (as run_owncheck_job.sh)"
  python3 serving/owncheck/make_ids_trace.py --tokenizer "${OWNCHECK_TOKENIZER:-$lab/target}" --lab "$lab" --out "$OWNCHECK_TRACE" 2>&1 | tee -a "$P/trace.log"
fi
if [ ! -s "$OWNCHECK_TRACE" ]; then note "no trace: stopping"; exit 3; fi

# py-spy into a job-local folder; a failure is a note, not a stop
PYSPY=""
if command -v timeout >/dev/null 2>&1; then PIP_T="timeout 240"; else PIP_T=""; fi
if [ "${PROFILE_SKIP_INSTALL:-0}" = 1 ]; then echo "install skipped (PROFILE_SKIP_INSTALL=1, tests)" > "$P/pip.log"; else
  $PIP_T python3 -m pip install --quiet --disable-pip-version-check --no-input --target "$P/pyspy_pkg" py-spy > "$P/pip.log" 2>&1
fi
PYSPY=$(find "$P/pyspy_pkg" -name py-spy -type f 2>/dev/null | head -n1)
if [ -n "$PYSPY" ]; then
  chmod +x "$PYSPY" 2>/dev/null
  note "py-spy installed: $("$PYSPY" --version 2>&1 | head -n1)"
else
  PYSPY=$(command -v py-spy || true)
  if [ "${PROFILE_SKIP_INSTALL:-0}" = 1 ]; then PYSPY=""; fi
  if [ -n "$PYSPY" ]; then note "pip install failed; using $PYSPY"; else note "py-spy NOT installed (see $P/pip.log): the load runs with the /proc stub sampler"; fi
fi

extra=()
[ "${PROFILE_NO_GIL:-0}" = 1 ] && extra+=(--no-gil)
[ "${PROFILE_BLOCKING:-0}" = 1 ] && extra+=(--blocking)
: > "$P/timeline.jsonl"
python3 serving/owncheck/ocprofile.py run --out "$P" --timeline "$P/timeline.jsonl" ${PYSPY:+--pyspy "$PYSPY"} \
  --ranks "${PROFILE_RANKS:-0,4}" --http-regex "${PROFILE_HTTP_REGEX:-launch_server}" --rate "${PROFILE_RATE:-100}" ${extra[@]+"${extra[@]}"} > "$P/sampler.log" 2>&1 &
ctl=$!
note "sampler pid $ctl; run starts: $*"
python3 serving/owncheck/owncheck.py "$@" --timeline "$P/timeline.jsonl"
rc=$?
note "owncheck exit $rc"
touch "$P/STOP"
for _ in $(seq 1 120); do kill -0 "$ctl" 2>/dev/null || break; sleep 1; done
if kill -0 "$ctl" 2>/dev/null; then note "sampler still running after 120 s: SIGTERM"; kill "$ctl"; sleep 5; fi
python3 serving/owncheck/ocprofile.py summarize --out "$P" 2>&1 | tee -a "$P/job.log"
for f in "$P"/raw/*.txt; do [ -e "$f" ] && gzip -f "$f"; done
rm -f "$P/STOP"
note "done in $(( $(date +%s) - T0 )) s; summary: $P/summary.md"
exit $rc
