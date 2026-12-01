#!/usr/bin/env bash
# Team maxgrev, Muse Spark Open Kernel Challenge, Serving Track.
# Session A: the first whole-model booking on 8x H200, one batch job of tools/gpu/batch_pod.py.
# It sets up the machine, makes the trace, then session.py runs the arms in order of value inside the
# job's time (S1, S2, set 1, Patch M, set 2, set 3, M+M2, and with CAPTURE_ROUTES=1 the route capture)
# and writes $JOB_OUT/session.json. README.md beside this file, "The first booking (session A)", has more.
# It never reads or prints HF_TOKEN: setup.sh hands it to checks.py, and it is unset before the arms.
set -uo pipefail

started=$(date +%s)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
serving=$(dirname "$here")
out=${JOB_OUT:-$PWD/session-a-out}
work=${WORK:-/workspace/msokc-work}
hf=${HF_HOME:-/workspace/hf}
py=python3
[ -x /opt/sglang/bin/python3 ] && py=/opt/sglang/bin/python3
mkdir -p "$out" "$work" || exit 2
say() { printf '%s session_a.sh: %s\n' "$(date -u +%H:%M:%S)" "$*"; }
printf '{"session": "A", "status": "setup running", "started_epoch": %s}\n' "$started" >"$out/session.json"

# The batch runner ends the job with SIGTERM to its process group, then SIGKILL 15 s later.
# Stay up until session.py has saved its files.
child=""
trap 'say "TERM: session.py saves its files"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null' TERM INT

# 1. The machine, with a time limit that leaves S1 its estimate.
read -r left setup_max _ < <("$py" "$here/session.py" deadline --started "$started" 2>/dev/null)
if [ -n "${setup_max:-}" ]; then limit=$((setup_max < 1200 ? 1200 : setup_max)); else limit=9000; fi
say "setup.sh: at most $((limit / 60)) min; $((${left:-0} / 60)) min left for the session"
setup_started=$(date +%s)
if command -v timeout >/dev/null 2>&1; then
	timeout -k 60 "$limit" bash "$serving/machine/setup.sh" --level 2 --weights --work "$work" --hf-home "$hf"
else
	bash "$serving/machine/setup.sh" --level 2 --weights --work "$work" --hf-home "$hf"
fi
setup_rc=$?
setup_ended=$(date +%s)

# 2. The env setup.sh wrote (HF_HOME, HF_HUB_OFFLINE=1), and the trace.
if [ "$setup_rc" = 0 ] && [ -f "$work/env.sh" ]; then
	# shellcheck disable=SC1091
	. "$work/env.sh"
fi
unset HF_TOKEN # the weights are in the cache now; nothing after setup needs the token
trace=$work/trace.json
trace_rc=()
if [ "$setup_rc" = 0 ]; then
	"$py" "$here/make_trace.py" synthetic --out "$trace"
	trace_rc=(--trace-rc "$?")
fi

# 3-6. The arms, their reports and session.json.
cap=()
[ "${CAPTURE_ROUTES:-0}" = 1 ] && cap=(--capture)
"$py" "$here/session.py" run --out "$out" --work "$work" --trace "$trace" --hf-home "$hf" \
	--started "$started" --setup-rc "$setup_rc" --setup-started "$setup_started" --setup-ended "$setup_ended" \
	${trace_rc[@]+"${trace_rc[@]}"} ${cap[@]+"${cap[@]}"} &
child=$!
rc=0
wait "$child" || rc=$?
while kill -0 "$child" 2>/dev/null; do
	wait "$child"
	rc=$?
done
say "exit $rc; results in $out"
exit "$rc"
