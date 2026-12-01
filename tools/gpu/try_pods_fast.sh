#!/usr/bin/env bash
# try_pods.sh with a start watch: a pod whose runner has not answered within START_S seconds is stopped and the
# next attempt begins. RunPod bills the time a slow host spends pulling the image (Nov 12: 20 minutes, $1.51, no
# job), and a host that slow would also fetch weights too slowly.
#
#   tools/gpu/try_pods_fast.sh OUT_PREFIX ATTEMPTS START_S ROUNDS SLEEP_S "CONFIG;CONFIG" -- batch_pod.py run args
#
# Each attempt is one try_pods.sh run with prefix OUT_PREFIX-aN; its log is OUT_PREFIX-aN.log. The script ends
# when a pod's runner answered and its job ended (try_pods.sh's exit code), when no pod could be had (4), or after
# ATTEMPTS slow pods (6). Stop it between attempts with: touch OUT_PREFIX.stop
set -u
prefix=$1; attempts=$2; start_s=$3; rounds=$4; pause=$5; configs=$6; shift 6
[ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here" || exit 2
for attempt in $(seq 1 "$attempts"); do
  if [ -e "$prefix.stop" ]; then echo "$(date -u +%H:%M:%SZ) stop flag found"; exit 5; fi
  log="$prefix-a$attempt.log"
  bash tools/gpu/try_pods.sh "$prefix-a$attempt" "$rounds" "$pause" "$configs" -- "$@" > "$log" 2>&1 &
  loop=$!
  stopped=
  while kill -0 "$loop" 2>/dev/null; do
    sleep 15
    last=$(tail -n 1 "$log" 2>/dev/null)
    case "$last" in
      *"waiting for the pod to start ("*)
        n=${last##*\(}; n=${n%% s\)*}
        if [ -z "$stopped" ] && [ "$n" -gt "$start_s" ] 2>/dev/null; then
          pod=$(grep -o 'created pod [a-z0-9]*' "$log" | tail -n 1 | awk '{print $3}')
          echo "$(date -u +%H:%M:%SZ) attempt $attempt: pod $pod not up after $n s; stopping it"
          python3 tools/gpu/batch_pod.py stop "$pod" 2>&1 | tail -n 2
          stopped=1
        fi;;
    esac
  done
  wait "$loop"; code=$?
  echo "$(date -u +%H:%M:%SZ) attempt $attempt: try_pods.sh exit $code"
  if [ -z "$stopped" ]; then exit "$code"; fi
done
echo "$(date -u +%H:%M:%SZ) $attempts slow pods; giving up"
exit 6
