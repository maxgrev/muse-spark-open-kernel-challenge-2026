#!/usr/bin/env bash
# Try to get a pod for one batch job, config after config, round after round, until one is created.
#
#   tools/gpu/try_pods.sh OUT_PREFIX ROUNDS SLEEP_S "CONFIG;CONFIG;..." -- batch_pod.py run args (no --gpu/--cloud/--out)
#
# CONFIG is "GPU:CLOUD", for example "h200:community;h100:community;h200:secure". Each try gets its own results
# folder OUT_PREFIX-rN-GPU-CLOUD (batch_pod.py wants a new or empty one). batch_pod.py exits 4 when RunPod created
# no pod; any other exit code means a pod was created (or the request was refused before creation), so the loop ends
# there and passes that code on. Stop the loop between tries with: touch OUT_PREFIX.stop
# Never kill this script mid-try: a create request may already be on its way.
set -u
prefix=$1; rounds=$2; pause=$3; configs=$4; shift 4
[ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/../.." && pwd)
cd "$here" || exit 2
IFS=';' read -r -a list <<< "$configs"
for round in $(seq 1 "$rounds"); do
  for config in "${list[@]}"; do
    if [ -e "$prefix.stop" ]; then echo "$(date -u +%H:%M:%SZ) stop flag found; no pod created"; exit 5; fi
    gpu=${config%%:*}; cloud=${config##*:}
    out="$prefix-r$round-$gpu-$cloud"
    echo "$(date -u +%H:%M:%SZ) round $round: $gpu $cloud -> $out"
    python3 tools/gpu/batch_pod.py run --gpu "$gpu" --cloud "$cloud" --out "$out" "$@"
    code=$?
    echo "$(date -u +%H:%M:%SZ) batch_pod.py exit $code"
    if [ "$code" != 4 ]; then echo "RESULTS $out"; exit "$code"; fi
  done
  [ "$round" = "$rounds" ] || sleep "$pause"
done
echo "$(date -u +%H:%M:%SZ) no pod after $rounds rounds"
exit 4
