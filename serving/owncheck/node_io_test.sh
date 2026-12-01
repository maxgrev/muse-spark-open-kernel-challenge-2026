#!/usr/bin/env bash
# Node I/O test, about 90 s: where a slow weight fetch loses its time. Disk write rates ($KEEP, /tmp, /dev/shm), the kernel's dirty-page
# limits, and the raw download rate of one weight file from the Hub on 1 and on 16 connections (to /dev/null). Prints no secret:
# the token goes to curl in a header and curl prints only byte counts. Usage (as a queue job): bash serving/owncheck/node_io_test.sh
# Written Nov 15 after node e8 fetched at 60 MB/s where the same tool read 744 MB/s a day earlier.
keep=${KEEP:-/workspace/keep}
out=${JOB_OUT:-/tmp}
echo "== mounts and sizes"
df -h / "$keep" /tmp /dev/shm 2>&1 | sed 's/^/  /'
grep -E " /dev/shm | /tmp | /home/jovyan " /proc/mounts | sed 's/^/  /'
echo "== memory"
grep -E "MemTotal|MemAvailable|Dirty|Writeback:|Shmem:|Cached" /proc/meminfo | sed 's/^/  /'
for f in dirty_ratio dirty_bytes dirty_background_ratio dirty_background_bytes dirty_expire_centisecs; do echo "  vm.$f $(cat /proc/sys/vm/$f 2>/dev/null)"; done
cat /sys/fs/cgroup/memory.max 2>/dev/null | sed 's/^/  cgroup memory.max /'
echo "== interfaces"
awk 'NR>2{print "  " $1, $2}' /proc/net/dev
echo "== disk writes (dd, 4 GB each, fdatasync at the end)"
for d in "$keep" /tmp /dev/shm; do
  [ -d "$d" ] || continue
  t0=$(date +%s.%N)
  if timeout 120 dd if=/dev/zero of="$d/msokc-ddtest" bs=4M count=1000 conv=fdatasync status=none 2> "$out/dd.err"; then
    t1=$(date +%s.%N); echo "  $d: $(python3 -c "print('%.0f MB/s' % (4000*1.048576/($t1-$t0)))")"
  else echo "  $d: dd failed or timed out: $(tail -1 "$out/dd.err" | cut -c1-120)"; fi
  rm -f "$d/msokc-ddtest"
done
echo "== direct writes to \$KEEP (1 GB, O_DIRECT)"
t0=$(date +%s.%N); timeout 120 dd if=/dev/zero of="$keep/msokc-ddtest" bs=4M count=250 oflag=direct status=none 2>/dev/null; t1=$(date +%s.%N)
echo "  $keep direct: $(python3 -c "print('%.0f MB/s' % (1000*1.048576/($t1-$t0)))")"; rm -f "$keep/msokc-ddtest"
echo "== raw download of one weight file (to /dev/null)"
repo=${IO_TEST_REPO:-meta-models/Muse-Spark-Open-816B-A42B-NVFP4}
rev=${IO_TEST_REV:-6b5fa7bb2d5bcf422a01852ae562a8f7f52b55c3}
name=$(python3 - "$keep/lab/target/model.safetensors.index.json" <<'PY'
import json, sys
try:
    names = sorted(set(json.load(open(sys.argv[1]))["weight_map"].values()))
    print(names[len(names) // 2])
except Exception:
    print("")
PY
)
if [ -z "$name" ] || [ -z "${HF_TOKEN:-}" ]; then echo "  skipped: no index file or no token in the job's env"; else
  url="https://huggingface.co/$repo/resolve/$rev/$name"
  one() {  # FROM TO -> bytes got
    curl -sS -L -m 40 -H "Authorization: Bearer $HF_TOKEN" -r "$1-$2" -o /dev/null -w "%{size_download} %{http_code}\n" "$url" 2>/dev/null
  }
  t0=$(date +%s.%N); r=$(one 0 1073741823); t1=$(date +%s.%N)
  echo "  1 connection: $r in $(python3 -c "print('%.1f s, %.0f MB/s' % ($t1-$t0, ${r%% *}/1e6/($t1-$t0)))")"
  t0=$(date +%s.%N)
  for i in $(seq 0 15); do one $((i*268435456)) $((i*268435456+268435455)) > "$out/c$i.txt" & done; wait
  t1=$(date +%s.%N); tot=$(cat "$out"/c*.txt | awk '{s+=$1} END{printf "%d", s}'); rm -f "$out"/c*.txt
  echo "  16 connections: $tot bytes in $(python3 -c "print('%.1f s, %.0f MB/s' % ($t1-$t0, $tot/1e6/($t1-$t0)))")"
fi
echo "== done"
