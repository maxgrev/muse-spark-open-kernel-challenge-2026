"""A queue pod on E2E Networks (TIR) Spot H200s, from a machine that has only HTTPS. The twin of queue_pod.py: the
same pod.json, job record, spend line and runners, so `pod_queue.py submit/fetch/list/status` work unchanged. The
operator's tool; it needs env E2E_API_KEY and E2E_AUTH_TOKEN (read by e2e_api.py, never printed).

  python3 tools/gpu/e2e_pod.py start --name NAME --gpus 1|2|4|8 --minutes M [--disk-gb N] [--via-resize]
          [--image S] [--max-rate DOLLARS_PER_HOUR] [--max-cost DOLLARS] [--balance DOLLARS] [--require-hf-token]
          [--ssh-key-file F] [--spend-file F] [--dry-run]
  python3 tools/gpu/e2e_pod.py stop --name NAME [--spend-file F]
  python3 tools/gpu/e2e_pod.py adopt --name NAME [--spend-file F]
  python3 tools/gpu/e2e_pod.py resume --name NAME --gpus 1|2|4|8 --minutes M --max-cost DOLLARS --balance DOLLARS
          [--require-hf-token] [--spend-file F] [--dry-run]     (a parked container: stopped, disk kept)
  python3 tools/gpu/e2e_pod.py status --name NAME
  python3 tools/gpu/e2e_pod.py sweep [--delete]

`start` stays in the foreground for the pod's whole life (run it in the background):
  1. Reads the live Spot catalog and takes the H200 plan for the GPU count only if it is active, in stock and at
     most --max-rate dollars an hour (default the count in dollars plus 5%). Refuses if any container named msokc-*
     exists. Checks --balance and --max-cost against the planned cost (the hourly rate plus the disk, for the whole
     --minutes).
  2. Makes sure the ssh key, the security group and the rendezvous dataset msokc-rv exist. Builds the pod env as
     queue_pod.queue_env does and writes it into a start script (TIR runs it as root at every start). Creates the
     script and the container, and writes the job record ~/.msokc-jobs/e2e-ID.json at once. Arms a detached guard.
  3. Reads the container's details and requires Spot, the plan's price and the image string; if any differs it
     deletes the container at once. Waits for `ready`. With --via-resize it creates at one GPU, stops, resizes to
     the target count (which starts by itself) and waits again: this needs less balance than a fresh 8-GPU create.
  4. The pod has no log API. The start script runs a small loop that writes an empty object named
     rv__POD__UNIXTIME__HOSTPART__TAG into the dataset (mounted at /datasets/msokc-rv). This tool lists the dataset
     until a name whose TAG is the HMAC of the address under the pod secret appears, then asks /status through that
     tunnel, checks the GPUs (and NVLink on every pair for more than one), and writes pod.json.
  5. Watches the pod: logs finished jobs to results/queue/NAME/queue.log and follows the tunnel if it moves. At
     the deadline less 30 s, on `stop`, on Ctrl-C, or when the container leaves `ready` or the queue stays
     unreachable for 10 minutes: stops the container, deletes it, checks that it is gone from the project list,
     deletes the start script, writes the spend line (results/queue/NAME/spend.md and --spend-file) and pod.json
     goes away. Any failure after the create ends in the same verified delete.

--minutes is the pod's whole life from the create call, not from `ready`. A cold image pull took 4.5 minutes on
Nov 14, and --via-resize adds a stop and a restart: add that to the minutes you want to use.

What still bills after the deadline: the container itself, at the Spot rate (8 GPUs: $8 an hour), and the disk
above 200 GB, until it is deleted. E2E gives a container no key to delete itself, so nothing on the pod can end the
bill. At the deadline the runner stops taking jobs and kills its job, and a reaper in the start script kills every
process that holds a GPU device open, but the GPUs stay rented. Only this tool's guard (the foreground process, and
a detached guard process that acts 150 s after the deadline) or a later `stop`, `adopt` or `sweep --delete` ends it.
If this machine dies, nothing ends it until one of those runs; the job record in ~/.msokc-jobs and the container
name msokc-NAME are what they use. Spot can also be reclaimed by E2E without notice; the watch sees `stopped`
and deletes the container, and its disk goes with it.

The start script holds the pod secret and, with --require-hf-token, the weights token (as HF_TOKEN). The tool
deletes the script from the account when the pod ends and says so; the token is masked in every line and file the
tool writes.

Exit codes: 0 delete verified and the queue ended at its deadline or on request; 1 the same, but it ended some
other way; 2 refused before creating anything (a read-only token ends here too); 3 delete NOT verified (the guard
stays armed: check the account now); 4 E2E created no container; 5 deleted, but the start script that holds the
weights token is not.
"""
import argparse
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import time
import traceback

import batch_pod as bp
from batch_pod import Refused, describe, mask, say
import e2e_api
import job_record
import pod_queue
import queue_pod as qp
import vast_pod as vp

HERE = Path(__file__).resolve().parent
PREFIX = 'msokc-'  # every container, start script and dataset this tool owns
DATASET = 'msokc-rv'
KEY_LABEL = 'msokc-queue'
DEFAULT_PUBKEY = Path.home() / '.msokc-jobs' / 'e2e' / 'id_ed25519.pub'
IMAGE = bp.IMAGES['digest']
IMAGE_FORM = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/:@-]{2,299}\Z')
NAME_FORM = re.compile(r'[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?\Z')
ID_FORM = re.compile(r'[0-9]{1,12}\Z')
PUBKEY_FORM = re.compile(r'ssh-[a-z0-9-]+ [A-Za-z0-9+/=]{20,}( \S.*)?\Z')
BASE_OS_APP_ID = 1  # the live image_apps list is read first; this is the id seen on Nov 15
CARD, SERIES = 'H200', 'SPOT_INSTANCE'
FREE_DISK_GB = 200
DISK_USD_PER_MONTH, DISK_PAID_GB, HOURS_PER_MONTH = 70.0, 700.0, 720  # $70 a month for the 700 GB above 200 (a 900 GB disk)
RATE_MARGIN = 1.05
FIRST_RATE_MAX = 1.05  # the one-GPU plan a --via-resize create starts on
# The dataset is the pod's way home only through its bucket keys (an S3 PUT). Mounted in the container it is read-only
# and E2E's FUSE mount of it read "Transport endpoint is not connected" (Nov 15): leave it out unless asked.
ATTACH_DATASET = os.environ.get('MSOKC_E2E_ATTACH_DATASET') == '1'
MIN_MINUTES, MAX_MINUTES = vp.MIN_MINUTES, vp.MAX_MINUTES
END_EARLY = 30  # the controller closes the queue this many seconds before the deadline: the delete takes time too
GUARD_GRACE = 150  # the detached guard acts this long after the deadline
GUARD_WAIT = 600  # and waits this long for a controller that is still ending the pod
GUARD_MAX_SECONDS = MAX_MINUTES * 60 + 600
SCRIPT_LIMIT = 900_000  # E2E takes about 1 MiB of start scripts for one container
READY_LIMIT, READY_EVERY = 20 * 60, 10  # the cold image pull took 4.5 minutes
TUNNEL_LIMIT, TUNNEL_EVERY = 15 * 60, 10
STOPPED_LIMIT = 6 * 60
STOP_TRIES, STOP_EVERY, STOP_WAIT = 6, 10, 90
GONE_LIMIT, GONE_EVERY = 10 * 60, 10
TUNNEL_GONE_LIMIT = 180
SCRIPT_TRIES, SCRIPT_PAUSE = 3, 5
DETAIL_TRIES, DETAIL_PAUSE = 6, 5
RESIZE_TRIES = 6
WATCH_SECONDS = 15
API_EVERY = 45
LOST_LIMIT = 5 * 60
UNREACHABLE_LIMIT = 10 * 60
DEAD_GRACE = 150  # the container may read `stopped` or `terminating` this long before it counts as lost
SKEW = 120  # seconds the pod's clock may differ from ours when we date a rendezvous name
STOP_REQUEST_WAIT = 8 * 60
READY_DEAD = ('error', 'failed', 'deleted', 'terminated')

# the listing of a dataset's objects has not been seen: the name of an object is read from one of these keys, or
# the entry is the name itself
OBJECT_NAME_KEYS = ('name', 'key', 'object_name', 'Key', 'file_name', 'filename', 'path')
LIST_KEYS = ('results', 'items', 'data', 'objects', 'contents', 'Contents', 'notebooks', 'datasets', 'files',
             'init_scripts', 'scripts')
RV_NAME = re.compile(r'rv__(?P<pod>[a-z0-9][a-z0-9-]{0,31})__(?P<time>[0-9]{9,11})__'
                     r'(?P<host>[a-z0-9]+(?:-[a-z0-9]+)+)__(?P<tag>[0-9a-f]{32})\Z')

STOPPING = []  # set by SIGTERM or SIGINT
OPEN = []  # set once the queue is open; before that a stop request interrupts at once


class StopRequested(Exception):
    pass


class ReadOnlyToken(Refused):
    pass


class NoContainer(RuntimeError):
    """E2E created no container."""


class ContainerGone(RuntimeError):
    pass


def on_stop(signum, frame):
    STOPPING.append(signum)
    if not OPEN:
        raise StopRequested('stopped by the operator before the queue opened')


def pause(seconds):
    time.sleep(seconds)


# the API: every call goes through e2e_api.call, which holds the keys and redacts provider errors

def credentials():
    key, token = os.environ.get('E2E_API_KEY', '').strip(), os.environ.get('E2E_AUTH_TOKEN', '').strip()
    if not key or not token:
        raise Refused('No E2E credential: env E2E_API_KEY and E2E_AUTH_TOKEN must both be set.')
    for value in (key, token):
        if value not in bp.SECRETS:
            bp.SECRETS.append(value)  # batch_pod.mask hides them in all we print or write


def read(path):
    return e2e_api.call('GET', path)


def write(method, path, body=None):
    """A POST, PUT or DELETE. A 403 means the token cannot write: one clear line."""
    try:
        return e2e_api.call(method, path, body)
    except e2e_api.E2EError as error:
        text = str(error)
        if 'HTTP 403' in text:
            reason = 'a required role is missing' if 'role' in text.lower() else 'forbidden'
            raise ReadOnlyToken('The E2E token is read-only: %s %s returned HTTP 403 (%s). Ask the account owner to '
                                'give the token write access, then run this again.'
                                % (method, path.split('?')[0], reason)) from None
        raise


def not_found(error):
    return 'HTTP 404' in str(error)


def rows(data, depth=0):
    """The list inside an API answer: the answer itself, or the list under one of LIST_KEYS. None if there is none."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and depth < 2:
        for key in LIST_KEYS:
            found = rows(data.get(key), depth + 1) if key in data else None
            if found is not None:
                return found
    return None


def named(items, name):
    return [i for i in items or [] if isinstance(i, dict) and i.get('name') == name]


def as_id(text):
    """An id from extract_id in the form the console sends: a number when it is one."""
    return int(text) if str(text).isdigit() else text


def extract_id(data, depth=0):
    """The id in a create answer (a dict with 'id', or one nested a level down, or a list of one), as text."""
    if isinstance(data, list) and len(data) == 1:
        return extract_id(data[0], depth)
    if isinstance(data, dict):
        value = data.get('id')
        if value is not None and not isinstance(value, bool) and str(value).strip():
            return str(value)
        if depth < 2:
            for key in ('notebook', 'instance', 'script', 'init_script', 'dataset', 'ssh_key', 'data', 'result'):
                found = extract_id(data.get(key), depth + 1)
                if found:
                    return found
    return None


def object_names(data):
    """The names in a dataset's object listing: a list of dicts (keys OBJECT_NAME_KEYS) or of strings. Only the last
    part of a path counts."""
    names = []
    for item in rows(data) or []:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            for key in OBJECT_NAME_KEYS:
                if isinstance(item.get(key), str):
                    names.append(item[key])
                    break
    return [n.rstrip('/').rsplit('/', 1)[-1] for n in names]


def container_list():
    """Every container in the project as a list of dicts. Raises if the answer has no list: a guess here would
    pass an unverified delete."""
    items = rows(read('/notebooks/'))
    if items is None:
        raise RuntimeError('E2E sent a container list this tool cannot read')
    return [i for i in items if isinstance(i, dict)]


def listed_ids():
    return {str(c.get('id')) for c in container_list()}


def container_details(cid):
    try:
        details = read('/notebooks/%s/' % cid)
    except e2e_api.E2EError as error:
        if not_found(error):
            raise ContainerGone('E2E does not know container %s' % cid) from None
        raise
    if not isinstance(details, dict):
        raise RuntimeError('E2E sent details this tool cannot read')
    return details


def container_status(cid):
    return str(container_details(cid).get('status') or '').lower()


# the plan

def num(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def choose_plan(catalog, count, max_rate):
    """The cheapest active, in-stock H200 Spot plan for COUNT GPUs at most MAX_RATE an hour. Raises Refused, with
    the reason for each entry it turned down."""
    entries = catalog.get(SERIES) if isinstance(catalog, dict) else None
    if not isinstance(entries, list):
        raise Refused('The E2E catalog has no %s list' % SERIES)
    candidates = [e for e in entries if isinstance(e, dict) and int(num(e.get('gpu'), -1)) == count]
    if not candidates:
        raise Refused('The E2E Spot catalog has no entry for %d GPUs' % count)
    reasons, fits = [], []
    for entry in candidates:
        why = []
        if str(entry.get('gpu_card_type', '')).upper() != CARD:
            why.append('card %s, not %s' % (entry.get('gpu_card_type'), CARD))
        if entry.get('series') != SERIES:
            why.append('series %s, not %s' % (entry.get('series'), SERIES))
        if not entry.get('is_active'):
            why.append('inactive')
        if not entry.get('is_inventory_available'):
            why.append('out of stock')
        plans = [p for p in entry.get('plans') or [] if isinstance(p, dict) and p.get('sku_type') == 'hourly'
                 and p.get('currency') == 'USD' and p.get('is_active')]
        best = min(plans, key=lambda p: num(p.get('unit_price'), math.inf)) if plans else None
        if best is None:
            why.append('no active hourly USD plan')
        elif not 0 < num(best.get('unit_price')) <= max_rate:
            why.append('$%s an hour is not within --max-rate $%.2f' % (best.get('unit_price'), max_rate))
        if why:
            reasons.append('sku %s: %s' % (entry.get('sku_id'), ', '.join(why)))
        else:
            fits.append(dict(sku_id=entry.get('sku_id'), price_id=best.get('sku_item_price_id'),
                             rate=num(best.get('unit_price')), gpus=count))
    if not fits:
        raise Refused('Refused: no %s %d-GPU plan fits (%s).' % (SERIES.lower().replace('_', ' '), count,
                                                                   '; '.join(reasons)))
    return min(fits, key=lambda p: p['rate'])


def disk_per_hour(disk_gb):
    """Dollars an hour for the disk: $70 a month for the 700 GB above the free 200 GB, by the GB."""
    return max(0, disk_gb - FREE_DISK_GB) / DISK_PAID_GB * DISK_USD_PER_MONTH / HOURS_PER_MONTH


def spend_start(rec):
    """Where this session's books begin: creation, or after a `resume`, the resume time (`spend_from_epoch`)."""
    return rec.get('spend_from_epoch') or rec['created_epoch']


def cost_of(rec, ended):
    """Dollars from creation to ENDED (after a resume: from the resume): each plan's rate for its time, and the disk
    for all of it. The disk time while parked before a resume is not in it (`parked_disk_usd` holds that)."""
    phases = rec['phases']
    begin = spend_start(rec)
    total = 0.0
    for i, (start, rate) in enumerate(phases):
        stop = phases[i + 1][0] if i + 1 < len(phases) else ended
        total += rate * max(0.0, stop - max(start, begin)) / 3600
    return total + rec['disk_per_hour'] * max(0.0, ended - max(rec['created_epoch'], begin)) / 3600


# the start script

RV_LOOP_SH = r'''#!/bin/bash
# msokc: every few seconds publish this pod's newest tunnel address as the NAME of an empty object:
#   rv__POD__UNIXTIME__HOSTPART__TAG   in the dataset mounted at DIR; older objects of this pod are removed.
LOG=$1; DIR=$2; POD=$3; END=$4
echo $$ > "${MSOKC_HOME:-/home/jovyan/msokc}/pids/rv.pid"
last=
while [ "$(date +%s)" -lt "$END" ]; do
  line=$(grep -E '^MSOKC-TUNNEL https://[a-z0-9]+(-[a-z0-9]+)+\.trycloudflare\.com [0-9a-f]{32}$' "$LOG" 2>/dev/null | tail -n 1)
  if [ -n "$line" ] && [ "$line" != "$last" ] && [ -d "$DIR" ]; then
    read -r _ url tag <<< "$line"
    host=${url#https://}; host=${host%.trycloudflare.com}
    name="rv__${POD}__$(date +%s)__${host}__${tag}"
    if : > "$DIR/$name"; then
      for old in "$DIR"/rv__"${POD}"__*; do
        [ -e "$old" ] && [ "$old" != "$DIR/$name" ] && rm -f "$old"
      done
      last=$line
    fi
  fi
  sleep "${MSOKC_RV_EVERY:-5}"
done
'''

S3PUT_PY = r'''# msokc: one S3 PUT with AWS Signature V4, standard library only. Keys come from env MSOKC_RV_AK / MSOKC_RV_SK.
#   python3 s3put.py ENDPOINT REGION BUCKET KEY FILE
import datetime, hashlib, hmac, os, ssl, sys
from urllib import request as rq
from urllib.parse import quote, urlparse


def context():
    """The default trust store, plus the system's bundle by name: a venv Python can lack its own (node e9, Nov 16)."""
    ctx = ssl.create_default_context()
    for ca in ('/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt', '/etc/ssl/cert.pem'):
        if os.path.exists(ca):
            try:
                ctx.load_verify_locations(ca)
            except Exception:
                pass
    return ctx


def put(endpoint, region, bucket, key, body, ak, sk, timeout=25):
    host = urlparse(endpoint).netloc
    now = datetime.datetime.now(datetime.timezone.utc)
    amz, day = now.strftime('%Y%m%dT%H%M%SZ'), now.strftime('%Y%m%d')
    path = '/' + bucket + '/' + quote(key, safe='/-_.~')
    digest = hashlib.sha256(body).hexdigest()
    headers = {'host': host, 'x-amz-content-sha256': digest, 'x-amz-date': amz}
    signed = ';'.join(sorted(headers))
    nl = chr(10)  # no backslash escapes in this file: E2E turns a backslash-n in a start script into a newline
    canonical = nl.join(['PUT', path, '', ''.join('%s:%s%s' % (k, headers[k], nl) for k in sorted(headers)), signed, digest])
    scope = '%s/%s/s3/aws4_request' % (day, region)
    to_sign = nl.join(['AWS4-HMAC-SHA256', amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    k = ('AWS4' + sk).encode()
    for part in (day, region, 's3', 'aws4_request'):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    auth = 'AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s' % (ak, scope, signed, sig)
    req = rq.Request(endpoint.rstrip('/') + path, data=body, method='PUT',
                     headers={'x-amz-content-sha256': digest, 'x-amz-date': amz, 'Authorization': auth})
    return rq.urlopen(req, timeout=timeout, context=context()).status


if __name__ == '__main__':
    endpoint, region, bucket, key, name = sys.argv[1:6]
    print(put(endpoint, region, bucket, key, open(name, 'rb').read(), os.environ['MSOKC_RV_AK'], os.environ['MSOKC_RV_SK']))
'''

DIAG_SH = r'''#!/bin/bash
# msokc: a few times after the start, write a short report of what this container looks like (no secret in it): to the
# dataset folder, and by one HTTPS PUT to the object store address the launcher made (valid for 5 minutes only).
ROOT=${MSOKC_HOME:-/home/jovyan/msokc}; DIR=$1; POD=$2; PUT=$3; END=${4:-0}
n=0
up() {  # KEY FILE FIVE_MINUTE_ADDRESS. The bucket keys through Python, the system Python, curl's own SigV4; then the address.
  # Until Nov 16 only the 5-minute address ever worked: a pod went silent 5 minutes after its create and after any restart.
  if [ -n "${MSOKC_RV_SK:-}" ]; then
    for py in python3 /usr/bin/python3; do
      timeout 40 "$py" "$ROOT/bin/s3put.py" "$MSOKC_RV_S3" "$MSOKC_RV_REGION" "$MSOKC_RV_BUCKET" "$1" "$2" > "$ROOT/up.py.log" 2>&1 && return 0
    done
    timeout 40 curl -sS -f -m 30 --aws-sigv4 "aws:amz:${MSOKC_RV_REGION}:s3" --user "${MSOKC_RV_AK}:${MSOKC_RV_SK}" -T "$2" "${MSOKC_RV_S3%/}/${MSOKC_RV_BUCKET}/$1" > "$ROOT/up.curl.log" 2>&1 && return 0
  fi
  if [ -n "$3" ]; then timeout 40 curl -sS -f -m 25 -T "$2" "$3" >> "$ROOT/diag.err" 2>&1 && return 0; fi
  return 1
}
while true; do
  if [ "$n" -lt 2 ]; then sleep 3; elif [ "$n" -lt 8 ]; then sleep 15; else sleep 45; fi
  n=$((n + 1))
  [ "$END" -gt 0 ] && [ "$(date +%s)" -gt "$((END + 900))" ] && exit 0
  # The address first, alone, with nothing that can hang before it (node e8, Nov 15: after a restart no report came
  # home in 8 minutes and the node had to be deleted). Then the report, each command under a time limit.
  a="$ROOT/addr.txt"
  { echo "msokc-addr $POD pass $n at $(date -u +%H:%M:%S) boot ${BOOT:=$(date +%s)}"
    grep -a -E '^MSOKC-TUNNEL ' "$ROOT/runner.log" 2>/dev/null | tail -n 1; } > "$a" 2>&1
  { echo "routes: py $(tail -n 1 "$ROOT/up.py.log" 2>/dev/null | cut -c1-120) | curl $(tail -n 1 "$ROOT/up.curl.log" 2>/dev/null | cut -c1-120)"; } >> "$a" 2>&1
  up "diag/${POD}.addr.txt" "$a" "${MSOKC_ADDR_PUT:-}"
  f="$ROOT/diag.txt"
  T="timeout 8"
  {
    echo "msokc-diag $POD pass $n at $(date -u +%H:%M:%S) uid $(id -u) host $($T hostname)"
    echo "tools: $(command -v python3 flock setsid curl base64 gzip nvidia-smi 2>&1 | tr '\n' ' ')"
    echo "datasets: $($T ls -la /datasets 2>&1 | head -8 | tr '\n' ';')"
    echo "mounts: $(grep -i -E 'dataset|fuse|s3|goofys|rclone|jovyan|shm' /proc/mounts 2>&1 | cut -c1-160 | head -6 | tr '\n' ';')"
    echo "disk: $($T df -h / /home/jovyan /dev/shm 2>&1 | tail -n +2 | tr -s ' ' | tr '\n' ';')"
    echo "root: $($T ls "$ROOT" 2>&1 | tr '\n' ' ')"
    echo "gpus: $($T nvidia-smi -L 2>&1 | head -9 | cut -c1-60 | tr '\n' ';')"
    echo "procs: $($T pgrep -af 'queue_runner|cloudflared|rv_loop' 2>&1 | cut -c1-90 | head -6 | tr '\n' ';')"
    echo "--- runner.log (tail)"; $T tail -n 14 "$ROOT/runner.log" 2>&1 | cut -c1-200
    echo "--- rv.log (tail)"; $T tail -n 4 "$ROOT/rv.log" 2>&1 | cut -c1-200
  } > "$f" 2>&1
  up "diag/${POD}.txt" "$f" "$PUT"
done
'''

REAPER_SH = r'''#!/bin/bash
# msokc: from the deadline on, kill every process that holds a GPU device open, every 20 s. The container still bills.
END=$1
PROC=${MSOKC_PROC:-/proc}
KILL=${MSOKC_KILL:-kill}
echo $$ > "${MSOKC_HOME:-/home/jovyan/msokc}/pids/reaper.pid"
while [ "$(date +%s)" -lt "$END" ]; do sleep 5; done
while true; do
  for dir in "$PROC"/[0-9]*; do
    pid=${dir##*/}
    [ "$pid" = "$$" ] && continue
    if tr '\0' ' ' < "$dir/cmdline" 2>/dev/null | grep -q 'queue_runner.py'; then continue; fi
    for fd in "$dir"/fd/*; do
      case "$(readlink "$fd" 2>/dev/null)" in
        /dev/nvidia*) $KILL -9 "$pid" 2>/dev/null; break ;;
      esac
    done
  done
  sleep "${MSOKC_REAP_EVERY:-20}"
done
'''

RUN_SH = r'''#!/bin/bash
# msokc: the queue runner. Runs under flock, so a second start script cannot start a second runner.
cd "$MSOKC_ROOT" || exit 1
if [ -d "$MSOKC_JOBS" ] && [ -n "$(ls -A "$MSOKC_JOBS" 2>/dev/null)" ]; then
  mv "$MSOKC_JOBS" "$MSOKC_JOBS.old.$(date +%s)"
fi
mkdir -p "$MSOKC_JOBS"
echo $$ > "${MSOKC_HOME:-/home/jovyan/msokc}/pids/runner.pid"
if [ -x "$MSOKC_ENTRY" ]; then exec "$MSOKC_ENTRY" python3 queue_runner.py; fi
exec python3 queue_runner.py
'''

SCRIPT_BODY = r'''
ROOT=${MSOKC_HOME:-/home/jovyan/msokc}
RV_DIR=${MSOKC_RV_DIR:-/datasets/msokc-rv}
mkdir -p "$ROOT/bin" "$ROOT/job" "$ROOT/queue" "$ROOT/keep/hf" "$ROOT/keep/torch_ext" "$ROOT/tmp" "$ROOT/pids" || exit 0
export MSOKC_HOME="$ROOT"
export MSOKC_ROOT="$ROOT/job" MSOKC_JOBS="$ROOT/queue" MSOKC_KEEP="$ROOT/keep" MSOKC_PRISTINE="$ROOT/sglang-pristine"
export HF_HOME="$ROOT/keep/hf" TORCH_EXTENSIONS_DIR="$ROOT/keep/torch_ext" TMPDIR="$ROOT/tmp"
export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH
export MSOKC_ENTRY=${MSOKC_ENTRY:-/opt/nvidia/nvidia_entrypoint.sh}
decode() { printf %s "$1" | base64 -d | gzip -dc > "$2.tmp" && mv -f "$2.tmp" "$2"; }
decode "$MSOKC_RUNNER" "$ROOT/job/batch_runner.py"
decode "$MSOKC_VAST_RUNNER" "$ROOT/job/vast_runner.py"
decode "$MSOKC_QUEUE_RUNNER" "$ROOT/job/queue_runner.py"
unset MSOKC_RUNNER MSOKC_VAST_RUNNER MSOKC_QUEUE_RUNNER
cat > "$ROOT/bin/run_runner.sh" <<'MSOKC_EOF_RUN'
@RUN_SH@MSOKC_EOF_RUN
cat > "$ROOT/bin/rv_loop.sh" <<'MSOKC_EOF_RV'
@RV_LOOP_SH@MSOKC_EOF_RV
cat > "$ROOT/bin/reaper.sh" <<'MSOKC_EOF_REAP'
@REAPER_SH@MSOKC_EOF_REAP
cat > "$ROOT/bin/diag.sh" <<'MSOKC_EOF_DIAG'
@DIAG_SH@MSOKC_EOF_DIAG
cat > "$ROOT/bin/s3put.py" <<'MSOKC_EOF_S3'
@S3PUT_PY@MSOKC_EOF_S3
chmod +x "$ROOT/bin/run_runner.sh" "$ROOT/bin/rv_loop.sh" "$ROOT/bin/reaper.sh" "$ROOT/bin/diag.sh"
setsid "$ROOT/bin/diag.sh" "$RV_DIR" "$MSOKC_RV_POD" "${MSOKC_DIAG_PUT:-}" "$MSOKC_DEADLINE" > /dev/null 2>&1 < /dev/null &
setsid flock -n "$ROOT/pids/runner.lock" "$ROOT/bin/run_runner.sh" >> "$ROOT/runner.log" 2>&1 < /dev/null &
setsid flock -n "$ROOT/pids/rv.lock" "$ROOT/bin/rv_loop.sh" "$ROOT/runner.log" "$RV_DIR" "$MSOKC_RV_POD" $((MSOKC_DEADLINE + 86400)) >> "$ROOT/rv.log" 2>&1 < /dev/null &
setsid flock -n "$ROOT/pids/reaper.lock" "$ROOT/bin/reaper.sh" "$MSOKC_DEADLINE" >> "$ROOT/reaper.log" 2>&1 < /dev/null &
exit 0
'''

BIG = ('MSOKC_RUNNER', 'MSOKC_VAST_RUNNER', 'MSOKC_QUEUE_RUNNER')  # decoded to files, not exported


def build_script(env):
    """The start script for ENV ([(key, value)]). The same ENV gives the same text. It runs as root with bash at every
    start, returns in seconds and is safe to run twice: the runner, the address loop and the reaper each run under
    flock."""
    lines = ['#!/bin/bash', '# msokc queue pod start script (e2e_pod.py): holds the pod secret; deleted from the '
             'account when the pod ends']
    for key, value in env:
        if not re.fullmatch(r'[A-Z_][A-Z0-9_]{0,63}', key):
            raise Refused('Bad env name %r' % key)
        lines.append('%s%s=%s' % ('' if key in BIG else 'export ', key, shlex.quote(value)))
    body = (SCRIPT_BODY.replace('@RUN_SH@', RUN_SH).replace('@RV_LOOP_SH@', RV_LOOP_SH)
            .replace('@REAPER_SH@', REAPER_SH).replace('@DIAG_SH@', DIAG_SH).replace('@S3PUT_PY@', S3PUT_PY))
    return '\n'.join(lines) + '\n' + body


def pod_env(secret, deadline, minutes, margin, count, name, hf_token=None):
    """The pod env as queue_pod.queue_env makes it, plus the pod name for the rendezvous and the weights token."""
    env = qp.queue_env(secret, deadline, minutes, margin, count) + [('MSOKC_RV_POD', name)]
    if hf_token:
        env.append(('HF_TOKEN', hf_token))
    return env


def report_env(dataset_id, name):
    """What the pod needs to send its address and report home: two 5-minute addresses (made now) and the bucket's keys."""
    env = []
    for key, obj in (('MSOKC_DIAG_PUT', '%s%s.txt'), ('MSOKC_ADDR_PUT', '%s%s.addr.txt')):
        try:
            env.append((key, presigned(dataset_id, obj % (DIAG_PREFIX, name), 'upload')))
        except Exception as error:  # noqa: BLE001
            say('no object-store address for %s: %s' % (key, describe(error)))
    try:
        detail = read('/datasets/%s/' % dataset_id)
        keys, bucket = detail.get('access_key') or {}, detail.get('bucket') or {}
        if keys.get('secret_key') and keys.get('access_key') and bucket.get('bucket_name') and bucket.get('endpoint'):
            for value in (keys['secret_key'], keys['access_key']):
                if value not in bp.SECRETS:
                    bp.SECRETS.append(value)
            env += [('MSOKC_RV_S3', bucket['endpoint']), ('MSOKC_RV_REGION', RV_REGION),
                    ('MSOKC_RV_BUCKET', bucket['bucket_name']), ('MSOKC_RV_AK', keys['access_key']),
                    ('MSOKC_RV_SK', keys['secret_key'])]
        else:
            say('the dataset shows no bucket keys: the pod report has only the 5-minute address')
    except Exception as error:  # noqa: BLE001
        say('no bucket keys for the pod report: %s' % describe(error))
    return env


def rewrite_script(rec, hf_token=None, deadline=None):
    """Write the pod's start script again (new 5-minute addresses, the current upload code, a new end time if given):
    PUT /notebooks/init-script/{id}/. The container runs it at its next start."""
    deadline = deadline or rec['deadline_epoch']
    minutes = max(10.0, (deadline - time.time()) / 60) if deadline != rec['deadline_epoch'] else rec['minutes']
    env = pod_env(rec['secret'], deadline, minutes, rec['margin_s'], rec['count'], rec['queue'], hf_token)
    env += report_env(rec['dataset_id'], rec['queue'])
    script = build_script(env)
    if len(script.encode()) > SCRIPT_LIMIT:
        raise Refused('The start script would be %d bytes' % len(script.encode()))
    write('PUT', '/notebooks/init-script/%s/' % rec['script_id'], {'name': rec['script_name'], 'init_script': script})
    return len(script)


def create_body(name, disk_gb, dataset_id, image, app_id, sku_id, price_id, pubkey, group_id, script_id):
    """The body the provider's own console sends for a public image. The Spot plan's ids decide Spot."""
    return {'name': name, 'cluster_type': 'tir-cluster', 'notebook_type': 'new', 'notebook_url': '',
            'disk_size_in_gb': disk_gb, 'dataset_id_list': [dataset_id] if ATTACH_DATASET else [],
            'enable_ssh': False, 'add_ons': [],
            'is_pvc_encrypted': False, 'sfs_path': '/mnt/sfs', 'pfs_path': '/mnt/pfs', 'pfs_read_only': False,
            'instance_type': 'paid_usage', 'image_type': 'public', 'e2e_registry_image_url': image,
            'app_id': app_id, 'is_jupyterlab_enabled': False, 'sku_id': sku_id, 'sku_item_price_id': price_id,
            'public_key': [pubkey], 'security_group_id': group_id, 'init_script_id_list': [script_id]}


# the rendezvous

def newest_tunnel(names, secret, pod, since=0.0):
    """(url, unix time) of the newest rendezvous name for POD whose tag is the HMAC of its address under SECRET and
    whose time is not before SINCE (less SKEW); None if there is none. Anything else in the list is ignored."""
    best = None
    for item in names:
        m = RV_NAME.fullmatch(item)
        if not m or m.group('pod') != pod:
            continue
        url = 'https://%s.trycloudflare.com' % m.group('host')
        when = int(m.group('time'))
        if not vp.TUNNEL_FORM.fullmatch(url) or not hmac.compare_digest(m.group('tag'), vp.tag(secret, url)):
            continue
        if when < since - SKEW:
            continue
        if best is None or when > best[1]:
            best = (url, when)
    return best


def rendezvous_names(dataset_id):
    return object_names(read('/datasets/%s/objects/' % dataset_id))


DIAG_PREFIX = 'diag/'
RV_REGION = 'us-east-1'  # the region in E2E's own presigned addresses (read Nov 15)
DIAG_LINE = re.compile(r'^MSOKC-TUNNEL (https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com) ([0-9a-f]{32})$', re.M)
DIAG_SEEN = {}  # pod name -> the last report shown


def presigned(dataset_id, file_name, action):
    """E2E's object-store address for one object of the dataset (valid 5 minutes): action 'upload' or 'download'."""
    url = read('/datasets/%s/objects/urls/?file_name=%s&action=%s'
               % (dataset_id, file_name.replace('/', '%2F'), action))
    if isinstance(url, dict):
        url = next((v for v in url.values() if isinstance(v, str) and v.startswith('https://')), None)
    if not isinstance(url, str) or not url.startswith('https://'):
        raise RuntimeError('E2E gave no object-store address for %s' % file_name)
    return url


def read_diag(dataset_id, pod, folder=None):
    """The pod's own report (diag.sh), fetched through the object store; '' if there is none yet. New text is shown
    once and saved to FOLDER/diag.txt. Never raises: the report is a help, not a need."""
    try:
        listing = rows(read('/datasets/%s/objects/?prefix=%s' % (dataset_id, DIAG_PREFIX))) or []
        if not any(isinstance(o, dict) and o.get('name') == '%s%s.txt' % (DIAG_PREFIX, pod) for o in listing):
            return ''
        text = e2e_api.fetch_presigned(presigned(dataset_id, '%s%s.txt' % (DIAG_PREFIX, pod), 'download'))
    except Exception as error:  # noqa: BLE001
        say('the pod report could not be read: %s' % describe(error))
        return ''
    return _seen(pod, text, folder)


def read_addr(dataset_id, pod):
    """The pod's address object (diag.sh writes it before anything that can hang); '' if there is none. Never raises."""
    try:
        name = '%s%s.addr.txt' % (DIAG_PREFIX, pod)
        listing = rows(read('/datasets/%s/objects/?prefix=%s' % (dataset_id, DIAG_PREFIX))) or []
        if not any(isinstance(o, dict) and o.get('name') == name for o in listing):
            return ''
        return e2e_api.fetch_presigned(presigned(dataset_id, name, 'download'))
    except Exception:  # noqa: BLE001
        return ''


def _seen(pod, text, folder):
    if text != DIAG_SEEN.get(pod):
        DIAG_SEEN[pod] = text
        say('pod report:\n' + '\n'.join('    ' + line for line in text.splitlines()[:40]))
        if folder is not None:
            try:
                Path(folder, 'diag.txt').write_text(text)
            except OSError:
                pass
    return text


def tunnel_from_diag(text, secret):
    """The newest tunnel address in a pod report whose tag is right, or None."""
    for url, tag in reversed(DIAG_LINE.findall(text or '')):
        if hmac.compare_digest(tag, vp.tag(secret, url)):
            return url
    return None


# the container

def dig(data, *path):
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def check_details(details, want):
    """(hard, missing): what in the container's details differs from WANT, and what the details do not say."""
    hard, missing = [], []
    spot = details.get('is_spot_instance')
    if spot is None:
        missing.append('is_spot_instance')
    elif spot is not True:
        hard.append('the container is not Spot')
    price = dig(details, 'sku_details', 'plan', 'unit_price')
    if price is None:
        missing.append('the plan price')
    elif abs(num(price, -1) - want['rate']) > 1e-6:
        hard.append('the plan costs $%s an hour, not $%.2f' % (price, want['rate']))
    currency = dig(details, 'sku_details', 'plan', 'currency')
    if currency is not None and currency != 'USD':
        hard.append('the plan is priced in %s' % currency)
    sku = dig(details, 'sku_details', 'specs', 'sku_id')
    if sku is not None and str(sku) != str(want['sku_id']):
        hard.append('the container has sku %s, not %s' % (sku, want['sku_id']))
    image = details.get('e2e_registry_image_url')
    if image is None:
        missing.append('the image')
    elif not (str(image) == want['image'] or str(image).endswith(want['image'])):
        hard.append('the image is not the one asked for')
    return hard, missing


def verify_container(cid, want, tries=None):
    """Raise RuntimeError unless the container is Spot, at the plan's price, on the image. Fields the details lack
    are read again; a field that differs fails at once."""
    for attempt in range(tries or DETAIL_TRIES):
        hard, missing = check_details(container_details(cid), want)
        if hard:
            raise RuntimeError('The container does not match the request: %s' % '; '.join(hard))
        if not missing:
            return
        pause(DETAIL_PAUSE)
    raise RuntimeError('The container details never showed: %s' % ', '.join(missing))


def wait_ready(cid, limit, want_sku=None):
    """Poll the details until the status is `ready` (and, with WANT_SKU, the sku is that one: a resize can show
    the old details for a while). A pending Start can still report `stopped`, so that state only waits."""
    until = time.monotonic() + limit
    last, errors = None, 0
    while True:
        if STOPPING:
            raise RuntimeError('stopped by the operator before the queue opened')
        try:
            details = container_details(cid)
            errors = 0
        except ContainerGone:
            raise
        except RuntimeError as error:
            errors += 1
            if errors > 12:
                raise RuntimeError('E2E did not answer for the container details: %s' % describe(error))
            details = None
        if details is not None:
            status = str(details.get('status') or '').lower()
            if status != last:
                say('container %s: %s' % (cid, status or 'no status'))
                last = status
            if status in READY_DEAD:
                raise RuntimeError('The container is %s' % status)
            sku = dig(details, 'sku_details', 'specs', 'sku_id')
            if status == 'ready' and (want_sku is None or sku is None or str(sku) == str(want_sku)):
                return details
        if time.monotonic() >= until:
            raise RuntimeError('The container was not ready within %d minutes (last status: %s); its events are at '
                               'GET /notebooks/%s/events/' % (limit // 60, last, cid))
        pause(READY_EVERY)


def stop_and_wait(cid):
    """Stop the container and wait for `stopped`: the first half of a resize."""
    until = time.monotonic() + STOPPED_LIMIT
    asked = None
    errors = 0
    while True:
        try:
            status = container_status(cid)
            errors = 0
        except ContainerGone:
            raise
        except RuntimeError as error:  # E2E answers 502 now and then (node e8, Nov 15): no answer is no verdict
            errors += 1
            if errors > 12:
                raise
            say('no status (%s); asking again' % describe(error))
            pause(STOP_EVERY)
            continue
        if status == 'stopped':
            return
        if status not in ('stopping', 'terminating') and (asked is None or time.monotonic() - asked > STOP_EVERY * 3):
            write('PUT', '/notebooks/%s/actions/?action=Stop' % cid)
            asked = time.monotonic()
            say('stop requested (container %s is %s)' % (cid, status))
        if time.monotonic() >= until:
            raise RuntimeError('The container did not stop within %d minutes' % (STOPPED_LIMIT // 60))
        pause(STOP_EVERY)


def resize(cid, plan):
    """Change the stopped container's plan. It starts by itself afterwards: no Start."""
    body = {'cluster_type': 'tir-cluster', 'sku_id': plan['sku_id'], 'sku_item_price_id': plan['price_id']}
    for attempt in range(RESIZE_TRIES):
        try:
            write('PUT', '/notebooks/%s/' % cid, body)
            return
        except ReadOnlyToken:
            raise
        except e2e_api.E2EError as error:
            say('resize refused (%s)' % describe(error))
            if attempt == RESIZE_TRIES - 1:
                raise
            pause(STOP_EVERY)


def start_container(cid):
    """Start a stopped container whose plan stays as it is (a plan change starts it by itself: `resize`). Transient
    E2E errors are tried again."""
    for attempt in range(RESIZE_TRIES):
        try:
            write('PUT', '/notebooks/%s/actions/?action=Start' % cid)
            return
        except ReadOnlyToken:
            raise
        except e2e_api.E2EError as error:
            say('start refused (%s)' % describe(error))
            if attempt == RESIZE_TRIES - 1:
                raise
            pause(STOP_EVERY)


def end_container(cid, secret=None):
    """Stop, delete, and check that the container is gone from the project list (and, with SECRET, that its tunnel no
    longer answers). A Stop that fails or hangs never keeps the delete from running. True only when verified."""
    say('stopping container %s, then deleting it' % cid)
    for attempt in range(STOP_TRIES):
        try:
            write('PUT', '/notebooks/%s/actions/?action=Stop' % cid)
        except Exception as error:
            if not_found(error):
                break
            say('stop request %d failed: %s' % (attempt + 1, describe(error)))
            if attempt < STOP_TRIES - 1:
                pause(STOP_EVERY)
            continue
        until = time.monotonic() + STOP_WAIT
        while time.monotonic() < until:
            try:
                if container_status(cid) in ('stopped', 'stopping', 'terminating'):
                    break
            except Exception:
                break
            pause(STOP_EVERY)
        break
    until = time.monotonic() + GONE_LIMIT
    while True:
        try:
            write('DELETE', '/notebooks/%s/' % cid)
        except Exception as error:
            if not not_found(error):
                say('delete request failed: %s' % describe(error))
        try:
            listed = cid in listed_ids()
        except Exception as error:
            say('the container list could not be read: %s' % describe(error))
            listed = None
        if listed is False:
            break
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: E2E %s container %s' % ('still lists' if listed else 'would not list', cid))
            return False
        pause(GONE_EVERY)
    if secret and cid in vp.TUNNELS:
        until = time.monotonic() + TUNNEL_GONE_LIMIT
        while bp.proxy_get(cid, '/status', secret, timeout=15)[0]:
            if time.monotonic() >= until:
                say('DELETE NOT CONFIRMED: E2E dropped the container, but its runner still answers')
                return False
            pause(GONE_EVERY)
    say('delete verified: container %s is not in the project list%s' % (
        cid, ', and the tunnel no longer answers' if secret and cid in vp.TUNNELS else ''))
    return True


PARK_TRIES = 8


def park_container(cid, secret=None):
    """Stop the container and KEEP it with its workspace disk (the weights): the user's word of Nov 15, "keep the 900 GB
    weights disk". True only when E2E reports `stopped` on two reads and the runner no longer answers. E2E answers 502
    now and then (three times on Nov 17), so a failed call is retried and is never a verdict by itself. False means not
    confirmed: the caller deletes only a container that holds no kept disk (see `holds_kept_disk`)."""
    say('stopping container %s; it and its disk are kept (parked)' % cid)
    status = None
    for attempt in range(PARK_TRIES):
        try:
            stop_and_wait(cid)
            pause(STOP_EVERY)
            status = container_status(cid)
        except ContainerGone:
            say('PARK NOT CONFIRMED: E2E no longer lists container %s' % cid)
            return False
        except Exception as error:  # noqa: BLE001
            status = None
            say('park try %d of %d: no verdict (%s)' % (attempt + 1, PARK_TRIES, describe(error)))
            pause(STOP_EVERY)
            continue
        if status == 'stopped':
            break
        say('park try %d of %d: the container reads %s' % (attempt + 1, PARK_TRIES, status))
        pause(STOP_EVERY)
    if status != 'stopped':
        say('PARK NOT CONFIRMED (the container reads %s after %d tries)' % (status, PARK_TRIES))
        return False
    if secret and cid in vp.TUNNELS:
        until = time.monotonic() + TUNNEL_GONE_LIMIT
        while bp.proxy_get(cid, '/status', secret, timeout=15)[0]:
            if time.monotonic() >= until:
                say('PARK NOT CONFIRMED (the runner still answers)')
                return False
            pause(GONE_EVERY)
    say('parked: container %s is stopped and its runner is silent; the disk stays and bills' % cid)
    return True


def holds_kept_disk(rec):
    """A container whose record carries the park mark holds the disk the user said to keep (the weights); a parked
    pod keeps the mark through every resume, and only `park --off` clears it. No end path deletes a marked container:
    not the deadline, not the guard, not a failed bring-up, not a park that E2E would not confirm. Only
    `stop --delete-kept-disk` does (Nov 17: one failed status read used to end in a delete of the 900 GB disk)."""
    return bool(rec.get('park') or rec.get('stage') == 'parked')


def end_or_park(name, cid, rec, park, delete_kept=False):
    """The one place a session's container ends. Returns (verified, parked)."""
    keep = (park or holds_kept_disk(rec)) and not delete_kept
    if not keep:
        return end_container(cid, rec['secret']), False
    if park_container(cid, rec['secret']):
        return True, True
    try:
        gone = cid not in listed_ids()
    except Exception:  # noqa: BLE001
        gone = False
    if gone:
        say('container %s is gone from the project list (E2E ended it); nothing is left to park' % cid)
        return True, False
    say('PARK NOT CONFIRMED for container %s, which holds the kept disk: NOT deleting it. It may still bill for '
        'GPUs. Park it by hand now: python3 tools/gpu/safe_park_e9.py <spend file>' % cid)
    return False, False


def wants_park(name, rec):
    """The record on disk decides (the `park` command writes it while a controller runs)."""
    try:
        now = find_record(name)
    except Exception:  # noqa: BLE001
        now = None
    return bool((now or rec).get('park'))


def delete_script(rec):
    """Delete the start script (it holds the pod secret and the weights token). True once E2E accepts or no longer
    knows it."""
    script_id = rec.get('script_id')
    if script_id is None:
        return True
    for attempt in range(SCRIPT_TRIES):
        try:
            write('DELETE', '/notebooks/init-script/%s/' % script_id)
            say('deleted start script %s from the account%s' % (
                script_id, ' (it held the weights token)' if rec.get('hf_token') else ''))
            return True
        except Exception as error:
            if not_found(error):
                return True
            say('start script %s: delete failed: %s' % (script_id, describe(error)))
            if attempt < SCRIPT_TRIES - 1:
                pause(SCRIPT_PAUSE)
    say('START SCRIPT %s (%s) NOT DELETED: it holds the pod secret%s. Delete it in the E2E console.'
        % (script_id, rec.get('script_name'), ' and the weights token' if rec.get('hf_token') else ''))
    return False


# files

def pod_file(name):
    return qp.pod_file(name)


def find_record(name):
    for ident in job_record.ids('e2e'):
        try:
            rec = job_record.read('e2e', ident)
        except job_record.NoRecord:
            continue
        if rec.get('queue') == name:
            return rec
    return None


def load_state(name):
    """(pod.json as a dict or None, the job record). Refused if the record is missing."""
    try:
        pod = json.loads(pod_file(name).read_text())
    except (OSError, ValueError):
        pod = None
    rec = find_record(name)
    if rec is None:
        raise Refused('No E2E queue pod named %s has a job record (%s). `sweep` lists containers that nothing owns.'
                      % (name, job_record.home()))
    return pod, rec


def controller_alive(pod):
    pid = (pod or {}).get('controller_pid')
    try:
        with open('/proc/%d/cmdline' % int(pid), 'rb') as f:
            words = f.read().split(b'\0')
    except (OSError, TypeError, ValueError):
        return False
    return any(w.endswith(b'e2e_pod.py') for w in words) and (b'start' in words or b'adopt' in words)


def write_record(rec, **changes):
    rec.update(changes)
    job_record.write(rec)


def spend_line(rec, ended, minutes, cost, result):
    """The line for spend.md. The rate is the last GPU rate above zero (a parked end has a final phase at 0) plus the
    disk. After a `resume` the line starts at the resume and gives the disk cost of the parked time before it."""
    rate = next((r for _, r in reversed(rec['phases']) if r > 0), 0.0) + rec['disk_per_hour']
    if rec.get('parked_disk_usd') is not None:
        result += '; disk while parked before this run $%.2f' % rec['parked_disk_usd']
    return '| %s-%s | e2e %s | %d× H200 SXM spot, $%.2f/h (E2E, Chennai) | %.1f | about $%.2f | %s | %s |' % (
        time.strftime('%H:%M', time.gmtime(spend_start(rec))), time.strftime('%H:%M', time.gmtime(ended)),
        rec['id'], rec['count'], rate, minutes, cost, rec['purpose'].replace('|', '/'), result.replace('|', '/'))


def finish(rec, ended, jobs, verified, script_gone, why, records, parked=False):
    minutes_up = (ended - spend_start(rec)) / 60
    spent = cost_of(rec, ended)
    result = '%d jobs; %s; %s' % (jobs, describe(why) if isinstance(why, BaseException) else (why or 'ended'),
                                  ('PARKED: stopped, disk kept at $%.3f an hour' % rec['disk_per_hour']) if parked
                                  else 'delete verified' if verified else 'DELETE NOT VERIFIED')
    line = spend_line(rec, ended, minutes_up, spent, result)
    root = qp.records_root(rec['queue'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'spend.md').open('a') as f:
        f.write(mask(line) + '\n')
    if rec.get('spend_file'):
        with open(rec['spend_file'], 'a') as f:
            f.write(mask(line) + '\n')
    if records is not None and records.is_dir():
        bp.write_record(records, 'summary.json', dict(
            container_id=rec['id'], label=rec['label'], jobs_logged=jobs,
            ended_because=describe(why) if isinstance(why, BaseException) else why, delete_verified=verified,
            start_script_deleted=script_gone, parked=parked, minutes_billed=round(minutes_up, 1), phases=rec['phases'],
            disk_per_hour=round(rec['disk_per_hour'], 4), cost_so_far=round(spent, 2), spend_line=line,
            spend_from_epoch=rec.get('spend_from_epoch'), parked_disk_usd=rec.get('parked_disk_usd')))
    say('cost: about $%.2f (%.1f minutes, %s to verified %s, all of it counted as billed)'
        % (spent, minutes_up, 'resume' if rec.get('spend_from_epoch') else 'creation', 'stop; the disk bills on' if parked else 'delete'))
    print(mask(line), flush=True)
    if parked:
        return 0 if why in ('deadline', 'stopped by the operator') else 1
    if not verified:
        say('DELETE NOT VERIFIED for container %s: the guard stays armed. Check the E2E account now; '
            '`e2e_pod.py sweep --delete` ends a container that nothing owns.' % rec['id'])
        return 3
    if not script_gone and rec.get('hf_token'):
        return 5
    return 0 if why in ('deadline', 'stopped by the operator') else 1


# the guard: a detached process that ends the pod if the controller died and the deadline passed

def arm_guard(name, deadline, records):
    evidence, log_path = records / 'guard.json', records / 'guard.log'
    with log_path.open('a') as log:
        guard = subprocess.Popen([sys.executable, str(HERE / 'e2e_pod.py'), '_guard', '--name', name,
                                  '--deadline-epoch', repr(deadline), '--evidence', str(evidence)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(200):
        if guard.poll() is not None:
            raise RuntimeError('The deadline guard exited early; see %s' % log_path)
        try:
            state = json.loads(evidence.read_text())
            if state.get('state') == 'armed' and state.get('name') == name and state.get('pid') == guard.pid:
                return guard
        except (OSError, ValueError):
            pass
        time.sleep(.05)
    raise RuntimeError('The deadline guard did not arm')


def guard_pids(name):
    try:
        listed = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    pids = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(' ')
        words = args.split()
        if ('e2e_pod.py' in args and '_guard' in words and '--name' in words
                and words[words.index('--name') + 1:][:1] == [name] and pid.isdigit()):
            pids.append(int(pid))
    return [p for p in pids if p != os.getpid()]


def retire_guards(name, guard=None):
    if guard is not None and guard.poll() is None:
        guard.terminate()
        try:
            guard.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guard.kill()
    for pid in guard_pids(name):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def write_evidence(path, state):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(state, sort_keys=True) + '\n')
    os.replace(tmp, path)


# bring-up and watch

def wait_for_tunnel(rec, stop_by):
    """List the rendezvous dataset until a name with our tag appears and its tunnel answers /status."""
    cid, secret, name = rec['id'], rec['secret'], rec['queue']
    since = rec['phases'][-1][0]
    until = time.monotonic() + TUNNEL_LIMIT
    started = time.monotonic()
    while True:
        if STOPPING:
            raise RuntimeError('stopped by the operator before the queue opened')
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the runner answered')
        if time.monotonic() > until:
            raise RuntimeError('The runner did not answer within %d minutes' % (TUNNEL_LIMIT // 60))
        try:
            found = newest_tunnel(rendezvous_names(rec['dataset_id']), secret, name, since)
        except e2e_api.E2EError as error:
            say('rendezvous listing failed: %s' % describe(error))
            found = None
        if not found:
            url = (tunnel_from_diag(read_addr(rec['dataset_id'], name), secret)
                   or tunnel_from_diag(read_diag(rec['dataset_id'], name, rec.get('out')), secret))
            found = (url,) if url else None
        if found:
            vp.TUNNELS[cid] = found[0]
            status = bp.runner_status(cid, secret)
            if status is not None:
                say('runner answered through the tunnel after %d s' % (time.monotonic() - started))
                return status
        pause(TUNNEL_EVERY)


def bring_up(rec, plans):
    """From a created container to an open queue: verify, wait, resize if asked, wait for the tunnel, check the
    GPUs. Returns the runner's status."""
    cid = rec['id']
    first = plans['first']
    want = dict(rate=first['rate'], sku_id=first['sku_id'], image=rec['image'])
    verify_container(cid, want)
    say('container %s is Spot at $%.2f an hour, on the requested image' % (cid, first['rate']))
    wait_ready(cid, READY_LIMIT, first['sku_id'])
    if rec['via_resize'] and not rec.get('stage_first'):
        target = choose_plan(read('/gpu_service/sku/?service=notebook'), rec['count'], plans['max_rate'])
        say('one GPU is up; stopping it to resize to %d GPUs' % rec['count'])
        stop_and_wait(cid)
        if STOPPING:
            raise RuntimeError('stopped by the operator before the queue opened')
        resize(cid, target)
        write_record(rec, phases=rec['phases'] + [[time.time(), target['rate']]], stage='resizing')
        wait_ready(cid, READY_LIMIT, target['sku_id'])
        verify_container(cid, dict(want, rate=target['rate'], sku_id=target['sku_id']))
        say('container %s is up at %d GPUs, $%.2f an hour' % (cid, rec['count'], target['rate']))
    status = wait_for_tunnel(rec, rec['deadline_epoch'] - END_EARLY)
    if STOPPING:
        raise RuntimeError('stopped by the operator before the queue opened')
    return qp.wait_for_facts(cid, rec['secret'], status, rec['gpu'], live_count(rec), False)


def restart_up(rec, restart):
    """From a parked container to an open queue: the plan change (which starts it) or the Start action, then the same
    waits and checks as `bring_up`. RESTART holds the plan and the sku the container has now. Returns the runner's
    status."""
    cid, plan = rec['id'], restart['plan']
    DIAG_SEEN.pop(rec['queue'], None)
    vp.TUNNELS.pop(cid, None)
    if str(restart['sku_id']) != str(plan['sku_id']):
        say('resuming container %s with a plan change to %d GPUs' % (cid, plan['gpus']))
        resize(cid, plan)
    else:
        say('resuming container %s with the Start action' % cid)
        start_container(cid)
    wait_ready(cid, READY_LIMIT, plan['sku_id'])
    verify_container(cid, dict(rate=plan['rate'], sku_id=plan['sku_id'], image=rec['image']))
    say('container %s is up at %d GPUs, $%.2f an hour' % (cid, plan['gpus'], plan['rate']))
    status = wait_for_tunnel(rec, rec['deadline_epoch'] - END_EARLY)
    if STOPPING:
        raise RuntimeError('stopped by the operator before the queue opened')
    return qp.wait_for_facts(cid, rec['secret'], status, rec['gpu'], live_count(rec), False)


def live_count(rec):
    """GPUs the container has now: one while a --stage pod waits for its `resize`."""
    return 1 if rec.get('stage_first') else rec['count']


def follow_tunnel(rec, pod):
    cid = rec['id']
    try:
        found = newest_tunnel(rendezvous_names(rec['dataset_id']), rec['secret'], rec['queue'], rec['created_epoch'])
    except e2e_api.E2EError:
        found = None
    if not found:  # the pod's own report: the route that works when the dataset mount is read-only in the container
        url = (tunnel_from_diag(read_addr(rec['dataset_id'], rec['queue']), rec['secret'])
               or tunnel_from_diag(read_diag(rec['dataset_id'], rec['queue'], rec.get('out')), rec['secret']))
        found = (url,) if url else None
    if found and found[0] != vp.TUNNELS.get(cid):
        say('the tunnel moved; following it')
        vp.TUNNELS[cid] = found[0]
        qp.write_pod(rec['queue'], dict(pod, url=found[0]))
        pod['url'] = found[0]


def watch(rec, log, pod):
    """Until the deadline, a stop, or a dead or lost pod. Returns why it ended."""
    cid, secret, deadline = rec['id'], rec['secret'], rec['deadline_epoch']
    last_ok = last_api = time.monotonic()
    off_since = None
    while True:
        if STOPPING:
            return 'stopped by the operator'
        if time.time() >= deadline - END_EARLY:
            return 'deadline'
        now = time.monotonic()
        if now - last_api >= API_EVERY:
            last_api = now
            try:
                status = container_status(cid)
            except ContainerGone:
                return 'the container is gone'
            except Exception:
                status = None  # no answer is no verdict
            if status == 'ready':
                off_since = None
            elif status is not None:
                off_since = off_since if off_since is not None else now
                if now - off_since > DEAD_GRACE:
                    return 'the container left ready (%s); E2E may have reclaimed the Spot node' % status
        jobs = qp.poll_jobs(cid, secret)
        if jobs is not None:
            last_ok = now
            log.add(jobs)
        elif now - last_ok > LOST_LIMIT:
            follow_tunnel(rec, pod)
            if now - last_ok > UNREACHABLE_LIMIT:
                return 'the queue was unreachable for %d minutes' % (UNREACHABLE_LIMIT // 60)
        pause(WATCH_SECONDS)


def supervise(rec, records, plans=None, resumed=False, restart=None):
    """From the created container to its verified delete: the job record, the guard, bring-up, pod.json, the watch,
    the delete, the spend line. `start` runs it for a new pod, `adopt` (RESUMED) for one whose controller died,
    `resume` (RESTART) for a parked container it starts again. Returns the exit code."""
    name, cid = rec['queue'], rec['id']
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_stop)
    guard = failure = why = pod = None
    log = qp.Log(name, rec['label'])
    with vp.tunnel_routes():
        try:
            write_record(rec)
            if resumed or restart:
                retire_guards(name)
            guard = arm_guard(name, rec['deadline_epoch'], records)
            say('%s container %s; guard %d armed for %s UTC' % (
                'adopted' if resumed else 'resuming' if restart else 'created', cid, guard.pid,
                time.strftime('%H:%M', time.gmtime(rec['deadline_epoch']))))
            if resumed:
                pod = dict(resumed)
                if pod.get('url'):
                    vp.TUNNELS[cid] = pod['url']
                if pod.get('url') is None or bp.runner_status(cid, rec['secret']) is None:
                    follow_tunnel(rec, pod)
                pod['controller_pid'] = os.getpid()
            else:
                if restart:
                    restart_up(rec, restart)
                else:
                    bring_up(rec, plans)
                write_record(rec, stage='running')
                pod = dict(name=name, label=rec['label'], instance_id=cid, url=vp.TUNNELS[cid], secret=rec['secret'],
                           deadline_epoch=rec['deadline_epoch'],
                           job_deadline_epoch=rec['deadline_epoch'] - rec['margin_s'], controller_pid=os.getpid(),
                           gpu=vp.GPUS['h200'], count=live_count(rec), rate_per_hour=rec['phases'][-1][1],
                           created_epoch=rec['created_epoch'], where=rec['where'], kind='spot', once=0.0,
                           provider='e2e', container_name=rec['container_name'])
            qp.write_pod(name, pod)
            OPEN.append(1)
            say('queue %s is open until %s UTC (jobs must end by %s): python3 tools/gpu/pod_queue.py submit --pod %s '
                '...' % (name, time.strftime('%H:%M', time.gmtime(rec['deadline_epoch'])),
                         time.strftime('%H:%M', time.gmtime(rec['deadline_epoch'] - rec['margin_s'])), name))
            why = watch(rec, log, pod)
            say('closing the queue: %s' % why)
        except BaseException as error:
            failure = error
            say('ERROR: %s' % describe(error))
        if pod is not None:
            qp.write_pod(name, dict(pod, state='stopping'))
        try:
            jobs = qp.poll_jobs(cid, rec['secret']) if cid in vp.TUNNELS else None
            if jobs:
                log.add(jobs, final=True)
        except Exception:
            pass
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)  # nothing may cut the delete short
        verified, parked = end_or_park(name, cid, rec, wants_park(name, rec))
    ended = time.time()
    return close_books(rec, name, ended, len(log.done), verified, parked, failure or why, records, guard)


def close_books(rec, name, ended, jobs, verified, parked, why, records, guard=None):
    """After the container's end: the start script, the guards, pod.json, the spend line, the record. A parked
    container keeps its start script (a resume rewrites it) and its record (stage `parked`, GPU rate 0 from then on)."""
    script_gone = delete_script(rec) if (verified and not parked) else False
    if parked:
        rec = dict(rec, phases=rec['phases'] + [[ended, 0.0]])
    if verified:
        retire_guards(name, guard)
        try:
            pod_file(name).unlink()
        except OSError:
            pass
    code = finish(rec, ended, jobs, verified, script_gone, why, records, parked=parked)
    if parked:
        write_record(rec, stage='parked', parked_epoch=ended, park=True)
    elif verified:
        job_record.remove('e2e', rec['id'])
    return code


def end_by_record(name, pod, rec, why, spend_file=None, park=False, delete_kept=False):
    """What `stop` and the detached guard do when no controller runs: delete by the container id, or stop and keep it
    (PARK, or any container that holds the kept disk unless DELETE_KEPT), then the same end as `supervise`."""
    cid = rec['id']
    bp.SECRETS.append(rec['secret'])
    if spend_file:
        rec = dict(rec, spend_file=str(Path(spend_file).absolute()))
    log = qp.Log(name, rec['label'])
    if (pod or {}).get('url'):
        vp.TUNNELS[cid] = pod['url']
    with vp.tunnel_routes():
        try:
            jobs = qp.poll_jobs(cid, rec['secret']) if cid in vp.TUNNELS else None
            if jobs:
                log.add(jobs, final=True)
        except Exception:
            pass
        verified, parked = end_or_park(name, cid, rec, park, delete_kept)
    ended = time.time()
    records = qp.records_root(name) / str(rec.get('label'))
    return close_books(rec, name, ended, len(log.done), verified, parked, why, records)


# commands

def read_pubkey(path):
    try:
        text = Path(path).read_text().strip()
    except OSError:
        raise Refused('No public key file at %s (the pair is made with ssh-keygen; the private half is never read)'
                      % path) from None
    if not PUBKEY_FORM.fullmatch(text) or '\n' in text:
        raise Refused('%s does not hold one OpenSSH public key line' % path)
    return text


def key_core(text):
    return ' '.join(str(text).split()[:2])


def hf_pair(a):
    if not a.require_hf_token:
        return None
    token = os.environ.get('HF_TOKEN', '').strip()
    if not token:
        raise Refused('--require-hf-token: env HF_TOKEN is not set')
    if not re.fullmatch(r'[A-Za-z0-9_-]{8,200}', token):
        raise Refused('HF_TOKEN is malformed (letters, digits, - and _ only)')
    bp.SECRETS.append(token)  # masked in everything this tool prints or writes
    return token


def ensure_infrastructure(pubkey, dry_run):
    """The registered key text, the security group id, the image app id and the dataset id. Creates the key and the
    dataset when they are missing (not on a dry run, where the id is None)."""
    keys = rows(read('/ssh_keys/')) or []
    registered = [k for k in keys if isinstance(k, dict) and key_core(k.get('ssh_key', '')) == key_core(pubkey)]
    if registered:
        key_text = registered[0]['ssh_key']
    elif dry_run:
        say('dry run: the key is not registered; a real start registers it')
        key_text = pubkey
    else:
        label = '%s-%s' % (KEY_LABEL, secrets.token_hex(3))
        write('POST', '/ssh_keys/', {'label': label, 'ssh_key': pubkey})
        say('registered the public key as %s' % label)
        key_text = pubkey
    groups = rows(read('/security_groups/')) or []
    ssh_groups = [g for g in groups if isinstance(g, dict) and g.get('is_ssh_security_group')]
    if not ssh_groups or ssh_groups[0].get('id') is None:
        raise Refused('The project has no security group with is_ssh_security_group')
    group_id = ssh_groups[0]['id']
    app_id = BASE_OS_APP_ID
    apps = read('/gpu_service/image_apps/')
    if isinstance(apps, dict) and isinstance(apps.get('base_os'), dict) and apps['base_os'].get('id') is not None:
        app_id = apps['base_os']['id']
    else:
        for app in rows(apps) or []:
            if isinstance(app, dict) and app.get('id') is not None and any(
                    re.sub(r'[\s-]+', '_', str(app.get(k, '')).lower()) == 'base_os'
                    for k in ('name', 'app_name', 'slug', 'title', 'key')):
                app_id = app['id']
                break
        else:
            say('image app base_os not found in the list; using id %s' % BASE_OS_APP_ID)
    found = named(rows(read('/datasets/')), DATASET)
    if found and found[0].get('id') is not None:
        dataset_id = found[0].get('id')
    elif found:
        raise RuntimeError('E2E lists dataset %s without an id' % DATASET)
    elif dry_run:
        say('dry run: dataset %s does not exist; a real start creates it' % DATASET)
        dataset_id = None
    else:
        reply = write('POST', '/datasets/', {'name': DATASET, 'storage_type': 'managed'})
        dataset_id = as_id(extract_id(reply)) if extract_id(reply) else None
        if dataset_id is None:
            found = named(rows(read('/datasets/')), DATASET)
            dataset_id = found[0].get('id') if found else None
        if dataset_id is None:
            raise RuntimeError('E2E made dataset %s but gave no id' % DATASET)
        say('created dataset %s' % DATASET)
    return key_text, group_id, app_id, dataset_id


def find_container(cname):
    """The id of the container named CNAME, read twice a few seconds apart; None if there is none."""
    found = set()
    for attempt in range(2):
        try:
            found |= {str(c.get('id')) for c in container_list() if c.get('name') == cname}
        except Exception as error:
            say('the container list could not be read: %s' % describe(error))
        if attempt == 0:
            pause(DETAIL_PAUSE)
    return sorted(found)


DATASET_NOT_READY = 'datasets are either invalid or not ready'  # E2E's 400 for a dataset made seconds ago (seen Nov 15)
DATASET_TRIES = 8
DATASET_PAUSE = 20


def create_container(cname, body):
    """(container id, clear). CLEAR is False when the reply was unclear: the caller deletes what it finds.
    A dataset made a few seconds ago is refused as "not ready": that one answer is retried, and only while no
    container of this name exists."""
    for attempt in range(DATASET_TRIES):
        try:
            reply = write('POST', '/notebooks/', body)
            break
        except ReadOnlyToken:
            raise
        except Exception as error:
            found = find_container(cname)
            if not found and DATASET_NOT_READY in describe(error) and attempt + 1 < DATASET_TRIES:
                say('the dataset is not ready yet; trying the create again in %d s (%d of %d)'
                    % (DATASET_PAUSE, attempt + 1, DATASET_TRIES - 1))
                pause(DATASET_PAUSE)
                continue
            if not found:
                raise NoContainer(describe(error)) from None
            say('the create call failed (%s) but container %s exists' % (describe(error), ', '.join(found)))
            return found[0], False
    cid = extract_id(reply)
    if cid is None or not ID_FORM.fullmatch(cid):
        found = find_container(cname)
        if not found:
            raise NoContainer('E2E gave no container id and none is listed under %s' % cname)
        return found[0], False
    return cid, True


def cmd_start(a):
    name, count, minutes = a.name, a.gpus, a.minutes
    if not NAME_FORM.fullmatch(name) or not pod_queue.NAME.fullmatch(name):
        raise Refused('--name takes up to 32 lowercase letters, digits and hyphens, not ending in a hyphen')
    if not math.isfinite(minutes) or not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if a.via_resize and count == 1:
        raise Refused('--via-resize needs more than one GPU')
    if a.stage and not a.via_resize:
        raise Refused('--stage needs --via-resize')
    if not IMAGE_FORM.fullmatch(a.image):
        raise Refused('--image is not an image reference')
    disk_gb = a.disk_gb or (FREE_DISK_GB if count == 1 else 900)
    if not FREE_DISK_GB <= disk_gb <= 2000:
        raise Refused('--disk-gb must be between %d and 2000' % FREE_DISK_GB)
    if pod_file(name).exists():
        try:
            old = json.loads(pod_file(name).read_text())
        except (OSError, ValueError):
            old = {}
        if controller_alive(old):
            raise Refused('Queue pod %s is up already (controller pid %s)' % (name, old.get('controller_pid')))
        raise Refused('%s is left from a pod whose controller is gone; run `e2e_pod.py stop --name %s` first'
                      % (pod_file(name), name))
    credentials()
    token = hf_pair(a)
    pubkey = read_pubkey(a.ssh_key_file)
    secret = secrets.token_hex(32)
    bp.SECRETS.append(secret)
    max_rate = a.max_rate if a.max_rate is not None else count * RATE_MARGIN
    cname = PREFIX + name

    catalog = read('/gpu_service/sku/?service=notebook')
    target = choose_plan(catalog, count, max_rate)
    first = choose_plan(catalog, 1, FIRST_RATE_MAX) if a.via_resize else target
    disk_rate = disk_per_hour(disk_gb)
    # --stage: the pod stays at one GPU (a download costs $1 an hour there, $8 on eight) until `resize`, which does
    # its own money check for the larger plan. So the plan here is the one-GPU rate for all the minutes.
    paid = first if a.stage else target
    planned = (paid['rate'] + disk_rate) * minutes / 60
    if a.max_cost is not None and planned > a.max_cost:
        raise Refused('Refused: %g minutes at $%.2f an hour (disk $%.3f an hour) cost up to $%.2f, above --max-cost $%.2f'
                      % (minutes, paid['rate'], disk_rate, planned, a.max_cost))
    if a.balance is not None:
        vp.money_check(a.balance, paid['rate'] + disk_rate, minutes, 1 if a.stage else count,
                       (FIRST_RATE_MAX if a.stage else max_rate) + disk_rate)
    else:
        say('no --balance given: the balance floor is not checked')
    existing = [c for c in container_list() if str(c.get('name', '')).startswith(PREFIX)]
    if existing:
        raise Refused('A msokc- container exists already: %s. End it with `e2e_pod.py stop --name NAME`, or look with '
                      '`e2e_pod.py sweep`.' % '; '.join('id %s, %s, %s' % (c.get('id'), c.get('name'), c.get('status'))
                                                        for c in existing))
    key_text, group_id, app_id, dataset_id = ensure_infrastructure(pubkey, a.dry_run)

    margin = qp.margin_for(minutes)
    label = qp.LABEL_PREFIX + name + '-' + time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    script_name = '%s%s-%s' % (PREFIX, name, secrets.token_hex(3))
    deadline = time.time() + minutes * 60
    env = pod_env(secret, deadline, minutes, margin, count, name, token)
    if dataset_id is not None and not a.dry_run:
        try:  # the pod's report goes to this object; the address lives 5 minutes, enough for a warm start
            env.append(('MSOKC_DIAG_PUT', presigned(dataset_id, '%s%s.txt' % (DIAG_PREFIX, name), 'upload')))
        except Exception as error:  # noqa: BLE001
            say('no object-store address for the pod report: %s' % describe(error))
        try:  # the durable way home (a restart after a resize comes later than 5 minutes): the bucket's own keys
            detail = read('/datasets/%s/' % dataset_id)
            keys, bucket = detail.get('access_key') or {}, detail.get('bucket') or {}
            if keys.get('secret_key') and keys.get('access_key') and bucket.get('bucket_name') and bucket.get('endpoint'):
                for value in (keys['secret_key'], keys['access_key']):
                    if value not in bp.SECRETS:
                        bp.SECRETS.append(value)
                env += [('MSOKC_RV_S3', bucket['endpoint']), ('MSOKC_RV_REGION', RV_REGION),
                        ('MSOKC_RV_BUCKET', bucket['bucket_name']), ('MSOKC_RV_AK', keys['access_key']),
                        ('MSOKC_RV_SK', keys['secret_key'])]
            else:
                say('the dataset shows no bucket keys: the pod report has only the 5-minute address')
        except Exception as error:  # noqa: BLE001
            say('no bucket keys for the pod report: %s' % describe(error))
    script = build_script(env)
    if len(script.encode()) > SCRIPT_LIMIT:
        raise Refused('The start script would be %d bytes; E2E takes about 1 MiB' % len(script.encode()))
    start_plan = first
    body = create_body(cname, disk_gb, dataset_id, a.image, app_id, start_plan['sku_id'], start_plan['price_id'],
                       key_text, group_id, '<script id>')
    say('plan: %d x %s Spot at $%.2f an hour%s, disk %d GB ($%.3f an hour); %g minutes cost at most $%.2f; script %d '
        'bytes' % (count, CARD, target['rate'], (' (created at 1 GPU; it stays there at $%.2f an hour until `resize`)'
                                                 % first['rate']) if a.stage else
                   ' (created at 1 GPU, resized)' if a.via_resize else '', disk_gb,
                   disk_rate, minutes, planned, len(script)))
    plan = dict(name=name, label=label, container_name=cname, gpus=count, via_resize=a.via_resize, minutes=minutes,
                margin_s=margin, image=a.image, disk_gb=disk_gb, sku_id=target['sku_id'], price_id=target['price_id'],
                rate_per_hour=target['rate'], disk_per_hour=round(disk_rate, 4), planned_cost=round(planned, 2),
                script_bytes=len(script), hf_token=bool(token), balance_checked=a.balance is not None)
    if a.dry_run:
        shown = dict(body, public_key=['<public key>'])
        print(mask(json.dumps(dict(plan, dry_run=True, create_body=shown), indent=2)))
        return 0
    records = qp.records_root(name) / label
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'plan.json', plan)

    reply = write('POST', '/notebooks/init-script/', {'name': script_name, 'init_script': script})
    script_id = extract_id(reply)
    if script_id is None:
        raise RuntimeError('E2E made start script %s but gave no id; delete it in the console' % script_name)
    body['init_script_id_list'] = [as_id(script_id)]
    rec = dict(provider='e2e', id=None, label=label, secret=secret, out=str(qp.records_root(name)),
               deadline_epoch=deadline, gpu='h200', count=count, rate_per_hour=target['rate'], once=0.0,
               created_epoch=None, purpose='queue pod %s' % name,
               spend_file=str(Path(a.spend_file).absolute()) if a.spend_file else None, uploads_sent=True,
               allow_no_nvlink=False, kind='spot', where='E2E Chennai', minutes=minutes, credit_before=a.balance,
               queue=name, margin_s=margin, container_name=cname, script_id=script_id, script_name=script_name,
               dataset_id=dataset_id, disk_gb=disk_gb, disk_per_hour=disk_rate, via_resize=a.via_resize,
               image=a.image, hf_token=bool(token), stage='created', stage_first=bool(a.stage))
    created_at = time.time()
    try:
        cid, clear = create_container(cname, body)
    except NoContainer as error:
        say('E2E created no container: %s' % describe(error))
        delete_script(rec)
        return 4
    except BaseException as error:
        delete_script(rec)  # a read-only token or any other refusal: nothing was created
        raise error
    rec.update(id=cid, created_epoch=created_at, phases=[[created_at, start_plan['rate']]])
    if not clear:
        write_record(rec)
        say('the creation reply was unclear; deleting container %s' % cid)
        verified = end_container(cid)
        script_gone = delete_script(rec) if verified else False
        if verified:
            job_record.remove('e2e', cid)
        return 1 if verified else 3
    return supervise(rec, records, plans=dict(first=start_plan, max_rate=max_rate))


def cmd_stop(a):
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    credentials()
    pod, rec = load_state(a.name)
    if controller_alive(pod):
        say('asking the controller (pid %s) to close the queue and delete the container' % pod['controller_pid'])
        os.kill(int(pod['controller_pid']), signal.SIGTERM)
        until = time.monotonic() + STOP_REQUEST_WAIT
        while controller_alive(pod) and time.monotonic() < until:
            time.sleep(2)
        if controller_alive(pod):
            say('the controller is still working after %d minutes; see its output' % (STOP_REQUEST_WAIT // 60))
            return 3
        left = find_record(a.name)
        if left is not None and left.get('stage') == 'parked' and not a.delete_kept_disk:
            say('the controller parked the container (stopped, disk kept); the spend line is in %s'
                % (qp.records_root(a.name) / 'spend.md'))
            return 0
        if pod_file(a.name).exists() or left is not None:
            say('the controller ended without a verified end; ending here')
            if left is not None:
                rec = left
        else:
            say('stopped; the spend line is in %s' % (qp.records_root(a.name) / 'spend.md'))
            return 0
    else:
        say('no controller runs for %s; ending the container by its id' % a.name)
    kept = holds_kept_disk(rec)
    if kept and not a.delete_kept_disk:
        say('container %s holds the kept disk: `stop` parks it (stopped, disk kept). Only `stop --delete-kept-disk` '
            'deletes it and the disk, on the user\'s word.' % rec['id'])
        if rec.get('stage') == 'parked':
            say('it is parked already; nothing to do')
            return 0
    return end_by_record(a.name, pod, rec, 'stopped by the operator', a.spend_file, park=kept,
                         delete_kept=bool(a.delete_kept_disk))


def cmd_adopt(a):
    """Do what a dead controller left undone: the guard, the tunnel, queue.log, and the delete at the deadline."""
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    credentials()
    pod, rec = load_state(a.name)
    if controller_alive(pod):
        raise Refused('Queue pod %s has a controller (pid %s); `stop` ends it, `adopt` is for a dead one'
                      % (a.name, pod.get('controller_pid')))
    if a.spend_file:
        rec = dict(rec, spend_file=str(Path(a.spend_file).absolute()))
    bp.SECRETS.append(rec['secret'])
    cid = rec['id']
    if rec.get('stage') == 'parked':
        raise Refused('Queue pod %s is parked (stopped, disk kept). `stop` deletes it and its disk.' % a.name)
    if cid not in listed_ids():
        say('container %s is already gone; removed its pod.json and job record, and deleted its start script. No '
            'spend line: its end time is unknown; add one from the account.' % cid)
        delete_script(rec)
        retire_guards(a.name)
        try:
            pod_file(a.name).unlink()
        except OSError:
            pass
        job_record.remove('e2e', cid)
        return 1
    records = qp.records_root(a.name) / str(rec['label'])
    records.mkdir(parents=True, exist_ok=True)
    if rec.get('stage') != 'running' or pod is None:
        say('adopting container %s, which never opened its queue: ending it' % cid)
        return end_by_record(a.name, pod, rec, 'ended before its queue opened', a.spend_file)
    say('adopting queue pod %s (container %s); run this in the background' % (a.name, cid))
    return supervise(rec, records, resumed=pod)


def cmd_resume(a):
    """Start a parked container again (stopped, disk and weights kept) for --minutes, and run it as `start` does: a
    new end time in its start script, the guard, the tunnel, pod.json, the watch, and at the end a park (if the record
    is marked, as a parked pod is) or a delete. Changes nothing unless every check passes."""
    if not NAME_FORM.fullmatch(a.name) or not pod_queue.NAME.fullmatch(a.name):
        raise Refused('--name takes up to 32 lowercase letters, digits and hyphens, not ending in a hyphen')
    count, minutes = a.gpus, a.minutes
    if not math.isfinite(minutes) or not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if a.max_cost is None or a.balance is None:
        raise Refused('resume needs --max-cost and --balance')
    credentials()
    token = hf_pair(a)
    pod, rec = load_state(a.name)
    if controller_alive(pod):
        raise Refused('Queue pod %s has a controller (pid %s)' % (a.name, (pod or {}).get('controller_pid')))
    if rec.get('stage') != 'parked':
        raise Refused('Queue pod %s is not parked (stage %s): only a parked pod can resume' % (a.name, rec.get('stage')))
    cid = rec['id']
    listed = [c for c in container_list() if str(c.get('id')) == str(cid)]
    if not listed or str(listed[0].get('status') or '').lower() != 'stopped':
        raise Refused('E2E does not list container %s as stopped (%s)'
                      % (cid, listed[0].get('status') if listed else 'not listed'))
    current_sku = dig(container_details(cid), 'sku_details', 'specs', 'sku_id')
    if current_sku is None:
        raise Refused('The container details show no sku: cannot tell whether the plan changes')
    max_rate = a.max_rate if a.max_rate is not None else count * RATE_MARGIN
    plan = choose_plan(read('/gpu_service/sku/?service=notebook'), count, max_rate)
    disk_rate = rec['disk_per_hour']
    planned = (plan['rate'] + disk_rate) * minutes / 60
    if planned > a.max_cost:
        raise Refused('Refused: %g minutes at $%.2f an hour (disk $%.3f an hour) cost up to $%.2f, above --max-cost $%.2f'
                      % (minutes, plan['rate'], disk_rate, planned, a.max_cost))
    vp.money_check(a.balance, plan['rate'] + disk_rate, minutes, count, max_rate + disk_rate)
    now = time.time()
    deadline = now + minutes * 60
    margin = qp.margin_for(minutes)
    parked_for = max(0.0, now - (rec.get('parked_epoch') or now))
    parked_disk = disk_rate * parked_for / 3600
    say('plan: resume %s (container %s) at %d x %s Spot, $%.2f an hour, disk $%.3f an hour; %g minutes cost at most '
        '$%.2f; ends %s UTC; %s; disk while parked so far $%.2f' % (
            a.name, cid, count, CARD, plan['rate'], disk_rate, minutes, planned,
            time.strftime('%H:%M:%S', time.gmtime(deadline)),
            'plan change' if str(current_sku) != str(plan['sku_id']) else 'Start action', parked_disk))
    if a.dry_run:
        print(mask(json.dumps(dict(name=a.name, container=cid, gpus=count, sku_id=plan['sku_id'], rate_per_hour=plan['rate'],
                                   disk_per_hour=round(disk_rate, 4), minutes=minutes, planned_cost=round(planned, 2),
                                   deadline_epoch=round(deadline), deadline_utc=time.strftime('%H:%M:%S', time.gmtime(deadline)),
                                   via='plan change' if str(current_sku) != str(plan['sku_id']) else 'Start action',
                                   hf_token=bool(token), dry_run=True), indent=2)))
        return 0
    bp.SECRETS.append(rec['secret'])
    bigger = count == 1 and int(rec.get('count') or 1) > 1  # the record's target was larger: stage at one GPU
    rec = dict(rec, deadline_epoch=deadline, minutes=minutes, margin_s=margin, count=count, hf_token=bool(token))
    size = rewrite_script(rec, token, deadline=deadline)
    say('start script %s rewritten (%d bytes) with the end time %s UTC' % (
        rec['script_id'], size, time.strftime('%H:%M:%S', time.gmtime(deadline))))
    now = time.time()
    changes = dict(deadline_epoch=deadline, minutes=minutes, margin_s=margin, count=count, stage='running',
                   rate_per_hour=plan['rate'], phases=rec['phases'] + [[now, plan['rate']]], spend_from_epoch=now,
                   parked_disk_usd=round(parked_disk, 4), stage_first=bigger)
    if a.spend_file:
        changes['spend_file'] = str(Path(a.spend_file).absolute())
    write_record(rec, **changes)  # before the Start: from here on a failure ends the pod
    records = qp.records_root(a.name) / str(rec['label'])
    records.mkdir(parents=True, exist_ok=True)
    return supervise(rec, records, restart=dict(plan=plan, sku_id=current_sku))


def cmd_resize(a):
    """Change a live queue pod's GPU count: stop the container, change its plan, wait for it and for the runner's new
    tunnel, write the new rate into the record (the cost follows it) and into pod.json. The weights on the
    workspace disk stay; the container's own disk and every queued job go. The controller must be dead (kill -9
    it: `stop` and SIGTERM delete the container) and the deadline guard alive; run `adopt` afterwards.
    Why: a download costs $1 an hour on one GPU and $8 on eight (node e8, Nov 15)."""
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    credentials()
    pod, rec = load_state(a.name)
    if controller_alive(pod):
        raise Refused('Queue pod %s has a controller (pid %s). Kill it with -9 first (a plain kill makes it delete '
                      'the container); the deadline guard stays.' % (a.name, pod.get('controller_pid')))
    if not guard_pids(a.name):
        raise Refused('No deadline guard is alive for %s: run `adopt` first, kill -9 the new controller, then resize'
                      % a.name)
    if rec.get('stage') != 'running' or pod is None:
        raise Refused('Queue pod %s never opened its queue; `adopt` ends it' % a.name)
    bp.SECRETS.append(rec['secret'])
    cid, count = rec['id'], int(a.gpus)
    max_rate = a.max_rate if a.max_rate is not None else count * RATE_MARGIN
    plan = choose_plan(read('/gpu_service/sku/?service=notebook'), count, max_rate)
    now = time.time()
    deadline = rec['deadline_epoch']
    if a.minutes_left is not None:
        deadline = now + a.minutes_left * 60
        if deadline > rec['deadline_epoch'] + 1:
            raise Refused('The pod was made to end at %s UTC (its runner and its reaper hold that time): --minutes-left '
                          'can only shorten it' % time.strftime('%H:%M', time.gmtime(rec['deadline_epoch'])))
    spent = cost_of(rec, now)
    ahead = (plan['rate'] + rec['disk_per_hour']) * (deadline - now) / 3600
    growing = plan['rate'] > rec['phases'][-1][1]
    if growing and (a.max_cost is None or a.balance is None):
        raise Refused('Growing a pod needs --max-cost (the whole pod, creation to deadline) and --balance (live)')
    if a.max_cost is not None and spent + ahead > a.max_cost:
        raise Refused('Refused: $%.2f spent so far and %.0f minutes ahead at $%.2f an hour ($%.2f) pass --max-cost $%.2f'
                      % (spent, (deadline - now) / 60, plan['rate'] + rec['disk_per_hour'], ahead, a.max_cost))
    if a.balance is not None:
        vp.money_check(a.balance, plan['rate'] + rec['disk_per_hour'], (deadline - now) / 60, count,
                       max_rate + rec['disk_per_hour'])
    say('resizing container %s from %d to %d GPUs ($%.2f an hour); it ends at %s UTC (%.0f minutes); about $%.2f spent '
        'so far, at most $%.2f more' % (cid, live_count(rec), count, plan['rate'],
                                        time.strftime('%H:%M', time.gmtime(deadline)), (deadline - now) / 60, spent, ahead))
    if deadline != rec['deadline_epoch']:  # a new guard for the earlier end before the old ones go
        records = qp.records_root(a.name) / str(rec['label'])
        records.mkdir(parents=True, exist_ok=True)
        old_guards = guard_pids(a.name)
        guard = arm_guard(a.name, deadline, records)
        for pid in old_guards:
            if pid != guard.pid:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        write_record(rec, deadline_epoch=deadline)
        pod = dict(pod, deadline_epoch=deadline, job_deadline_epoch=deadline - rec['margin_s'])
        say('guard %d armed for %s UTC' % (guard.pid, time.strftime('%H:%M', time.gmtime(deadline))))
    qp.write_pod(a.name, dict(pod, state='resizing'))
    with vp.tunnel_routes():
        stop_and_wait(cid)
        resize(cid, plan)
        write_record(rec, phases=rec['phases'] + [[time.time(), plan['rate']]], count=count, stage_first=False)
        wait_ready(cid, READY_LIMIT, plan['sku_id'])
        verify_container(cid, dict(rate=plan['rate'], sku_id=plan['sku_id'], image=rec['image']))
        say('container %s is up at %d GPUs, $%.2f an hour' % (cid, count, plan['rate']))
        vp.TUNNELS.pop(cid, None)
        DIAG_SEEN.pop(a.name, None)
        status = wait_for_tunnel(rec, rec['deadline_epoch'] - END_EARLY)
        qp.wait_for_facts(cid, rec['secret'], status, rec['gpu'], count, False)
        pod = dict(pod, url=vp.TUNNELS[cid], count=count, rate_per_hour=plan['rate'])
        pod.pop('state', None)
        qp.write_pod(a.name, pod)
    say('queue %s answers at %d GPUs; now run: python3 tools/gpu/e2e_pod.py adopt --name %s' % (a.name, count, a.name))
    return 0


def cmd_park(a):
    """Mark a queue pod to be kept at its end: stopped, with its workspace disk (the weights), not deleted. The
    disk bills on (about $0.10 an hour for 900 GB). `park --off` clears the mark. `stop` always deletes."""
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    pod, rec = load_state(a.name)
    write_record(rec, park=not a.off)
    say('queue pod %s (container %s) will be %s at its end; disk $%.3f an hour'
        % (a.name, rec['id'], 'deleted' if a.off else 'STOPPED AND KEPT', rec['disk_per_hour']))
    return 0


def cmd_status(a):
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    pod = pod_queue.load(a.name)
    report = {k: v for k, v in pod.items() if k != 'secret'}
    report['controller_alive'] = controller_alive(pod)
    report['deadline_utc'] = time.strftime('%H:%M:%S', time.gmtime(pod['deadline_epoch']))
    try:
        credentials()
        details = container_details(str(pod.get('instance_id')))
        report['container'] = {'status': details.get('status'), 'is_spot_instance': details.get('is_spot_instance'),
                               'sku_id': dig(details, 'sku_details', 'specs', 'sku_id'),
                               'disk_size_in_gb': details.get('disk_size_in_gb')}
    except Exception as error:
        report['container'] = 'not read: %s' % describe(error)
    print(mask(json.dumps(report, indent=2)))
    return 0


def script_listing():
    """The account's start scripts as [(id, name)], or None if E2E's list could not be read (the route is a guess)."""
    try:
        items = rows(read('/notebooks/init-script/'))
    except e2e_api.E2EError as error:
        say('the start script list could not be read (%s); only scripts that job records name are known' % describe(error))
        return None
    if items is None:
        say('the start script list has a shape this tool cannot read')
        return None
    return [(str(i.get('id')), str(i.get('name'))) for i in items if isinstance(i, dict)]


def cmd_sweep(a):
    """List every msokc- container, start script and dataset; with --delete, end those that no live record owns."""
    credentials()
    records = {}
    for ident in job_record.ids('e2e'):
        try:
            records[ident] = job_record.read('e2e', ident)
        except job_record.NoRecord:
            continue
    containers = [c for c in container_list() if str(c.get('name', '')).startswith(PREFIX)]
    present = {str(c.get('id')) for c in containers}
    orphans = []
    for c in containers:
        cid = str(c.get('id'))
        owner = records.get(cid)
        if owner:
            late = time.time() - owner['deadline_epoch']
            say('container %s %s (%s): owned by pod %s%s' % (
                cid, c.get('name'), c.get('status'), owner.get('queue'),
                ', %d s PAST ITS DEADLINE: run `e2e_pod.py stop --name %s`' % (late, owner.get('queue'))
                if late > GUARD_GRACE else ''))
        else:
            say('container %s %s (%s): NOT OWNED by any job record' % (cid, c.get('name'), c.get('status')))
            orphans.append(cid)
    for ident, owner in records.items():
        if ident not in present:
            say('job record e2e-%s (pod %s) has no container: `e2e_pod.py stop --name %s` clears it'
                % (ident, owner.get('queue'), owner.get('queue')))
    owned_scripts = {str(r.get('script_id')) for r in records.values()}
    scripts = script_listing()
    orphan_scripts = []
    for sid, sname in scripts or []:
        if sname.startswith(PREFIX):
            if sid in owned_scripts:
                say('start script %s %s: owned' % (sid, sname))
            else:
                say('start script %s %s: NOT OWNED' % (sid, sname))
                orphan_scripts.append(sid)
    for d in rows(read('/datasets/')) or []:
        if isinstance(d, dict) and str(d.get('name', '')).startswith(PREFIX):
            say('dataset %s %s: kept (every pod reuses it)' % (d.get('id'), d.get('name')))
    if not (orphans or orphan_scripts):
        say('nothing to delete')
        return 0
    if not a.delete:
        say('%d container(s) and %d start script(s) have no owner; run again with --delete to remove them'
            % (len(orphans), len(orphan_scripts)))
        return 1
    bad = 0
    for cid in orphans:
        if not end_container(cid):
            bad += 1
    for sid in orphan_scripts:
        if not delete_script(dict(script_id=sid, script_name='orphan')):
            bad += 1
    return 3 if bad else 0


def cmd_guard(a, sleep=time.sleep, mono=time.monotonic):
    """The detached guard: 150 s after the deadline, end the pod if its record still stands."""
    if not NAME_FORM.fullmatch(a.name):
        raise Refused('Bad pod name')
    deadline = float(a.deadline_epoch)
    remaining = deadline - time.time()
    if not math.isfinite(deadline) or remaining > GUARD_MAX_SECONDS:
        raise Refused('The deadline must be finite and at most %d seconds ahead' % GUARD_MAX_SECONDS)
    credentials()
    at = mono() + max(0.0, remaining) + GUARD_GRACE  # from here on the wall clock cannot move the deadline
    evidence = Path(a.evidence)
    state = dict(state='armed', name=a.name, pid=os.getpid(), deadline_epoch=deadline)
    write_evidence(evidence, state)
    while mono() < at:
        sleep(min(30.0, max(0.05, at - mono())))
    waited = mono() + GUARD_WAIT
    while True:
        try:
            pod, rec = load_state(a.name)
        except Refused:
            write_evidence(evidence, dict(state, state='done', note='no record: the controller ended the pod'))
            return 0
        if not controller_alive(pod) or mono() >= waited:
            break
        sleep(10)
    if rec.get('stage') == 'parked':
        write_evidence(evidence, dict(state, state='done', note='the pod is parked: stopped, disk kept'))
        return 0
    write_evidence(evidence, dict(state, state='ending', at=time.time()))
    code = end_by_record(a.name, pod, rec, 'the guard ended the pod after its deadline', park=bool(rec.get('park')))
    write_evidence(evidence, dict(state, state='ended' if code in (0, 1, 5) else 'failed', code=code, at=time.time()))
    return code


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('start', help='create a queue pod and watch it until it ends')
    s.add_argument('--name', required=True)
    s.add_argument('--gpus', type=int, choices=(1, 2, 4, 8), required=True)
    s.add_argument('--minutes', type=float, required=True, help='the pod\'s whole life from the create call')
    s.add_argument('--disk-gb', type=int, help='default 200 for 1 GPU, 900 otherwise; billed above 200 GB')
    s.add_argument('--via-resize', action='store_true', help='create at 1 GPU, stop, resize to --gpus (less balance)')
    s.add_argument('--stage', action='store_true',
                   help='with --via-resize: open the queue at 1 GPU and stay there (downloads at $1 an hour); '
                        '`resize` grows it later')
    s.add_argument('--image', default=IMAGE)
    s.add_argument('--max-rate', type=float, help='dollars an hour for the plan; default the GPU count plus 5%%')
    s.add_argument('--max-cost', type=float, help='refuse if the planned cost passes this many dollars')
    s.add_argument('--balance', type=float, help='the live E2E balance in dollars; refuses under the floor')
    s.add_argument('--require-hf-token', action='store_true', help='pass env HF_TOKEN to the pod as HF_TOKEN')
    s.add_argument('--ssh-key-file', default=str(DEFAULT_PUBKEY), help='a public key (SSH itself is never used)')
    s.add_argument('--spend-file', help='also append the spend line here')
    s.add_argument('--dry-run', action='store_true', help='read the catalog and lists, print the plan, change nothing')
    t = sub.add_parser('stop', help='close the queue, end the container (delete; a kept-disk pod is parked), verify, '
                                    'write the spend line')
    t.add_argument('--name', required=True)
    t.add_argument('--spend-file')
    t.add_argument('--delete-kept-disk', action='store_true',
                   help='also delete a container that holds the kept disk (the weights): on the user\'s word only')
    d = sub.add_parser('adopt', help='take over a pod whose controller died')
    d.add_argument('--name', required=True)
    d.add_argument('--spend-file')
    r = sub.add_parser('resize', help='change a live pod\'s GPU count (controller dead, guard alive); then adopt')
    r.add_argument('--name', required=True)
    r.add_argument('--gpus', type=int, choices=(1, 2, 4, 8), required=True)
    r.add_argument('--max-rate', type=float, help='dollars an hour for the plan; default the GPU count plus 5%%')
    r.add_argument('--minutes-left', type=float, help='end the pod this many minutes from now (only earlier)')
    r.add_argument('--max-cost', type=float, help='refuse if the whole pod, creation to deadline, passes this')
    r.add_argument('--balance', type=float, help='the live E2E balance in dollars; refuses under the floor')
    c = sub.add_parser('resume', help='start a parked container again for --minutes; it ends parked or deleted by its mark')
    c.add_argument('--name', required=True)
    c.add_argument('--gpus', type=int, choices=(1, 2, 4, 8), required=True)
    c.add_argument('--minutes', type=float, required=True, help='from now to the new end time')
    c.add_argument('--max-rate', type=float, help='dollars an hour for the plan; default the GPU count plus 5%%')
    c.add_argument('--max-cost', type=float, required=True, help='refuse if the planned cost passes this many dollars')
    c.add_argument('--balance', type=float, required=True, help='the live E2E balance in dollars; refuses under the floor')
    c.add_argument('--require-hf-token', action='store_true', help='pass env HF_TOKEN to the pod as HF_TOKEN')
    c.add_argument('--spend-file', help='also append the spend line here')
    c.add_argument('--dry-run', action='store_true', help='print the plan, change nothing')
    k = sub.add_parser('park', help='keep the container (stopped) and its disk at the end; `stop` deletes')
    k.add_argument('--name', required=True)
    k.add_argument('--off', action='store_true', help='clear the mark: delete at the end, as before')
    u = sub.add_parser('status')
    u.add_argument('--name', required=True)
    w = sub.add_parser('sweep', help='list every msokc- container, start script and dataset')
    w.add_argument('--delete', action='store_true', help='delete containers and scripts that no live record owns')
    g = sub.add_parser('_guard', help=argparse.SUPPRESS)
    g.add_argument('--name', required=True)
    g.add_argument('--deadline-epoch', required=True)
    g.add_argument('--evidence', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    commands = dict(start=cmd_start, stop=cmd_stop, adopt=cmd_adopt, status=cmd_status, sweep=cmd_sweep,
                    resize=cmd_resize, park=cmd_park, resume=cmd_resume, _guard=cmd_guard)
    try:
        return commands[a.command](a)
    except Refused as error:
        print(mask(error), file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(mask(error), file=sys.stderr)
        return 1
    except Exception:
        print(mask(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
