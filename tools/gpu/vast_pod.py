"""Run one batch job on a fresh Vast.ai instance over HTTPS only: no ssh, no open port. The Vast twin of
batch_pod.py, whose bundle, money, download and record helpers it imports.

  python3 tools/gpu/vast_pod.py offers [--gpu h200|h100] [--count 1|8] [--interruptible] [--all]
  python3 tools/gpu/vast_pod.py list
  python3 tools/gpu/vast_pod.py run --gpu h200|h100 --count 1|2|8 --minutes N --cmd '...' --out DIR
          [--path P ...] [--upload FILE ...] [--upload-ignored results/lab-inputs/F ...] [--offer ID] [--interruptible [--bid X]] [--max-price X]
          [--disk-gb N] [--min-ram-gb N] [--min-reliability R] [--min-down-mbps M] [--any-host]
          [--allow-no-nvlink] [--purpose TEXT] [--spend-file PATH] [--dry-run]
  python3 tools/gpu/vast_pod.py status INSTANCE
  python3 tools/gpu/vast_pod.py destroy INSTANCE
  python3 tools/gpu/vast_pod.py attach INSTANCE | --all

`run`, in this order:
  1. Bundles the repo files under each --path (none by default: an empty bundle) as batch_pod.py does, with the
     same refusals.
  2. Reads the credit and the market. Picks the cheapest offer that passes every filter (SXM board: "H200" or
     "H100 SXM" at 700 W, never NVL or PCIe; CUDA 13.0 or newer; enough disk, RAM, download speed and
     reliability; a verified host unless --any-host; for 8 GPUs an NVLink figure), or the one --offer names.
     Refuses under MIN_BALANCE, or when N minutes at that price would take the credit under it.
  3. Creates the instance: the judge's image, runtype "args" with a start command that only decodes the runners
     and starts vast_runner.py, the runners and the bundle in env, a fresh 32-byte job secret, label
     msokc-vast-<time>-<hex>. At once it writes the job record ~/.msokc-jobs/vast-INSTANCE.json (owner-only;
     job_record.py): the secret, the results folder, the deadline, the rate and the rest that `attach` needs. Arms
     the off-instance guard within seconds of the creation reply.
  4. Reads the container log through Vast's logs API until the runner prints its tunnel address with the right
     HMAC tag, then polls the runner's /status there, checks the GPUs (and for 8 GPUs that every pair has NVLink),
     sends any --upload files and downloads every output file, checking each SHA-256. If the tunnel fails, it
     takes small results from the log instead.
  5. Destroys the instance and verifies it: the instance's own record is gone, the account's instance list lacks
     it, and the tunnel no longer answers. Any failure after step 3 still runs step 5. Prints and records the cost
     and one spend line (format of research/2026-11-12/spend.md); --spend-file appends it there. Then it removes
     the job record.

`attach INSTANCE` (or `attach --all`, every record at once) finishes a job whose `run` died with the machine that
launched it (a restart kills every local process, the guard too, and keeps the disk). It reads the job record,
re-arms the guard, and does step 4 and 5 again: waits for the job, downloads with the same checks, destroys and
verifies, writes summary.json and the spend line (appended to the recorded --spend-file), removes the record.
Cases: the instance is already gone (says so, removes the record, exit 1: its results are lost); the job ended
before the attach (downloads at once); the uploads were not all sent (the job cannot run: destroys the instance
and says why); the deadline has passed (looks for results for ATTACH_GRACE seconds, then destroys). `list` marks
each instance "has a record" or "no record: results cannot be fetched". A queue pod's record is for
`queue_pod.py adopt` and `stop`, not for `attach`.

The runner kills the job MARGIN seconds before the deadline and, at the deadline, destroys its own instance with
the per-instance key Vast gives every container. The off-instance guard destroys it too, if this machine is still
up. The account key (env VAST_API_KEY) goes only to console.vast.ai and is never printed or written.

Exit codes: 0 job exited 0, results fetched, destroy verified; 1 any other end with the destroy verified; 2 refused
before creating anything (`attach`: no record for that instance); 3 destroy NOT verified (the guard stays armed: check the account now); 4 Vast created no
instance.
"""
import argparse
import base64
import gzip
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

import batch_pod as bp
import job_record
import lab_inputs
from batch_pod import Refused, describe, mask, say
from batch_runner import safe_relpath

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
VAST_RUNNER = HERE / 'vast_runner.py'
MIN_BALANCE = bp.MIN_BALANCE  # the floor, from lab_create.py; never lower it

API = 'https://console.vast.ai/api'
API_HOST = 'console.vast.ai'
KEY_FORM = re.compile(r'[A-Za-z0-9]{32,128}\Z')
INSTANCE_ID = re.compile(r'[0-9]{1,12}\Z')
LABEL_PREFIX = 'msokc-vast-'
RECORDS = 'batch_vast'  # DIR/batch_vast/ holds this tool's records

GPUS = {'h200': 'H200', 'h100': 'H100 SXM',  # Vast's names of the SXM boards: the only ones for a speed number
        'h200nvl': 'H200 NVL'}  # 600 W H200s on NVLink bridges, asked for by name only: behaviour, memory, routes; never a speed number
SMI = {'h200': bp.GPUS['h200'], 'h100': bp.GPUS['h100'], 'h200nvl': bp.GPUS['h200nvl']}  # what nvidia-smi prints on those boards
NOT_SXM = ('h200nvl',)  # kinds the SXM power filter does not apply to
SXM_WATTS = 690  # SXM boards report 700 W; NVL and PCIe cards 350-600 W
MIN_CUDA = 13.0  # the image is CUDA 13.0: driver 580 or newer
IMAGE_GB = 16.1  # compressed size of the judge's image (registry manifest, Nov 12)
HOURS_PER_MONTH = 720  # Vast's storage price is $ per GB-month; its diskHour figures divide by 720

START = ("bash -c 'mkdir -p /workspace/job && cd /workspace/job"
         " && printf %s \"$MSOKC_RUNNER\" | base64 -d | gzip -dc > batch_runner.py"
         " && printf %s \"$MSOKC_VAST_RUNNER\" | base64 -d | gzip -dc > vast_runner.py"
         " && export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH && exec python3 vast_runner.py'")

MIN_MINUTES, MAX_MINUTES = 10, 240
RATE_LIMIT_PER_GPU = 5.60  # as batch_pod: above it only with an explicit --max-price
ENV_LIMIT = 32_000  # Vast refuses a create whose env passes 32 KB: "invalid env arguments, total length > 32KB" (Nov 12)
ENV_BUDGET = 31_500  # what we send at most, as docker flags; a 30,316-byte request passed, an 88,720-byte one did not
REQUEST_BUDGET = ENV_BUDGET  # changed Nov 13: the limit is on env, so env_size() is what we bound
GUARD_MAX_SECONDS = MAX_MINUTES * 60 + 600
ATTACH_GRACE = 300  # `attach` after the deadline: seconds to look for results before it destroys the instance
POLL_SECONDS = 15
API_EVERY = 30
LOG_EVERY = 20
START_LIMIT = 25 * 60
LOST_LIMIT = 5 * 60
GONE_LIMIT = 180
GONE_EVERY = 10
RECHECK_SECONDS = 10
LOG_TAIL = '3000'
USER_AGENT = 'msokc-vast-pod/1'
DEAD_STATES = ('exited', 'offline', 'unknown')  # Vast: from these an instance never reaches running

TUNNEL_FORM = re.compile(r'https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com\Z')
TUNNELS = {}  # instance id -> tunnel base URL, for batch_pod's HTTP helpers


class VastError(RuntimeError):
    def __init__(self, code, text):
        super().__init__('Vast HTTP %s: %s' % (code, text))
        self.code = code


# the API

def credential():
    key = os.environ.get('VAST_API_KEY', '')
    if not KEY_FORM.fullmatch(key):
        raise Refused('No Vast credential: env VAST_API_KEY is unset or malformed.')
    if key not in bp.SECRETS:
        bp.SECRETS.append(key)  # batch_pod.mask hides it in all we print or write
    return key


def api(method, path, params=None, body=None, version='v0', timeout=30):
    """One call to console.vast.ai with the account key; the parsed JSON reply. Never follows a redirect."""
    url = '%s/%s%s' % (API, version, path)
    if params:
        url += '?' + urllib.parse.urlencode(params)
    if urllib.parse.urlsplit(url).hostname != API_HOST:
        raise RuntimeError('Refusing to send the key to another host')
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={
        'Authorization': 'Bearer ' + credential(), 'Accept': 'application/json', 'Content-Type': 'application/json',
        'User-Agent': USER_AGENT})
    try:
        with bp.OPENER.open(request, timeout=timeout) as response:
            text = response.read(8 << 20)
    except urllib.error.HTTPError as error:
        try:
            reply = json.loads(error.read(65536) or b'{}')
            text = '%s %s' % (reply.get('error', ''), reply.get('msg') or reply.get('detail') or '')
        except (ValueError, AttributeError, OSError):
            text = ''
        raise VastError(error.code, mask(text.strip())[:200]) from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise RuntimeError('Vast request failed (%s); key and reply withheld' % type(error).__name__) from None
    try:
        return json.loads(text)
    except ValueError:
        raise RuntimeError('Vast sent a reply that is not JSON') from None


def read_credit():
    me = api('GET', '/users/current/')  # the reply holds the key itself: keep only the credit
    try:
        return float(me['credit'])
    except (KeyError, TypeError, ValueError):
        raise RuntimeError('Vast sent no credit figure') from None


def instance(instance_id):
    """The instance's record, or None once Vast no longer knows it."""
    try:
        reply = api('GET', '/instances/%s/' % instance_id)
    except VastError as error:
        if error.code == 404:
            return None
        raise
    record = reply.get('instances') if isinstance(reply, dict) else None
    return record if isinstance(record, dict) and record else None


def all_instances():
    """Every instance in the account (v1 list, 25 a page)."""
    found, token = [], None
    for _ in range(40):
        params = {'limit': 25}
        if token:
            params['after_token'] = token
        reply = api('GET', '/instances/', params, version='v1')
        found += [i for i in reply.get('instances') or [] if isinstance(i, dict)]
        token = reply.get('next_token')
        if not token:
            return found
    raise RuntimeError('The instance list did not end after 40 pages')


def find_instances(label):
    return sorted(str(i['id']) for i in all_instances() if i.get('label') == label and 'id' in i)


def logs_text(instance_id, tail=LOG_TAIL, opener=None):
    """The container log's tail, or '' while Vast has not put it up yet. The key goes only to Vast; the log
    itself comes from the URL Vast returns, fetched with no credential."""
    reply = api('PUT', '/instances/request_logs/%s/' % instance_id, body={'tail': str(tail)})
    url = reply.get('result_url') if isinstance(reply, dict) else None
    if not isinstance(url, str) or urllib.parse.urlsplit(url).scheme != 'https':
        return ''
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    for _ in range(4):
        try:
            with (opener or urllib.request.urlopen)(request, timeout=60) as response:
                return response.read(32 << 20).decode('utf-8', 'replace')
        except urllib.error.HTTPError as error:
            if error.code not in (403, 404):
                return ''
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(3)
    return ''


# offers

def search(gpu, count, interruptible=False, limit=500):
    query = {'gpu_name': {'eq': GPUS[gpu]}, 'num_gpus': {'eq': count}, 'rentable': {'eq': True},
             'rented': {'eq': False}, 'verified': {}, 'external': {}, 'type': 'bid' if interruptible else 'on-demand',
             'limit': limit}
    reply = api('GET', '/bundles/', {'q': json.dumps(query)})
    offers = reply.get('offers') if isinstance(reply, dict) else None
    if not isinstance(offers, list):
        raise RuntimeError('Vast sent no offer list')
    return [normal(o) for o in offers if isinstance(o, dict)]


def number(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def normal(o):
    """The fields we judge an offer by, in our units."""
    return dict(id=str(o.get('id')), gpu=o.get('gpu_name'), count=int(number(o.get('num_gpus'))),
                gpu_price=number(o.get('dph_base')), min_bid=number(o.get('min_bid')),
                storage_month=number(o.get('storage_cost')), ram_gb=number(o.get('cpu_ram')) / 1000,
                disk_gb=number(o.get('disk_space')), down_mbps=number(o.get('inet_down')),
                up_mbps=number(o.get('inet_up')), down_per_gb=number(o.get('inet_down_cost')),
                reliability=number(o.get('reliability2', o.get('reliability'))),
                verified=o.get('verification') == 'verified', where=o.get('geolocation') or '?',
                nvlink_gbs=number(o.get('bw_nvlink')), watts=number(o.get('gpu_max_power')),
                cuda=number(o.get('cuda_max_good')), driver=o.get('driver_version'),
                days=number(o.get('duration')) / 86400, machine=o.get('machine_id'), host=o.get('host_id'),
                static_ip=bool(o.get('static_ip')))


def hourly(offer, disk_gb, bid=None):
    """$ per hour while the instance exists: GPUs (or the bid) plus the disk."""
    return (bid if bid is not None else offer['gpu_price']) + offer['storage_month'] * disk_gb / HOURS_PER_MONTH


def problems(offer, gpu, count, disk_gb, min_ram_gb, minutes, min_rel, min_down, any_host, allow_no_nvlink):
    """Why OFFER does not fit the job; [] when it does."""
    found = []
    if offer['gpu'] != GPUS[gpu] or offer['count'] != count:
        found.append('%d x %s' % (offer['count'], offer['gpu']))
    if offer['watts'] < SXM_WATTS and gpu not in NOT_SXM:
        found.append('%.0f W boards, not SXM' % offer['watts'])
    if offer['cuda'] < MIN_CUDA:
        found.append('CUDA %.1f' % offer['cuda'])
    if offer['disk_gb'] < disk_gb:
        found.append('%.0f GB disk free' % offer['disk_gb'])
    if offer['ram_gb'] < min_ram_gb:
        found.append('%.0f GB RAM' % offer['ram_gb'])
    if offer['reliability'] < min_rel:
        found.append('reliability %.3f' % offer['reliability'])
    if offer['down_mbps'] < min_down:
        found.append('%.0f Mb/s down' % offer['down_mbps'])
    if not offer['verified'] and not any_host:
        found.append('unverified host')
    if count > 1 and offer['nvlink_gbs'] <= 0 and not allow_no_nvlink:
        found.append('no NVLink figure')
    if offer['days'] * 1440 < minutes:
        found.append('rental ends in %.0f minutes' % (offer['days'] * 1440))
    return found


def offer_line(o, disk_gb, bid=None):
    return ('%-9s %dx %-8s $%6.2f/h  bid from $%6.2f  RAM %5.0f GB  disk %6.0f GB  down %6.0f Mb/s  rel %.3f  %s  '
            'NVLink %s  %s' % (o['id'], o['count'], o['gpu'], hourly(o, disk_gb, bid), o['min_bid'], o['ram_gb'],
                              o['disk_gb'], o['down_mbps'], o['reliability'], 'verified' if o['verified'] else
                              'unverified', '%.0f GB/s' % o['nvlink_gbs'] if o['nvlink_gbs'] else 'none', o['where']))


# money

def money_check(credit, rate, minutes, count, max_price=None, once=0.0):
    """Raise Refused unless the run keeps the credit at or above MIN_BALANCE. Returns the planned cost."""
    cost = rate * minutes / 60 + once
    found = []
    if max_price is not None and rate > max_price:
        found.append('the offer costs $%.2f/h, above --max-price $%.2f' % (rate, max_price))
    if max_price is None and rate > RATE_LIMIT_PER_GPU * count + 1:
        found.append('the offer costs $%.2f/h, above $%.2f per GPU; name a --max-price to allow it'
                     % (rate, RATE_LIMIT_PER_GPU))
    if credit < MIN_BALANCE:
        found.append('credit $%.2f is under the $%.2f floor' % (credit, MIN_BALANCE))
    elif credit - cost < MIN_BALANCE:
        found.append('%g minutes at $%.2f/h cost up to $%.2f, which would take the credit $%.2f under the $%.2f '
                     'floor' % (minutes, rate, cost, credit, MIN_BALANCE))
    if found:
        need = MIN_BALANCE + cost - credit
        top_up = ' Top up at least $%.2f.' % (math.ceil(need * 100) / 100) if need > 0 else ''
        raise Refused('Refused: ' + '; '.join(found) + '.' + top_up)
    return cost


# the instance

def instance_env(bundle, digest, command, secret, deadline, minutes, margin, count, upload_bytes=0):
    env = bp.pod_env(bundle, digest, command, secret, deadline, minutes, margin, (), upload_bytes)
    env += [('MSOKC_VAST_RUNNER', base64.b64encode(gzip.compress(VAST_RUNNER.read_bytes(), 9, mtime=0)).decode()),
            ('MSOKC_BIND', '127.0.0.1'), ('MSOKC_TOPO', '1' if count > 1 else '0')]
    return env


def create_body(label, image, disk_gb, env, bid=None):
    body = dict(image=bp.IMAGES[image], label=label, disk=disk_gb, runtype='args', args_str=START,
                env={key: value for key, value in env}, target_state='running', cancel_unavail=True)
    if bid is not None:
        body['price'] = round(bid, 4)
    return body


def request_size(offer_id, body):
    return len(json.dumps(body).encode()) + len(offer_id)


def env_size(env):
    """Bytes of ENV ({key: value} or [(key, value)]) as docker flags, "-e KEY=VALUE" joined by spaces: the
    measure Vast's 32 KB limit most likely counts, and never less than the sum of keys and values."""
    items = env.items() if isinstance(env, dict) else env
    return len(' '.join('-e %s=%s' % (key, value) for key, value in items).encode())


def tunnel_base(key):
    return TUNNELS[key]


class tunnel_routes:
    """While active, batch_pod's HTTP helpers reach instance N at TUNNELS[N] instead of RunPod's proxy."""

    def __enter__(self):
        self.saved = bp.proxy_base
        bp.proxy_base = tunnel_base
        return self

    def __exit__(self, *exc):
        bp.proxy_base = self.saved
        return False


def tag(secret, text):
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()[:32]


def tunnel_from_log(text, secret):
    """The last tunnel address in the log that carries our tag, or None."""
    found = None
    for line in text.splitlines():
        words = line.split()
        for i, word in enumerate(words[:-1]):
            if TUNNEL_FORM.fullmatch(word) and hmac.compare_digest(words[i + 1], tag(secret, word)):
                found = word
        if 'MSOKC-TUNNEL-DOWN' in line:
            found = None
    return found


def files_from_log(text, secret, out):
    """Write the result files the runner printed to the log; [(path, size, sha256, ok)], or [] if the log
    lacks a complete set with our tag."""
    parts, ends = {}, None
    for line in text.splitlines():
        at = line.find('MSOKC-FILE')
        if at < 0:
            continue
        words = line[at:].split()
        if words[0] == 'MSOKC-FILES-END' and len(words) == 3:
            ends = words[1:]
        elif words[0] == 'MSOKC-FILE' and len(words) in (6, 7):
            try:
                index, total, digest, size = int(words[1]), int(words[2]), words[3], int(words[4])
            except ValueError:
                continue
            rel = safe_relpath(urllib.parse.unquote(words[5]))
            if rel is None or rel.split('/')[0] == RECORDS or not re.fullmatch(r'[0-9a-f]{64}', digest):
                continue
            entry = parts.setdefault((rel, digest, size), {'total': total, 'chunks': {}})
            entry['chunks'][index] = words[6] if len(words) == 7 else ''
    if ends is None:
        return []
    manifest = json.dumps(sorted([rel, size, digest] for rel, digest, size in parts))
    if not hmac.compare_digest(ends[1], tag(secret, manifest)) or int(ends[0]) != len(parts):
        return []
    saved = []
    for (rel, digest, size), entry in sorted(parts.items()):
        try:
            data = gzip.decompress(base64.b64decode(''.join(entry['chunks'][i] for i in range(entry['total']))))
        except (KeyError, ValueError, OSError, EOFError):
            saved.append((rel, size, digest, False))
            continue
        ok = len(data) == size and hashlib.sha256(data).hexdigest() == digest
        dest = out.joinpath(*rel.split('/'))
        if ok and out.resolve() in dest.resolve().parents:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        saved.append((rel, size, digest, ok))
    return saved


def wait_for_tunnel(instance_id, secret, stop_by, gpu, count):
    """Read the log until the runner's tagged tunnel answers. Returns the runner's first status."""
    started = time.monotonic()
    last_api = last_log = last_line = -1e9
    url = None
    while True:
        now = time.monotonic()
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the runner answered')
        if now - started > START_LIMIT:
            raise RuntimeError('The runner did not answer within %d minutes' % (START_LIMIT // 60))
        if now - last_api >= API_EVERY:
            last_api = now
            check_alive(instance_id)
        if now - last_log >= LOG_EVERY:
            last_log = now
            try:
                url = tunnel_from_log(logs_text(instance_id), secret) or url
            except RuntimeError as error:
                say('log read failed: %s' % describe(error))
        if url:
            TUNNELS[instance_id] = url
            status = bp.runner_status(instance_id, secret)
            if status is not None:
                say('runner answered through the tunnel after %d s' % (time.monotonic() - started))
                return status
        if now - last_line >= 60:
            say('waiting for the instance to start (%d s)%s' % (now - started, '; tunnel seen' if url else ''))
            last_line = now
        time.sleep(POLL_SECONDS)


API_ERRORS = {}  # instance id -> failed reads in a row
DEAD_GRACE = 150  # seconds a dead state must last before it counts. On Nov 14 an 8x H200 node read 'offline' once, 16 s
#                   after its runner had answered, and was back on offer 47 s later; one read then destroyed the session.
DEAD_SINCE = {}  # instance id -> monotonic time of the first read in a dead state


def check_alive(instance_id, runner_seen=None):
    """The instance's record; raises once Vast has read it as dead for DEAD_GRACE seconds with no answer from its runner
    in the last minute, or after five failed reads in a row (one failed read proves nothing; Vast answers HTTP 429 to
    fast polling). RUNNER_SEEN is the monotonic time of the runner's last answer: a runner that answers means the job
    runs, whatever Vast's record says. Returns None while a dead state is inside its grace."""
    try:
        record = instance(instance_id)
    except RuntimeError as error:
        API_ERRORS[instance_id] = API_ERRORS.get(instance_id, 0) + 1
        if API_ERRORS[instance_id] >= 5:
            raise RuntimeError('The Vast API failed five times in a row: %s' % describe(error)) from None
        return None
    API_ERRORS[instance_id] = 0
    if record is None:
        raise RuntimeError('Vast no longer knows instance %s' % instance_id)
    state = record.get('actual_status')
    if state in DEAD_STATES or record.get('intended_status') == 'stopped':
        now = time.monotonic()
        if instance_id not in DEAD_SINCE:
            DEAD_SINCE[instance_id] = now
            say('Vast reads the instance as %s (intended %s); it counts after %d s with no answer from the runner'
                % (state, record.get('intended_status'), DEAD_GRACE))
        if runner_seen is not None and now - runner_seen < 60:
            return None
        if now - DEAD_SINCE[instance_id] >= DEAD_GRACE:
            raise RuntimeError('The instance left running: %s (%s)' % (state, mask(record.get('status_msg') or '')[:120]))
        return None
    if DEAD_SINCE.pop(instance_id, None) is not None:
        say('Vast reads the instance as running again')
    return record


def first_record(instance_id, tries=12, pause=5):
    """The new instance's record: Vast may take a moment to show it."""
    for _ in range(tries):
        try:
            record = instance(instance_id)
        except RuntimeError:
            record = None
        if record is not None:
            return check_alive(instance_id) or record
        time.sleep(pause)
    raise RuntimeError('Vast does not show the instance it created')


def check_topology(status, count, allow_no_nvlink):
    if count == 1:
        return None
    topo = (status.get('vast') or {}).get('topology') or {}
    if topo.get('all_pairs_nvlink') is True:
        return topo
    if allow_no_nvlink:
        say('WARNING: not every GPU pair has NVLink: %s' % topo.get('not_nvlink', topo.get('error')))
        return topo
    raise RuntimeError('Not every GPU pair has NVLink: %s' % (topo.get('not_nvlink') or topo.get('error') or 'unread'))


def wait_for_job(instance_id, secret, gpu, count, stop_by, allow_no_nvlink, on_answer=None):
    """From the runner's first answer until its job ends; returns the last status."""
    status = wait_for_tunnel(instance_id, secret, stop_by, gpu, count)
    stop = status.get('self_stop') or {}
    say('bundle %s; the instance can destroy itself: %s' % (str(status.get('bundle_sha256'))[:12],
                                                           'yes' if stop.get('pod_id') and stop.get('pod_key') else
                                                           'NO (the guard and this tool remain)'))
    if on_answer is not None:
        on_answer()
    last_ok = last_api = time.monotonic()
    last_line = 0.0
    gpus_checked = topo_checked = False
    state = None
    while True:
        now = time.monotonic()
        if status is not None:
            last_ok = now
            if not gpus_checked and status.get('gpus') is not None:
                say('GPUs: %s; RAM %s' % (bp.check_gpus(status, gpu, count), status.get('ram')))
                gpus_checked = True
            if not topo_checked and (count == 1 or (status.get('vast') or {}).get('topology')):
                topo = check_topology(status, count, allow_no_nvlink)
                if topo:
                    say('topology: %d GPUs, every pair NVLink: %s' % (topo.get('gpus', 0),
                                                                      topo.get('all_pairs_nvlink')))
                topo_checked = True
            if status.get('state') != state or now - last_line >= 60:
                state = status.get('state')
                tail = (status.get('log_tail') or '').strip().splitlines()
                say('state %s, job %s s, %s' % (state, status.get('job_elapsed_s'), tail[-1][:160] if tail else ''))
                last_line = now
            if state in bp.TERMINAL:
                if not gpus_checked:
                    bp.check_gpus(status, gpu, count)
                if not topo_checked:
                    check_topology(status, count, allow_no_nvlink)
                return status
        elif now - last_ok > LOST_LIMIT:
            try:
                url = tunnel_from_log(logs_text(instance_id), secret)  # cloudflared may have come back elsewhere
            except RuntimeError:
                url = None
            if url and url != TUNNELS.get(instance_id):
                say('the tunnel moved; following it')
                TUNNELS[instance_id] = url
                last_ok = now
            else:
                raise RuntimeError('The runner stopped answering for %d minutes' % (LOST_LIMIT // 60))
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the job ended')
        if now - last_api >= API_EVERY:
            last_api = now
            check_alive(instance_id, runner_seen=last_ok)
        time.sleep(POLL_SECONDS)
        status = bp.runner_status(instance_id, secret)


# destroy

def destroy_once(instance_id):
    try:
        reply = api('DELETE', '/instances/%s/' % instance_id)
        return reply.get('success') is not False if isinstance(reply, dict) else True
    except VastError as error:
        return error.code == 404


def gone(instance_id):
    """True only when the instance's record is gone and the account's list lacks it."""
    return instance(instance_id) is None and instance_id not in {str(i.get('id')) for i in all_instances()}


def destroy_and_verify(instance_id, secret=None):
    """Destroy INSTANCE_ID; True only when Vast has forgotten it and its tunnel no longer answers."""
    say('destroying instance %s' % instance_id)
    until = time.monotonic() + GONE_LIMIT
    while True:
        try:
            destroy_once(instance_id)
            if gone(instance_id):
                break
        except RuntimeError as error:
            say('destroy check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DESTROY NOT CONFIRMED: Vast still lists instance %s' % instance_id)
            return False
        time.sleep(GONE_EVERY)
    if secret and instance_id in TUNNELS:
        stop = time.monotonic() + GONE_LIMIT
        while bp.proxy_get(instance_id, '/status', secret, timeout=15)[0]:
            if time.monotonic() >= stop:
                say('DESTROY NOT CONFIRMED: Vast forgot the instance, but its runner still answers')
                return False
            time.sleep(GONE_EVERY)
    say('destroy verified: no instance record, not in the account list%s'
        % (', and the tunnel no longer answers' if secret and instance_id in TUNNELS else ''))
    return True


def destroy_found(label, error):
    """After a create call with no clear reply: destroy and verify any instance labelled LABEL."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            found = set(find_instances(label))
            time.sleep(RECHECK_SECONDS)
            found |= set(find_instances(label))
        except RuntimeError as lookup:
            say('ERROR: the create call failed (%s) and the instance list could not be read (%s). Check the '
                'account for an instance labelled %s now.' % (describe(error), describe(lookup), label))
            return 3
        if not found:
            say('Vast created no instance: %s' % describe(error))
            return 4
        say('the creation reply was unclear (%s); destroying %s, found by label' % (describe(error), sorted(found)))
        return 1 if all([destroy_and_verify(i) for i in sorted(found)]) else 3
    finally:
        signal.signal(signal.SIGINT, previous)


# the off-instance guard

def arm_guard(instance_id, deadline, records):
    evidence, log_path = records / 'guard.json', records / 'guard.log'
    with log_path.open('a' if log_path.exists() else 'x') as log:  # `attach` arms again beside the first guard's log
        guard = subprocess.Popen([sys.executable, str(HERE / 'vast_pod.py'), 'guard', '--instance-id', instance_id,
                                  '--deadline-epoch', repr(deadline), '--evidence', str(evidence)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(200):
        if guard.poll() is not None:
            raise RuntimeError('The deadline guard exited early; see %s' % log_path)
        try:
            state = json.loads(evidence.read_text())
            if state.get('state') == 'armed' and state.get('instance_id') == instance_id and state.get('pid') == guard.pid:
                return guard
        except (OSError, ValueError):
            pass
        time.sleep(.05)
    raise RuntimeError('The deadline guard did not arm')


def guard_pids(instance_id):
    try:
        listed = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    pids = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(' ')
        words = args.split()
        if ('vast_pod.py' in args and 'guard' in words and '--instance-id' in words
                and words[words.index('--instance-id') + 1:][:1] == [instance_id] and pid.isdigit()):
            pids.append(int(pid))
    return [p for p in pids if p != os.getpid()]


def retire_guards(instance_id, guard=None):
    if guard is not None and guard.poll() is None:
        guard.terminate()
        try:
            guard.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guard.kill()
    for pid in guard_pids(instance_id):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def write_evidence(path, state):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(state, sort_keys=True) + '\n')
    os.replace(tmp, path)


def cmd_guard(a, sleep=time.sleep, mono=time.monotonic, rounds=90):
    if not INSTANCE_ID.fullmatch(a.instance_id):
        raise Refused('An instance id is one to 12 digits')
    deadline = float(a.deadline_epoch)
    remaining = deadline - time.time()
    if not math.isfinite(deadline) or remaining > GUARD_MAX_SECONDS:
        raise Refused('The deadline must be finite and at most %d seconds ahead' % GUARD_MAX_SECONDS)
    credential()
    at = mono() + max(0.0, remaining)  # from here on the wall clock cannot move the deadline
    evidence = Path(a.evidence)
    state = dict(state='armed', instance_id=a.instance_id, pid=os.getpid(), deadline_epoch=deadline)
    write_evidence(evidence, state)
    while mono() < at:
        sleep(min(30.0, max(0.05, at - mono())))
    for attempt in range(rounds):
        try:
            destroy_once(a.instance_id)
            if gone(a.instance_id):
                write_evidence(evidence, dict(state, state='destroyed', attempts=attempt + 1, at=time.time()))
                return 0
        except RuntimeError as error:
            state['last_error'] = describe(error)[:200]
        write_evidence(evidence, dict(state, state='destroying', attempts=attempt + 1))
        sleep(20)
    write_evidence(evidence, dict(state, state='failed', attempts=rounds))
    return 3


# commands

def spend_line(started, ended, instance_id, count, gpu, kind, rate, where, minutes, cost, purpose, result):
    return '| %s-%s | vast %s | %d× %s SXM %s, $%.2f/h (Vast, %s) | %.1f | about $%.2f | %s | %s |' % (
        time.strftime('%H:%M', time.gmtime(started)), time.strftime('%H:%M', time.gmtime(ended)), instance_id,
        count, GPUS[gpu].replace(' SXM', ''), kind, rate, where, minutes, cost, purpose.replace('|', '/'),
        result.replace('|', '/'))


def choose(offers, a, disk_gb, min_ram_gb):
    """(offer, rejected) for this job: the one --offer names, or the cheapest that fits."""
    checks = dict(gpu=a.gpu, count=a.count, disk_gb=disk_gb, min_ram_gb=min_ram_gb, minutes=a.minutes,
                  min_rel=a.min_reliability, min_down=a.min_down_mbps, any_host=a.any_host,
                  allow_no_nvlink=a.allow_no_nvlink)
    if a.offer:
        named = [o for o in offers if o['id'] == a.offer]
        if not named:
            raise Refused('Offer %s is not on the market now (for %d x %s, %s)'
                          % (a.offer, a.count, GPUS[a.gpu], 'interruptible' if a.interruptible else 'on-demand'))
        found = problems(named[0], **checks)
        if found:
            raise Refused('Offer %s does not fit: %s' % (a.offer, '; '.join(found)))
        return named[0]
    fit = [o for o in offers if not problems(o, **checks)]
    if not fit:
        raise Refused('No %s offer for %d x %s fits (%d listed). Loosen --min-reliability, --min-down-mbps or '
                      '--any-host, or try later.' % ('interruptible' if a.interruptible else 'on-demand', a.count,
                                                     GPUS[a.gpu], len(offers)))
    return min(fit, key=lambda o: (hourly(o, disk_gb, o['min_bid'] if a.interruptible else None), -o['reliability']))


def cmd_run(a):
    gpu, count, minutes = a.gpu, a.count, a.minutes
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if not a.cmd.strip() or len(a.cmd) > 8000 or '\x00' in a.cmd:
        raise Refused('--cmd must be a non-empty command under 8,000 characters')
    if a.bid is not None and not a.interruptible:
        raise Refused('--bid needs --interruptible')
    sync_every = a.sync_every if a.sync_every is not None else (120 if minutes > 20 else 0)
    if sync_every and not 10 <= sync_every <= 3600:
        raise Refused('--sync-every is 0 (off) or 10 to 3600 seconds')
    disk_gb = a.disk_gb or (100 if count == 1 else 200 if count == 2 else 800)
    min_ram_gb = a.min_ram_gb if a.min_ram_gb is not None else (1300 if count == 8 else 0)
    if not 20 <= disk_gb <= 4000:
        raise Refused('--disk-gb must be between 20 and 4000')
    if a.offer and not INSTANCE_ID.fullmatch(a.offer):
        raise Refused('--offer takes an offer id: digits')
    out = Path(a.out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)
    credential()

    files = bp.repo_files(REPO, a.path) if a.path else []
    bp.check_secrets(REPO, files)
    bundle, digest = bp.build_bundle(REPO, files)
    uploads = []
    ignored = lab_inputs.pick(REPO, a.upload_ignored) if a.upload_ignored else []
    if a.upload:
        sent = bp.repo_files(REPO, a.upload)
        bp.check_secrets(REPO, sent)
        twice = sorted(set(sent) & set(files))
        if twice:
            raise Refused('Already in the bundle, so not uploaded as well: %s' % ', '.join(twice))
        for rel in sent:
            data = (REPO / rel).read_bytes()
            uploads.append((rel, data, hashlib.sha256(data).hexdigest()))
    twice = sorted(set(r for r, _, _ in ignored) & (set(files) | set(r for r, _, _ in uploads)))
    if twice:
        raise Refused('Named twice: %s' % ', '.join(twice))
    uploads += ignored
    if sum(len(d) for _, d, _ in uploads) > bp.UPLOAD_LIMIT:
        raise Refused('The uploads hold more than %d bytes' % bp.UPLOAD_LIMIT)
    upload_bytes = sum(len(d) for _, d, _ in uploads)
    secret = secrets.token_hex(32)
    bp.SECRETS.append(secret)
    margin = int(min(300, max(60, minutes * 12)))
    label = LABEL_PREFIX + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + secrets.token_hex(2)

    def make_body(deadline, bid):
        env = instance_env(bundle, digest, a.cmd, secret, deadline, minutes, margin, count, upload_bytes)
        return create_body(label, a.image, disk_gb, env, bid)

    credit = read_credit()
    offers = search(gpu, count, a.interruptible)
    offer = choose(offers, a, disk_gb, min_ram_gb)
    bid = None
    if a.interruptible:
        bid = a.bid if a.bid is not None else offer['min_bid']
        if bid < offer['min_bid']:
            raise Refused('--bid $%.2f is under the offer\'s minimum $%.2f' % (bid, offer['min_bid']))
    trial = make_body(time.time() + minutes * 60, bid)
    size, env_bytes = request_size(offer['id'], trial), env_size(trial['env'])
    say('bundle: %d files, %d bytes tar.xz, sha256 %s; env %d bytes (budget %d), create request %d bytes'
        % (len(files), len(bundle), digest[:12], env_bytes, ENV_BUDGET, size))
    if env_bytes > ENV_BUDGET:
        raise Refused('The env would be %d bytes; Vast refuses more than 32 KB and this tool sends at most %d. '
                      'Bundle less with --path, or send big files with --upload.' % (env_bytes, ENV_BUDGET))
    rate = hourly(offer, disk_gb, bid)
    once = IMAGE_GB * offer['down_per_gb']  # the image pull, if the host bills it as download
    refusal = None
    try:
        cost = money_check(credit, rate, minutes, count, a.max_price, once)
    except Refused as error:
        if not a.dry_run:
            raise
        cost, refusal = rate * minutes / 60 + once, str(error)
    kind = 'interruptible' if a.interruptible else 'on-demand'
    say('credit $%.2f; offer %s: %d x %s %s at $%.2f/h (%s, %s, reliability %.3f); %g minutes cost at most $%.2f, '
        'leaving $%.2f' % (credit, offer['id'], count, GPUS[gpu], kind, rate, offer['where'],
                           'verified' if offer['verified'] else 'unverified', offer['reliability'], minutes, cost,
                           credit - cost))
    plan = dict(label=label, offer=offer, gpu=GPUS[gpu], count=count, kind=kind, bid=bid, minutes=minutes,
                margin_s=margin, command=a.cmd, image=bp.IMAGES[a.image], disk_gb=disk_gb, min_ram_gb=min_ram_gb,
                files=files, bundle_bytes=len(bundle), bundle_sha256=digest,
                uploads=[dict(path=r, size=len(d), sha256=h, ignored=r in {i[0] for i in ignored})
                         for r, d, h in uploads], ignored_uploads_sent=[r for r, _, _ in ignored],
                request_bytes=size, env_bytes=env_bytes,
                credit=credit, rate_per_hour=rate, planned_cost=round(cost, 2),
                repo_commit=subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                           text=True).stdout.strip())
    if a.dry_run:
        print(mask(json.dumps(dict(plan, dry_run=True, refused=refusal), indent=2)))
        return 2 if refusal else 0
    records = out / RECORDS
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'plan.json', plan)
    if find_instances(label):
        raise Refused('An instance labelled %s exists already' % label)

    deadline = time.time() + minutes * 60
    body = make_body(deadline, bid)
    created_at = time.time()
    try:
        reply = api('PUT', '/asks/%s/' % offer['id'], body=body, timeout=60)
        instance_id = str(reply.get('new_contract')) if isinstance(reply, dict) else ''
        if not INSTANCE_ID.fullmatch(instance_id) or reply.get('success') is False:
            raise RuntimeError('The creation reply had no instance id')
    except BaseException as error:  # a refusal, a lost reply or Ctrl-C: look for an instance by label anyway
        return destroy_found(label, error)

    rec = dict(provider='vast', id=instance_id, label=label, secret=secret, out=str(out), deadline_epoch=deadline,
               gpu=gpu, count=count, rate_per_hour=rate, once=once, created_epoch=created_at,
               purpose=a.purpose or a.cmd[:60], spend_file=str(Path(a.spend_file).absolute()) if a.spend_file else None,
               uploads_sent=not uploads, allow_no_nvlink=a.allow_no_nvlink, kind=kind, where=offer['where'],
               minutes=minutes, credit_before=credit, sync_every=sync_every, sync_max_mb=a.sync_max_mb)

    def prepare(guard):
        say('created instance %s; guard %d armed for %s UTC'
            % (instance_id, guard.pid, time.strftime('%H:%M', time.gmtime(deadline))))
        record = first_record(instance_id)
        bp.write_record(records, 'instance.json', dict(
            {k: record.get(k) for k in ('id', 'label', 'machine_id', 'num_gpus', 'gpu_name', 'dph_total',
                                        'actual_status', 'is_bid', 'disk_space', 'geolocation')},
            deadline_epoch=deadline, guard_pid=guard.pid, created_epoch=created_at))
        if record.get('label') not in (None, label) or int(number(record.get('num_gpus'), count)) != count:
            raise RuntimeError('The created instance does not match the request')
        actual = number(record.get('dph_total'), rate)
        if not 0 < actual <= rate * 1.05 + 0.05:
            raise RuntimeError('The instance costs $%.3f/h; the offer said $%.3f/h' % (actual, rate))
    return conclude(rec, lambda: arm_guard(instance_id, deadline, records), prepare,
                    (lambda: bp.send_uploads(instance_id, secret, uploads, deadline - 20)) if uploads else None,
                    deadline - 20, fresh=True)


def conclude(rec, arm, prepare, upload_cb, stop_by, fresh=False):
    """From the created instance to its verified destroy: write the job record (FRESH), arm the guard, wait for the
    job, download, destroy and verify, write summary.json and the spend line, remove the record. `run` and
    `attach` both end here, so they end alike. Returns the exit code."""
    instance_id, secret, out = rec['id'], rec['secret'], Path(rec['out'])
    records = out / RECORDS
    gpu, count, rate, once = rec['gpu'], rec['count'], rec['rate_per_hour'], rec['once']
    guard = None
    failure = None
    final = None
    saved = []
    via = 'tunnel'

    def uploaded():
        upload_cb()
        job_record.update('vast', instance_id, uploads_sent=True)
    syncer = None
    if rec.get('sync_every'):  # while the job runs, copy its finished files here, so that a stopped node loses little
        import pod_shared as ps  # here, not at the top: pod_shared imports this module
        syncer = ps.Syncer(instance_id, secret, out, rec['sync_every'], rec.get('sync_max_mb') or 64, stop_by)

    def answered():
        if upload_cb:
            uploaded()
        if syncer is not None:
            syncer.start()
    with tunnel_routes():
        try:
            if fresh:
                job_record.write(rec)
            guard = arm()
            prepare(guard)
            final = wait_for_job(instance_id, secret, gpu, count, stop_by, rec['allow_no_nvlink'],
                                 answered if (upload_cb or syncer is not None) else None)
            if syncer is not None:
                syncer.finish()  # the final download below overwrites what the sync saved
            bp.write_record(records, 'status.json', final)
            say('job %s (exit code %s); downloading' % (final.get('state'), final.get('exit_code')))
            try:
                saved = bp.download(instance_id, secret, out, stop_by)
            except RuntimeError as error:
                say('tunnel download failed (%s); trying the log' % describe(error))
                saved, via = files_from_log(logs_text(instance_id), secret, out), 'log'
                if not saved:
                    raise
            say('downloaded %d files to %s (via the %s)' % (len(saved), out, via))
        except BaseException as error:  # Ctrl-C too: the instance must go
            failure = error
            say('ERROR: %s' % describe(error))
            if syncer is not None:
                syncer.finish()
                if not saved and syncer.have:
                    saved, via = syncer.saved(), 'sync'
                    say('the sync had saved %d files in %s before the failure' % (len(saved), out))
            if not saved and final is None:
                try:
                    saved = files_from_log(logs_text(instance_id), secret, out)
                    via = 'log'
                    if saved:
                        say('took %d files from the log' % len(saved))
                except Exception:
                    pass
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not cut the destroy short
        try:
            verified = destroy_and_verify(instance_id, secret)
        finally:
            signal.signal(signal.SIGINT, previous)
    ended = time.time()
    if verified:
        retire_guards(instance_id, guard)
    minutes_up = (ended - rec['created_epoch']) / 60
    spent = rate * minutes_up / 60 + once
    try:
        credit_now = read_credit()
    except RuntimeError:
        credit_now = None
    final = final or {}
    result = '%s%s; %s' % (final.get('state') or 'no result', '' if final.get('exit_code') is None else
                           ' (exit %s)' % final.get('exit_code'), 'destroy verified' if verified else
                           'DESTROY NOT VERIFIED')
    if failure is not None:
        result += '; error: %s' % describe(failure)[:120]
    line = spend_line(rec['created_epoch'], ended, instance_id, count, gpu, rec.get('kind', '?'), rate,
                      rec.get('where', '?'), minutes_up, spent, rec.get('purpose') or 'batch job', result)
    summary = dict(instance_id=instance_id, label=rec['label'], state=final.get('state'),
                   exit_code=final.get('exit_code'), error=None if failure is None else describe(failure), via=via,
                   files=[dict(path=p, size=s, sha256=d, verified=ok) for p, s, d, ok in saved],
                   destroy_verified=verified, guard_left_armed=not verified, minutes_billed=round(minutes_up, 1),
                   rate_per_hour=rate, cost_so_far=round(spent, 2), credit_before=rec.get('credit_before'),
                   credit_now=credit_now, spend_line=line)
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'summary.json', summary)
    (records / 'spend_line.md').write_text(mask(line) + '\n')
    if rec.get('spend_file'):
        with open(rec['spend_file'], 'a') as f:
            f.write(mask(line) + '\n')
    say('cost so far: about $%.2f ($%.3f/h for %.1f minutes, creation to verified destroy, plus $%.2f for the '
        'image pull if billed); credit now %s' % (spent, rate, minutes_up, once,
                                                  'unknown' if credit_now is None else '$%.2f' % credit_now))
    print(mask(line))
    if not verified:
        say('DESTROY NOT VERIFIED for %s: the off-instance guard stays armed. Check the Vast account now.'
            % instance_id)
        return 3
    job_record.remove('vast', instance_id)
    if failure is not None or final.get('state') != 'done' or final.get('exit_code') != 0:
        return 1
    return 0


def cmd_offers(a):
    credit = read_credit()
    say('credit $%.2f (floor $%.2f)' % (credit, MIN_BALANCE))
    disk_gb = 100 if a.count == 1 else 200 if a.count == 2 else 800
    for gpu in ([a.gpu] if a.gpu else ['h200', 'h100']):
        offers = search(gpu, a.count, a.interruptible)
        checks = dict(gpu=gpu, count=a.count, disk_gb=disk_gb, min_ram_gb=1300 if a.count == 8 else 0, minutes=10,
                      min_rel=0.95, min_down=1000, any_host=False, allow_no_nvlink=False)
        shown = offers if a.all else [o for o in offers if o['gpu'] == GPUS[gpu] and o['watts'] >= SXM_WATTS]
        print('%d x %s, %s: %d listed (disk priced at %d GB)' % (a.count, GPUS[gpu], 'interruptible' if
                                                                  a.interruptible else 'on-demand', len(offers),
                                                                  disk_gb))
        for o in sorted(shown, key=lambda o: hourly(o, disk_gb)):
            why = problems(o, **checks)
            print('  ' + offer_line(o, disk_gb, o['min_bid'] if a.interruptible else None)
                  + ('' if not why else '  [default filters reject: %s]' % '; '.join(why)))
    return 0


def cmd_list(a):
    say('credit $%.2f' % read_credit())
    found = all_instances()
    recorded = set(job_record.ids('vast'))
    for i in found:
        mark = '  [has a record]' if str(i.get('id')) in recorded else '  [no record: results cannot be fetched]'
        print('%-10s %-10s %sx %-9s $%-7s %s%s%s' % (i.get('id'), i.get('actual_status'), i.get('num_gpus'),
                                                   i.get('gpu_name'), i.get('dph_total'), i.get('label'),
                                                   '' if str(i.get('label') or '').startswith(LABEL_PREFIX) else
                                                   '  (not a vast_pod instance)', mark))
    say('%d instances%s' % (len(found), '; each one bills storage until destroyed' if found else ''))
    orphans = [str(i.get('id')) for i in found if str(i.get('id')) not in recorded]
    if orphans:
        say('NO RECORD for %s: `attach` cannot fetch their results; destroy them with `destroy INSTANCE`'
            % ', '.join(orphans))
    stale = sorted(recorded - {str(i.get('id')) for i in found})
    if stale:
        say('records with no instance: %s (`attach INSTANCE` removes each)' % ', '.join(stale))
    return 0


def attach_one(instance_id):
    """Finish the job of a `run` that died. Returns the exit code `run` would have returned."""
    if not INSTANCE_ID.fullmatch(instance_id):
        raise Refused('An instance id is digits')
    try:
        rec = job_record.read('vast', instance_id)
    except job_record.NoRecord as error:
        raise Refused('%s: results cannot be fetched; `destroy %s` destroys the instance' % (error, instance_id)) \
            from None
    if rec.get('queue'):
        raise Refused('Instance %s is queue pod %s: use `queue_pod.py adopt --name %s` or `stop`'
                      % (instance_id, rec['queue'], rec['queue']))
    credential()
    secret = rec['secret']
    bp.SECRETS.append(secret)
    deadline, out = rec['deadline_epoch'], Path(rec['out'])
    if gone(instance_id):
        say('instance %s is already gone: its results are lost; removed its job record' % instance_id)
        say('no spend line: the instance\'s end time is unknown; add one from the account (record said %s UTC, '
            '$%.2f/h)' % (time.strftime('%H:%M', time.gmtime(rec['created_epoch'])), rec['rate_per_hour']))
        retire_guards(instance_id)
        job_record.remove('vast', instance_id)
        return 1
    seen = instance(instance_id) or {}
    if seen.get('label') not in (None, rec['label']):
        raise Refused('Instance %s carries another label than its record: %s; touching nothing'
                      % (instance_id, mask(seen.get('label'))[:60]))
    stop_by, guard_by = deadline - 20, deadline
    if time.time() >= stop_by:
        stop_by = time.time() + ATTACH_GRACE
        guard_by = stop_by + 60
        say('the deadline passed; looking for results for up to %d s, then destroying the instance' % ATTACH_GRACE)
    say('attaching to instance %s (job record %s)' % (instance_id, job_record.path('vast', instance_id)))
    retire_guards(instance_id)  # the guard from before the restart is gone; one that is not must not double up
    (out / RECORDS).mkdir(parents=True, exist_ok=True)

    def prepare(guard):
        say('guard %d armed for %s UTC' % (guard.pid, time.strftime('%H:%M', time.gmtime(guard_by))))
        check_alive(instance_id)

    def uploads_landed():
        status = bp.runner_status(instance_id, secret) or {}
        if not (status.get('uploads') or {}).get('done'):
            raise RuntimeError('The launcher died before it sent all its uploads, so the job cannot run')
        say('the uploads had all landed')
    return conclude(rec, lambda: arm_guard(instance_id, guard_by, out / RECORDS), prepare,
                    None if rec.get('uploads_sent') else uploads_landed, stop_by)


def cmd_attach(a):
    if bool(a.all) == bool(a.instance):
        raise Refused('Name one instance, or say --all')
    if not a.all:
        return attach_one(a.instance)
    codes = job_record.attach_all(HERE / 'vast_pod.py', 'vast', say)
    for ident, code in sorted(codes.items()):
        say('instance %s: exit %d' % (ident, code))
    return job_record.worst(codes)


def cmd_status(a):
    if not INSTANCE_ID.fullmatch(a.instance):
        raise Refused('An instance id is digits')
    record = instance(a.instance)
    if record is None:
        print(json.dumps(dict(instance_id=a.instance, found=False)))
        return 1
    keys = ('id', 'label', 'actual_status', 'intended_status', 'cur_state', 'status_msg', 'num_gpus', 'gpu_name',
            'dph_total', 'is_bid', 'start_date', 'end_date', 'geolocation')
    print(mask(json.dumps({k: record.get(k) for k in keys}, indent=2)))
    return 0


def cmd_destroy(a):
    if not INSTANCE_ID.fullmatch(a.instance):
        raise Refused('An instance id is digits')
    verified = destroy_and_verify(a.instance)
    if verified:
        retire_guards(a.instance)
        job_record.remove('vast', a.instance)  # nothing is left to attach to
    return 0 if verified else 3


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run one job on a fresh instance')
    run.add_argument('--gpu', choices=sorted(GPUS), required=True)
    run.add_argument('--count', type=int, choices=(1, 2, 8), default=1)
    run.add_argument('--minutes', type=float, required=True, help='the instance\'s whole life, image pull included')
    run.add_argument('--cmd', required=True, help='bash command run from the bundle\'s root; write results to $JOB_OUT')
    run.add_argument('--out', required=True, help='new or empty local folder for the results')
    run.add_argument('--path', action='append', help='repo path to bundle (repeat); default none')
    run.add_argument('--upload', action='append', default=[], help='repo file sent after the runner answers (repeat)')
    run.add_argument('--upload-ignored', action='append', default=[], metavar='results/lab-inputs/FILE',
                     help='a git-ignored file under results/lab-inputs/ (gated config, tokenizer), sent as an upload, '
                          'never in the create request (repeat)')
    run.add_argument('--offer', help='this offer id, if it passes the filters; default the cheapest that does')
    run.add_argument('--interruptible', action='store_true', help='bid for an interruptible instance')
    run.add_argument('--bid', type=float, help='$ per hour for the whole machine; default the offer\'s minimum')
    run.add_argument('--sync-every', type=float, metavar='SECONDS', help='while the job runs, copy its new and '
                     'changed output files to --out this often (0 = off; default 120 for runs over 20 minutes)')
    run.add_argument('--sync-max-mb', type=float, default=64, help='the sync leaves files over this size to the '
                     'final download (default 64)')
    run.add_argument('--max-price', type=float, help='refuse above this many $ per hour; needed above $5.60 a GPU')
    run.add_argument('--disk-gb', type=int, help='container disk; default 100 for 1 GPU, 800 for 8')
    run.add_argument('--min-ram-gb', type=int, help='least RAM; default 1300 for 8 GPUs, none for 1')
    run.add_argument('--min-reliability', type=float, default=0.95)
    run.add_argument('--min-down-mbps', type=float, default=1000, help='the image is %.0f GB' % IMAGE_GB)
    run.add_argument('--any-host', action='store_true', help='allow unverified hosts')
    run.add_argument('--allow-no-nvlink', action='store_true', help='8 GPUs: keep going without NVLink everywhere')
    run.add_argument('--image', choices=sorted(bp.IMAGES), default='digest')
    run.add_argument('--purpose', help='the spend line\'s Purpose column; default the command\'s start')
    run.add_argument('--spend-file', help='append the spend line to this file')
    run.add_argument('--dry-run', action='store_true', help='build and price everything, create nothing')
    offers = sub.add_parser('offers', help='the market now, with what the default filters reject')
    offers.add_argument('--gpu', choices=sorted(GPUS))
    offers.add_argument('--count', type=int, choices=(1, 2, 4, 8), default=1)
    offers.add_argument('--interruptible', action='store_true')
    offers.add_argument('--all', action='store_true', help='also show boards that are not SXM')
    sub.add_parser('list', help='every instance in the account, and the credit; marks those with no job record')
    attach = sub.add_parser('attach', help='finish the job of a `run` that died: download, destroy, verify')
    attach.add_argument('instance', nargs='?')
    attach.add_argument('--all', action='store_true', help='every job record, all at once')
    for name, text in (('status', 'one instance as Vast shows it'), ('destroy', 'destroy and verify')):
        sub.add_parser(name, help=text).add_argument('instance')
    guard = sub.add_parser('guard')  # internal: the off-instance deadline guard
    guard.add_argument('--instance-id', required=True)
    guard.add_argument('--deadline-epoch', required=True)
    guard.add_argument('--evidence', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    commands = dict(run=cmd_run, offers=cmd_offers, list=cmd_list, status=cmd_status, destroy=cmd_destroy,
                    guard=cmd_guard, attach=cmd_attach)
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
