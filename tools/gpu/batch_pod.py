"""Run one batch job on a fresh RunPod pod over HTTPS only: no ssh, no upload.

  python3 tools/gpu/batch_pod.py run --gpu h200|h100 --count 1|2|8 --minutes N --cmd '...' --out DIR
          [--path P ...] [--cloud community|secure] [--env-secret NAME=RUNPOD_SECRET_name ...] [--max-price X]
          [--disk-gb N] [--min-ram-gb N] [--image digest|tag] [--upload FILE ...] [--dry-run]
          [--purpose TEXT] [--spend-file PATH]
  python3 tools/gpu/batch_pod.py status POD
  python3 tools/gpu/batch_pod.py stop POD
  python3 tools/gpu/batch_pod.py list
  python3 tools/gpu/batch_pod.py attach POD | --all

`run`, in this order:
  1. Bundles the repo files under each --path (default serving/ and tools/gpu/) as tar.xz with its SHA-256. It
     skips tests/, *.md and the kernel track's leftovers inside folders, refuses secret-looking files, and refuses
     a bundle too big for one create request: RunPod refuses a request body over 102,400 bytes (measured Nov 11),
     and the bundle travels in the pod's env, inside that body.
  2. Reads the balance and the offer's price. Refuses under MIN_BALANCE, or when N minutes at that price would take
     the balance under it.
  3. Creates the pod: the judge's image, port 8765 exposed as http, the runner (batch_runner.py) and the bundle in
     its env, and a fresh 32-byte job secret. At once it writes the job record ~/.msokc-jobs/runpod-POD.json
     (owner-only; job_record.py) with the secret, the results folder, the deadline and the rest that `attach` needs.
     Arms runpod_lab_deadline's off-pod guard within seconds of the creation reply.
  4. Polls the runner's /status through https://POD-8765.proxy.runpod.net (first sending any --upload files,
     which the runner holds the job for), checks the GPUs, then downloads every
     output file to DIR and checks each SHA-256.
  5. Stops the pod and verifies the stop: the provider shows EXITED with no runtime, and /status stops answering.
     Any failure after step 3 still runs step 5. Prints the cost and one spend line (--spend-file appends it
     there), then removes the job record.

`attach POD` (or `attach --all`, every record at once) finishes a job whose `run` died with the machine that
launched it (a restart kills every local process and keeps the disk). It reads the job record, re-arms the guard,
and does step 4 and 5 again: waits for the job, downloads with the same checks, stops and verifies, writes
summary.json and the spend line, removes the record. Cases: the pod is already gone or stopped (says so, removes
the record, exit 1: a stopped pod's disk is wiped, so the results are lost); the job ended before the attach
(downloads at once); the uploads were not all sent (the job cannot run: stops the pod and says why); the deadline
has passed (looks for results for ATTACH_GRACE seconds, then stops the pod). `list` marks each pod "has a record"
or "no record: results cannot be fetched".

The runner on the pod kills the job MARGIN seconds before the deadline and, at the deadline, stops its own pod
with the pod-scoped key RunPod gives every pod. The off-pod guard stops it too, if this machine is still up.

Exit codes: 0 job exited 0, results fetched, stop verified; 1 any other end with the stop verified; 2 refused
before creating anything (`attach`: no record for that pod); 3 stop NOT verified (the guard stays armed: check
the account now); 4 RunPod created no pod (no capacity, or it refused the request).
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

from batch_runner import safe_relpath
import job_record
import lab_create
import runpod_control as control
import runpod_lab_deadline as cutoff
from lab_create import MIN_BALANCE  # the balance floor; never lower it

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNNER = HERE / 'batch_runner.py'

IMAGES = {'digest': 'lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f',
          'tag': 'lmsysorg/sglang:v0.5.23'}  # the same image on Nov 10; use the tag only if RunPod refuses digests
GPUS = {'h200': 'NVIDIA H200', 'h100': 'NVIDIA H100 80GB HBM3',  # RunPod ids; nvidia-smi prints the same names
        'h100nvl': 'NVIDIA H100 NVL', 'h100pcie': 'NVIDIA H100 PCIe',  # Hopper fallbacks for logic tests (132 / 114 SMs)
        'h200nvl': 'NVIDIA H200 NVL'}  # the 600 W H200 on NVLink bridges (Vast): real weights fit, speed numbers are NOT the judge's
GPU_ALIASES = {'h200nvl': ('NVIDIA H200 NVL', 'NVIDIA H200')}  # names nvidia-smi may print for a kind
PORT = 8765
NAME_PREFIX = 'msokc-batch-'
RECORDS = 'batch_pod'  # DIR/batch_pod/ holds this tool's records; the job's files go beside it

REQUEST_LIMIT = 102_400  # largest create request body RunPod accepted on Nov 11; one byte more gave HTTP 500
REQUEST_BUDGET = 100_000  # what we send at most, leaving room in case the limit moves
UPLOAD_LIMIT = 256 << 20  # files sent after start (--upload): the runner's budget is their exact size
UPLOAD_TRIES = 20
UPLOAD_PAUSE = 3
CHUNK = 32_000  # base64 characters per env value; Linux allows 131,072 bytes per env string
MAX_ENV = 50  # RunPod's documented limit on env variables per pod

MIN_MINUTES, MAX_MINUTES = 10, 240
RATE_LIMIT_PER_GPU = 5.60  # as lab_create.RATE_LIMIT; H200 secure is $5.29
DISK_RATE = 0.10 / 730  # container disk, $ per GB-hour while running (pricing page); a stopped pod pays nothing
GUARD_MAX_SECONDS = MAX_MINUTES * 60 + 600
ATTACH_GRACE = 300  # `attach` after the deadline: seconds to look for results before it stops the pod

DEFAULT_PATHS = ('serving', 'tools/gpu')
LEFTOVERS = ('serving/work', 'serving/tools', 'serving/patch_A.diff', 'serving/patch_AB.diff', 'serving/init.log')
SKIP_DIRS = ('tests', '__pycache__')
SKIP_SUFFIXES = ('.md', '.pyc')
SECRET_NAME = re.compile(r'(^|/)(\.env(\.[^/]*)?|[^/]*\.env|known_hosts[^/]*|id_(rsa|dsa|ecdsa|ed25519)[^/]*|'
                         r'[^/]*_ed25519[^/]*|[^/]*\.(pem|key|p12|pfx))$', re.I)
SECRET_TEXT = re.compile(rb'rpa_[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----')
SECRET_HOME = re.compile(r'(^|/)\.msokc-(jobs|queue)(/|$)')  # a job record or a queue pod's address and secret
ENV_NAME = re.compile(r'[A-Z_][A-Z0-9_]{0,63}\Z')
SECRET_REF = re.compile(r'RUNPOD_SECRET_[A-Za-z0-9_.-]{1,64}\Z')
POD_ID = re.compile(r'[A-Za-z0-9]{1,64}\Z')

# The start command only decodes the runner and starts it.
BOOT = ("bash -c 'mkdir -p /workspace/job && printf %s \"$MSOKC_RUNNER\" | base64 -d | gzip -dc"
        " > /workspace/job/runner.py && export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH"
        " && exec python3 /workspace/job/runner.py'")
CREATE = ('mutation($input:PodFindAndDeployOnDemandInput!){podFindAndDeployOnDemand(input:$input)'
          '{id name desiredStatus costPerHr gpuCount memoryInGb vcpuCount imageName machine{gpuDisplayName}}}')
PRICE = ('query($id:String!,$n:Int!){gpuTypes(input:{id:$id}){id displayName securePrice communityPrice '
         'lowestPrice(input:{gpuCount:$n}){uninterruptablePrice}}}')
POD = ('query($id:String!){pod(input:{podId:$id}){id name desiredStatus costPerHr gpuCount memoryInGb env '
       'lastStatusChange machine{gpuDisplayName} runtime{uptimeInSeconds}}}')
PODS = ('query{myself{clientBalance pods{id name desiredStatus costPerHr gpuCount machine{gpuDisplayName} '
        'runtime{uptimeInSeconds}}}}')

TERMINAL = ('done', 'failed', 'timeout', 'error')
POLL_SECONDS = 15
API_EVERY = 60
START_LIMIT = 25 * 60  # the first start pulls the 16 GB image
LOST_LIMIT = 5 * 60
GONE_LIMIT = 120
GONE_EVERY = 5
RECHECK_SECONDS = 10
RANGE_BYTES = 16 << 20  # each request ends far inside the proxy's 100-second limit
USER_AGENT = 'msokc-batch-pod/1'

SECRETS = []  # values to hide in anything we print or write


class Refused(Exception):
    """Refused before anything was created."""


def mask(text):
    text = str(text)
    for value in SECRETS + [os.environ.get('RUNPOD_API_KEY', '')]:
        if value:
            text = text.replace(value, '[masked]')
    return re.sub(r'rpa_[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}', '[masked]', text)


def describe(error):
    return str(error) or type(error).__name__


def say(text):
    print('%s %s' % (time.strftime('%H:%M:%SZ', time.gmtime()), mask(text)), flush=True)


# 1. bundle

def repo_files(root, paths):
    """Repo-relative files to bundle, sorted: what git tracks or would track (never ignored files) under each path."""
    chosen = set()
    for raw in paths:
        rel = raw.strip()
        while rel.startswith('./'):
            rel = rel[2:]
        rel = rel.rstrip('/')
        if not rel or rel.startswith('/') or '..' in rel.split('/') or '\\' in rel:
            raise Refused('Bundle paths must be relative and inside the repo: %r' % raw)
        listed = subprocess.run(['git', '-C', str(root), 'ls-files', '-z', '--cached', '--others',
                                 '--exclude-standard', '--', rel], capture_output=True)
        if listed.returncode:
            raise Refused('git ls-files failed for %s' % rel)
        found = 0
        for name in sorted({n.decode() for n in listed.stdout.split(b'\0') if n}):
            inner = name[len(rel):].lstrip('/') if name.startswith(rel) else name
            parts = inner.split('/') if inner else []
            if any(part in SKIP_DIRS for part in parts[:-1]) or (inner and name.endswith(SKIP_SUFFIXES)):
                continue
            if any((name == x or name.startswith(x + '/')) and not (rel == x or rel.startswith(x + '/'))
                   for x in LEFTOVERS):
                continue
            path = root / name
            if not os.path.lexists(path):
                continue  # deleted in the working tree
            if path.is_symlink() or not path.is_file():
                raise Refused('Refusing %s: the bundle carries regular files only' % name)
            chosen.add(name)
            found += 1
        if not found:
            raise Refused('Nothing to bundle under %s' % rel)
    return sorted(chosen)


def check_secrets(root, files):
    key = os.environ.get('RUNPOD_API_KEY', '').encode()
    for name in files:
        if SECRET_NAME.search(name) or SECRET_HOME.search(name):
            raise Refused('Refusing %s: its name looks like a key or credential file' % name)
        data = (root / name).read_bytes()
        if SECRET_TEXT.search(data) or (key and key in data):
            raise Refused('Refusing %s: it holds text that looks like a token or private key' % name)
        if any(secret.encode() in data for secret in job_record.known_secrets()):
            raise Refused('Refusing %s: it holds the secret of a live job' % name)


def build_bundle(root, files):
    """(tar.xz bytes, SHA-256 hex) of FILES, read from the working tree."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:xz', preset=9 | lzma.PRESET_EXTREME,
                      format=tarfile.PAX_FORMAT) as tar:
        for name in files:
            path = root / name
            info = tarfile.TarInfo(name)
            stat = path.stat()
            info.size, info.mtime = stat.st_size, int(stat.st_mtime)
            info.mode = 0o755 if stat.st_mode & 0o111 else 0o644
            with path.open('rb') as f:
                tar.addfile(info, f)
    data = buffer.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def chunks(text, size=None):
    size = size or CHUNK
    return [text[i:i + size] for i in range(0, len(text), size)] or ['']


def runner_payload():
    return base64.b64encode(gzip.compress(RUNNER.read_bytes(), 9, mtime=0)).decode()


def pod_env(bundle, digest, command, secret, deadline, minutes, margin, env_secrets=(), upload_bytes=0, plain_env=()):
    """The pod's env as [(key, value)]: runner, settings, bundle parts, then RunPod secret references."""
    parts = chunks(base64.b64encode(bundle).decode())
    env = [('MSOKC_RUNNER', runner_payload()), ('MSOKC_SECRET', secret), ('MSOKC_PORT', str(PORT)),
           ('MSOKC_DEADLINE', '%d' % deadline), ('MSOKC_MINUTES', '%g' % minutes), ('MSOKC_MARGIN', '%d' % margin),
           ('MSOKC_CMD', base64.b64encode(command.encode()).decode()), ('MSOKC_SHA256', digest),
           ('MSOKC_PARTS', str(len(parts)))]
    if upload_bytes:
        env.append(('MSOKC_UPLOADS', str(int(upload_bytes))))
    env += [('MSOKC_B%d' % i, part) for i, part in enumerate(parts)]
    env += [(name, '{{ %s }}' % ref) for name, ref in env_secrets]
    env += list(plain_env)  # values from this machine's environment (the read-only weights token); never printed or recorded
    if len(env) > MAX_ENV:
        raise Refused('The pod would need %d env variables; RunPod allows %d' % (len(env), MAX_ENV))
    return env


def pod_input(name, gpu, count, cloud, disk_gb, min_ram_gb, image, env):
    spec = dict(name=name, imageName=IMAGES[image], gpuTypeId=GPUS[gpu], gpuCount=count, cloudType=cloud.upper(),
                containerDiskInGb=disk_gb, volumeInGb=0, ports='%d/http' % PORT, dockerArgs=BOOT,
                supportPublicIp=False, minCudaVersion='13.0',  # the image is CUDA 13.0: driver 580 or newer
                env=[dict(key=key, value=value) for key, value in env])
    if min_ram_gb:
        spec['minMemoryInGb'] = min_ram_gb
    return spec


def request_size(spec):
    """Bytes of the create request exactly as runpod_control.api sends it."""
    return len(json.dumps(dict(query=CREATE, variables={'input': spec})).encode())


def size_report(root, files):
    """Compressed size by top two path levels, largest first, to show what to leave out."""
    groups = {}
    for name in files:
        groups.setdefault('/'.join(name.split('/')[:2]), []).append(name)
    sizes = [(len(build_bundle(root, names)[0]) * 4 // 3, group) for group, names in groups.items()]
    return ', '.join('%s %d KB' % (group, size // 1000) for size, group in sorted(sizes, reverse=True))


# 2. money

def hourly_rate(per_gpu, count, disk_gb):
    return per_gpu * count + disk_gb * DISK_RATE


def money_check(balance, rate, minutes, count, max_price=None):
    """Raise Refused unless the run keeps the balance at or above MIN_BALANCE. Returns the planned cost."""
    cost = rate * minutes / 60
    problems = []
    if max_price is not None and rate > max_price:
        problems.append('the offer costs $%.2f/h, above --max-price $%.2f' % (rate, max_price))
    if rate > RATE_LIMIT_PER_GPU * count + 1:
        problems.append('the offer costs $%.2f/h, above $%.2f per GPU' % (rate, RATE_LIMIT_PER_GPU))
    need = max(MIN_BALANCE + cost, rate) - balance
    if balance < MIN_BALANCE:
        problems.append('balance $%.2f is under the $%.2f floor' % (balance, MIN_BALANCE))
    elif balance - cost < MIN_BALANCE:
        problems.append('%g minutes at $%.2f/h cost $%.2f, which would take the balance $%.2f under the $%.2f floor'
                        % (minutes, rate, cost, balance, MIN_BALANCE))
    if balance < rate:
        problems.append('RunPod needs an hour of credit ($%.2f) to start an on-demand pod' % rate)
    if problems:
        top_up = ' Top up at least $%.2f.' % (math.ceil(need * 100) / 100) if need > 0 else ''
        raise Refused('Refused: ' + '; '.join(problems) + '.' + top_up)
    return cost


def read_money(gpu, count, cloud):
    balance = float(control.api('query{myself{clientBalance}}', {})['myself']['clientBalance'])
    types = control.api(PRICE, {'id': GPUS[gpu], 'n': count})['gpuTypes'] or []
    match = [t for t in types if isinstance(t, dict) and t.get('id') == GPUS[gpu]]
    price = match[0].get('communityPrice' if cloud == 'community' else 'securePrice') if match else None
    if not isinstance(price, (int, float)) or not 0 < price < 100:
        raise Refused('RunPod lists no %s price for %s' % (cloud, GPUS[gpu]))
    listed = (match[0].get('lowestPrice') or {}).get('uninterruptablePrice')
    return balance, float(price), listed


# 3, 4. the pod and its runner

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # a redirect would carry the job secret to another host
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def proxy_base(pod_id):
    return 'https://%s-%d.proxy.runpod.net' % (pod_id.lower(), PORT)


def proxy_get(pod_id, path, secret, timeout=30, headers=None, limit=8 << 20):
    """(runner_answered, status, body) for one GET through the proxy. runner_answered is True when the reply
    carries the runner's own header, whatever its status."""
    request = urllib.request.Request(proxy_base(pod_id) + path, headers=dict(
        {'X-Job-Secret': secret or '', 'User-Agent': USER_AGENT}, **(headers or {})))
    try:
        response = OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    except (urllib.error.URLError, OSError, ValueError):
        return False, None, b''
    try:
        body = response.read(limit + 1) if getattr(response, 'fp', None) else b''
        answered = (response.headers or {}).get('X-Batch-Runner') == '1'
        code = response.getcode()
    except (OSError, ValueError, AttributeError):
        return False, None, b''
    finally:
        try:
            response.close()
        except Exception:
            pass
    return answered, code, body if len(body) <= limit else b''


def proxy_put(pod_id, path, secret, data, sha256='', timeout=120):
    """(runner_answered, status, reply) for one PUT through the proxy; reply is the decoded JSON or {}."""
    request = urllib.request.Request(proxy_base(pod_id) + path, data=data, method='PUT', headers={
        'X-Job-Secret': secret or '', 'User-Agent': USER_AGENT, 'Content-Type': 'application/octet-stream',
        'X-Content-SHA256': sha256})
    try:
        response = OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        response = error
    except (urllib.error.URLError, OSError, ValueError):
        return False, None, {}
    try:
        body = response.read(1 << 16) if getattr(response, 'fp', None) else b''
        answered = (response.headers or {}).get('X-Batch-Runner') == '1'
        code = response.getcode()
    except (OSError, ValueError, AttributeError):
        return False, None, {}
    finally:
        try:
            response.close()
        except Exception:
            pass
    try:
        reply = json.loads(body) if body else {}
    except ValueError:
        reply = {}
    return answered, code, reply if isinstance(reply, dict) else {}


def send_uploads(pod_id, secret, uploads, stop_by):
    """PUT each (path, bytes, sha256) of UPLOADS to the runner, then close uploads so the job starts."""
    for rel, data, digest in uploads:
        for _ in range(UPLOAD_TRIES):
            if time.time() >= stop_by:
                raise RuntimeError('The deadline came before the uploads finished')
            answered, code, reply = proxy_put(pod_id, '/upload/' + urllib.parse.quote(rel), secret, data, digest)
            if answered and code == 200:
                break
            if answered and code == 409 and reply.get('error') == 'the file exists':
                status = runner_status(pod_id, secret) or {}
                listed = (status.get('uploads') or {}).get('files') or []
                if any(f.get('path') == rel and f.get('sha256') == digest for f in listed):
                    break  # an earlier try landed; its reply was lost
            if answered and code not in (409,):
                raise RuntimeError('The runner refused upload %s: %s %s' % (rel, code, reply.get('error')))
            time.sleep(UPLOAD_PAUSE)
        else:
            raise RuntimeError('Upload %s did not land after %d tries' % (rel, UPLOAD_TRIES))
    answered, code, reply = proxy_put(pod_id, '/upload-done', secret, b'')
    if not (answered and code == 200):
        raise RuntimeError('The runner did not close uploads: %s %s' % (code, reply.get('error')))
    say('uploaded %d files, %d bytes; the job starts' % (len(uploads), sum(len(d) for _, d, _ in uploads)))


def runner_status(pod_id, secret):
    answered, code, body = proxy_get(pod_id, '/status', secret)
    if not answered or code != 200:
        return None
    try:
        status = json.loads(body)
    except ValueError:
        return None
    return status if isinstance(status, dict) and str(status.get('runner', '')).startswith('batch_runner/') else None


def check_gpus(status, gpu, count):
    gpus = status.get('gpus')
    if not isinstance(gpus, list):
        raise RuntimeError('The runner could not read the GPUs: %s' % (gpus or {}).get('error', 'no answer'))
    names = [g.get('name') for g in gpus if isinstance(g, dict)]
    if len(names) != count or any(n not in GPU_ALIASES.get(gpu, (GPUS[gpu],)) for n in names):
        raise RuntimeError('Wrong GPUs: wanted %d x %s, the pod has %s' % (count, GPUS[gpu], names))
    return names


def check_topology(status, count):
    """Two GPUs: the pair must be on NVLink (a two-GPU job measures NVLink, not PCIe). Eight: a warning only."""
    if count == 1:
        return None
    topo = status.get('topology')
    if count == 2:
        if not isinstance(topo, dict) or topo.get('all_pairs_nvlink') is not True:
            raise RuntimeError('The two GPUs are not joined by NVLink: %s' % (
                (topo or {}).get('not_nvlink') or (topo or {}).get('error') or 'the runner reported no topology'))
        return topo
    if isinstance(topo, dict) and topo.get('all_pairs_nvlink') is not True:
        say('WARNING: not every GPU pair has NVLink: %s' % (topo.get('not_nvlink') or topo.get('error')))
    return topo


def wait_for_job(pod_id, secret, gpu, count, stop_by, on_answer=None):
    """Poll the runner until its job ends; return the last status. Raises on any sign of trouble. ON_ANSWER runs
    once, when the runner first answers (the uploads go then)."""
    started = last_ok = time.monotonic()
    last_api = last_line = 0.0
    seen = gpus_checked = False
    state = None
    api_errors = 0
    while True:
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the job ended')
        if time.monotonic() - last_api >= API_EVERY:
            last_api = time.monotonic()
            try:
                pod = control.status(pod_id)
                api_errors = 0
            except RuntimeError as error:
                api_errors += 1
                if api_errors >= 5:
                    raise RuntimeError('The RunPod API failed five times in a row: %s' % error) from None
                pod = {'desiredStatus': 'RUNNING'}  # one failed read proves nothing
            if pod is None or pod.get('desiredStatus') != 'RUNNING':
                raise RuntimeError('The pod left RUNNING: %s' % (pod or {}).get('desiredStatus'))
        status = runner_status(pod_id, secret)
        now = time.monotonic()
        if status is None:
            if not seen and now - started > START_LIMIT:
                raise RuntimeError('The runner did not answer within %d minutes' % (START_LIMIT // 60))
            if seen and now - last_ok > LOST_LIMIT:
                raise RuntimeError('The runner stopped answering for %d minutes' % (LOST_LIMIT // 60))
            if not seen and now - last_line >= 60:
                say('waiting for the pod to start (%d s)' % (now - started))
                last_line = now
        else:
            last_ok = now
            if not seen:
                seen = True
                stop = status.get('self_stop') or {}
                say('runner answered after %d s; bundle %s' % (now - started, str(status.get('bundle_sha256'))[:12]))
                if stop.get('pod_id') and stop.get('pod_key'):
                    say('the pod can stop itself (%s)' % ('runpodctl' if stop.get('runpodctl') else 'GraphQL'))
                else:
                    say('WARNING: the pod has no pod-scoped key, so it cannot stop itself; the off-pod guard and '
                        'this tool remain')
                if on_answer is not None:
                    on_answer()
            if not gpus_checked and status.get('gpus') is not None:
                say('GPUs: %s; RAM %s' % (check_gpus(status, gpu, count), status.get('ram')))
                gpus_checked = True
                topo = check_topology(status, count)
                if topo is not None:
                    say('topology: %s GPUs, every pair NVLink: %s' % (topo.get('gpus'), topo.get('all_pairs_nvlink')))
            if status.get('state') != state or now - last_line >= 60:
                state = status.get('state')
                tail = (status.get('log_tail') or '').strip().splitlines()
                say('state %s, job %s s, %s' % (state, status.get('job_elapsed_s'), tail[-1][:160] if tail else ''))
                last_line = now
            if state in TERMINAL:
                if not gpus_checked:
                    check_gpus(status, gpu, count)
                    check_topology(status, count)
                return status
        time.sleep(POLL_SECONDS)


def fetch_file(pod_id, secret, rel, size, digest, dest, stop_by):
    """Copy one file in ranges, each well inside the proxy's time limit. True if size and SHA-256 match."""
    part = dest.with_name(dest.name + '.part')
    sha = hashlib.sha256()
    quoted = urllib.parse.quote(rel)
    with part.open('wb') as f:
        offset = 0
        while offset < size:
            end = min(size, offset + RANGE_BYTES) - 1
            for attempt in range(4):
                if time.time() >= stop_by:
                    raise RuntimeError('The deadline came during the download')
                answered, code, body = proxy_get(pod_id, '/files/' + quoted, secret, timeout=90,
                                                 headers={'Range': 'bytes=%d-%d' % (offset, end)},
                                                 limit=RANGE_BYTES)
                if answered and code in (200, 206) and len(body) == end - offset + 1:
                    break
                time.sleep(3)
            else:
                raise RuntimeError('Could not download %s' % rel)
            f.write(body)
            sha.update(body)
            offset = end + 1
    if sha.hexdigest() != digest:
        return False
    os.replace(part, dest)
    return True


def download(pod_id, secret, out, stop_by):
    """Copy every file the runner lists into OUT. Returns [(path, size, sha256, ok)]."""
    answered, code, body = proxy_get(pod_id, '/files', secret)
    if not answered or code != 200:
        raise RuntimeError('The runner did not list its files (HTTP %s)' % code)
    listing = json.loads(body).get('files')
    if not isinstance(listing, list):
        raise RuntimeError('The runner sent a bad file list')
    saved = []
    for item in listing:
        item = item if isinstance(item, dict) else {}
        rel, size, digest = safe_relpath(item.get('path')), item.get('size'), item.get('sha256')
        if rel is None or rel.split('/')[0] == RECORDS or not isinstance(size, int) or size < 0 \
                or not isinstance(digest, str):
            say('skipping a listed file with a bad name or size: %r' % (item.get('path'),))
            continue
        dest = out.joinpath(*rel.split('/'))
        if out.resolve() not in dest.resolve().parents:
            say('skipping %r: it would land outside %s' % (rel, out))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        ok = fetch_file(pod_id, secret, rel, size, digest, dest, stop_by)
        if not ok:  # a file still growing: list it again once
            again = [i for i in json.loads(proxy_get(pod_id, '/files', secret)[2] or b'{}').get('files', [])
                     if isinstance(i, dict) and i.get('path') == rel]
            if again and isinstance(again[0].get('size'), int):
                size, digest = again[0]['size'], again[0].get('sha256')
                ok = fetch_file(pod_id, secret, rel, size, digest, dest, stop_by)
        if not ok:
            part = dest.with_name(dest.name + '.part')
            if part.exists():
                os.replace(part, dest)
            say('WARNING: %s changed while it was copied; kept the copy as it came' % rel)
        saved.append((rel, size, digest, ok))
    return saved


# 5. stop

def arm_guard(pod_id, deadline, records):
    """Start the off-pod guard (runpod_lab_deadline, with this tool's longer cap) and wait until it is armed."""
    evidence, log_path = records / 'guard.json', records / 'guard.log'
    with log_path.open('a' if log_path.exists() else 'x') as log:  # `attach` arms again beside the first guard's log
        guard = subprocess.Popen([sys.executable, str(HERE / 'batch_pod.py'), 'guard', '--pod-id', pod_id,
                                  '--deadline-epoch', repr(deadline), '--evidence', str(evidence)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(200):
        if guard.poll() is not None:
            raise RuntimeError('The deadline guard exited early; see %s' % log_path)
        try:
            state = json.loads(evidence.read_text())
            if state.get('state') == 'armed' and state.get('pod_id') == pod_id and state.get('pid') == guard.pid:
                break
        except (OSError, ValueError):
            pass
        time.sleep(.05)
    else:
        raise RuntimeError('The deadline guard did not arm')
    if os.path.exists('/usr/bin/caffeinate'):  # a Mac: keep it awake while the guard waits
        subprocess.Popen(['/usr/bin/caffeinate', '-i', '-s', '-w', str(guard.pid)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return guard


def raise_guard_cap():
    cutoff.MAX_SECONDS = GUARD_MAX_SECONDS


def guard_pids(pod_id):
    """PIDs of this tool's guard processes for POD_ID."""
    try:
        listed = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    pids = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(' ')
        words = args.split()
        if ('batch_pod.py' in args and 'guard' in words and '--pod-id' in words
                and words[words.index('--pod-id') + 1:][:1] == [pod_id] and pid.isdigit()):
            pids.append(int(pid))
    return [p for p in pids if p != os.getpid()]


def retire_guards(pod_id, guard=None):
    if guard is not None and guard.poll() is None:
        guard.terminate()
        try:
            guard.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guard.kill()
    for pid in guard_pids(pod_id):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def wait_gone(pod_id, secret):
    """True once the runner stops answering through the proxy."""
    until = time.monotonic() + GONE_LIMIT
    while True:
        answered, _, _ = proxy_get(pod_id, '/status', secret, timeout=15)
        if not answered:
            return True
        if time.monotonic() >= until:
            return False
        time.sleep(GONE_EVERY)


def stop_and_verify(pod_id, secret):
    """Stop POD_ID; True only when the provider shows it stopped and its runner no longer answers."""
    say('stopping pod %s' % pod_id)
    try:
        lab_create.stop_known(pod_id)  # podStop until the provider shows EXITED with no runtime
    except RuntimeError as error:
        say('STOP NOT CONFIRMED by the provider: %s' % error)
        return False
    if not wait_gone(pod_id, secret):
        say('STOP NOT CONFIRMED: the provider shows the pod stopped, but its runner still answers')
        return False
    say('stop verified: EXITED, no runtime, and /status no longer answers')
    return True


# commands

def write_record(records, name, payload):
    text = mask(json.dumps(payload, indent=2, sort_keys=True))
    (records / name).write_text(text + '\n')


def created_pods(name):
    """IDs of pods named NAME, asked twice: a reply that timed out may still have made one."""
    found = set(lab_create.find_pods(name))
    time.sleep(RECHECK_SECONDS)
    return sorted(found | set(lab_create.find_pods(name)))


def stop_found(name, secret, error):
    """After a create call with no clear reply: stop and verify any pod named NAME. Returns the exit code."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            found = created_pods(name)
        except RuntimeError as lookup:
            say('ERROR: the create call failed (%s) and the pod list could not be read (%s). Check the account '
                'for a pod named %s now.' % (describe(error), lookup, name))
            return 3
        if not found:
            say('RunPod created no pod: %s' % describe(error))
            return 4
        say('the creation reply was unclear (%s); stopping %s, found by name' % (describe(error), found))
        verified = all([stop_and_verify(pod_id, secret) for pod_id in found])
        return 1 if verified else 3
    finally:
        signal.signal(signal.SIGINT, previous)


def cmd_run(a):
    gpu, count, minutes = a.gpu, a.count, a.minutes
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if not a.cmd.strip() or len(a.cmd) > 8000 or '\x00' in a.cmd:
        raise Refused('--cmd must be a non-empty command under 8,000 characters')
    disk_gb = a.disk_gb or (100 if count == 1 else 200 if count == 2 else 800)
    min_ram_gb = a.min_ram_gb if a.min_ram_gb is not None else (1300 if count == 8 else 0)
    if not 20 <= disk_gb <= 2000:
        raise Refused('--disk-gb must be between 20 and 2000')
    env_secrets = []
    for item in a.env_secret:
        name, _, ref = item.partition('=')
        if (not ENV_NAME.fullmatch(name) or name.startswith(('MSOKC_', 'RUNPOD_')) or not SECRET_REF.fullmatch(ref)):
            raise Refused('--env-secret takes NAME=RUNPOD_SECRET_name, for example HF_TOKEN=RUNPOD_SECRET_hf_token')
        env_secrets.append((name, ref))
    plain_env = []
    if getattr(a, 'require_hf_token', False):
        token = os.environ.get('HF_TOKEN', '').strip()
        if not token:
            raise Refused('--require-hf-token: env HF_TOKEN is not set')
        if not re.fullmatch(r'[A-Za-z0-9_-]{8,200}', token):
            raise Refused('HF_TOKEN is malformed (letters, digits, - and _ only)')
        if any(name == 'HF_TOKEN' for name, _ in env_secrets):
            raise Refused('HF_TOKEN comes from --env-secret or from --require-hf-token, not both')
        SECRETS.append(token)  # masked in everything this tool prints or writes
        plain_env.append(('HF_TOKEN', token))
    out = Path(a.out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)

    files = repo_files(REPO, a.path or DEFAULT_PATHS)
    check_secrets(REPO, files)
    bundle, digest = build_bundle(REPO, files)
    uploads = []
    if a.upload:
        sent = repo_files(REPO, a.upload)
        check_secrets(REPO, sent)
        twice = sorted(set(sent) & set(files))
        if twice:
            raise Refused('Already in the bundle, so not uploaded as well: %s' % ', '.join(twice))
        for rel in sent:
            data = (REPO / rel).read_bytes()
            uploads.append((rel, data, hashlib.sha256(data).hexdigest()))
        if sum(len(d) for _, d, _ in uploads) > UPLOAD_LIMIT:
            raise Refused('The uploads hold more than %d bytes' % UPLOAD_LIMIT)
    upload_bytes = sum(len(d) for _, d, _ in uploads)
    secret = secrets.token_hex(32)
    SECRETS.append(secret)
    margin = int(min(300, max(60, minutes * 12)))
    name = NAME_PREFIX + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + secrets.token_hex(2)

    def make_spec(deadline):
        env = pod_env(bundle, digest, a.cmd, secret, deadline, minutes, margin, env_secrets, upload_bytes, plain_env)
        return pod_input(name, gpu, count, a.cloud, disk_gb, min_ram_gb, a.image, env)

    size = request_size(make_spec(time.time() + minutes * 60))
    say('bundle: %d files, %d bytes tar.xz, sha256 %s; create request %d bytes (limit %d)'
        % (len(files), len(bundle), digest[:12], size, REQUEST_BUDGET))
    if uploads:
        say('uploads after start: %d files, %d bytes' % (len(uploads), upload_bytes))
    if size > REQUEST_BUDGET:
        raise Refused('The bundle is too big: the create request would be %d bytes, and RunPod refuses more than '
                      '%d (we send at most %d). Bundle only what the job needs with --path. Sizes as base64: %s.'
                      % (size, REQUEST_LIMIT, REQUEST_BUDGET, size_report(REPO, files)))
    balance, per_gpu, listed = read_money(gpu, count, a.cloud)
    rate = hourly_rate(per_gpu, count, disk_gb)
    refusal = None
    try:
        cost = money_check(balance, rate, minutes, count, a.max_price)
    except Refused as error:
        if not a.dry_run:
            raise
        cost, refusal = rate * minutes / 60, str(error)
    say('balance $%.2f; %d x %s %s at $%.2f/h; %g minutes cost at most $%.2f, leaving $%.2f'
        % (balance, count, GPUS[gpu], a.cloud, rate, minutes, cost, balance - cost))
    if listed is None:
        say('note: RunPod lists no on-demand offer for %d x %s right now; the create may fail for capacity'
            % (count, GPUS[gpu]))
    plan = dict(name=name, gpu=GPUS[gpu], count=count, cloud=a.cloud, minutes=minutes, margin_s=margin,
                command=a.cmd, image=IMAGES[a.image], disk_gb=disk_gb, min_ram_gb=min_ram_gb,
                env_secrets=[n + '=' + r for n, r in env_secrets], hf_token_passed=bool(plain_env), files=files, bundle_bytes=len(bundle),
                uploads=[dict(path=r, size=len(d), sha256=h) for r, d, h in uploads],
                bundle_sha256=digest, request_bytes=size, balance=balance, rate_per_hour=rate,
                planned_cost=cost, repo_commit=subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                                                              capture_output=True, text=True).stdout.strip(),
                repo_dirty=bool(subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--'] + files,
                                               capture_output=True, text=True).stdout.strip()))
    if a.dry_run:
        print(mask(json.dumps(dict(plan, dry_run=True, refused=refusal), indent=2)))
        return 2 if refusal else 0
    records = out / RECORDS
    records.mkdir(parents=True, exist_ok=True)
    write_record(records, 'plan.json', plan)
    if lab_create.find_pods(name):
        raise Refused('A pod named %s exists already' % name)

    deadline = time.time() + minutes * 60
    spec = make_spec(deadline)
    created_at = time.time()
    try:
        reply = control.api(CREATE, {'input': spec}, timeout=60)['podFindAndDeployOnDemand']
        pod_id = reply.get('id') if isinstance(reply, dict) else None
        if not isinstance(pod_id, str) or not POD_ID.fullmatch(pod_id):
            raise RuntimeError('The creation reply had no pod id')
    except BaseException as error:  # Ctrl-C too: a pod may exist although no reply came
        return stop_found(name, secret, error)

    try:
        rate_now = float(reply.get('costPerHr'))
    except (TypeError, ValueError):
        rate_now = rate
    rec = dict(provider='runpod', id=pod_id, label=name, secret=secret, out=str(out), deadline_epoch=deadline, gpu=gpu,
               count=count, rate_per_hour=rate_now, once=0.0, created_epoch=created_at,
               purpose=a.purpose or a.cmd[:60], spend_file=str(Path(a.spend_file).absolute()) if a.spend_file else None,
               uploads_sent=not uploads, allow_no_nvlink=False, kind=a.cloud, where='RunPod', minutes=minutes,
               credit_before=balance)

    def prepare(guard):
        actual = float(reply.get('costPerHr'))
        say('created pod %s at $%.3f/h; guard %d armed for %s UTC'
            % (pod_id, actual, guard.pid, time.strftime('%H:%M', time.gmtime(deadline))))
        write_record(records, 'pod.json', dict(reply, deadline_epoch=deadline, guard_pid=guard.pid,
                                                created_epoch=created_at))
        if reply.get('name') != name or reply.get('gpuCount') != count:
            raise RuntimeError('The created pod does not match the request')
        if not 0 < actual <= rate * 1.05 + 0.05:
            raise RuntimeError('The pod costs $%.3f/h; the offer said $%.3f/h' % (actual, rate))
        money_check(balance, actual, minutes, count, a.max_price)
        if min_ram_gb and not (reply.get('memoryInGb') or 0) >= min_ram_gb:
            raise RuntimeError('The pod has %s GB of RAM; asked for %d' % (reply.get('memoryInGb'), min_ram_gb))
    return conclude(rec, lambda: arm_guard(pod_id, deadline, records), prepare,
                    (lambda: send_uploads(pod_id, secret, uploads, deadline - 20)) if uploads else None,
                    deadline - 20, fresh=True)


def spend_line(started, ended, pod_id, count, gpu, cloud, rate, minutes, cost, purpose, result):
    return '| %s-%s | runpod %s | %d\u00d7 %s %s, $%.2f/h (RunPod) | %.1f | about $%.2f | %s | %s |' % (
        time.strftime('%H:%M', time.gmtime(started)), time.strftime('%H:%M', time.gmtime(ended)), pod_id, count,
        GPUS[gpu].replace('NVIDIA ', ''), cloud, rate, minutes, cost, purpose.replace('|', '/'),
        result.replace('|', '/'))


def conclude(rec, arm, prepare, upload_cb, stop_by, fresh=False):
    """From the created pod to its verified stop: write the job record (FRESH), arm the guard, wait for the job,
    download, stop and verify, write summary.json and the spend line, remove the record. `run` and `attach` both
    end here, so they end alike. Returns the exit code."""
    pod_id, secret, out = rec['id'], rec['secret'], Path(rec['out'])
    records = out / RECORDS
    guard = None
    failure = None
    final = None
    saved = []

    def uploaded():
        upload_cb()
        job_record.update('runpod', pod_id, uploads_sent=True)
    try:
        if fresh:
            job_record.write(rec)
        guard = arm()
        prepare(guard)
        final = wait_for_job(pod_id, secret, rec['gpu'], rec['count'], stop_by, uploaded if upload_cb else None)
        write_record(records, 'status.json', final)
        say('job %s (exit code %s); downloading' % (final.get('state'), final.get('exit_code')))
        saved = download(pod_id, secret, out, stop_by)
        say('downloaded %d files to %s' % (len(saved), out))
    except BaseException as error:  # Ctrl-C too: the pod must stop
        failure = error
        say('ERROR: %s' % describe(error))
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not cut the stop short
    try:
        verified = stop_and_verify(pod_id, secret)
    finally:
        signal.signal(signal.SIGINT, previous)
    stopped_at = time.time()
    if verified:
        retire_guards(pod_id, guard)
    rate_now = rec['rate_per_hour']
    minutes_up = (stopped_at - rec['created_epoch']) / 60
    spent = rate_now * minutes_up / 60
    try:
        balance_now = float(control.api('query{myself{clientBalance}}', {})['myself']['clientBalance'])
    except (RuntimeError, KeyError, TypeError, ValueError):
        balance_now = None
    final = final or {}
    result = '%s%s; %s' % (final.get('state') or 'no result', '' if final.get('exit_code') is None else
                           ' (exit %s)' % final.get('exit_code'), 'stop verified' if verified else
                           'STOP NOT VERIFIED')
    if failure is not None:
        result += '; error: %s' % describe(failure)[:120]
    line = spend_line(rec['created_epoch'], stopped_at, pod_id, rec['count'], rec['gpu'], rec.get('kind', '?'),
                      rate_now, minutes_up, spent, rec.get('purpose') or 'batch job', result)
    summary = dict(pod_id=pod_id, name=rec['label'], state=final.get('state'), exit_code=final.get('exit_code'),
                   error=None if failure is None else describe(failure),
                   files=[dict(path=p, size=s, sha256=d, verified=ok) for p, s, d, ok in saved],
                   stop_verified=verified, guard_left_armed=not verified, minutes_billed=round(minutes_up, 1),
                   rate_per_hour=rate_now, cost_so_far=round(spent, 2), balance_now=balance_now, spend_line=line)
    records.mkdir(parents=True, exist_ok=True)
    write_record(records, 'summary.json', summary)
    (records / 'spend_line.md').write_text(mask(line) + '\n')
    if rec.get('spend_file'):
        with open(rec['spend_file'], 'a') as f:
            f.write(mask(line) + '\n')
    say('cost so far: about $%.2f ($%.3f/h for %.1f minutes, creation to verified stop); balance now %s'
        % (spent, rate_now, minutes_up, 'unknown' if balance_now is None else '$%.2f' % balance_now))
    print(mask(line))
    if not verified:
        say('STOP NOT VERIFIED for %s: the off-pod guard stays armed. Check the RunPod account now.' % pod_id)
        return 3
    job_record.remove('runpod', pod_id)
    if failure is not None or final.get('state') != 'done' or final.get('exit_code') != 0:
        return 1
    return 0


def pod_secret(pod):
    for item in (pod or {}).get('env') or []:
        if isinstance(item, str) and item.startswith('MSOKC_SECRET='):
            value = item.split('=', 1)[1]
            if re.fullmatch(r'[0-9a-f]{64}', value):
                SECRETS.append(value)
                return value
    return None


def check_pod_id(pod_id):
    if not POD_ID.fullmatch(pod_id or ''):
        raise Refused('A pod id is one to 64 letters or digits')


def cmd_status(a):
    check_pod_id(a.pod)
    pod = control.api(POD, {'id': a.pod})['pod']
    if pod is None:
        print(json.dumps(dict(pod_id=a.pod, found=False)))
        return 1
    secret = pod_secret(pod)
    uptime = ((pod.get('runtime') or {}).get('uptimeInSeconds'))
    report = {k: pod.get(k) for k in ('id', 'name', 'desiredStatus', 'costPerHr', 'gpuCount', 'memoryInGb')}
    report.update(gpu=(pod.get('machine') or {}).get('gpuDisplayName'), uptime_s=uptime,
                  cost_this_run=None if uptime is None else round(uptime / 3600 * float(pod.get('costPerHr') or 0), 2))
    if pod.get('desiredStatus') == 'RUNNING':
        if secret is None:
            report['runner'] = 'no job secret in the pod env (not a batch_pod pod?)'
        else:
            status = runner_status(a.pod, secret)
            report['runner'] = status if status is not None else 'no answer'
    print(mask(json.dumps(report, indent=2)))
    return 0


def cmd_stop(a):
    check_pod_id(a.pod)
    pod = control.api(POD, {'id': a.pod})['pod']
    if pod is None:
        print(json.dumps(dict(pod_id=a.pod, found=False)))
        return 1
    secret = pod_secret(pod)
    uptime = (pod.get('runtime') or {}).get('uptimeInSeconds')
    verified = stop_and_verify(a.pod, secret)
    if verified:
        retire_guards(a.pod)
        job_record.remove('runpod', a.pod)  # nothing is left to attach to
    if uptime is not None:
        say('this run: about $%.2f (%.1f minutes at $%s/h)'
            % (uptime / 3600 * float(pod.get('costPerHr') or 0), uptime / 60, pod.get('costPerHr')))
    return 0 if verified else 3


def cmd_list(a):
    me = control.api(PODS, {})['myself']
    say('balance $%.2f' % float(me.get('clientBalance') or 0))
    pods = me.get('pods') or []
    recorded = set(job_record.ids('runpod'))
    for pod in pods:
        uptime = (pod.get('runtime') or {}).get('uptimeInSeconds')
        mark = ''
        if pod.get('desiredStatus') == 'RUNNING':
            mark = '  [has a record]' if pod.get('id') in recorded else '  [no record: results cannot be fetched]'
        print('%-16s %-8s %3sx %-10s $%-6s %8s  %s%s%s' % (
            pod.get('id'), pod.get('desiredStatus'), pod.get('gpuCount'), (pod.get('machine') or {}).get(
                'gpuDisplayName'), pod.get('costPerHr'), '-' if uptime is None else '%d s' % uptime, pod.get('name'),
            '' if str(pod.get('name', '')).startswith(NAME_PREFIX) else '  (not a batch pod)', mark))
    running = [p.get('id') for p in pods if p.get('desiredStatus') == 'RUNNING']
    if running:
        say('RUNNING and billing: %s' % ', '.join(running))
        orphans = [i for i in running if i not in recorded]
        if orphans:
            say('NO RECORD for %s: `attach` cannot fetch their results; stop them with `stop POD`' % ', '.join(orphans))
    elif not pods:
        say('no pods')
    stale = sorted(recorded - {p.get('id') for p in pods})
    if stale:
        say('records with no pod: %s (`attach POD` removes each)' % ', '.join(stale))
    return 0


def attach_one(pod_id):
    """Finish the job of a `run` that died. Returns the exit code `run` would have returned."""
    check_pod_id(pod_id)
    try:
        rec = job_record.read('runpod', pod_id)
    except job_record.NoRecord as error:
        raise Refused('%s: results cannot be fetched; `stop %s` stops the pod' % (error, pod_id)) from None
    secret = rec['secret']
    SECRETS.append(secret)
    deadline, out = rec['deadline_epoch'], Path(rec['out'])
    pod = control.api(POD, {'id': pod_id})['pod']
    if pod is None or pod.get('desiredStatus') != 'RUNNING':
        say('pod %s is already %s: a stopped pod\'s disk is wiped, so its results are lost; removed its job record'
            % (pod_id, 'gone' if pod is None else pod.get('desiredStatus')))
        say('no spend line: the pod\'s end time is unknown; add one from the account (record said %s UTC, $%s/h)'
            % (time.strftime('%H:%M', time.gmtime(rec['created_epoch'])), rec['rate_per_hour']))
        retire_guards(pod_id)
        job_record.remove('runpod', pod_id)
        return 1
    stop_by, guard_by = deadline - 20, deadline
    if time.time() >= stop_by:
        stop_by = time.time() + ATTACH_GRACE
        guard_by = stop_by + 60
        say('the deadline passed; looking for results for up to %d s, then stopping the pod' % ATTACH_GRACE)
    say('attaching to pod %s (job record %s)' % (pod_id, job_record.path('runpod', pod_id)))
    retire_guards(pod_id)  # the guard from before the restart is gone; one that is not must not double up
    (out / RECORDS).mkdir(parents=True, exist_ok=True)

    def prepare(guard):
        say('guard %d armed for %s UTC' % (guard.pid, time.strftime('%H:%M', time.gmtime(guard_by))))

    def uploads_landed():
        status = runner_status(pod_id, secret) or {}
        if not (status.get('uploads') or {}).get('done'):
            raise RuntimeError('The launcher died before it sent all its uploads, so the job cannot run')
        say('the uploads had all landed')
    return conclude(rec, lambda: arm_guard(pod_id, guard_by, out / RECORDS), prepare,
                    None if rec.get('uploads_sent') else uploads_landed, stop_by)


def cmd_attach(a):
    if bool(a.all) == bool(a.pod):
        raise Refused('Name one pod, or say --all')
    if not a.all:
        return attach_one(a.pod)
    codes = job_record.attach_all(HERE / 'batch_pod.py', 'runpod', say)
    for ident, code in sorted(codes.items()):
        say('pod %s: exit %d' % (ident, code))
    return job_record.worst(codes)


def cmd_guard(a):
    raise_guard_cap()
    return cutoff.main(['--pod-id', a.pod_id, '--deadline-epoch', a.deadline_epoch, '--evidence', a.evidence])


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run one job on a fresh pod')
    run.add_argument('--gpu', choices=sorted(GPUS), required=True)
    run.add_argument('--count', type=int, choices=(1, 2, 8), default=1)
    run.add_argument('--minutes', type=float, required=True, help='the pod\'s whole life, image pull included')
    run.add_argument('--cmd', required=True, help='bash command run from the bundle\'s root; write results to $JOB_OUT')
    run.add_argument('--out', required=True, help='new or empty local folder for the results')
    run.add_argument('--path', action='append', help='repo path to bundle (repeat); default serving/ and tools/gpu/')
    run.add_argument('--cloud', choices=('community', 'secure'), default='community')
    run.add_argument('--env-secret', action='append', default=[], metavar='NAME=RUNPOD_SECRET_name')
    run.add_argument('--require-hf-token', action='store_true', help='pass env HF_TOKEN (the read-only weights token) to the '
                     'pod as HF_TOKEN; refuse if it is not set. It is masked in every line and file this tool writes.')
    run.add_argument('--max-price', type=float, help='refuse an offer above this many $ per hour for the pod')
    run.add_argument('--disk-gb', type=int, help='container disk; default 100 for 1 GPU, 800 for 8')
    run.add_argument('--min-ram-gb', type=int, help='least pod RAM; default 1300 for 8 GPUs, none for 1')
    run.add_argument('--image', choices=sorted(IMAGES), default='digest')
    run.add_argument('--upload', action='append', default=[],
                     help='repo file sent after the runner answers, for files the create request cannot carry '
                          '(repeat); the job starts once all have landed')
    run.add_argument('--dry-run', action='store_true', help='build and price everything, create nothing')
    run.add_argument('--purpose', help='the spend line\'s Purpose column; default the command\'s start')
    run.add_argument('--spend-file', help='append the spend line to this file')
    for name, text in (('status', 'the pod and its runner'), ('stop', 'stop a pod and verify the stop')):
        sub.add_parser(name, help=text).add_argument('pod')
    sub.add_parser('list', help='every pod in the account, and the balance; marks pods with no job record')
    attach = sub.add_parser('attach', help='finish the job of a `run` that died: download, stop, verify')
    attach.add_argument('pod', nargs='?')
    attach.add_argument('--all', action='store_true', help='every job record, all at once')
    guard = sub.add_parser('guard')  # internal: the off-pod deadline guard
    guard.add_argument('--pod-id', required=True)
    guard.add_argument('--deadline-epoch', required=True)
    guard.add_argument('--evidence', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return dict(run=cmd_run, status=cmd_status, stop=cmd_stop, list=cmd_list, guard=cmd_guard,
                    attach=cmd_attach)[a.command](a)
    except Refused as error:
        print(mask(error), file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(mask(error), file=sys.stderr)
        return 1
    except Exception:  # anything else: show the traceback, masked
        print(mask(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
