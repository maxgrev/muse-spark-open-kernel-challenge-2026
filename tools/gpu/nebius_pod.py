"""Run one batch job on a fresh Nebius AI Cloud VM over HTTPS only: no ssh, no open port. The Nebius twin of
vast_pod.py; it imports the bundle, money, tunnel and log helpers of batch_pod.py and vast_pod.py.

  python3 tools/gpu/nebius_pod.py reach
  python3 tools/gpu/nebius_pod.py price [--gpu h200|h100] [--count 1|8] [--minutes N]
  python3 tools/gpu/nebius_pod.py probe [--minutes 15] [--preemptible] [--user-data-kb N] --credit USD
  python3 tools/gpu/nebius_pod.py run --gpu h200|h100 --count 1|8 --minutes N --cmd '...' --out DIR --credit USD
          [--path P ...] [--upload FILE ...] [--upload-ignored results/lab-inputs/F ...] [--preemptible]
          [--cap-policy] [--max-price X] [--region R] [--workspace-gib N] [--boot-gib N] [--subnet-id ID]
          [--require-hf-token]
          [--sync-every SECONDS] [--sync-max-mb MB] [--purpose TEXT] [--spend-file PATH] [--dry-run]
  python3 tools/gpu/nebius_pod.py list | status INSTANCE | destroy INSTANCE | attach INSTANCE | --all
  python3 tools/gpu/nebius_pod.py policies [--delete]    leftover pricing policies of this tool
  python3 tools/gpu/nebius_pod.py debug-get PATH [--logs] [--param K=V ...]    one GET, to see the reply; `--trace` on run, probe
                                                          and debug-get prints one line per API call on stderr

Credentials, all from the environment, none ever printed or written (names follow the official CLI and SDK where
they have one; see research/2026-11-14/nebius.md):
  NEBIUS_CREDENTIALS  the credentials file `nebius iam auth-public-key generate --output F` writes (JSON with
                      "subject-credentials": the service account's private key, key id and ids). Our side signs a
                      5-minute RS256 JWT with `openssl`, swaps it for a 12-hour access token, and renews it.
  NEBIUS_SERVICE_ACCOUNT_ID, NEBIUS_PUBLIC_KEY_ID, NEBIUS_PRIVATE_KEY
                      instead of the file, for an owner who made the key pair by hand and uploaded the public key in
                      the console: the three values the CLI's --service-account-id, --public-key-id and
                      --private-key-file take (the key as PEM text).
  NEBIUS_IAM_TOKEN    instead of the key: one 12-hour access token (`nebius iam get-access-token`), as the SDK reads.
  NEBIUS_PROJECT_ID   project-... of the region you run in (a project belongs to one region).
  HF_TOKEN            read-only Hugging Face token; goes to the instance inside the user-data, over TLS.
  NEBIUS_CREDIT_USD   (or --credit) the balance the console shows now: the API gives no balance.

`run`, in this order:
  1. Bundles repo files as batch_pod.py does (same refusals, and none may hold a token we know of).
  2. Refuses a user-data text over 32,768 characters (Nebius's limit) before any call. Reads live spot prices (no
     login needed), the project's platforms, quota and subnet. Refuses when the price, the time or the credit break a
     limit: --max-price, --minutes, MIN_BALANCE.
  3. Creates the VM (judge's image in a container; boot disk; one fast workspace disk; dynamic public IP for outbound
     traffic only; recovery policy FAIL; NO service account, so the VM holds no Nebius credential). --preemptible adds
     `preemptible: {onPreemption: STOP}` and `followsSpotPrice: {}`: the VM pays the live spot price and nothing else
     is made; --max-price is then our own cap, checked before the create and every 5 minutes while it runs (the VM is
     deleted when the price passes it). --cap-policy also makes a Nebius pricing policy as the cap (a separate
     resource: made first, waited on until ACTIVE, deleted after the VM; a failed create deletes it too). At once
     after the create it writes the job record ~/.msokc-jobs/nebius-INSTANCE.json and arms the off-instance guard.
     A new VM reads STOPPED, CREATING or STARTING for a while: that is start-up (bound: 15 minutes); only a state
     after the first RUNNING, or the bound, ends the job.
  4. Reads the VM's serial console through Nebius Logging (Loki over HTTPS) until the runner prints its tunnel
     address with the right HMAC tag, then talks to the runner through the tunnel exactly as vast_pod.py does.
     While the job runs, a thread copies its new and changed output files to --out every --sync-every seconds (default
     120 for runs over 20 minutes; 0 = off): files unchanged for 30 s, up to --sync-max-mb (default 64), checked by
     SHA-256; an error is one log line and never stops the run. The final download still runs and overwrites. If the
     VM stops before the job ends (Nebius preempts a preemptible VM, with 60 seconds' notice), the tool says
     PREEMPTED, keeps the synced files, writes the summary and the spend line ("preempted after N minutes"), and
     deletes; exit 1. Files finished before the last sync are safe; the arm running at the stop is lost.
  5. Deletes the VM and checks: the VM is gone, its disks are gone, the policy is gone, no leftover address, and
     the tunnel no longer answers. Any failure after step 3 still runs step 5.

The runner kills the job MARGIN seconds before the deadline. The VM powers itself off two minutes after the deadline
(a systemd timer); with recovery policy FAIL a guest power-off stops the VM instead of restarting it. The VM cannot
delete itself: it holds no credential. The guard on this machine deletes it at the deadline.

Exit codes: 0 job exited 0, results fetched, delete verified; 1 any other end with the delete verified; 2 refused
before creating anything; 3 delete NOT verified (the guard stays armed: check the account now); 4 Nebius created
nothing.
"""
import argparse
import base64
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
import pod_shared as ps
import vast_pod as vp
import vast_runner
from batch_pod import Refused, describe, mask, say

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BATCH_RUNNER = HERE / 'batch_runner.py'
VAST_RUNNER = HERE / 'vast_runner.py'  # runs unchanged: with no CONTAINER_ID it only skips the self-destroy
MIN_BALANCE = bp.MIN_BALANCE  # the floor, from lab_create.py; never lower it

API_BASE = 'https://api.nebius.cloud'
AUTH_URL = 'https://auth.eu.nebius.com/oauth2/token/exchange'
LOGS_BASE = 'https://read.logging.api.nebius.cloud'
HOSTS = ('api.nebius.cloud', 'auth.eu.nebius.com', 'read.logging.api.nebius.cloud')  # the only hosts a token may reach
USER_AGENT = 'msokc-nebius-pod/1'  # Cloudflare in front of the API answers Python's own agent with 403 (code 1010)
PROVIDER = 'nebius'
LABEL_PREFIX = 'msokc-nebius-'
RECORDS = vp.RECORDS  # DIR/batch_vast/ holds the records, as for Vast: files_from_log refuses that folder name

PROJECT_FORM = re.compile(r'project-[a-z0-9][a-z0-9-]{3,62}\Z')
INSTANCE_ID = re.compile(r'computeinstance-[a-z0-9]{3,64}\Z')
RESOURCE_ID = re.compile(r'[a-z]{3,30}-[a-z0-9]{3,64}\Z')
SUBNET_ID = re.compile(r'vpcsubnet-[a-z0-9]{3,64}\Z')
TOKEN_FORM = re.compile(r'[A-Za-z0-9._~+/=-]{20,4096}\Z')
HF_FORM = re.compile(r'[A-Za-z0-9_-]{20,200}\Z')
REGIONS = ('eu-north1', 'eu-west1', 'us-central1')  # where gpu-h200-sxm is public (docs, types page)

# platform ids, presets and list prices: https://docs.nebius.com/compute/virtual-machines/types and
# https://docs.nebius.com/compute/resources/pricing (read Nov 13); the preemptible price is read live
PRESETS = {1: '1gpu-16vcpu-200gb', 8: '8gpu-128vcpu-1600gb'}
GPUS = {'h200': dict(platform='gpu-h200-sxm', on_demand=5.40, regions=REGIONS),
        'h100': dict(platform='gpu-h100-sxm', on_demand=4.50, regions=('eu-north1',))}
IMAGE_FAMILY = 'ubuntu24.04-cuda13.0'  # driver 580.x, CUDA 13.0, Docker and the NVIDIA container toolkit
BOOT_TYPE, WORK_TYPE = 'NETWORK_SSD', 'NETWORK_SSD_NON_REPLICATED'
DISK_PRICE = {BOOT_TYPE: 0.071, WORK_TYPE: 0.053}  # $ per GiB per 730 hours
WORK_UNIT_GIB = 93  # a non-replicated disk is a multiple of 93 GiB and gains 110 MiB/s read, 82 MiB/s write per unit
HOURS_PER_MONTH = 730
DEFAULT_WORK_GIB = {1: 186, 8: 1488}  # 16 units: about 1.76 GiB/s read and 1.28 GiB/s write
DEFAULT_BOOT_GIB = 100

MIN_MINUTES, MAX_MINUTES = vp.MIN_MINUTES, vp.MAX_MINUTES
USERDATA_LIMIT = 32_768  # characters; Nebius answers 'spec.cloud_init_user_data: must be at most 32768 characters'
# (the proto says the same: nebius/compute/v1/instance.proto, cloud_init_user_data max_len 32768)
GRACE_S = 120  # the VM's own power-off comes this long after the deadline
GUARD_MAX_SECONDS = vp.GUARD_MAX_SECONDS
ATTACH_GRACE = vp.ATTACH_GRACE
POLL_SECONDS = 15
API_EVERY = 30
LOG_EVERY = 30  # serial logs reach Loki with some delay; Nebius states none
START_LIMIT = 30 * 60
LOST_LIMIT = 5 * 60
GONE_LIMIT = 300
GONE_EVERY = 10
RECHECK_SECONDS = 10
# A new VM goes STOPPED, STARTING, RUNNING (https://docs.nebius.com/compute/virtual-machines/lifecycle, "VM is being
# created"); the proto's states are CREATING, UPDATING, STARTING, RUNNING, STOPPING, STOPPED, DELETING, ERROR. Before the
# first RUNNING, every state but ERROR and DELETING is start-up, for at most START_STATE_LIMIT seconds: Nebius states no
# start time, a GPU VM needs minutes to boot, and half the runner's own 30 minutes keeps a stuck create cheap (compute
# bills only from RUNNING; the disks bill little). After the first RUNNING, STOPPING or STOPPED means it left.
START_STATE_LIMIT = 15 * 60
FATAL_STATES = ('DELETING', 'ERROR')
LEFT_STATES = ('STOPPING', 'STOPPED', 'DELETING', 'ERROR')
PRICE_EVERY = 300  # seconds between looks at the spot price while a preemptible VM runs without a pricing policy
POLICY_ID = re.compile(r'pricingpolicy-[a-z0-9]{3,64}\Z')  # the proto's id type for spot_pricing_policy.id is "pricingpolicy"
POLICY_READY_LIMIT = 120


VMStopped = ps.VMStopped

class NebiusError(RuntimeError):
    """An HTTP error from Nebius. The text names the call (method, host, path: never the query) and says so when the
    reply body was empty, so that no failure hides which call it was."""

    def __init__(self, code, text, grpc=None, where=''):
        super().__init__('Nebius HTTP %s%s: %s' % (code, ' on ' + where if where else '', text or '(empty reply body)'))
        self.code, self.grpc, self.where = code, grpc, where

    @property
    def missing(self):
        return self.code == 404 or self.grpc == 5


# credentials

def add_secret(value):
    if value and value not in bp.SECRETS:
        bp.SECRETS.append(value)


def parse_credentials(text):
    """The service account's key from the credentials file's text; Refused if it is not that."""
    try:
        sub = json.loads(text)['subject-credentials']
        cred = dict(alg=sub['alg'], pem=sub['private-key'], kid=sub['kid'], iss=sub['iss'], sub=sub['sub'])
    except (ValueError, KeyError, TypeError):
        raise Refused('NEBIUS_CREDENTIALS is not a credentials file from `nebius iam auth-public-key generate`') \
            from None
    ok = (cred['alg'] == 'RS256' and isinstance(cred['pem'], str) and 'PRIVATE KEY' in cred['pem']
          and re.fullmatch(r'publickey-[a-z0-9]{3,64}', str(cred['kid']))
          and re.fullmatch(r'serviceaccount-[a-z0-9]{3,64}', str(cred['iss'])) and cred['iss'] == cred['sub'])
    if not ok:
        raise Refused('NEBIUS_CREDENTIALS holds an unexpected key id, service account id or algorithm')
    for part in cred['pem'].splitlines():
        if part.strip() and not part.startswith('-----'):
            add_secret(part.strip())
    add_secret(cred['pem'])
    return cred


def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode()


def rs256(pem, data, run=subprocess.run):
    """RSA-SHA256 signature of DATA. The key goes to openssl through a pipe, never a file or a command line."""
    read_end, write_end = os.pipe()
    try:
        os.write(write_end, pem.encode())
        os.close(write_end)
        write_end = None
        result = run(['openssl', 'dgst', '-sha256', '-sign', '/dev/fd/%d' % read_end], input=data,
                     capture_output=True, pass_fds=(read_end,), timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError('openssl is missing or failed; cannot sign the token request') from None
    finally:
        os.close(read_end)
        if write_end is not None:
            os.close(write_end)
    if result.returncode or not result.stdout:
        raise RuntimeError('openssl could not sign with the service account key (is it a PEM RSA key?)')
    return result.stdout


def make_jwt(cred, now=None, sign=rs256):
    """The 5-minute RS256 JWT the docs describe: kid = key id, iss = sub = service account id."""
    now = int(time.time() if now is None else now)
    head = b64url(json.dumps({'alg': 'RS256', 'typ': 'JWT', 'kid': cred['kid']}, separators=(',', ':')).encode())
    body = b64url(json.dumps({'iss': cred['iss'], 'sub': cred['sub'], 'iat': now, 'exp': now + 300},
                             separators=(',', ':')).encode())
    signing_input = ('%s.%s' % (head, body)).encode()
    jwt = '%s.%s' % (signing_input.decode(), b64url(sign(cred['pem'], signing_input)))
    add_secret(jwt)
    return jwt


def exchange_jwt(jwt):
    """(access token, seconds it lives) for JWT, from the token-exchange endpoint."""
    form = urllib.parse.urlencode({'grant_type': 'urn:ietf:params:oauth:grant-type:token-exchange',
                                   'requested_token_type': 'urn:ietf:params:oauth:token-type:access_token',
                                   'subject_token': jwt, 'subject_token_type': 'urn:ietf:params:oauth:token-type:jwt'})
    reply = send('POST', AUTH_URL, data=form.encode(), headers={'Content-Type': 'application/x-www-form-urlencoded'})
    token, lives = reply.get('access_token'), reply.get('expires_in')
    if not isinstance(token, str) or not TOKEN_FORM.fullmatch(token):
        raise RuntimeError('The token exchange sent no access token')
    add_secret(token)
    return token, float(lives) if isinstance(lives, (int, float)) else 3600.0


_TOKEN = {'value': None, 'until': 0.0}


def credentials_text():
    """The credentials file's text: NEBIUS_CREDENTIALS, or one built from the three single-value variables."""
    text = os.environ.get('NEBIUS_CREDENTIALS', '')
    if text.strip():
        return text
    pem = os.environ.get('NEBIUS_PRIVATE_KEY', '')
    if not pem.strip():
        return ''
    if '\\n' in pem and '\n' not in pem:  # some forms keep a newline as the two characters \n
        pem = pem.replace('\\n', '\n')
    account = os.environ.get('NEBIUS_SERVICE_ACCOUNT_ID', '').strip()
    return json.dumps({'subject-credentials': {'type': 'JWT', 'alg': 'RS256', 'private-key': pem,
                                               'kid': os.environ.get('NEBIUS_PUBLIC_KEY_ID', '').strip(),
                                               'iss': account, 'sub': account}})


def access_token(now=time.time):
    """A bearer token: NEBIUS_IAM_TOKEN as given, else one made from NEBIUS_CREDENTIALS, renewed before it ends."""
    given = os.environ.get('NEBIUS_IAM_TOKEN', '').strip()
    if given:
        if not TOKEN_FORM.fullmatch(given):
            raise Refused('NEBIUS_IAM_TOKEN is malformed')
        add_secret(given)
        return given
    if _TOKEN['value'] and now() < _TOKEN['until']:
        return _TOKEN['value']
    text = credentials_text()
    if not text.strip():
        raise Refused('No Nebius credential: set env NEBIUS_CREDENTIALS (a service account key file), or '
                      'NEBIUS_SERVICE_ACCOUNT_ID with NEBIUS_PUBLIC_KEY_ID and NEBIUS_PRIVATE_KEY, or '
                      'NEBIUS_IAM_TOKEN (a 12-hour token).')
    token, lives = exchange_jwt(make_jwt(parse_credentials(text)))
    _TOKEN.update(value=token, until=now() + max(60.0, lives - 600))
    return token


def project_id(given=None):
    value = given or os.environ.get('NEBIUS_PROJECT_ID', '')
    if not PROJECT_FORM.fullmatch(value):
        raise Refused('No project: set env NEBIUS_PROJECT_ID (project-... of the region you run in) or pass --project.')
    return value


def hf_token(required=False):
    value = os.environ.get('HF_TOKEN', '').strip()
    if not value:
        if required:
            raise Refused('--require-hf-token: env HF_TOKEN is not set')
        return ''
    if not HF_FORM.fullmatch(value):
        raise Refused('HF_TOKEN is malformed (letters, digits, - and _ only)')
    add_secret(value)
    return value


# the API

TRACE = {'on': False}  # --trace: one line per call on stderr


def trace_line(where, status, started):
    if TRACE['on']:
        print('%s TRACE %s %s %.0fms' % (time.strftime('%H:%M:%SZ', time.gmtime()), where, status,
                                         (time.monotonic() - started) * 1000), file=sys.stderr, flush=True)


def send(method, url, data=None, headers=None, bearer=None, timeout=30, opener=None):
    """One HTTPS call; the parsed JSON reply ({} when empty). A bearer token goes only to HOSTS. No redirects."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname
    where = '%s %s%s' % (method, host, parts.path)  # no query: values there could hold a secret
    if bearer and host not in HOSTS:
        raise RuntimeError('Refusing to send a token to another host')
    started = time.monotonic()
    head = {'Accept': 'application/json', 'User-Agent': USER_AGENT}
    head.update(headers or {})
    if bearer:
        head['Authorization'] = 'Bearer ' + bearer
    request = urllib.request.Request(url, data=data, method=method, headers=head)
    try:
        with (opener or bp.OPENER).open(request, timeout=timeout) as response:
            text = response.read(16 << 20)
            status = getattr(response, 'status', None) or getattr(response, 'getcode', lambda: 200)() or 200
    except urllib.error.HTTPError as error:
        grpc, raw = None, b''
        try:
            raw = error.read(65536) or b''
            reply = json.loads(raw or b'{}')
            grpc = reply.get('code') if isinstance(reply.get('code'), int) else None
            text = str(reply.get('message') or reply.get('error_description') or '')
        except (ValueError, AttributeError, OSError):
            text = raw.decode('utf-8', 'replace')[:120]  # not JSON: show the start of it, masked below
        trace_line(where, error.code, started)
        raise NebiusError(error.code, mask(text.strip())[:240], grpc, where) from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        trace_line(where, 'FAIL(%s)' % type(error).__name__, started)
        raise RuntimeError('Nebius request failed (%s) on %s; credentials and reply withheld'
                           % (type(error).__name__, where)) from None
    trace_line(where, status, started)
    if not text.strip():
        return {}
    try:
        reply = json.loads(text)
    except ValueError:
        raise RuntimeError('Nebius sent a reply that is not JSON on %s' % where) from None
    return reply if isinstance(reply, dict) else {}


def api(method, path, params=None, body=None, host=API_BASE, timeout=30, public=False):
    """One call with the access token (none when PUBLIC); JSON in, JSON out."""
    url = host + path
    if params:
        url += '?' + urllib.parse.urlencode(params)
    data = None if body is None else json.dumps(body).encode()
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    tries = 3 if method == 'GET' else 1
    for attempt in range(tries):
        try:
            return send(method, url, data, headers, None if public else access_token(), timeout)
        except NebiusError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except RuntimeError:
            if attempt == tries - 1:
                raise
        time.sleep(2 * (attempt + 1))


def pages(path, key='items', params=None, limit=40):
    found, token = [], None
    for _ in range(limit):
        query = dict(params or {}, pageSize='100')
        if token:
            query['pageToken'] = token
        reply = api('GET', path, query)
        found += [i for i in reply.get(key) or [] if isinstance(i, dict)]
        token = reply.get('nextPageToken')
        if not token:
            return found
    raise RuntimeError('%s did not end after %d pages' % (path, limit))


def spot_prices():
    """{(platform, region): $ per GPU hour now}, from the public spot-price endpoint (no login)."""
    reply = api('GET', '/billing/v1alpha1/spot-price', {'pageSize': '1000'}, public=True)
    found = {}
    for item in reply.get('items') or []:
        try:
            platform = item['computeInstance']['platform']
            found[(platform, item['region'])] = float(item['price']['value'])
        except (KeyError, TypeError, ValueError):
            continue
    if not found:
        raise RuntimeError('Nebius listed no spot prices')
    return found


def platforms(project):
    """{platform id: (allowed for preemptible, {preset: gpu count}, GPU quota type)} in this project."""
    found = {}
    for item in pages('/compute/v1/platforms', params={'parentId': project}):
        spec = item.get('spec') or {}
        presets = {p.get('name'): int((p.get('resources') or {}).get('gpuCount') or 0)
                   for p in spec.get('presets') or [] if isinstance(p, dict)}
        found[(item.get('metadata') or {}).get('name')] = (bool((item.get('status') or {}).get('allowedForPreemptibles')),
                                                           presets, str(spec.get('gpuCountQuotaType') or ''))
    return found


PROJECT_INFO = {}  # project id -> (tenant id, region)


def project_info(project):
    """(tenant id, region) of PROJECT, or ('', '') if it cannot be read."""
    if project not in PROJECT_INFO:
        try:
            meta = api('GET', '/iam/v2/projects/%s' % project).get('metadata') or {}
        except RuntimeError:
            return '', ''
        PROJECT_INFO[project] = (str(meta.get('parentId') or ''), str(meta.get('region') or ''))
    return PROJECT_INFO[project]


def tenant_of(project):
    """The tenant id of PROJECT (its parent), or '' if it cannot be read. The quota LIMITS sit at the tenant: the
    project's own list shows usage but no limit (read Nov 14)."""
    return project_info(project)[0]


def projects_by_region(tenant):
    """{region: project id} for the tenant's projects (`GET /iam/v2/projects?parentId=<tenant>`); the default project of
    a region (named default-project-<region>) wins when a region has several."""
    found = {}
    for item in pages('/iam/v2/projects', params={'parentId': tenant}):
        meta = item.get('metadata') or {}
        region, ident = meta.get('region') or (item.get('spec') or {}).get('region'), meta.get('id')
        if region and ident and (region not in found or meta.get('name') == 'default-project-%s' % region):
            found[region] = ident
    return found


def project_for_region(project, region):
    """PROJECT if it is in REGION (or its region is unknown); else the tenant's project of REGION. Refused if none."""
    tenant, here = project_info(project)
    if not tenant or not here or here == region:
        return project
    other = projects_by_region(tenant).get(region)
    if not other:
        raise Refused('The project %s is in %s and the tenant has no project in %s' % (project, here, region))
    say('the project %s is in %s; using %s, the tenant\'s project of %s (for --region %s)' % (project, here, other, region, region))
    return other


AVAILABILITY = ('on_demand', 'preemptible')


def capacity_advice(tenant, platform, preset):
    """{region: {'on_demand': row, 'preemptible': row}} from the capacity advisor (`GET /capacity/v1/resource-advice`,
    read-only): a row is dict(available, limit, level, data, fabric) in VMs. A field the API leaves out is zero. Several
    fabrics in one region: the one with the most available."""
    found = {}
    for item in pages('/capacity/v1/resource-advice', params={'parentId': tenant}):
        spec = item.get('spec') or {}
        instance = spec.get('computeInstance') or {}
        if instance.get('platform') != platform or (instance.get('preset') or {}).get('name') != preset:
            continue
        status = item.get('status') or {}
        row = found.setdefault(spec.get('region'), {})
        for kind, key in (('on_demand', 'onDemand'), ('preemptible', 'preemptible')):
            data = status.get(key) or {}
            new = dict(available=int(data.get('available') or 0), limit=int(data.get('limit') or 0),
                       level=str(data.get('availabilityLevel') or '').replace('AVAILABILITY_LEVEL_', '') or '?',
                       data=str(data.get('dataState') or '').replace('DATA_STATE_', '') or '?',
                       fabric=spec.get('fabric'))
            if kind not in row or new['available'] > row[kind]['available']:
                row[kind] = new
    return found


def capacity_line(region, row):
    def one(kind, label):
        r = row.get(kind)
        return '%s: none shown' % label if r is None else '%s %d of %d VMs (%s, %s)' % (
            label, r['available'], r['limit'], r['level'], r['data'].lower())
    return 'capacity advisor %s: %s; %s' % (region, one('on_demand', 'on demand'), one('preemptible', 'preemptible'))


def quotas(project):
    """Quota allowances for PROJECT's region: the tenant's (limits) followed by the project's (usage)."""
    tenant = tenant_of(project)
    items = pages('/quotas/v1/quota-allowances', params={'parentId': tenant}) if tenant else []
    return items + pages('/quotas/v1/quota-allowances', params={'parentId': project})


def quota_state(items, name, region):
    """(limit, usage) for the quota NAME in REGION, or None when no item shows a limit. Fields the API leaves out are
    zero in protobuf JSON, but a limit that is absent in every item means: not shown, so not checked."""
    limit, usage = None, 0.0
    for item in items:
        meta, spec, status = item.get('metadata') or {}, item.get('spec') or {}, item.get('status') or {}
        if meta.get('name') != name or spec.get('region') not in (None, '', region):
            continue
        try:
            if spec.get('limit') not in (None, ''):
                limit = float(spec['limit'])
            usage = max(usage, float(status.get('usage') or 0))
        except (TypeError, ValueError):
            continue
    return None if limit is None else (limit, usage)


def quota_names(items, region, word='gpu'):
    return sorted({str((i.get('metadata') or {}).get('name')) for i in items
                   if word in str((i.get('metadata') or {}).get('name')).lower()
                   and (i.get('spec') or {}).get('region') in (None, '', region)})[:12]


GIB = 1 << 30


def quota_report(items, region, gpu_quota_type, count, preemptible, work_gib, boot_gib):
    """(notes, problems) for this job. Names are the real ones (read from the API on Nov 14): the platform's own
    `gpuCountQuotaType` for GPUs (compute.instance.gpu.h200), compute.instance.count or .preemptible.count for the VM,
    compute.disk.count, compute.disk.size.network-ssd-non-replicated and compute.disk.size.network-ssd for the disks.
    The GPU quota is named "for regular VMs without reservations"; whether preemptible GPUs count: not stated, so for a
    preemptible VM it is shown, not enforced."""
    wants = [(gpu_quota_type, count, 'GPUs', not preemptible),
             ('compute.instance.preemptible.count' if preemptible else 'compute.instance.count', 1, 'VMs', True),
             ('compute.disk.count', 2, 'disks', True),
             ('compute.disk.size.network-ssd-non-replicated', work_gib * GIB, 'bytes', True),
             ('compute.disk.size.network-ssd', boot_gib * GIB, 'bytes', True)]
    notes, problems = [], []
    for name, need, unit, enforce in wants:
        if not name:
            continue
        state = quota_state(items, name, region)
        scale = GIB if unit == 'bytes' else 1
        label = 'GiB' if unit == 'bytes' else unit
        if state is None:
            notes.append('quota %s (%s): no limit shown, not checked' % (name, region))
            continue
        limit, usage = state
        notes.append('quota %s (%s): %g of %g %s used, job needs %g%s' % (
            name, region, usage / scale, limit / scale, label, need / scale, '' if enforce else ' (not enforced)'))
        if enforce and limit - usage < need:
            problems.append('quota %s has %g %s free, the job needs %g' % (name, (limit - usage) / scale, label, need / scale))
    if notes and any(n.startswith('quota %s ' % gpu_quota_type) and n.endswith('not checked') for n in notes):
        notes.append('quota names that mention a GPU: %s' % (', '.join(quota_names(items, region)) or 'none'))
    return notes, problems


def pick_subnet(project, given=None):
    if given:
        if not SUBNET_ID.fullmatch(given):
            raise Refused('--subnet-id is vpcsubnet-...')
        return given
    subnets = pages('/vpc/v1/subnets', params={'parentId': project})
    chosen = [s for s in subnets if (s.get('status') or {}).get('default')] or (subnets if len(subnets) == 1 else [])
    if not chosen:
        raise Refused('The project has %d subnets and none is the default: pass --subnet-id' % len(subnets))
    return (chosen[0].get('metadata') or {})['id']


# instances

def instance(project, instance_id):
    """The VM's record, or None once Nebius no longer knows it."""
    try:
        reply = api('GET', '/compute/v1/instances/%s' % instance_id)
    except NebiusError as error:
        if error.missing:
            return None
        raise
    return reply if reply.get('metadata') else None


def all_instances(project):
    return pages('/compute/v1/instances', params={'parentId': project})


def find_instances(project, label):
    return sorted((i.get('metadata') or {}).get('id') for i in all_instances(project)
                  if (i.get('metadata') or {}).get('name') == label and (i.get('metadata') or {}).get('id'))


def public_ip(record):
    try:
        return record['status']['networkInterfaces'][0]['publicIpAddress']['address'].split('/')[0]
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


API_ERRORS = {}
BORN = {}  # instance id -> monotonic time of the create call
RAN = set()  # instance ids seen RUNNING
SEEN = set()  # instance ids the API has shown at least once
RAN_AT = {}  # instance id -> wall time of the first RUNNING we saw
CREATE_OPS = {}  # instance id -> id of its create operation


def mark_created(instance_id, op_id=''):
    BORN[instance_id] = time.monotonic()
    RAN.discard(instance_id)
    SEEN.discard(instance_id)
    RAN_AT.pop(instance_id, None)
    if op_id:
        CREATE_OPS[instance_id] = op_id


def check_alive(project, instance_id):
    """The VM's record. A new VM may read STOPPED, CREATING or STARTING for up to START_STATE_LIMIT seconds: that is
    start-up, not failure; a 404 for a VM never seen yet is "not there yet" for the same bound. It raises on ERROR or DELETING at once; on STOPPING or STOPPED only after the VM was seen
    RUNNING; when the start bound passes first; when the create operation ended with an error; and after five
    failed reads in a row."""
    try:
        record = instance(project, instance_id)
    except RuntimeError as error:
        API_ERRORS[instance_id] = API_ERRORS.get(instance_id, 0) + 1
        if API_ERRORS[instance_id] >= 5:
            raise RuntimeError('The Nebius API failed five times in a row: %s' % describe(error)) from None
        return None
    API_ERRORS[instance_id] = 0
    if record is None:
        born = BORN.setdefault(instance_id, time.monotonic())
        if instance_id not in SEEN and time.monotonic() - born <= START_STATE_LIMIT:
            return None  # a new VM may not show for a moment after its create call: not there yet, not gone
        raise RuntimeError('Nebius no longer knows instance %s' % instance_id)
    SEEN.add(instance_id)
    state = (record.get('status') or {}).get('state')
    if state == 'RUNNING':
        RAN.add(instance_id)
        RAN_AT.setdefault(instance_id, time.time())
        return record
    if state in FATAL_STATES:
        if instance_id in RAN:
            raise VMStopped('The VM left RUNNING: %s' % state)
        raise RuntimeError('The VM went to %s before it ran' % state)
    if instance_id in RAN:
        if state in LEFT_STATES:
            raise VMStopped('The VM left RUNNING: %s' % state)
        return record
    born = BORN.setdefault(instance_id, time.monotonic())
    failed = operation_failed(CREATE_OPS[instance_id]) if instance_id in CREATE_OPS else None
    if failed:
        raise RuntimeError('Nebius could not start the VM: %s' % failed)
    if time.monotonic() - born > START_STATE_LIMIT:
        raise RuntimeError('The VM did not reach RUNNING within %d s (state %s)' % (START_STATE_LIMIT, state))
    return record


def first_record(project, instance_id, pause=5):
    """The new VM's record. A new VM may not show for a moment (an empty 404): wait for it, within START_STATE_LIMIT."""
    until = time.monotonic() + START_STATE_LIMIT
    while True:
        try:
            record = instance(project, instance_id)
        except RuntimeError:
            record = None
        if record is not None:
            return check_alive(project, instance_id) or record
        if time.monotonic() >= until:
            raise RuntimeError('Nebius does not show the VM it created (within %d s)' % START_STATE_LIMIT)
        time.sleep(pause)


# gRPC status codes (google/rpc/code.proto); an operation's status.code is one of these
GRPC_CODES = {1: 'CANCELLED', 2: 'UNKNOWN', 3: 'INVALID_ARGUMENT', 4: 'DEADLINE_EXCEEDED', 5: 'NOT_FOUND',
              6: 'ALREADY_EXISTS', 7: 'PERMISSION_DENIED', 8: 'RESOURCE_EXHAUSTED', 9: 'FAILED_PRECONDITION',
              10: 'ABORTED', 11: 'OUT_OF_RANGE', 12: 'UNIMPLEMENTED', 13: 'INTERNAL', 14: 'UNAVAILABLE',
              15: 'DATA_LOSS', 16: 'UNAUTHENTICATED'}
# ids of ours other than the instance and operation ids: masked in what we print and save
ID_MASK = re.compile(r'\b(project|tenant|serviceaccount|publickey|vpcsubnet|vpcnetwork|vpcallocation|computedisk|computeimage|'
                     r'computefilesystem|computegpucluster|pricingpolicy)-[a-z0-9]{4,}')
FAILED_OPS = {}  # operation id -> the failed operation, masked, without its request
SERVICE_ERROR_KEYS = ('@type', 'service', 'code', 'retryType')


def mask_ids(text):
    return ID_MASK.sub(lambda m: m.group(1) + '-<id>', mask(text))


def explain_status(status, op_id=''):
    """(text, kind) for a failed operation's google.rpc.Status: the code and its name, the message, each detail (type,
    service, code, and the quota or resource violations a ServiceError carries), and the operation id. KIND is
    'capacity' (NotEnoughResources), 'quota' (QuotaFailure) or None. Proto: nebius/common/v1/error.proto."""
    code = status.get('code')
    parts = ['code %s (%s)' % (code, GRPC_CODES.get(code, 'unknown code'))]
    kind = None
    if status.get('message'):
        parts.append('message: %s' % status['message'])
    shown = []
    for detail in status.get('details') or []:
        if not isinstance(detail, dict):
            continue
        name = str(detail.get('@type', '')).rsplit('/', 1)[-1].rsplit('.', 1)[-1] or 'detail'
        head = [name]
        for key in ('service', 'code', 'retryType'):
            if detail.get(key):
                head.append('%s=%s' % (key, detail[key]))
        for key, value in detail.items():
            if key in SERVICE_ERROR_KEYS:
                continue
            if key == 'notEnoughResources':
                kind = kind or 'capacity'
            elif key == 'quotaFailure':
                kind = kind or 'quota'
            head.append('%s=%s' % (key, json.dumps(value, sort_keys=True, separators=(',', ':'))[:500]))
        shown.append(' '.join(head))
    if shown:
        parts.append('details: ' + ' | '.join(shown))
    if op_id:
        parts.append('operation %s' % op_id)
    hint = {'capacity': 'NotEnoughResources: Nebius has no capacity for this preset in this region now '
                        '(`price` shows the capacity advisor)',
            'quota': 'QuotaFailure: a quota stops the create (see the quota named above)',
            None: 'the operation names no quota and no resource'}[kind]
    if code == 8:
        parts.append('RESOURCE_EXHAUSTED on a start means a quota or too little capacity; %s' % hint)
    return mask_ids('; '.join(parts))[:1500], kind


def operation_failed(op_id):
    """The full explanation of a finished create operation that failed, else None. The failed operation (masked, without
    its request, which holds the user-data) is kept in FAILED_OPS for the run's records."""
    try:
        op = api('GET', '/compute/v1/instances/operations/%s' % op_id)
    except RuntimeError:
        return None
    status = op.get('status') or {}
    if op.get('finishedAt') and status.get('code'):
        text, _ = explain_status(status, op.get('id') or op_id)
        slim = {k: v for k, v in op.items() if k not in ('request', 'requestHeaders')}
        FAILED_OPS[op_id] = json.loads(mask_ids(json.dumps(slim)))
        return text
    return None


# the serial console, through Nebius Logging

LOG_LIMIT_MAX = 1000  # Nebius Logging: "limit: value 5000 greater than 1000" (HTTP 400, seen Nov 14)
LOG_404 = {'n': 0}


def serial_text(project, since, query, limit=LOG_LIMIT_MAX, backward=False, now=time.time):
    """Serial-console lines (all VMs of the project) matching QUERY since SINCE, oldest first, as one text. A 404 from
    the Logging host means the stream is not there yet: no lines (counted in LOG_404 so callers can say so)."""
    limit = min(limit, LOG_LIMIT_MAX)
    params = {'query': '{__bucket__="sp_serial"} %s' % query, 'start': str(int((since - 60) * 1e9)),
              'end': str(int((now() + 120) * 1e9)), 'limit': str(limit),
              'direction': 'backward' if backward else 'forward'}
    try:
        reply = api('GET', '/projects/%s/loki/api/v1/query_range' % project, params, host=LOGS_BASE, timeout=60)
    except NebiusError as error:
        if error.code != 404:
            raise
        LOG_404['n'] += 1
        return ''
    rows = []
    for stream in (reply.get('data') or {}).get('result') or []:
        for pair in stream.get('values') or []:
            try:
                rows.append((int(pair[0]), str(pair[1])))
            except (IndexError, ValueError, TypeError):
                continue
    rows.sort()
    return ''.join(line.rstrip('\r\n') + '\n' for _, line in rows)


def tunnel_lines(project, since):
    return serial_text(project, since, '|~ "MSOKC-(TUNNEL|HB)"', limit=200, backward=True)


def file_lines(project, since):
    return serial_text(project, since, '|= "MSOKC-FILE"')


# prices and money

def disk_hourly(work_gib, boot_gib):
    return (work_gib * DISK_PRICE[WORK_TYPE] + boot_gib * DISK_PRICE[BOOT_TYPE]) / HOURS_PER_MONTH


def price_plan(gpu, count, preemptible, spots, region, work_gib, boot_gib, max_price=None):
    """The hourly price now and the worst case, and the per-GPU cap a pricing policy sets (preemptible)."""
    info = GPUS[gpu]
    disks = disk_hourly(work_gib, boot_gib)
    if not preemptible:
        per_gpu = cap = info['on_demand']
    else:
        spot = spots.get((info['platform'], region))
        if spot is None:
            raise Refused('Nebius lists no spot price for %s in %s' % (info['platform'], region))
        per_gpu = spot
        cap = info['on_demand']  # never pay above the list price
        if max_price is not None:
            cap = min(cap, math.floor((max_price - disks) / count * 1000) / 1000)
            if cap <= 0:
                raise Refused('--max-price $%.2f/h does not even pay for the disks' % max_price)
        if spot > cap:
            raise Refused('The spot price is $%.3f per GPU hour now, above the cap $%.3f; try later or raise '
                          '--max-price' % (spot, cap))
    return dict(per_gpu=per_gpu, cap_per_gpu=cap, disks_hourly=disks, hourly=per_gpu * count + disks,
                worst_hourly=cap * count + disks)


# the instance's start-up text

BOOT_SH = r'''#!/bin/bash
# msokc boot script. cloud-init starts it once, as root. It prints progress and the runner's tagged lines to the
# serial console, which Nebius Logging keeps.
set -u
. /opt/msokc/settings
SERIAL=/dev/ttyS0; [ -w "$SERIAL" ] || SERIAL=/dev/console
say() { echo "MSOKC-BOOT $(date -u +%H:%M:%S) $*" | tee "$SERIAL" >/dev/null 2>&1 || true; }
say "start"
# the VM turns itself off at the deadline (recovery policy FAIL makes that a stop, not a restart)
now=$(date +%s); left=$(( DEADLINE - now )); cap=$(( MINUTES * 60 ))
[ "$left" -gt "$cap" ] && left=$cap
[ "$left" -lt 60 ] && left=60
left=$(( left + GRACE ))
systemd-run --unit=msokc-deadline --on-active="${left}s" /bin/bash -c 'docker kill msokc >/dev/null 2>&1; /sbin/shutdown -P now' \
  >/dev/null 2>&1 || { nohup setsid bash -c "sleep $left; /sbin/shutdown -P now" >/dev/null 2>&1 & }
say "power-off timer set for ${left}s"
# the fast workspace disk
DEV=/dev/disk/by-id/virtio-workspace
for i in $(seq 1 90); do [ -e "$DEV" ] && break; sleep 2; done
mkdir -p /workspace
if [ -e "$DEV" ]; then
  mkfs.ext4 -q -F -m 0 -E lazy_itable_init=1,lazy_journal_init=1,nodiscard "$DEV" && mount -o noatime "$DEV" /workspace \
    && say "workspace mounted: $(df -h /workspace | tail -1 | tr -s ' ')" || say "ERROR: workspace disk did not mount"
else
  say "ERROR: no workspace disk at $DEV"
fi
mkdir -p /workspace/job /workspace/docker
# Docker keeps its images and layers on the workspace disk
command -v docker >/dev/null 2>&1 || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io; }
systemctl stop docker docker.socket >/dev/null 2>&1
python3 - <<'PY'
import json, os
path = '/etc/docker/daemon.json'
try:
    data = json.load(open(path))
except Exception:
    data = {}
data['data-root'] = '/workspace/docker'
os.makedirs('/etc/docker', exist_ok=True)
json.dump(data, open(path, 'w'), indent=2)
PY
systemctl start docker
docker info 2>/dev/null | grep -qi nvidia || { nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1; systemctl restart docker; }
say "docker ready; GPUs: $(nvidia-smi -L 2>/dev/null | wc -l); /dev/shm: $(df -h /dev/shm | tail -1 | tr -s ' ' | cut -d' ' -f2)"
tar -xJf /opt/msokc/runners.tar.xz -C /workspace/job || say "ERROR: runners did not unpack"
if [ "${PROBE:-0}" = 1 ]; then
  exec bash /opt/msokc/probe.sh
fi
for i in 1 2 3; do docker pull "$IMAGE" && break; say "pull failed, try $i"; sleep 10; done
say "image pulled"
docker run -d --name msokc --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --env-file /opt/msokc/env -v /workspace:/workspace -w /workspace/job --entrypoint bash "$IMAGE" \
  -c 'export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH && exec python3 vast_runner.py' || say "ERROR: docker run failed"
say "runner started"
# every line the runner starts with MSOKC- goes to the serial console, where our side reads it
docker logs -f msokc 2>&1 | grep --line-buffered '^MSOKC-' | tee "$SERIAL" >/dev/null
'''

# the probe: prints tagged facts to the serial console, so a cheap VM proves the whole path before a big run
PROBE_SH = r'''#!/bin/bash
. /opt/msokc/settings
set -a; . /opt/msokc/env; set +a
SERIAL=/dev/ttyS0; [ -w "$SERIAL" ] || SERIAL=/dev/console
dd if=/dev/zero of=/workspace/probe.bin bs=1M count=2048 oflag=direct 2> /tmp/dd.txt
WRITE=$(tail -1 /tmp/dd.txt | sed 's/.*, //')
rm -f /workspace/probe.bin
# outbound reach (the runner needs GitHub for cloudflared; the job needs Docker Hub and Hugging Face) and speed
net() { curl -s -o /dev/null -m 15 -w '%{http_code}' "$1" 2>/dev/null; }
NET="github:$(net https://github.com),hub:$(net https://registry-1.docker.io/v2/),hf:$(net https://huggingface.co),trycloudflare:$(net https://trycloudflare.com)"
SPEED=$(curl -sL -o /dev/null -m 90 -w '%{speed_download}' "@CLOUDFLARED_URL@" 2>/dev/null)
for i in $(seq 1 30); do
  FACTS="gpus=$(nvidia-smi -L 2>/dev/null | wc -l) docker=$(docker --version 2>/dev/null | cut -d' ' -f3 | tr -d ,) write=${WRITE// /_} net=$NET download_Bps=${SPEED%.*} user_data_bytes=$(wc -c < /var/lib/cloud/instance/user-data.txt 2>/dev/null)"
  echo "MSOKC-PROBE $i $FACTS $(echo -n "$i $FACTS" | openssl dgst -sha256 -hmac "$PROBE_KEY" | sed 's/.* //' | cut -c1-32)" | tee "$SERIAL" >/dev/null
  sleep 10
done
'''

SECRET_KEYS = ps.SECRET_KEYS


def runners_tar():
    """tar.xz of the two runner files, the same bytes on every build."""
    return ps.runners_tar((BATCH_RUNNER, VAST_RUNNER))


def instance_env(bundle, digest, command, secret, deadline, minutes, margin, count, upload_bytes=0, hf=''):
    """The runner's environment as [(key, value)]: batch_pod's variables, less its runner payload, plus ours."""
    env = [(k, v) for k, v in bp.pod_env(bundle, digest, command, secret, deadline, minutes, margin, (), upload_bytes)
           if k != 'MSOKC_RUNNER']
    env += [('MSOKC_BIND', '127.0.0.1'), ('MSOKC_TOPO', '1' if count > 1 else '0')]
    if hf:
        env.append(('HF_TOKEN', hf))
    return env


def files_for(env, image, deadline, minutes, probe=False, pad=0):
    """The VM's files for cloud-init: [dict(path, perms, content, b64)]."""
    settings = 'IMAGE=%s\nDEADLINE=%d\nMINUTES=%g\nGRACE=%d\nPROBE=%d\n' % (image, deadline, minutes, GRACE_S,
                                                                          1 if probe else 0)
    files = [dict(path='/opt/msokc/boot.sh', perms='0700', content=BOOT_SH),
             dict(path='/opt/msokc/settings', perms='0600', content=settings),
             dict(path='/opt/msokc/env', perms='0600', content=''.join('%s=%s\n' % (k, v) for k, v in env)),
             dict(path='/opt/msokc/runners.tar.xz', perms='0600', content=base64.b64encode(runners_tar()).decode(),
                  b64=True)]
    if probe:
        files.append(dict(path='/opt/msokc/probe.sh', perms='0700',
                          content=PROBE_SH.replace('@CLOUDFLARED_URL@', vast_runner.CLOUDFLARED_URL)))
    text = render(files)
    if pad > len(text):
        files.append(dict(path='/opt/msokc/pad', perms='0600', content='x' * (pad - len(text) - 200)))
    return files


render = ps.render


def userdata_size(text):
    """Characters of TEXT: the unit of Nebius's limit (USERDATA_LIMIT)."""
    return len(text)


def check_userdata_size(text):
    if userdata_size(text) > USERDATA_LIMIT:
        raise Refused('The user-data would be %d characters; Nebius accepts at most %d. Bundle less with --path, or '
                      'send big files with --upload.' % (userdata_size(text), USERDATA_LIMIT))


def create_body(project, label, platform, preset, subnet, work_gib, boot_gib, user_data, preemptible=False,
                policy_id=None, minutes=None):
    spec = dict(
        resources=dict(platform=platform, preset=preset),
        bootDisk=dict(attachMode='READ_WRITE', managedDisk=dict(
            name=label + '-boot', spec=dict(type=BOOT_TYPE, sizeGibibytes=str(boot_gib),
                                            sourceImageFamily=dict(imageFamily=IMAGE_FAMILY)))),
        secondaryDisks=[dict(attachMode='READ_WRITE', deviceId='workspace', managedDisk=dict(
            name=label + '-work', spec=dict(type=WORK_TYPE, sizeGibibytes=str(work_gib))))],
        networkInterfaces=[dict(name='eth0', subnetId=subnet, ipAddress={}, publicIpAddress={})],
        recoveryPolicy='FAIL',  # a guest power-off then stops the VM; the default RECOVER would restart and bill it
        cloudInitUserData=user_data)  # no serviceAccountId: the VM holds no Nebius credential
    if preemptible:
        # Nebius: a preemptible VM is `preemptible: {onPreemption: STOP}` with recoveryPolicy FAIL, and a pricing model:
        # `followsSpotPrice: {}` (pay the live spot price, no other object) or `spotPricingPolicy: {id: pricingpolicy-...}`
        # (a separate resource that caps the price). Proto: nebius/compute/v1/instance.proto, `oneof pricing_model`.
        spec['preemptible'] = dict(onPreemption='STOP')
        if policy_id:
            spec['spotPricingPolicy'] = dict(id=policy_id)
        else:
            spec['followsSpotPrice'] = {}
    else:
        spec['onDemand'] = {}
    return dict(metadata=dict(parentId=project, name=label, labels=dict(msokc='1')), spec=spec)


def policy_body(project, label, platform, cap):
    return dict(metadata=dict(parentId=project, name=label + '-cap'),
                spec=dict(computeInstanceSpec=dict(v1=dict(platform=platform)),
                          pricing=dict(maxPriceV1=dict(maxPrice='%.3f' % cap))))


def policy_name(label):
    return label + '-cap'


def policy_status(policy):
    status = policy.get('status') or {}
    return status.get('state'), status.get('schedulingState'), str(status.get('runningVmCount') or 0)


def list_policies(project):
    return pages('/billing/v1/pricing-policies', params={'parentId': project})


def policies_named(project, name):
    return sorted((p.get('metadata') or {}).get('id') for p in list_policies(project)
                  if (p.get('metadata') or {}).get('name') == name and (p.get('metadata') or {}).get('id'))


def make_policy(project, label, platform, cap):
    """Make a pricing policy that caps the per-GPU price and wait until it can back a VM. Returns its id. On any
    failure it deletes what it made (found by name, in case the reply gave no id) and raises."""
    made = None
    try:
        op = api('POST', '/billing/v1/pricing-policies', body=policy_body(project, label, platform, cap), timeout=60)
        made = op.get('resourceId') if isinstance(op, dict) else None
        if not isinstance(made, str) or not POLICY_ID.fullmatch(made):
            found = None
            try:
                found = api('GET', '/billing/v1/pricing-policies/get-by-name',
                            {'parentId': project, 'name': policy_name(label)})
            except NebiusError as error:
                if not error.missing:
                    raise
            made = ((found or {}).get('metadata') or {}).get('id')
            if not isinstance(made, str) or not POLICY_ID.fullmatch(made):
                raise RuntimeError('The pricing policy reply gave no usable id')
        until = time.monotonic() + POLICY_READY_LIMIT
        while True:
            state, scheduling, _ = policy_status(api('GET', '/billing/v1/pricing-policies/%s' % made))
            if state == 'STATE_ACTIVE' and scheduling == 'SCHEDULING_STATE_ALLOWED':
                return made
            if scheduling == 'SCHEDULING_STATE_BLOCKED':
                raise RuntimeError('The pricing policy is blocked: its cap is below the spot price now')
            if time.monotonic() >= until:
                raise RuntimeError('The pricing policy was not ACTIVE within %d s (state %s)' % (POLICY_READY_LIMIT, state))
            time.sleep(3)
    except BaseException:
        remove_policies(project, [made] if isinstance(made, str) and POLICY_ID.fullmatch(made) else [], policy_name(label))
        raise


def remove_policies(project, ids, name=None):
    """Delete the policies IDS, and any named NAME; True when none is left."""
    try:
        ids = set(ids) | (set(policies_named(project, name)) if name else set())
        for policy_id in sorted(ids):
            delete_quietly('/billing/v1/pricing-policies/%s' % policy_id)
        return all(resource_gone('/billing/v1/pricing-policies/%s' % i) for i in ids)
    except RuntimeError as error:
        say('policy cleanup failed: %s' % describe(error))
        return False


# the tunnel and the job

def price_watch(platform, region, cap, every=None):
    """A function that raises once the live spot price per GPU passes CAP (our own cap, for a preemptible VM that
    follows the spot price with no pricing policy). It looks every PRICE_EVERY seconds; a failed read is ignored."""
    state = {'next': 0.0}

    def watch():
        now = time.monotonic()
        if now < state['next']:
            return
        state['next'] = now + (PRICE_EVERY if every is None else every)
        try:
            price = spot_prices().get((platform, region))
        except RuntimeError:
            return
        if price is not None and price > cap:
            raise RuntimeError('The spot price is $%.3f per GPU hour, above the cap $%.3f' % (price, cap))
    return watch




# delete

def disks_of(project, instance_id, label):
    """Disks that belong to this job: managed by the instance, or named after its label."""
    found = []
    for disk in pages('/compute/v1/disks', params={'parentId': project}):
        meta = disk.get('metadata') or {}
        if (disk.get('status') or {}).get('managedBy') == instance_id or str(meta.get('name') or '').startswith(label):
            found.append(meta.get('id'))
    return sorted(i for i in found if i)


def addresses_of(project, instance_id, label):
    """Public-address allocations that still carry this job's name or instance id."""
    found = []
    for item in pages('/vpc/v1/allocations', params={'parentId': project}):
        meta = item.get('metadata') or {}
        name = str(meta.get('name') or '')
        if label in name or instance_id in name:
            found.append(meta.get('id'))
    return sorted(i for i in found if i)


def delete_quietly(path):
    try:
        api('DELETE', path)
        return True
    except NebiusError as error:
        return error.missing


def gone(project, instance_id):
    return instance(project, instance_id) is None and instance_id not in {
        (i.get('metadata') or {}).get('id') for i in all_instances(project)}


def resource_gone(path):
    try:
        api('GET', path)
        return False
    except NebiusError as error:
        if error.missing:
            return True
        raise


def delete_instance_once(instance_id):
    return delete_quietly('/compute/v1/instances/%s' % instance_id)


def destroy_and_verify(project, instance_id, label=None, policy_id=None, secret=None):
    """Delete the VM, then its leftovers; True only when Nebius shows none of them and the tunnel is silent."""
    say('deleting instance %s' % instance_id)
    until = time.monotonic() + GONE_LIMIT
    while True:
        try:
            delete_instance_once(instance_id)
            if gone(project, instance_id):
                break
        except RuntimeError as error:
            say('delete check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: Nebius still shows instance %s' % instance_id)
            return False
        time.sleep(GONE_EVERY)
    leftover = []
    while True:  # managed disks go with the VM; check, and delete any that stayed
        try:
            leftover = disks_of(project, instance_id, label or instance_id)
            for disk_id in leftover:
                delete_quietly('/compute/v1/disks/%s' % disk_id)
            leftover = disks_of(project, instance_id, label or instance_id) if leftover else []
            if not leftover:
                break
        except RuntimeError as error:
            say('disk check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: disks remain: %s' % ', '.join(map(str, leftover)))
            return False
        time.sleep(GONE_EVERY)
    if policy_id:
        while True:
            try:
                delete_quietly('/billing/v1/pricing-policies/%s' % policy_id)
                if resource_gone('/billing/v1/pricing-policies/%s' % policy_id):
                    break
            except RuntimeError as error:
                say('policy check failed: %s' % describe(error))
            if time.monotonic() >= until:
                say('DELETE NOT CONFIRMED: pricing policy %s remains (it costs nothing, but delete it)' % policy_id)
                return False
            time.sleep(GONE_EVERY)
    try:
        for allocation in addresses_of(project, instance_id, label or instance_id):
            delete_quietly('/vpc/v1/allocations/%s' % allocation)
        stray = addresses_of(project, instance_id, label or instance_id)
    except RuntimeError as error:
        say('address check failed: %s' % describe(error))
        stray = []
    if stray:
        say('DELETE NOT CONFIRMED: address allocations remain: %s' % ', '.join(map(str, stray)))
        return False
    if secret and instance_id in vp.TUNNELS:
        stop = time.monotonic() + GONE_LIMIT
        while bp.proxy_get(instance_id, '/status', secret, timeout=15)[0]:
            if time.monotonic() >= stop:
                say('DELETE NOT CONFIRMED: Nebius forgot the VM, but its runner still answers')
                return False
            time.sleep(GONE_EVERY)
    say('delete verified: no instance, no disk, no policy, no address%s'
        % (', and the tunnel no longer answers' if secret and instance_id in vp.TUNNELS else ''))
    return True


def destroy_found(project, label, policy_id, error):
    """After a create call with no clear reply: delete and verify any VM labelled LABEL, and the policy."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            found = set(find_instances(project, label))
            time.sleep(RECHECK_SECONDS)
            found |= set(find_instances(project, label))
        except RuntimeError as lookup:
            say('ERROR: the create call failed (%s) and the instance list could not be read (%s). Check the '
                'account for an instance named %s now.' % (describe(error), describe(lookup), label))
            return 3
        if not found:
            if not remove_policies(project, [policy_id] if policy_id else [], policy_name(label)):
                say('ERROR: a pricing policy of this job may remain: `nebius_pod.py policies` lists it, `policies --delete` '
                    'removes it')
                return 3
            say('Nebius created no instance: %s' % describe(error))
            return 4
        say('the creation reply was unclear (%s); deleting %s, found by name' % (describe(error), sorted(found)))
        return 1 if all([destroy_and_verify(project, i, label, policy_id) for i in sorted(found)]) else 3
    finally:
        signal.signal(signal.SIGINT, previous)


# the off-instance guard

def arm_guard(project, instance_id, deadline, records, label='', policy_id=''):
    args = ['--project', project, '--deadline-epoch', repr(deadline), '--label', label]
    if policy_id:
        args += ['--policy-id', policy_id]
    return ps.arm_guard(HERE / 'nebius_pod.py', instance_id, records, args)


def guard_pids(instance_id):
    return ps.guard_pids('nebius_pod.py', instance_id)


def retire_guards(instance_id, guard=None):
    ps.retire_guards('nebius_pod.py', instance_id, guard)


def cmd_guard(a, sleep=time.sleep, mono=time.monotonic, rounds=90):
    if not INSTANCE_ID.fullmatch(a.instance_id):
        raise Refused('An instance id is computeinstance-...')
    project = project_id(a.project)
    deadline = float(a.deadline_epoch)
    remaining = deadline - time.time()
    if not math.isfinite(deadline) or remaining > GUARD_MAX_SECONDS:
        raise Refused('The deadline must be finite and at most %d seconds ahead' % GUARD_MAX_SECONDS)
    access_token()
    at = mono() + max(0.0, remaining)
    evidence = Path(a.evidence)
    state = dict(state='armed', instance_id=a.instance_id, pid=os.getpid(), deadline_epoch=deadline)
    vp.write_evidence(evidence, state)
    while mono() < at:
        sleep(min(30.0, max(0.05, at - mono())))
    for attempt in range(rounds):
        try:
            delete_instance_once(a.instance_id)
            if gone(project, a.instance_id):
                if a.policy_id:
                    delete_quietly('/billing/v1/pricing-policies/%s' % a.policy_id)
                for disk_id in disks_of(project, a.instance_id, a.label or a.instance_id):
                    delete_quietly('/compute/v1/disks/%s' % disk_id)
                vp.write_evidence(evidence, dict(state, state='destroyed', attempts=attempt + 1, at=time.time()))
                return 0
        except RuntimeError as error:
            state['last_error'] = describe(error)[:200]
        vp.write_evidence(evidence, dict(state, state='destroying', attempts=attempt + 1))
        sleep(20)
    vp.write_evidence(evidence, dict(state, state='failed', attempts=rounds))
    return 3


# commands

def spend_line(started, ended, instance_id, count, gpu, kind, rate, where, minutes, cost, purpose, result):
    return '| %s-%s | nebius %s | %d× %s SXM %s, $%.2f/h (Nebius, %s) | %.1f | about $%.2f | %s | %s |' % (
        time.strftime('%H:%M', time.gmtime(started)), time.strftime('%H:%M', time.gmtime(ended)), instance_id, count,
        gpu.upper(), kind, rate, where, minutes, cost, purpose.replace('|', '/'), result.replace('|', '/'))


def planned_calls(project, label, body, preemptible, policy, count, credentials_given):
    """Every API call `run` would make, as (method, url, body or note), secrets already out of the body."""
    shown = json.loads(json.dumps(body))
    data = shown['spec']['cloudInitUserData']
    shown['spec']['cloudInitUserData'] = '<%d characters of cloud-init, printed below>' % len(data)
    q = urllib.parse.quote
    calls = []
    if credentials_given == 'key':
        calls.append(('POST', AUTH_URL, 'form: grant_type=token-exchange, subject_token=<RS256 JWT of the service '
                                        'account, 5 minutes, redacted>; the reply holds a 12-hour access token'))
    elif credentials_given == 'token':
        calls.append(('-', '(no exchange)', 'NEBIUS_IAM_TOKEN would be used as given'))
    else:
        calls.append(('POST', AUTH_URL, 'would be called with the service account key; NEBIUS_CREDENTIALS is not set'))
    calls += [('GET', API_BASE + '/billing/v1alpha1/spot-price?pageSize=1000', 'no login'),
              ('GET', API_BASE + '/compute/v1/platforms?parentId=%s' % project, None),
              ('GET', API_BASE + '/quotas/v1/quota-allowances?parentId=%s' % project, None),
              ('GET', API_BASE + '/vpc/v1/subnets?parentId=%s' % project, None),
              ('GET', API_BASE + '/compute/v1/instances?parentId=%s' % project, 'no VM named %s may exist' % label)]
    if policy:
        calls.append(('POST', API_BASE + '/billing/v1/pricing-policies', policy))
        calls.append(('GET', API_BASE + '/billing/v1/pricing-policies/<policy id>', 'until ACTIVE and ALLOWED'))
    elif preemptible:
        calls.append(('GET', API_BASE + '/billing/v1alpha1/spot-price', 'every %d s while it runs: our own cap check, no '
                                                                         'login' % PRICE_EVERY))
    calls += [('POST', API_BASE + '/compute/v1/instances', shown),
              ('GET', API_BASE + '/compute/v1/instances/<instance id>', 'every %d s until RUNNING and after' % API_EVERY),
              ('GET', API_BASE + '/compute/v1/instances/operations/<operation id>', 'was the create refused later'),
              ('GET', LOGS_BASE + '/projects/%s/loki/api/v1/query_range?query=%s' % (
                  project, q('{__bucket__="sp_serial"} |~ "MSOKC-(TUNNEL|HB)"')), 'serial console, every %d s' % LOG_EVERY),
              ('GET', 'https://<words>.trycloudflare.com/status', 'through the tunnel, with the job secret'),
              ('PUT', 'https://<words>.trycloudflare.com/upload/<file>', 'only with --upload'),
              ('GET', 'https://<words>.trycloudflare.com/files', 'results, each with a SHA-256 check'),
              ('DELETE', API_BASE + '/compute/v1/instances/<instance id>', 'then repeated until it is gone'),
              ('GET', API_BASE + '/compute/v1/disks?parentId=%s' % project, 'none may remain; DELETE any that does'),
              ('GET', API_BASE + '/vpc/v1/allocations?parentId=%s' % project, 'no address may carry the job name')]
    if policy:
        calls.append(('DELETE', API_BASE + '/billing/v1/pricing-policies/<policy id>', 'then GET until it is gone'))
    return calls


print_calls = ps.print_calls


def credential_kind():
    if os.environ.get('NEBIUS_IAM_TOKEN', '').strip():
        return 'token'
    return 'key' if credentials_text().strip() else None


def credit_from(a):
    return ps.credit_from(a, 'NEBIUS_CREDIT_USD')


def check_my_secrets(root, files):
    """Refuse a bundle file that holds a token this tool knows of (HF_TOKEN, NEBIUS_IAM_TOKEN, the key)."""
    ps.check_secret_values(root, files, (os.environ.get('HF_TOKEN', ''), os.environ.get('NEBIUS_IAM_TOKEN', '')),
                           (b'subject-credentials',))


def read_uploads(a, files):
    return ps.read_uploads(a, files, REPO, check_my_secrets)


def check_disk_sizes(work_gib, boot_gib):
    if work_gib % WORK_UNIT_GIB or not WORK_UNIT_GIB <= work_gib <= 262_074:
        raise Refused('--workspace-gib must be a multiple of %d (a non-replicated disk), at most 262,074' % WORK_UNIT_GIB)
    if not 40 <= boot_gib <= 2000:
        raise Refused('--boot-gib must be between 40 (the image needs 40 GiB) and 2000')


def preflight(project, gpu, count, preemptible, region, subnet_id, offline, work_gib=1488, boot_gib=100,
              ignore_capacity=False):
    """Facts from the project: platform, preset, quota, subnet. Returns (subnet, notes)."""
    notes = []
    info = GPUS[gpu]
    if offline:
        return subnet_id or 'vpcsubnet-DRYRUN', ['offline: project, quota and subnet not read']
    have = platforms(project)
    platform = info['platform']
    if platform not in have or PRESETS[count] not in have[platform][1]:
        raise Refused('This project has no %s preset %s (a project belongs to one region; is %s right?)'
                      % (platform, PRESETS[count], region))
    if preemptible and not have[platform][0]:
        raise Refused('%s is not allowed for preemptible VMs in this project' % platform)
    notes_q, problems = quota_report(quotas(project), region, have[platform][2], count, preemptible, work_gib, boot_gib)
    notes += notes_q
    tenant = tenant_of(project)
    if tenant:
        try:
            row = capacity_advice(tenant, platform, PRESETS[count]).get(region) or {}
        except RuntimeError as error:
            row = {}
            notes.append('capacity advisor not read: %s' % describe(error))
        if row:
            notes.append(capacity_line(region, row))
            mine = row.get('preemptible' if preemptible else 'on_demand')
            if mine and mine['data'] == 'FRESH' and mine['available'] < 1 and not ignore_capacity:
                problems.append('the capacity advisor shows no %s capacity for %s in %s now (%d of %d VMs available, '
                                'level %s); `price` shows the other regions; --ignore-capacity skips this check' % (
                                    'preemptible' if preemptible else 'on-demand', PRESETS[count], region,
                                    mine['available'], mine['limit'], mine['level']))
    if problems:
        raise Refused('; '.join(problems) + '. Ask for more in the console (Administration, Limits), or run smaller.')
    return pick_subnet(project, subnet_id), notes


def cmd_run(a):
    gpu, count, minutes = a.gpu, a.count, a.minutes
    info = GPUS[gpu]
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if not a.cmd.strip() or len(a.cmd) > 8000 or '\x00' in a.cmd:
        raise Refused('--cmd must be a non-empty command under 8,000 characters')
    if a.region not in info['regions']:
        raise Refused('%s is public in %s, not %s' % (info['platform'], ', '.join(info['regions']), a.region))
    work_gib = a.workspace_gib or DEFAULT_WORK_GIB[count]
    boot_gib = a.boot_gib or DEFAULT_BOOT_GIB
    check_disk_sizes(work_gib, boot_gib)
    out = Path(a.out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)
    offline = a.dry_run and not credential_kind()
    project = project_id(a.project) if not offline else (a.project or os.environ.get('NEBIUS_PROJECT_ID') or 'project-DRYRUN')
    if not offline:
        access_token()  # a bad or missing credential refuses here, before anything is built
    hf = hf_token(a.require_hf_token)

    files = bp.repo_files(REPO, a.path) if a.path else []
    bp.check_secrets(REPO, files)
    check_my_secrets(REPO, files)
    bundle, digest = bp.build_bundle(REPO, files)
    uploads, ignored = read_uploads(a, files)
    upload_bytes = sum(len(d) for _, d, _ in uploads)
    secret = secrets.token_hex(32)
    bp.SECRETS.append(secret)
    margin = int(min(300, max(60, minutes * 12)))
    label = LABEL_PREFIX + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + secrets.token_hex(2)
    image = bp.IMAGES[a.image]
    if a.cap_policy and not a.preemptible:
        raise Refused('--cap-policy needs --preemptible')
    sync_every = sync_every_for(a.sync_every, minutes)
    if sync_every and not SYNC_MIN_EVERY <= sync_every <= 3600:
        raise Refused('--sync-every is 0 (off) or %d to 3600 seconds' % SYNC_MIN_EVERY)
    if a.sync_max_mb < 1:
        raise Refused('--sync-max-mb must be at least 1')

    deadline = time.time() + minutes * 60  # the size check comes before any call to Nebius
    env = instance_env(bundle, digest, a.cmd, secret, deadline, minutes, margin, count, upload_bytes, hf)
    user_data = render(files_for(env, image, deadline, minutes))
    size = userdata_size(user_data)
    say('bundle: %d files, %d bytes tar.xz, sha256 %s; user-data %d characters (Nebius accepts %d)'
        % (len(files), len(bundle), digest[:12], size, USERDATA_LIMIT))
    check_userdata_size(user_data)
    if not offline and not a.project:  # first call to Nebius that reads the account: after every local check
        project = project_for_region(project, a.region)

    spots = {}
    try:
        spots = spot_prices()
    except RuntimeError as error:
        if a.preemptible:
            raise Refused('Cannot read spot prices: %s' % describe(error)) from None
    prices = price_plan(gpu, count, a.preemptible, spots, a.region, work_gib, boot_gib, a.max_price)
    subnet, notes = preflight(project, gpu, count, a.preemptible, a.region, a.subnet_id, offline, work_gib, boot_gib,
                              a.ignore_capacity)
    credit = credit_from(a)
    refusal = None
    if credit is None:
        if not a.dry_run:
            raise Refused('Nebius gives no balance through its API. Pass --credit USD (the balance the console shows '
                          'now) or set NEBIUS_CREDIT_USD.')
        cost, refusal = prices['worst_hourly'] * minutes / 60, 'credit not given: money check skipped (dry run)'
    else:
        try:
            cost = vp.money_check(credit, prices['worst_hourly'], minutes, count, a.max_price)
        except Refused as error:
            if not a.dry_run:
                raise
            cost, refusal = prices['worst_hourly'] * minutes / 60, str(error)
    kind = 'preemptible' if a.preemptible else 'on-demand'
    say('%d x %s %s in %s at $%.2f/h now (worst case $%.2f/h, disks $%.3f/h); %g minutes cost at most $%.2f%s'
        % (count, gpu.upper(), kind, a.region, prices['hourly'], prices['worst_hourly'], prices['disks_hourly'], minutes,
           cost, '' if credit is None else ', leaving $%.2f' % (credit - cost)))
    for note in notes:
        say(note)
    say(protection_text(sync_every, a.sync_max_mb) if sync_every else
        'sync off: nothing reaches --out until the job ends; a VM stopped before then takes all its results with it')
    policy = policy_body(project, label, info['platform'], prices['cap_per_gpu']) if a.cap_policy else None
    body = create_body(project, label, info['platform'], PRESETS[count], subnet, work_gib, boot_gib, user_data,
                       a.preemptible, '<pricingpolicy id>' if a.cap_policy else None)
    plan = dict(label=label, project=project, region=a.region, platform=info['platform'], preset=PRESETS[count],
                kind=kind, minutes=minutes, margin_s=margin, command=a.cmd, image=image, workspace_gib=work_gib,
                boot_gib=boot_gib, files=files, bundle_bytes=len(bundle), bundle_sha256=digest,
                uploads=[dict(path=r, size=len(d), sha256=h, ignored=r in {i[0] for i in ignored}) for r, d, h in uploads],
                user_data_chars=size, cap_policy=bool(a.cap_policy), sync_every_s=sync_every, sync_max_mb=a.sync_max_mb, hf_token_passed=bool(hf), prices=prices, credit=credit,
                planned_cost=round(cost, 2), refused=refusal,
                repo_commit=subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                           text=True).stdout.strip())
    if a.dry_run:
        print(mask(json.dumps(dict(plan, dry_run=True), indent=2)))
        print('\nAPI calls `run` would make, in order:')
        print_calls(planned_calls(project, label, body, a.preemptible, policy, count, credential_kind()))
        print('\nThe VM is created with cloud-init text below. Secrets and long values are hidden here; the real text '
              'holds them.\nUser-data is readable by the owner of the Nebius account (console, API) and by '
              'everything on the VM (the file /var/lib/cloud/instance/user-data.txt, the metadata service).\n---')
        print(mask(render(files_for(env, image, deadline, minutes), redact=True)))
        return 2 if refusal and credit is not None else 0

    records = out / RECORDS
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'plan.json', plan)
    if find_instances(project, label):
        raise Refused('An instance named %s exists already' % label)
    policy_id = None
    created_at = time.time()
    try:
        if a.cap_policy:
            policy_id = make_policy(project, label, info['platform'], prices['cap_per_gpu'])
            body['spec']['spotPricingPolicy'] = dict(id=policy_id)
        deadline = time.time() + minutes * 60  # from the moment of the create call
        env = instance_env(bundle, digest, a.cmd, secret, deadline, minutes, margin, count, upload_bytes, hf)
        body['spec']['cloudInitUserData'] = render(files_for(env, image, deadline, minutes))
        check_userdata_size(body['spec']['cloudInitUserData'])
        op = api('POST', '/compute/v1/instances', body=body, timeout=60)
        instance_id = op.get('resourceId') if isinstance(op, dict) else None
        if not isinstance(instance_id, str) or not INSTANCE_ID.fullmatch(instance_id):
            raise RuntimeError('The creation reply had no instance id')
        mark_created(instance_id, (op or {}).get('id', ''))
    except BaseException as error:  # a refusal, a lost reply or Ctrl-C: look for a VM by name anyway
        return destroy_found(project, label, policy_id, error)
    watch_cap = prices['cap_per_gpu'] if a.preemptible and not a.cap_policy else 0.0

    rec = dict(provider=PROVIDER, id=instance_id, label=label, secret=secret, out=str(out), deadline_epoch=deadline,
               gpu=gpu, count=count, rate_per_hour=prices['hourly'], once=0.0, created_epoch=created_at,
               purpose=a.purpose or a.cmd[:60], spend_file=str(Path(a.spend_file).absolute()) if a.spend_file else None,
               uploads_sent=not uploads, allow_no_nvlink=False, kind=kind, where=a.region, minutes=minutes,
               credit_before=credit, project_id=project, region=a.region, policy_id=policy_id or '',
               create_op=(op or {}).get('id', ''), platform=info['platform'], watch_cap=watch_cap, sync_every=sync_every,
               sync_max_mb=a.sync_max_mb)

    def prepare(guard):
        say('created instance %s; guard %d armed for %s UTC'
            % (instance_id, guard.pid, time.strftime('%H:%M', time.gmtime(deadline))))
        record = first_record(project, instance_id)
        bp.write_record(records, 'instance.json', dict(
            id=instance_id, label=label, state=(record.get('status') or {}).get('state'), public_ip=public_ip(record),
            deadline_epoch=deadline, guard_pid=guard.pid, created_epoch=created_at, policy_id=policy_id))
    return conclude(rec, lambda: arm_guard(project, instance_id, deadline, records, label, policy_id or ''), prepare,
                    (lambda: bp.send_uploads(instance_id, secret, uploads, deadline - 20)) if uploads else None,
                    deadline - 20, fresh=True)


SYNC_MIN_AGE, SYNC_DEFAULT_SECONDS, SYNC_DEFAULT_FOR_MINUTES, SYNC_MIN_EVERY = (
    ps.SYNC_MIN_AGE, ps.SYNC_DEFAULT_SECONDS, ps.SYNC_DEFAULT_FOR_MINUTES, ps.SYNC_MIN_EVERY)  # SYNC_MIN_AGE lives in ps
sync_every_for, sync_fetch, Syncer, protection_text = ps.sync_every_for, ps.sync_fetch, ps.Syncer, ps.protection_text


class NebiusCloud(ps.Cloud):
    """What the shared loops (pod_shared.py) need to know of Nebius. Properties read this module's constants when asked."""
    name = 'Nebius'
    provider = PROVIDER
    log_name = 'serial log'
    no_credential_text = 'the VM holds no Nebius credential: this tool and the guard delete it'
    stop_reason = 'Nebius preempted it, or it was stopped some other way'
    poll = property(lambda self: POLL_SECONDS)
    api_every = property(lambda self: API_EVERY)
    log_every = property(lambda self: LOG_EVERY)
    start_limit = property(lambda self: START_LIMIT)
    lost_limit = property(lambda self: LOST_LIMIT)

    def __init__(self, project):
        self.project = project

    def check_alive(self, instance_id):
        return check_alive(self.project, instance_id)

    def tunnel_lines(self, since):
        return tunnel_lines(self.project, since)

    def file_lines(self, since):
        return file_lines(self.project, since)

    def destroy(self, rec, secret):
        return destroy_and_verify(rec['project_id'], rec['id'], rec['label'], rec.get('policy_id') or None, secret)

    def failed_operation(self, rec):
        return FAILED_OPS.get(rec.get('create_op') or '')

    def ran_at(self, rec):
        return RAN_AT.get(rec['id'], rec['created_epoch'])

    def watch(self, rec):
        return price_watch(rec['platform'], rec.get('region', 'eu-north1'), rec['watch_cap']) \
            if rec.get('watch_cap') and rec.get('platform') else None

    def spend_line(self, rec, ended, minutes_up, spent, result):
        return spend_line(rec['created_epoch'], ended, rec['id'], rec['count'], rec['gpu'], rec.get('kind', '?'),
                          rec['rate_per_hour'], rec.get('where', '?'), minutes_up, spent,
                          rec.get('purpose') or 'batch job', result)

    def cost_note_text(self, spent, rate, minutes_up):
        return ('cost so far: about $%.2f ($%.3f/h for %.1f minutes, creation to verified delete; GPUs bill only from '
                'RUNNING, so this errs high; spot prices can move every 15 minutes) [est]' % (spent, rate, minutes_up))

    def retire_guards(self, instance_id, guard=None):
        retire_guards(instance_id, guard)


def conclude(rec, arm, prepare, upload_cb, stop_by, fresh=False):
    """The end of a run, shared with the other tools: see pod_shared.conclude."""
    return ps.conclude(NebiusCloud(rec['project_id']), rec, arm, prepare, upload_cb, stop_by, fresh)


def cmd_probe(a):
    """One cheap VM that proves the whole path: create, user-data size, serial console, delete. No job."""
    gpu, count, minutes = 'h200', 1, a.minutes
    info = GPUS[gpu]
    if not 10 <= minutes <= 30:
        raise Refused('--minutes must be between 10 and 30 for a probe')
    if a.user_data_kb is not None and not 1 <= a.user_data_kb <= USERDATA_LIMIT // 1000:
        raise Refused('--user-data-kb must be between 1 and %d (Nebius accepts %d characters)'
                      % (USERDATA_LIMIT // 1000, USERDATA_LIMIT))
    if a.cap_policy and not a.preemptible:
        raise Refused('--cap-policy needs --preemptible')
    check_disk_sizes(WORK_UNIT_GIB, DEFAULT_BOOT_GIB)
    project = project_id(a.project)
    label = LABEL_PREFIX + 'probe-' + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + secrets.token_hex(2)
    key = secrets.token_hex(16)
    bp.SECRETS.append(key)
    created_at = time.time()
    deadline = created_at + minutes * 60
    pad = a.user_data_kb * 1000 if a.user_data_kb else 0
    user_data = render(files_for([('PROBE_KEY', key)], bp.IMAGES['digest'], deadline, minutes, probe=True, pad=pad))
    check_userdata_size(user_data)  # before any call to Nebius
    access_token()
    if not a.project:
        project = project_for_region(project, a.region)
    spots = spot_prices()
    prices = price_plan(gpu, count, a.preemptible, spots, a.region, WORK_UNIT_GIB, DEFAULT_BOOT_GIB, a.max_price)
    credit = credit_from(a)
    if credit is None:
        raise Refused('Pass --credit USD (the balance the console shows now) or set NEBIUS_CREDIT_USD.')
    cost = vp.money_check(credit, prices['worst_hourly'], minutes, count, a.max_price)
    subnet, notes = preflight(project, gpu, count, a.preemptible, a.region, a.subnet_id, False, WORK_UNIT_GIB,
                              DEFAULT_BOOT_GIB, a.ignore_capacity)
    created_at = time.time()
    say('probe: %s, user-data %d characters, at most $%.2f of $%.2f' % (a.region, userdata_size(user_data), cost, credit))
    for note in notes:
        say(note)
    policy_id = None
    try:
        if a.cap_policy:
            policy_id = make_policy(project, label, info['platform'], prices['cap_per_gpu'])
        body = create_body(project, label, info['platform'], PRESETS[count], subnet, WORK_UNIT_GIB, DEFAULT_BOOT_GIB,
                           user_data, a.preemptible, policy_id)
        op = api('POST', '/compute/v1/instances', body=body, timeout=60)
        instance_id = op.get('resourceId')
        if not isinstance(instance_id, str) or not INSTANCE_ID.fullmatch(instance_id):
            raise RuntimeError('The creation reply had no instance id')
        mark_created(instance_id, op.get('id', ''))
    except BaseException as error:
        return destroy_found(project, label, policy_id, error)
    say('created instance %s' % instance_id)
    ok, facts, logged_404 = False, None, False
    try:
        until = time.monotonic() + minutes * 60 - 60
        while time.monotonic() < until and not ok:
            check_alive(project, instance_id)
            try:
                text = serial_text(project, created_at, '|= "MSOKC-PROBE"', limit=200)
            except RuntimeError as error:  # a failed read proves nothing: try again within the time we gave the probe
                say('serial log read failed (will retry): %s' % describe(error))
                text = ''
            if LOG_404['n'] and not logged_404:
                logged_404 = True
                say('the Logging host answered 404 for the serial stream: read as "no lines yet"')
            for line in text.splitlines():
                words = line[line.find('MSOKC-PROBE'):].split()
                if len(words) >= 4 and words[0] == 'MSOKC-PROBE':
                    shown = ' '.join(words[1:-1])
                    if hmac.compare_digest(words[-1], vp.tag(key, shown)):
                        ok, facts = True, shown
            if not ok:
                say('waiting for the probe line on the serial console (%d s)' % (time.time() - created_at))
                time.sleep(POLL_SECONDS)
    except BaseException as error:
        say('ERROR: %s' % describe(error))
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        verified = destroy_and_verify(project, instance_id, label, policy_id)
    finally:
        signal.signal(signal.SIGINT, previous)
    minutes_up = (time.time() - created_at) / 60
    say('probe %s: %s' % ('PASSED' if ok and verified else 'FAILED', facts or 'no tagged line reached the serial log'))
    say('about $%.2f spent (%.1f minutes at $%.2f/h) [est]; delete %s'
        % (prices['hourly'] * minutes_up / 60, minutes_up, prices['hourly'], 'verified' if verified else 'NOT verified'))
    return 0 if ok and verified else (3 if not verified else 1)


def cmd_price(a):
    spots = spot_prices()
    disks = disk_hourly(DEFAULT_WORK_GIB[a.count], DEFAULT_BOOT_GIB)
    print('Nebius, %d x %s, %g minutes; disks $%.3f/h (%d GiB non-replicated + %d GiB boot)' % (
        a.count, a.gpu.upper(), a.minutes, disks, DEFAULT_WORK_GIB[a.count], DEFAULT_BOOT_GIB))
    info = GPUS[a.gpu]
    rows = [('on-demand (list price, docs Nov 13)', '-', info['on_demand'])]
    rows += [('preemptible, live', region, spots[(info['platform'], region)]) for region in info['regions']
             if (info['platform'], region) in spots]
    for kind, region, per_gpu in rows:
        hourly = per_gpu * a.count + disks
        print('  %-36s %-10s $%5.2f per GPU hour  $%6.2f/h  %g min: $%.2f' % (kind, region, per_gpu, hourly, a.minutes,
                                                                             hourly * a.minutes / 60))
    if credential_kind() and os.environ.get('NEBIUS_PROJECT_ID'):
        project = project_id()
        have = platforms(project)
        print('project %s: %s' % (project, 'has %s %s' % (info['platform'], PRESETS[a.count]) if info['platform'] in have
                                  and PRESETS[a.count] in have[info['platform']][1] else 'LACKS %s %s' % (
                                      info['platform'], PRESETS[a.count])))
        tenant = tenant_of(project)
        if tenant:
            where = projects_by_region(tenant)
            advice = capacity_advice(tenant, info['platform'], PRESETS[a.count])
            print('capacity (the advisor, VMs of %s; "available" counts your quota and the physical capacity):' % PRESETS[a.count])
            for region in info['regions']:
                print('  %-12s default project %s' % (region, where.get(region, 'none')))
                print('    ' + capacity_line(region, advice.get(region) or {}))
        items = quotas(project)
        quota_type = have.get(info['platform'], (0, {}, ''))[2]
        for preemptible in (False, True):
            notes, problems = quota_report(items, a.region, quota_type, a.count, preemptible, DEFAULT_WORK_GIB[a.count],
                                           DEFAULT_BOOT_GIB)
            print('quota for %s (%s):' % ('a preemptible VM' if preemptible else 'an on-demand VM', a.region))
            for line in notes:
                print('  ' + line)
            for line in problems:
                print('  PROBLEM: ' + line)
    else:
        print('(no credentials: quota and platforms not read)')
    return 0


def cmd_reach(a):
    """Does each Nebius host answer through our network path? No credential is sent."""
    token = 'not-a-real-token'
    checks = [('REST api', 'GET', API_BASE + '/iam/v1/profiles', None, None),
              ('REST spot price (public)', 'GET', API_BASE + '/billing/v1alpha1/spot-price?pageSize=1', None, None),
              ('REST compute, bad token', 'GET', API_BASE + '/compute/v1/instances?parentId=project-e00dummy0', None, token),
              ('token exchange, junk JWT', 'POST', AUTH_URL, urllib.parse.urlencode({
                  'grant_type': 'urn:ietf:params:oauth:grant-type:token-exchange', 'subject_token': 'junk',
                  'subject_token_type': 'urn:ietf:params:oauth:token-type:jwt'}).encode(), None),
              ('Logging read (Loki), bad token', 'GET', LOGS_BASE + '/projects/project-e00dummy0/loki/api/v1/labels',
               None, token)]
    bad = 0
    for name, method, url, data, bearer in checks:
        try:
            send(method, url, data, {'Content-Type': 'application/x-www-form-urlencoded'} if data else None, bearer, 30)
            verdict, code = 'answers', 200
        except NebiusError as error:
            verdict, code = ('answers (refuses the credential: a pass)' if error.code in (400, 401, 403) else
                             'answers' if error.code in (404, 405) else 'UNEXPECTED'), error.code
        except RuntimeError as error:
            verdict, code = 'FAILS: %s' % describe(error), None
        bad += verdict.startswith(('FAILS', 'UNEXPECTED'))
        print('%-34s %-4s %-6s %s' % (name, method, code, verdict))
    return 1 if bad else 0


def cmd_list(a):
    project = project_id(a.project)
    found = all_instances(project)
    recorded = set(job_record.ids(PROVIDER))
    for i in found:
        meta, spec, status = i.get('metadata') or {}, i.get('spec') or {}, i.get('status') or {}
        mark = '  [has a record]' if meta.get('id') in recorded else '  [no record: results cannot be fetched]'
        name = str(meta.get('name') or '')
        print('%-34s %-9s %-14s %-22s %s%s%s' % (meta.get('id'), status.get('state'), (spec.get('resources') or {}).get('platform'),
                                               (spec.get('resources') or {}).get('preset'), name,
                                               '' if name.startswith(LABEL_PREFIX) else '  (not a nebius_pod instance)',
                                               mark))
    say('%d instances%s' % (len(found), '; each one bills until deleted' if found else ''))
    stray = [(d.get('metadata') or {}) for d in pages('/compute/v1/disks', params={'parentId': project})
             if str((d.get('metadata') or {}).get('name') or '').startswith(LABEL_PREFIX)
             and not (d.get('status') or {}).get('readWriteAttachment')]
    for policy in list_policies(project):
        meta = policy.get('metadata') or {}
        if str(meta.get('name') or '').startswith(LABEL_PREFIX):
            say('LEFTOVER PRICING POLICY %s (%s): `policies --delete` removes it' % (meta.get('id'), meta.get('name')))
    for meta in stray:
        say('LEFTOVER DISK %s (%s): it bills until deleted' % (meta.get('id'), meta.get('name')))
    orphans = [(i.get('metadata') or {}).get('id') for i in found
               if (i.get('metadata') or {}).get('id') not in recorded
               and str((i.get('metadata') or {}).get('name') or '').startswith(LABEL_PREFIX)]
    if orphans:
        say('NO RECORD for %s: `attach` cannot fetch their results; delete them with `destroy INSTANCE`'
            % ', '.join(orphans))
    stale = sorted(recorded - {(i.get('metadata') or {}).get('id') for i in found})
    if stale:
        say('records with no instance: %s (`attach INSTANCE` removes each)' % ', '.join(stale))
    return 0


def cmd_policies(a):
    """List this tool's pricing policies in the project (names start with msokc-nebius-); --delete removes those no VM
    uses and checks each is gone."""
    project = project_id(a.project)
    mine = [p for p in list_policies(project) if str((p.get('metadata') or {}).get('name') or '').startswith(LABEL_PREFIX)]
    for policy in mine:
        meta = policy.get('metadata') or {}
        state, scheduling, running = policy_status(policy)
        print('%-34s %-14s %-24s running VMs %s  %s' % (meta.get('id'), state, scheduling, running, meta.get('name')))
    say('%d policies of this tool' % len(mine))
    if not a.delete:
        if mine:
            say('`policies --delete` removes those with no running VM')
        return 0
    left = 0
    for policy in mine:
        meta = policy.get('metadata') or {}
        if policy_status(policy)[2] != '0':
            say('%s is used by a running VM: delete the VM first (`destroy`)' % meta.get('id'))
            left += 1
        elif remove_policies(project, [meta.get('id')]):
            say('deleted %s and checked it is gone' % meta.get('id'))
        else:
            say('NOT DELETED: %s' % meta.get('id'))
            left += 1
    return 3 if left else 0


def cmd_debug_get(a):
    """One GET with the access token, to see what Nebius answers. Reads only; the reply is masked and cut."""
    path = a.path.replace('{project}', project_id(a.project))
    if not path.startswith('/') or '..' in path or '?' in path or '#' in path or len(path) > 300:
        raise Refused('The path must start with / and carry no query: put query values in --param KEY=VALUE')
    params = {}
    for item in a.param or []:
        key, sep, value = item.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_]{1,40}', key):
            raise Refused('--param is KEY=VALUE')
        params[key] = value
    try:
        reply = api('GET', path, params or None, host=LOGS_BASE if a.logs else API_BASE, timeout=60)
    except NebiusError as error:
        print(mask(error))
        return 1
    text = json.dumps(reply, indent=1, sort_keys=True)
    print(mask(text[:a.max]) + ('\n... cut at %d of %d characters' % (a.max, len(text)) if len(text) > a.max else ''))
    return 0


def cmd_status(a):
    project = project_id(a.project)
    if not INSTANCE_ID.fullmatch(a.instance):
        raise Refused('An instance id is computeinstance-...')
    record = instance(project, a.instance)
    if record is None:
        print(json.dumps(dict(instance_id=a.instance, found=False)))
        return 1
    meta, spec, status = record.get('metadata') or {}, record.get('spec') or {}, record.get('status') or {}
    print(mask(json.dumps(dict(id=meta.get('id'), name=meta.get('name'), state=status.get('state'),
                               resources=spec.get('resources'), recovery=spec.get('recoveryPolicy'),
                               preemptible='preemptible' in spec, public_ip=public_ip(record),
                               created=meta.get('createdAt')), indent=2)))
    return 0


def cmd_destroy(a):
    if not INSTANCE_ID.fullmatch(a.instance):
        raise Refused('An instance id is computeinstance-...')
    try:
        rec = job_record.read(PROVIDER, a.instance)
    except job_record.NoRecord:
        rec = {}
    project = project_id(rec.get('project_id') or a.project)
    verified = destroy_and_verify(project, a.instance, rec.get('label'), rec.get('policy_id') or None)
    if verified:
        retire_guards(a.instance)
        job_record.remove(PROVIDER, a.instance)
    return 0 if verified else 3


def attach_one(instance_id):
    """Finish the job of a `run` that died. Returns the exit code `run` would have returned."""
    if not INSTANCE_ID.fullmatch(instance_id):
        raise Refused('An instance id is computeinstance-...')
    try:
        rec = job_record.read(PROVIDER, instance_id)
    except job_record.NoRecord as error:
        raise Refused('%s: results cannot be fetched; `destroy %s` deletes the VM' % (error, instance_id)) from None
    access_token()
    secret = rec['secret']
    bp.SECRETS.append(secret)
    project = rec['project_id']
    deadline, out = rec['deadline_epoch'], Path(rec['out'])
    if gone(project, instance_id):
        say('instance %s is already gone: its results are lost; removed its job record' % instance_id)
        say('no spend line: the end time is unknown; add one from the account (record said %s UTC, $%.2f/h)'
            % (time.strftime('%H:%M', time.gmtime(rec['created_epoch'])), rec['rate_per_hour']))
        retire_guards(instance_id)
        destroy_and_verify(project, instance_id, rec['label'], rec.get('policy_id') or None)  # leftovers, if any
        job_record.remove(PROVIDER, instance_id)
        return 1
    seen = instance(project, instance_id) or {}
    if (seen.get('metadata') or {}).get('name') not in (None, rec['label']):
        raise Refused('Instance %s carries another name than its record; touching nothing' % instance_id)
    stop_by, guard_by = deadline - 20, deadline
    if time.time() >= stop_by:
        stop_by = time.time() + ATTACH_GRACE
        guard_by = stop_by + 60
        say('the deadline passed; looking for results for up to %d s, then deleting the VM' % ATTACH_GRACE)
    say('attaching to instance %s (job record %s)' % (instance_id, job_record.path(PROVIDER, instance_id)))
    retire_guards(instance_id)
    (out / RECORDS).mkdir(parents=True, exist_ok=True)

    def prepare(guard):
        say('guard %d armed for %s UTC' % (guard.pid, time.strftime('%H:%M', time.gmtime(guard_by))))
        check_alive(project, instance_id)

    def uploads_landed():
        status = bp.runner_status(instance_id, secret) or {}
        if not (status.get('uploads') or {}).get('done'):
            raise RuntimeError('The launcher died before it sent all its uploads, so the job cannot run')
        say('the uploads had all landed')
    return conclude(rec, lambda: arm_guard(project, instance_id, guard_by, out / RECORDS, rec['label'],
                                           rec.get('policy_id') or ''), prepare,
                    None if rec.get('uploads_sent') else uploads_landed, stop_by)


def cmd_attach(a):
    if bool(a.all) == bool(a.instance):
        raise Refused('Name one instance, or say --all')
    if not a.all:
        return attach_one(a.instance)
    codes = job_record.attach_all(HERE / 'nebius_pod.py', PROVIDER, say)
    for ident, code in sorted(codes.items()):
        say('instance %s: exit %d' % (ident, code))
    return job_record.worst(codes)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def common(s):
        s.add_argument('--trace', action='store_true', help='one line per API call on stderr: time, method, host, path, '
                       'status, milliseconds (no query, no token)')
        s.add_argument('--project', help='project-...; default env NEBIUS_PROJECT_ID')
        s.add_argument('--region', default='eu-north1', choices=REGIONS,
                       help='the region of the project (a project belongs to one region); default eu-north1')
        s.add_argument('--credit', type=float, help='the balance the console shows now, in $; or env NEBIUS_CREDIT_USD')
        s.add_argument('--subnet-id', help='vpcsubnet-...; default the project\'s default subnet')
        s.add_argument('--ignore-capacity', action='store_true', help='do not refuse when the capacity advisor shows no '
                       'capacity for the preset in the region')
        s.add_argument('--max-price', type=float, help='refuse above this many $ per hour (disks included); for '
                                                       '--preemptible it also caps the price in a pricing policy')
        s.add_argument('--preemptible', action='store_true', help='preemptible VM: it pays the live spot price (no other '
                       'object), and Nebius may stop it; --max-price is our own check against that price')
        s.add_argument('--cap-policy', action='store_true', help='with --preemptible: also make a pricing policy that '
                       'caps the price at Nebius (a separate resource; it is deleted after the VM)')

    run = sub.add_parser('run', help='run one job on a fresh VM')
    common(run)
    run.add_argument('--gpu', choices=sorted(GPUS), required=True)
    run.add_argument('--count', type=int, choices=(1, 8), default=8)
    run.add_argument('--minutes', type=float, required=True, help='the VM\'s whole life, image pull included')
    run.add_argument('--cmd', required=True, help='bash command run from the bundle\'s root; write results to $JOB_OUT')
    run.add_argument('--out', required=True, help='new or empty local folder for the results')
    run.add_argument('--path', action='append', help='repo path to bundle (repeat); default none')
    run.add_argument('--upload', action='append', default=[], help='repo file sent after the runner answers (repeat)')
    run.add_argument('--upload-ignored', action='append', default=[], metavar='results/lab-inputs/FILE',
                     help='a git-ignored file under results/lab-inputs/, sent as an upload (repeat)')
    run.add_argument('--sync-every', type=float, metavar='SECONDS', help='while the job runs, copy its new and changed '
                     'output files to --out this often (files unchanged for 30 s; checked by SHA-256), so a preempted VM does '
                     'not take every result with it; 0 = off; default 120 for runs over 20 minutes, else off')
    run.add_argument('--sync-max-mb', type=float, default=64, help='the sync skips files over this size (MB) and says '
                     'so; the final download takes them; default 64')
    run.add_argument('--workspace-gib', type=int, help='fast disk, a multiple of 93; default 1488 for 8 GPUs, 186 for 1')
    run.add_argument('--boot-gib', type=int, help='boot disk; default %d' % DEFAULT_BOOT_GIB)
    run.add_argument('--image', choices=sorted(bp.IMAGES), default='digest')
    run.add_argument('--require-hf-token', action='store_true', help='refuse unless env HF_TOKEN is set')
    run.add_argument('--purpose', help='the spend line\'s Purpose column; default the command\'s start')
    run.add_argument('--spend-file', help='append the spend line to this file')
    run.add_argument('--dry-run', action='store_true', help='build and price everything, create nothing')
    probe = sub.add_parser('probe', help='one cheap 1-GPU VM that proves create, user-data, serial log and delete')
    common(probe)
    probe.add_argument('--minutes', type=float, default=15)
    probe.add_argument('--user-data-kb', type=int, help='pad the user-data to about this many kB (at most 32), to test a size')
    price = sub.add_parser('price', help='prices now (no login), and quota and platforms if credentials are set')
    price.add_argument('--gpu', choices=sorted(GPUS), default='h200')
    price.add_argument('--count', type=int, choices=(1, 8), default=8)
    price.add_argument('--minutes', type=float, default=40)
    price.add_argument('--region', default='eu-north1', choices=REGIONS)
    sub.add_parser('reach', help='does each Nebius host answer from here (no credential sent)')
    for name, text in (('list', 'every VM in the project, leftover disks and policies, and records'),
                       ('policies', 'this tool\'s pricing policies; --delete removes the unused ones')):
        s = sub.add_parser(name, help=text)
        s.add_argument('--project')
        if name == 'policies':
            s.add_argument('--delete', action='store_true', help='delete them (not those a running VM uses)')
    for name, text in (('status', 'one VM as Nebius shows it'), ('destroy', 'delete and verify')):
        s = sub.add_parser(name, help=text)
        s.add_argument('instance')
        s.add_argument('--project')
    debug = sub.add_parser('debug-get', help='one GET with the access token, to see the reply (reads only)')
    debug.add_argument('path', help='an API path such as /quotas/v1/quota-allowances; {project} stands for the project id')
    debug.add_argument('--param', action='append', metavar='KEY=VALUE', help='a query parameter (repeat)')
    debug.add_argument('--logs', action='store_true', help='send to the Logging host instead of the API host')
    debug.add_argument('--project')
    debug.add_argument('--max', type=int, default=4000, help='characters of the reply to print')
    debug.add_argument('--trace', action='store_true')
    attach = sub.add_parser('attach', help='finish the job of a `run` that died: download, delete, verify')
    attach.add_argument('instance', nargs='?')
    attach.add_argument('--all', action='store_true', help='every job record, all at once')
    guard = sub.add_parser('guard')  # internal: the off-instance deadline guard
    guard.add_argument('--instance-id', required=True)
    guard.add_argument('--project', required=True)
    guard.add_argument('--deadline-epoch', required=True)
    guard.add_argument('--evidence', required=True)
    guard.add_argument('--label', default='')
    guard.add_argument('--policy-id', default='')
    for name, s in sub.choices.items():
        if name != 'guard' and not any('--trace' in act.option_strings for act in s._actions):
            s.add_argument('--trace', action='store_true', help='one line per API call on stderr')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    TRACE['on'] = bool(getattr(a, 'trace', False))
    commands = dict(run=cmd_run, probe=cmd_probe, price=cmd_price, reach=cmd_reach, list=cmd_list, status=cmd_status,
                    destroy=cmd_destroy, guard=cmd_guard, attach=cmd_attach, policies=cmd_policies, **{'debug-get': cmd_debug_get})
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
