"""Run one batch job on a fresh AWS EC2 Spot instance (8x H200: p5en.48xlarge or p5e.48xlarge) over HTTPS only: no ssh,
no open port, no AWS credential on the instance. The AWS twin of nebius_pod.py; it shares pod_shared.py with it.

  python3 tools/gpu/aws_pod.py reach
  python3 tools/gpu/aws_pod.py price [--type p5en.48xlarge|p5e.48xlarge] [--minutes N] [--zones]
  python3 tools/gpu/aws_pod.py quota [--region R ...]
  python3 tools/gpu/aws_pod.py probe [--probe-type g5.xlarge] [--region R] [--on-demand] [--dry-run]
  python3 tools/gpu/aws_pod.py run --minutes N --cmd '...' --out DIR [--type T] [--region R] [--zone Z]
          [--max-price $/h] [--max-cost $] [--path P ...] [--upload FILE ...] [--upload-ignored results/lab-inputs/F ...]
          [--sync-every SECONDS] [--sync-max-mb MB] [--root-gib N] [--ami ami-...] [--require-hf-token]
          [--purpose TEXT] [--spend-file PATH] [--dry-run] [--trace]
  python3 tools/gpu/aws_pod.py list [--region R] | status INSTANCE --region R | destroy INSTANCE --region R
  python3 tools/gpu/aws_pod.py attach INSTANCE | --all
  python3 tools/gpu/aws_pod.py debug-get ACTION [--service ec2|servicequotas|ssm|sts] [--region R] [--param K=V ...]

Credentials, from the environment, never printed or written (single-line values):
  AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_SESSION_TOKEN when the key is temporary.
  HF_TOKEN   read-only Hugging Face token; goes to the instance inside the user-data, over TLS.
`price` needs none. Everything else needs the key. The instance gets no instance profile, so it holds no AWS credential.

`run`, in this order:
  1. Bundles repo files as batch_pod.py does. Builds the cloud-config, gzips it, refuses above 16,384 bytes (EC2's limit
     on raw user-data) before any call.
  2. Reads the public Spot feed (no login), then with the key: quota (needs 192 vCPU of the P Spot quota), the zones that
     offer the type, the Spot price per zone, the Spot placement score, the AMI (AWS Deep Learning Base GPU AMI, Ubuntu
     24.04, by the public SSM parameter) and the default subnet of the zone. Refuses when the price, the time or the
     planned worst case break --max-price or --max-cost.
  3. RunInstances: one-time Spot request, MaxPrice = the cap, interruption behaviour terminate,
     InstanceInitiatedShutdownBehavior terminate, IMDSv2 only with hop limit 1, no key pair, no instance profile, the
     default security group, EBS root gp3 deleted on termination, tags msokc=1 and msokc-label. A capacity refusal
     tries the next zone (--tries). At once after the call it writes the job record ~/.msokc-jobs/aws-INSTANCE.json
     and arms the off-instance guard.
  4. Reads the instance console (GetConsoleOutput, Latest) until the runner prints its tunnel address with the right
     HMAC tag, then talks to the runner through the tunnel exactly as vast_pod.py does. While the job runs a thread
     copies new output files to --out (--sync-every). A Spot notice on the console (two minutes' warning) makes one
     extra sync at once. If the instance stops before the job ends, the tool says PREEMPTED with the reason AWS gave.
  5. Terminates and checks: instance terminated, Spot request closed, no tagged volume or network interface left, and
     the tunnel silent. Any failure after step 3 still runs step 5.

The instance powers itself off at the deadline + 2 minutes (shutdown -P now; InstanceInitiatedShutdownBehavior=terminate
turns that into a terminate), so billing ends even if this machine is gone. The guard here terminates it at the
deadline.

Exit codes as nebius_pod.py: 0 job exited 0, results fetched, delete verified; 1 any other end with the delete verified;
2 refused before creating anything; 3 delete NOT verified (the guard stays armed: check the account now); 4 AWS created
nothing.
"""
import argparse
import base64
import datetime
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
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import batch_pod as bp
import job_record
import pod_shared as ps
import vast_pod as vp
from batch_pod import Refused, describe, mask, say

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BATCH_RUNNER = HERE / 'batch_runner.py'
VAST_RUNNER = HERE / 'vast_runner.py'
PROVIDER = 'aws'
LABEL_PREFIX = 'msokc-aws-'
RECORDS = ps.RECORDS
USER_AGENT = 'msokc-aws-pod/1'
FEED_URL = 'https://website.spot.ec2.aws.a2z.com/spot.json'
FEED_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) msokc-aws-pod/1'  # the feed answers a browser agent
HOST_FORM = re.compile(r'(ec2|sts|ssm|servicequotas)\.[a-z]{2}(?:-[a-z]+)+-[0-9]\.amazonaws\.com\Z')  # where a signature may go
REGION_FORM = re.compile(r'[a-z]{2}(?:-[a-z]+)+-[0-9]\Z')
ZONE_FORM = re.compile(r'[a-z]{2}(?:-[a-z]+)+-[0-9][a-z]\Z')
INSTANCE_FORM = re.compile(r'i-[0-9a-f]{8,17}\Z')
AMI_FORM = re.compile(r'ami-[0-9a-f]{8,17}\Z')
SUBNET_FORM = re.compile(r'subnet-[0-9a-f]{8,17}\Z')
KEY_FORM = re.compile(r'[A-Z0-9]{16,128}\Z')
SECRET_FORM = re.compile(r'[A-Za-z0-9/+=]{30,100}\Z')
SESSION_FORM = re.compile(r'[A-Za-z0-9/+=_.-]{16,4096}\Z')
HF_FORM = re.compile(r'[A-Za-z0-9_-]{20,200}\Z')
EC2_VERSION = '2016-11-15'
STS_VERSION = '2011-06-15'

# https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html : both have 8 x H200 (141 GiB), 192 vCPU, 2048 GiB, 8 x 3800 GB NVMe
TYPES = {'p5en.48xlarge': dict(gpus=8, vcpus=192, disks=8), 'p5e.48xlarge': dict(gpus=8, vcpus=192, disks=8)}
PROBE_TYPES = {'g5.xlarge': dict(gpu='a10g', vcpus=4, disks=1), 'g4dn.xlarge': dict(gpu='t4', vcpus=4, disks=1)}
PROBE_GPU_NAMES = {'a10g': 'NVIDIA A10G', 't4': 'Tesla T4'}  # what nvidia-smi prints
# Service Quotas: the docs name "All P Spot Instance Requests" and "Running On-Demand P instances" (vCPUs) and give no codes. The
# owner's console shows L-7212CCBC for "All P Spot Instance Requests" (state.md, Nov 14 03:05); an AWS startup prompt page
# lists L-C4BD4855 for P5 Spot and L-417A185B for On-Demand P. The codes of the G rows are [est]. `quota` finds each quota by
# name or by code and prints what the API says, so a wrong guess here only changes which row is called "found".
QUOTA_CODES = {'p-spot': ('L-7212CCBC', 'L-C4BD4855'), 'p-on-demand': ('L-417A185B',), 'g-spot': ('L-3819A6DF',),
               'g-on-demand': ('L-DB2E81BA',)}
QUOTA_NAMES = {'p-spot': re.compile(r'^All P\d?.*Spot Instance Requests$', re.I), 'p-on-demand': re.compile(
    r'^Running On-Demand P instances$', re.I), 'g-spot': re.compile(r'^All G and VT Spot Instance Requests$', re.I),
    'g-on-demand': re.compile(r'^Running On-Demand G and VT instances$', re.I)}
# Regions launched after March 20, 2019 are off until the account enables them (the opt-in list of
# https://docs.aws.amazon.com/accounts/latest/reference/manage-acct-regions.html , read Nov 14). With a key the tool asks
# DescribeRegions instead; this list serves a run with no key (dry run, price).
OPT_IN_REGIONS = frozenset(('af-south-1', 'ap-east-1', 'ap-east-2', 'ap-south-2', 'ap-southeast-3', 'ap-southeast-4',
                            'ap-southeast-5', 'ap-southeast-6', 'ap-southeast-7', 'ca-west-1', 'eu-central-2', 'eu-south-1',
                            'eu-south-2', 'il-central-1', 'me-central-1', 'me-south-1', 'mx-central-1'))
SPOT_FLAVOUR = 'Linux/UNIX'
DEFAULT_MAX_PRICE = 12.0  # $/h for the whole instance (Spot + root volume + public IPv4); the owner's tonight limit is theirs to set
DEFAULT_MAX_COST = 20.0  # $ for the whole run, worst case
EBS_GB_MONTH = 0.10  # gp3 $/GB-month: $0.0836 in eu-north-1 (Price List, Nov 14); 0.10 is a safe round figure elsewhere [est]
IPV4_HOURLY = 0.005  # https://aws.amazon.com/vpc/pricing/ : public IPv4 address, per hour
HOURS_PER_MONTH = 730
DEFAULT_ROOT_GIB = 150  # [est] the DLAMI's own root is smaller; Docker and /workspace live on the instance store
USERDATA_LIMIT = 16_384  # bytes, raw (before base64): https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instancedata-add-user-data.html
GRACE_S = 120  # the instance powers itself off this long after the deadline
MIN_MINUTES, MAX_MINUTES = vp.MIN_MINUTES, vp.MAX_MINUTES
GUARD_MAX_SECONDS = vp.GUARD_MAX_SECONDS
ATTACH_GRACE = vp.ATTACH_GRACE
POLL_SECONDS = 15
API_EVERY = 30
LOG_EVERY = 20
START_LIMIT = 30 * 60
START_STATE_LIMIT = 15 * 60  # pending for longer than this is a failed start (AWS states no start time)
LOST_LIMIT = 5 * 60
GONE_LIMIT = 900  # an 8-GPU instance may stay in shutting-down for minutes; billing stops there (terminating-instances page)
GONE_EVERY = 10
RECHECK_SECONDS = 10
MIN_SCORE_OK = 3  # a Spot placement score below this puts a zone after the others (1 = "not likely to succeed")
LEFT_STATES = ('shutting-down', 'terminated', 'stopping', 'stopped')
LIVE_STATES = ('pending', 'running', 'stopping', 'stopped', 'shutting-down')  # not yet terminated
RETRY_CODES = ('RequestLimitExceeded', 'Throttling', 'ThrottlingException', 'ServiceUnavailable', 'Unavailable',
               'InternalError', 'InternalFailure', 'TooManyRequestsException')
SECRET_KEYS = ps.SECRET_KEYS


class VMStopped(ps.VMStopped):
    pass


class AwsError(RuntimeError):
    """An error reply from AWS. The text names the action, the region, the HTTP status and the error code, so no failure
    hides which call it was (the Nebius tool once printed a bare 404)."""

    def __init__(self, action, region, status, code, message, request_id=''):
        super().__init__('AWS %s in %s: %s (HTTP %s): %s%s' % (action, region, code or 'no error code', status,
                                                                message or '(empty reply body)',
                                                                ' [request %s]' % request_id if request_id else ''))
        self.action, self.region, self.status, self.code, self.detail, self.request_id = (
            action, region, status, code or '', message, request_id)

    @property
    def missing(self):
        return self.code.endswith('.NotFound') or self.code in ('InvalidInstanceID.NotFound', 'ParameterNotFound')

    def saved(self):
        return dict(action=self.action, region=self.region, http=self.status, code=self.code, message=self.detail,
                    request_id=self.request_id, hint=hint_for(self.code))


# 1. credentials and the signature

def add_secret(value):
    if value and value not in bp.SECRETS:
        bp.SECRETS.append(value)


def credentials():
    """(access key id, secret key, session token or '') from the environment. Refused if missing or malformed."""
    key = os.environ.get('AWS_ACCESS_KEY_ID', '').strip()
    secret = os.environ.get('AWS_SECRET_ACCESS_KEY', '').strip()
    token = os.environ.get('AWS_SESSION_TOKEN', '').strip()
    if not key or not secret:
        raise Refused('No AWS credential: set env AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY (and AWS_SESSION_TOKEN for '
                      'a temporary key) on the environment, by name, never in chat.')
    if not KEY_FORM.fullmatch(key) or not SECRET_FORM.fullmatch(secret) or (token and not SESSION_FORM.fullmatch(token)):
        raise Refused('AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY or AWS_SESSION_TOKEN is malformed (single-line values)')
    for value in (secret, token):
        add_secret(value)
    return key, secret, token


def have_credentials():
    return bool(os.environ.get('AWS_ACCESS_KEY_ID', '').strip() and os.environ.get('AWS_SECRET_ACCESS_KEY', '').strip())


def hmac_sha256(key, text):
    return hmac.new(key, text.encode('utf-8'), hashlib.sha256).digest()


def uri_quote(text):
    return urllib.parse.quote(text, safe='-_.~')


def canonical_query(query):
    """Sorted, percent-encoded name=value pairs of the raw query string (SigV4 step 1)."""
    pairs = []
    for part in query.split('&') if query else []:
        name, _, value = part.partition('=')
        pairs.append((uri_quote(urllib.parse.unquote_plus(name) if '+' in name else urllib.parse.unquote(name)),
                      uri_quote(urllib.parse.unquote_plus(value) if '+' in value else urllib.parse.unquote(value))))
    return '&'.join('%s=%s' % pair for pair in sorted(pairs))


def canonical_headers(headers):
    """(text, signed header names) for HEADERS, a list of (name, value): lowercase names, trimmed values with runs of
    white space made one space, equal names joined by commas, sorted by name."""
    merged = {}
    for name, value in headers:
        merged.setdefault(name.strip().lower(), []).append(re.sub(r'\s+', ' ', value.strip()))
    names = sorted(merged)
    return ''.join('%s:%s\n' % (n, ','.join(merged[n])) for n in names), ';'.join(names)


def canonical_request(method, path, query, headers, payload):
    """The SigV4 canonical request, and the signed header list. PATH is the raw path; PAYLOAD is bytes."""
    text, signed = canonical_headers(headers)
    return '\n'.join([method, uri_quote_path(path), canonical_query(query), text, signed,
                      hashlib.sha256(payload).hexdigest()]), signed


def uri_quote_path(path):
    return urllib.parse.quote(path or '/', safe='/-_.~')


def credential_scope(amzdate, region, service):
    return '%s/%s/%s/aws4_request' % (amzdate[:8], region, service)


def string_to_sign(amzdate, scope, creq):
    return '\n'.join(['AWS4-HMAC-SHA256', amzdate, scope, hashlib.sha256(creq.encode('utf-8')).hexdigest()])


def signing_key(secret, date, region, service):
    key = hmac_sha256(('AWS4' + secret).encode('utf-8'), date)
    for part in (region, service, 'aws4_request'):
        key = hmac_sha256(key, part)
    return key


def authorization(access, secret, region, service, method, path, query, headers, payload):
    """(Authorization header value, canonical request, string to sign). HEADERS must hold x-amz-date and host."""
    amzdate = next(v.strip() for n, v in headers if n.strip().lower() == 'x-amz-date')
    creq, signed = canonical_request(method, path, query, headers, payload)
    scope = credential_scope(amzdate, region, service)
    sts = string_to_sign(amzdate, scope, creq)
    signature = hmac.new(signing_key(secret, amzdate[:8], region, service), sts.encode('utf-8'), hashlib.sha256).hexdigest()
    return 'AWS4-HMAC-SHA256 Credential=%s/%s, SignedHeaders=%s, Signature=%s' % (access, scope, signed, signature), creq, sts


# 2. the API

TRACE = {'on': False}


def trace_line(where, status, started):
    if TRACE['on']:
        print('%s TRACE %s %s %.0fms' % (time.strftime('%H:%M:%SZ', time.gmtime()), where, status,
                                         (time.monotonic() - started) * 1000), file=sys.stderr, flush=True)


def amz_now(now=time.time):
    return datetime.datetime.fromtimestamp(now(), datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def strip_ns(tag):
    return tag.rsplit('}', 1)[-1]


def xml_obj(elem):
    """An EC2 or STS XML reply as nested dicts; a set of `item` children is a list; a leaf is its text."""
    kids = list(elem)
    if not kids:
        return (elem.text or '').strip()
    if all(strip_ns(k.tag) == 'item' for k in kids):
        return [xml_obj(k) for k in kids]
    return {strip_ns(k.tag): xml_obj(k) for k in kids}


def items(value):
    """A set from a reply as a list: '' (empty element) and None are none; a dict is one."""
    if isinstance(value, list):
        return value
    return [value] if isinstance(value, dict) else []


def parse_xml(body):
    if b'<!DOCTYPE' in body or b'<!ENTITY' in body:
        raise RuntimeError('AWS sent a reply with a DOCTYPE; refused')
    return ET.fromstring(body)


def error_from(body, status, action, region):
    """AwsError for an error reply body (EC2 Response/Errors, STS ErrorResponse, or the JSON services)."""
    code = message = request_id = ''
    try:
        if body.lstrip().startswith(b'{'):
            reply = json.loads(body)
            code = str(reply.get('__type') or reply.get('code') or '').rsplit('#', 1)[-1]
            message = str(reply.get('message') or reply.get('Message') or '')
        elif body.strip():
            root = parse_xml(body)
            node = root.find('.//{*}Error')
            if node is None:
                node = root.find('.//Error')
            if node is not None:
                code = (node.findtext('{*}Code') or node.findtext('Code') or '').strip()
                message = (node.findtext('{*}Message') or node.findtext('Message') or '').strip()
            request_id = (root.findtext('.//{*}RequestID') or root.findtext('.//{*}RequestId') or root.findtext('.//RequestID')
                          or root.findtext('.//RequestId') or '').strip()
    except (ET.ParseError, ValueError, RuntimeError):
        message = body.decode('utf-8', 'replace')[:120]
    return AwsError(action, region, status, code, mask(message)[:600], request_id)


def signed_send(service, region, action, body, content_type, target=None, timeout=30, opener=None, now=time.time):
    """One signed POST to https://SERVICE.REGION.amazonaws.com/. Returns the reply body (bytes). Errors are AwsError."""
    host = '%s.%s.amazonaws.com' % (service, region)
    if not HOST_FORM.fullmatch(host) or not REGION_FORM.fullmatch(region):
        raise RuntimeError('Refusing to sign for %s' % host)
    key, secret, token = credentials()
    amzdate = amz_now(now)
    headers = [('content-type', content_type), ('host', host), ('x-amz-date', amzdate)]
    if target:
        headers.append(('x-amz-target', target))
    if token:
        headers.append(('x-amz-security-token', token))
    value, _, _ = authorization(key, secret, region, service, 'POST', '/', '', headers, body)
    send = {n: v for n, v in headers if n != 'host'}
    send.update({'Authorization': value, 'User-Agent': USER_AGENT, 'Accept': '*/*'})
    request = urllib.request.Request('https://%s/' % host, data=body, method='POST', headers=send)
    where = '%s %s' % (action, region)
    started = time.monotonic()
    try:
        with (opener or bp.OPENER).open(request, timeout=timeout) as response:
            data = response.read(32 << 20)
            status = getattr(response, 'status', None) or 200
    except urllib.error.HTTPError as error:
        raw = b''
        try:
            raw = error.read(65536) or b''
        except OSError:
            pass
        trace_line(where, error.code, started)
        raise error_from(raw, error.code, action, region) from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        trace_line(where, 'FAIL(%s)' % type(error).__name__, started)
        raise RuntimeError('AWS request failed (%s) for %s; credentials and reply withheld' % (
            type(error).__name__, where)) from None
    trace_line(where, status, started)
    return data


def retryable(error):
    return isinstance(error, AwsError) and (error.code in RETRY_CODES or error.status >= 500) or (
        isinstance(error, RuntimeError) and not isinstance(error, AwsError))


def call(service, region, action, params=None, payload=None, tries=3, timeout=30):
    """One call, retried on throttling and server errors up to TRIES times. EC2 and STS take the Query form (PARAMS, a
    dict of flat names); servicequotas and ssm take JSON (PAYLOAD, a dict). Returns a dict."""
    if service in ('ec2', 'sts'):
        version = EC2_VERSION if service == 'ec2' else STS_VERSION
        form = urllib.parse.urlencode(sorted(dict(params or {}, Action=action, Version=version).items()),
                                      quote_via=urllib.parse.quote).encode()
        args = (form, 'application/x-www-form-urlencoded; charset=utf-8', None)
    else:
        prefix = {'servicequotas': 'ServiceQuotasV20190624', 'ssm': 'AmazonSSM'}[service]
        args = (json.dumps(payload or {}).encode(), 'application/x-amz-json-1.1', '%s.%s' % (prefix, action))
    for attempt in range(tries):
        try:
            data = signed_send(service, region, action, args[0], args[1], args[2], timeout)
            break
        except (AwsError, RuntimeError) as error:
            if attempt == tries - 1 or not retryable(error):
                raise
            time.sleep(2 * (attempt + 1))
    if service in ('ec2', 'sts'):
        try:
            obj = xml_obj(parse_xml(data)) if data.strip() else {}
            return {strip_ns(k): v for k, v in obj.items()} if isinstance(obj, dict) else {}
        except ET.ParseError:
            raise RuntimeError('AWS sent a reply that is not XML for %s in %s' % (action, region)) from None
    try:
        return json.loads(data) if data.strip() else {}
    except ValueError:
        raise RuntimeError('AWS sent a reply that is not JSON for %s in %s' % (action, region)) from None


def ec2(region, action, params=None, tries=None):
    """EC2 call. Describe and Get actions retry; so do Terminate, Cancel and Delete (they are safe to repeat). RunInstances
    does not: its reply may be lost, and `destroy_found` looks the instance up by tag."""
    safe = action.startswith(('Describe', 'Get', 'Terminate', 'Cancel', 'Delete', 'Create'))
    return call('ec2', region, action, params, tries=tries or (3 if safe and action != 'RunInstances' else 1))


def numbered(name, values):
    return {'%s.%d' % (name, i): v for i, v in enumerate(values, 1)}


def filters(**named):
    """Filter.N.Name / Filter.N.Value.M for {name: value or [values]}; names use _ for -, and `tag_X` for tag:X."""
    out = {}
    for i, (name, values) in enumerate(named.items(), 1):
        name = 'tag:' + name[4:].replace('_', '-') if name.startswith('tag_') else name.replace('_', '-')
        out['Filter.%d.Name' % i] = name
        for j, value in enumerate(values if isinstance(values, (list, tuple)) else [values], 1):
            out['Filter.%d.Value.%d' % (i, j)] = value
    return out


# error hints: what each code means and what the owner does (names are from
# https://docs.aws.amazon.com/AWSEC2/latest/APIReference/errors-overview.html)
HINTS = {
    'InsufficientInstanceCapacity': 'AWS has no capacity for this type in this zone now; try another zone or region',
    'MaxSpotInstanceCountExceeded': 'the Spot quota "All P Spot Instance Requests" (vCPUs) in this region is too low: `quota` shows it',
    'VcpuLimitExceeded': 'a vCPU quota is too low in this region: `quota` shows it',
    'SpotMaxPriceTooLow': 'the Spot price is above the maximum price of the request',
    'InstanceLimitExceeded': 'an instance quota is too low in this region: `quota` shows it',
    'UnauthorizedOperation': 'the IAM user lacks a permission; see the policy in research/2026-11-14/aws.md',
    'AuthFailure': 'AWS does not accept the key (wrong, revoked, or the clock is off)',
    'AuthFailure.ServiceLinkedRoleCreationNotPermitted': 'the account has no Spot service-linked role: create it once with '
                                                         '`aws iam create-service-linked-role --aws-service-name spot.amazonaws.com`',
    'OptInRequired': 'the region is not enabled for the account',
    'PendingVerification': 'AWS is still verifying the account for this region',
    'Unsupported': 'the type is not offered in that zone',
    'InvalidParameterValue': 'AWS refused a value in the request (the message names it)',
    'RequestLimitExceeded': 'AWS throttled the calls',
    'InvalidAMIID.NotFound': 'the AMI id does not exist in this region',
    'SignatureDoesNotMatch': 'the signature failed: wrong secret key, or the clock is off',
    'InvalidClientTokenId': 'the access key id is not known to AWS',
    'ExpiredToken': 'the session token ended: make a new one',
}
CAPACITY_CODES = ('InsufficientInstanceCapacity', 'SpotMaxPriceTooLow', 'Unsupported', 'InsufficientCapacity')
FAILED = {}  # instance id (or label) -> masked reply saved for failed_operation.json


def hint_for(code):
    return HINTS.get(code, '')


def decode_authorization(region, error):
    """The readable reason behind UnauthorizedOperation (AWS encodes it): STS DecodeAuthorizationMessage, best effort."""
    match = re.search(r'Encoded authorization failure message: (\S+)', error.detail)
    if not match:
        return ''
    try:
        reply = call('sts', region, 'DecodeAuthorizationMessage', {'EncodedMessage': match.group(1)}, tries=1)
        text = (reply.get('DecodeAuthorizationMessageResult') or {}).get('DecodedMessage') or ''
        return re.sub(r'"(accountId|principal)"\s*:\s*"[^"]*"', r'"\1":"<id>"', mask(text))[:1200]
    except RuntimeError:
        return ''


# 3. the Spot feed, prices, zones, scores, quota

def spot_feed(opener=None):
    """{(type, region): $ per hour now} for the P5 types, from the public Spot feed (no login)."""
    request = urllib.request.Request(FEED_URL, headers={'User-Agent': FEED_AGENT, 'Accept': 'application/json'})
    started = time.monotonic()
    try:
        with (opener or bp.OPENER).open(request, timeout=60) as response:
            data = json.loads(response.read(32 << 20))
    except (urllib.error.URLError, OSError, ValueError) as error:
        trace_line('GET website.spot.ec2.aws.a2z.com/spot.json', 'FAIL(%s)' % type(error).__name__, started)
        raise RuntimeError('The public Spot feed could not be read (%s)' % type(error).__name__) from None
    trace_line('GET website.spot.ec2.aws.a2z.com/spot.json', 200, started)
    found = {}
    wanted = set(TYPES) | set(PROBE_TYPES)
    for region in (data.get('config') or {}).get('regions') or []:
        name = region.get('region')
        if not isinstance(name, str) or not REGION_FORM.fullmatch(name):  # local zones (us-west-2-lax-1) are skipped
            continue
        for family in region.get('instanceTypes') or []:
            for size in family.get('sizes') or []:
                if size.get('size') not in wanted:
                    continue
                for column in size.get('valueColumns') or []:
                    if column.get('name') == 'linux':
                        try:
                            found[(size['size'], name)] = float(column['prices']['USD'])
                        except (KeyError, TypeError, ValueError):
                            pass  # "N/A*": not offered there
    if not found:
        raise RuntimeError('The Spot feed lists no price for %s' % ', '.join(sorted(wanted)))
    return found


def feed_rows(prices, itype):
    return sorted(((region, price) for (t, region), price in prices.items() if t == itype), key=lambda r: (r[1], r[0]))


def enabled_regions():
    """The set of regions the account can use now (DescribeRegions lists only the enabled ones), or None if it cannot be read."""
    try:
        reply = ec2('us-east-1', 'DescribeRegions')
    except RuntimeError:
        return None
    names = {r.get('regionName') for r in items(reply.get('regionInfo')) if r.get('regionName')}
    return names or None


def zone_offers(region, itype):
    """{zone name: zone id} of the zones that offer ITYPE (DescribeInstanceTypeOfferings, then DescribeAvailabilityZones)."""
    reply = ec2(region, 'DescribeInstanceTypeOfferings', dict(LocationType='availability-zone',
                                                              **filters(instance_type=itype)))
    zones = sorted({o.get('location') for o in items(reply.get('instanceTypeOfferingSet')) if o.get('location')})
    ids = {}
    if zones:
        names = ec2(region, 'DescribeAvailabilityZones', numbered('ZoneName', zones))
        ids = {z.get('zoneName'): z.get('zoneId') for z in items(names.get('availabilityZoneInfo'))}
    return {z: ids.get(z, '') for z in zones}


def zone_prices(region, itype, now=time.time):
    """{zone: $ per hour now} from DescribeSpotPriceHistory (the newest entry of each zone in the last hour)."""
    start = datetime.datetime.fromtimestamp(now() - 3600, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    best = {}
    token = None
    for _ in range(10):
        params = dict(StartTime=start, MaxResults='100', **numbered('InstanceType', [itype]),
                      **numbered('ProductDescription', [SPOT_FLAVOUR]))
        if token:
            params['NextToken'] = token
        reply = ec2(region, 'DescribeSpotPriceHistory', params)
        for row in items(reply.get('spotPriceHistorySet')):
            try:
                zone, stamp, price = row['availabilityZone'], row['timestamp'], float(row['spotPrice'])
            except (KeyError, ValueError, TypeError):
                continue
            if zone not in best or stamp > best[zone][0]:
                best[zone] = (stamp, price)
        token = reply.get('nextToken')
        if not token:
            break
    return {z: p for z, (_, p) in best.items()}


def score_family(itype):
    """Three instance types for the score call: the docs say one or two types make the score "always low"."""
    group = ('p5en.48xlarge', 'p5e.48xlarge', 'p5.48xlarge') if itype.startswith('p5') else ('g5.xlarge', 'g4dn.xlarge', 'g6.xlarge')
    return [itype] + [t for t in group if t != itype]


def placement_scores(region, itype):
    """{zone id: score 1..10} from GetSpotPlacementScores (per zone). The score is for the whole family of three types
    (see score_family), so it is a hint about the family, never a refusal."""
    family = score_family(itype)
    reply = ec2(region, 'GetSpotPlacementScores', dict(TargetCapacity='1', TargetCapacityUnitType='units',
                                                       SingleAvailabilityZone='true', MaxResults='10',
                                                       **numbered('InstanceType', family[:3]),
                                                       **numbered('RegionName', [region])))
    out = {}
    for row in items(reply.get('spotPlacementScoreSet')):
        try:
            out[row['availabilityZoneId']] = int(row['score'])
        except (KeyError, ValueError, TypeError):
            pass
    return out


def service_quotas(region):
    """Every EC2 quota of the account in REGION as dicts (Service Quotas ListServiceQuotas, paged)."""
    found, token = [], None
    for _ in range(30):
        payload = dict(ServiceCode='ec2', MaxResults=100)
        if token:
            payload['NextToken'] = token
        reply = call('servicequotas', region, 'ListServiceQuotas', payload=payload)
        found += [q for q in reply.get('Quotas') or [] if isinstance(q, dict)]
        token = reply.get('NextToken')
        if not token:
            return found
    raise RuntimeError('ListServiceQuotas did not end after 30 pages')


def pick_quota(quotas, kind):
    """The quota of KIND ('p-spot', ...) by code or by name: {name, code, value, adjustable} or None."""
    for q in quotas:
        if q.get('QuotaCode') in QUOTA_CODES[kind] or QUOTA_NAMES[kind].match(str(q.get('QuotaName') or '')):
            return dict(name=q.get('QuotaName'), code=q.get('QuotaCode'), value=q.get('Value'),
                        adjustable=q.get('Adjustable'))
    return None


def pending_increases(region):
    """[(quota name, desired value, status)] of quota increase requests not yet decided, best effort."""
    try:
        reply = call('servicequotas', region, 'ListRequestedServiceQuotaChangeHistory', payload=dict(ServiceCode='ec2'))
    except RuntimeError:
        return None
    return [(r.get('QuotaName'), r.get('DesiredValue'), r.get('Status')) for r in reply.get('RequestedQuotas') or []
            if r.get('Status') in ('PENDING', 'CASE_OPENED')]


def quota_notes(region, vcpus, spot, itype_kind='p'):
    """(notes, problems) for a job of VCPUS in REGION."""
    quotas = service_quotas(region)
    kind = '%s-%s' % (itype_kind, 'spot' if spot else 'on-demand')
    q = pick_quota(quotas, kind)
    notes, problems = [], []
    if q is None:
        names = sorted({str(x.get('QuotaName')) for x in quotas if re.search(r'\b(P|G and VT)\b.*(Spot|On-Demand)', str(x.get('QuotaName')))})
        notes.append('quota %s (%s): not found by name or code; names that look right: %s' % (kind, region, '; '.join(names) or 'none'))
        return notes, problems
    value = q['value']
    notes.append('quota %s "%s" (%s) in %s: %s vCPU applied, the job needs %d%s' % (
        q['code'], q['name'], 'adjustable' if q['adjustable'] else 'not adjustable', region, value, vcpus,
        '' if q['adjustable'] else ''))
    if isinstance(value, (int, float)) and value < vcpus:
        problems.append('quota "%s" (%s) in %s is %g vCPU, the job needs %d' % (q['name'], q['code'], region, value, vcpus))
    return notes, problems


# 4. the AMI, the subnet, the instance

AMI_PARAM = '/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id'
AMI_NAME = 'Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) ????????'


def find_ami(region, given=None):
    """(ami id, root device name, root snapshot GiB). The id comes from --ami, else the public SSM parameter, else the newest
    image of that name owned by Amazon (https://docs.aws.amazon.com/dlami/latest/devguide/find-dlami-id.html)."""
    ami = given
    if not ami:
        try:
            ami = (call('ssm', region, 'GetParameter', payload=dict(Name=AMI_PARAM)).get('Parameter') or {}).get('Value')
        except AwsError as error:
            say('SSM parameter not read (%s); looking the image up by name' % error.code)
    if not ami:
        images = items(ec2(region, 'DescribeImages', dict(**numbered('Owner', ['amazon']),
                                                            **filters(name=AMI_NAME, state='available'))).get('imagesSet'))
        images.sort(key=lambda i: i.get('creationDate', ''), reverse=True)
        ami = images[0].get('imageId') if images else None
    if not ami or not AMI_FORM.fullmatch(ami):
        raise Refused('No AMI found in %s (parameter %s)' % (region, AMI_PARAM))
    info = items(ec2(region, 'DescribeImages', numbered('ImageId', [ami])).get('imagesSet'))
    if not info:
        raise Refused('AMI %s is not visible in %s' % (ami, region))
    image = info[0]
    root = image.get('rootDeviceName') or '/dev/sda1'
    size = 0
    for mapping in items(image.get('blockDeviceMapping')):
        if mapping.get('deviceName') == root:
            try:
                size = int((mapping.get('ebs') or {}).get('volumeSize') or 0)
            except ValueError:
                pass
    if image.get('architecture') not in (None, '', 'x86_64'):
        raise Refused('AMI %s is %s, not x86_64' % (ami, image.get('architecture')))
    return ami, root, size


def default_subnet(region, zone, given=None):
    if given:
        if not SUBNET_FORM.fullmatch(given):
            raise Refused('--subnet-id is subnet-...')
        return given
    rows = items(ec2(region, 'DescribeSubnets', filters(availability_zone=zone, default_for_az='true')).get('subnetSet'))
    if not rows:
        raise Refused('The account has no default subnet in %s (no default VPC there?): pass --subnet-id' % zone)
    return rows[0].get('subnetId')


def tag_specs(label, purpose=''):
    """TagSpecification for the instance, its volumes, its network interfaces and its Spot request."""
    tags = [('Name', label), ('msokc', '1'), ('msokc-label', label)]
    out = {}
    for n, kind in enumerate(('instance', 'volume', 'network-interface', 'spot-instances-request'), 1):
        out['TagSpecification.%d.ResourceType' % n] = kind
        for m, (k, v) in enumerate(tags, 1):
            out['TagSpecification.%d.Tag.%d.Key' % (n, m)] = k
            out['TagSpecification.%d.Tag.%d.Value' % (n, m)] = v
    return out


def run_params(label, itype, ami, root, root_gib, subnet, user_data_b64, max_price=None, spot=True, zone=''):
    """RunInstances parameters. No key pair, no instance profile (no AWS credential on the instance), the default
    security group (the subnet's VPC default), IMDSv2 only with hop limit 1, a public IPv4 for outbound traffic, a gp3
    root volume deleted with the instance, and shutdown from inside = terminate. The ClientToken follows the label and the
    zone: AWS answers IdempotentParameterMismatch when one token comes with two different requests (a second zone)."""
    params = {'ImageId': ami, 'InstanceType': itype, 'MinCount': '1', 'MaxCount': '1',
              'ClientToken': hashlib.sha256((label + zone).encode()).hexdigest()[:32],
              'InstanceInitiatedShutdownBehavior': 'terminate',
              'NetworkInterface.1.DeviceIndex': '0', 'NetworkInterface.1.SubnetId': subnet,
              'NetworkInterface.1.AssociatePublicIpAddress': 'true', 'NetworkInterface.1.DeleteOnTermination': 'true',
              'BlockDeviceMapping.1.DeviceName': root, 'BlockDeviceMapping.1.Ebs.VolumeSize': str(root_gib),
              'BlockDeviceMapping.1.Ebs.VolumeType': 'gp3', 'BlockDeviceMapping.1.Ebs.DeleteOnTermination': 'true',
              'MetadataOptions.HttpTokens': 'required', 'MetadataOptions.HttpPutResponseHopLimit': '1',
              'MetadataOptions.HttpEndpoint': 'enabled', 'UserData': user_data_b64}
    params.update(tag_specs(label))
    if spot:
        params.update({'InstanceMarketOptions.MarketType': 'spot', 'InstanceMarketOptions.SpotOptions.SpotInstanceType': 'one-time',
                       'InstanceMarketOptions.SpotOptions.InstanceInterruptionBehavior': 'terminate'})
        if max_price is not None:
            params['InstanceMarketOptions.SpotOptions.MaxPrice'] = '%.4f' % max_price
    return params


def instance_record(raw):
    """A flat record of one DescribeInstances/RunInstances instance."""
    reason = raw.get('stateReason') or {}
    tags = {t.get('key'): t.get('value') for t in items(raw.get('tagSet'))}
    return dict(id=raw.get('instanceId'), type=raw.get('instanceType'), state=(raw.get('instanceState') or {}).get('name'),
                reason_code=reason.get('code', ''), reason=reason.get('message', ''), ip=raw.get('ipAddress') or None,
                lifecycle=raw.get('instanceLifecycle') or 'on-demand', spot_request=raw.get('spotInstanceRequestId') or '',
                zone=(raw.get('placement') or {}).get('availabilityZone'), launched=raw.get('launchTime'), tags=tags,
                transition=raw.get('reason') or '')


def instances(region, **flt):
    reply = ec2(region, 'DescribeInstances', filters(**flt) if flt else None)
    return [instance_record(i) for r in items(reply.get('reservationSet')) for i in items(r.get('instancesSet'))]


def instance(region, instance_id):
    """The instance's record, or None while AWS does not know it (a new id may not show for a moment)."""
    try:
        reply = ec2(region, 'DescribeInstances', numbered('InstanceId', [instance_id]))
    except AwsError as error:
        if error.missing:
            return None
        raise
    found = [instance_record(i) for r in items(reply.get('reservationSet')) for i in items(r.get('instancesSet'))]
    return found[0] if found else None


def find_instances(region, label):
    return sorted(i['id'] for i in instances(region, tag_msokc_label=label, instance_state_name=list(LIVE_STATES)))


def spot_requests(region, **flt):
    reply = ec2(region, 'DescribeSpotInstanceRequests', filters(**flt))
    out = []
    for r in items(reply.get('spotInstanceRequestSet')):
        status = r.get('status') or {}
        out.append(dict(id=r.get('spotInstanceRequestId'), state=r.get('state'), code=status.get('code', ''),
                        message=status.get('message', ''), instance=r.get('instanceId')))
    return out


def failure_text(region, record):
    """Why an instance never ran or stopped: the state reason and the Spot request status, in one line. Saved masked."""
    parts = []
    if record.get('reason_code') or record.get('reason'):
        parts.append('state reason %s: %s' % (record.get('reason_code') or '?', record.get('reason') or '?'))
    if record.get('transition'):
        parts.append('transition: %s' % record['transition'])
    requests = []
    if record.get('spot_request'):
        try:
            requests = spot_requests(region, spot_instance_request_id=record['spot_request'])
        except RuntimeError:
            pass
    for r in requests:
        parts.append('Spot request %s %s, status %s: %s' % (r['id'], r['state'], r['code'], r['message']))
    FAILED[record.get('id')] = dict(instance=dict(record, tags='<omitted>'), spot_requests=requests, state_reason=parts)
    return '; '.join(parts) or 'AWS gave no reason (no state reason, no Spot request status)'


API_ERRORS = {}
BORN = {}
RAN = set()
SEEN = set()
RAN_AT = {}
NOTICE = {}  # instance id -> console time text of a Spot interruption notice
CONSOLE = {}  # instance id -> dict(text, stamp, latest)


def mark_created(instance_id):
    BORN[instance_id] = time.monotonic()
    RAN.discard(instance_id)
    SEEN.discard(instance_id)
    RAN_AT.pop(instance_id, None)
    NOTICE.pop(instance_id, None)


def check_alive(region, instance_id):
    """The instance's record. `pending` is start-up for up to START_STATE_LIMIT seconds; a record that does not show yet
    (EC2 answers InvalidInstanceID.NotFound for a moment after a launch) is "not there yet" for the same bound. `running`
    is noted. `terminated`, `shutting-down`, `stopping` or `stopped`: before the first `running` a failed start (with
    the reason AWS gave), after it VMStopped (with the reason). Five failed reads in a row raise."""
    try:
        record = instance(region, instance_id)
    except RuntimeError as error:
        API_ERRORS[instance_id] = API_ERRORS.get(instance_id, 0) + 1
        if API_ERRORS[instance_id] >= 5:
            raise RuntimeError('The AWS API failed five times in a row: %s' % describe(error)) from None
        return None
    API_ERRORS[instance_id] = 0
    born = BORN.setdefault(instance_id, time.monotonic())
    if record is None:
        if instance_id not in SEEN and time.monotonic() - born <= START_STATE_LIMIT:
            return None
        raise RuntimeError('AWS no longer shows instance %s' % instance_id)
    SEEN.add(instance_id)
    state = record['state']
    if state == 'running':
        RAN.add(instance_id)
        RAN_AT.setdefault(instance_id, time.time())
        return record
    if state in LEFT_STATES:
        why = failure_text(region, record)
        if instance_id in RAN:
            raise VMStopped('The instance left running: %s (%s)' % (state, why))
        raise RuntimeError('The instance went to %s before it ran: %s' % (state, why))
    if time.monotonic() - born > START_STATE_LIMIT:
        raise RuntimeError('The instance did not reach running within %d s (state %s)' % (START_STATE_LIMIT, state))
    return record


def first_record(region, instance_id, pause=5):
    until = time.monotonic() + START_STATE_LIMIT
    while True:
        record = None
        try:
            record = instance(region, instance_id)
        except RuntimeError:
            pass
        if record is not None:
            return check_alive(region, instance_id) or record
        if time.monotonic() >= until:
            raise RuntimeError('AWS does not show the instance it created (within %d s)' % START_STATE_LIMIT)
        time.sleep(pause)


# 5. the console: our way to read the instance without ssh

def console_text(region, instance_id):
    """The instance's console text (GetConsoleOutput with Latest=true, which Nitro instances support; the older call without
    it posts output only after a state change). Empty while AWS has none. EC2 keeps the last 64 KB
    (https://docs.aws.amazon.com/boto3/latest/reference/services/ec2/client/get_console_output.html)."""
    latest = True
    for _ in range(2):
        try:
            reply = ec2(region, 'GetConsoleOutput', dict(InstanceId=instance_id, **({'Latest': 'true'} if latest else {})))
        except AwsError as error:
            if error.missing:
                return ''
            if latest and error.code in ('InvalidParameterValue', 'UnsupportedOperation', 'InvalidParameterCombination'):
                latest = False
                continue
            raise
        out = reply.get('output') or ''
        try:
            text = base64.b64decode(out).decode('utf-8', 'replace') if out else ''
        except ValueError:
            text = ''
        CONSOLE[instance_id] = dict(text=text, stamp=reply.get('timestamp'), latest=latest, read=time.time())
        if 'MSOKC-SPOT-NOTICE' in text and instance_id not in NOTICE:
            NOTICE[instance_id] = time.time()
        return text.replace('\r', '')
    return ''


# 6. prices and money

def ebs_hourly(root_gib):
    return root_gib * EBS_GB_MONTH / HOURS_PER_MONTH


def price_plan(itype, spot_price, max_price, minutes, root_gib, spot=True):
    """What the run costs now and in the worst case. MAX_PRICE is for the whole instance per hour (Spot + root volume +
    public IPv4); the Spot MaxPrice we send is that less the extras, so AWS itself ends the instance above it."""
    extras = ebs_hourly(root_gib) + IPV4_HOURLY
    cap_spot = math.floor((max_price - extras) * 10000) / 10000
    if cap_spot <= 0:
        raise Refused('--max-price $%.2f/h does not even pay for the root volume and the public address ($%.3f/h)'
                      % (max_price, extras))
    if spot_price > cap_spot:
        raise Refused('The Spot price is $%.4f/h now, above the cap $%.4f/h (--max-price $%.2f less $%.3f/h of volume and '
                      'address); try later, another zone or region, or raise --max-price' % (spot_price, cap_spot, max_price, extras))
    life = minutes + GRACE_S / 60 + 1  # to the power-off and the terminate
    return dict(spot=spot_price, extras=extras, hourly=spot_price + extras, cap_spot=cap_spot, worst_hourly=cap_spot + extras,
                worst_cost=(cap_spot + extras) * life / 60, expected_cost=(spot_price + extras) * life / 60)


def spend_line(started, ended, instance_id, itype, kind, rate, where, minutes, cost, purpose, result):
    return '| %s-%s | aws %s | 8× H200 (%s) %s, $%.2f/h (AWS, %s) | %.1f | about $%.2f | %s | %s |' % (
        time.strftime('%H:%M', time.gmtime(started)), time.strftime('%H:%M', time.gmtime(ended)), instance_id, itype, kind,
        rate, where, minutes, cost, purpose.replace('|', '/'), result.replace('|', '/'))


# 7. the instance's start-up text

BOOT_SH = r'''#!/bin/bash
# msokc boot script. cloud-init starts it once, as root. It prints progress and the runner's tagged lines to the serial
# console, which GetConsoleOutput (Latest) returns to our side. Every line is for the console: no ssh, no inbound port.
set -u
. /opt/msokc/settings
SERIAL=/dev/ttyS0; [ -w "$SERIAL" ] || SERIAL=/dev/console
say() { echo "MSOKC-BOOT $(date -u +%H:%M:%S) $*" | tee "$SERIAL" >/dev/null 2>&1 || true; }
say "start; $(uname -r); instance-type $(cat /sys/devices/virtual/dmi/id/product_name 2>/dev/null)"
# the instance powers itself off at the deadline; InstanceInitiatedShutdownBehavior=terminate makes that a terminate.
# (`halt` does not shut down on EC2 and `shutdown -P` does; sysrq is the last resort five minutes later.)
now=$(date +%s); left=$(( DEADLINE - now )); cap=$(( MINUTES * 60 ))
[ "$left" -gt "$cap" ] && left=$cap
[ "$left" -lt 60 ] && left=60
left=$(( left + GRACE ))
systemd-run --unit=msokc-deadline --on-active="${left}s" /bin/bash -c 'docker kill msokc >/dev/null 2>&1; /sbin/shutdown -P now; sleep 300; echo o > /proc/sysrq-trigger' \
  >/dev/null 2>&1 || { nohup setsid bash -c "sleep $left; /sbin/shutdown -P now; sleep 300; echo o > /proc/sysrq-trigger" >/dev/null 2>&1 & }
say "power-off timer set for ${left}s"
# the Spot interruption notice (two minutes' warning) appears in the instance metadata; say so on the console
( while sleep 5; do
    T=$(curl -s -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
    A=$(curl -s -m 2 -H "X-aws-ec2-metadata-token: $T" -w '%{http_code}' -o /tmp/spot.json http://169.254.169.254/latest/meta-data/spot/instance-action)
    if [ "$A" = 200 ]; then for i in 1 2 3 4 5 6 7 8 9 10 11 12; do echo "MSOKC-SPOT-NOTICE $(tr -d '\n ' </tmp/spot.json)" | tee "$SERIAL" >/dev/null 2>&1; sleep 10; done; break; fi
  done ) >/dev/null 2>&1 &
# the NVMe instance store: not formatted, not mounted (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/add-instance-store-volumes.html).
# All devices become one RAID 0 volume (speed; the data is disposable and the instance ends with the job) mounted at /workspace.
DEVS=$(lsblk -dpno NAME,MODEL 2>/dev/null | awk '/Instance Storage/ {print $1}' | sort)
N=$(echo "$DEVS" | grep -c .)
say "instance store devices: $N (expected $EXPECT_DISKS)"
[ "$N" -lt "$EXPECT_DISKS" ] && say "ERROR: fewer instance store devices than expected"
for d in $DEVS; do   # the AMI may have mounted or joined them already (it names /opt/dlami/nvme): take them back
  b=$(basename "$d")
  for h in /sys/block/$b/holders/*; do [ -e "$h" ] || continue; hn=/dev/$(basename "$h"); umount -R "$hn" >/dev/null 2>&1; mdadm --stop "$hn" >/dev/null 2>&1; done
  umount -R "$d" >/dev/null 2>&1; wipefs -a "$d" >/dev/null 2>&1
done
mkdir -p /workspace
DEV=""
if [ "$N" -gt 1 ]; then
  command -v mdadm >/dev/null 2>&1 || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq mdadm; }
  yes | mdadm --create /dev/md/msokc --level=0 --raid-devices="$N" --chunk=512 --run --force $DEVS >/dev/null 2>&1 && DEV=/dev/md/msokc || say "ERROR: mdadm could not join the devices"
  [ -z "$DEV" ] && DEV=$(echo "$DEVS" | head -1)
elif [ "$N" = 1 ]; then DEV=$DEVS
fi
if [ -n "$DEV" ]; then
  { mkfs.xfs -f -q "$DEV" || mkfs.ext4 -F -q -m 0 -E lazy_itable_init=1,lazy_journal_init=1,nodiscard "$DEV"; } >/dev/null 2>&1 \
    && mount -o noatime "$DEV" /workspace && say "workspace on $DEV: $(df -h /workspace | tail -1 | tr -s ' ')" || say "ERROR: workspace did not mount"
else
  say "no instance store: /workspace stays on the root volume"
fi
mkdir -p /workspace/job /workspace/docker /workspace/containerd
dd if=/dev/zero of=/workspace/.w bs=1M count=4096 oflag=direct 2> /tmp/dd.txt; say "workspace write: $(tail -1 /tmp/dd.txt | sed 's/.*, //')"; rm -f /workspace/.w
# Docker keeps images and layers on the workspace: bind mounts work for the classic store and the containerd store alike
command -v docker >/dev/null 2>&1 || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io; }
systemctl stop docker docker.socket containerd >/dev/null 2>&1
mkdir -p /var/lib/docker /var/lib/containerd
mount --bind /workspace/docker /var/lib/docker; mount --bind /workspace/containerd /var/lib/containerd
systemctl start containerd docker.socket docker
docker info 2>/dev/null | grep -qi nvidia || { nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1; systemctl restart docker; }
systemctl list-unit-files 2>/dev/null | grep -q '^nvidia-fabricmanager' && systemctl start nvidia-fabricmanager >/dev/null 2>&1
say "docker $(docker --version 2>/dev/null | cut -d' ' -f3 | tr -d ,); GPUs: $(nvidia-smi -L 2>/dev/null | wc -l); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1); /dev/shm: $(df -h /dev/shm | tail -1 | tr -s ' ' | cut -d' ' -f2)"
tar -xJf /opt/msokc/runners.tar.xz -C /workspace/job || say "ERROR: runners did not unpack"
if [ "$MODE" = host ]; then   # the probe: the runner and the job run on the host
  say "runner starting on the host"
  cd /workspace/job && set -a && . /opt/msokc/env && set +a && python3 vast_runner.py 2>&1 | grep --line-buffered '^MSOKC-' | tee "$SERIAL" >/dev/null
  exit 0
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

PROBE_CMD = r'''F="$JOB_OUT/probe.txt"
{
echo "gpus: $(nvidia-smi -L 2>&1 | head -3 | tr '\n' ';')"
echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1 | head -1)"
echo "docker: $(docker --version 2>&1)"
echo "docker with a GPU: $(docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L 2>&1 | head -3 | tr '\n' ';')"
echo "workspace: $(df -h /workspace | tail -1 | tr -s ' ')"
echo "instance store devices: $(lsblk -dpno NAME,MODEL | grep -c 'Instance Storage')"
echo "write: $(dd if=/dev/zero of=/workspace/p.bin bs=1M count=2048 oflag=direct 2>&1 | tail -1 | sed 's/.*, //')"; rm -f /workspace/p.bin
net() { curl -s -o /dev/null -m 15 -w '%{http_code}' "$1" 2>/dev/null; }
echo "reach: github $(net https://github.com) hub $(net https://registry-1.docker.io/v2/) hf $(net https://huggingface.co) trycloudflare $(net https://trycloudflare.com)"
echo "download_Bps: $(curl -sL -o /dev/null -m 60 -w '%{speed_download}' https://github.com/cloudflare/cloudflared/releases/download/2025.8.0/cloudflared-linux-amd64 2>/dev/null)"
echo "imds without a token (IMDSv2 only should answer 401): $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://169.254.169.254/latest/meta-data/)"
echo "user-data bytes: $(wc -c < /var/lib/cloud/instance/user-data.txt 2>/dev/null)"
echo "console device: $(ls -l /dev/ttyS0 2>&1 | cut -c1-60)"
} > "$F" 2>&1
cat "$F"
'''


def runners_tar():
    """tar.xz of the two runner files, with comments and docstrings removed (EC2 allows 16 KB of user-data; the AST is the
    same: a test compares them)."""
    return ps.runners_tar((BATCH_RUNNER, VAST_RUNNER), strip=True)


def instance_env(bundle, digest, command, secret, deadline, minutes, margin, count, upload_bytes=0, hf=''):
    env = [(k, v) for k, v in bp.pod_env(bundle, digest, command, secret, deadline, minutes, margin, (), upload_bytes)
           if k != 'MSOKC_RUNNER']
    env += [('MSOKC_BIND', '127.0.0.1'), ('MSOKC_TOPO', '1' if count > 1 else '0')]
    if hf:
        env.append(('HF_TOKEN', hf))
    return env


def files_for(env, image, deadline, minutes, mode='container', disks=8, pad=0):
    settings = 'IMAGE=%s\nDEADLINE=%d\nMINUTES=%g\nGRACE=%d\nMODE=%s\nEXPECT_DISKS=%d\n' % (image, deadline, minutes, GRACE_S,
                                                                                             mode, disks)
    files = [dict(path='/opt/msokc/boot.sh', perms='0700', content=BOOT_SH),
             dict(path='/opt/msokc/settings', perms='0600', content=settings),
             dict(path='/opt/msokc/env', perms='0600', content=''.join('%s=%s\n' % (k, v) for k, v in env)),
             dict(path='/opt/msokc/runners.tar.xz', perms='0600', content=base64.b64encode(runners_tar()).decode(), b64=True)]
    if pad:
        files.append(dict(path='/opt/msokc/pad', perms='0600', content=pad_text(pad)))
    return files


def pad_text(n):
    """About N bytes of text that gzip cannot shrink (tests of the size limit): base64 of a hash chain."""
    raw, block = b'', b'pad'
    while len(raw) < n:
        block = hashlib.sha256(block).digest()
        raw += block
    return base64.b64encode(raw[:n]).decode()


render = ps.render


def user_data_bytes(text):
    """The user-data as sent: the cloud-config gzipped (cloud-init reads gzip: https://cloudinit.readthedocs.io/en/latest/
    explanation/format.html). The limit counts these raw bytes, before base64."""
    return gzip.compress(text.encode(), compresslevel=9, mtime=0)


def check_userdata_size(raw):
    if len(raw) > USERDATA_LIMIT:
        raise Refused('The gzipped user-data would be %d bytes; EC2 accepts at most %d (raw, before base64). Bundle less '
                      'with --path, or send big files with --upload.' % (len(raw), USERDATA_LIMIT))


# 8. delete

def open_spot_requests(region, instance_id, label=None):
    mine = {r['id']: r for r in spot_requests(region, instance_id=instance_id)}
    if label:
        mine.update({r['id']: r for r in spot_requests(region, tag_msokc_label=label)})
    return [r for r in mine.values() if r['state'] in ('open', 'active')]


def delete_leftovers(region, label):
    """Volumes and network interfaces tagged with LABEL that outlived the instance: delete them; return what remains."""
    left = []
    for v in items(ec2(region, 'DescribeVolumes', filters(tag_msokc_label=label)).get('volumeSet')):
        if v.get('status') in ('deleting', 'deleted'):
            continue
        if v.get('status') == 'available':
            try:
                ec2(region, 'DeleteVolume', dict(VolumeId=v['volumeId']))
            except AwsError:
                pass  # the next look shows whether it went
        left.append(('volume', v.get('volumeId'), v.get('status')))
    for n in items(ec2(region, 'DescribeNetworkInterfaces', filters(tag_msokc_label=label)).get('networkInterfaceSet')):
        if n.get('status') == 'available':
            try:
                ec2(region, 'DeleteNetworkInterface', dict(NetworkInterfaceId=n['networkInterfaceId']))
            except AwsError:
                pass
        left.append(('network interface', n.get('networkInterfaceId'), n.get('status')))
    return left


def destroy_and_verify(region, instance_id, label=None, secret=None):
    """Terminate, then check: the instance is terminated (or unknown), no Spot request of it is open or active, no tagged
    volume or network interface is left. True only when AWS shows none of them and the tunnel is silent."""
    say('terminating instance %s in %s' % (instance_id, region))
    until = time.monotonic() + GONE_LIMIT
    while True:
        try:
            try:
                ec2(region, 'TerminateInstances', numbered('InstanceId', [instance_id]))
            except AwsError as error:
                if not error.missing:
                    raise
            record = instance(region, instance_id)
            if record is None or record['state'] == 'terminated':
                break
        except RuntimeError as error:
            say('terminate check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: AWS still shows instance %s' % instance_id)
            return False
        time.sleep(GONE_EVERY)
    while True:  # a one-time request closes with its instance; cancel any that stays, and look again
        try:
            live = open_spot_requests(region, instance_id, label)
            if not live:
                break
            ec2(region, 'CancelSpotInstanceRequests', numbered('SpotInstanceRequestId', [r['id'] for r in live]))
        except RuntimeError as error:
            say('Spot request check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: a Spot request of %s is still open' % instance_id)
            return False
        time.sleep(GONE_EVERY)
    leftover = []
    while True:  # the root volume and the network interface go with the instance; wait for that, delete what stays
        try:
            leftover = delete_leftovers(region, label) if label else []
            if not leftover:
                break
        except RuntimeError as error:
            say('volume check failed: %s' % describe(error))
        if time.monotonic() >= until:
            say('DELETE NOT CONFIRMED: left behind: %s' % ', '.join('%s %s (%s)' % x for x in leftover))
            return False
        time.sleep(GONE_EVERY)
    if secret and instance_id in vp.TUNNELS:
        stop = time.monotonic() + GONE_LIMIT
        while bp.proxy_get(instance_id, '/status', secret, timeout=15)[0]:
            if time.monotonic() >= stop:
                say('DELETE NOT CONFIRMED: AWS shows the instance terminated, but its runner still answers')
                return False
            time.sleep(GONE_EVERY)
    say('delete verified: instance terminated, no open Spot request, no volume, no network interface%s'
        % (', and the tunnel no longer answers' if secret and instance_id in vp.TUNNELS else ''))
    return True


def destroy_found(region, label, error):
    """After a RunInstances call with no clear reply: terminate and verify any instance tagged LABEL."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            found = set(find_instances(region, label))
            time.sleep(RECHECK_SECONDS)
            found |= set(find_instances(region, label))
        except RuntimeError as lookup:
            say('ERROR: the launch failed (%s) and the instance list could not be read (%s). Check the account (%s) for '
                'an instance named %s now.' % (describe(error), describe(lookup), region, label))
            return 3
        if not found:
            say('AWS created no instance: %s' % describe(error))
            return 4
        say('the launch reply was unclear (%s); terminating %s, found by tag' % (describe(error), sorted(found)))
        return 1 if all([destroy_and_verify(region, i, label) for i in sorted(found)]) else 3
    finally:
        signal.signal(signal.SIGINT, previous)


# 9. the guard on this machine

def arm_guard(region, instance_id, deadline, records, label=''):
    return ps.arm_guard(HERE / 'aws_pod.py', instance_id, records,
                        ['--region', region, '--deadline-epoch', repr(deadline), '--label', label])


def guard_pids(instance_id):
    return ps.guard_pids('aws_pod.py', instance_id)


def retire_guards(instance_id, guard=None):
    ps.retire_guards('aws_pod.py', instance_id, guard)


def cmd_guard(a, sleep=time.sleep, mono=time.monotonic, rounds=90):
    if not INSTANCE_FORM.fullmatch(a.instance_id):
        raise Refused('An instance id is i-...')
    if not REGION_FORM.fullmatch(a.region):
        raise Refused('--region is a region name such as eu-north-1')
    deadline = float(a.deadline_epoch)
    remaining = deadline - time.time()
    if not math.isfinite(deadline) or remaining > GUARD_MAX_SECONDS:
        raise Refused('The deadline must be finite and at most %d seconds ahead' % GUARD_MAX_SECONDS)
    credentials()
    at = mono() + max(0.0, remaining)
    evidence = Path(a.evidence)
    state = dict(state='armed', instance_id=a.instance_id, pid=os.getpid(), deadline_epoch=deadline)
    vp.write_evidence(evidence, state)
    while mono() < at:
        sleep(min(30.0, max(0.05, at - mono())))
    for attempt in range(rounds):
        try:
            try:
                ec2(a.region, 'TerminateInstances', numbered('InstanceId', [a.instance_id]))
            except AwsError as error:
                if not error.missing:
                    raise
            record = instance(a.region, a.instance_id)
            if record is None or record['state'] == 'terminated':
                for r in open_spot_requests(a.region, a.instance_id, a.label or None):
                    ec2(a.region, 'CancelSpotInstanceRequests', numbered('SpotInstanceRequestId', [r['id']]))
                vp.write_evidence(evidence, dict(state, state='destroyed', attempts=attempt + 1, at=time.time()))
                return 0
        except RuntimeError as error:
            state['last_error'] = describe(error)[:200]
        vp.write_evidence(evidence, dict(state, state='destroying', attempts=attempt + 1))
        sleep(20)
    vp.write_evidence(evidence, dict(state, state='failed', attempts=rounds))
    return 3


# 10. the shared loops, told about AWS

class AwsCloud(ps.Cloud):
    name = 'AWS'
    provider = PROVIDER
    log_name = 'console output'
    no_credential_text = ('the instance holds no AWS credential: this tool and the guard terminate it, and it shuts itself '
                          'down at the deadline')
    stop_reason = ('AWS took back the Spot capacity, or the instance was stopped or terminated some other way; the reason AWS '
                   'gave is in the error line above')
    poll = property(lambda self: POLL_SECONDS)
    api_every = property(lambda self: API_EVERY)
    log_every = property(lambda self: LOG_EVERY)
    start_limit = property(lambda self: START_LIMIT)
    lost_limit = property(lambda self: LOST_LIMIT)

    def __init__(self, region, instance_id=''):
        self.region = region
        self._id = instance_id
        self.notice_handled = set()

    def check_alive(self, instance_id):
        record = check_alive(self.region, instance_id)
        if record is not None and record['state'] == 'running':
            try:
                console_text(self.region, instance_id)  # keeps NOTICE current while the job runs
            except RuntimeError:
                pass
        return record

    def tunnel_lines(self, since):
        return console_text(self.region, self._id)

    def file_lines(self, since):
        return console_text(self.region, self._id)

    def destroy(self, rec, secret):
        return destroy_and_verify(rec['region'], rec['id'], rec['label'], secret)

    def failed_operation(self, rec):
        return FAILED.get(rec['id'])

    def ran_at(self, rec):
        return RAN_AT.get(rec['id'], rec['created_epoch'])

    def watch(self, rec):
        def watch():
            if rec['id'] in NOTICE and rec['id'] not in self.notice_handled:
                self.notice_handled.add(rec['id'])
                say('SPOT INTERRUPTION NOTICE: AWS will take the instance back within two minutes; copying what the job has '
                    'written so far')
                if self.syncer is not None:
                    threading.Thread(target=self.syncer.tick, daemon=True).start()
        return watch

    def spend_line(self, rec, ended, minutes_up, spent, result):
        return spend_line(rec['created_epoch'], ended, rec['id'], rec.get('type', '?'), rec.get('kind', '?'),
                          rec['rate_per_hour'], rec.get('where', '?'), minutes_up, spent,
                          rec.get('purpose') or 'batch job', result)

    def cost_note_text(self, spent, rate, minutes_up):
        return ('cost so far: about $%.2f ($%.3f/h for %.1f minutes, creation to verified delete; EC2 bills per second from '
                'running, so this errs high; the Spot price can move) [est]' % (spent, rate, minutes_up))

    def retire_guards(self, instance_id, guard=None):
        retire_guards(instance_id, guard)



def conclude(rec, arm, prepare, upload_cb, stop_by, fresh=False):
    return ps.conclude(AwsCloud(rec['region'], rec['id']), rec, arm, prepare, upload_cb, stop_by, fresh)


# 11. choosing the place

def choose_places(itype, prices, region=None, zone=None, max_cost_spot=None, regions_tried=3, minutes=75, use_api=None):
    """Candidates [(region, zone, spot price, score, note)] cheapest first. With no credential only the feed's region prices
    are known and the zone is None. With one, each region is read (offerings, zone prices, scores, quota) and the zones that
    cannot be used are named in NOTES. Zones with a score under MIN_SCORE_OK go after the rest."""
    rows = feed_rows(prices, itype)
    if region:
        rows = [r for r in rows if r[0] == region] or [(region, None)]
    elif max_cost_spot is not None:
        rows = [r for r in rows if r[1] is not None and r[1] <= max_cost_spot]
    keyed = have_credentials() if use_api is None else use_api
    enabled = enabled_regions() if keyed else None
    notes, places = [], []
    usable = []
    for r, p in rows:
        if (r in enabled) if enabled is not None else (r not in OPT_IN_REGIONS):
            usable.append((r, p))
        else:
            notes.append('%s: not enabled for the account (Account, AWS Regions, Enable it); left out' % r if enabled is not None else
                         '%s: opt-in region, off unless the account enabled it; left out' % r)
    rows = usable[:regions_tried if not region else 1]
    if not keyed:
        return [(r, zone, p, None) for r, p in rows], notes + ['no credential: zones, scores and quota not read']
    vcpus = (TYPES.get(itype) or PROBE_TYPES[itype])['vcpus']
    for reg, feed_price in rows:
        try:
            offers = zone_offers(reg, itype)
            if not offers:
                notes.append('%s: no zone offers %s' % (reg, itype))
                continue
            now_prices = zone_prices(reg, itype)
            try:
                scores = placement_scores(reg, itype)
            except RuntimeError as error:
                scores = {}
                notes.append('%s: placement score not read (%s)' % (reg, describe(error)[:90]))
            quota_notes_, problems = quota_notes(reg, vcpus, True, 'p' if itype.startswith('p') else 'g')
            notes += quota_notes_
            if problems:
                notes += ['%s: skipped: %s' % (reg, p) for p in problems]
                continue
        except RuntimeError as error:
            notes.append('%s: skipped: %s' % (reg, describe(error)[:200]))
            continue
        for z, zid in sorted(offers.items()):
            if zone and z != zone:
                continue
            price = now_prices.get(z)
            if price is None:
                notes.append('%s: no Spot price in the last hour for %s' % (reg, z))
                continue
            places.append((reg, z, price, scores.get(zid)))
    places.sort(key=lambda p: (p[3] is not None and p[3] < MIN_SCORE_OK, p[2], p[0], p[1]))
    return places, notes


# 12. commands

def planned_calls(region, label, params, spot, have_key):
    shown = json.loads(json.dumps(params))
    shown['UserData'] = '<base64 of the gzipped cloud-config printed below>'
    host = 'https://ec2.%s.amazonaws.com/' % region
    calls = []
    if have_key:
        calls.append(('-', '(signature)', 'every call carries an AWS Signature Version 4 header made from the key; no call is '
                                           'printed with it'))
    else:
        calls.append(('-', '(no key set)', 'would sign every call with AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY'))
    calls += [('GET', FEED_URL, 'no login: Spot prices of every region'),
              ('POST', 'https://servicequotas.%s.amazonaws.com/  ListServiceQuotas {ServiceCode: ec2}' % region,
               'the P Spot quota must show 192 vCPU or more'),
              ('POST', host + '  Action=DescribeInstanceTypeOfferings LocationType=availability-zone Filter instance-type', None),
              ('POST', host + '  Action=DescribeAvailabilityZones', None),
              ('POST', host + '  Action=DescribeSpotPriceHistory InstanceType.1 ProductDescription.1=Linux/UNIX', 'price per zone'),
              ('POST', host + '  Action=GetSpotPlacementScores TargetCapacity=1 SingleAvailabilityZone=true', 'a hint, never a refusal'),
              ('POST', 'https://ssm.%s.amazonaws.com/  GetParameter {Name: %s}' % (region, AMI_PARAM), 'the newest DLAMI id'),
              ('POST', host + '  Action=DescribeImages ImageId.1=<ami>', 'root device and size'),
              ('POST', host + '  Action=DescribeSubnets Filter availability-zone, default-for-az', None),
              ('POST', host + '  Action=DescribeInstances Filter tag:msokc-label=%s' % label, 'no instance of that name may exist'),
              ('POST', host + '  Action=RunInstances', shown),
              ('POST', host + '  Action=DescribeInstances InstanceId.1=<id>', 'every %d s until running and after' % API_EVERY),
              ('POST', host + '  Action=GetConsoleOutput InstanceId=<id> Latest=true', 'the console: tunnel address and Spot notice, '
                                                                                         'every %d s' % LOG_EVERY),
              ('POST', 'https://<words>.trycloudflare.com/status', 'through the tunnel, with the job secret'),
              ('PUT', 'https://<words>.trycloudflare.com/upload/<file>', 'only with --upload'),
              ('GET', 'https://<words>.trycloudflare.com/files', 'results, each with a SHA-256 check'),
              ('POST', host + '  Action=TerminateInstances InstanceId.1=<id>', 'then repeated until it is terminated'),
              ('POST', host + '  Action=DescribeSpotInstanceRequests Filter instance-id', 'none may stay open or active; '
                                                                                         'CancelSpotInstanceRequests if one does'),
              ('POST', host + '  Action=DescribeVolumes / DescribeNetworkInterfaces Filter tag:msokc-label', 'none may remain; delete any that does')]
    return calls


def read_run_args(a, probe):
    if probe:
        itype, spec = a.probe_type, PROBE_TYPES[a.probe_type]
        gpu, count = spec['gpu'], 1
        bp.GPUS.setdefault(gpu, PROBE_GPU_NAMES[gpu])  # nvidia-smi's name, so the runner's GPU check can pass
        minutes, cmd = a.minutes, PROBE_CMD
        max_price = a.max_price if a.max_price is not None else 1.5
        max_cost = a.max_cost if a.max_cost is not None else 1.0
        mode, disks, vcpus = 'host', spec['disks'], spec['vcpus']
        image = bp.IMAGES['digest']
        prefix = LABEL_PREFIX + 'probe-'
        spot = not a.on_demand
    else:
        itype, gpu, count = a.type, 'h200', TYPES[a.type]['gpus']
        minutes, cmd = a.minutes, a.cmd
        max_price = a.max_price if a.max_price is not None else DEFAULT_MAX_PRICE
        max_cost = a.max_cost if a.max_cost is not None else DEFAULT_MAX_COST
        mode, disks, vcpus = 'container', TYPES[a.type]['disks'], TYPES[a.type]['vcpus']
        image = bp.IMAGES[a.image]
        prefix = LABEL_PREFIX
        spot = True
    if not MIN_MINUTES <= minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (MIN_MINUTES, MAX_MINUTES))
    if not cmd.strip() or len(cmd) > 8000 or '\x00' in cmd:
        raise Refused('--cmd must be a non-empty command under 8,000 characters')
    for name, value in (('--max-price', max_price), ('--max-cost', max_cost)):
        if not math.isfinite(value) or value <= 0:
            raise Refused('%s must be a positive number of dollars' % name)
    if a.region and not REGION_FORM.fullmatch(a.region):
        raise Refused('--region is a region name such as eu-north-1')
    if a.zone and not ZONE_FORM.fullmatch(a.zone):
        raise Refused('--zone is a zone name such as eu-north-1a')
    root_gib = a.root_gib or DEFAULT_ROOT_GIB
    if not 30 <= root_gib <= 2000:
        raise Refused('--root-gib must be between 30 and 2000')
    return dict(itype=itype, gpu=gpu, count=count, minutes=minutes, cmd=cmd, max_price=max_price, max_cost=max_cost,
                mode=mode, disks=disks, vcpus=vcpus, image=image, prefix=prefix, spot=spot, root_gib=root_gib, probe=probe)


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


def check_my_secrets(root, files):
    ps.check_secret_values(root, files, (os.environ.get('HF_TOKEN', ''), os.environ.get('AWS_SECRET_ACCESS_KEY', ''),
                                         os.environ.get('AWS_SESSION_TOKEN', '')), (b'AWS_SECRET_ACCESS_KEY',))


def read_uploads(a, files):
    return ps.read_uploads(a, files, REPO, check_my_secrets)


def launch(a, probe=False):
    """`run` and `probe`: one job on a fresh instance. Returns the exit code."""
    s = read_run_args(a, probe)
    itype, minutes = s['itype'], s['minutes']
    out = Path(a.out).absolute() if getattr(a, 'out', None) else None
    if out is not None and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)
    key_set = have_credentials()
    if key_set or not a.dry_run:
        try:
            credentials()  # a missing or malformed key refuses here, before anything is built
        except Refused:
            if not a.dry_run:
                raise
            key_set = False  # a dry run goes on without a usable key and says so
    hf = hf_token(getattr(a, 'require_hf_token', False)) if not probe else ''
    files = bp.repo_files(REPO, a.path) if getattr(a, 'path', None) else []
    bp.check_secrets(REPO, files)
    check_my_secrets(REPO, files)
    bundle, digest = bp.build_bundle(REPO, files)
    uploads, ignored = read_uploads(a, files) if not probe else ([], [])
    upload_bytes = sum(len(d) for _, d, _ in uploads)
    secret = secrets.token_hex(32)
    bp.SECRETS.append(secret)
    margin = int(min(300, max(60, minutes * 12)))
    label = s['prefix'] + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '-' + secrets.token_hex(2)
    sync_every = ps.sync_every_for(getattr(a, 'sync_every', None), minutes) if not probe else 0
    if sync_every and not ps.SYNC_MIN_EVERY <= sync_every <= 3600:
        raise Refused('--sync-every is 0 (off) or %d to 3600 seconds' % ps.SYNC_MIN_EVERY)
    sync_max_mb = getattr(a, 'sync_max_mb', 64)
    if sync_max_mb < 1:
        raise Refused('--sync-max-mb must be at least 1')

    deadline = time.time() + minutes * 60  # the size check comes before any call to AWS
    env = instance_env(bundle, digest, s['cmd'], secret, deadline, minutes, margin, s['count'], upload_bytes, hf)
    text = render(files_for(env, s['image'], deadline, minutes, s['mode'], s['disks'], getattr(a, 'pad', 0)))
    raw = user_data_bytes(text)
    say('bundle: %d files, %d bytes tar.xz, sha256 %s; user-data %d bytes gzipped from %d characters (EC2 accepts %d)'
        % (len(files), len(bundle), digest[:12], len(raw), len(text), USERDATA_LIMIT))
    check_userdata_size(raw)

    prices = {}
    try:
        prices = spot_feed()
    except RuntimeError as error:
        if s['spot']:
            raise Refused('Cannot read the Spot feed: %s' % describe(error)) from None
    region = a.region
    if s['spot']:
        places, notes = choose_places(itype, prices, region, a.zone, None, getattr(a, 'regions', 3), minutes, use_api=key_set)
    else:  # the probe on demand: any zone of the region that offers the type (the price is AWS's list price, a few cents)
        region = region or (feed_rows(prices, itype)[0][0] if prices and feed_rows(prices, itype) else 'eu-north-1')
        zones = sorted(zone_offers(region, itype)) if key_set else [None]
        places, notes = [(region, z, 0.0, None) for z in zones if not a.zone or z == a.zone], []
    if not places:
        raise Refused('No place to run %s: %s' % (itype, '; '.join(notes) or 'the feed lists none'))
    for note in notes:
        say(note)
    root_gib = s['root_gib']
    if s['spot']:
        cap_spot = math.floor((s['max_price'] - ebs_hourly(root_gib) - IPV4_HOURLY) * 10000) / 10000
        within = [p for p in places if p[2] <= cap_spot]
        if not within:  # the standard refusal, for the cheapest zone
            price_plan(itype, min(p[2] for p in places), s['max_price'], minutes, root_gib)
        if len(within) < len(places):
            notes_ = 'left out %d place(s) above the cap $%.4f/h' % (len(places) - len(within), cap_spot)
            say(notes_)
        places = within
    first = places[0]
    price_now = first[2]  # with no key this is the feed's price for the region (a dry run only)
    plan_prices = price_plan(itype, price_now, s['max_price'], minutes, root_gib, s['spot']) if s['spot'] else dict(
        spot=0.0, extras=ebs_hourly(root_gib) + IPV4_HOURLY, hourly=0.0, cap_spot=0.0, worst_hourly=0.0, worst_cost=0.0,
        expected_cost=0.0)
    if not s['spot']:
        plan_prices['hourly'] = plan_prices['worst_hourly'] = plan_prices['extras']  # on demand: priced by AWS; probe only
    refusal = None
    if plan_prices['worst_cost'] > s['max_cost'] and s['spot']:
        refusal = ('the worst case $%.2f (cap $%.4f/h + $%.3f/h extras for %g minutes and the shut-down grace) is above '
                   '--max-cost $%.2f' % (plan_prices['worst_cost'], plan_prices['cap_spot'], plan_prices['extras'], minutes, s['max_cost']))
        if not a.dry_run:
            raise Refused('Refused: ' + refusal + '. Lower --max-price or --minutes, or raise --max-cost.')
    say('%s %s in %s%s at $%.2f/h now (worst case $%.2f/h); %g minutes cost about $%.2f, at most $%.2f (--max-cost $%.2f)%s'
        % ('Spot' if s['spot'] else 'On-demand', itype, first[0], ' zone ' + first[1] if first[1] else '',
           plan_prices['hourly'], plan_prices['worst_hourly'], minutes, plan_prices['expected_cost'],
           plan_prices['worst_cost'], s['max_cost'], '' if not refusal else '; REFUSED in a real run'))
    say(ps.protection_text(sync_every, sync_max_mb) if sync_every else
        'sync off: nothing reaches --out until the job ends; an instance stopped before then takes all its results with it')
    plan = dict(label=label, region=first[0], zone=first[1], type=itype, kind='spot' if s['spot'] else 'on-demand',
                minutes=minutes, margin_s=margin, command=s['cmd'] if not probe else '<probe: %d characters>' % len(PROBE_CMD),
                image=s['image'] if not probe else '(host runner, no image)', root_gib=root_gib, files=files,
                bundle_bytes=len(bundle), bundle_sha256=digest, user_data_bytes=len(raw), user_data_chars=len(text),
                uploads=[dict(path=r, size=len(d), sha256=h) for r, d, h in uploads], sync_every_s=sync_every,
                sync_max_mb=sync_max_mb, hf_token_passed=bool(hf), prices=plan_prices, max_price=s['max_price'],
                max_cost=s['max_cost'], candidates=[dict(region=r, zone=z, price=p, score=sc) for r, z, p, sc in places[:6]],
                refused=refusal,
                repo_commit=subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                           text=True).stdout.strip())
    if a.dry_run:
        return dry_run(a, s, plan, places, key_set, label, env, deadline, files_for, refusal)
    return real_run(a, s, plan, places, label, env, bundle, digest, secret, margin, deadline, files, uploads, ignored,
                    sync_every, sync_max_mb, hf, out, probe, upload_bytes)


def dry_run(a, s, plan, places, key_set, label, env, deadline, files_for_, refusal):
    first = places[0]
    region = first[0]
    ami, root = '<AMI of %s, read at run time>' % region, '/dev/sda1'
    subnet = '<default subnet of %s>' % (first[1] or 'the zone')
    shown = run_params(label, s['itype'], ami, root, s['root_gib'], subnet, '<base64>',
                       plan['prices']['cap_spot'] if s['spot'] else None, s['spot'])
    print(mask(json.dumps(dict(plan, dry_run=True), indent=2)))
    print('\nAPI calls `run` would make, in order:')
    ps.print_calls(planned_calls(region, label, shown, s['spot'], key_set))
    text = render(files_for_(env, s['image'], deadline, a.minutes, s['mode'], s['disks'], getattr(a, 'pad', 0)), redact=True)
    print('\nThe instance gets the cloud-config below, gzipped. Secrets and long values are hidden here; the real text holds '
          'them.\nUser-data is readable by the account owner (console, API) and by everything on the instance (the file '
          '/var/lib/cloud/instance/user-data.txt; the metadata service answers only IMDSv2 requests that stay on the host: '
          'hop limit 1).\n---')
    print(mask(text))
    return 2 if refusal else 0


def real_run(a, s, plan, places, label, env, bundle, digest, secret, margin, deadline, files, uploads, ignored, sync_every,
             sync_max_mb, hf, out, probe, upload_bytes):
    itype, minutes = s['itype'], s['minutes']
    if probe and out is None:
        out = Path(a.out).absolute() if getattr(a, 'out', None) else Path(os.environ.get('TMPDIR', '/tmp')) / (label + '-out')
    records = out / RECORDS
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'plan.json', plan)
    tries = getattr(a, 'tries', 3)
    created = None
    last_error = None
    for region, zone, price, score in places[:max(1, tries)]:
        if zone is None:
            raise Refused('The credential is set but no zone was read for %s; run `price --zones` to see why' % region)
        try:
            try:
                prices_now = price_plan(itype, price, s['max_price'], minutes, s['root_gib'], s['spot']) if s['spot'] else plan['prices']
            except Refused as refused:
                say('skipping %s: %s' % (zone, refused))
                continue
            ami, root, snapshot_gib = find_ami(region, getattr(a, 'ami', None))
            subnet = default_subnet(region, zone, getattr(a, 'subnet_id', None))
            if find_instances(region, label):
                raise Refused('An instance tagged %s exists already' % label)
            root_gib = max(s['root_gib'], snapshot_gib)
            deadline = time.time() + minutes * 60  # from the moment of the create call
            env2 = instance_env(bundle, digest, s['cmd'], secret, deadline, minutes, margin, s['count'], upload_bytes, hf)
            raw = user_data_bytes(render(files_for(env2, s['image'], deadline, minutes, s['mode'], s['disks'], getattr(a, 'pad', 0))))
            check_userdata_size(raw)
            params = run_params(label, itype, ami, root, root_gib, subnet, base64.b64encode(raw).decode(),
                                prices_now['cap_spot'] if s['spot'] else None, s['spot'], zone)
            say('RunInstances %s in %s (%s) at $%.4f/h%s' % (itype, region, zone, price, '' if score is None else ', placement score %d' % score))
            created_at = time.time()
            reply = ec2(region, 'RunInstances', params)
            found = items(reply.get('instancesSet'))
            instance_id = found[0].get('instanceId') if found else None
            if not isinstance(instance_id, str) or not INSTANCE_FORM.fullmatch(instance_id):
                raise RuntimeError('The RunInstances reply had no instance id')
            mark_created(instance_id)
            created = (region, zone, instance_id, prices_now, created_at, deadline)
            break
        except AwsError as error:
            last_error = error
            FAILED[label] = error.saved()
            bp.write_record(records, 'failed_start.json', dict(error.saved(), zone=zone, type=itype))
            extra = decode_authorization(region, error) if error.code == 'UnauthorizedOperation' else ''
            say('RunInstances refused in %s (%s): %s%s%s' % (region, zone, error, '; ' + hint_for(error.code) if hint_for(error.code) else '',
                                                           '; decoded: ' + extra if extra else ''))
            if error.code in CAPACITY_CODES or error.code == 'InsufficientInstanceCapacity':
                continue  # the next zone may have capacity
            return 4 if find_instances_safe(region, label) == [] else destroy_found(region, label, error)
        except Refused:
            raise
        except BaseException as error:  # a lost reply or Ctrl-C: look for an instance by tag anyway
            return destroy_found(region, label, error)
    if created is None:
        say('AWS created no instance: %s' % (describe(last_error) if last_error else 'no zone was tried'))
        return 4
    region, zone, instance_id, prices_now, created_at, deadline = created
    rec = dict(provider=PROVIDER, id=instance_id, label=label, secret=secret, out=str(out), deadline_epoch=deadline,
               gpu=s['gpu'], count=s['count'], rate_per_hour=prices_now['hourly'] if s['spot'] else prices_now['extras'],
               once=0.0, created_epoch=created_at, purpose=getattr(a, 'purpose', None) or ('probe' if probe else s['cmd'][:60]),
               spend_file=str(Path(a.spend_file).absolute()) if getattr(a, 'spend_file', None) else None,
               uploads_sent=not uploads, allow_no_nvlink=False, kind='spot' if s['spot'] else 'on-demand', where='%s %s' % (region, zone),
               minutes=minutes, credit_before=None, region=region, zone=zone, type=itype, sync_every=sync_every,
               sync_max_mb=sync_max_mb)

    def prepare(guard):
        say('created instance %s in %s (%s); guard %d armed for %s UTC' % (instance_id, region, zone, guard.pid,
                                                                          time.strftime('%H:%M', time.gmtime(deadline))))
        record = first_record(region, instance_id)
        bp.write_record(records, 'instance.json', dict(id=instance_id, label=label, region=region, zone=zone, state=record['state'],
                                                       lifecycle=record['lifecycle'], spot_request=record['spot_request'],
                                                       deadline_epoch=deadline, guard_pid=guard.pid, created_epoch=created_at))
    return conclude(rec, lambda: arm_guard(region, instance_id, deadline, records, label), prepare,
                    (lambda: bp.send_uploads(instance_id, secret, uploads, deadline - 20)) if uploads else None,
                    deadline - 20, fresh=True)


def find_instances_safe(region, label):
    try:
        return find_instances(region, label)
    except RuntimeError:
        return None


def cmd_run(a):
    return launch(a, probe=False)


def cmd_probe(a):
    a.cmd = PROBE_CMD
    a.type = None
    a.image = 'digest'
    a.out = a.out if getattr(a, 'out', None) else None
    code = launch(a, probe=True)
    return code


def cmd_price(a):
    prices = spot_feed()
    types = [a.type] if a.type else sorted(TYPES)
    print('AWS Spot prices now (public feed, no login; one price per region, Linux). Run: %g minutes.' % a.minutes)
    print('Extras per hour: root volume %d GiB $%.3f + public IPv4 $%.3f.' % (DEFAULT_ROOT_GIB, ebs_hourly(DEFAULT_ROOT_GIB), IPV4_HOURLY))
    rows = [(t, r, p) for t in types for r, p in feed_rows(prices, t)]
    rows.sort(key=lambda x: (x[2], x[0], x[1]))
    for t, region, price in rows[:a.top]:
        hourly = price + ebs_hourly(DEFAULT_ROOT_GIB) + IPV4_HOURLY
        print('  %-14s %-15s $%7.4f/h   total $%7.4f/h   %g min: $%.2f' % (t, region, price, hourly, a.minutes,
                                                                          hourly * (a.minutes + 3) / 60))
    print('(on demand for p5en.48xlarge in eu-north-1: $67.73/h, AWS Price List, Nov 14 [est]; this tool never uses it)')
    if not have_credentials():
        print('(no key set: zones, placement scores and quota not read)')
        return 0
    try:
        credentials()
    except Refused as error:
        print('(the key in the environment is not usable, so zones, placement scores and quota are not read: %s)' % error)
        return 0
    itype = types[0]
    for region, _ in feed_rows(prices, itype)[:3]:
        print('\n%s (%s):' % (region, itype))
        try:
            offers = zone_offers(region, itype)
            now_prices = zone_prices(region, itype)
            scores = {}
            try:
                scores = placement_scores(region, itype)
            except RuntimeError as error:
                print('  placement score not read: %s' % describe(error)[:120])
            for z, zid in sorted(offers.items(), key=lambda kv: now_prices.get(kv[0], 1e9)):
                print('  zone %-14s %-10s $%s/h  placement score %s' % (z, zid, '%.4f' % now_prices[z] if z in now_prices else '?',
                                                                       scores.get(zid, '?')))
            for line in quota_notes(region, TYPES[itype]['vcpus'], True)[0]:
                print('  ' + line)
        except RuntimeError as error:
            print('  %s' % describe(error)[:300])
    return 0


def cmd_quota(a):
    credentials()
    prices = None
    regions = a.region or None
    if not regions:
        prices = spot_feed()
        regions = [r for r, _ in feed_rows(prices, 'p5en.48xlarge')[:3]]
    bad = 0
    for region in regions:
        print('%s:' % region)
        try:
            quotas = service_quotas(region)
        except RuntimeError as error:
            print('  could not read the quotas: %s' % describe(error)[:300])
            bad += 1
            continue
        for kind, need, label in (('p-spot', 192, 'one p5en/p5e node (Spot)'), ('p-on-demand', 192, 'one node on demand'),
                                  ('g-spot', 4, 'the probe on g5.xlarge/g4dn.xlarge (Spot)'),
                                  ('g-on-demand', 4, 'the probe on demand (--on-demand)')):
            q = pick_quota(quotas, kind)
            if q is None:
                print('  %-12s not found by name or code' % kind)
                continue
            ok = isinstance(q['value'], (int, float)) and q['value'] >= need
            print('  %-12s %-6s "%s" %s vCPU applied; %s needs %d vCPU: %s%s' % (
                kind, q['code'], q['name'], q['value'], label, need, 'enough' if ok else 'TOO LOW',
                '' if ok or q['adjustable'] else ' (not adjustable)'))
            if kind == 'p-spot' and not ok:
                bad += 1
        pending = pending_increases(region)
        if pending:
            for name, value, status in pending:
                print('  pending request: "%s" to %s, status %s' % (name, value, status))
        elif pending is None:
            print('  (pending requests not read: the key lacks servicequotas:ListRequestedServiceQuotaChangeHistory?)')
    return 1 if bad else 0


def cmd_reach(a):
    """Does each AWS host answer through our network path? No credential is sent (an auth error is a pass)."""
    bad = 0
    checks = []
    for region in ('eu-north-1', 'ca-central-1', 'eu-south-2'):
        checks.append(('ec2 %s' % region, 'https://ec2.%s.amazonaws.com/' % region, b'Action=DescribeRegions&Version=2016-11-15'))
    checks += [('servicequotas eu-north-1', 'https://servicequotas.eu-north-1.amazonaws.com/', b'{}'),
               ('ssm eu-north-1', 'https://ssm.eu-north-1.amazonaws.com/', b'{}'),
               ('sts eu-north-1', 'https://sts.eu-north-1.amazonaws.com/', b'Action=GetCallerIdentity&Version=2011-06-15')]
    for name, url, body in checks:
        request = urllib.request.Request(url, data=body, method='POST', headers={'User-Agent': USER_AGENT,
                                         'Content-Type': 'application/x-www-form-urlencoded'})
        try:
            with bp.OPENER.open(request, timeout=30) as response:
                verdict, code = 'answers', response.status
        except urllib.error.HTTPError as error:
            code = error.code
            verdict = 'answers (refuses the unsigned call: a pass)' if error.code in (400, 401, 403, 404) else 'UNEXPECTED'
        except (urllib.error.URLError, OSError) as error:
            verdict, code = 'FAILS: %s' % type(error).__name__, None
        bad += verdict.startswith(('FAILS', 'UNEXPECTED'))
        print('%-26s %-6s %s' % (name, code, verdict))
    try:
        prices = spot_feed()
        rows = feed_rows(prices, 'p5en.48xlarge')
        print('%-26s %-6s %s' % ('public Spot feed', 200, 'answers; cheapest p5en %s $%.4f/h' % rows[0] if rows else 'answers; no p5en'))
    except RuntimeError as error:
        bad += 1
        print('%-26s %-6s FAILS: %s' % ('public Spot feed', '-', describe(error)))
    return 1 if bad else 0


def cmd_list(a):
    credentials()
    regions = a.region or sorted({r for r in (job_region(i) for i in job_record.ids(PROVIDER)) if r}) or ['eu-north-1']
    recorded = set(job_record.ids(PROVIDER))
    total = 0
    for region in regions:
        for i in instances(region, tag_msokc='1'):
            total += 1
            mark = '  [has a record]' if i['id'] in recorded else '  [no record: results cannot be fetched]'
            print('%-20s %-14s %-16s %-10s %-12s %s%s' % (i['id'], i['state'], i['type'], i['lifecycle'], region, i['tags'].get('Name'), mark))
        for r in spot_requests(region, tag_msokc='1'):
            if r['state'] in ('open', 'active'):
                say('OPEN SPOT REQUEST %s (%s) in %s: it counts against the quota until closed' % (r['id'], r['code'], region))
        for v in items(ec2(region, 'DescribeVolumes', filters(tag_msokc='1')).get('volumeSet')):
            if v.get('status') == 'available':
                say('LEFTOVER VOLUME %s in %s: it bills until deleted' % (v.get('volumeId'), region))
    say('%d tagged instances in %s' % (total, ', '.join(regions)))
    return 0


def job_region(instance_id):
    try:
        return job_record.read(PROVIDER, instance_id).get('region')
    except job_record.NoRecord:
        return None


def need_region(a):
    if not a.region or not REGION_FORM.fullmatch(a.region):
        raise Refused('--region is needed, a region name such as eu-north-1')
    return a.region


def cmd_status(a):
    credentials()
    region = need_region(a)
    if not INSTANCE_FORM.fullmatch(a.instance):
        raise Refused('An instance id is i-...')
    record = instance(region, a.instance)
    if record is None:
        print(json.dumps(dict(instance_id=a.instance, found=False)))
        return 1
    console = console_text(region, a.instance)
    stamp = CONSOLE.get(a.instance, {})
    print(mask(json.dumps(dict(record, tags='<omitted>', console_bytes=len(console), console_timestamp=stamp.get('stamp'),
                               console_latest=stamp.get('latest')), indent=2)))
    return 0


def cmd_destroy(a):
    credentials()
    if not INSTANCE_FORM.fullmatch(a.instance):
        raise Refused('An instance id is i-...')
    try:
        rec = job_record.read(PROVIDER, a.instance)
    except job_record.NoRecord:
        rec = {}
    region = rec.get('region') or need_region(a)
    label = rec.get('label')
    if not label:
        found = instance(region, a.instance)
        label = (found or {}).get('tags', {}).get('msokc-label')
    verified = destroy_and_verify(region, a.instance, label)
    if verified:
        retire_guards(a.instance)
        job_record.remove(PROVIDER, a.instance)
    return 0 if verified else 3


def attach_one(instance_id):
    if not INSTANCE_FORM.fullmatch(instance_id):
        raise Refused('An instance id is i-...')
    try:
        rec = job_record.read(PROVIDER, instance_id)
    except job_record.NoRecord as error:
        raise Refused('%s: results cannot be fetched; `destroy %s --region R` terminates it' % (error, instance_id)) from None
    credentials()
    secret = rec['secret']
    bp.SECRETS.append(secret)
    region = rec['region']
    deadline, out = rec['deadline_epoch'], Path(rec['out'])
    seen = instance(region, instance_id)
    if seen is None or seen['state'] == 'terminated':
        say('instance %s is already gone: its results are lost; removed its job record' % instance_id)
        say('no spend line: the end time is unknown; add one from the account (record said %s UTC, $%.2f/h)'
            % (time.strftime('%H:%M', time.gmtime(rec['created_epoch'])), rec['rate_per_hour']))
        retire_guards(instance_id)
        destroy_and_verify(region, instance_id, rec['label'])
        job_record.remove(PROVIDER, instance_id)
        return 1
    if seen['tags'].get('msokc-label') not in (None, rec['label']):
        raise Refused('Instance %s carries another label than its record; touching nothing' % instance_id)
    stop_by, guard_by = deadline - 20, deadline
    if time.time() >= stop_by:
        stop_by = time.time() + ATTACH_GRACE
        guard_by = stop_by + 60
        say('the deadline passed; looking for results for up to %d s, then terminating the instance' % ATTACH_GRACE)
    say('attaching to instance %s (job record %s)' % (instance_id, job_record.path(PROVIDER, instance_id)))
    retire_guards(instance_id)
    (out / RECORDS).mkdir(parents=True, exist_ok=True)

    def prepare(guard):
        say('guard %d armed for %s UTC' % (guard.pid, time.strftime('%H:%M', time.gmtime(guard_by))))
        check_alive(region, instance_id)

    def uploads_landed():
        status = bp.runner_status(instance_id, secret) or {}
        if not (status.get('uploads') or {}).get('done'):
            raise RuntimeError('The launcher died before it sent all its uploads, so the job cannot run')
        say('the uploads had all landed')
    mark_created(instance_id)
    BORN[instance_id] = time.monotonic() - START_STATE_LIMIT  # an old instance is not "new": no start-up allowance
    return conclude(rec, lambda: arm_guard(region, instance_id, guard_by, out / RECORDS, rec['label']), prepare,
                    None if rec.get('uploads_sent') else uploads_landed, stop_by)


def cmd_attach(a):
    if bool(a.all) == bool(a.instance):
        raise Refused('Name one instance, or say --all')
    if not a.all:
        return attach_one(a.instance)
    codes = job_record.attach_all(HERE / 'aws_pod.py', PROVIDER, say)
    for ident, code in sorted(codes.items()):
        say('instance %s: exit %d' % (ident, code))
    return job_record.worst(codes)


READ_ONLY = re.compile(r'(Describe|Get|List)[A-Za-z]{2,60}\Z')


def cmd_debug_get(a):
    """One read-only call (Describe*, Get*, List*), to see what AWS answers. The reply is masked and cut."""
    credentials()
    region = need_region(a)
    if not READ_ONLY.fullmatch(a.action) or a.action in ('GetPasswordData', 'GetParametersByPath', 'GetSecretValue',
                                                           'GetAuthorizationToken', 'GetUserData'):
        raise Refused('debug-get runs only Describe*, Get* and List* actions (not password or secret reads)')
    params = {}
    for item in a.param or []:
        name, sep, value = item.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', name):
            raise Refused('--param is NAME=VALUE')
        params[name] = value
    try:
        if a.service in ('ec2', 'sts'):
            reply = call(a.service, region, a.action, params, tries=1)
        else:
            reply = call(a.service, region, a.action, payload=json.loads(a.json) if a.json else dict(params), tries=1)
    except AwsError as error:
        print(mask(error))
        return 1
    text = json.dumps(reply, indent=1, sort_keys=True)
    print(mask(text[:a.max]) + ('\n... cut at %d of %d characters' % (a.max, len(text)) if len(text) > a.max else ''))
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def common(s):
        s.add_argument('--region', help='a region such as eu-north-1; default the cheapest by the Spot feed')
        s.add_argument('--zone', help='a zone such as eu-north-1a; default the cheapest by live price and placement score')
        s.add_argument('--max-price', type=float, help='refuse above this many $ per hour for the whole instance (Spot + root '
                       'volume + public IPv4); AWS also ends the instance above it (MaxPrice). Default %g (probe 1.5)' % DEFAULT_MAX_PRICE)
        s.add_argument('--max-cost', type=float, help='refuse when the worst case for the run passes this many $; default %g '
                       '(probe 1)' % DEFAULT_MAX_COST)
        s.add_argument('--minutes', type=float, required=False, help='the instance\'s whole life, start-up and image pull included')
        s.add_argument('--root-gib', type=int, help='root volume (gp3); default %d (the image goes on the instance store)' % DEFAULT_ROOT_GIB)
        s.add_argument('--ami', help='ami-... instead of the newest AWS Deep Learning Base GPU AMI (Ubuntu 24.04)')
        s.add_argument('--subnet-id', help='subnet-... instead of the default subnet of the zone')
        s.add_argument('--tries', type=int, default=3, help='zones to try on a capacity refusal; default 3')
        s.add_argument('--regions', type=int, default=3, help='cheapest regions to look at when --region is not set; default 3')
        s.add_argument('--out', help='new or empty local folder for the results')
        s.add_argument('--dry-run', action='store_true', help='build and price everything, create nothing')
        s.add_argument('--trace', action='store_true', help='one line per API call on stderr (no query, no body, no key)')

    run = sub.add_parser('run', help='run one job on a fresh 8x H200 Spot instance')
    common(run)
    run.add_argument('--type', choices=sorted(TYPES), default='p5en.48xlarge')
    run.add_argument('--cmd', required=True, help='bash command run from the bundle\'s root; write results to $JOB_OUT')
    run.add_argument('--path', action='append', help='repo path to bundle (repeat); default none')
    run.add_argument('--upload', action='append', default=[], help='repo file sent after the runner answers (repeat)')
    run.add_argument('--upload-ignored', action='append', default=[], metavar='results/lab-inputs/FILE',
                     help='a git-ignored file under results/lab-inputs/, sent as an upload (repeat)')
    run.add_argument('--sync-every', type=float, metavar='SECONDS', help='while the job runs, copy its new and changed output '
                     'files to --out this often; 0 = off; default 120 for runs over 20 minutes, else off')
    run.add_argument('--sync-max-mb', type=float, default=64, help='the sync skips files over this size (MB); default 64')
    run.add_argument('--image', choices=sorted(bp.IMAGES), default='digest')
    run.add_argument('--require-hf-token', action='store_true', help='refuse unless env HF_TOKEN is set')
    run.add_argument('--purpose', help='the spend line\'s Purpose column; default the command\'s start')
    run.add_argument('--spend-file', help='append the spend line to this file')
    probe = sub.add_parser('probe', help='one cheap GPU instance that proves the key, the AMI, the user-data, the console, '
                           'the tunnel, Docker with a GPU and the terminate')
    common(probe)
    probe.add_argument('--probe-type', choices=sorted(PROBE_TYPES), default='g5.xlarge')
    probe.add_argument('--on-demand', action='store_true', help='on demand, not Spot (if the Spot quota for G instances is 0)')
    price = sub.add_parser('price', help='Spot prices now, cheapest first (no login); zones, scores, quota with a key')
    price.add_argument('--type', choices=sorted(TYPES))
    price.add_argument('--minutes', type=float, default=75)
    price.add_argument('--top', type=int, default=12)
    price.add_argument('--zones', action='store_true', help='(with a key, zones are always read)')
    quota = sub.add_parser('quota', help='the P and G Spot and on-demand quotas by region (needs a key)')
    quota.add_argument('--region', action='append', help='a region (repeat); default the three cheapest for p5en')
    sub.add_parser('reach', help='does each AWS host answer from here (no key sent)')
    listing = sub.add_parser('list', help='tagged instances, open Spot requests and leftover volumes')
    listing.add_argument('--region', action='append')
    for name, text in (('status', 'one instance as AWS shows it, with its console'), ('destroy', 'terminate and verify')):
        s = sub.add_parser(name, help=text)
        s.add_argument('instance')
        s.add_argument('--region')
    debug = sub.add_parser('debug-get', help='one read-only call, to see the reply')
    debug.add_argument('action', help='for example DescribeInstances, GetConsoleOutput, ListServiceQuotas, GetParameter')
    debug.add_argument('--service', choices=('ec2', 'servicequotas', 'ssm', 'sts'), default='ec2')
    debug.add_argument('--region')
    debug.add_argument('--param', action='append', metavar='NAME=VALUE', help='a request parameter (repeat); EC2 names like Filter.1.Name')
    debug.add_argument('--json', help='the JSON body, for servicequotas and ssm')
    debug.add_argument('--max', type=int, default=4000)
    attach = sub.add_parser('attach', help='finish the job of a `run` that died: download, terminate, verify')
    attach.add_argument('instance', nargs='?')
    attach.add_argument('--all', action='store_true', help='every job record, all at once')
    guard = sub.add_parser('guard')  # internal: the off-instance deadline guard
    guard.add_argument('--instance-id', required=True)
    guard.add_argument('--region', required=True)
    guard.add_argument('--deadline-epoch', required=True)
    guard.add_argument('--evidence', required=True)
    guard.add_argument('--label', default='')
    for name, s in sub.choices.items():
        if name != 'guard' and not any('--trace' in act.option_strings for act in s._actions):
            s.add_argument('--trace', action='store_true', help='one line per API call on stderr')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    TRACE['on'] = bool(getattr(a, 'trace', False))
    commands = dict(run=cmd_run, probe=cmd_probe, price=cmd_price, quota=cmd_quota, reach=cmd_reach, list=cmd_list,
                    status=cmd_status, destroy=cmd_destroy, guard=cmd_guard, attach=cmd_attach, **{'debug-get': cmd_debug_get})
    if a.command in ('run', 'probe') and getattr(a, 'minutes', None) is None:
        a.minutes = 75.0 if a.command == 'run' else 15.0
    if a.command == 'run' and not a.out and not a.dry_run:
        print('run needs --out', file=sys.stderr)
        return 2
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
