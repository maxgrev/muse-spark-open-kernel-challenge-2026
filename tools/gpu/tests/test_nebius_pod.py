"""Tests for nebius_pod.py. No network: Nebius is a fake, the tunnel is a local port, a real runner runs behind it.
The fake reads the user-data the tool sends, as the VM would, and starts the runner with the env file it finds there.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_pod  # noqa: E402
import batch_runner  # noqa: E402
import job_record  # noqa: E402
import nebius_pod  # noqa: E402
import pod_shared  # noqa: E402
import vast_pod  # noqa: E402
import vast_runner  # noqa: E402
from test_batch_pod import FakeGuard, free_port, make_repo  # noqa: E402

TOKEN = 'T0ken' + 'x' * 40
HF = 'hf_' + 'Q' * 34
PROJECT = 'project-e00testproj1'
OTHER_PROJECT = 'project-e00otherwest1'
H200 = [{'name': 'NVIDIA H200', 'memory_mib': 143771.0, 'power_limit_w': 700.0}]
OPENSSL = shutil.which('openssl')
REAL_SLEEP = time.sleep

_ENV = []


def setUpModule():
    """No test may read a real credential from the environment of whoever runs it."""
    patch = mock.patch.dict(os.environ)
    patch.start()
    _ENV.append(patch)
    for name in list(os.environ):
        if name.startswith('NEBIUS_') or name == 'HF_TOKEN':
            del os.environ[name]


def tearDownModule():
    _ENV.pop().stop()


SPOT = {'items': [
    {'computeInstance': {'platform': 'gpu-h200-sxm'}, 'region': 'eu-north1', 'price': {'value': '2', 'currency': 'usd'}},
    {'computeInstance': {'platform': 'gpu-h200-sxm'}, 'region': 'eu-west1', 'price': {'value': '3.2', 'currency': 'usd'}},
    {'computeInstance': {'platform': 'gpu-h100-sxm'}, 'region': 'eu-north1', 'price': {'value': '2.37'}}]}


def throwaway_key(folder):
    """A fresh RSA key pair for tests only; (private PEM text, public key path)."""
    private, public = Path(folder, 'k.pem'), Path(folder, 'k.pub')
    subprocess.run(['openssl', 'genrsa', '-out', str(private), '2048'], check=True, capture_output=True)
    subprocess.run(['openssl', 'rsa', '-in', str(private), '-pubout', '-out', str(public)], check=True,
                   capture_output=True)
    return private.read_text(), public


def credentials_json(pem):
    return json.dumps({'subject-credentials': {'type': 'JWT', 'alg': 'RS256', 'private-key': pem,
                                               'kid': 'publickey-e00abc123', 'iss': 'serviceaccount-e00abc123',
                                               'sub': 'serviceaccount-e00abc123'}})


def parse_files(text):
    """The write_files entries of our cloud-config, read the way cloud-init reads them: {path: (perms, content, b64)}."""
    found, current, in_content = {}, None, False
    for line in text.splitlines():
        if line.startswith('runcmd:'):
            break
        m = re.match(r'  - path: (.*)', line)
        if m:
            current = dict(path=m.group(1), perms=None, lines=[], b64=False)
            found[current['path']] = current
            in_content = False
        elif current and not in_content:
            if line.startswith('    permissions:'):
                current['perms'] = line.split('"')[1]
            elif line.startswith('    encoding: b64'):
                current['b64'] = True
            elif line.startswith('    content: |'):
                in_content = True
        elif current and in_content:
            current['lines'].append(line[6:] if line.startswith('      ') else '')
    out = {}
    for path, f in found.items():
        content = '\n'.join(f['lines']) + '\n'
        out[path] = (f['perms'], base64.b64decode(content.strip()) if f['b64'] else content.encode(), f['b64'])
    return out


def advice_item(region, preset='8gpu-128vcpu-1600gb', on_demand=None, preemptible=None, platform='gpu-h200-sxm',
                fabric='fabric-7', data='DATA_STATE_FRESH'):
    def row(pair):
        if pair is None:
            return {'dataState': data, 'limit': 1, 'availabilityLevel': 'AVAILABILITY_LEVEL_LOW'}  # `available` left out: zero
        available, limit = pair
        out = {'dataState': data, 'limit': limit, 'availabilityLevel': 'AVAILABILITY_LEVEL_HIGH'}
        if available:
            out['available'] = available
        return out
    return {'spec': {'region': region, 'fabric': fabric, 'computeInstance': {'platform': platform,
                                                                              'preset': {'name': preset}}},
            'status': {'onDemand': row(on_demand), 'preemptible': row(preemptible)}}


def default_advice():
    return [advice_item('eu-north1', on_demand=(1, 1), preemptible=(2, 2)),
            advice_item('eu-north1', '1gpu-16vcpu-200gb', on_demand=(3, 8), preemptible=(2, 2)),
            advice_item('eu-west1', on_demand=(1, 1), preemptible=(2, 2))]


def args(**kw):
    base = dict(gpu='h200', count=8, minutes=40.0, region='eu-north1', credit=100.0, max_price=None, preemptible=False,
                subnet_id=None, project=None, workspace_gib=None, boot_gib=None, require_hf_token=False,
                dry_run=False, cmd='true', out='/tmp/x', path=None, upload=[], upload_ignored=[], image='digest',
                purpose=None, spend_file=None, cap_policy=False)
    base.update(kw)
    return type('A', (), base)()


class CredentialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # a job thread may still write
        self.addCleanup(self.tmp.cleanup)
        self.pem, self.public = throwaway_key(self.tmp.name) if OPENSSL else (None, None)
        nebius_pod._TOKEN.update(value=None, until=0.0)
        self.addCleanup(lambda: nebius_pod._TOKEN.update(value=None, until=0.0))

    @unittest.skipUnless(OPENSSL, 'openssl is not installed')
    def test_jwt_is_signed_with_the_key_and_the_key_stays_off_the_command_line(self):
        cred = nebius_pod.parse_credentials(credentials_json(self.pem))
        seen = []
        real = subprocess.run

        def spy(argv, **kw):
            seen.append(list(argv))
            return real(argv, **kw)
        jwt = nebius_pod.make_jwt(cred, now=1_000_000, sign=lambda pem, data: nebius_pod.rs256(pem, data, run=spy))
        head, body, signature = jwt.split('.')
        pad = lambda s: s + '=' * (-len(s) % 4)  # noqa: E731
        self.assertEqual(json.loads(base64.urlsafe_b64decode(pad(head))),
                         {'alg': 'RS256', 'typ': 'JWT', 'kid': 'publickey-e00abc123'})
        claims = json.loads(base64.urlsafe_b64decode(pad(body)))
        self.assertEqual((claims['iss'], claims['sub'], claims['exp'] - claims['iat']),
                         ('serviceaccount-e00abc123', 'serviceaccount-e00abc123', 300))
        sig = Path(self.tmp.name, 'sig')
        sig.write_bytes(base64.urlsafe_b64decode(pad(signature)))
        check = subprocess.run(['openssl', 'dgst', '-sha256', '-verify', str(self.public), '-signature', str(sig)],
                               input=('%s.%s' % (head, body)).encode(), capture_output=True)
        self.assertEqual(check.stdout.strip(), b'Verified OK')
        for argv in seen:
            self.assertNotIn('PRIVATE KEY', ' '.join(argv))
            self.assertTrue(any(a.startswith('/dev/fd/') for a in argv))
        self.assertIn(jwt, batch_pod.SECRETS)  # hidden in everything we print

    def test_credentials_file_is_checked(self):
        good = json.loads(credentials_json('-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----'))
        self.assertEqual(nebius_pod.parse_credentials(json.dumps(good))['kid'], 'publickey-e00abc123')
        for edit in (lambda d: d['subject-credentials'].update(alg='HS256'),
                     lambda d: d['subject-credentials'].update(kid='key-1'),
                     lambda d: d['subject-credentials'].update(sub='serviceaccount-e00other'),
                     lambda d: d['subject-credentials'].pop('private-key'),
                     lambda d: d['subject-credentials'].update({'private-key': 'not a key'})):
            bad = json.loads(json.dumps(good))
            edit(bad)
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.parse_credentials(json.dumps(bad))
        with self.assertRaises(batch_pod.Refused):
            nebius_pod.parse_credentials('not json')

    def test_token_is_exchanged_once_and_renewed_before_it_ends(self):
        clock = [1000.0]
        calls = []

        def exchange(jwt):
            calls.append(jwt)
            return 'tok%d' % len(calls) + 'y' * 30, 43200.0
        env = {'NEBIUS_CREDENTIALS': credentials_json('-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----')}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(nebius_pod, 'exchange_jwt', exchange), \
                mock.patch.object(nebius_pod, 'make_jwt', lambda cred: 'jwt.' + cred['kid']):
            os.environ.pop('NEBIUS_IAM_TOKEN', None)
            first = nebius_pod.access_token(now=lambda: clock[0])
            self.assertEqual(nebius_pod.access_token(now=lambda: clock[0]), first)
            self.assertEqual(len(calls), 1)
            clock[0] += 43200 - 500  # inside the renewal margin
            self.assertNotEqual(nebius_pod.access_token(now=lambda: clock[0]), first)
            self.assertEqual(len(calls), 2)

    def test_the_key_can_come_as_three_variables(self):
        pem = '-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----'
        clean = {k: v for k, v in os.environ.items() if not k.startswith('NEBIUS_')}
        for given in (pem, pem.replace('\n', '\\n')):  # real newlines, or the two characters \n
            env = dict(clean, NEBIUS_PRIVATE_KEY=given, NEBIUS_SERVICE_ACCOUNT_ID='serviceaccount-e00abc123',
                       NEBIUS_PUBLIC_KEY_ID='publickey-e00abc123')
            with mock.patch.dict(os.environ, env, clear=True):
                cred = nebius_pod.parse_credentials(nebius_pod.credentials_text())
                self.assertEqual((cred['kid'], cred['iss'], cred['pem']), ('publickey-e00abc123',
                                                                           'serviceaccount-e00abc123', pem))
                self.assertEqual(nebius_pod.credential_kind(), 'key')
        env = dict(clean, NEBIUS_PRIVATE_KEY=pem, NEBIUS_SERVICE_ACCOUNT_ID='x', NEBIUS_PUBLIC_KEY_ID='y')
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.parse_credentials(nebius_pod.credentials_text())
        with mock.patch.dict(os.environ, dict(clean, NEBIUS_CREDENTIALS=credentials_json(pem),
                                              NEBIUS_PRIVATE_KEY='ignored'), clear=True):
            self.assertIn('publickey-e00abc123', nebius_pod.credentials_text())

    def test_given_token_wins_and_nothing_set_is_refused(self):
        with mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN}):
            self.assertEqual(nebius_pod.access_token(), TOKEN)
            self.assertIn(TOKEN, batch_pod.SECRETS)
        with mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': 'bad token!'}):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.access_token()
        clean = {k: v for k, v in os.environ.items() if not k.startswith('NEBIUS_')}
        with mock.patch.dict(os.environ, clean, clear=True):
            with self.assertRaisesRegex(batch_pod.Refused, 'No Nebius credential'):
                nebius_pod.access_token()

    def test_exchange_request_is_the_documented_one(self):
        seen = {}

        def send(method, url, data=None, headers=None, bearer=None, **kw):
            seen.update(method=method, url=url, data=data.decode(), headers=headers, bearer=bearer)
            return {'access_token': TOKEN, 'expires_in': 43200}
        with mock.patch.object(nebius_pod, 'send', send):
            self.assertEqual(nebius_pod.exchange_jwt('a.b.c'), (TOKEN, 43200.0))
        self.assertEqual((seen['method'], seen['url'], seen['bearer']), ('POST', nebius_pod.AUTH_URL, None))
        for part in ('grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Atoken-exchange', 'subject_token=a.b.c',
                     'subject_token_type=urn%3Aietf%3Aparams%3Aoauth%3Atoken-type%3Ajwt'):
            self.assertIn(part, seen['data'])

    def test_project_and_hf_forms(self):
        self.assertEqual(nebius_pod.project_id(PROJECT), PROJECT)
        for bad in ('', 'proj-1', 'project-', 'project-A!'):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.project_id(bad)
        with mock.patch.dict(os.environ, {'HF_TOKEN': HF}):
            self.assertEqual(nebius_pod.hf_token(), HF)
        with mock.patch.dict(os.environ, {'HF_TOKEN': 'has space'}):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.hf_token()
        clean = {k: v for k, v in os.environ.items() if k != 'HF_TOKEN'}
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertEqual(nebius_pod.hf_token(), '')
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.hf_token(required=True)


class SendTests(unittest.TestCase):
    def opener(self, reply=b'{"ok": true}', error=None):
        sent = []

        class Opener:
            def open(self, request, timeout=None):
                sent.append(request)
                if error is not None:
                    raise error
                return contextlib.closing(io.BytesIO(reply))
        return sent, Opener()

    def test_token_only_to_nebius_hosts_in_a_header(self):
        sent, opener = self.opener()
        reply = nebius_pod.send('GET', nebius_pod.API_BASE + '/x?a=1', bearer=TOKEN, opener=opener)
        self.assertEqual(reply, {'ok': True})
        self.assertEqual(sent[0].get_header('Authorization'), 'Bearer ' + TOKEN)
        self.assertEqual(sent[0].get_header('User-agent'), nebius_pod.USER_AGENT)  # Cloudflare refuses Python's own
        self.assertNotIn(TOKEN, sent[0].full_url)
        with self.assertRaisesRegex(RuntimeError, 'another host'):
            nebius_pod.send('GET', 'https://evil.example/x', bearer=TOKEN, opener=opener)
        self.assertEqual(len(sent), 1)

    def test_public_call_sends_no_token(self):
        sent, opener = self.opener(b'{"items": []}')
        with mock.patch.object(batch_pod, 'OPENER', opener), mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN}):
            nebius_pod.api('GET', '/billing/v1alpha1/spot-price', public=True)
        self.assertIsNone(sent[0].get_header('Authorization'))

    def test_errors_are_masked_and_missing_is_known(self):
        body = json.dumps({'code': 5, 'message': 'no %s here' % TOKEN}).encode()
        error = urllib_error(404, body)
        _, opener = self.opener(error=error)
        batch_pod.SECRETS.append(TOKEN)
        with self.assertRaises(nebius_pod.NebiusError) as caught:
            nebius_pod.send('GET', nebius_pod.API_BASE + '/x', bearer=TOKEN, opener=opener)
        self.assertNotIn(TOKEN, str(caught.exception))
        self.assertTrue(caught.exception.missing)
        self.assertFalse(nebius_pod.NebiusError(403, 'x', 7).missing)

    def test_get_retries_busy_replies_but_post_does_not(self):
        calls = []

        def send(method, url, *a, **k):
            calls.append(method)
            if len(calls) < 3:
                raise nebius_pod.NebiusError(503, 'busy')
            return {'ok': 1}
        with mock.patch.object(nebius_pod, 'send', send), mock.patch.object(nebius_pod, 'access_token', lambda: TOKEN), \
                mock.patch.object(time, 'sleep', lambda s: None):
            self.assertEqual(nebius_pod.api('GET', '/x'), {'ok': 1})
            self.assertEqual(len(calls), 3)
            calls.clear()
            with self.assertRaises(nebius_pod.NebiusError):
                nebius_pod.api('POST', '/x', body={})
            self.assertEqual(calls, ['POST'])

    def test_pages_follow_the_token(self):
        replies = iter([{'items': [{'a': 1}], 'nextPageToken': 't2'}, {'items': [{'a': 2}]}])
        asked = []

        def api(method, path, params=None, **k):
            asked.append(dict(params))
            return next(replies)
        with mock.patch.object(nebius_pod, 'api', api):
            self.assertEqual(nebius_pod.pages('/x', params={'parentId': 'p'}), [{'a': 1}, {'a': 2}])
        self.assertEqual(asked[1]['pageToken'], 't2')

    def test_spot_prices_and_quota_and_subnet(self):
        with mock.patch.object(nebius_pod, 'api', lambda *a, **k: SPOT):
            spots = nebius_pod.spot_prices()
        self.assertEqual(spots[('gpu-h200-sxm', 'eu-north1')], 2.0)
        with mock.patch.object(nebius_pod, 'api', lambda *a, **k: {'items': []}):
            with self.assertRaises(RuntimeError):
                nebius_pod.spot_prices()
        subnets = [{'metadata': {'id': 'vpcsubnet-a1b2c3'}, 'status': {}},
                   {'metadata': {'id': 'vpcsubnet-d4e5f6'}, 'status': {'default': True}}]
        with mock.patch.object(nebius_pod, 'pages', lambda *a, **k: subnets):
            self.assertEqual(nebius_pod.pick_subnet(PROJECT), 'vpcsubnet-d4e5f6')
            self.assertEqual(nebius_pod.pick_subnet(PROJECT, 'vpcsubnet-zzz999'), 'vpcsubnet-zzz999')
        with mock.patch.object(nebius_pod, 'pages', lambda *a, **k: subnets[:1] + subnets[:1]):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.pick_subnet(PROJECT)


def urllib_error(code, body):
    import urllib.error
    return urllib.error.HTTPError('u', code, 'x', {}, io.BytesIO(body))


class MoneyTests(unittest.TestCase):
    def test_disk_price_is_the_documented_one(self):
        # 1488 GiB non-replicated at $0.053 and 100 GiB SSD at $0.071, per 730 hours
        self.assertAlmostEqual(nebius_pod.disk_hourly(1488, 100), (1488 * 0.053 + 100 * 0.071) / 730)

    def test_on_demand_price(self):
        plan = nebius_pod.price_plan('h200', 8, False, {}, 'eu-north1', 1488, 100)
        self.assertAlmostEqual(plan['hourly'], 8 * 5.40 + nebius_pod.disk_hourly(1488, 100))
        self.assertEqual(plan['hourly'], plan['worst_hourly'])

    def test_preemptible_follows_spot_and_caps_at_list_price(self):
        spots = {('gpu-h200-sxm', 'eu-north1'): 2.0, ('gpu-h200-sxm', 'eu-west1'): 6.0}
        plan = nebius_pod.price_plan('h200', 8, True, spots, 'eu-north1', 1488, 100)
        self.assertAlmostEqual(plan['hourly'], 16 + nebius_pod.disk_hourly(1488, 100))
        self.assertEqual(plan['cap_per_gpu'], 5.40)
        with self.assertRaisesRegex(batch_pod.Refused, 'above the cap'):
            nebius_pod.price_plan('h200', 8, True, spots, 'eu-west1', 1488, 100)
        with self.assertRaises(batch_pod.Refused):
            nebius_pod.price_plan('h200', 8, True, spots, 'us-central1', 1488, 100)

    def test_max_price_sets_the_policy_cap(self):
        spots = {('gpu-h200-sxm', 'eu-north1'): 2.0}
        plan = nebius_pod.price_plan('h200', 8, True, spots, 'eu-north1', 1488, 100, max_price=30.0)
        self.assertLessEqual(plan['worst_hourly'], 30.0)
        self.assertAlmostEqual(plan['cap_per_gpu'], 3.7, places=1)
        with self.assertRaisesRegex(batch_pod.Refused, 'above the cap'):
            nebius_pod.price_plan('h200', 8, True, spots, 'eu-north1', 1488, 100, max_price=15.0)

    def test_credit_comes_from_flag_or_env_and_is_checked(self):
        self.assertEqual(nebius_pod.credit_from(args(credit=12.5)), 12.5)
        with mock.patch.dict(os.environ, {'NEBIUS_CREDIT_USD': '40'}):
            self.assertEqual(nebius_pod.credit_from(args(credit=None)), 40.0)
            self.assertEqual(nebius_pod.credit_from(args(credit=7.0)), 7.0)
        with mock.patch.dict(os.environ, {'NEBIUS_CREDIT_USD': 'lots'}):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.credit_from(args(credit=None))
        with self.assertRaises(batch_pod.Refused):
            nebius_pod.credit_from(args(credit=float('nan')))

    def test_the_floor_is_batch_pods(self):
        self.assertEqual(nebius_pod.MIN_BALANCE, batch_pod.MIN_BALANCE)
        self.assertGreaterEqual(nebius_pod.MIN_BALANCE, 4.0)

    def test_disk_sizes(self):
        nebius_pod.check_disk_sizes(1488, 100)
        for work, boot in ((100, 100), (0, 100), (1488, 10), (93 * 3000, 100)):
            with self.assertRaises(batch_pod.Refused):
                nebius_pod.check_disk_sizes(work, boot)


class StartTextTests(unittest.TestCase):
    def setUp(self):
        self.env = nebius_pod.instance_env(b'bundle', hashlib.sha256(b'bundle').hexdigest(), 'echo hi', 'ab' * 32,
                                           2_000_000_000, 40, 300, 8, 0, HF)
        self.files = nebius_pod.files_for(self.env, 'img@sha256:abc', 2_000_000_000, 40)

    def test_token_and_secret_only_in_the_env_file(self):
        parsed = parse_files(nebius_pod.render(self.files))
        for path, (perms, content, _) in parsed.items():
            holds = HF.encode() in content or b'ab' * 32 in content
            self.assertEqual(holds, path == '/opt/msokc/env', path)
        self.assertEqual(parsed['/opt/msokc/env'][0], '0600')
        self.assertEqual(parsed['/opt/msokc/boot.sh'][0], '0700')
        env = dict(line.split('=', 1) for line in parsed['/opt/msokc/env'][1].decode().splitlines())
        self.assertEqual((env['HF_TOKEN'], env['MSOKC_BIND'], env['MSOKC_TOPO'], env['MSOKC_PARTS']), (HF, '127.0.0.1', '1', '1'))
        self.assertNotIn('MSOKC_RUNNER', env)  # the runners travel as a tar.xz, not in the env

    def test_redacted_text_hides_secrets_and_long_values(self):
        text = nebius_pod.render(self.files, redact=True)
        self.assertNotIn(HF, text)
        self.assertNotIn('ab' * 32, text)
        self.assertIn('HF_TOKEN=<hidden, %d chars>' % len(HF), text)
        self.assertIn('MSOKC_SECRET=<hidden, 64 chars>', text)
        self.assertIn('the two runners as tar.xz', text)
        self.assertLess(len(text), 9000)
        self.assertIn(HF, nebius_pod.render(self.files))

    def test_no_hf_token_when_none_given(self):
        env = nebius_pod.instance_env(b'b', 'x', 'c', 'ab' * 32, 1, 10, 60, 1, 0, '')
        self.assertNotIn('HF_TOKEN', dict(env))
        self.assertEqual(dict(env)['MSOKC_TOPO'], '0')

    def test_runners_tar_is_exact_and_repeatable(self):
        data = nebius_pod.runners_tar()
        self.assertEqual(data, nebius_pod.runners_tar())
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as tar:
            self.assertEqual(sorted(tar.getnames()), ['batch_runner.py', 'vast_runner.py'])
            self.assertEqual(tar.extractfile('vast_runner.py').read(), (GPU / 'vast_runner.py').read_bytes())

    def test_cloud_config_is_valid_yaml_with_the_same_files(self):
        yaml = None
        try:
            import yaml
        except ImportError:
            self.skipTest('PyYAML is not installed')
        text = nebius_pod.render(self.files)
        doc = yaml.safe_load(text)
        by_path = {f['path']: f for f in doc['write_files']}
        parsed = parse_files(text)
        self.assertEqual(sorted(by_path), sorted(parsed))
        for path, f in by_path.items():
            body = f['content'].encode()
            self.assertEqual(base64.b64decode(body) if f.get('encoding') == 'b64' else body, parsed[path][1], path)
        self.assertIn('boot.sh', json.dumps(doc['runcmd']))

    def test_user_data_size_counts_characters_against_nebius_32768(self):
        text = nebius_pod.render(self.files)
        self.assertEqual(nebius_pod.userdata_size(text), len(text))
        self.assertEqual(nebius_pod.USERDATA_LIMIT, 32768)
        nebius_pod.check_userdata_size('x' * 32768)
        with self.assertRaisesRegex(batch_pod.Refused, 'at most 32768'):
            nebius_pod.check_userdata_size('x' * 32769)
        self.assertLess(nebius_pod.userdata_size(text), nebius_pod.USERDATA_LIMIT)

    @unittest.skipUnless(shutil.which('bash'), 'bash is missing')
    def test_boot_scripts_parse(self):
        for name, text in (('boot', nebius_pod.BOOT_SH), ('probe', nebius_pod.PROBE_SH)):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, name + '.sh')
                path.write_text(text)
                check = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stderr)

    @unittest.skipUnless(shutil.which('bash') and OPENSSL, 'bash and openssl are needed')
    def test_probe_script_line_carries_a_tag_our_side_accepts(self):
        key = 'ab' * 16
        with tempfile.TemporaryDirectory() as tmp:
            script = nebius_pod.PROBE_SH.replace('@CLOUDFLARED_URL@', 'https://example.invalid/c').replace(
                '/opt/msokc/', tmp + '/').replace('/workspace/', tmp + '/').replace('seq 1 30', 'seq 1 1').replace(
                'sleep 10', 'sleep 0').replace('oflag=direct', '').replace('"$SERIAL"', tmp + '/serial')
            Path(tmp, 'settings').write_text('PROBE=1\n')
            Path(tmp, 'env').write_text('PROBE_KEY=%s\n' % key)
            prelude = 'curl() { echo 200; }\nnvidia-smi() { echo GPU 0; }\ndocker() { echo Docker version 27.0.1, build x; }\n'
            done = subprocess.run(['bash', '-c', prelude + script], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            line = Path(tmp, 'serial').read_text().strip().splitlines()[-1]
        words = line.split()
        self.assertEqual(words[0], 'MSOKC-PROBE')
        text = ' '.join(words[1:-1])
        self.assertEqual(words[-1], vast_pod.tag(key, text))
        self.assertIn('gpus=1', text)
        self.assertIn('net=github:200,hub:200,hf:200,trycloudflare:200', text)

    def test_boot_script_does_what_the_design_says(self):
        text = nebius_pod.BOOT_SH
        for needle in ('--gpus all', '--ipc=host', '-v /workspace:/workspace', 'virtio-workspace', 'data-root',
                       'shutdown -P now', '--env-file /opt/msokc/env', 'tee "$SERIAL"', "grep --line-buffered '^MSOKC-'"):
            self.assertIn(needle, text)
        self.assertNotIn('NEBIUS', text)  # the VM holds no Nebius credential

    def test_padding_reaches_the_asked_size(self):
        files = nebius_pod.files_for([('PROBE_KEY', 'k' * 32)], 'img', 2_000_000_000, 15, probe=True, pad=50_000)
        self.assertGreater(len(nebius_pod.render(files)), 49_000)
        self.assertLess(len(nebius_pod.render(files)), 51_500)


class CreateBodyTests(unittest.TestCase):
    def body(self, **kw):
        base = dict(project=PROJECT, label='msokc-nebius-t', platform='gpu-h200-sxm', preset='8gpu-128vcpu-1600gb',
                    subnet='vpcsubnet-a1b2c3', work_gib=1488, boot_gib=100, user_data='#cloud-config\n')
        base.update(kw)
        return nebius_pod.create_body(**base)

    def test_on_demand_shape(self):
        body = self.body()
        spec = body['spec']
        self.assertEqual(body['metadata']['parentId'], PROJECT)
        self.assertEqual(spec['recoveryPolicy'], 'FAIL')
        self.assertNotIn('serviceAccountId', spec)  # no credential on the VM
        self.assertEqual(spec['onDemand'], {})
        self.assertNotIn('preemptible', spec)
        self.assertEqual(spec['resources'], {'platform': 'gpu-h200-sxm', 'preset': '8gpu-128vcpu-1600gb'})
        self.assertEqual(spec['bootDisk']['managedDisk']['spec']['sourceImageFamily'], {'imageFamily': 'ubuntu24.04-cuda13.0'})
        work = spec['secondaryDisks'][0]
        self.assertEqual((work['deviceId'], work['managedDisk']['spec']['type'], work['managedDisk']['spec']['sizeGibibytes']),
                         ('workspace', 'NETWORK_SSD_NON_REPLICATED', '1488'))
        nic = spec['networkInterfaces'][0]
        self.assertEqual((nic['subnetId'], nic['publicIpAddress']), ('vpcsubnet-a1b2c3', {}))  # dynamic public IP

    def test_preemptible_shape(self):
        spec = self.body(preemptible=True, policy_id='pricingpolicy-abc123')['spec']
        self.assertEqual(spec['preemptible'], {'onPreemption': 'STOP'})
        self.assertEqual(spec['spotPricingPolicy'], {'id': 'pricingpolicy-abc123'})
        self.assertEqual(spec['recoveryPolicy'], 'FAIL')
        self.assertNotIn('onDemand', spec)

    def test_policy_body(self):
        body = nebius_pod.policy_body(PROJECT, 'msokc-nebius-t', 'gpu-h200-sxm', 3.7)
        self.assertEqual(body['spec']['pricing']['maxPriceV1']['maxPrice'], '3.700')
        self.assertEqual(body['spec']['computeInstanceSpec']['v1']['platform'], 'gpu-h200-sxm')
        self.assertEqual(body['metadata']['parentId'], PROJECT)


class SerialTests(unittest.TestCase):
    def test_lines_come_back_oldest_first_from_all_streams(self):
        reply = {'data': {'result': [{'stream': {}, 'values': [['300', 'c\r'], ['100', 'a']]},
                                     {'stream': {}, 'values': [['200', 'b'], ['bad']]}]}}
        asked = {}

        def api(method, path, params=None, host=None, **k):
            asked.update(path=path, params=params, host=host)
            return reply
        with mock.patch.object(nebius_pod, 'api', api):
            text = nebius_pod.serial_text(PROJECT, 1000.0, '|= "x"', now=lambda: 1100.0)
        self.assertEqual(text, 'a\nb\nc\n')
        self.assertEqual(asked['host'], nebius_pod.LOGS_BASE)
        self.assertEqual(asked['path'], '/projects/%s/loki/api/v1/query_range' % PROJECT)
        self.assertEqual(asked['params']['query'], '{__bucket__="sp_serial"} |= "x"')
        self.assertEqual(asked['params']['start'], str(int(940 * 1e9)))
        self.assertEqual(asked['params']['end'], str(int(1220 * 1e9)))

    def test_tunnel_line_is_found_in_serial_text(self):
        secret = 'cd' * 32
        url = 'https://abc-def-ghi.trycloudflare.com'
        text = 'noise\nMSOKC-TUNNEL %s %s\n' % (url, vast_runner.tag(secret, url))
        self.assertEqual(vast_pod.tunnel_from_log(text, secret), url)
        self.assertIsNone(vast_pod.tunnel_from_log(text, 'ef' * 32))

    def test_queries(self):
        seen = []
        with mock.patch.object(nebius_pod, 'serial_text', lambda p, s, q, **k: seen.append((q, k)) or ''):
            nebius_pod.tunnel_lines(PROJECT, 1.0)
            nebius_pod.file_lines(PROJECT, 1.0)
        self.assertIn('MSOKC-(TUNNEL|HB)', seen[0][0])
        self.assertTrue(seen[0][1]['backward'])
        self.assertIn('MSOKC-FILE', seen[1][0])


class FakeNebius:
    """Nebius as nebius_pod.api sees it, with a real runner behind the 'tunnel'. The fake VM reads the user-data."""

    def __init__(self, root, gpus=H200, topo=None, create_error=None, keep=False, lost_reply=False, tunnel_dead=False,
                 keep_disks=False, state_after=None, quota_free=8, ops_fail=None, states=None, policy_no_id=False,
                 policy_states=None, quota_name='compute.instance.gpu.h200', quota_type='compute.instance.gpu.h200', spot_after=None,
                 quota_desc='Total NVIDIA H200 GPUs', not_yet=0, kill_on_stop=False, ops_status=None, advice=None):
        self.root, self.gpus, self.topo = root, gpus, topo
        self.create_error, self.keep, self.lost_reply, self.tunnel_dead = create_error, keep, lost_reply, tunnel_dead
        self.keep_disks, self.state_after, self.quota_free = keep_disks, state_after, quota_free
        self.calls, self.created, self.deleted, self.instances, self.disks, self.policies = [], [], [], {}, {}, {}
        self.policy_calls = []
        self.states, self.ops_fail, self.policy_no_id, self.policy_states = states, ops_fail, policy_no_id, policy_states
        self.quota_name, self.quota_type, self.spot_after, self.quota_desc = quota_name, quota_type, spot_after, quota_desc
        self.ops_status, self.advice = ops_status, advice
        self.kill_on_stop = kill_on_stop  # the VM dies with its state: the runner and the tunnel go
        self.not_yet = not_yet  # the first N reads of a new instance answer 404 with an empty body
        self.spot_reads = 0
        self.server = self.runner = None
        self.port = free_port()
        self.guard = FakeGuard()
        self.env = {}

    def api(self, method, path, params=None, body=None, host=nebius_pod.API_BASE, timeout=30, public=False):
        self.calls.append((method, path))
        if path == '/billing/v1alpha1/spot-price':
            self.spot_reads += 1
            if self.spot_after is not None and self.spot_reads > self.spot_after[0]:
                return {'items': [dict(i, price={'value': str(self.spot_after[1])}) for i in SPOT['items']]}
            return SPOT
        if path == '/compute/v1/platforms':
            return {'items': [{'metadata': {'name': 'gpu-h200-sxm'}, 'status': {'allowedForPreemptibles': True},
                               'spec': {'gpuCountQuotaType': self.quota_type, 'presets': [{'name': '8gpu-128vcpu-1600gb', 'resources': {'gpuCount': 8}},
                                                    {'name': '1gpu-16vcpu-200gb', 'resources': {'gpuCount': 1}}]}}]}
        if path == '/iam/v2/projects/%s' % PROJECT:
            return {'metadata': {'id': PROJECT, 'parentId': 'tenant-e00faketenant1', 'region': 'eu-north1'}}
        if path == '/iam/v2/projects/%s' % OTHER_PROJECT:
            return {'metadata': {'id': OTHER_PROJECT, 'parentId': 'tenant-e00faketenant1', 'region': 'eu-west1'}}
        if path == '/iam/v2/projects':
            return {'items': [{'metadata': {'id': PROJECT, 'name': 'default-project-eu-north1', 'region': 'eu-north1'}},
                              {'metadata': {'id': OTHER_PROJECT, 'name': 'default-project-eu-west1', 'region': 'eu-west1'}},
                              {'metadata': {'id': 'project-e00extra0001', 'name': 'other-eu-west1', 'region': 'eu-west1'}}]}
        if path == '/capacity/v1/resource-advice':
            return {'items': self.advice if self.advice is not None else default_advice()}
        if path == '/quotas/v1/quota-allowances':
            tenant = params['parentId'].startswith('tenant-')
            limits = {self.quota_type: 8, 'compute.instance.count': 2, 'compute.instance.preemptible.count': 2,
                      'compute.disk.count': 4, 'compute.disk.size.network-ssd-non-replicated': 4 << 40,
                      'compute.disk.size.network-ssd': 4 << 40, 'compute.gpucluster.count': 5}
            if self.quota_name != self.quota_type:
                limits[self.quota_name] = limits.pop(self.quota_type)
            items = []
            for name, limit in limits.items():
                spec = {'region': 'eu-north1'}
                status = {'description': self.quota_desc}
                if tenant:
                    spec['limit'] = str(limit)
                if name == self.quota_name and not tenant and self.quota_free < 8:
                    status['usage'] = str(8 - self.quota_free)
                items.append({'metadata': {'name': name, 'region': 'eu-north1'}, 'spec': spec, 'status': status})
            items.append({'metadata': {'name': 'compute.instance.gpu.h200'}, 'spec': {'region': 'eu-west1', 'limit': '8'},
                          'status': {}})
            return {'items': items}
        if path == '/vpc/v1/subnets':
            return {'items': [{'metadata': {'id': 'vpcsubnet-aaa111'}, 'status': {'default': True}}]}
        if path == '/vpc/v1/allocations':
            return {'items': []}
        if method == 'GET' and path == '/compute/v1/instances':
            return {'items': list(self.instances.values())}
        if method == 'POST' and path == '/compute/v1/instances':
            return self.create(body)
        if path.startswith('/compute/v1/instances/operations/'):
            if self.ops_status:
                return {'id': path.rsplit('/', 1)[1], 'createdAt': 'then', 'finishedAt': 'now', 'status': self.ops_status,
                        'request': {'spec': {'cloudInitUserData': 'SECRETDATA'}}, 'requestHeaders': {'x': 'SECRETDATA'},
                        'resourceId': 'computeinstance-e00fake001'}
            if self.ops_fail:
                return {'id': path.rsplit('/', 1)[1], 'finishedAt': 'now', 'status': {'code': 8, 'message': self.ops_fail}}
            return {'id': path.rsplit('/', 1)[1], 'finishedAt': 'now', 'status': {}}
        if path.startswith('/compute/v1/instances/'):
            instance_id = path.rsplit('/', 1)[1]
            if method == 'GET':
                if instance_id not in self.instances:
                    raise nebius_pod.NebiusError(404, 'not found', 5)
                record = self.instances[instance_id]
                n = len([c for c in self.calls if c == ('GET', path)])
                if n <= self.not_yet:
                    raise nebius_pod.NebiusError(404, '', None, 'GET api.nebius.cloud' + path)
                if self.state_after is not None and self.state_after[0] <= n:
                    record['status']['state'] = self.state_after[1]
                    if self.kill_on_stop:
                        self.close()
                if self.states is not None:
                    record['status']['state'] = self.states[min(n, len(self.states)) - 1]
                return record
            if method == 'DELETE':
                return self.delete(instance_id)
        if method == 'GET' and path == '/compute/v1/disks':
            return {'items': list(self.disks.values())}
        if path.startswith('/compute/v1/disks/') and method == 'DELETE':
            self.disks.pop(path.rsplit('/', 1)[1], None)
            return {'id': 'operation-d'}
        if method == 'POST' and path == '/billing/v1/pricing-policies':
            self.policy_calls.append(('create', body))
            policy_id = 'pricingpolicy-p%03d' % (len(self.policies) + 1)
            self.policies[policy_id] = dict(metadata=dict(id=policy_id, name=body['metadata']['name']), spec=body,
                                            status=dict(state='STATE_ACTIVE', schedulingState='SCHEDULING_STATE_ALLOWED',
                                                        runningVmCount='0'), reads=0)
            return {'id': 'operation-p'} if self.policy_no_id else {'id': 'operation-p', 'resourceId': policy_id}
        if method == 'GET' and path == '/billing/v1/pricing-policies':
            return {'items': [{k: v for k, v in p.items() if k != 'reads'} for p in self.policies.values()]}
        if path == '/billing/v1/pricing-policies/get-by-name':
            for policy in self.policies.values():
                if policy['metadata']['name'] == params['name']:
                    return {k: v for k, v in policy.items() if k != 'reads'}
            raise nebius_pod.NebiusError(404, 'not found', 5)
        if path.startswith('/billing/v1/pricing-policies/'):
            policy_id = path.rsplit('/', 1)[1]
            if method == 'GET':
                if policy_id not in self.policies:
                    raise nebius_pod.NebiusError(404, 'gone', 5)
                policy = self.policies[policy_id]
                policy['reads'] += 1
                if self.policy_states:
                    state, scheduling = self.policy_states[min(policy['reads'], len(self.policy_states)) - 1]
                    policy['status'].update(state=state, schedulingState=scheduling)
                return {k: v for k, v in policy.items() if k != 'reads'}
            if method == 'DELETE':
                self.policy_calls.append(('delete', policy_id))
                self.policies.pop(policy_id, None)
                return {'id': 'operation-q'}
        raise AssertionError((method, path))

    def create(self, body):
        self.created.append(body)
        if self.create_error:
            raise nebius_pod.NebiusError(400, 'quota exceeded', 8)
        instance_id = 'computeinstance-e00fake%03d' % len(self.created)
        files = parse_files(body['spec']['cloudInitUserData'])
        self.env = dict(line.split('=', 1) for line in files['/opt/msokc/env'][1].decode().splitlines())
        self.instances[instance_id] = dict(
            metadata=dict(id=instance_id, name=body['metadata']['name'], parentId=body['metadata']['parentId']),
            spec=body['spec'], status=dict(state='RUNNING', networkInterfaces=[
                {'publicIpAddress': {'address': '203.0.113.7/32'}}]))
        for kind in ('bootDisk',):
            self.add_disk(instance_id, body['spec'][kind]['managedDisk']['name'])
        for disk in body['spec']['secondaryDisks']:
            self.add_disk(instance_id, disk['managedDisk']['name'])
        runner_env = dict(self.env)
        self.runner = vast_runner.VastRunner(runner_env, root=self.root)
        self.runner.update(gpus=self.gpus, ram={'MemTotal': 2000.0}, topo=self.topo)
        if not self.tunnel_dead:
            self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.runner.update(tunnel='http://127.0.0.1:%d' % self.port)
        job_env = dict(PATH=os.environ.get('PATH', ''), HOME=os.environ.get('HOME', '/root'), **runner_env)  # as in the container
        vast_runner.take_env(job_env)
        threading.Thread(target=self.runner.start, args=(runner_env, job_env), daemon=True).start()
        if self.lost_reply:
            raise RuntimeError('Nebius request failed (timeout); credentials and reply withheld')
        return {'id': 'operation-c', 'resourceId': instance_id}

    def add_disk(self, instance_id, name):
        disk_id = 'computedisk-e00%s' % hashlib.sha256(name.encode()).hexdigest()[:8]
        self.disks[disk_id] = dict(metadata=dict(id=disk_id, name=name), status=dict(managedBy=instance_id))

    def delete(self, instance_id):
        self.deleted.append(instance_id)
        if not self.keep:
            self.instances.pop(instance_id, None)
            if not self.keep_disks:
                for disk_id, disk in list(self.disks.items()):
                    if disk['status']['managedBy'] == instance_id:
                        del self.disks[disk_id]
            self.close()
        return {'id': 'operation-x'}

    def tunnel(self, project, since):
        if self.runner is None:
            return ''
        url = self.runner.tunnel
        return 'MSOKC-START\nMSOKC-TUNNEL %s %s\n' % (url, vast_runner.tag(self.runner.secret, url))

    def files(self, project, since):
        if self.runner is None or self.runner.state not in batch_runner.TERMINAL:
            return ''
        return '\n'.join(vast_runner.result_lines(self.runner, self.runner.secret)) + '\n'

    def close(self):
        if self.runner is not None:
            self.runner.kill_job(grace=1)
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


class FlowBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # a job thread may still write
        self.addCleanup(self.tmp.cleanup)
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.out = Path(self.tmp.name, 'results')
        self.jobs = Path(self.tmp.name, 'jobs')
        nebius_pod.API_ERRORS.clear()
        nebius_pod.BORN.clear()
        nebius_pod.RAN.clear()
        nebius_pod.CREATE_OPS.clear()
        nebius_pod.PROJECT_INFO.clear()
        nebius_pod.FAILED_OPS.clear()
        batch_pod.SECRETS[:] = []
        env = mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)})
        env.start()
        self.addCleanup(env.stop)

    def launch(self, fake, command='true', *extra, env=None, argv=None, arm=None, patches=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        base = {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT, 'HF_TOKEN': HF,
                'MSOKC_JOBS_HOME': str(self.jobs)}
        base.update(env or {})
        arm = arm or (lambda *a, **k: fake.guard)
        with mock.patch.object(nebius_pod, 'api', fake.api), mock.patch.object(nebius_pod, 'tunnel_lines', fake.tunnel), \
                mock.patch.object(nebius_pod, 'file_lines', fake.files), mock.patch.object(nebius_pod, 'arm_guard', arm), \
                mock.patch.object(nebius_pod, 'guard_pids', lambda i: []), mock.patch.object(nebius_pod, 'REPO', self.repo), \
                mock.patch.object(vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z')), \
                mock.patch.multiple(nebius_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1, GONE_EVERY=0.05,
                                    GONE_LIMIT=1, RECHECK_SECONDS=0, LOST_LIMIT=1, PRICE_EVERY=0.05,
                                    **{k: v for k, v in (patches or {}).items() if k != 'SYNC_MIN_AGE'}), \
                mock.patch.object(pod_shared, 'SYNC_MIN_AGE', (patches or {}).get('SYNC_MIN_AGE', pod_shared.SYNC_MIN_AGE)), \
                mock.patch.object(nebius_pod.time, 'sleep', lambda s: REAL_SLEEP(min(s, 0.05))), \
                mock.patch.dict(os.environ, base), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = nebius_pod.main(argv or ['run', '--gpu', 'h200', '--minutes', '10', '--out', str(self.out),
                                                '--credit', '100', '--cmd', command, *extra])
            finally:
                fake.close()
        return code, stdout.getvalue() + stderr.getvalue()

    def summary(self):
        return json.loads((self.out / 'batch_vast' / 'summary.json').read_text())

    def non_get(self, fake):
        return [c for c in fake.calls if c[0] != 'GET']

    def assert_clean(self, fake, printed, *values):
        secret = fake.env['MSOKC_SECRET']
        for value in (secret, TOKEN, HF) + values:
            self.assertNotIn(value, printed)
            for path in self.out.rglob('*'):
                if path.is_file():
                    self.assertNotIn(value.encode(), path.read_bytes(), path)


class FlowTests(FlowBase):
    def test_create_poll_download_delete(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), gpus=H200 * 8, topo=vast_runner.parse_topology(
            '\tGPU0\tGPU1\nGPU0\t X \tNV18\nGPU1\tNV18\t X \n'))
        fake.runner_topo_ok = True
        command = 'mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/r.txt" && cp serving/bench/a.py "$JOB_OUT/"'
        code, printed = self.launch(fake, command, '--path', 'serving/bench', '--purpose', 'smoke', '--count', '1')
        self.assertEqual(code, 1, printed)  # 8 H200 reported for 1 asked: wrong GPUs, VM deleted
        self.assertIn('Wrong GPUs', printed)
        self.assertEqual(fake.deleted[:1], ['computeinstance-e00fake001'])

    def test_one_gpu_job_end_to_end(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        command = 'mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/r.txt" && cp serving/bench/a.py "$JOB_OUT/"'
        code, printed = self.launch(fake, command, '--path', 'serving/bench', '--purpose', 'smoke', '--count', '1',
                                    '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'sub' / 'r.txt').read_text(), 'hello')
        self.assertEqual((self.out / 'a.py').read_text(), 'print("bench")\n')
        summary = self.summary()
        self.assertTrue(summary['destroy_verified'])
        self.assertEqual(summary['via'], 'tunnel')
        self.assertEqual(fake.deleted[:1], ['computeinstance-e00fake001'])
        self.assertEqual(fake.instances, {})
        self.assertEqual(fake.disks, {})  # boot and workspace disks are gone
        self.assertTrue(fake.guard.terminated)
        self.assertEqual(job_record.ids('nebius'), [])
        body = fake.created[0]
        self.assertEqual(body['metadata']['name'][:13], 'msokc-nebius-')
        self.assertEqual(body['spec']['resources']['preset'], '1gpu-16vcpu-200gb')
        self.assertRegex(summary['spend_line'], r'^\| \d\d:\d\d-\d\d:\d\d \| nebius computeinstance-e00fake001 \| '
                                                r'1× H200 SXM on-demand, \$5\.\d\d/h \(Nebius, eu-north1\) \| [\d.]+ \| '
                                                r'about \$[\d.]+ \| smoke \| done \(exit 0\); delete verified \|$')
        # the token goes to the VM inside the user-data and nowhere else
        self.assertEqual(fake.env['HF_TOKEN'], HF)
        self.assert_clean(fake, printed)

    def test_the_job_sees_the_hf_token_and_no_nebius_variable(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'printf "%s" "$HF_TOKEN" > "$JOB_OUT/t.txt"; env | grep -c NEBIUS > "$JOB_OUT/n.txt"; true',
                                    '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 't.txt').read_text(), HF)
        self.assertEqual((self.out / 'n.txt').read_text().strip(), '0')

    def test_cap_policy_is_made_first_and_deleted_last(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 0, printed)
        self.assertEqual([c[0] for c in fake.policy_calls], ['create', 'delete'])
        spec = fake.created[0]['spec']
        self.assertEqual(spec['spotPricingPolicy'], {'id': 'pricingpolicy-p001'})
        self.assertNotIn('followsSpotPrice', spec)
        self.assertEqual(spec['preemptible'], {'onPreemption': 'STOP'})
        self.assertEqual(fake.policies, {})
        order = [c for c in self.non_get_names(fake)]
        self.assertLess(order.index('POST /billing/v1/pricing-policies'), order.index('POST /compute/v1/instances'))
        self.assertLess(order.index('DELETE /compute/v1/instances/computeinstance-e00fake001'),
                        order.index('DELETE /billing/v1/pricing-policies/pricingpolicy-p001'))

    def non_get_names(self, fake):
        return ['%s %s' % c for c in fake.calls if c[0] != 'GET']

    def test_dry_run_with_credentials_creates_nothing_and_prints_no_secret(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.non_get(fake), [])
        self.assertFalse(self.out.exists())
        self.assertNotIn(HF, printed)
        self.assertNotIn(TOKEN, printed)
        self.assertIn('HF_TOKEN=<hidden, %d chars>' % len(HF), printed)
        self.assertIn('"recoveryPolicy": "FAIL"', printed)
        self.assertIn('POST   https://api.nebius.cloud/compute/v1/instances', printed)
        self.assertIn('readable by the owner of the Nebius account', printed)
        self.assertEqual(job_record.ids('nebius'), [])

    def test_dry_run_with_nothing_set_works_offline_of_the_account(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        clean = {k: '' for k in ('NEBIUS_IAM_TOKEN', 'NEBIUS_CREDENTIALS', 'NEBIUS_PROJECT_ID')}
        code, printed = self.launch(fake, 'true', '--dry-run', env=clean)
        self.assertEqual(code, 0, printed)
        self.assertNotIn(HF, printed)
        self.assertEqual([c for c in fake.calls if c[1] != '/billing/v1alpha1/spot-price'], [])

    def test_low_or_missing_credit_creates_nothing(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', argv=['run', '--gpu', 'h200', '--minutes', '10', '--out', str(self.out),
                                                         '--credit', '8', '--cmd', 'true'])
        self.assertEqual(code, 2, printed)
        self.assertIn('floor', printed)
        self.assertEqual(self.non_get(fake), [])
        code, printed = self.launch(fake, 'true', argv=['run', '--gpu', 'h200', '--minutes', '10', '--out', str(self.out),
                                                         '--cmd', 'true'])
        self.assertEqual(code, 2, printed)
        self.assertIn('no balance', printed)
        self.assertEqual(fake.created, [])

    def test_over_max_price_or_minutes_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--max-price', '20')
        self.assertEqual(code, 2, printed)
        self.assertIn('--max-price', printed)
        for minutes in ('5', '300'):
            code, printed = self.launch(fake, 'true', argv=['run', '--gpu', 'h200', '--minutes', minutes, '--out',
                                                             str(self.out), '--credit', '100', '--cmd', 'true'])
            self.assertEqual(code, 2, printed)
            self.assertIn('--minutes', printed)
        self.assertEqual(fake.created, [])

    def test_preemptible_above_its_cap_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--preemptible', '--max-price', '10', '--count', '1',
                                    '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)  # 1 GPU at $2 fits $10
        fake = FakeNebius(str(Path(self.tmp.name, 'pod2')))
        code, printed = self.launch(fake, 'true', '--preemptible', '--max-price', '10', '--region', 'eu-west1',
                                    argv=['run', '--gpu', 'h200', '--minutes', '10', '--out', str(Path(self.tmp.name, 'o2')),
                                          '--credit', '100', '--cmd', 'true', '--preemptible', '--max-price', '10',
                                          '--region', 'eu-west1'])
        self.assertEqual(code, 2, printed)
        self.assertEqual(fake.created, [])

    def test_user_data_over_the_limit_is_refused_before_any_call(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        (self.repo / 'serving' / 'bench' / 'big.bin').write_bytes(os.urandom(30_000))
        code, printed = self.launch(fake, 'true', '--path', 'serving/bench')
        self.assertEqual(code, 2, printed)
        self.assertIn('at most 32768', printed)
        self.assertEqual(fake.calls, [])  # not even a read

    def test_boot_script_deadline_arithmetic(self):
        lines = nebius_pod.BOOT_SH.splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith('now=$(date +%s)'))
        end = next(i for i, l in enumerate(lines) if l.startswith('left=$(( left + GRACE ))'))
        snippet = '\n'.join(lines[start:end + 1])
        for deadline_in, minutes, want in ((600, 40, 600 + 120), (99999, 10, 600 + 120), (-50, 40, 60 + 120)):
            script = 'GRACE=120\nDEADLINE=$(( $(date +%%s) + %d ))\nMINUTES=%d\nset -u\n%s\necho $left\n' % (
                deadline_in, minutes, snippet)
            out = subprocess.run(['bash', '-c', script], capture_output=True, text=True).stdout.strip()
            self.assertAlmostEqual(int(out), want, delta=2)

    def test_a_bundle_holding_our_token_is_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        (self.repo / 'serving' / 'bench' / 'oops.py').write_text('X = "%s"\n' % HF)
        code, printed = self.launch(fake, 'true', '--path', 'serving/bench')
        self.assertEqual(code, 2, printed)
        self.assertNotIn(HF, printed)
        self.assertEqual(fake.created, [])

    def test_missing_quota_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), quota_free=4)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 2, printed)
        self.assertIn('quota', printed)
        self.assertEqual(fake.created, [])

    def test_require_hf_token(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--require-hf-token', env={'HF_TOKEN': ''})
        self.assertEqual(code, 2, printed)
        self.assertEqual(fake.created, [])

    def test_failed_job_still_fetches_and_deletes(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'echo partial > "$JOB_OUT/p.txt"; exit 3', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertEqual((self.out / 'p.txt').read_text(), 'partial\n')
        self.assertTrue(self.summary()['destroy_verified'])
        self.assertEqual(fake.disks, {})

    def test_wrong_gpus_delete(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), gpus=[{'name': 'NVIDIA H200 NVL'}])
        code, printed = self.launch(fake, 'sleep 5', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('Wrong GPUs', printed)
        self.assertEqual(fake.deleted[:1], ['computeinstance-e00fake001'])

    def test_eight_without_nvlink_everywhere_delete(self):
        split = '\tGPU0\tGPU1\tGPU2\nGPU0\t X \tNV4\tSYS\nGPU1\tNV4\t X \tSYS\nGPU2\tSYS\tSYS\t X \n'
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), gpus=H200 * 8, topo=vast_runner.parse_topology(split))
        code, printed = self.launch(fake, 'sleep 5')
        self.assertEqual(code, 1, printed)
        self.assertIn('NVLink', printed)
        self.assertEqual(fake.deleted[:1], ['computeinstance-e00fake001'])

    def test_a_preempted_vm_is_noticed_and_cleaned_up(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), state_after=(4, 'STOPPED'))
        code, printed = self.launch(fake, 'sleep 30', '--count', '1', '--workspace-gib', '186', '--preemptible')
        self.assertEqual(code, 1, printed)
        self.assertIn('left RUNNING: STOPPED', printed)
        self.assertEqual(fake.policy_calls, [])  # no pricing policy unless --cap-policy
        self.assertEqual(fake.instances, {})
        self.assertEqual(fake.policies, {})

    def test_refused_create_is_exit_4_and_leaves_no_policy(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), create_error=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 4, printed)
        self.assertEqual(fake.policies, {})  # the policy made before the failed create is deleted
        self.assertEqual([c[0] for c in fake.policy_calls], ['create', 'delete'])
        self.assertEqual(job_record.ids('nebius'), [])

    def test_lost_reply_deletes_the_vm_found_by_name(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), lost_reply=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('found by name', printed)
        self.assertEqual(fake.instances, {})
        self.assertEqual(fake.disks, {})

    def test_disks_left_behind_are_deleted_and_checked(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), keep_disks=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertEqual(fake.disks, {})

    def test_unverified_delete_is_exit_3_and_keeps_the_guard_and_record(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), keep=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 3, printed)
        self.assertIn('DELETE NOT CONFIRMED', printed)
        self.assertFalse(fake.guard.terminated)
        self.assertEqual(job_record.ids('nebius'), ['computeinstance-e00fake001'])
        self.assertFalse(self.summary()['destroy_verified'])

    def test_failure_after_create_still_deletes(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        with mock.patch.object(job_record, 'write', side_effect=OSError('disk full')):
            code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertEqual(fake.instances, {})
        self.assertEqual(fake.disks, {})

    def test_results_come_from_the_serial_log_when_the_tunnel_breaks(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        original = fake.create

        def create(body):
            reply = original(body)
            threading.Thread(target=lambda: (REAL_SLEEP(0.6), fake.server and fake.server.shutdown()), daemon=True).start()
            return reply
        fake.create = create
        code, printed = self.launch(fake, 'printf small > "$JOB_OUT/s.txt"', '--count', '1', '--workspace-gib', '186')
        self.assertIn(code, (0, 1), printed)
        self.assertEqual((self.out / 's.txt').read_text(), 'small')
        self.assertEqual(fake.instances, {})

    def test_an_uploaded_file_reaches_the_job(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'cp serving/bench/a.py "$JOB_OUT/got.py"', '--count', '1', '--workspace-gib', '186',
                                    '--upload', 'serving/bench/a.py')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'got.py').read_text(), 'print("bench")\n')

    def test_tunnel_routes_restored(self):
        before = batch_pod.proxy_base
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertIs(batch_pod.proxy_base, before)

    def test_choices(self):
        for argv in (['run', '--gpu', 'h200', '--count', '2', '--minutes', '10', '--cmd', 'x', '--out', 'o'],
                     ['run', '--gpu', 'a100', '--minutes', '10', '--cmd', 'x', '--out', 'o'],
                     ['run', '--gpu', 'h200', '--region', 'mars1', '--minutes', '10', '--cmd', 'x', '--out', 'o']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                nebius_pod.main(argv)

    def test_h100_only_in_eu_north1(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', argv=['run', '--gpu', 'h100', '--region', 'eu-west1', '--minutes', '10',
                                                        '--out', str(self.out), '--credit', '100', '--cmd', 'true'])
        self.assertEqual(code, 2, printed)
        self.assertIn('eu-north1', printed)


class ProbeTests(FlowBase):
    def run_probe(self, fake, lines):
        stdout = io.StringIO()
        base = {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT, 'MSOKC_JOBS_HOME': str(self.jobs)}
        with mock.patch.object(nebius_pod, 'api', fake.api), mock.patch.object(nebius_pod, 'serial_text', lines), \
                mock.patch.multiple(nebius_pod, POLL_SECONDS=0.05, GONE_EVERY=0.05, GONE_LIMIT=1, RECHECK_SECONDS=0), \
                mock.patch.object(nebius_pod.time, 'sleep', lambda s: REAL_SLEEP(min(s, 0.02))), \
                mock.patch.dict(os.environ, base), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            code = nebius_pod.main(['probe', '--credit', '100', '--minutes', '10', '--user-data-kb', '30'])
        return code, stdout.getvalue()

    def test_a_tagged_line_passes_the_probe_and_the_vm_is_deleted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        original = fake.create
        created = {}

        def create(body):
            files = parse_files(body['spec']['cloudInitUserData'])
            created['key'] = dict(l.split('=', 1) for l in files['/opt/msokc/env'][1].decode().splitlines())['PROBE_KEY']
            created['size'] = len(body['spec']['cloudInitUserData'])
            fake.created.append(body)
            iid = 'computeinstance-e00probe1'
            fake.instances[iid] = dict(metadata=dict(id=iid, name=body['metadata']['name']), spec=body['spec'],
                                       status=dict(state='RUNNING'))
            fake.add_disk(iid, body['spec']['bootDisk']['managedDisk']['name'])
            return {'id': 'op', 'resourceId': iid}
        fake.create = create

        def lines(project, since, query, **k):
            if 'MSOKC-PROBE' not in query or not created:
                return ''
            facts = '3 gpus=1 docker=27.0 write=1.1_GB/s user_data_bytes=40123'
            return 'MSOKC-PROBE %s %s\n' % (facts, vast_runner.tag(created['key'], facts))
        code, printed = self.run_probe(fake, lines)
        self.assertEqual(code, 0, printed)
        self.assertIn('probe PASSED', printed)
        self.assertGreater(created['size'], 29_000)  # padded to the asked size
        self.assertEqual((fake.instances, fake.disks), ({}, {}))
        self.assertNotIn(created['key'], printed)

    def test_no_line_fails_the_probe_but_still_deletes(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        original = fake.create

        def create(body):
            fake.created.append(body)
            iid = 'computeinstance-e00probe2'
            fake.instances[iid] = dict(metadata=dict(id=iid, name=body['metadata']['name']), spec=body['spec'],
                                       status=dict(state='RUNNING'))
            return {'id': 'op', 'resourceId': iid}
        fake.create = create
        with mock.patch.object(nebius_pod, 'POLL_SECONDS', 0.01), mock.patch.object(nebius_pod.time, 'monotonic',
                                                                                  mock.Mock(side_effect=iter(
                                                                                      [0, 0, 0, 10_000] + [10_000] * 400))):
            code, printed = self.run_probe(fake, lambda *a, **k: '')
        self.assertEqual(code, 1, printed)
        self.assertIn('probe FAILED', printed)
        self.assertEqual(fake.instances, {})


class GuardTests(unittest.TestCase):
    def test_waits_then_deletes_the_vm_its_disks_and_its_policy(self):
        clock = [0.0]
        deleted = []
        state = dict(instances={'computeinstance-e00g': {'metadata': {'id': 'computeinstance-e00g'}}},
                     disks={'computedisk-e00d': {'metadata': {'id': 'computedisk-e00d', 'name': 'lbl-work'}, 'status': {}}})

        def api(method, path, params=None, **k):
            if method == 'DELETE':
                deleted.append((clock[0], path))
                if path.startswith('/compute/v1/instances/'):
                    state['instances'].clear()
                if path.startswith('/compute/v1/disks/'):
                    state['disks'].clear()
                return {}
            if path == '/compute/v1/instances':
                return {'items': list(state['instances'].values())}
            if path == '/compute/v1/disks':
                return {'items': list(state['disks'].values())}
            if path.startswith('/compute/v1/instances/'):
                if state['instances']:
                    return {'metadata': {'id': 'computeinstance-e00g'}}
                raise nebius_pod.NebiusError(404, 'gone', 5)
            raise AssertionError(path)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(nebius_pod, 'api', api), \
                mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT}):
            a = type('A', (), dict(instance_id='computeinstance-e00g', project=PROJECT, label='lbl',
                                   policy_id='pricingpolicy-p001', deadline_epoch=str(time.time() + 600),
                                   evidence=os.path.join(tmp, 'g.json')))()
            code = nebius_pod.cmd_guard(a, sleep=lambda s: clock.__setitem__(0, clock[0] + s), mono=lambda: clock[0])
            self.assertEqual(code, 0)
            self.assertGreaterEqual(deleted[0][0], 599)
            self.assertEqual([p for _, p in deleted], ['/compute/v1/instances/computeinstance-e00g',
                                                       '/billing/v1/pricing-policies/pricingpolicy-p001',
                                                       '/compute/v1/disks/computedisk-e00d'])
            self.assertEqual(json.loads(Path(tmp, 'g.json').read_text())['state'], 'destroyed')

    def test_far_deadline_refused_without_api(self):
        with mock.patch.object(nebius_pod, 'api', mock.Mock(side_effect=AssertionError)), \
                mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT}):
            code = nebius_pod.main(['guard', '--instance-id', 'computeinstance-e00g', '--project', PROJECT,
                                    '--deadline-epoch', str(time.time() + 99999), '--evidence', '/nonexistent/g.json'])
        self.assertEqual(code, 2)

    def test_bad_instance_id_refused(self):
        code = nebius_pod.main(['guard', '--instance-id', '123; rm -rf /', '--project', PROJECT, '--deadline-epoch', '1',
                                '--evidence', '/nonexistent/g.json'])
        self.assertEqual(code, 2)


class RecordAndAttachTests(FlowBase):
    def test_records_take_nebius_ids_and_stay_apart_from_vast(self):
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            rec = dict(provider='nebius', id='computeinstance-e00abc1', label='msokc-nebius-x', secret='5a' * 32,
                       out='/tmp/o', deadline_epoch=time.time() + 600, gpu='h200', count=8, created_epoch=time.time())
            path = job_record.write(rec)
            self.assertEqual(path.name, 'nebius-computeinstance-e00abc1.json')
            self.assertEqual(job_record.ids('nebius'), ['computeinstance-e00abc1'])
            self.assertEqual(job_record.ids('vast'), [])
            self.assertEqual(job_record.read('nebius', 'computeinstance-e00abc1')['gpu'], 'h200')
            for bad in ('../x', 'computeinstance-', 'x'):
                with self.assertRaises(job_record.NoRecord):
                    job_record.path('nebius', bad)

    def start_vm(self, fake, command, minutes=10):
        """A VM the way `run` would have left it after its launcher died: running, with a job record."""
        secret = '5a' * 32
        bundle, digest = batch_pod.build_bundle(self.repo, [])
        deadline = time.time() + minutes * 60
        env = nebius_pod.instance_env(bundle, digest, command, secret, deadline, minutes, 60, 1, 0, HF)
        label = 'msokc-nebius-attach-test'
        body = nebius_pod.create_body(PROJECT, label, 'gpu-h200-sxm', '1gpu-16vcpu-200gb', 'vpcsubnet-aaa111', 186, 100,
                                      nebius_pod.render(nebius_pod.files_for(env, 'img', deadline, minutes)))
        instance_id = fake.create(body)['resourceId']
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            job_record.write(dict(provider='nebius', id=instance_id, label=label, secret=secret, out=str(self.out),
                                  deadline_epoch=deadline, gpu='h200', count=1, created_epoch=time.time() - 30,
                                  rate_per_hour=5.5, once=0.0, uploads_sent=True, kind='on-demand', where='eu-north1',
                                  purpose='attach test', project_id=PROJECT, policy_id=''))
        return instance_id

    def test_attach_with_a_live_vm_downloads_and_deletes(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        instance_id = self.start_vm(fake, 'echo kept > "$JOB_OUT/k.txt"')
        code, printed = self.launch(fake, argv=['attach', instance_id])
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'k.txt').read_text(), 'kept\n')
        self.assertEqual((fake.instances, fake.disks), ({}, {}))
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            self.assertEqual(job_record.ids('nebius'), [])
        self.assertTrue((self.out / 'batch_vast' / 'summary.json').exists())

    def test_attach_all_runs_every_record(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        instance_id = self.start_vm(fake, 'true')
        ran = []
        with mock.patch.object(job_record, 'attach_all', lambda script, provider, say, spawn=None: ran.append(
                (Path(script).name, provider)) or {instance_id: 0}):
            code, printed = self.launch(fake, argv=['attach', '--all'])
        self.assertEqual((code, ran), (0, [('nebius_pod.py', 'nebius')]), printed)

    def test_attach_when_the_vm_is_gone_says_so(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            job_record.write(dict(provider='nebius', id='computeinstance-e00gone1', label='msokc-nebius-x',
                                  secret='5a' * 32, out=str(self.out), deadline_epoch=time.time() + 600, gpu='h200',
                                  count=8, created_epoch=time.time() - 60, rate_per_hour=43.3, project_id=PROJECT))
        code, printed = self.launch(fake, argv=['attach', 'computeinstance-e00gone1'])
        self.assertEqual(code, 1, printed)
        self.assertIn('already gone', printed)
        self.assertEqual(job_record.ids('nebius'), [])

    def test_attach_without_a_record_is_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, argv=['attach', 'computeinstance-e00none1'])
        self.assertEqual(code, 2, printed)
        self.assertIn('results cannot be fetched', printed)


class ToolTests(FlowBase):
    def test_list_marks_records_and_leftovers(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        fake.instances['computeinstance-e00x1'] = dict(
            metadata=dict(id='computeinstance-e00x1', name='msokc-nebius-old'),
            spec=dict(resources=dict(platform='gpu-h200-sxm', preset='8gpu-128vcpu-1600gb')), status=dict(state='RUNNING'))
        fake.disks['computedisk-e00z'] = dict(metadata=dict(id='computedisk-e00z', name='msokc-nebius-lost-work'), status={})
        code, printed = self.launch(fake, argv=['list'])
        self.assertEqual(code, 0, printed)
        self.assertIn('no record', printed)
        self.assertIn('LEFTOVER DISK computedisk-e00z', printed)

    def test_destroy_verifies_and_status_reports(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        fake.instances['computeinstance-e00x2'] = dict(
            metadata=dict(id='computeinstance-e00x2', name='msokc-nebius-old'), spec=dict(resources={}, recoveryPolicy='FAIL'),
            status=dict(state='RUNNING'))
        fake.add_disk('computeinstance-e00x2', 'msokc-nebius-old-work')
        code, printed = self.launch(fake, argv=['status', 'computeinstance-e00x2'])
        self.assertEqual(code, 0, printed)
        self.assertIn('"state": "RUNNING"', printed)
        code, printed = self.launch(fake, argv=['destroy', 'computeinstance-e00x2'])
        self.assertEqual(code, 0, printed)
        self.assertIn('delete verified', printed)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))
        code, printed = self.launch(fake, argv=['status', 'computeinstance-e00x2'])
        self.assertEqual(code, 1)

    def test_bad_ids_refused(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        for command in ('status', 'destroy'):
            code, printed = self.launch(fake, argv=[command, '12; ls'])
            self.assertEqual(code, 2, printed)

    def test_price_needs_no_credentials(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        clean = {k: '' for k in ('NEBIUS_IAM_TOKEN', 'NEBIUS_CREDENTIALS', 'NEBIUS_PROJECT_ID')}
        code, printed = self.launch(fake, argv=['price', '--minutes', '40'], env=clean)
        self.assertEqual(code, 0, printed)
        self.assertIn('$ 5.40 per GPU hour', printed)
        self.assertIn('$ 2.00 per GPU hour', printed)
        self.assertIn('no credentials', printed)

    def test_reach_reports_each_host(self):
        def send(method, url, data=None, headers=None, bearer=None, timeout=30, opener=None):
            if 'spot-price' in url or url.endswith('/iam/v1/profiles'):
                return {}
            if 'auth.eu' in url:
                raise nebius_pod.NebiusError(400, 'bad')
            raise nebius_pod.NebiusError(401, 'invalid token')
        out = io.StringIO()
        with mock.patch.object(nebius_pod, 'send', send), contextlib.redirect_stdout(out):
            self.assertEqual(nebius_pod.cmd_reach(None), 0)
        self.assertEqual(out.getvalue().count('answers'), 5)
        with mock.patch.object(nebius_pod, 'send', side_effect=RuntimeError('Nebius request failed (URLError)')), \
                contextlib.redirect_stdout(out):
            self.assertEqual(nebius_pod.cmd_reach(None), 1)


class ErrorNamingTests(unittest.TestCase):
    """Every error names the call (method, host, path; never the query), also when the reply body is empty."""

    def opener(self, error=None, reply=b'{"ok": true}'):
        class Opener:
            def open(self, request, timeout=None):
                if error is not None:
                    raise error
                return contextlib.closing(io.BytesIO(reply))
        return Opener()

    def test_empty_404_names_the_call_and_says_the_body_was_empty(self):
        with self.assertRaises(nebius_pod.NebiusError) as caught:
            nebius_pod.send('GET', nebius_pod.LOGS_BASE + '/projects/p1/loki/api/v1/query_range?query=SECRETQUERY&start=1',
                            bearer=TOKEN, opener=self.opener(urllib_error(404, b'')))
        text = str(caught.exception)
        self.assertEqual(text, 'Nebius HTTP 404 on GET read.logging.api.nebius.cloud/projects/p1/loki/api/v1/query_range: '
                               '(empty reply body)')
        self.assertNotIn('SECRETQUERY', text)
        self.assertEqual(caught.exception.where, 'GET read.logging.api.nebius.cloud/projects/p1/loki/api/v1/query_range')
        self.assertTrue(caught.exception.missing)

    def test_json_error_text_follows_the_call(self):
        body = json.dumps({'code': 3, 'message': 'id is invalid'}).encode()
        with self.assertRaisesRegex(nebius_pod.NebiusError, r'HTTP 400 on POST api\.nebius\.cloud/compute/v1/instances: id is invalid'):
            nebius_pod.send('POST', nebius_pod.API_BASE + '/compute/v1/instances', b'{}', bearer=TOKEN,
                            opener=self.opener(urllib_error(400, body)))

    def test_a_reply_that_is_not_json_shows_its_start_masked(self):
        batch_pod.SECRETS.append(TOKEN)
        with self.assertRaises(nebius_pod.NebiusError) as caught:
            nebius_pod.send('GET', nebius_pod.API_BASE + '/x', bearer=TOKEN,
                            opener=self.opener(urllib_error(502, ('<html>bad gateway %s</html>' % TOKEN).encode())))
        self.assertIn('bad gateway', str(caught.exception))
        self.assertNotIn(TOKEN, str(caught.exception))

    def test_network_failures_and_odd_replies_name_the_call(self):
        import urllib.error
        with self.assertRaisesRegex(RuntimeError, r'request failed \(URLError\) on GET api\.nebius\.cloud/x;'):
            nebius_pod.send('GET', nebius_pod.API_BASE + '/x?a=SECRET', bearer=TOKEN,
                            opener=self.opener(urllib.error.URLError('down')))
        with self.assertRaisesRegex(RuntimeError, 'not JSON on GET api.nebius.cloud/x'):
            nebius_pod.send('GET', nebius_pod.API_BASE + '/x', bearer=TOKEN, opener=self.opener(reply=b'<html>'))

    def test_trace_prints_one_line_per_call_without_query_or_secret(self):
        batch_pod.SECRETS.append(TOKEN)
        err = io.StringIO()
        nebius_pod.TRACE['on'] = True
        try:
            with contextlib.redirect_stderr(err):
                nebius_pod.send('GET', nebius_pod.API_BASE + '/billing/v1alpha1/spot-price?pageSize=1000&x=SECRET7',
                                bearer=TOKEN, opener=self.opener())
                with self.assertRaises(nebius_pod.NebiusError):
                    nebius_pod.send('GET', nebius_pod.API_BASE + '/compute/v1/instances/computeinstance-e00x',
                                    bearer=TOKEN, opener=self.opener(urllib_error(404, b'')))
                import urllib.error
                with self.assertRaises(RuntimeError):
                    nebius_pod.send('GET', nebius_pod.API_BASE + '/y', opener=self.opener(urllib.error.URLError('x')))
        finally:
            nebius_pod.TRACE['on'] = False
        lines = err.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertRegex(lines[0], r'^\d\d:\d\d:\d\dZ TRACE GET api\.nebius\.cloud/billing/v1alpha1/spot-price 200 \d+ms$')
        self.assertRegex(lines[1], r' TRACE GET api\.nebius\.cloud/compute/v1/instances/computeinstance-e00x 404 \d+ms$')
        self.assertRegex(lines[2], r' TRACE GET api\.nebius\.cloud/y FAIL\(URLError\) \d+ms$')
        for text in (err.getvalue(),):
            self.assertNotIn('SECRET7', text)
            self.assertNotIn(TOKEN, text)
            self.assertNotIn('pageSize', text)

    def test_no_trace_by_default_and_the_flag_turns_it_on(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            nebius_pod.send('GET', nebius_pod.API_BASE + '/x', opener=self.opener())
        self.assertEqual(err.getvalue(), '')
        with mock.patch.object(nebius_pod, 'cmd_reach', lambda a: 0):
            nebius_pod.main(['reach', '--trace'])
            self.assertTrue(nebius_pod.TRACE['on'])
            nebius_pod.main(['reach'])
            self.assertFalse(nebius_pod.TRACE['on'])
        for command in (['run', '--gpu', 'h200', '--minutes', '10', '--cmd', 'x', '--out', 'o', '--trace'],
                        ['probe', '--trace'], ['debug-get', '/x', '--trace'], ['price', '--trace'], ['list', '--trace']):
            self.assertTrue(nebius_pod.parser().parse_args(command).trace)


class DebugGetTests(FlowBase):
    def test_get_prints_the_masked_reply(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, argv=['debug-get', '/iam/v2/projects/{project}'])
        self.assertEqual(code, 0, printed)
        self.assertIn('tenant-e00faketenant1', printed)
        self.assertEqual([c for c in fake.calls if c[0] != 'GET'], [])

    def test_logs_flag_sends_to_the_logging_host(self):
        seen = {}

        def api(method, path, params=None, body=None, host=None, **k):
            seen.update(method=method, path=path, params=params, host=host)
            return {'status': 'success'}
        with mock.patch.object(nebius_pod, 'api', api), mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN,
                                                                                        'NEBIUS_PROJECT_ID': PROJECT}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = nebius_pod.main(['debug-get', '/projects/{project}/loki/api/v1/labels', '--logs',
                                        '--param', 'start=1'])
        self.assertEqual(code, 0)
        self.assertEqual((seen['method'], seen['host'], seen['path'], seen['params']),
                         ('GET', nebius_pod.LOGS_BASE, '/projects/%s/loki/api/v1/labels' % PROJECT, {'start': '1'}))

    def test_only_plain_paths_and_params_are_accepted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        for argv in (['debug-get', '/a/../b'], ['debug-get', '/a?x=1'], ['debug-get', 'a'],
                     ['debug-get', '/a', '--param', 'novalue'], ['debug-get', '/a', '--param', 'bad key=1']):
            code, printed = self.launch(fake, argv=argv)
            self.assertEqual(code, 2, printed)
        self.assertEqual(fake.calls, [])

    def test_an_error_names_the_call(self):
        def api(*a, **k):
            raise nebius_pod.NebiusError(404, '', None, 'GET api.nebius.cloud/nope')
        with mock.patch.object(nebius_pod, 'api', api), mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN,
                                                                                        'NEBIUS_PROJECT_ID': PROJECT}):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = nebius_pod.main(['debug-get', '/nope'])
        self.assertEqual(code, 1)
        self.assertIn('HTTP 404 on GET api.nebius.cloud/nope: (empty reply body)', out.getvalue())


class SerialTolerance(FlowBase):
    """The probe of Nov 14 stopped two seconds after the create on 'Nebius HTTP 404:' with no body. The serial-log read
    and the instance read are now tolerant of 404 and of passing errors, within the time given."""

    def test_a_404_from_logging_is_no_lines_yet(self):
        nebius_pod.LOG_404['n'] = 0
        with mock.patch.object(nebius_pod, 'api', side_effect=nebius_pod.NebiusError(404, '', None, 'GET x/y')):
            self.assertEqual(nebius_pod.serial_text(PROJECT, 1.0, '|= "x"'), '')
        self.assertEqual(nebius_pod.LOG_404['n'], 1)
        for error in (nebius_pod.NebiusError(400, 'bad', None, 'GET x/y'), nebius_pod.NebiusError(500, '', None, 'GET x/y')):
            with mock.patch.object(nebius_pod, 'api', side_effect=error):
                with self.assertRaises(nebius_pod.NebiusError):
                    nebius_pod.serial_text(PROJECT, 1.0, '|= "x"')

    def test_the_limit_never_passes_1000(self):
        asked = []
        with mock.patch.object(nebius_pod, 'api', lambda m, p, params=None, **k: asked.append(params) or {}):
            nebius_pod.serial_text(PROJECT, 1.0, '|= "x"', limit=5000)
            nebius_pod.file_lines(PROJECT, 1.0)
            nebius_pod.tunnel_lines(PROJECT, 1.0)
        self.assertEqual([a['limit'] for a in asked], ['1000', '1000', '200'])

    def test_the_probe_goes_on_after_logging_errors_and_404s(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        created = {}
        original = fake.create

        def create(body):
            files = parse_files(body['spec']['cloudInitUserData'])
            created['key'] = dict(l.split('=', 1) for l in files['/opt/msokc/env'][1].decode().splitlines())['PROBE_KEY']
            fake.created.append(body)
            iid = 'computeinstance-e00probe4'
            fake.instances[iid] = dict(metadata=dict(id=iid, name=body['metadata']['name']), spec=body['spec'],
                                       status=dict(state='RUNNING'))
            fake.add_disk(iid, body['spec']['bootDisk']['managedDisk']['name'])
            return {'id': 'op', 'resourceId': iid}
        fake.create = create
        answers = iter([nebius_pod.NebiusError(404, '', None, 'GET read.logging.api.nebius.cloud/p'),
                        nebius_pod.NebiusError(503, 'busy', None, 'GET read.logging.api.nebius.cloud/p'),
                        RuntimeError('Nebius request failed (URLError) on GET read.logging.api.nebius.cloud/p'), 'LINE'])

        def lines(project, since, query, **k):
            answer = next(answers, 'LINE')
            if isinstance(answer, Exception):
                if isinstance(answer, nebius_pod.NebiusError) and answer.code == 404:
                    nebius_pod.LOG_404['n'] += 1
                    return ''
                raise answer
            facts = '3 gpus=1'
            return 'MSOKC-PROBE %s %s\n' % (facts, vast_runner.tag(created['key'], facts))
        nebius_pod.LOG_404['n'] = 0
        stdout = io.StringIO()
        with mock.patch.object(nebius_pod, 'api', fake.api), mock.patch.object(nebius_pod, 'serial_text', lines), \
                mock.patch.multiple(nebius_pod, POLL_SECONDS=0.05, GONE_EVERY=0.05, GONE_LIMIT=1, RECHECK_SECONDS=0), \
                mock.patch.object(nebius_pod.time, 'sleep', lambda s: REAL_SLEEP(min(s, 0.02))), \
                mock.patch.dict(os.environ, {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            code = nebius_pod.main(['probe', '--credit', '100', '--minutes', '10'])
        printed = stdout.getvalue()
        self.assertEqual(code, 0, printed)
        self.assertIn('the Logging host answered 404 for the serial stream', printed)
        self.assertIn('serial log read failed (will retry): Nebius HTTP 503 on GET read.logging.api.nebius.cloud/p: busy', printed)
        self.assertIn('probe PASSED', printed)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_an_instance_404_before_it_was_ever_seen_is_not_there_yet(self):
        nebius_pod.mark_created('computeinstance-e00n1')
        with mock.patch.object(nebius_pod, 'instance', lambda p, i: None):
            self.assertIsNone(nebius_pod.check_alive(PROJECT, 'computeinstance-e00n1'))
        with mock.patch.object(nebius_pod, 'instance', lambda p, i: {'metadata': {'id': i}, 'status': {'state': 'STARTING'}}):
            nebius_pod.check_alive(PROJECT, 'computeinstance-e00n1')  # seen now
        with mock.patch.object(nebius_pod, 'instance', lambda p, i: None):
            with self.assertRaisesRegex(RuntimeError, 'no longer knows'):
                nebius_pod.check_alive(PROJECT, 'computeinstance-e00n1')

    def test_an_instance_404_past_the_bound_fails(self):
        nebius_pod.mark_created('computeinstance-e00n2')
        nebius_pod.BORN['computeinstance-e00n2'] -= nebius_pod.START_STATE_LIMIT + 1
        with mock.patch.object(nebius_pod, 'instance', lambda p, i: None):
            with self.assertRaisesRegex(RuntimeError, 'no longer knows'):
                nebius_pod.check_alive(PROJECT, 'computeinstance-e00n2')

    def test_a_run_survives_empty_404s_on_the_first_instance_reads(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), not_yet=3)
        code, printed = self.launch(fake, 'sleep 1; printf ok > "$JOB_OUT/o.txt"', '--count', '1', '--workspace-gib', '186',
                                    '--trace')
        self.assertEqual(code, 0, printed)
        self.assertNotIn('no longer knows', printed)
        self.assertEqual((self.out / 'o.txt').read_text(), 'ok')
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_a_vm_that_stays_404_is_deleted_when_the_bound_passes(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), not_yet=10_000, tunnel_dead=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', patches=dict(START_STATE_LIMIT=0.5))
        self.assertEqual(code, 1, printed)
        self.assertIn('does not show the VM it created', printed)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))


class StartUpStateTests(FlowBase):
    """A new VM reads STOPPED, CREATING or STARTING for a while. That is start-up, not failure (the probe of Nov 14
    gave up one second after the create call because it read STOPPED)."""

    def record(self, state):
        return {'metadata': {'id': 'computeinstance-e00s1'}, 'status': {'state': state}}

    def check(self, state):
        with mock.patch.object(nebius_pod, 'instance', lambda p, i: self.record(state)):
            return nebius_pod.check_alive(PROJECT, 'computeinstance-e00s1')

    def test_start_up_states_pass_before_the_first_running(self):
        nebius_pod.mark_created('computeinstance-e00s1')
        for state in ('STOPPED', 'CREATING', 'STARTING', 'UPDATING', 'STOPPING', 'STOPPED'):
            self.assertEqual(self.check(state)['status']['state'], state)
        self.assertNotIn('computeinstance-e00s1', nebius_pod.RAN)
        self.check('RUNNING')
        self.assertIn('computeinstance-e00s1', nebius_pod.RAN)

    def test_after_running_stopping_or_stopped_means_it_left(self):
        nebius_pod.mark_created('computeinstance-e00s1')
        self.check('RUNNING')
        self.check('STARTING')  # a restart is not a loss
        for state in ('STOPPING', 'STOPPED', 'ERROR', 'DELETING'):
            with self.assertRaisesRegex(RuntimeError, 'left RUNNING: %s' % state):
                self.check(state)

    def test_error_or_deleting_before_running_fail_at_once(self):
        nebius_pod.mark_created('computeinstance-e00s1')
        for state in ('ERROR', 'DELETING'):
            with self.assertRaisesRegex(RuntimeError, 'went to %s before it ran' % state):
                self.check(state)

    def test_the_start_bound_ends_the_wait(self):
        nebius_pod.mark_created('computeinstance-e00s1')
        nebius_pod.BORN['computeinstance-e00s1'] -= 20
        with mock.patch.object(nebius_pod, 'START_STATE_LIMIT', 5):
            with self.assertRaisesRegex(RuntimeError, 'did not reach RUNNING within 5 s \\(state STOPPED\\)'):
                self.check('STOPPED')
        self.assertEqual(nebius_pod.START_STATE_LIMIT, 15 * 60)

    def test_a_failed_create_operation_ends_the_wait(self):
        nebius_pod.mark_created('computeinstance-e00s1', 'operation-x')
        with mock.patch.object(nebius_pod, 'operation_failed', lambda op: 'no capacity'):
            with self.assertRaisesRegex(RuntimeError, 'could not start the VM: no capacity'):
                self.check('STOPPED')

    def test_the_bound_counts_from_the_create_call(self):
        nebius_pod.BORN.clear()
        with mock.patch.object(nebius_pod.time, 'monotonic', lambda: 1000.0):
            self.check('STOPPED')  # first sight starts the clock
        with mock.patch.object(nebius_pod.time, 'monotonic', lambda: 1000.0 + nebius_pod.START_STATE_LIMIT - 1):
            self.check('STOPPED')
        with mock.patch.object(nebius_pod.time, 'monotonic', lambda: 1000.0 + nebius_pod.START_STATE_LIMIT + 1):
            with self.assertRaises(RuntimeError):
                self.check('STOPPED')

    def test_a_vm_that_reads_stopped_creating_starting_then_runs_finishes_the_job(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')),
                          states=['STOPPED', 'STOPPED', 'CREATING', 'STARTING', 'STARTING', 'STARTING', 'RUNNING'])
        code, printed = self.launch(fake, 'sleep 1.5; printf ok > "$JOB_OUT/o.txt"', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertNotIn('left RUNNING', printed)
        self.assertEqual((self.out / 'o.txt').read_text(), 'ok')
        self.assertIn('computeinstance-e00fake001', nebius_pod.RAN)  # it was seen RUNNING in the end
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_a_vm_that_never_starts_hits_the_bound_and_is_deleted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['STOPPED'], tunnel_dead=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186',
                                    patches=dict(START_STATE_LIMIT=0.6))
        self.assertEqual(code, 1, printed)
        self.assertIn('did not reach RUNNING', printed)
        self.assertIn('delete verified', printed)
        self.assertEqual(fake.deleted[:1], ['computeinstance-e00fake001'])
        self.assertEqual((fake.instances, fake.disks), ({}, {}))
        self.assertNotIn('computeinstance-e00fake001', nebius_pod.RAN)

    def test_a_vm_that_runs_and_then_stops_is_a_loss(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['STARTING', 'RUNNING', 'RUNNING', 'RUNNING', 'STOPPED'])
        code, printed = self.launch(fake, 'sleep 30', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('left RUNNING: STOPPED', printed)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_a_vm_in_error_before_it_ran_is_deleted_at_once(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['ERROR'], tunnel_dead=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('went to ERROR before it ran', printed)
        self.assertEqual(fake.instances, {})

    def test_a_failed_create_operation_is_reported_and_the_vm_deleted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['STOPPED'], tunnel_dead=True, ops_fail='no capacity')
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('could not start the VM: code 8 (RESOURCE_EXHAUSTED); message: no capacity', printed)
        self.assertEqual(fake.instances, {})

    def test_the_probe_waits_through_start_up_states(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['STOPPED', 'STOPPED', 'STARTING', 'RUNNING'])
        original = fake.create
        created = {}

        def create(body):
            files = parse_files(body['spec']['cloudInitUserData'])
            created['key'] = dict(l.split('=', 1) for l in files['/opt/msokc/env'][1].decode().splitlines())['PROBE_KEY']
            fake.created.append(body)
            iid = 'computeinstance-e00probe3'
            fake.instances[iid] = dict(metadata=dict(id=iid, name=body['metadata']['name']), spec=body['spec'],
                                       status=dict(state='STOPPED'))
            fake.add_disk(iid, body['spec']['bootDisk']['managedDisk']['name'])
            return {'id': 'op', 'resourceId': iid}
        fake.create = create
        reads = []

        def lines(project, since, query, **k):
            reads.append(1)
            if len(reads) < 4 or not created:
                return ''
            facts = '3 gpus=1 docker=27.0'
            return 'MSOKC-PROBE %s %s\n' % (facts, vast_runner.tag(created['key'], facts))
        stdout = io.StringIO()
        base = {'NEBIUS_IAM_TOKEN': TOKEN, 'NEBIUS_PROJECT_ID': PROJECT}
        with mock.patch.object(nebius_pod, 'api', fake.api), mock.patch.object(nebius_pod, 'serial_text', lines), \
                mock.patch.multiple(nebius_pod, POLL_SECONDS=0.05, GONE_EVERY=0.05, GONE_LIMIT=1, RECHECK_SECONDS=0), \
                mock.patch.object(nebius_pod.time, 'sleep', lambda s: REAL_SLEEP(min(s, 0.02))), \
                mock.patch.dict(os.environ, base), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
            code = nebius_pod.main(['probe', '--credit', '100', '--minutes', '10'])
        self.assertEqual(code, 0, stdout.getvalue())
        self.assertIn('probe PASSED', stdout.getvalue())
        self.assertEqual((fake.instances, fake.disks), ({}, {}))


class PreemptibleTests(FlowBase):
    """What Nebius needs for a preemptible VM: `preemptible: {onPreemption: STOP}`, `recoveryPolicy: FAIL`, and one of
    `followsSpotPrice: {}` or `spotPricingPolicy: {id: pricingpolicy-...}` (nebius/compute/v1/instance.proto)."""

    def test_default_is_follows_spot_price_and_no_other_object(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible')
        self.assertEqual(code, 0, printed)
        spec = fake.created[0]['spec']
        self.assertEqual((spec['preemptible'], spec['followsSpotPrice'], spec['recoveryPolicy']),
                         ({'onPreemption': 'STOP'}, {}, 'FAIL'))
        self.assertNotIn('spotPricingPolicy', spec)
        self.assertNotIn('onDemand', spec)
        self.assertEqual(fake.policy_calls, [])
        self.assertFalse([c for c in fake.calls if 'pricing-policies' in c[1]])

    def test_body_shape(self):
        body = nebius_pod.create_body(PROJECT, 'l', 'gpu-h200-sxm', '1gpu-16vcpu-200gb', 'vpcsubnet-a1b2c3', 186, 100, '',
                                      preemptible=True)
        self.assertEqual(sorted(k for k in body['spec'] if k in ('onDemand', 'followsSpotPrice', 'spotPricingPolicy',
                                                                  'preemptible')), ['followsSpotPrice', 'preemptible'])

    def test_dry_run_shows_follows_spot_price_and_no_policy_call(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--preemptible', '--dry-run')
        self.assertEqual(code, 0, printed)
        self.assertIn('"followsSpotPrice": {}', printed)
        self.assertNotIn('spotPricingPolicy', printed)
        self.assertNotIn('POST   https://api.nebius.cloud/billing/v1/pricing-policies', printed)
        self.assertIn('our own cap check', printed)
        code, printed = self.launch(fake, 'true', '--preemptible', '--cap-policy', '--dry-run')
        self.assertIn('spotPricingPolicy', printed)
        self.assertIn('POST   https://api.nebius.cloud/billing/v1/pricing-policies', printed)
        self.assertEqual(self.non_get(fake), [])

    def test_cap_policy_needs_preemptible(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--cap-policy')
        self.assertEqual(code, 2, printed)
        self.assertIn('--cap-policy needs --preemptible', printed)
        self.assertEqual(fake.calls, [])

    def test_max_price_is_checked_against_the_live_price_before_the_create(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible',
                                    '--max-price', '1.5')
        self.assertEqual(code, 2, printed)
        self.assertIn('above the cap', printed)
        self.assertEqual(fake.created, [])
        self.assertEqual(self.non_get(fake), [])

    def test_the_tool_deletes_the_vm_when_the_spot_price_passes_the_cap(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), spot_after=(1, 4.5))
        code, printed = self.launch(fake, 'sleep 30', '--count', '1', '--workspace-gib', '186', '--preemptible',
                                    '--max-price', '4')
        self.assertEqual(code, 1, printed)
        self.assertIn('spot price is $4.500 per GPU hour, above the cap $3.9', printed)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_price_watch_unit(self):
        prices = [2.0, 2.0, 6.0]
        with mock.patch.object(nebius_pod, 'spot_prices', lambda: {('gpu-h200-sxm', 'eu-north1'): prices.pop(0)}):
            watch = nebius_pod.price_watch('gpu-h200-sxm', 'eu-north1', 3.0, every=0)
            watch()
            watch()
            with self.assertRaisesRegex(RuntimeError, 'above the cap'):
                watch()
        with mock.patch.object(nebius_pod, 'spot_prices', side_effect=RuntimeError('down')):
            nebius_pod.price_watch('gpu-h200-sxm', 'eu-north1', 3.0, every=0)()  # a failed read is ignored
        reads = []
        with mock.patch.object(nebius_pod, 'spot_prices', lambda: reads.append(1) or {('gpu-h200-sxm', 'eu-north1'): 2.0}):
            watch = nebius_pod.price_watch('gpu-h200-sxm', 'eu-north1', 3.0)  # looks every PRICE_EVERY seconds
            for _ in range(5):
                watch()
        self.assertEqual(len(reads), 1)

    def test_policy_waits_until_active(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), policy_states=[
            ('STATE_CREATING', 'SCHEDULING_STATE_UNSPECIFIED'), ('STATE_CREATING', 'SCHEDULING_STATE_UNSPECIFIED'),
            ('STATE_ACTIVE', 'SCHEDULING_STATE_ALLOWED')])
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 0, printed)
        self.assertGreaterEqual(len([c for c in fake.calls if c == ('GET', '/billing/v1/pricing-policies/pricingpolicy-p001')]), 3)
        self.assertEqual(fake.policies, {})

    def test_policy_id_missing_from_the_reply_is_found_by_name(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), policy_no_id=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 0, printed)
        self.assertEqual(fake.created[0]['spec']['spotPricingPolicy'], {'id': 'pricingpolicy-p001'})
        self.assertEqual(fake.policies, {})

    def test_a_blocked_policy_stops_before_the_vm_and_is_deleted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), policy_states=[('STATE_ACTIVE', 'SCHEDULING_STATE_BLOCKED')])
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 4, printed)
        self.assertEqual(fake.created, [])
        self.assertEqual(fake.policies, {})

    def test_a_policy_never_ready_stops_before_the_vm_and_is_deleted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), policy_states=[('STATE_CREATING', 'SCHEDULING_STATE_UNSPECIFIED')])
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy',
                                    patches=dict(POLICY_READY_LIMIT=0.3))
        self.assertEqual(code, 4, printed)
        self.assertEqual((fake.created, fake.policies), ([], {}))

    def test_a_refused_create_removes_a_policy_whose_id_the_reply_never_gave(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), policy_no_id=True, create_error=True)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 4, printed)
        self.assertEqual(fake.policies, {})

    def test_a_bad_policy_id_is_refused_before_use(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        original = fake.api

        def api(method, path, *a, **k):
            reply = original(method, path, *a, **k)
            if method == 'POST' and path == '/billing/v1/pricing-policies':
                return {'id': 'op', 'resourceId': 'not an id'}
            if path == '/billing/v1/pricing-policies/get-by-name':
                raise nebius_pod.NebiusError(404, 'nothing', 5)
            return reply
        fake.api = api
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--preemptible', '--cap-policy')
        self.assertEqual(code, 4, printed)
        self.assertEqual(fake.created, [])
        self.assertEqual(fake.policies, {})  # the unusable id is never put in a URL; the policy goes by its name
        self.assertNotIn('not%20an%20id', ' '.join(c[1] for c in fake.calls))

    def leftovers(self, fake):
        for ident, name, running in (('pricingpolicy-aaa111', 'msokc-nebius-probe-20261114-000000-ab12-cap', '0'),
                                     ('pricingpolicy-bbb222', 'msokc-nebius-20261114-000100-cd34-cap', '1'),
                                     ('pricingpolicy-ccc333', 'someone-elses-policy', '0')):
            fake.policies[ident] = dict(metadata=dict(id=ident, name=name), spec={}, reads=0,
                                        status=dict(state='STATE_ACTIVE', schedulingState='SCHEDULING_STATE_ALLOWED',
                                                    runningVmCount=running))

    def test_policies_lists_only_ours_and_list_warns(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        self.leftovers(fake)
        code, printed = self.launch(fake, argv=['policies'])
        self.assertEqual(code, 0, printed)
        self.assertIn('pricingpolicy-aaa111', printed)
        self.assertIn('pricingpolicy-bbb222', printed)
        self.assertNotIn('someone-elses-policy', printed)
        self.assertEqual(self.non_get(fake), [])
        code, printed = self.launch(fake, argv=['list'])
        self.assertIn('LEFTOVER PRICING POLICY pricingpolicy-aaa111', printed)

    def test_policies_delete_removes_unused_ones_only_and_checks(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        self.leftovers(fake)
        code, printed = self.launch(fake, argv=['policies', '--delete'])
        self.assertEqual(code, 3, printed)  # one policy still has a running VM
        self.assertIn('deleted pricingpolicy-aaa111 and checked it is gone', printed)
        self.assertIn('pricingpolicy-bbb222 is used by a running VM', printed)
        self.assertEqual(sorted(fake.policies), ['pricingpolicy-bbb222', 'pricingpolicy-ccc333'])
        fake.policies['pricingpolicy-bbb222']['status']['runningVmCount'] = '0'
        code, printed = self.launch(fake, argv=['policies', '--delete'])
        self.assertEqual(code, 0, printed)
        self.assertEqual(sorted(fake.policies), ['pricingpolicy-ccc333'])  # never someone else's


class QuotaTests(FlowBase):
    """Real quota names and shapes, read from the API on Nov 14: the tenant's list holds the limits, the project's list
    holds usage and no limit; the platform's `gpuCountQuotaType` is the GPU quota's exact name."""

    def item(self, name, region='eu-north1', limit=None, usage=None):
        spec = {'region': region}
        if limit is not None:
            spec['limit'] = str(limit)
        status = {} if usage is None else {'usage': str(usage)}
        return {'metadata': {'name': name, 'region': region}, 'spec': spec, 'status': status}

    def test_limit_from_the_tenant_usage_from_either(self):
        items = [self.item('compute.instance.gpu.h200', limit=8), self.item('compute.instance.gpu.h200'),
                 self.item('compute.instance.gpu.h200', 'eu-west1', limit=16, usage=3),
                 self.item('compute.instance.gpu.h200', usage=2)]
        self.assertEqual(nebius_pod.quota_state(items, 'compute.instance.gpu.h200', 'eu-north1'), (8.0, 2.0))
        self.assertEqual(nebius_pod.quota_state(items, 'compute.instance.gpu.h200', 'eu-west1'), (16.0, 3.0))
        self.assertIsNone(nebius_pod.quota_state(items, 'compute.instance.gpu.h200', 'us-central1'))
        self.assertIsNone(nebius_pod.quota_state([self.item('compute.instance.gpu.h200')],
                                                 'compute.instance.gpu.h200', 'eu-north1'))  # no limit shown anywhere

    def test_report_prints_limit_and_usage_and_refuses_when_short(self):
        items = [self.item('compute.instance.gpu.h200', limit=8, usage=2), self.item('compute.instance.count', limit=2),
                 self.item('compute.instance.preemptible.count', limit=2), self.item('compute.disk.count', limit=4),
                 self.item('compute.disk.size.network-ssd-non-replicated', limit=4 << 40),
                 self.item('compute.disk.size.network-ssd', limit=4 << 40)]
        notes, problems = nebius_pod.quota_report(items, 'eu-north1', 'compute.instance.gpu.h200', 8, False, 1488, 100)
        self.assertIn('quota compute.instance.gpu.h200 (eu-north1): 2 of 8 GPUs used, job needs 8', notes[0])
        self.assertEqual([p for p in problems], ['quota compute.instance.gpu.h200 has 6 GPUs free, the job needs 8'])
        self.assertIn('4096 GiB', ' '.join(notes))
        notes, problems = nebius_pod.quota_report(items, 'eu-north1', 'compute.instance.gpu.h200', 8, True, 1488, 100)
        self.assertEqual(problems, [])  # a preemptible VM: the regular-VM GPU quota is shown, not enforced
        self.assertIn('(not enforced)', notes[0])
        self.assertIn('compute.instance.preemptible.count', ' '.join(notes))
        notes, problems = nebius_pod.quota_report(items, 'eu-north1', 'compute.instance.gpu.h200', 1, False, 40_000, 100)
        self.assertTrue(any('compute.disk.size.network-ssd-non-replicated has' in p for p in problems))

    def test_missing_limits_are_not_checked_and_the_gpu_names_are_listed(self):
        items = [self.item('compute.instance.gpu.h200'), self.item('compute.gpucluster.count')]
        notes, problems = nebius_pod.quota_report(items, 'eu-north1', 'compute.instance.gpu.h200', 8, False, 1488, 100)
        self.assertEqual(problems, [])
        self.assertTrue(all('not checked' in n for n in notes[:5]))
        self.assertIn('quota names that mention a GPU: compute.gpucluster.count, compute.instance.gpu.h200', notes[-1])

    def test_quotas_read_the_tenant_then_the_project(self):
        asked = []

        def api(method, path, params=None, **k):
            asked.append((path, (params or {}).get('parentId')))
            if path == '/iam/v2/projects/%s' % PROJECT:
                return {'metadata': {'parentId': 'tenant-e00t1'}}
            return {'items': [self.item('x.y', limit=1 if params['parentId'].startswith('tenant') else None)]}
        with mock.patch.object(nebius_pod, 'api', api):
            items = nebius_pod.quotas(PROJECT)
        self.assertEqual([a[1] for a in asked if 'quota' in a[0]], ['tenant-e00t1', PROJECT])
        self.assertEqual(len(items), 2)
        nebius_pod.PROJECT_INFO.clear()
        with mock.patch.object(nebius_pod, 'api', side_effect=nebius_pod.NebiusError(403, 'no', 7)):
            with mock.patch.object(nebius_pod, 'pages', lambda *a, **k: [self.item('x.y')]):
                self.assertEqual(len(nebius_pod.quotas(PROJECT)), 1)  # no tenant read: the project list alone

    def test_run_checks_quota_from_the_real_shape_and_prints_limit_and_usage(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), quota_free=2)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 2, printed)
        self.assertIn('quota compute.instance.gpu.h200 has 2 GPUs free, the job needs 8', printed)
        fake = FakeNebius(str(Path(self.tmp.name, 'pod2')))
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 0, printed)
        self.assertIn('quota compute.instance.gpu.h200 (eu-north1): 0 of 8 GPUs used, job needs 8', printed)
        self.assertIn('quota compute.disk.size.network-ssd-non-replicated (eu-north1): 0 of 4096 GiB used, job needs 1488', printed)

    def test_the_platform_list_keeps_the_quota_type(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        with mock.patch.object(nebius_pod, 'api', fake.api):
            have = nebius_pod.platforms(PROJECT)
        self.assertEqual(have['gpu-h200-sxm'][2], 'compute.instance.gpu.h200')
        self.assertEqual(have['gpu-h200-sxm'][1]['8gpu-128vcpu-1600gb'], 8)

    def test_price_with_credentials_prints_the_project_and_quota_lines(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, argv=['price'])
        self.assertEqual(code, 0, printed)
        self.assertIn('has gpu-h200-sxm 8gpu-128vcpu-1600gb', printed)
        self.assertIn('quota compute.instance.gpu.h200 (eu-north1): 0 of 8 GPUs used, job needs 8', printed)
        self.assertIn('quota compute.instance.preemptible.count (eu-north1): 0 of 2 VMs used', printed)
        fake = FakeNebius(str(Path(self.tmp.name, 'pod2')), quota_name='other.gpu.name')
        code, printed = self.launch(fake, argv=['price'])
        self.assertIn('quota compute.instance.gpu.h200 (eu-north1): no limit shown, not checked', printed)
        self.assertIn('other.gpu.name', printed)
        self.assertIn('quota names that mention a GPU:', printed)


SYNC_PATCHES = dict(SYNC_MIN_EVERY=0.05, SYNC_MIN_AGE=0.25)


class RunnerListingTests(unittest.TestCase):
    """batch_runner: the listing a sync asks for (min_age, max_size). Without a query it is what it always was."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        env = dict(MSOKC_SECRET=SECRET_X, MSOKC_DEADLINE=str(time.time() + 600), MSOKC_MINUTES='10')
        self.runner = batch_runner.Runner(env, root=self.tmp.name)
        out = Path(self.runner.out)
        out.mkdir(parents=True)
        self.old, self.new, self.big = out / 'old.txt', out / 'sub' / 'new.txt', out / 'big.bin'
        (out / 'sub').mkdir()
        self.old.write_text('old')
        self.new.write_text('new')
        self.big.write_bytes(b'x' * 5000)
        past = time.time() - 100
        os.utime(self.old, (past, past))
        os.utime(self.big, (past, past))
        (out / 'half.tmp').write_text('partial')

    def test_no_argument_lists_everything_as_before(self):
        listing = self.runner.list_files()
        self.assertEqual([f['path'] for f in listing], ['big.bin', 'old.txt', 'sub/new.txt'])
        for item in listing:
            self.assertEqual(sorted(item), ['path', 'sha256', 'size'])  # no new key: RunPod and Vast see no change

    def test_a_view_without_a_clock_still_lists(self):  # queue_runner calls list_files on such a view
        import types
        view = types.SimpleNamespace(out=self.runner.out, digest=self.runner.digest)
        self.assertEqual([f['path'] for f in batch_runner.Runner.list_files(view)], ['big.bin', 'old.txt', 'sub/new.txt'])

    def test_min_age_leaves_out_recent_files_without_hashing_them(self):
        listing = self.runner.list_files(min_age=30)
        self.assertEqual([f['path'] for f in listing], ['big.bin', 'old.txt'])
        self.assertTrue(all('mtime' in f for f in listing))
        self.assertNotIn(os.path.realpath(self.new), self.runner.digests)
        self.assertEqual(sorted(f['path'] for f in self.runner.list_files(min_age=0)), ['big.bin', 'old.txt', 'sub/new.txt'])

    def test_max_size_lists_a_big_file_unhashed(self):
        listing = {f['path']: f for f in self.runner.list_files(min_age=30, max_size=1000)}
        self.assertEqual((listing['big.bin']['big'], listing['big.bin']['sha256'], listing['big.bin']['size']), (True, None, 5000))
        self.assertEqual(listing['old.txt']['sha256'], hashlib.sha256(b'old').hexdigest())
        self.assertNotIn('big', listing['old.txt'])
        self.assertNotIn(os.path.realpath(self.big), self.runner.digests)

    def test_http_query(self):
        port = free_port()
        server = batch_runner.make_server(self.runner, port, '127.0.0.1')
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def get(path, secret=SECRET_X):
            import http.client
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            conn.request('GET', path, headers={'X-Job-Secret': secret})
            reply = conn.getresponse()
            return reply.status, json.loads(reply.read() or b'{}')
        code, body = get('/files')
        self.assertEqual((code, len(body['files'])), (200, 3))
        code, body = get('/files?cachebust=1')  # an unknown query changes nothing
        self.assertEqual((code, sorted(body['files'][0])), (200, ['path', 'sha256', 'size']))
        code, body = get('/files?min_age=30&max_size=1000')
        self.assertEqual((code, sorted(f['path'] for f in body['files'])), (200, ['big.bin', 'old.txt']))
        for bad in ('min_age=x', 'min_age=-1', 'min_age=999999', 'max_size=-5', 'max_size=1.5'):
            self.assertEqual(get('/files?' + bad)[0], 400, bad)
        self.assertEqual(get('/files?min_age=30', secret='00' * 32)[0], 403)


SECRET_X = 'ef' * 32


class SyncerTests(unittest.TestCase):
    """The Syncer against a real runner on a local port."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        env = dict(MSOKC_SECRET=SECRET_X, MSOKC_DEADLINE=str(time.time() + 600), MSOKC_MINUTES='10')
        self.runner = batch_runner.Runner(env, root=str(Path(self.tmp.name, 'job')))
        self.job_out = Path(self.runner.out)
        self.job_out.mkdir(parents=True)
        self.port = free_port()
        self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.out = Path(self.tmp.name, 'results')
        self.out.mkdir()
        patch = mock.patch.object(batch_pod, 'proxy_base', lambda pod_id: 'http://127.0.0.1:%d' % self.port)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(pod_shared, 'SYNC_MIN_AGE', 0.3)
        patch.start()
        self.addCleanup(patch.stop)
        self.said = []
        patch = mock.patch.object(pod_shared, 'say', lambda text: self.said.append(text))
        patch.start()
        self.addCleanup(patch.stop)
        self.sync = nebius_pod.Syncer('computeinstance-e00s', SECRET_X, self.out, 0.05, 1, time.time() + 600)

    def write(self, name, data, age=1.0):
        path = self.job_out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        past = time.time() - age
        os.utime(path, (past, past))
        return path

    def test_takes_new_files_with_a_check_and_leaves_recent_ones(self):
        self.write('a.txt', 'alpha')
        self.write('sub/b.json', '{"b": 1}')
        self.write('hot.txt', 'still being written', age=0)
        self.sync.tick()
        self.assertEqual((self.out / 'a.txt').read_text(), 'alpha')
        self.assertEqual((self.out / 'sub' / 'b.json').read_text(), '{"b": 1}')
        self.assertFalse((self.out / 'hot.txt').exists())
        self.assertEqual([f[0] for f in self.sync.saved()], ['a.txt', 'sub/b.json'])
        self.assertTrue(any('saved 2 new or changed files' in line for line in self.said))
        time.sleep(0.4)  # hot.txt has aged
        self.sync.tick()
        self.assertEqual((self.out / 'hot.txt').read_text(), 'still being written')

    def test_unchanged_files_are_not_copied_again_changed_ones_are(self):
        self.write('a.txt', 'one')
        self.sync.tick()
        asked = []
        real = batch_pod.proxy_get

        def spy(pod_id, path, *a, **k):
            asked.append(path)
            return real(pod_id, path, *a, **k)
        with mock.patch.object(batch_pod, 'proxy_get', spy):
            self.sync.tick()
            self.assertEqual([p for p in asked if p.startswith('/files/')], [])
            self.write('a.txt', 'two!')
            self.sync.tick()
        self.assertEqual((self.out / 'a.txt').read_text(), 'two!')
        self.assertEqual([p for p in asked if p.startswith('/files/')], ['/files/a.txt'])

    def test_big_files_are_skipped_and_named_once(self):
        self.write('big.bin', b'x' * 1_500_000)
        self.write('small.txt', 'ok')
        self.sync.tick()
        self.sync.tick()
        self.assertFalse((self.out / 'big.bin').exists())
        self.assertEqual((self.out / 'small.txt').read_text(), 'ok')
        self.assertEqual(self.sync.skipped, {'big.bin': 1_500_000})
        self.assertEqual(len([l for l in self.said if 'skipped big.bin (2 MB, over 1 MB)' in l]), 1)

    def test_a_file_that_changes_during_the_copy_is_not_recorded(self):
        path = self.write('a.txt', 'before')
        real = batch_pod.proxy_get

        def change(pod_id, p, *a, **k):
            if p.startswith('/files/'):
                path.write_text('AFTER!')  # the file changes between the listing and the copy
            return real(pod_id, p, *a, **k)
        with mock.patch.object(batch_pod, 'proxy_get', change):
            self.sync.tick()
        self.assertEqual(self.sync.have, {})
        self.assertFalse((self.out / 'a.txt').exists())
        self.assertFalse(list(self.out.glob('*.part')))
        self.assertTrue(any('changed while it was copied' in l for l in self.said))

    def test_an_error_is_one_line_and_the_next_tick_tries_again(self):
        self.write('a.txt', 'alpha')
        self.server.shutdown()
        self.server.server_close()
        self.sync.tick()  # no runner: one line, no exception
        self.assertEqual(len([l for l in self.said if l.startswith('sync: tick failed')]), 1)
        self.assertEqual(self.sync.errors, 1)
        self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.sync.tick()
        self.assertEqual((self.out / 'a.txt').read_text(), 'alpha')

    def test_the_runner_refusing_the_listing_is_an_error_line_too(self):
        with mock.patch.object(batch_pod, 'proxy_get', lambda *a, **k: (True, 500, b'')):
            self.sync.tick()
        self.assertTrue(any('did not list its files (HTTP 500)' in l for l in self.said))

    def test_files_cannot_land_outside_out_or_in_the_records_folder(self):
        listing = {'files': [{'path': '../evil', 'size': 1, 'sha256': 'a' * 64},
                             {'path': 'batch_vast/summary.json', 'size': 1, 'sha256': 'b' * 64},
                             {'path': '/abs', 'size': 1, 'sha256': 'c' * 64}]}
        with mock.patch.object(batch_pod, 'proxy_get', lambda *a, **k: (True, 200, json.dumps(listing).encode())):
            self.sync.tick()
        self.assertEqual(self.sync.have, {})
        self.assertEqual(list(self.out.iterdir()), [])

    def test_the_thread_syncs_on_its_own_and_stops_on_finish(self):
        self.write('a.txt', 'alpha')
        self.sync.start()
        until = time.time() + 5
        while not (self.out / 'a.txt').exists() and time.time() < until:
            time.sleep(0.05)
        self.assertEqual((self.out / 'a.txt').read_text(), 'alpha')
        self.sync.finish()
        self.assertFalse(self.sync.thread.is_alive())
        ticks = self.sync.ticks
        time.sleep(0.2)
        self.assertEqual(self.sync.ticks, ticks)

    def test_every_zero_starts_no_thread(self):
        off = nebius_pod.Syncer('computeinstance-e00s', SECRET_X, self.out, 0, 64, time.time() + 60)
        off.start()
        self.assertIsNone(off.thread)

    def test_default_and_switch(self):
        self.assertEqual(nebius_pod.sync_every_for(None, 75), 120)
        self.assertEqual(nebius_pod.sync_every_for(None, 20), 0)
        self.assertEqual(nebius_pod.sync_every_for(None, 10), 0)
        self.assertEqual(nebius_pod.sync_every_for(0, 75), 0)
        self.assertEqual(nebius_pod.sync_every_for(30, 10), 30)
        text = nebius_pod.protection_text(120, 64)
        self.assertIn('files finished before the last sync are safe', text)
        self.assertIn('the arm running when the VM stops is lost', text)
        self.assertIn('files over 64 MB wait for the final download', text)


class SyncFlowTests(FlowBase):
    ARGS = ('--count', '1', '--workspace-gib', '186', '--sync-every', '0.3', '--sync-max-mb', '1')

    def test_results_reach_out_while_the_job_still_runs(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        seen = {}

        def watch():  # another thread looks at --out while the job runs (signals need the main thread for the launch)
            until = time.time() + 30
            while time.time() < until and 'early' not in seen:
                if (self.out / 'arm1.json').exists():
                    seen['early'] = (self.out / 'arm1.json').read_text()
                    seen['running'] = fake.runner is not None and fake.runner.state == 'running'
                time.sleep(0.02)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        command = 'printf first > "$JOB_OUT/arm1.json"; sleep 4; printf second > "$JOB_OUT/arm2.json"; sleep 1'
        code, printed = self.launch(fake, command, *self.ARGS, patches=SYNC_PATCHES)
        watcher.join(5)
        early, running = seen.get('early'), seen.get('running')
        self.assertEqual(code, 0, printed)
        self.assertEqual((early, running), ('first', True))  # the file was in --out while the job was still running
        self.assertEqual((self.out / 'arm2.json').read_text(), 'second')
        summary = self.summary()
        self.assertGreaterEqual(summary['sync']['files_synced'], 1)
        self.assertEqual(summary['via'], 'tunnel')
        self.assertFalse(summary['preempted'])
        self.assertIn('sync: saved', printed)

    def test_the_final_download_overwrites_what_the_sync_saved(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        command = 'printf one > "$JOB_OUT/a.txt"; sleep 2; printf two > "$JOB_OUT/a.txt"'
        code, printed = self.launch(fake, command, *self.ARGS, patches=SYNC_PATCHES)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'a.txt').read_text(), 'two')
        self.assertFalse(list(self.out.rglob('*.part')))
        self.assertTrue(all(f['verified'] for f in self.summary()['files']))

    def test_big_files_wait_for_the_final_download_and_are_named(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        command = 'head -c 1500000 /dev/zero > "$JOB_OUT/trace.bin"; printf ok > "$JOB_OUT/small.txt"; sleep 1.5'
        code, printed = self.launch(fake, command, *self.ARGS, patches=SYNC_PATCHES)
        self.assertEqual(code, 0, printed)
        self.assertIn('sync: skipped trace.bin (2 MB, over 1 MB)', printed)
        self.assertEqual((self.out / 'trace.bin').stat().st_size, 1_500_000)  # the final download took it
        self.assertEqual(self.summary()['sync']['skipped_over_limit'], {'trace.bin': 1_500_000})

    def test_a_preempted_vm_keeps_the_synced_files_and_says_so(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), state_after=(40, 'STOPPED'), kill_on_stop=True)
        command = ('printf arm1 > "$JOB_OUT/arm1.json"; head -c 1500000 /dev/zero > "$JOB_OUT/trace.bin"; sleep 1.5; '
                   'printf arm2-partial > "$JOB_OUT/arm2.json"; sleep 60')
        code, printed = self.launch(fake, command, *self.ARGS, '--preemptible', patches=SYNC_PATCHES)
        self.assertEqual(code, 1, printed)
        self.assertIn('PREEMPTED: the VM stopped', printed)
        self.assertRegex(printed, r'Files saved in \S+: [2-9] \(last sync \d\d:\d\d:\d\dZ\)')  # arm1.json and the job log
        self.assertIn('The arm running at the stop is lost', printed)
        self.assertIn('1 files over the sync size limit are lost too: trace.bin', printed)
        self.assertEqual((self.out / 'arm1.json').read_text(), 'arm1')
        self.assertFalse((self.out / 'trace.bin').exists())
        summary = self.summary()
        self.assertTrue(summary['preempted'])
        self.assertTrue(summary['destroy_verified'])
        self.assertEqual(summary['via'], 'sync')
        self.assertIn('arm1.json', [f['path'] for f in summary['files']])
        self.assertTrue(all(f['verified'] for f in summary['files']))
        self.assertRegex(summary['spend_line'], r'preempted after \d+ minutes; \d+ files synced; delete verified \|$')
        self.assertEqual((self.out / 'batch_vast' / 'spend_line.md').read_text().strip(), summary['spend_line'])
        self.assertEqual((fake.instances, fake.disks), ({}, {}))
        self.assertEqual(job_record.ids('nebius'), [])

    def test_a_preempted_vm_that_synced_only_the_job_log_says_one(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), state_after=(25, 'STOPPED'), kill_on_stop=True)
        code, printed = self.launch(fake, 'sleep 60', *self.ARGS, '--preemptible', patches=SYNC_PATCHES)
        self.assertEqual(code, 1, printed)
        self.assertRegex(printed, r'Files saved in \S+: 1 \(last sync')
        self.assertEqual([f['path'] for f in self.summary()['files']], ['job.log'])
        self.assertIn('preempted after', self.summary()['spend_line'])

    def test_a_preempted_vm_before_the_first_sync_says_none(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), state_after=(8, 'STOPPED'), kill_on_stop=True)
        code, printed = self.launch(fake, 'sleep 60', '--count', '1', '--workspace-gib', '186', '--sync-every', '30',
                                    '--preemptible', patches=SYNC_PATCHES)
        self.assertEqual(code, 1, printed)
        self.assertRegex(printed, r'Files saved in \S+: 0 \(last sync none\)')
        self.assertEqual(self.summary()['files'], [])

    def test_a_vm_that_stops_without_sync_is_still_called_preempted(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), state_after=(12, 'STOPPED'), kill_on_stop=True)
        code, printed = self.launch(fake, 'sleep 60', '--count', '1', '--workspace-gib', '186', '--preemptible')
        self.assertEqual(code, 1, printed)
        self.assertIn('PREEMPTED', printed)
        self.assertIn('sync off: nothing reaches --out until the job ends', printed)
        self.assertIsNone(self.summary()['sync'])

    def test_a_sync_error_never_fails_the_run(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        real = batch_pod.proxy_get

        def broken(pod_id, path, *a, **k):
            if path.startswith('/files?min_age'):
                raise ValueError('the sync is broken')
            return real(pod_id, path, *a, **k)
        with mock.patch.object(batch_pod, 'proxy_get', broken):
            code, printed = self.launch(fake, 'printf ok > "$JOB_OUT/o.txt"; sleep 1.5', *self.ARGS, patches=SYNC_PATCHES)
        self.assertEqual(code, 0, printed)
        self.assertIn('sync: tick failed', printed)
        self.assertEqual((self.out / 'o.txt').read_text(), 'ok')
        self.assertGreaterEqual(self.summary()['sync']['errors'], 1)

    def test_the_start_says_what_is_protected(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186', '--sync-every', '30',
                                    '--sync-max-mb', '50')
        self.assertEqual(code, 0, printed)
        self.assertIn('sync every 30 s: files finished before the last sync are safe in --out; the arm running when the VM '
                      'stops is lost', printed)
        self.assertIn('files over 50 MB wait for the final download and are lost if the VM stops first', printed)

    def test_default_is_on_for_long_runs_and_off_for_short_ones(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--dry-run', argv=['run', '--gpu', 'h200', '--minutes', '75', '--out',
                                                                      str(self.out), '--credit', '100', '--cmd', 'true',
                                                                      '--dry-run', '--preemptible'])
        self.assertEqual(code, 0, printed)
        self.assertIn('sync every 120 s', printed)
        self.assertIn('"sync_every_s": 120,', printed)
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertIn('sync off', printed)
        self.assertIn('"sync_every_s": 0', printed)
        code, printed = self.launch(fake, 'true', '--dry-run', '--sync-every', '0', argv=[
            'run', '--gpu', 'h200', '--minutes', '75', '--out', str(self.out), '--credit', '100', '--cmd', 'true',
            '--dry-run', '--sync-every', '0'])
        self.assertIn('sync off', printed)

    def test_bad_values_are_refused_before_any_call(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        for extra in (['--sync-every', '5'], ['--sync-every', '9999'], ['--sync-every', '-1'], ['--sync-max-mb', '0']):
            code, printed = self.launch(fake, 'true', *extra)
            self.assertEqual(code, 2, printed)
        self.assertEqual(fake.calls, [])

    def test_sync_off_changes_nothing_for_the_final_download(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'printf ok > "$JOB_OUT/o.txt"', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertNotIn('sync:', printed)
        self.assertEqual((self.out / 'o.txt').read_text(), 'ok')

    def test_attach_resumes_the_sync_from_the_record(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        helper = RecordAndAttachTests('test_attach_with_a_live_vm_downloads_and_deletes')
        helper.tmp, helper.repo, helper.out, helper.jobs = self.tmp, self.repo, self.out, self.jobs
        instance_id = helper.start_vm(fake, 'printf a > "$JOB_OUT/a.txt"; sleep 2')
        job_record.update('nebius', instance_id, sync_every=0.3, sync_max_mb=1)
        code, printed = self.launch(fake, argv=['attach', instance_id], patches=SYNC_PATCHES)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'a.txt').read_text(), 'a')
        self.assertEqual(self.summary()['sync']['every_s'], 0.3)


REAL_8 = {'code': 8, 'message': '', 'details': [{
    '@type': 'type.googleapis.com/nebius.common.v1.ServiceError', 'service': 'compute', 'code': 'NotEnoughResources',
    'retryType': 'CALL', 'notEnoughResources': {'violations': [{'resourceType': 'gpu-h200-sxm',
                                                                  'message': 'no hosts for preset in project-e00abc123def'}]}}]}


class OperationFailureTests(FlowBase):
    """code 8 on a start: say which, with the details and the operation id, and keep the operation in --out."""

    def test_code_names(self):
        self.assertEqual(nebius_pod.GRPC_CODES[8], 'RESOURCE_EXHAUSTED')
        self.assertEqual(nebius_pod.GRPC_CODES[9], 'FAILED_PRECONDITION')
        self.assertEqual(nebius_pod.GRPC_CODES[16], 'UNAUTHENTICATED')

    def test_capacity_details_are_printed_with_the_operation_id(self):
        text, kind = nebius_pod.explain_status(REAL_8, 'operation-e00abc')
        self.assertEqual(kind, 'capacity')
        self.assertIn('code 8 (RESOURCE_EXHAUSTED)', text)
        self.assertIn('ServiceError service=compute code=NotEnoughResources retryType=CALL', text)
        self.assertIn('"resourceType":"gpu-h200-sxm"', text)
        self.assertIn('operation operation-e00abc', text)
        self.assertIn('no capacity for this preset in this region now', text)
        self.assertNotIn('project-e00abc123def', text)  # ids of ours beyond the instance id are masked
        self.assertIn('project-<id>', text)

    def test_quota_details_name_the_quota(self):
        status = {'code': 8, 'message': 'quota exceeded', 'details': [{
            '@type': 'type.googleapis.com/nebius.common.v1.ServiceError', 'service': 'compute', 'code': 'QuotaFailure',
            'quotaFailure': {'violations': [{'quota': 'compute.instance.gpu.h200', 'limit': '8', 'requested': '16',
                                              'region': 'eu-north1'}]}}]}
        text, kind = nebius_pod.explain_status(status, 'operation-e00q')
        self.assertEqual(kind, 'quota')
        self.assertIn('message: quota exceeded', text)
        self.assertIn('"quota":"compute.instance.gpu.h200"', text)
        self.assertIn('"limit":"8"', text)
        self.assertIn('a quota stops the create', text)

    def test_a_bare_code_still_says_what_it_is(self):
        text, kind = nebius_pod.explain_status({'code': 8}, 'operation-e00z')
        self.assertIsNone(kind)
        self.assertIn('code 8 (RESOURCE_EXHAUSTED)', text)
        self.assertIn('names no quota and no resource', text)
        text, _ = nebius_pod.explain_status({'code': 99, 'message': 'odd'}, '')
        self.assertIn('code 99 (unknown code); message: odd', text)

    def test_ids_are_masked_but_the_instance_and_operation_ids_stay(self):
        text = nebius_pod.mask_ids('computeinstance-e00fake001 operation-e00abc project-e00fakeproj00000000000 '
                                   'tenant-e00faketenant000000 serviceaccount-e00abc123 publickey-e00abc123 vpcsubnet-aaa111 '
                                   'computedisk-e00dead pricingpolicy-p001')
        self.assertIn('computeinstance-e00fake001', text)
        self.assertIn('operation-e00abc', text)
        for kept_out in ('e00fakeproj', 'e00faketenant', 'e00abc123', 'aaa111', 'e00dead', 'p001'):
            self.assertNotIn(kept_out, text)

    def test_a_failed_start_in_a_run_prints_everything_and_saves_the_operation(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), states=['STARTING'], tunnel_dead=True, ops_status=REAL_8)
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 1, printed)
        self.assertIn('Nebius could not start the VM: code 8 (RESOURCE_EXHAUSTED)', printed)
        self.assertIn('NotEnoughResources', printed)
        self.assertIn('operation operation-c', printed)
        self.assertIn('the failed create operation is saved in', printed)
        saved = json.loads((self.out / 'batch_vast' / 'failed_operation.json').read_text())
        self.assertEqual(saved['status']['code'], 8)
        self.assertEqual(saved['status']['details'][0]['code'], 'NotEnoughResources')
        self.assertEqual(saved['id'], 'operation-c')
        self.assertEqual(saved['resourceId'], 'computeinstance-e00fake001')
        text = (self.out / 'batch_vast' / 'failed_operation.json').read_text()
        self.assertNotIn('SECRETDATA', text)  # the request holds the user-data: never saved
        self.assertNotIn('request', saved)
        self.assertNotIn('project-e00abc123def', text)
        self.assertEqual((fake.instances, fake.disks), ({}, {}))

    def test_a_run_without_a_failed_operation_saves_no_file(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--count', '1', '--workspace-gib', '186')
        self.assertEqual(code, 0, printed)
        self.assertFalse((self.out / 'batch_vast' / 'failed_operation.json').exists())

    def test_a_running_operation_is_not_a_failure(self):
        with mock.patch.object(nebius_pod, 'api', lambda *a, **k: {'id': 'op', 'status': {}}):
            self.assertIsNone(nebius_pod.operation_failed('op'))
        with mock.patch.object(nebius_pod, 'api', lambda *a, **k: {'id': 'op', 'finishedAt': 'x', 'status': {}}):
            self.assertIsNone(nebius_pod.operation_failed('op'))


class CapacityTests(FlowBase):
    def test_advice_is_read_per_region_with_a_missing_available_as_zero(self):
        items = [advice_item('eu-north1', on_demand=None, preemptible=None),
                 advice_item('eu-north1', fabric='fabric-9', on_demand=(1, 1), preemptible=(2, 2)),
                 advice_item('us-central1', on_demand=None, preemptible=(1, 2)),
                 advice_item('eu-north1', platform='gpu-h100-sxm', on_demand=(9, 9), preemptible=(9, 9)),
                 advice_item('eu-north1', '1gpu-16vcpu-200gb', on_demand=(7, 8), preemptible=(7, 8))]
        with mock.patch.object(nebius_pod, 'pages', lambda *a, **k: items):
            found = nebius_pod.capacity_advice('tenant-e00t', 'gpu-h200-sxm', '8gpu-128vcpu-1600gb')
        self.assertEqual(sorted(found), ['eu-north1', 'us-central1'])
        self.assertEqual(found['eu-north1']['on_demand']['available'], 1)  # the fabric with the most
        self.assertEqual(found['us-central1']['on_demand'], dict(available=0, limit=1, level='LOW', data='FRESH', fabric='fabric-7'))
        self.assertEqual(nebius_pod.capacity_line('us-central1', found['us-central1']),
                         'capacity advisor us-central1: on demand 0 of 1 VMs (LOW, fresh); preemptible 1 of 2 VMs (HIGH, fresh)')
        self.assertIn('on demand: none shown', nebius_pod.capacity_line('x', {}))

    def test_a_run_is_refused_when_the_region_has_no_capacity_and_nothing_is_created(self):
        none = [advice_item('eu-north1', on_demand=None, preemptible=None)]
        for extra, kind in (([], 'on-demand'), (['--preemptible'], 'preemptible')):
            fake = FakeNebius(str(Path(self.tmp.name, 'pod' + kind)), advice=none)
            code, printed = self.launch(fake, 'true', *extra)
            self.assertEqual(code, 2, printed)
            self.assertIn('no %s capacity for 8gpu-128vcpu-1600gb in eu-north1 now (0 of 1 VMs' % kind, printed)
            self.assertIn('--ignore-capacity', printed)
            self.assertEqual(fake.created, [])
            self.assertEqual(self.non_get(fake), [])

    def test_ignore_capacity_and_stale_data_do_not_refuse(self):
        none = [advice_item('eu-north1', on_demand=None, preemptible=None)]
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), advice=none)
        code, printed = self.launch(fake, 'true', '--dry-run', '--ignore-capacity')
        self.assertEqual(code, 0, printed)
        self.assertIn('capacity advisor eu-north1: on demand 0 of 1 VMs', printed)
        stale = [advice_item('eu-north1', on_demand=None, preemptible=None, data='DATA_STATE_STALE')]
        fake = FakeNebius(str(Path(self.tmp.name, 'pod2')), advice=stale)
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 0, printed)

    def test_preemptible_and_on_demand_are_judged_apart(self):
        only_spot = [advice_item('eu-north1', on_demand=None, preemptible=(2, 2))]
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')), advice=only_spot)
        code, printed = self.launch(fake, 'true', '--dry-run', '--preemptible')
        self.assertEqual(code, 0, printed)
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 2, printed)

    def test_price_prints_the_default_project_and_capacity_of_each_region(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, argv=['price'])
        self.assertEqual(code, 0, printed)
        self.assertIn('eu-north1    default project %s' % PROJECT, printed)
        self.assertIn('eu-west1     default project %s' % OTHER_PROJECT, printed)
        self.assertIn('us-central1  default project none', printed)
        self.assertIn('capacity advisor eu-west1: on demand 1 of 1 VMs', printed)
        self.assertIn('capacity advisor us-central1: on demand: none shown', printed)

    def test_projects_by_region_prefers_the_default_project(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        with mock.patch.object(nebius_pod, 'api', fake.api):
            self.assertEqual(nebius_pod.projects_by_region('tenant-e00faketenant1'),
                             {'eu-north1': PROJECT, 'eu-west1': OTHER_PROJECT})

    def test_the_region_of_the_project_follows_region(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--dry-run', '--region', 'eu-west1')
        self.assertEqual(code, 0, printed)
        self.assertIn('using %s, the tenant\'s project of eu-west1' % OTHER_PROJECT, printed)
        self.assertIn('"project": "%s"' % OTHER_PROJECT, printed)
        code, printed = self.launch(fake, 'true', '--dry-run', '--region', 'us-central1')
        self.assertEqual(code, 2, printed)
        self.assertIn('the tenant has no project in us-central1', printed)

    def test_an_explicit_project_is_never_switched(self):
        fake = FakeNebius(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--dry-run', '--region', 'eu-west1', '--project', PROJECT)
        self.assertEqual(code, 0, printed)
        self.assertIn('"project": "%s"' % PROJECT, printed)
        self.assertNotIn('using project', printed)


if __name__ == '__main__':
    unittest.main()
