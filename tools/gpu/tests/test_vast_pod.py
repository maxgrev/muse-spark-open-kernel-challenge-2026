"""Tests for vast_pod.py and vast_runner.py. No network: Vast is a fake, the tunnel is a local port.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_pod  # noqa: E402
import batch_runner  # noqa: E402
import vast_pod  # noqa: E402
import vast_runner  # noqa: E402
from test_batch_pod import FakeGuard, free_port, make_repo  # noqa: E402

FAKE_KEY = 'a1' * 32
POD_KEY = 'b2' * 32
SECRET = 'cd' * 32
H200 = [{'name': 'NVIDIA H200', 'memory_mib': 143771.0, 'power_limit_w': 700.0}]
ALL_NV = ('\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tNV18\t0-47\nGPU1\tNV18\t X \t0-47\n\nLegend: ...\n')
# `nvidia-smi topo -m` on an 8x H100 host, Nov 12: the header row comes underlined with terminal escape codes
ESCAPED_8 = ('\x1b[4m\tGPU0\tGPU1\tGPU2\tGPU3\tGPU4\tGPU5\tGPU6\tGPU7\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n'
             + ''.join('GPU%d\t%s\t%s\t%d\t\tN/A\n' % (i, '\t'.join(' X ' if j == i else 'NV18' for j in range(8)),
                                                   '0-47' if i < 4 else '48-95', i // 4) for i in range(8))
             + '\nLegend:\n\n  X    = Self\n  NV#  = Connection traversing a bonded set of # NVLinks\n')
PAIR_SYS = ('\tGPU0\tGPU1\nGPU0\t X \tSYS\nGPU1\tSYS\t X \n')
SPLIT = ('\tGPU0\tGPU1\tGPU2\nGPU0\t X \tNV4\tSYS\nGPU1\tNV4\t X \tSYS\nGPU2\tSYS\tSYS\t X \n')


def raw_offer(id=101, gpu='H200', n=1, price=4.0, watts=700.0, verified=True, rel=0.99, down=5000.0, disk=900.0,
              ram_mb=258000, nvlink=478.1, cuda=13.2, days=20, storage=0.2, min_bid=1.5):
    return dict(id=id, gpu_name=gpu, num_gpus=n, dph_base=price, min_bid=min_bid, storage_cost=storage, cpu_ram=ram_mb,
                disk_space=disk, inet_down=down, inet_up=1000.0, inet_down_cost=0.0026, reliability2=rel,
                verification='verified' if verified else 'unverified', geolocation='Testland, TT', bw_nvlink=nvlink,
                gpu_max_power=watts, cuda_max_good=cuda, driver_version='580.1', duration=days * 86400,
                machine_id=7, host_id=8, static_ip=True)


def args(**kw):
    base = dict(gpu='h200', count=1, minutes=20, min_reliability=0.95, min_down_mbps=1000, any_host=False,
                allow_no_nvlink=False, offer=None, interruptible=False)
    base.update(kw)
    return type('A', (), base)()


class OfferTests(unittest.TestCase):
    def test_units(self):
        o = vast_pod.normal(raw_offer(ram_mb=2063000, days=2))
        self.assertEqual((o['id'], o['ram_gb'], o['days'], o['verified']), ('101', 2063.0, 2.0, True))

    def test_hourly_adds_the_disk(self):
        o = vast_pod.normal(raw_offer(price=4.0, storage=0.72))
        self.assertAlmostEqual(vast_pod.hourly(o, 100), 4.1)
        self.assertAlmostEqual(vast_pod.hourly(o, 100, bid=1.0), 1.1)

    def test_filters(self):
        checks = dict(gpu='h200', count=1, disk_gb=100, min_ram_gb=0, minutes=20, min_rel=0.95, min_down=1000,
                      any_host=False, allow_no_nvlink=False)
        ok = vast_pod.normal(raw_offer())
        self.assertEqual(vast_pod.problems(ok, **checks), [])
        for bad in (dict(gpu='H200 NVL'), dict(watts=600.0), dict(verified=False), dict(rel=0.9), dict(down=300.0),
                    dict(disk=50.0), dict(cuda=12.8), dict(days=0.01)):
            self.assertTrue(vast_pod.problems(vast_pod.normal(raw_offer(**bad)), **checks), bad)
        self.assertEqual(vast_pod.problems(vast_pod.normal(raw_offer(verified=False)), **dict(checks, any_host=True)),
                         [])

    def test_eight_needs_nvlink_and_ram(self):
        checks = dict(gpu='h200', count=8, disk_gb=800, min_ram_gb=1300, minutes=20, min_rel=0.95, min_down=1000,
                      any_host=False, allow_no_nvlink=False)
        good = vast_pod.normal(raw_offer(n=8, ram_mb=2063000))
        self.assertEqual(vast_pod.problems(good, **checks), [])
        self.assertIn('no NVLink figure', vast_pod.problems(vast_pod.normal(raw_offer(n=8, ram_mb=2063000, nvlink=0)),
                                                            **checks))
        self.assertTrue(vast_pod.problems(vast_pod.normal(raw_offer(n=8, ram_mb=1000000)), **checks))

    def test_choose_cheapest_fit_or_named(self):
        offers = [vast_pod.normal(raw_offer(id=1, price=3.0, verified=False)),
                  vast_pod.normal(raw_offer(id=2, price=5.0)), vast_pod.normal(raw_offer(id=3, price=4.0))]
        self.assertEqual(vast_pod.choose(offers, args(), 100, 0)['id'], '3')
        self.assertEqual(vast_pod.choose(offers, args(any_host=True), 100, 0)['id'], '1')
        self.assertEqual(vast_pod.choose(offers, args(offer='2'), 100, 0)['id'], '2')
        with self.assertRaises(batch_pod.Refused):
            vast_pod.choose(offers, args(offer='1'), 100, 0)  # unverified
        with self.assertRaises(batch_pod.Refused):
            vast_pod.choose(offers, args(offer='9'), 100, 0)
        with self.assertRaises(batch_pod.Refused):
            vast_pod.choose([], args(), 100, 0)


class MoneyTests(unittest.TestCase):
    def test_floor_is_batch_pods(self):
        self.assertEqual(vast_pod.MIN_BALANCE, batch_pod.MIN_BALANCE)
        self.assertGreaterEqual(vast_pod.MIN_BALANCE, 4.0)

    def test_refusals(self):
        with self.assertRaisesRegex(batch_pod.Refused, 'under the'):
            vast_pod.money_check(3.99, 4.0, 20, 1)
        with self.assertRaisesRegex(batch_pod.Refused, r'Top up at least \$0\.35'):
            vast_pod.money_check(5.0, 4.0, 20, 1, once=0.01)
        with self.assertRaisesRegex(batch_pod.Refused, 'per GPU'):
            vast_pod.money_check(500.0, 55.0, 20, 8)
        with self.assertRaisesRegex(batch_pod.Refused, 'max-price'):
            vast_pod.money_check(500.0, 4.5, 20, 1, max_price=4.0)

    def test_max_price_lifts_the_gpu_cap(self):
        self.assertAlmostEqual(vast_pod.money_check(500.0, 55.0, 60, 8, max_price=56), 55.0)
        self.assertAlmostEqual(vast_pod.money_check(10.0, 3.0, 20, 1, once=0.5), 1.5)


class ApiTests(unittest.TestCase):
    def call(self, reply=b'{"credit": 12.5, "api_key": "x"}', error=None, **kw):
        sent = []

        class Opener:
            def open(self, request, timeout=None):
                sent.append(request)
                if error is not None:
                    raise error
                return contextlib.closing(io.BytesIO(reply))
        with mock.patch.object(batch_pod, 'OPENER', Opener()), mock.patch.dict(os.environ, {'VAST_API_KEY': FAKE_KEY}):
            return sent, kw.pop('fn', lambda: vast_pod.api('GET', '/users/current/'))()

    def test_key_only_to_vast_in_a_header(self):
        sent, reply = self.call()
        request = sent[0]
        self.assertEqual(request.full_url, 'https://console.vast.ai/api/v0/users/current/')
        self.assertEqual(request.get_header('Authorization'), 'Bearer ' + FAKE_KEY)
        self.assertNotIn(FAKE_KEY, request.full_url)
        self.assertIsInstance(batch_pod.OPENER, type(batch_pod.OPENER))

    def test_credit_only(self):
        _, credit = self.call(fn=vast_pod.read_credit)
        self.assertEqual(credit, 12.5)

    def test_other_host_refused(self):
        with mock.patch.object(vast_pod, 'API', 'https://evil.example/api'):
            with self.assertRaisesRegex(RuntimeError, 'another host'):
                self.call()

    def test_errors_are_masked(self):
        body = json.dumps({'error': 'bad', 'msg': 'key %s rejected' % FAKE_KEY}).encode()
        error = urllib.error.HTTPError('u', 403, 'no', {}, io.BytesIO(body))
        with self.assertRaises(vast_pod.VastError) as caught:
            self.call(error=error)
        self.assertNotIn(FAKE_KEY, str(caught.exception))
        self.assertEqual(caught.exception.code, 403)

    def test_bad_key_refused(self):
        with mock.patch.dict(os.environ, {'VAST_API_KEY': 'short'}):
            with self.assertRaises(batch_pod.Refused):
                vast_pod.credential()

    def test_logs_fetched_without_the_key(self):
        fetched = []

        def opener(request, timeout=None):
            fetched.append(request)
            return contextlib.closing(io.BytesIO(b'line one\nline two\n'))
        with mock.patch.object(vast_pod, 'api', lambda *a, **k: {'result_url': 'https://s3.example/log'}):
            self.assertEqual(vast_pod.logs_text('5', opener=opener), 'line one\nline two\n')
        self.assertIsNone(fetched[0].get_header('Authorization'))
        with mock.patch.object(vast_pod, 'api', lambda *a, **k: {'result_url': 'http://s3.example/log'}):
            self.assertEqual(vast_pod.logs_text('5', opener=opener), '')

    def test_instance_gone_is_none(self):
        def api(method, path, *a, **k):
            raise vast_pod.VastError(404, 'not found')
        with mock.patch.object(vast_pod, 'api', api):
            self.assertIsNone(vast_pod.instance('5'))
        with mock.patch.object(vast_pod, 'api', lambda *a, **k: {'instances': None}):
            self.assertIsNone(vast_pod.instance('5'))

    def test_alive_check_tolerates_passing_failures(self):
        def busy(*a, **k):
            raise vast_pod.VastError(429, 'API requests too frequent')
        with mock.patch.object(vast_pod, 'api', busy):
            for _ in range(4):
                self.assertIsNone(vast_pod.check_alive('77'))
            with self.assertRaisesRegex(RuntimeError, 'five times'):
                vast_pod.check_alive('77')
        record = {'instances': {'id': 78, 'actual_status': 'exited', 'intended_status': 'running'}}
        with mock.patch.object(vast_pod, 'api', lambda *a, **k: record), mock.patch.object(vast_pod, 'say', lambda *a: None):
            vast_pod.DEAD_SINCE.pop('78', None)
            self.assertIsNone(vast_pod.check_alive('78'))  # one dead read proves nothing (Nov 14: 'offline' once)
            self.assertIsNone(vast_pod.check_alive('78'))
            vast_pod.DEAD_SINCE['78'] -= vast_pod.DEAD_GRACE + 1  # the state has now lasted past the grace
            self.assertIsNone(vast_pod.check_alive('78', runner_seen=vast_pod.time.monotonic()))  # the runner answers
            with self.assertRaisesRegex(RuntimeError, 'left running'):
                vast_pod.check_alive('78', runner_seen=vast_pod.time.monotonic() - 120)  # its last answer is old
            with self.assertRaisesRegex(RuntimeError, 'left running'):
                vast_pod.check_alive('78')

    def test_alive_check_forgets_a_dead_read_once_the_instance_runs_again(self):
        dead = {'instances': {'id': 79, 'actual_status': 'offline', 'intended_status': 'running'}}
        live = {'instances': {'id': 79, 'actual_status': 'running', 'intended_status': 'running'}}
        said = []
        with mock.patch.object(vast_pod, 'say', said.append):
            vast_pod.DEAD_SINCE.pop('79', None)
            with mock.patch.object(vast_pod, 'api', lambda *a, **k: dead):
                self.assertIsNone(vast_pod.check_alive('79'))
            with mock.patch.object(vast_pod, 'api', lambda *a, **k: live):
                self.assertEqual(vast_pod.check_alive('79')['actual_status'], 'running')
            self.assertNotIn('79', vast_pod.DEAD_SINCE)
            with mock.patch.object(vast_pod, 'api', lambda *a, **k: dead):
                vast_pod.DEAD_SINCE['79'] = vast_pod.time.monotonic()  # a new dead spell starts its own clock
                self.assertIsNone(vast_pod.check_alive('79'))
        self.assertEqual(len(said), 2)  # one line when it went dead, one when it came back
        stopped = {'instances': {'id': 80, 'actual_status': 'running', 'intended_status': 'stopped'}}
        with mock.patch.object(vast_pod, 'api', lambda *a, **k: stopped), mock.patch.object(vast_pod, 'say', lambda *a: None):
            vast_pod.DEAD_SINCE['80'] = vast_pod.time.monotonic() - vast_pod.DEAD_GRACE - 1
            with self.assertRaisesRegex(RuntimeError, 'left running'):
                vast_pod.check_alive('80')

    def test_list_pages(self):
        pages = {None: {'instances': [{'id': 1, 'label': 'x'}], 'next_token': 't'},
                 't': {'instances': [{'id': 2, 'label': 'y'}], 'next_token': None}}
        with mock.patch.object(vast_pod, 'api', lambda m, p, params, version: pages[params.get('after_token')]):
            self.assertEqual([i['id'] for i in vast_pod.all_instances()], [1, 2])
            self.assertEqual(vast_pod.find_instances('y'), ['2'])


class CreateTests(unittest.TestCase):
    def body(self, count=1, bid=None):
        data, digest = batch_pod.build_bundle(Path('.'), [])
        env = vast_pod.instance_env(data, digest, 'echo hi', SECRET, time.time() + 600, 10, 60, count)
        return vast_pod.create_body('msokc-vast-test', 'digest', 100, env, bid)

    def test_shape(self):
        body = self.body()
        self.assertEqual((body['image'], body['runtype'], body['args_str'], body['disk'], body['cancel_unavail']),
                         (batch_pod.IMAGES['digest'], 'args', vast_pod.START, 100, True))
        self.assertNotIn('price', body)
        env = body['env']
        self.assertEqual((env['MSOKC_BIND'], env['MSOKC_TOPO'], env['MSOKC_SECRET']), ('127.0.0.1', '0', SECRET))
        self.assertNotIn('VAST_API_KEY', json.dumps(body))
        self.assertTrue(all(not k.startswith('-p') for k in env))  # no open port
        self.assertEqual(gzip.decompress(base64.b64decode(env['MSOKC_VAST_RUNNER'])), vast_pod.VAST_RUNNER.read_bytes())
        self.assertEqual(gzip.decompress(base64.b64decode(env['MSOKC_RUNNER'])), batch_pod.RUNNER.read_bytes())
        self.assertLess(vast_pod.env_size(env), vast_pod.ENV_BUDGET)
        self.assertLess(vast_pod.ENV_BUDGET, vast_pod.ENV_LIMIT)
        self.assertGreater(vast_pod.env_size(env), sum(len(k) + len(v) for k, v in env.items()))

    def test_bid_and_topology_flag(self):
        body = self.body(count=8, bid=34.123456)
        self.assertEqual((body['price'], body['env']['MSOKC_TOPO']), (34.1235, '1'))

    def test_start_command_only_decodes_and_starts(self):
        self.assertLess(len(vast_pod.START), 4048)  # Vast's onstart limit; args_str states none
        for word in ('MSOKC_RUNNER', 'MSOKC_VAST_RUNNER', 'exec python3 vast_runner.py'):
            self.assertIn(word, vast_pod.START)


class LogTests(unittest.TestCase):
    def test_tunnel_needs_our_tag_and_host(self):
        url = 'https://brave-blue-otter.trycloudflare.com'
        good = 'MSOKC-TUNNEL %s %s' % (url, vast_pod.tag(SECRET, url))
        self.assertEqual(vast_pod.tunnel_from_log('noise\n' + good + '\n', SECRET), url)
        self.assertIsNone(vast_pod.tunnel_from_log('MSOKC-TUNNEL %s %s' % (url, '0' * 32), SECRET))
        evil = 'https://evil.example.com'
        self.assertIsNone(vast_pod.tunnel_from_log('MSOKC-TUNNEL %s %s' % (evil, vast_pod.tag(SECRET, evil)), SECRET))
        api = 'https://api.trycloudflare.com'
        self.assertIsNone(vast_pod.tunnel_from_log('MSOKC-TUNNEL %s %s' % (api, vast_pod.tag(SECRET, api)), SECRET))
        self.assertIsNone(vast_pod.tunnel_from_log(good + '\nMSOKC-TUNNEL-DOWN\n', SECRET))
        beat = 'MSOKC-HB 30 running %s %s' % (url, vast_pod.tag(SECRET, url))
        self.assertEqual(vast_pod.tunnel_from_log(beat, SECRET), url)
        self.assertEqual(vast_runner.tag(SECRET, url), vast_pod.tag(SECRET, url))

    def test_results_through_the_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = batch_runner.Runner({'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 60),
                                          'MSOKC_MINUTES': '1'}, root=tmp + '/pod')
            os.makedirs(runner.out + '/sub')
            Path(runner.out, 'sub', 'a b.txt').write_bytes(os.urandom(9000))
            Path(runner.out, 'r.json').write_text('{"ok": 1}')
            lines = vast_runner.result_lines(runner, SECRET)
            self.assertGreater(len(lines), 3)
            out = Path(tmp, 'out')
            out.mkdir()
            saved = vast_pod.files_from_log('\n'.join('2026 ' + l for l in lines), SECRET, out)
            self.assertEqual(sorted((p, ok) for p, _, _, ok in saved), [('r.json', True), ('sub/a b.txt', True)])
            self.assertEqual(Path(out, 'sub', 'a b.txt').read_bytes(), Path(runner.out, 'sub', 'a b.txt').read_bytes())
            self.assertEqual(vast_pod.files_from_log('\n'.join(lines), 'ef' * 32, Path(tmp, 'x')), [])  # wrong tag
            self.assertEqual(vast_pod.files_from_log('\n'.join(lines[1:]), SECRET, Path(tmp, 'y')), [])  # r.json gone
            torn = vast_pod.files_from_log('\n'.join(lines[:2] + lines[3:]), SECRET, Path(tmp, 'z'))  # one chunk gone
            self.assertEqual(sorted((p, ok) for p, _, _, ok in torn), [('r.json', True), ('sub/a b.txt', False)])
            self.assertFalse(Path(tmp, 'z', 'sub').exists())
            Path(runner.out, 'big').write_bytes(b'x' * (vast_runner.LOG_LIMIT + 1))
            self.assertEqual(vast_runner.result_lines(runner, SECRET), [])

    def test_log_paths_cannot_escape(self):
        data = b'x'
        text = base64.b64encode(gzip.compress(data)).decode()
        digest = hashlib.sha256(data).hexdigest()
        rows = [('../evil', 1, digest)]
        lines = ['MSOKC-FILE 0 1 %s 1 ..%%2Fevil %s' % (digest, text),
                 'MSOKC-FILES-END 1 %s' % vast_pod.tag(SECRET, json.dumps(rows))]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(vast_pod.files_from_log('\n'.join(lines), SECRET, Path(tmp)), [])
            self.assertEqual(list(Path(tmp).iterdir()), [])


class VastRunnerTests(unittest.TestCase):
    def runner(self, **env):
        base = {'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 60), 'MSOKC_MINUTES': '1',
                'CONTAINER_ID': '123', 'CONTAINER_API_KEY': POD_KEY}
        base.update(env)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        return vast_runner.VastRunner(base, root=self.tmp.name)

    def test_destroys_itself_with_the_instance_key(self):
        runner = self.runner()
        calls = []
        runner.destroy = lambda i, k: calls.append((i, k)) or 'destroy'
        self.assertEqual(runner.stop_pod(), 'destroy')
        self.assertEqual(calls, [('123', POD_KEY)])
        self.assertEqual(runner.status()['self_stop']['pod_key'], True)
        self.assertNotIn(POD_KEY, json.dumps(runner.status()))

    def test_nothing_without_id_or_key(self):
        self.assertIsNone(self.runner(CONTAINER_ID='').stop_pod())
        self.assertIsNone(self.runner(CONTAINER_API_KEY='').stop_pod())
        self.assertIsNone(self.runner(CONTAINER_ID='C.38250').stop_pod())

    def test_destroy_falls_back_to_stop(self):
        def call(replies):
            seen = []

            def fake(method, instance_id, key, body=None):
                seen.append((method, body))
                return replies[len(seen) - 1]
            return fake, seen
        fake, seen = call([(200, {'success': True})])
        self.assertEqual(vast_runner.destroy_self('1', 'k', call=fake), 'destroy')
        fake, seen = call([(404, {})])
        self.assertEqual(vast_runner.destroy_self('1', 'k', call=fake), 'destroy')
        fake, seen = call([(500, {}), (200, {'success': True})])
        self.assertEqual(vast_runner.destroy_self('1', 'k', call=fake), 'stop')
        self.assertEqual(seen, [('DELETE', None), ('PUT', {'state': 'stopped'})])
        fake, seen = call([(None, {}), (None, {})])
        self.assertIsNone(vast_runner.destroy_self('1', 'k', call=fake))

    def test_call_refuses_bad_ids(self):
        self.assertEqual(vast_runner.vast_call('DELETE', '../1', 'k'), (None, {}))
        self.assertEqual(vast_runner.vast_call('DELETE', '1', ''), (None, {}))

    def test_job_sees_no_instance_key(self):
        environ = {'CONTAINER_API_KEY': POD_KEY, 'MSOKC_SECRET': SECRET, 'RUNPOD_API_KEY': 'x', 'PATH': '/bin',
                   'HF_TOKEN': 'kept'}
        env = vast_runner.take_env(environ)
        self.assertEqual(env['CONTAINER_API_KEY'], POD_KEY)
        self.assertEqual(sorted(environ), ['HF_TOKEN', 'PATH'])

    def test_job_inherits_the_account_token_and_nothing_of_the_runner(self):
        """Vast puts the account's variables (HF_TOKEN) in the container's env. The runner must hand them to the job
        and keep its own (MSOKC_*, CONTAINER_API_KEY) away. main() does take_env on os.environ, then starts the job
        with dict(os.environ). Nov 14: session B's fetch reads HF_TOKEN from that env. The job below writes only
        whether each name is set, never a value."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = make_repo(Path(tmp.name, 'repo'))
        from test_batch_pod import bundle_env
        cmd = ('for n in HF_TOKEN CONTAINER_API_KEY MSOKC_SECRET MSOKC_CMD MSOKC_B0 MSOKC_VAST_RUNNER; do '
               'eval "v=\\${$n:-}"; if [ -n "$v" ]; then echo "$n set"; else echo "$n unset"; fi; done > "$JOB_OUT/names.txt"')
        env, _, _ = bundle_env(repo, ['serving/bench'], cmd)
        environ = dict(env, HF_TOKEN='hf_' + 'Z9' * 20, CONTAINER_API_KEY=POD_KEY, CONTAINER_ID='123',
                       MSOKC_VAST_RUNNER='x', PATH=os.environ.get('PATH', '/usr/bin:/bin'))
        runner_env = vast_runner.take_env(environ)  # environ loses MSOKC_* and the instance key
        runner = vast_runner.VastRunner(runner_env, root=str(Path(tmp.name, 'pod')))
        command = runner.prepare(runner_env)
        self.assertTrue(command)
        runner.run_job(command, dict(environ))
        names = dict(line.split() for line in Path(runner.out, 'names.txt').read_text().splitlines())
        self.assertEqual(names, {'HF_TOKEN': 'set', 'CONTAINER_API_KEY': 'unset', 'MSOKC_SECRET': 'unset',
                                 'MSOKC_CMD': 'unset', 'MSOKC_B0': 'unset', 'MSOKC_VAST_RUNNER': 'unset'})
        self.assertNotIn('hf_' + 'Z9' * 20, Path(runner.log_path).read_text())  # the runner's own log never holds it

    def test_topology_with_escape_codes(self):
        topo = vast_runner.parse_topology(ESCAPED_8)
        self.assertEqual((topo['gpus'], topo['all_pairs_nvlink'], topo['not_nvlink']), (8, True, []))

    def test_topology(self):
        self.assertEqual(vast_runner.parse_topology(ALL_NV)['all_pairs_nvlink'], True)
        split = vast_runner.parse_topology(SPLIT)
        self.assertEqual((split['gpus'], split['all_pairs_nvlink']), (3, False))
        self.assertIn('GPU0-GPU2:SYS', split['not_nvlink'])
        self.assertFalse(vast_runner.parse_topology('nothing')['all_pairs_nvlink'])

    def test_watchdog_waits_then_destroys(self):
        clock = [0.0]
        calls = []

        def sleep(s):
            clock[0] += s
        result = vast_runner.watchdog('1', 'k', 100.0, mono=lambda: clock[0], sleep=sleep,
                                      destroy=lambda i, k: calls.append(clock[0]) or ('destroy' if len(calls) > 1
                                                                                       else None))
        self.assertEqual(result, 'destroy')
        self.assertGreaterEqual(calls[0], 100.0 + vast_runner.WATCHDOG_GRACE)

    def test_tunnel_line_is_tagged(self):
        runner = self.runner()

        class Proc:
            stdout = iter(['INF starting\n', '|  https://red-fox-run.trycloudflare.com  |\n'])
            returncode = 1

            def wait(self):
                return 1
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            vast_runner.run_tunnel(runner, '/bin/cloudflared', 8765, popen=lambda *a, **k: Proc(),
                                   sleep=lambda s: None, rounds=1)
        url = 'https://red-fox-run.trycloudflare.com'
        self.assertIn('MSOKC-TUNNEL %s %s' % (url, vast_runner.tag(SECRET, url)), printed.getvalue())
        self.assertIn('MSOKC-TUNNEL-DOWN', printed.getvalue())
        self.assertNotIn(SECRET, printed.getvalue())

    def test_cloudflared_must_match_its_digest(self):
        payload = b'binary'

        def opener(request, timeout=None):
            return contextlib.closing(io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, 'cloudflared')
            self.assertFalse(vast_runner.fetch_cloudflared(dest, opener=opener))
            self.assertFalse(os.path.exists(dest))
            self.assertTrue(vast_runner.fetch_cloudflared(dest, digest=hashlib.sha256(payload).hexdigest(),
                                                          opener=opener))
            self.assertTrue(os.access(dest, os.X_OK))
        self.assertTrue(vast_runner.CLOUDFLARED_URL.startswith('https://github.com/cloudflare/cloudflared/'))


class FakeVast:
    """The Vast API as vast_pod.api sees it, with a real VastRunner behind the 'tunnel'."""

    def __init__(self, root, credit=50.0, offers=None, gpus=H200, topo=None, create_error=None, keep=False,
                 lost_reply=False, tunnel_dead=False):
        self.root, self.credit, self.gpus, self.topo = root, credit, gpus, topo
        self.offers = offers if offers is not None else [raw_offer(id=101, price=4.0), raw_offer(id=102, price=6.0)]
        self.create_error, self.keep, self.lost_reply, self.tunnel_dead = create_error, keep, lost_reply, tunnel_dead
        self.calls, self.created, self.destroyed, self.instances = [], [], [], {}
        self.server = self.runner = None
        self.port = free_port()
        self.guard = FakeGuard()

    def api(self, method, path, params=None, body=None, version='v0', timeout=30):
        self.calls.append((method, path))
        if path == '/users/current/':
            return {'credit': self.credit, 'api_key': FAKE_KEY, 'email': 'someone@example.com'}
        if path == '/bundles/':
            query = json.loads(params['q'])
            return {'offers': [o for o in self.offers if o['num_gpus'] == query['num_gpus']['eq']]}
        if method == 'PUT' and path.startswith('/asks/'):
            return self.create(path.split('/')[2], body)
        if method == 'GET' and path == '/instances/' and version == 'v1':
            return {'instances': list(self.instances.values()), 'next_token': None}
        if path.startswith('/instances/'):
            instance_id = path.split('/')[2]
            if method == 'GET':
                if instance_id not in self.instances:
                    raise vast_pod.VastError(404, 'not_found')
                return {'instances': self.instances[instance_id]}
            if method == 'DELETE':
                return self.destroy(instance_id)
        raise AssertionError((method, path))

    def create(self, offer_id, body):
        self.created.append(body)
        if self.create_error:
            raise vast_pod.VastError(410, 'no_such_ask')
        instance_id = str(1000 + len(self.created))
        offer = [o for o in self.offers if str(o['id']) == offer_id][0]
        self.instances[instance_id] = dict(id=int(instance_id), label=body['label'], actual_status='running',
                                           intended_status='running', num_gpus=offer['num_gpus'],
                                           dph_total=vast_pod.hourly(vast_pod.normal(offer), body['disk'],
                                                                     body.get('price')))
        env = dict(body['env'], CONTAINER_ID=instance_id, CONTAINER_API_KEY=POD_KEY)
        self.runner = vast_runner.VastRunner(env, root=self.root)
        self.runner.destroy = lambda i, k: 'destroy'
        self.runner.update(gpus=self.gpus, ram={'MemTotal': 2000.0}, topo=self.topo)
        if not self.tunnel_dead:
            self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.runner.update(tunnel='http://127.0.0.1:%d' % self.port)
        job_env = dict(os.environ, **env)
        vast_runner.take_env(job_env)
        threading.Thread(target=self.runner.start, args=(env, job_env), daemon=True).start()
        if self.lost_reply:
            raise RuntimeError('Vast request failed (timeout); key and reply withheld')
        return {'success': True, 'new_contract': int(instance_id)}

    def logs(self, instance_id, *a, **k):
        if self.runner is None:
            return ''
        url = self.runner.tunnel
        lines = ['MSOKC-START', 'MSOKC-TUNNEL %s %s' % (url, vast_runner.tag(self.runner.secret, url))]
        if self.runner.state in batch_runner.TERMINAL:
            lines += vast_runner.result_lines(self.runner, self.runner.secret)
        return '\n'.join(lines) + '\n'

    def destroy(self, instance_id):
        self.destroyed.append(instance_id)
        if not self.keep:
            self.instances.pop(instance_id, None)
            self.close()
        return {'success': True}

    def close(self):
        if self.runner is not None:
            self.runner.kill_job(grace=1)
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.out = Path(self.tmp.name, 'results')

    def tearDown(self):
        self.tmp.cleanup()

    def launch(self, fake, command, *extra):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(vast_pod, 'api', fake.api), mock.patch.object(vast_pod, 'logs_text', fake.logs), \
                mock.patch.object(vast_pod, 'arm_guard', lambda *a: fake.guard), \
                mock.patch.object(vast_pod, 'guard_pids', lambda i: []), \
                mock.patch.object(vast_pod, 'REPO', self.repo), \
                mock.patch.object(vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z')), \
                mock.patch.multiple(vast_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1, GONE_EVERY=0.05,
                                    GONE_LIMIT=1, RECHECK_SECONDS=0, LOST_LIMIT=1), \
                mock.patch.dict(os.environ, {'VAST_API_KEY': FAKE_KEY}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = vast_pod.main(['run', '--gpu', 'h200', '--minutes', '10', '--out', str(self.out),
                                      '--cmd', command, *extra])
            finally:
                fake.close()
        return code, stdout.getvalue() + stderr.getvalue()

    def summary(self):
        return json.loads((self.out / 'batch_vast' / 'summary.json').read_text())

    def assert_no_secret_written(self, fake, printed):
        secret = fake.created[0]['env']['MSOKC_SECRET']
        for value in (secret, FAKE_KEY, POD_KEY, 'someone@example.com'):
            self.assertNotIn(value, printed)
            for path in self.out.rglob('*'):
                if path.is_file():
                    self.assertNotIn(value.encode(), path.read_bytes(), path)

    def test_create_poll_download_destroy(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        command = 'mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/r.txt" && cp serving/bench/a.py "$JOB_OUT/"'
        code, printed = self.launch(fake, command, '--path', 'serving/bench', '--purpose', 'smoke')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'sub' / 'r.txt').read_text(), 'hello')
        self.assertEqual((self.out / 'a.py').read_text(), 'print("bench")\n')
        summary = self.summary()
        self.assertTrue(summary['destroy_verified'])
        self.assertEqual(summary['via'], 'tunnel')
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertTrue(fake.guard.terminated)
        self.assertEqual(fake.created[0]['label'][:11], 'msokc-vast-')
        self.assertRegex(summary['spend_line'], r'^\| \d\d:\d\d-\d\d:\d\d \| vast 1001 \| 1× H200 SXM on-demand, '
                                                r'\$4\.\d\d/h \(Vast, Testland, TT\) \| [\d.]+ \| about \$[\d.]+ \| smoke '
                                                r'\| done \(exit 0\); destroy verified \|$')
        self.assertEqual((self.out / 'batch_vast' / 'spend_line.md').read_text().strip(), summary['spend_line'])
        self.assertIn(('PUT', '/asks/101/'), fake.calls)  # the cheaper fitting offer
        self.assert_no_secret_written(fake, printed)

    def test_env_over_budget_refused_before_create(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        big = self.repo / 'serving' / 'bench' / 'noise.py'
        big.write_text('x = %r\n' % os.urandom(20000).hex())
        code, printed = self.launch(fake, 'true', '--path', 'serving/bench')
        self.assertEqual(code, 2, printed)
        self.assertIn('Vast refuses more than 32 KB', printed)
        self.assertEqual(fake.created, [])

    def test_ignored_lab_input_goes_as_an_upload(self):
        with open(self.repo / '.gitignore', 'a') as f:
            f.write('/results/lab-inputs/\n')
        lab = self.repo / 'results' / 'lab-inputs' / 'tokenizer.json'
        lab.parent.mkdir(parents=True)
        lab.write_text('{"vocab": "gated"}')
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'cp results/lab-inputs/tokenizer.json "$JOB_OUT/"', '--upload-ignored',
                                    'results/lab-inputs/tokenizer.json')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'tokenizer.json').read_text(), '{"vocab": "gated"}')
        self.assertNotIn('gated', json.dumps(fake.created[0]))  # never in the create request
        plan = json.loads((self.out / 'batch_vast' / 'plan.json').read_text())
        self.assertEqual(plan['ignored_uploads_sent'], ['results/lab-inputs/tokenizer.json'])
        self.assertEqual(plan['uploads'][0]['ignored'], True)
        self.out = Path(self.tmp.name, 'results2')
        code, printed = self.launch(FakeVast(str(Path(self.tmp.name, 'pod2'))), 'true', '--upload-ignored',
                                    'serving/bench/a.py')
        self.assertEqual(code, 2)
        self.assertIn('--upload-ignored takes a file under results/lab-inputs/ only', printed)

    def test_spend_file_appends(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        spend = Path(self.tmp.name, 'spend.md')
        spend.write_text('| UTC | Pod |\n')
        code, printed = self.launch(fake, 'true', '--spend-file', str(spend))
        self.assertEqual(code, 0, printed)
        self.assertEqual(spend.read_text().splitlines()[1], self.summary()['spend_line'])

    def test_dry_run_creates_nothing(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 0, printed)
        self.assertEqual([c for c in fake.calls if c[0] != 'GET'], [])
        self.assertFalse(self.out.exists())
        plan = json.loads(printed[printed.index('{'):])
        self.assertEqual((plan['offer']['id'], plan['refused']), ('101', None))
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), credit=1.0)
        code, printed = self.launch(fake, 'true', '--dry-run')
        self.assertEqual(code, 2)
        self.assertIn('under the $4.00 floor', printed)
        self.assertEqual([c for c in fake.calls if c[0] != 'GET'], [])

    def test_low_credit_creates_nothing(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), credit=4.5)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 2, printed)
        self.assertEqual(fake.created, [])

    def test_failed_job_still_fetches_and_destroys(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'echo partial > "$JOB_OUT/p.txt"; exit 3')
        self.assertEqual(code, 1, printed)
        self.assertEqual((self.out / 'p.txt').read_text(), 'partial\n')
        self.assertTrue(self.summary()['destroy_verified'])

    def test_wrong_gpus_destroy(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), gpus=[{'name': 'NVIDIA H200 NVL'}])
        code, printed = self.launch(fake, 'sleep 5')
        self.assertEqual(code, 1, printed)
        self.assertIn('Wrong GPUs', printed)
        self.assertEqual(fake.destroyed[:1], ['1001'])

    def test_eight_without_nvlink_everywhere_destroy(self):
        offers = [raw_offer(id=201, n=8, price=40.0, ram_mb=2063000)]
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), offers=offers, gpus=H200 * 8,
                        topo=vast_runner.parse_topology(SPLIT), credit=500.0)
        code, printed = self.launch(fake, 'sleep 5', '--count', '8', '--max-price', '45')
        self.assertEqual(code, 1, printed)
        self.assertIn('Not every GPU pair has NVLink', printed)
        self.assertTrue(self.summary()['destroy_verified'])

    def test_two_gpus_on_nvlink_run(self):  # Nov 13, lane W: a two-GPU job, the pair on NVLink
        offers = [raw_offer(id=202, n=2, price=8.0)]
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), offers=offers, gpus=H200 * 2,
                        topo=vast_runner.parse_topology(ALL_NV), credit=500.0)
        code, printed = self.launch(fake, 'true', '--count', '2')
        self.assertEqual(code, 0, printed)
        self.assertIn('every pair NVLink: True', printed)
        self.assertEqual(fake.created[0]['disk'], 200)  # the two-GPU default: 200 GB, not 800
        self.assertTrue(self.summary()['destroy_verified'])

    def test_two_gpus_without_nvlink_destroy(self):
        offers = [raw_offer(id=202, n=2, price=8.0)]
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), offers=offers, gpus=H200 * 2,
                        topo=vast_runner.parse_topology(PAIR_SYS), credit=500.0)
        code, printed = self.launch(fake, 'sleep 5', '--count', '2')
        self.assertEqual(code, 1, printed)
        self.assertIn('Not every GPU pair has NVLink', printed)
        self.assertTrue(self.summary()['destroy_verified'])

    def test_two_needs_an_nvlink_figure(self):
        checks = dict(gpu='h200', count=2, disk_gb=200, min_ram_gb=0, minutes=20, min_rel=0.95, min_down=1000,
                      any_host=False, allow_no_nvlink=False)
        self.assertEqual(vast_pod.problems(vast_pod.normal(raw_offer(n=2)), **checks), [])
        self.assertIn('no NVLink figure', vast_pod.problems(vast_pod.normal(raw_offer(n=2, nvlink=0)), **checks))

    def test_count_choices(self):
        base = ['run', '--gpu', 'h200', '--minutes', '10', '--cmd', 'true', '--out', 'o']
        self.assertEqual(vast_pod.parser().parse_args(base + ['--count', '2']).count, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            vast_pod.parser().parse_args(base + ['--count', '4'])

    def test_eight_needs_max_price_above_the_cap(self):
        offers = [raw_offer(id=201, n=8, price=54.0, ram_mb=2063000)]
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), offers=offers, credit=500.0)
        code, printed = self.launch(fake, 'true', '--count', '8')
        self.assertEqual(code, 2, printed)
        self.assertIn('name a --max-price', printed)
        self.assertEqual(fake.created, [])

    def test_unverified_destroy_is_exit_3_and_keeps_the_guard(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), keep=True)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 3, printed)
        self.assertFalse(fake.guard.terminated)
        self.assertIn('DESTROY NOT VERIFIED', printed)
        self.assertFalse(self.summary()['destroy_verified'])

    def test_no_capacity_is_exit_4(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), create_error=True)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 4, printed)

    def test_lost_reply_destroys_the_instance_found_by_label(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), lost_reply=True)
        code, printed = self.launch(fake, 'sleep 5')
        self.assertEqual(code, 1, printed)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertEqual(fake.instances, {})

    def test_results_from_the_log_when_the_tunnel_breaks(self):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        real_download = batch_pod.download

        def broken(*a, **k):
            raise RuntimeError('Could not download r.txt')
        with mock.patch.object(batch_pod, 'download', broken):
            code, printed = self.launch(fake, 'printf small > "$JOB_OUT/r.txt"')
        self.assertIs(batch_pod.download, real_download)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'r.txt').read_text(), 'small')
        self.assertEqual(self.summary()['via'], 'log')

    def test_routes_restored(self):
        before = batch_pod.proxy_base
        fake = FakeVast(str(Path(self.tmp.name, 'pod')))
        self.launch(fake, 'true')
        self.assertIs(batch_pod.proxy_base, before)


class GuardTests(unittest.TestCase):
    def test_waits_then_destroys_and_records(self):
        clock = [0.0]
        deleted = []
        listed = [{'id': 5}]

        def api(method, path, params=None, body=None, version='v0', timeout=30):
            if method == 'DELETE':
                deleted.append(clock[0])
                listed.clear()
                return {'success': True}
            if version == 'v1':
                return {'instances': list(listed), 'next_token': None}
            if listed:
                return {'instances': {'id': 5}}
            raise vast_pod.VastError(404, 'gone')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(vast_pod, 'api', api), \
                mock.patch.dict(os.environ, {'VAST_API_KEY': FAKE_KEY}):
            a = type('A', (), dict(instance_id='5', deadline_epoch=str(time.time() + 600),
                                   evidence=os.path.join(tmp, 'g.json')))()
            code = vast_pod.cmd_guard(a, sleep=lambda s: clock.__setitem__(0, clock[0] + s), mono=lambda: clock[0])
            self.assertEqual(code, 0)
            self.assertGreaterEqual(deleted[0], 599)
            self.assertEqual(json.loads(Path(tmp, 'g.json').read_text())['state'], 'destroyed')

    def test_far_deadline_refused_without_api(self):
        with mock.patch.object(vast_pod, 'api', mock.Mock(side_effect=AssertionError)):
            code = vast_pod.main(['guard', '--instance-id', '5', '--deadline-epoch', str(time.time() + 99999),
                                  '--evidence', '/nonexistent/g.json'])
        self.assertEqual(code, 2)


if __name__ == '__main__':
    unittest.main()
