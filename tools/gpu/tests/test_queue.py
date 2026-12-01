"""Tests for the queue pod: queue_runner.py (on the pod), pod_queue.py (agents) and queue_pod.py (operator).
No network: the pod is a local QueueRunner, Vast is test_vast_pod's fake, the tunnel is a local port.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import contextlib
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

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import batch_pod  # noqa: E402
import batch_runner  # noqa: E402
import pod_queue  # noqa: E402
import queue_pod  # noqa: E402
import queue_runner  # noqa: E402
import vast_pod  # noqa: E402
import vast_runner  # noqa: E402
from test_batch_pod import FakeGuard, free_port, git, make_repo  # noqa: E402
from test_vast_pod import FAKE_KEY, H200, POD_KEY, FakeVast, raw_offer  # noqa: E402

SECRET = '9f' * 32


def add_lab_input(repo, name='config.json', text='{"hidden": 1}'):
    with open(repo / '.gitignore', 'a') as f:
        f.write('/results/lab-inputs/\n')
    git(repo, 'add', '.gitignore')
    git(repo, 'commit', '-qm', 'ignore lab inputs')
    path = repo / 'results' / 'lab-inputs' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return 'results/lab-inputs/' + name


class LocalPod:
    """A QueueRunner serving on a local port, with pod.json written as queue_pod.py writes it."""

    def __init__(self, tmp, name='lab', minutes=10, margin=60):
        self.tmp = Path(tmp)
        self.name = name
        self.destroyed = []
        env = {'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + minutes * 60),
               'MSOKC_MINUTES': str(minutes), 'MSOKC_MARGIN': str(margin), 'CONTAINER_ID': '55',
               'CONTAINER_API_KEY': POD_KEY}
        sgl = self.tmp / 'sgl'
        (sgl / 'python').mkdir(parents=True)
        (sgl / 'python' / 'model.py').write_text('stock\n')
        self.runner = queue_runner.QueueRunner(env, root=str(self.tmp / 'pod'), jobs=str(self.tmp / 'queue'),
                                               keep=str(self.tmp / 'keep'), sglang=str(sgl),
                                               pristine=str(self.tmp / 'pristine'))
        self.runner.destroy = lambda i, k: self.destroyed.append(i) or 'destroy'
        self.port = free_port()
        self.server = queue_runner.make_server(self.runner, self.port, '127.0.0.1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        job_env = dict(os.environ)
        job_env.pop('VAST_API_KEY', None)
        threading.Thread(target=self.runner.work, args=(job_env,), daemon=True).start()
        queue_pod.write_pod(name, dict(name=name, url='http://127.0.0.1:%d' % self.port, secret=SECRET,
                                       instance_id='55', deadline_epoch=time.time() + minutes * 60,
                                       controller_pid=1))

    def close(self):
        self.runner.kill_job(grace=1)
        self.server.shutdown()
        self.server.server_close()


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.patches = [mock.patch.object(pod_queue, 'REPO', self.repo),
                        mock.patch.object(pod_queue, 'POLL_SECONDS', 0.05),
                        mock.patch.object(pod_queue, 'LOST_LIMIT', 2),
                        mock.patch.object(pod_queue, 'MIN_MINUTES', 0.01),
                        mock.patch.object(queue_runner, 'MIN_MINUTES', 0.01),
                        mock.patch.dict(os.environ, {'MSOKC_QUEUE_HOME': str(Path(self.tmp.name, 'home'))}),
                        mock.patch.object(queue_runner.QueueRunner, 'kill_job',
                                          lambda self, grace=15: batch_runner.Runner.kill_job(self, grace=1))]
        for patch in self.patches:
            patch.start()
        self.printed = io.StringIO()
        self.quiet = contextlib.ExitStack()
        self.quiet.enter_context(contextlib.redirect_stdout(self.printed))
        self.quiet.enter_context(contextlib.redirect_stderr(self.printed))
        self.pod = None

    def tearDown(self):
        self.quiet.close()
        if self.pod is not None:
            self.pod.close()
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def submit(self, out, cmd, minutes=1.0, *extra):
        return pod_queue.main(['submit', '--pod', 'lab', '--out', str(Path(self.tmp.name, out)), '--cmd', cmd,
                               '--minutes', str(minutes), *extra])

    def record(self, out):
        return json.loads(Path(self.tmp.name, out, pod_queue.RECORD).read_text())

    def test_one_job_with_bundle_uploads_and_an_ignored_file(self):
        self.pod = LocalPod(self.tmp.name)
        lab = add_lab_input(self.repo)
        cmd = ('cat serving/bench/a.py "%s" serving/patches/p.diff > "$JOB_OUT/seen.txt" && mkdir -p "$JOB_OUT/d"'
               ' && echo "$JOB_ID $KEEP" > "$JOB_OUT/d/env.txt"' % lab)
        code = self.submit('o1', cmd, 1.0, '--path', 'serving/bench', '--upload', 'serving/patches/p.diff',
                           '--upload-ignored', lab, '--who', 'lane-a')
        self.assertEqual(code, 0, self.printed.getvalue())
        out = Path(self.tmp.name, 'o1')
        self.assertIn('{"hidden": 1}', (out / 'seen.txt').read_text())
        self.assertEqual((out / 'd' / 'env.txt').read_text().split()[0], 'j0001')
        record = self.record('o1')
        self.assertEqual(record['job']['who'], 'lane-a')
        self.assertEqual(record['spec']['ignored_uploads_sent'], [lab])
        self.assertTrue(all(f['verified'] for f in record['files']))
        self.assertNotIn(SECRET, self.printed.getvalue())
        self.assertIn('job j0001 done, exit code 0', self.printed.getvalue())

    def test_two_submitters_at_once_run_in_turn(self):
        self.pod = LocalPod(self.tmp.name)
        codes = {}

        def go(name):
            codes[name] = self.submit(name, 'date +%s.%N > "$JOB_OUT/start"; sleep 0.5; date +%s.%N > "$JOB_OUT/end"')
        threads = [threading.Thread(target=go, args=(n,)) for n in ('a', 'b')]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(codes, {'a': 0, 'b': 0}, self.printed.getvalue())
        spans = sorted((float(Path(self.tmp.name, n, 'start').read_text()), float(Path(self.tmp.name, n,
                                                                                       'end').read_text()))
                       for n in ('a', 'b'))
        self.assertLessEqual(spans[0][1], spans[1][0])  # one at a time
        self.assertEqual(sorted(self.record(n)['job']['id'] for n in ('a', 'b')), ['j0001', 'j0002'])

    def test_a_hung_job_is_killed_and_the_queue_goes_on(self):
        self.pod = LocalPod(self.tmp.name)
        code = self.submit('hang', 'echo begun; sleep 60', 0.02)
        self.assertEqual(code, 1)
        job = self.record('hang')['job']
        self.assertEqual((job['state'], job['exit_code']), ('timeout', None))
        self.assertIn('begun', Path(self.tmp.name, 'hang', 'job.log').read_text())
        self.assertEqual(self.submit('next', 'echo fine > "$JOB_OUT/f"'), 0)

    def test_a_failed_job_does_not_stop_the_queue(self):
        self.pod = LocalPod(self.tmp.name)
        self.assertEqual(self.submit('bad', 'echo partial > "$JOB_OUT/p"; exit 3'), 1)
        job = self.record('bad')['job']
        self.assertEqual((job['state'], job['exit_code']), ('failed', 3))
        self.assertEqual(Path(self.tmp.name, 'bad', 'p').read_text(), 'partial\n')
        self.assertEqual(self.submit('good', 'true'), 0)

    def test_keep_outlives_a_job_and_sglang_comes_back_clean(self):
        self.pod = LocalPod(self.tmp.name)
        tree = self.pod.runner.sglang
        self.assertEqual(self.submit('w', 'echo built > "$KEEP/kernel.so"; echo patched > %s/python/model.py' % tree),
                         0)
        self.assertEqual(self.submit('r', 'cat "$KEEP/kernel.so" %s/python/model.py > "$JOB_OUT/r"' % tree), 0)
        self.assertEqual(Path(self.tmp.name, 'r', 'r').read_text(), 'built\nstock\n')
        self.assertEqual(self.submit('p', 'echo patched > %s/python/model.py' % tree), 0)
        self.assertEqual(self.submit('k', 'cat %s/python/model.py > "$JOB_OUT/k"' % tree, 1.0, '--keep-sglang'), 0)
        self.assertEqual(Path(self.tmp.name, 'k', 'k').read_text(), 'patched\n')

    def test_a_job_past_the_deadline_is_refused(self):
        self.pod = LocalPod(self.tmp.name, minutes=3)  # jobs must end within 2 minutes
        self.assertEqual(self.submit('late', 'true', 2.5), 2)
        self.assertIn('past the pod', self.printed.getvalue())
        self.assertEqual(self.submit('fits', 'true', 1.0), 0)

    def test_queued_work_counts_against_the_deadline(self):
        self.pod = LocalPod(self.tmp.name, minutes=3)
        runner = self.pod.runner
        ok, _ = runner._fits(1.5, runner.mono())
        self.assertTrue(ok)
        runner.order.append('jx')
        runner.jobs['jx'] = type('J', (), dict(minutes=1.5))()
        ok, over = runner._fits(1.5, runner.mono())
        self.assertFalse(ok)
        self.assertGreater(over, 0)
        runner.order.clear()

    def test_the_pod_deadline_kills_a_running_job(self):
        self.pod = LocalPod(self.tmp.name, minutes=0.06, margin=0)  # 3.6 s, and jobs may run to the end
        runner = self.pod.runner
        threading.Thread(target=runner.hold, kwargs=dict(sleep=lambda s: time.sleep(min(s, 0.05)), rounds=1),
                         daemon=True).start()
        code = self.submit('cut', 'sleep 60', 0.055)
        self.assertEqual(code, 1, self.printed.getvalue())
        job = self.record('cut')['job']
        self.assertEqual(job['state'], 'killed', job)
        for _ in range(100):
            if self.pod.destroyed:
                break
            time.sleep(0.05)
        self.assertEqual(self.pod.destroyed[:1], ['55'])  # the pod destroys itself at its deadline

    def test_bad_specs_and_secret(self):
        self.pod = LocalPod(self.tmp.name)
        pod = pod_queue.Pod('lab')
        for spec in ({}, dict(who='x', cmd='', minutes=1, bundle=dict(size=1, sha256='0' * 64)),
                     dict(who='x', cmd='true', minutes=999, bundle=dict(size=1, sha256='0' * 64)),
                     dict(who='x', cmd='true', minutes=1, bundle=dict(size=1, sha256='0' * 64),
                          uploads=[dict(path='../x', size=1, sha256='0' * 64)])):
            code, reply = pod.json('PUT', '/jobs', spec)
            self.assertEqual(code, 400, (spec, reply))
        pod.pod = dict(pod.pod, secret='00' * 32)
        answered, code, _ = pod.call('GET', '/jobs')
        self.assertEqual((answered, code), (True, 403))

    def test_pieces_resume_and_bad_sha_is_refused(self):
        self.pod = LocalPod(self.tmp.name)
        data, digest = batch_pod.build_bundle(self.repo, ['serving/bench/a.py'])
        pod = pod_queue.Pod('lab')
        code, reply = pod.json('PUT', '/jobs', dict(who='t', cmd='true', minutes=1,
                                                    bundle=dict(size=len(data), sha256=digest)))
        job = reply['id']
        code, reply = pod_queue.put_piece(pod, job, 'bundle', 5, data[5:])
        self.assertEqual((code, reply.get('got')), (409, 0))
        with mock.patch.object(pod_queue, 'PIECE', 7):
            pod_queue.send_file(pod, job, 'bundle', data)
        self.assertEqual(pod.json('PUT', '/jobs/%s/submit' % job)[0], 200)
        code, reply = pod.json('PUT', '/jobs', dict(who='t', cmd='true', minutes=1,
                                                    bundle=dict(size=len(data), sha256='1' * 64)))
        code, reply = pod_queue.put_piece(pod, reply['id'], 'bundle', 0, data)
        self.assertEqual((code, reply.get('got')), (400, 0))

    def test_no_pod_file_is_refused(self):
        self.assertEqual(self.submit('x', 'true'), 2)
        self.assertIn('No queue pod named lab', self.printed.getvalue())

    def test_pod_file_must_be_private(self):
        self.pod = LocalPod(self.tmp.name)
        os.chmod(queue_pod.pod_file('lab'), 0o644)
        self.assertEqual(self.submit('x', 'true'), 2)

    def test_lost_pod_is_exit_3(self):
        self.pod = LocalPod(self.tmp.name)
        self.pod.close()
        self.pod = None
        self.assertEqual(self.submit('x', 'true'), 3)

    def test_ignored_files_only_under_lab_inputs(self):
        lab = add_lab_input(self.repo)
        self.assertEqual([r for r, _, _ in pod_queue.lab_inputs.pick(self.repo, [lab])], [lab])
        Path(self.repo, 'results', 'lab-inputs', 'link').symlink_to('/etc/hostname')
        (self.repo / 'results' / 'lab-inputs' / '.hidden').write_text('x')
        for bad in ('serving/bench/a.py', 'results/lab-inputs/../../serving/bench/a.py', 'results/lab-inputs/link',
                    'results/lab-inputs/.hidden', 'results/lab-inputs/none.json'):
            with self.assertRaises(batch_pod.Refused, msg=bad):
                pod_queue.lab_inputs.pick(self.repo, [bad])
        with open(self.repo / '.gitignore', 'a') as f:
            f.write('!/results/lab-inputs/\n')
        with self.assertRaisesRegex(batch_pod.Refused, 'not git-ignored'):
            pod_queue.lab_inputs.pick(self.repo, [lab])

    def test_submitter_holds_no_provider_power(self):
        source = (GPU / 'pod_queue.py').read_text()
        for word in ('VAST_API_KEY', 'RUNPOD_API_KEY', 'import vast_pod', 'console.vast.ai', 'runpod_control'):
            self.assertNotIn(word, source)


class QueueFake(FakeVast):
    """test_vast_pod's fake Vast, with a QueueRunner behind the tunnel."""

    def create(self, offer_id, body):
        self.created.append(body)
        instance_id = str(1000 + len(self.created))
        offer = [o for o in self.offers if str(o['id']) == offer_id][0]
        self.instances[instance_id] = dict(id=int(instance_id), label=body['label'], actual_status='running',
                                           intended_status='running', num_gpus=offer['num_gpus'],
                                           dph_total=vast_pod.hourly(vast_pod.normal(offer), body['disk'],
                                                                     body.get('price')))
        env = dict(body['env'], CONTAINER_ID=instance_id, CONTAINER_API_KEY=POD_KEY)
        root = Path(self.root)
        self.runner = queue_runner.QueueRunner(env, root=str(root / 'pod'), jobs=str(root / 'queue'),
                                               keep=str(root / 'keep'), sglang=str(root / 'nosgl'),
                                               pristine=str(root / 'pristine'))
        self.runner.destroy = lambda i, k: 'destroy'
        self.runner.update(gpus=self.gpus, ram={'MemTotal': 2000.0}, topo=self.topo, tunnel='http://127.0.0.1:%d'
                           % self.port)
        self.server = queue_runner.make_server(self.runner, self.port, '127.0.0.1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self.runner.work, args=(dict(os.environ),), daemon=True).start()
        return {'success': True, 'new_contract': int(instance_id)}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.home = Path(self.tmp.name, 'home')
        queue_pod.STOPPING.clear()
        queue_pod.OPEN.clear()

    def tearDown(self):
        queue_pod.STOPPING.clear()
        queue_pod.OPEN.clear()
        self.tmp.cleanup()

    @contextlib.contextmanager
    def patched(self, fake):
        printed = io.StringIO()
        with mock.patch.object(vast_pod, 'api', fake.api), mock.patch.object(vast_pod, 'logs_text', fake.logs), \
                mock.patch.object(vast_pod, 'arm_guard', lambda *a: fake.guard), \
                mock.patch.object(vast_pod, 'guard_pids', lambda i: []), \
                mock.patch.object(vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z')), \
                mock.patch.multiple(vast_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1, GONE_EVERY=0.05,
                                    GONE_LIMIT=1, RECHECK_SECONDS=0, LOST_LIMIT=1, MIN_MINUTES=0.1), \
                mock.patch.multiple(queue_pod, REPO=self.repo, WATCH_SECONDS=0.05, END_EARLY=0), \
                mock.patch.multiple(pod_queue, REPO=self.repo, POLL_SECONDS=0.05, LOST_LIMIT=1), \
                mock.patch.dict(os.environ, {'VAST_API_KEY': FAKE_KEY, 'MSOKC_QUEUE_HOME': str(self.home)}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                yield printed
            finally:
                fake.close()

    def start(self, fake, *extra, minutes='10'):
        return queue_pod.main(['start', '--name', 'lab', '--gpu', 'h200', '--minutes', minutes, *extra])

    def agent(self, results, *jobs, stop=True):
        def run():
            for _ in range(400):
                if queue_pod.pod_file('lab').exists():
                    break
                time.sleep(0.02)
            for i, (cmd, minutes) in enumerate(jobs):
                results.append(pod_queue.main(['submit', '--pod', 'lab', '--out', str(Path(self.tmp.name, 'o%d' % i)),
                                               '--cmd', cmd, '--minutes', str(minutes), '--who', 'lane-%d' % i]))
            if stop:
                queue_pod.STOPPING.append(1)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def test_start_jobs_stop(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        results = []
        with self.patched(fake) as printed:
            thread = self.agent(results, ('echo one > "$JOB_OUT/a"', 1), ('exit 4', 1))
            code = self.start(fake)
            thread.join(10)
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(results, [0, 1])
        self.assertEqual(Path(self.tmp.name, 'o0', 'a').read_text(), 'one\n')
        root = self.repo / 'results' / 'queue' / 'lab'
        log = (root / 'queue.log').read_text().splitlines()
        self.assertEqual(len(log), 4, log)
        self.assertIn('| j0001 | lane-0 | done | 0 |', log[2])
        self.assertIn('| j0002 | lane-1 | failed | 4 |', log[3])
        spend = (root / 'spend.md').read_text().strip()
        self.assertRegex(spend, r'^\| \d\d:\d\d-\d\d:\d\d \| vast 1001 \| 1× H200 SXM on-demand, .*\| queue pod lab \| '
                                r'2 jobs; stopped by the operator; destroy verified \|$')
        self.assertFalse(queue_pod.pod_file('lab').exists())
        self.assertTrue(fake.guard.terminated)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        body = fake.created[0]
        self.assertEqual(body['args_str'], queue_pod.QSTART)
        self.assertLessEqual(vast_pod.env_size(body['env']), vast_pod.ENV_BUDGET)
        for value in (FAKE_KEY, POD_KEY, body['env']['MSOKC_SECRET']):
            self.assertNotIn(value, printed.getvalue())
            for path in list(root.rglob('*')) + list(Path(self.tmp.name, 'o0').rglob('*')):
                if path.is_file():
                    self.assertNotIn(value.encode(), path.read_bytes(), path)

    def test_stop_with_a_job_running(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        results = []
        with self.patched(fake) as printed:
            def stopper():
                for _ in range(500):
                    jobs = fake.runner.jobs if fake.runner else {}
                    if any(j.state == 'running' for j in list(jobs.values())):
                        queue_pod.STOPPING.append(1)
                        return
                    time.sleep(0.02)
            thread = self.agent(results, ('sleep 60', 2), stop=False)
            threading.Thread(target=stopper, daemon=True).start()
            code = self.start(fake)
            thread.join(10)
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(results, [3])  # the submitter lost the pod
        log = (self.repo / 'results' / 'queue' / 'lab' / 'queue.log').read_text()
        self.assertIn('running, then the pod stopped', log)

    def test_the_deadline_closes_the_queue(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        results = []
        with self.patched(fake) as printed, mock.patch.object(queue_pod, 'margin_for', lambda m: 1):
            thread = self.agent(results, ('true', 0.5), stop=False)
            code = self.start(fake, minutes='0.15')
            thread.join(10)
        self.assertEqual(code, 0, printed.getvalue())
        self.assertIn('closing the queue: deadline', printed.getvalue())
        self.assertIn('destroy verified', (self.repo / 'results' / 'queue' / 'lab' / 'spend.md').read_text())

    def test_dry_run_and_refusals(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        with self.patched(fake) as printed:
            self.assertEqual(self.start(fake, '--dry-run'), 0)
            self.assertEqual(self.start(fake, '--dry-run', '--interruptible'), 0)
            self.assertEqual([c for c in fake.calls if c[0] != 'GET'], [])
            self.assertIn('"kind": "interruptible"', printed.getvalue())
            fake.credit = 1.0
            self.assertEqual(self.start(fake), 2)
            self.assertEqual(fake.created, [])
            queue_pod.write_pod('lab', dict(controller_pid=os.getpid()))
            fake.credit = 50.0
            self.assertEqual(self.start(fake), 2)
            self.assertIn('controller is gone', printed.getvalue())

    def test_stop_without_a_controller_destroys_here(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        with self.patched(fake) as printed:
            reply = fake.api('PUT', '/asks/101/', body=dict(label='msokc-queue-lab-x', disk=200, env={
                'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 600), 'MSOKC_MINUTES': '10'}))
            instance_id = str(reply['new_contract'])
            queue_pod.write_pod('lab', dict(name='lab', label='msokc-queue-lab-x', instance_id=instance_id,
                                            url='http://127.0.0.1:%d' % fake.port, secret=SECRET,
                                            deadline_epoch=time.time() + 600, controller_pid=999999999, count=1,
                                            gpu='H200', rate_per_hour=4.4, created_epoch=time.time() - 60,
                                            where='Testland, TT', kind='on-demand'))
            code = queue_pod.main(['stop', '--name', 'lab'])
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(fake.destroyed[:1], [instance_id])
        self.assertFalse(queue_pod.pod_file('lab').exists())
        self.assertIn('stopped by the operator; destroy verified',
                      (self.repo / 'results' / 'queue' / 'lab' / 'spend.md').read_text())


class EnvBudgetTests(unittest.TestCase):
    def test_queue_env_fits_vast(self):
        env = queue_pod.queue_env(SECRET, time.time() + 600, 180, 300, 8)
        self.assertLessEqual(vast_pod.env_size(env), vast_pod.ENV_BUDGET)
        self.assertLess(len(queue_pod.QSTART), 4048)


if __name__ == '__main__':
    unittest.main()
