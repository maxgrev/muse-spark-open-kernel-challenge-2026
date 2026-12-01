"""Tests for the job records and for finishing a job after the launcher died: job_record.py, `attach` in vast_pod.py and
batch_pod.py, `fetch` in pod_queue.py, `stop` and `adopt` in queue_pod.py. No network: the fakes of the other test
files stand in for the providers. A dead launcher is simulated by raising Killed (a BaseException) where the real
process would stop: nothing after that point runs, as after a restart of the machine.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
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
import job_record  # noqa: E402
import lab_create  # noqa: E402
import pod_queue  # noqa: E402
import queue_pod  # noqa: E402
import runpod_control  # noqa: E402
import vast_pod  # noqa: E402
from test_batch_pod import FAKE_KEY as RUNPOD_KEY, FakeRunPod, make_repo  # noqa: E402
from test_queue import LocalPod, QueueFake, SECRET as QUEUE_SECRET  # noqa: E402
from test_vast_pod import FAKE_KEY as VAST_KEY, FakeVast  # noqa: E402


class Killed(BaseException):
    """The launcher's process is gone."""


def die(*a, **k):
    raise Killed()


def make_record(provider='vast', ident='4242', **kw):
    rec = dict(provider=provider, id=ident, label='msokc-vast-x', secret='5a' * 32, out='/tmp/out',
               deadline_epoch=time.time() + 600, gpu='h200', count=1, created_epoch=time.time() - 60,
               rate_per_hour=4.0, once=0.0, uploads_sent=True, allow_no_nvlink=False, kind='on-demand',
               where='Testland, TT', purpose='test')
    rec.update(kw)
    return rec


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.out = Path(self.tmp.name, 'results')
        self.jobs = Path(self.tmp.name, 'jobs')
        env = mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)})
        env.start()
        self.addCleanup(env.stop)
        self.outputs = []

    def assert_clean(self, *secrets):
        """No secret in anything printed, in the results folder, or in the guard's log."""
        for value in secrets:
            for text in self.outputs:
                self.assertNotIn(value, text)
            for path in Path(self.tmp.name).rglob('*'):
                if path.is_file() and self.jobs not in path.parents:
                    self.assertNotIn(value.encode(), path.read_bytes(), path)


class RecordTests(Base):
    def test_modes_and_round_trip(self):
        path = job_record.write(make_record())
        self.assertEqual(path, self.jobs / 'vast-4242.json')
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.jobs.stat().st_mode), 0o700)
        self.assertEqual(job_record.read('vast', '4242')['secret'], '5a' * 32)
        os.umask(0o000)  # a loose umask cannot widen the file
        try:
            job_record.update('vast', '4242', uploads_sent=True)
        finally:
            os.umask(0o022)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertTrue(job_record.read('vast', '4242')['uploads_sent'])
        self.assertEqual(job_record.ids('vast'), ['4242'])
        self.assertEqual(job_record.ids('runpod'), [])
        self.assertEqual(job_record.known_secrets(), ['5a' * 32])
        job_record.remove('vast', '4242')
        self.assertEqual(job_record.ids('vast'), [])
        job_record.remove('vast', '4242')  # twice is fine

    def test_loose_or_damaged_records_are_refused(self):
        path = job_record.write(make_record())
        os.chmod(path, 0o644)
        with self.assertRaisesRegex(job_record.NoRecord, 'open to you alone'):
            job_record.read('vast', '4242')
        os.chmod(path, 0o600)
        os.chmod(self.jobs, 0o755)
        with self.assertRaises(job_record.NoRecord):
            job_record.read('vast', '4242')
        os.chmod(self.jobs, 0o700)
        path.write_text('{"provider": "vast"')
        with self.assertRaisesRegex(job_record.NoRecord, 'damaged') as caught:
            job_record.read('vast', '4242')
        self.assertNotIn('5a' * 32, str(caught.exception))
        with self.assertRaises(job_record.NoRecord):
            job_record.write(make_record(secret='short'))
        for bad in ('../x', '', 'a b'):
            with self.assertRaises(job_record.NoRecord):
                job_record.path('vast', bad)
        with self.assertRaises(job_record.NoRecord):
            job_record.path('other', '1')

    def test_the_bundle_check_never_takes_a_record(self):
        job_record.write(make_record())
        for name, text in (('serving/x.json', json.dumps({'secret': '5a' * 32})), ('serving/note.txt', 'z' + '5a' * 32)):
            (self.repo / name).write_text(text)
            with self.assertRaisesRegex(batch_pod.Refused, 'secret of a live job'):
                batch_pod.check_secrets(self.repo, [name])
        for name in ('.msokc-jobs/vast-1.json', 'serving/.msokc-queue/lab/pod.json', 'x/.msokc-jobs'):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}')
            with self.assertRaisesRegex(batch_pod.Refused, 'credential file'):
                batch_pod.check_secrets(self.repo, [name])
        self.assertEqual(batch_pod.check_secrets(self.repo, ['serving/bench/a.py']), None)


class VastBase(Base):
    def fake(self, **kw):
        fake = FakeVast(str(Path(self.tmp.name, 'pod')), **kw)
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        self.f = fake
        return fake

    def call(self, *argv, die_at=None, fake=None):
        """vast_pod.main(argv) against the fake. die_at 'wait' or 'download' kills the process there."""
        fake = fake or self.f
        printed = io.StringIO()
        with contextlib.ExitStack() as stack:
            for target, name, value in (
                    (vast_pod, 'api', fake.api), (vast_pod, 'logs_text', fake.logs), (vast_pod, 'arm_guard', fake.arm),
                    (vast_pod, 'guard_pids', lambda i: []), (vast_pod, 'REPO', self.repo),
                    (vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z'))):
                stack.enter_context(mock.patch.object(target, name, value))
            stack.enter_context(mock.patch.multiple(vast_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1,
                                                    GONE_EVERY=0.05, GONE_LIMIT=1, RECHECK_SECONDS=0, LOST_LIMIT=1))
            stack.enter_context(mock.patch.dict(os.environ, {'VAST_API_KEY': VAST_KEY}))
            stack.enter_context(contextlib.redirect_stdout(printed))
            stack.enter_context(contextlib.redirect_stderr(printed))
            if die_at == 'wait':
                stack.enter_context(mock.patch.object(vast_pod, 'wait_for_job', die))
            if die_at == 'download':
                stack.enter_context(mock.patch.object(vast_pod.bp, 'download', die))
            if die_at:
                stack.enter_context(mock.patch.object(vast_pod, 'destroy_and_verify', die))
            try:
                code = vast_pod.main(list(argv))
            except Killed:
                code = 'killed'
        vast_pod.TUNNELS.clear()  # a new process knows no tunnel
        self.outputs.append(printed.getvalue())
        return code, printed.getvalue()

    def run_job(self, cmd, *extra, die_at=None):
        return self.call('run', '--gpu', 'h200', '--minutes', '10', '--out', str(self.out), '--cmd', cmd, *extra,
                         die_at=die_at)

    def summary(self):
        return json.loads((self.out / 'batch_vast' / 'summary.json').read_text())

    def secret(self):
        return self.f.created[0]['env']['MSOKC_SECRET']


class VastAttachTests(VastBase):
    def test_launcher_dies_after_create_and_attach_finishes_the_job(self):
        fake = self.fake()
        spend = Path(self.tmp.name, 'spend.md')
        spend.write_text('| UTC | Pod |\n')
        code, printed = self.run_job('mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/r.txt"',
                                     '--spend-file', str(spend), '--purpose', 'restart test',
                                     die_at='wait')
        self.assertEqual(code, 'killed')
        self.assertEqual(fake.destroyed, [])
        path = self.jobs / 'vast-1001.json'
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.jobs.stat().st_mode), 0o700)
        rec = json.loads(path.read_text())
        self.assertEqual((rec['secret'], rec['provider'], rec['id'], rec['out'], rec['gpu'], rec['count']),
                         (self.secret(), 'vast', '1001', str(self.out), 'h200', 1))
        self.assertEqual((rec['uploads_sent'], rec['purpose'], rec['spend_file'], rec['allow_no_nvlink']),
                         (True, 'restart test', str(spend), False))
        self.assertGreater(rec['deadline_epoch'], time.time())
        self.assertGreater(rec['rate_per_hour'], 4)
        self.assertFalse((self.out / 'batch_vast' / 'summary.json').exists())
        before = fake.arm.call_count

        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'sub' / 'r.txt').read_text(), 'hello')
        summary = self.summary()
        self.assertTrue(summary['destroy_verified'])
        self.assertTrue(all(f['verified'] for f in summary['files']))
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertEqual(fake.arm.call_count, before + 1)  # the guard was armed again
        self.assertTrue(fake.guard.terminated)
        self.assertFalse(path.exists())  # removed after the verified destroy
        lines = spend.read_text().splitlines()
        self.assertEqual(lines[1], summary['spend_line'])
        self.assertIn('| restart test | done (exit 0); destroy verified |', lines[1])
        self.assertEqual((self.out / 'batch_vast' / 'spend_line.md').read_text().strip(), lines[1])
        self.assert_clean(self.secret(), VAST_KEY)

    def test_the_job_had_ended_before_the_attach(self):
        fake = self.fake()
        code, _ = self.run_job('echo late > "$JOB_OUT/p.txt"; exit 3', die_at='download')
        self.assertEqual(code, 'killed')
        self.assertEqual(fake.runner.state, 'failed')
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 1, printed)  # the job's exit code 3 is a failed job, as `run` says
        self.assertEqual((self.out / 'p.txt').read_text(), 'late\n')
        self.assertEqual(self.summary()['exit_code'], 3)
        self.assertTrue(self.summary()['destroy_verified'])
        self.assertEqual(job_record.ids('vast'), [])
        self.assert_clean(self.secret())

    def test_uploads_not_all_sent_destroys_and_says_why(self):
        fake = self.fake()
        code, _ = self.run_job('true', '--upload', 'tools/gpu/t.py', die_at='wait')
        self.assertEqual(code, 'killed')
        rec = job_record.read('vast', '1001')
        self.assertFalse(rec['uploads_sent'])
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 1, printed)
        self.assertIn('died before it sent all its uploads', printed)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertIn('uploads', self.summary()['error'])
        self.assertEqual(job_record.ids('vast'), [])
        self.assertEqual(fake.instances, {})

    def test_uploads_landed_though_the_record_says_not(self):
        fake = self.fake()
        code, _ = self.run_job('cat tools/gpu/t.py > "$JOB_OUT/u.txt"', '--upload', 'tools/gpu/t.py',
                               die_at='download')
        self.assertEqual(code, 'killed')
        self.assertTrue(job_record.read('vast', '1001')['uploads_sent'])
        job_record.update('vast', '1001', uploads_sent=False)  # the launcher died between the PUT and the update
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 0, printed)
        self.assertIn('the uploads had all landed', printed)
        self.assertEqual((self.out / 'u.txt').read_text(), 't = 1\n')

    def test_the_instance_is_already_gone(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        fake.instances.clear()  # destroyed by hand
        fake.close()
        armed = fake.arm.call_count
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 1, printed)
        self.assertIn('already gone', printed)
        self.assertIn('no spend line', printed)
        self.assertEqual(job_record.ids('vast'), [])
        self.assertEqual(fake.arm.call_count, armed)  # nothing to guard
        self.assertEqual(fake.destroyed, [])

    def test_the_deadline_passed_but_the_results_are_there(self):
        fake = self.fake()
        self.run_job('echo kept > "$JOB_OUT/k.txt"', die_at='download')
        job_record.update('vast', '1001', deadline_epoch=time.time() - 30)
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 0, printed)
        self.assertIn('the deadline passed', printed)
        self.assertEqual((self.out / 'k.txt').read_text(), 'kept\n')
        self.assertGreater(fake.arm.call_args[0][1], time.time())  # the guard's deadline is in the future
        self.assertEqual(fake.destroyed[:1], ['1001'])

    def test_the_deadline_passed_and_the_runner_is_silent(self):
        fake = self.fake(tunnel_dead=True)
        self.run_job('true', die_at='wait')
        job_record.update('vast', '1001', deadline_epoch=time.time() - 30)
        with mock.patch.object(vast_pod, 'ATTACH_GRACE', 1):
            code, printed = self.call('attach', '1001')
        self.assertEqual(code, 1, printed)
        self.assertIn('deadline came before the runner answered', printed)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertEqual(job_record.ids('vast'), [])

    def test_unverified_destroy_keeps_record_and_guard(self):
        fake = self.fake(keep=True)
        self.run_job('true', die_at='wait')
        fake.guard.terminated = False
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 3, printed)
        self.assertIn('DESTROY NOT VERIFIED', printed)
        self.assertEqual(job_record.ids('vast'), ['1001'])
        self.assertFalse(fake.guard.terminated)

    def test_a_clean_run_leaves_no_record(self):
        self.fake()
        code, printed = self.run_job('true')
        self.assertEqual(code, 0, printed)
        self.assertEqual(job_record.ids('vast'), [])
        self.assertEqual(list(self.jobs.iterdir()), [])  # no .tmp left either

    def test_no_record_is_refused(self):
        self.fake()
        code, printed = self.call('attach', '555')
        self.assertEqual(code, 2)
        self.assertIn('results cannot be fetched', printed)
        self.assertEqual(self.call('attach')[0], 2)
        self.assertEqual(self.call('attach', '1', '--all')[0], 2)

    def test_a_queue_pods_record_is_not_for_attach(self):
        self.fake()
        job_record.write(make_record(ident='77', queue='lab'))
        code, printed = self.call('attach', '77')
        self.assertEqual(code, 2)
        self.assertIn('queue_pod.py adopt', printed)

    def test_another_label_is_left_alone(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        fake.instances['1001']['label'] = 'someone-elses'
        code, printed = self.call('attach', '1001')
        self.assertEqual(code, 2, printed)
        self.assertEqual(fake.destroyed, [])

    def test_attach_all_runs_each_record(self):
        fake = self.fake()
        self.run_job('echo all > "$JOB_OUT/a.txt"', die_at='wait')
        job_record.write(make_record(ident='999', out=str(Path(self.tmp.name, 'gone-out'))))  # an instance Vast lost
        real = job_record.attach_all
        with mock.patch.object(job_record, 'attach_all', lambda script, provider, say: real(
                script, provider, say, spawn=lambda i: self.call('attach', i)[0])):
            code, printed = self.call('attach', '--all')
        self.assertEqual(code, 1, printed)  # one finished, one gone
        self.assertIn('instance 1001: exit 0', printed)
        self.assertIn('instance 999: exit 1', printed)
        self.assertEqual((self.out / 'a.txt').read_text(), 'all\n')
        self.assertEqual(job_record.ids('vast'), [])
        with mock.patch.object(job_record, 'attach_all', lambda script, provider, say: real(
                script, provider, say, spawn=lambda i: self.call('attach', i)[0])):
            code, printed = self.call('attach', '--all')
        self.assertEqual(code, 0)
        self.assertIn('no job records', printed)

    def test_attach_all_starts_one_process_per_record(self):
        launched = []

        class Child:
            stdout = iter(['one line\n'])

            def wait(self):
                return 0
        with mock.patch.object(job_record.subprocess, 'Popen', lambda cmd, **k: launched.append(cmd) or Child()):
            job_record.write(make_record(ident='11'))
            job_record.write(make_record(ident='12'))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                codes = job_record.attach_all(Path('vast_pod.py'), 'vast', print)
        self.assertEqual(codes, {'11': 0, '12': 0})
        self.assertEqual(sorted(c[-1] for c in launched), ['11', '12'])
        self.assertTrue(all(c[-2] == 'attach' and '5a' * 32 not in ' '.join(c) for c in launched))  # no secret in argv
        self.assertIn('[11] one line', printed.getvalue())

    def test_list_marks_orphans_and_stale_records(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        fake.instances['2002'] = dict(id=2002, label='msokc-vast-lost', actual_status='running', num_gpus=8,
                                      gpu_name='H200', dph_total=32.0)
        job_record.write(make_record(ident='3003'))
        code, printed = self.call('list')
        self.assertEqual(code, 0)
        lines = {l.split()[0]: l for l in printed.splitlines() if l[:1].isdigit()}
        self.assertIn('[has a record]', lines['1001'])
        self.assertIn('[no record: results cannot be fetched]', lines['2002'])
        self.assertIn('NO RECORD for 2002', printed)
        self.assertIn('records with no instance: 3003', printed)
        self.assert_clean(self.secret())

    def test_destroy_removes_the_record(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        self.assertEqual(self.call('destroy', '1001')[0], 0)
        self.assertEqual(job_record.ids('vast'), [])

    def test_a_dry_run_and_a_refusal_write_no_record(self):
        self.fake()
        self.assertEqual(self.run_job('true', '--dry-run')[0], 0)
        self.assertFalse(self.jobs.exists())
        self.fake(credit=1.0)
        self.assertEqual(self.run_job('true')[0], 2)
        self.assertFalse(self.jobs.exists())

    def test_a_failed_record_write_destroys_the_instance(self):
        fake = self.fake()
        with mock.patch.object(job_record, 'write', side_effect=OSError('disk full')):
            code, printed = self.run_job('sleep 30')
        self.assertEqual(code, 1, printed)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertIn('disk full', printed)


class RunpodBase(Base):
    def call(self, fake, *argv, die_at=None):
        printed = io.StringIO()
        with contextlib.ExitStack() as stack:
            for target, name, value in (
                    (runpod_control, 'api', fake.api), (lab_create, 'stop_known', fake.stop_known),
                    (batch_pod, 'proxy_base', lambda pod_id: 'http://127.0.0.1:%d' % fake.port),
                    (batch_pod, 'arm_guard', fake.arm), (batch_pod, 'guard_pids', lambda pod_id: []),
                    (batch_pod, 'REPO', self.repo)):
                stack.enter_context(mock.patch.object(target, name, value))
            stack.enter_context(mock.patch.multiple(batch_pod, POLL_SECONDS=0.05, API_EVERY=0.2, GONE_EVERY=0.05,
                                                    GONE_LIMIT=2, RECHECK_SECONDS=0))
            stack.enter_context(mock.patch.dict(os.environ, {'RUNPOD_API_KEY': RUNPOD_KEY}))
            stack.enter_context(contextlib.redirect_stdout(printed))
            stack.enter_context(contextlib.redirect_stderr(printed))
            if die_at == 'wait':
                stack.enter_context(mock.patch.object(batch_pod, 'wait_for_job', die))
            if die_at == 'download':
                stack.enter_context(mock.patch.object(batch_pod, 'download', die))
            if die_at:
                stack.enter_context(mock.patch.object(batch_pod, 'stop_and_verify', die))
            try:
                code = batch_pod.main(list(argv))
            except Killed:
                code = 'killed'
        self.outputs.append(printed.getvalue())
        return code, printed.getvalue()

    def fake(self, **kw):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), **kw)
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        self.f = fake
        return fake

    def run_job(self, cmd, *extra, die_at=None):
        return self.call(self.f, 'run', '--gpu', 'h200', '--minutes', '10', '--path', 'serving/bench', '--out',
                         str(self.out), '--cmd', cmd, *extra, die_at=die_at)

    def secret(self):
        return {e['key']: e['value'] for e in self.f.created[0]['env']}['MSOKC_SECRET']


class RunpodAttachTests(RunpodBase):
    def test_launcher_dies_after_create_and_attach_finishes_the_job(self):
        fake = self.fake()
        spend = Path(self.tmp.name, 'spend.md')
        code, _ = self.run_job('printf hello > "$JOB_OUT/r.txt"', '--spend-file', str(spend), '--purpose', 'restart',
                               die_at='wait')
        self.assertEqual(code, 'killed')
        path = self.jobs / 'runpod-testpod1.json'
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.jobs.stat().st_mode), 0o700)
        rec = json.loads(path.read_text())
        self.assertEqual((rec['secret'], rec['out'], rec['gpu'], rec['kind'], rec['uploads_sent']),
                         (self.secret(), str(self.out), 'h200', 'community', True))
        self.assertEqual(fake.stops, [])
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'r.txt').read_text(), 'hello')
        summary = json.loads((self.out / 'batch_pod' / 'summary.json').read_text())
        self.assertTrue(summary['stop_verified'])
        self.assertEqual(fake.stops, ['testpod1'])
        self.assertEqual(fake.arm.call_count, 2)
        self.assertFalse(path.exists())
        self.assertRegex(spend.read_text(), r'^\| \d\d:\d\d-\d\d:\d\d \| runpod testpod1 \| 1× H200 community, '
                                            r'\$3\.61/h \(RunPod\) \| [\d.]+ \| about \$[\d.]+ \| restart \| '
                                            r'done \(exit 0\); stop verified \|\n$')
        self.assert_clean(self.secret(), RUNPOD_KEY)

    def test_the_job_had_ended_before_the_attach(self):
        fake = self.fake()
        self.run_job('echo late > "$JOB_OUT/p.txt"', die_at='download')
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'p.txt').read_text(), 'late\n')
        self.assertEqual(job_record.ids('runpod'), [])

    def test_uploads_not_all_sent_stops_the_pod_and_says_why(self):
        fake = self.fake()
        self.run_job('true', '--upload', 'tools/gpu/t.py', die_at='wait')
        self.assertFalse(job_record.read('runpod', 'testpod1')['uploads_sent'])
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 1, printed)
        self.assertIn('died before it sent all its uploads', printed)
        self.assertEqual(fake.stops, ['testpod1'])
        self.assertEqual(job_record.ids('runpod'), [])

    def test_the_pod_is_already_stopped_or_gone(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        fake.pods['testpod1']['desiredStatus'] = 'EXITED'
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 1, printed)
        self.assertIn('already EXITED', printed)
        self.assertEqual(job_record.ids('runpod'), [])
        self.assertEqual(fake.arm.call_count, 1)
        self.assertEqual(fake.stops, [])
        job_record.write(make_record('runpod', 'nopod'))
        code, printed = self.call(fake, 'attach', 'nopod')
        self.assertEqual((code, 'already gone' in printed), (1, True))

    def test_the_deadline_passed(self):
        fake = self.fake()
        self.run_job('echo kept > "$JOB_OUT/k.txt"', die_at='download')
        job_record.update('runpod', 'testpod1', deadline_epoch=time.time() - 30)
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 0, printed)
        self.assertIn('the deadline passed', printed)
        self.assertEqual((self.out / 'k.txt').read_text(), 'kept\n')

    def test_unverified_stop_keeps_record_and_exits_3(self):
        fake = self.fake(stop_error=True)
        self.run_job('true', die_at='wait')
        fake.guard.terminated = False
        code, printed = self.call(fake, 'attach', 'testpod1')
        self.assertEqual(code, 3, printed)
        self.assertEqual(job_record.ids('runpod'), ['testpod1'])
        self.assertFalse(fake.guard.terminated)

    def test_no_record_is_refused_and_a_stop_removes_one(self):
        fake = self.fake()
        self.assertEqual(self.call(fake, 'attach', 'nothing')[0], 2)
        self.run_job('sleep 30', die_at='wait')
        self.assertEqual(self.call(fake, 'stop', 'testpod1')[0], 0)
        self.assertEqual(job_record.ids('runpod'), [])

    def test_attach_all(self):
        fake = self.fake()
        self.run_job('true', die_at='wait')
        real = job_record.attach_all
        with mock.patch.object(job_record, 'attach_all', lambda script, provider, say: real(
                script, provider, say, spawn=lambda i: self.call(fake, 'attach', i)[0])):
            code, printed = self.call(fake, 'attach', '--all')
        self.assertEqual(code, 0, printed)
        self.assertIn('pod testpod1: exit 0', printed)

    def test_list_marks_orphans(self):
        fake = self.fake()
        self.run_job('sleep 30', die_at='wait')
        fake.pods['lost1'] = dict(id='lost1', name='msokc-batch-lost', desiredStatus='RUNNING', costPerHr=3.6,
                                  gpuCount=1, runtime={'uptimeInSeconds': 9}, machine={'gpuDisplayName': 'H200'})
        job_record.write(make_record('runpod', 'stale1'))
        code, printed = self.call(fake, 'list')
        lines = {l.split()[0]: l for l in printed.splitlines() if l.startswith(('testpod', 'lost'))}
        self.assertIn('[has a record]', lines['testpod1'])
        self.assertIn('[no record: results cannot be fetched]', lines['lost1'])
        self.assertIn('NO RECORD for lost1', printed)
        self.assertIn('records with no pod: stale1', printed)


class QueueRecoveryTests(Base):
    """pod_queue.py fetch and list, and queue_pod.py stop and adopt, after the process that began them died."""

    def setUp(self):
        super().setUp()
        self.home = Path(self.tmp.name, 'home')
        queue_pod.STOPPING.clear()
        queue_pod.OPEN.clear()
        patches = [mock.patch.object(pod_queue, 'REPO', self.repo), mock.patch.object(pod_queue, 'POLL_SECONDS', 0.05),
                   mock.patch.object(pod_queue, 'LOST_LIMIT', 2), mock.patch.object(pod_queue, 'MIN_MINUTES', 0.01),
                   mock.patch.object(pod_queue.bp, 'SECRETS', list(pod_queue.bp.SECRETS)),
                   mock.patch.dict(os.environ, {'MSOKC_QUEUE_HOME': str(self.home)})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(queue_pod.STOPPING.clear)
        self.addCleanup(queue_pod.OPEN.clear)

    def pq(self, *argv):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = pod_queue.main(list(argv))
        self.outputs.append(printed.getvalue())
        return code, printed.getvalue()

    def submit_and_die(self, out, cmd, *extra, at='collect'):
        """A submit whose process dies once the job ended and before it downloaded."""
        printed = io.StringIO()
        with mock.patch.object(pod_queue, at, die), contextlib.redirect_stdout(printed), \
                contextlib.redirect_stderr(printed):
            with self.assertRaises(Killed):
                pod_queue.main(['submit', '--pod', 'lab', '--out', str(out), '--cmd', cmd, '--minutes', '1', *extra])
        self.outputs.append(printed.getvalue())

    def test_fetch_after_a_dead_submit(self):
        pod = LocalPod(self.tmp.name)
        self.addCleanup(pod.close)
        out = Path(self.tmp.name, 'lost')
        self.submit_and_die(out, 'mkdir -p "$JOB_OUT/d" && echo kept > "$JOB_OUT/d/f.txt"; echo hi')
        self.assertFalse(out.exists())
        code, printed = self.pq('list', '--pod', 'lab')
        self.assertIn('NOT FETCHED', printed)
        self.assertIn('--job ID --out DIR', printed)
        back = Path(self.tmp.name, 'back')
        code, printed = self.pq('fetch', '--pod', 'lab', '--job', 'j0001', '--out', str(back))
        self.assertEqual(code, 0, printed)
        self.assertEqual((back / 'd' / 'f.txt').read_text(), 'kept\n')
        self.assertIn('hi', (back / 'job.log').read_text())
        record = json.loads((back / pod_queue.RECORD).read_text())
        self.assertTrue(all(f['verified'] for f in record['files']))
        self.assertEqual(record['job']['id'], 'j0001')
        code, printed = self.pq('list', '--pod', 'lab')
        self.assertIn('fetched', printed)
        self.assertNotIn('NOT FETCHED', printed)
        self.assertNotIn(QUEUE_SECRET, ''.join(self.outputs))

    def test_fetch_checks_the_same_things_as_submit(self):
        pod = LocalPod(self.tmp.name)
        self.addCleanup(pod.close)
        out = Path(self.tmp.name, 'o')
        self.submit_and_die(out, 'echo x > "$JOB_OUT/x.txt"')
        full = Path(self.tmp.name, 'full')
        full.mkdir()
        (full / 'old').write_text('x')
        self.assertEqual(self.pq('fetch', '--pod', 'lab', '--job', 'j0001', '--out', str(full))[0], 2)  # not empty
        self.assertEqual(self.pq('fetch', '--pod', 'lab', '--job', 'j0009', '--out', str(out))[0], 2)  # no such job
        self.assertEqual(self.pq('fetch', '--pod', 'lab', '--job', '../x', '--out', str(out))[0], 2)
        self.assertEqual(self.pq('fetch', '--pod', 'nolab', '--job', 'j0001', '--out', str(out))[0], 2)
        # a file that does not match its SHA-256 is kept as it came and the exit code says so
        with mock.patch.object(pod_queue, 'fetch', lambda *a, **k: False):
            code, printed = self.pq('fetch', '--pod', 'lab', '--job', 'j0001', '--out', str(out))
        self.assertEqual(code, 1, printed)
        self.assertIn('did not match its SHA-256', printed)

    def test_fetch_refuses_a_job_that_has_not_ended(self):
        pod = LocalPod(self.tmp.name)
        self.addCleanup(pod.close)
        results = []
        thread = threading.Thread(target=lambda: results.append(self.pq(
            'submit', '--pod', 'lab', '--out', str(Path(self.tmp.name, 's')), '--cmd', 'sleep 3', '--minutes', '1')))
        thread.start()
        for _ in range(200):
            if any(j.state == 'running' for j in list(pod.runner.jobs.values())):
                break
            time.sleep(0.05)
        code, printed = self.pq('fetch', '--pod', 'lab', '--job', 'j0001', '--out', str(Path(self.tmp.name, 'f')))
        self.assertEqual(code, 2, printed)
        self.assertIn('has not ended', printed)
        thread.join(30)
        self.assertEqual(results[0][0], 0)

    def test_a_submit_that_finished_marks_its_job_fetched(self):
        pod = LocalPod(self.tmp.name)
        self.addCleanup(pod.close)
        self.assertEqual(self.pq('submit', '--pod', 'lab', '--out', str(Path(self.tmp.name, 's')), '--cmd', 'true',
                                 '--minutes', '1')[0], 0)
        self.assertTrue(pod.runner.jobs['j0001'].fetched())
        self.assertNotIn('NOT FETCHED', self.pq('list', '--pod', 'lab')[1])

    def test_stop_with_a_dead_controller_uses_the_record_and_the_instance_id(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        with self.queue_patches(fake) as printed:
            fake.api('PUT', '/asks/101/', body=dict(label='msokc-queue-lab-x', disk=200, env={
                'MSOKC_SECRET': QUEUE_SECRET, 'MSOKC_DEADLINE': str(time.time() + 600), 'MSOKC_MINUTES': '10'}))
            # the controller died before it wrote pod.json: only the job record knows the pod
            rec = make_record(ident='1001', label='msokc-queue-lab-x', secret=QUEUE_SECRET, queue='lab',
                              once=2.0, rate_per_hour=1.0, created_epoch=time.time() - 120, kind='on-demand',
                              where='Testland, TT', margin_s=60, spend_file=str(Path(self.tmp.name, 'sp.md')))
            job_record.write(rec)
            self.assertFalse(queue_pod.pod_file('lab').exists())
            code = queue_pod.main(['stop', '--name', 'lab'])
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertEqual(job_record.ids('vast'), [])
        self.assertIn('no controller runs', printed.getvalue())
        spend = (self.repo / 'results' / 'queue' / 'lab' / 'spend.md').read_text()
        self.assertIn('stopped by the operator; destroy verified', spend)
        self.assertRegex(spend, r'about \$2\.0\d')  # the one-off cost from the record
        self.assertEqual(Path(self.tmp.name, 'sp.md').read_text(), spend)  # the recorded spend file too
        self.assertNotIn(QUEUE_SECRET, printed.getvalue())
        with self.queue_patches(fake):
            self.assertEqual(queue_pod.main(['stop', '--name', 'lab']), 2)  # nothing left

    @contextlib.contextmanager
    def queue_patches(self, fake):
        printed = io.StringIO()
        with mock.patch.object(vast_pod, 'api', fake.api), mock.patch.object(vast_pod, 'logs_text', fake.logs), \
                mock.patch.object(vast_pod, 'arm_guard', fake.arm), \
                mock.patch.object(vast_pod, 'guard_pids', lambda i: []), \
                mock.patch.object(vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z')), \
                mock.patch.multiple(vast_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1, GONE_EVERY=0.05,
                                    GONE_LIMIT=1, RECHECK_SECONDS=0, LOST_LIMIT=1), \
                mock.patch.multiple(queue_pod, REPO=self.repo, WATCH_SECONDS=0.05, END_EARLY=0), \
                mock.patch.dict(os.environ, {'VAST_API_KEY': VAST_KEY}), \
                contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                yield printed
            finally:
                vast_pod.TUNNELS.clear()

    def dead_controller(self, fake, with_record=True):
        """An instance whose controller died after it opened the queue: pod.json (and a record) on disk."""
        deadline = time.time() + 600
        fake.api('PUT', '/asks/101/', body=dict(label='msokc-queue-lab-x', disk=200, env={
            'MSOKC_SECRET': QUEUE_SECRET, 'MSOKC_DEADLINE': str(deadline), 'MSOKC_MINUTES': '10'}))
        queue_pod.write_pod('lab', dict(name='lab', label='msokc-queue-lab-x', instance_id='1001',
                                        url='http://127.0.0.1:%d' % fake.port, secret=QUEUE_SECRET,
                                        deadline_epoch=deadline, job_deadline_epoch=deadline - 60,
                                        controller_pid=999999999, count=1, gpu='H200', rate_per_hour=4.4,
                                        created_epoch=time.time() - 60, where='Testland, TT', kind='on-demand'))
        if with_record:
            job_record.write(make_record(ident='1001', label='msokc-queue-lab-x', secret=QUEUE_SECRET, queue='lab',
                                         deadline_epoch=deadline, margin_s=60, rate_per_hour=4.4, where='Testland, TT',
                                         kind='on-demand', purpose='queue pod lab'))

    def test_adopt_takes_over_a_pod_whose_controller_died(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        results = []

        def agent():
            for _ in range(400):
                if queue_pod.OPEN:  # adopt has opened the queue again
                    break
                time.sleep(0.02)
            results.append(pod_queue.main(['submit', '--pod', 'lab', '--out', str(Path(self.tmp.name, 'oa')),
                                           '--cmd', 'echo adopted > "$JOB_OUT/a"', '--minutes', '1',
                                           '--who', 'lane-a']))
            queue_pod.STOPPING.append(1)
        with self.queue_patches(fake) as printed, mock.patch.object(pod_queue, 'LOST_LIMIT', 5):
            self.dead_controller(fake)
            thread = threading.Thread(target=agent, daemon=True)
            thread.start()
            code = queue_pod.main(['adopt', '--name', 'lab'])
            thread.join(10)
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(results, [0])
        self.assertEqual(Path(self.tmp.name, 'oa', 'a').read_text(), 'adopted\n')
        self.assertEqual(fake.arm.call_count, 1)  # the guard is armed again
        self.assertTrue(fake.guard.terminated)
        self.assertEqual(fake.destroyed[:1], ['1001'])
        self.assertFalse(queue_pod.pod_file('lab').exists())
        self.assertEqual(job_record.ids('vast'), [])
        root = self.repo / 'results' / 'queue' / 'lab'
        self.assertIn('| j0001 | lane-a | done | 0 |', (root / 'queue.log').read_text())
        self.assertRegex((root / 'spend.md').read_text(), r'1 jobs; stopped by the operator; destroy verified \|\n$')
        self.assertNotIn(QUEUE_SECRET, printed.getvalue())

    def test_adopt_does_not_log_a_job_twice(self):
        root = self.repo / 'results' / 'queue' / 'lab'
        root.mkdir(parents=True)
        (root / 'queue.log').write_text(queue_pod.LOG_HEADER + '| 00:01:00 | msokc-queue-lab-x | j0001 | w | done | 0 | 1 | o | c |\n')
        with mock.patch.object(queue_pod, 'REPO', self.repo):
            self.assertEqual(queue_pod.Log('lab', 'msokc-queue-lab-x').done, {'j0001'})
            self.assertEqual(queue_pod.Log('lab', 'other-label').done, set())

    def test_adopt_from_pod_json_alone(self):
        """A pod started before job records existed: adopt builds the record from pod.json."""
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        with self.queue_patches(fake) as printed:
            self.dead_controller(fake, with_record=False)
            threading.Timer(1.0, queue_pod.STOPPING.append, args=(1,)).start()
            code = queue_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 0, printed.getvalue())
        self.assertEqual(fake.destroyed[:1], ['1001'])

    def test_adopt_refuses_a_live_controller_and_a_missing_pod(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        with self.queue_patches(fake) as printed:
            self.assertEqual(queue_pod.main(['adopt', '--name', 'lab']), 2)
            self.dead_controller(fake)
            with mock.patch.object(queue_pod, 'controller_alive', lambda pod: True):
                self.assertEqual(queue_pod.main(['adopt', '--name', 'lab']), 2)
            self.assertIn('has a controller', printed.getvalue())
            self.assertEqual(fake.destroyed, [])

    def test_adopt_a_pod_that_is_gone(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        with self.queue_patches(fake) as printed:
            self.dead_controller(fake)
            fake.instances.clear()
            fake.close()
            code = queue_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 1, printed.getvalue())
        self.assertIn('already gone', printed.getvalue())
        self.assertFalse(queue_pod.pod_file('lab').exists())
        self.assertEqual(job_record.ids('vast'), [])
        self.assertEqual(fake.arm.call_count, 0)

    def test_start_writes_a_record_while_the_queue_runs_and_removes_it_after(self):
        fake = QueueFake(str(Path(self.tmp.name, 'pod')))
        self.addCleanup(fake.close)
        fake.arm = mock.Mock(return_value=fake.guard)
        seen = []

        def agent():
            for _ in range(400):
                if queue_pod.pod_file('lab').exists():
                    break
                time.sleep(0.02)
            path = self.jobs / 'vast-1001.json'
            seen.append((stat.S_IMODE(path.stat().st_mode), stat.S_IMODE(self.jobs.stat().st_mode),
                         json.loads(path.read_text())))
            queue_pod.STOPPING.append(1)
        with self.queue_patches(fake) as printed:
            thread = threading.Thread(target=agent, daemon=True)
            thread.start()
            code = queue_pod.main(['start', '--name', 'lab', '--gpu', 'h200', '--minutes', '10'])
            thread.join(10)
        self.assertEqual(code, 0, printed.getvalue())
        mode, folder, rec = seen[0]
        self.assertEqual((mode, folder, rec['queue'], rec['id'], rec['uploads_sent']), (0o600, 0o700, 'lab', '1001', True))
        self.assertEqual(rec['secret'], fake.created[0]['env']['MSOKC_SECRET'])
        self.assertEqual(job_record.ids('vast'), [])
        self.assertNotIn(rec['secret'], printed.getvalue())


if __name__ == '__main__':
    unittest.main()
