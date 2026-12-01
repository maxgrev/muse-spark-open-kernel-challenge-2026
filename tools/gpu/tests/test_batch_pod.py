"""Tests for batch_pod.py and batch_runner.py. No network: RunPod is a fake, the proxy is a local port.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import atexit
import base64
import contextlib
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.parse

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))

_JOBS_HOME = tempfile.TemporaryDirectory()  # job records of every test land here, never in ~/.msokc-jobs
os.environ['MSOKC_JOBS_HOME'] = os.path.join(_JOBS_HOME.name, 'jobs')
atexit.register(_JOBS_HOME.cleanup)

import batch_pod  # noqa: E402
import batch_runner  # noqa: E402
import lab_create  # noqa: E402
import runpod_control  # noqa: E402
import runpod_lab_deadline  # noqa: E402

FAKE_KEY = 'rpa_' + 'T' * 40
SECRET = 'ab' * 32
H200 = [{'name': 'NVIDIA H200', 'memory_mib': 143771.0, 'power_limit_w': 700.0}]
ALL_NV = ('\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tNV18\t0-47\nGPU1\tNV18\t X \t0-47\n\nLegend: ...\n')
PAIR_SYS = ('\tGPU0\tGPU1\nGPU0\t X \tSYS\nGPU1\tSYS\t X \n')


def git(root, *args):
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@example.com', *args],
                   check=True, capture_output=True)


def make_repo(root):
    """A small repo: tracked, untracked, ignored, tests, docs and a kernel-track leftover."""
    files = {
        '.gitignore': '__pycache__/\n*.log\n',
        'serving/bench/a.py': 'print("bench")\n',
        'serving/bench/README.md': '# docs\n',
        'serving/bench/tests/test_a.py': 'pass\n',
        'serving/patches/p.diff': '--- a\n+++ b\n',
        'serving/work/glue.py': 'x = 1\n',
        'serving/machine/setup.sh': '#!/bin/bash\necho setup\n',
        'serving/x/__pycache__/y.pyc': 'junk',
        'serving/run.log': 'ignored\n',
        'tools/gpu/t.py': 't = 1\n',
    }
    for name, text in files.items():
        path = Path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    os.chmod(Path(root, 'serving/machine/setup.sh'), 0o755)
    git(root, 'init', '-q')
    git(root, 'add', '-A')
    git(root, 'commit', '-qm', 'init')
    Path(root, 'serving/bench/new.py').write_text('new = 1\n')  # untracked, not ignored
    return Path(root)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def bundle_env(repo, paths, command, deadline=None, minutes=10, margin=60, secret=SECRET):
    files = batch_pod.repo_files(repo, paths)
    data, digest = batch_pod.build_bundle(repo, files)
    env = dict(batch_pod.pod_env(data, digest, command, secret, deadline or time.time() + minutes * 60, minutes,
                                 margin))
    return env, data, digest


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_selection(self):
        files = batch_pod.repo_files(self.repo, batch_pod.DEFAULT_PATHS)
        self.assertEqual(files, ['serving/bench/a.py', 'serving/bench/new.py', 'serving/machine/setup.sh',
                                 'serving/patches/p.diff', 'tools/gpu/t.py'])

    def test_named_paths_keep_what_they_name(self):
        files = batch_pod.repo_files(self.repo, ['serving/bench/tests', 'serving/bench/README.md', 'serving/work'])
        self.assertEqual(files, ['serving/bench/README.md', 'serving/bench/tests/test_a.py', 'serving/work/glue.py'])

    def test_bad_paths_refused(self):
        for bad in ('../x', '/etc', 'serving/../tools', 'nothing/here'):
            with self.assertRaises(batch_pod.Refused, msg=bad):
                batch_pod.repo_files(self.repo, [bad])

    def test_symlink_refused(self):
        os.symlink('/etc/passwd', self.repo / 'serving/bench/link')
        with self.assertRaises(batch_pod.Refused):
            batch_pod.repo_files(self.repo, ['serving/bench'])

    def test_secret_files_refused(self):
        with mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}):
            for name, text in (('serving/bench/runpod.env', 'x'), ('serving/bench/id_ed25519', 'x'),
                               ('serving/bench/k.py', 'KEY = "rpa_%s"' % ('Q' * 30)),
                               ('serving/bench/h.py', 'T = "hf_%s"' % ('a1' * 17)),
                               ('serving/bench/live.py', 'oops = "%s"' % FAKE_KEY)):
                path = self.repo / name
                path.write_text(text)
                files = batch_pod.repo_files(self.repo, ['serving/bench'])
                with self.assertRaises(batch_pod.Refused, msg=name) as caught:
                    batch_pod.check_secrets(self.repo, files)
                self.assertNotIn(FAKE_KEY, str(caught.exception))
                path.unlink()
            batch_pod.check_secrets(self.repo, batch_pod.repo_files(self.repo, ['serving/bench']))

    def test_bundle_repeats_and_extracts(self):
        files = batch_pod.repo_files(self.repo, batch_pod.DEFAULT_PATHS)
        data, digest = batch_pod.build_bundle(self.repo, files)
        self.assertEqual(batch_pod.build_bundle(self.repo, files), (data, digest))
        self.assertEqual(digest, hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as dest:
            self.assertEqual(batch_runner.extract(data, dest), len(files))
            for name in files:
                self.assertEqual(Path(dest, name).read_bytes(), (self.repo / name).read_bytes())
            self.assertTrue(os.access(Path(dest, 'serving/machine/setup.sh'), os.X_OK))

    def test_chunks(self):
        self.assertEqual(batch_pod.chunks('abcdefg', 3), ['abc', 'def', 'g'])
        self.assertEqual(batch_pod.chunks('', 3), [''])
        text = base64.b64encode(os.urandom(1000)).decode()
        self.assertEqual(''.join(batch_pod.chunks(text, 97)), text)

    def test_pod_env_layout(self):
        with mock.patch.object(batch_pod, 'CHUNK', 50):
            env = batch_pod.pod_env(b'z' * 120, 'd' * 64, 'echo hi', SECRET, 1e9, 10, 60,
                                    [('HF_TOKEN', 'RUNPOD_SECRET_hf_token')])
        keys = [k for k, _ in env]
        self.assertEqual(keys[:9], ['MSOKC_RUNNER', 'MSOKC_SECRET', 'MSOKC_PORT', 'MSOKC_DEADLINE', 'MSOKC_MINUTES',
                                    'MSOKC_MARGIN', 'MSOKC_CMD', 'MSOKC_SHA256', 'MSOKC_PARTS'])
        values = dict(env)
        self.assertEqual(values['MSOKC_PARTS'], '4')
        self.assertEqual(base64.b64decode(''.join(values['MSOKC_B%d' % i] for i in range(4))), b'z' * 120)
        self.assertEqual(values['HF_TOKEN'], '{{ RUNPOD_SECRET_hf_token }}')
        self.assertEqual(values['MSOKC_DEADLINE'], '1000000000')
        with mock.patch.object(batch_pod, 'CHUNK', 2), self.assertRaises(batch_pod.Refused):
            batch_pod.pod_env(b'z' * 120, 'd' * 64, 'echo', SECRET, 1e9, 10, 60)

    def test_request_size_is_what_the_api_sends(self):
        spec = batch_pod.pod_input('n', 'h200', 1, 'community', 100, 0, 'digest', [('A', 'b' * 1000)])
        sent = json.dumps(dict(query=batch_pod.CREATE, variables={'input': spec})).encode()
        self.assertEqual(batch_pod.request_size(spec), len(sent))
        self.assertEqual(spec['ports'], '8765/http')
        self.assertEqual(spec['volumeInGb'], 0)
        self.assertNotIn('minMemoryInGb', spec)
        self.assertEqual(batch_pod.pod_input('n', 'h200', 8, 'secure', 800, 1300, 'tag', [])['minMemoryInGb'], 1300)

    def test_runner_travels_whole(self):
        import gzip
        self.assertEqual(gzip.decompress(base64.b64decode(batch_pod.runner_payload())), batch_pod.RUNNER.read_bytes())

    def test_start_command_only_decodes_and_starts(self):
        words = shlex.split(batch_pod.BOOT)  # RunPod splits the start command into words like a shell
        self.assertEqual(words[:2], ['bash', '-c'])
        self.assertEqual(len(words), 3)
        with tempfile.TemporaryDirectory() as tmp:
            script = words[2].replace('/workspace/job', tmp)
            script = script.replace('exec python3 %s/runner.py' % tmp, 'exec true')
            env = dict(os.environ, MSOKC_RUNNER=batch_pod.runner_payload())
            subprocess.run(['bash', '-c', script], env=env, check=True)
            self.assertEqual(Path(tmp, 'runner.py').read_bytes(), batch_pod.RUNNER.read_bytes())

    def test_too_big_refused_before_any_api_call(self):
        big = self.repo / 'serving/big'
        big.mkdir()
        (big / 'noise.bin').write_bytes(random.Random(1).randbytes(120_000))

        def no_api(*args, **kwargs):
            raise AssertionError('no API call may happen')
        err = io.StringIO()
        with mock.patch.object(batch_pod, 'REPO', self.repo), mock.patch.object(runpod_control, 'api', no_api), \
                mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}), \
                contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = batch_pod.main(['run', '--gpu', 'h200', '--minutes', '30', '--cmd', 'true', '--path',
                                   'serving/big', '--out', str(Path(self.tmp.name, 'out'))])
        self.assertEqual(code, 2)
        self.assertIn('too big', err.getvalue())
        self.assertIn('serving/big', err.getvalue())


class RunnerServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        out = root / 'out'
        (out / 'sub').mkdir(parents=True)
        (out / 'a.txt').write_text('alpha\n')
        (out / 'sub' / 'b.bin').write_bytes(bytes(range(256)) * 4)
        (out / 'job.log').write_text('line one\nline two\n')
        (root / 'private.txt').write_text('PRIVATE-CONTENT')
        os.symlink(str(root / 'private.txt'), str(out / 'link'))
        os.symlink(str(root), str(out / 'dlink'))
        env = {'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 600), 'MSOKC_MINUTES': '10',
               'MSOKC_MARGIN': '60'}
        self.runner = batch_runner.Runner(env, root=str(root))
        self.runner.update(state='running')
        self.server = batch_runner.make_server(self.runner, 0, '127.0.0.1')
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def get(self, path, secret=SECRET, method='GET', headers=None, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        sent = dict(headers or {})
        if secret is not None:
            sent['X-Job-Secret'] = secret
        conn.request(method, path, body=body, headers=sent)  # the path goes out exactly as written
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, response.headers, data

    def test_secret_required_everywhere(self):
        for path in ('/status', '/files', '/files/a.txt', '/nothing'):
            for secret in (None, '', 'cd' * 32, SECRET[:-1], SECRET + 'a'):
                code, headers, body = self.get(path, secret=secret)
                self.assertEqual(code, 403, (path, secret))
                self.assertEqual(headers['X-Batch-Runner'], '1')
                self.assertNotIn(b'alpha', body)

    def test_status(self):
        code, headers, body = self.get('/status')
        self.assertEqual(code, 200)
        self.assertEqual(headers['X-Batch-Runner'], '1')
        status = json.loads(body)
        self.assertEqual(status['state'], 'running')
        self.assertTrue(status['runner'].startswith('batch_runner/'))
        self.assertIn('line two', status['log_tail'])
        self.assertLess(status['deadline_in_s'], 601)
        self.assertNotIn(SECRET, body.decode())

    def test_listing(self):
        code, _, body = self.get('/files')
        self.assertEqual(code, 200)
        listing = {f['path']: f for f in json.loads(body)['files']}
        self.assertEqual(sorted(listing), ['a.txt', 'job.log', 'sub/b.bin'])  # no symlinks
        self.assertEqual(listing['a.txt']['sha256'], hashlib.sha256(b'alpha\n').hexdigest())
        self.assertEqual(listing['sub/b.bin']['size'], 1024)

    def test_download_and_ranges(self):
        code, _, body = self.get('/files/sub/b.bin')
        self.assertEqual((code, body), (200, bytes(range(256)) * 4))
        code, headers, body = self.get('/files/sub/b.bin', headers={'Range': 'bytes=2-5'})
        self.assertEqual((code, body, headers['Content-Range']), (206, bytes([2, 3, 4, 5]), 'bytes 2-5/1024'))
        code, _, body = self.get('/files/sub/b.bin', headers={'Range': 'bytes=1020-'})
        self.assertEqual((code, body), (206, bytes([252, 253, 254, 255])))
        code, headers, _ = self.get('/files/sub/b.bin', headers={'Range': 'bytes=5000-6000'})
        self.assertEqual((code, headers['Content-Range']), (416, 'bytes */1024'))
        self.assertEqual(self.get('/files/a.txt', headers={'Range': 'bytes=x-y'})[0], 416)

    def test_traversal_refused(self):
        for path in ('/files/../private.txt', '/files/%2e%2e/private.txt', '/files/sub/../../private.txt',
                     '/files/..%2fprivate.txt', '/files//etc/passwd', '/files/%2Fetc%2Fpasswd', '/files/link',
                     '/files/dlink/private.txt', '/files/./a.txt', '/files/sub//b.bin', '/files/a.txt%00',
                     '/files/', '/files/sub', '/files/..\\private.txt', '/files/sub/../a.txt'):
            code, _, body = self.get(path)
            self.assertEqual(code, 404, path)
            self.assertNotIn(b'PRIVATE', body)
            self.assertNotIn(b'root:', body)

    def test_query_strings_do_not_change_the_route(self):
        self.assertEqual(self.get('/files/a.txt?x=../private.txt')[2], b'alpha\n')

    def test_no_uploads(self):
        for method in ('POST', 'PUT', 'DELETE', 'PATCH'):
            code, headers, _ = self.get('/files/new.txt', method=method, body=b'payload')
            self.assertGreaterEqual(code, 400, method)
            self.assertEqual(headers['X-Batch-Runner'], '1')
        self.assertFalse(Path(self.runner.out, 'new.txt').exists())
        self.runner.update(files_extracted=1)
        digest = hashlib.sha256(b'payload').hexdigest()
        code, _, body = self.get('/upload/new.txt', method='PUT', body=b'payload', headers={'X-Content-SHA256': digest})
        self.assertEqual((code, json.loads(body)['error']), (403, 'uploads are off for this job'))  # no MSOKC_UPLOADS
        self.assertEqual(self.get('/upload-done', method='PUT', body=b'')[0], 403)
        self.assertFalse(Path(self.runner.src, 'new.txt').exists())


class RunnerUploadTests(unittest.TestCase):
    """PUT /upload and /upload-done when the job asks for uploads (env MSOKC_UPLOADS)."""

    setUp = RunnerServerTests.setUp
    tearDown = RunnerServerTests.tearDown
    get = RunnerServerTests.get

    def arm(self, budget=1000, extracted=True):
        self.runner.upload_budget = budget
        src = Path(self.runner.src)
        src.mkdir(parents=True, exist_ok=True)
        (src / 'kept.txt').write_text('from the bundle\n')
        if extracted:
            self.runner.update(files_extracted=1)
        return src

    def put(self, rel, data, digest=None, secret=SECRET):
        digest = hashlib.sha256(data).hexdigest() if digest is None else digest
        code, _, body = self.get('/upload/' + rel, method='PUT', body=data, secret=secret,
                                 headers={'X-Content-SHA256': digest, 'Content-Length': str(len(data))})
        return code, json.loads(body or b'{}')

    def test_upload_lands_and_is_listed(self):
        src = self.arm()
        code, reply = self.put('big/ag43.py', b'print(1)\n')
        self.assertEqual((code, reply['size']), (200, 9))
        self.assertEqual((src / 'big' / 'ag43.py').read_bytes(), b'print(1)\n')
        status = json.loads(self.get('/status')[2])
        self.assertEqual(status['uploads']['bytes'], 9)
        self.assertEqual(status['uploads']['files'][0]['path'], 'big/ag43.py')
        self.assertFalse(list(src.rglob('*.part')))

    def test_refusals(self):
        src = self.arm(budget=100)
        self.assertEqual(self.put('x.txt', b'abc', digest='0' * 64)[0], 400)  # SHA-256 mismatch
        self.assertEqual(self.put('x.txt', b'abc', digest='XYZ')[0], 400)  # not a digest
        self.assertFalse((src / 'x.txt').exists())
        self.assertEqual(self.put('kept.txt', b'abc')[0], 409)  # no overwrite
        self.assertEqual((src / 'kept.txt').read_text(), 'from the bundle\n')
        for rel in ('.uploads_done', 'a/.git/config', '../escape.txt', '%2e%2e/escape.txt', 'a//b', 'a\\b'):
            self.assertEqual(self.put(rel, b'abc')[0], 404, rel)
        self.assertFalse(Path(self.tmp.name, 'escape.txt').exists())
        self.assertEqual(self.put('huge.bin', b'x' * 101)[0], 413)  # over the budget
        self.assertEqual(self.put('x.txt', b'abc', secret='cd' * 32)[0], 403)
        self.assertFalse(list(src.rglob('*.part')))

    def test_symlinked_folder_refused(self):
        src = self.arm()
        outside = Path(self.tmp.name, 'outside')
        outside.mkdir()
        os.symlink(str(outside), str(src / 'linked'))
        self.assertEqual(self.put('linked/x.txt', b'abc')[0], 404)
        self.assertFalse((outside / 'x.txt').exists())

    def test_not_before_extraction_nor_after_done(self):
        src = self.arm(extracted=False)
        self.assertEqual(self.put('x.txt', b'abc')[0], 409)
        self.runner.update(files_extracted=1)
        self.assertEqual(self.put('x.txt', b'abc')[0], 200)
        code, _, body = self.get('/upload-done', method='PUT', body=b'')
        self.assertEqual((code, json.loads(body)['files']), (200, 1))
        marker = json.loads((src / batch_runner.UPLOADS_DONE).read_text())
        self.assertEqual(marker['files'][0]['path'], 'x.txt')
        self.assertTrue(self.runner.uploads_event.is_set())
        self.assertEqual(self.put('y.txt', b'abc')[0], 409)  # closed


class RunnerJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.root = Path(self.tmp.name, 'pod')

    def tearDown(self):
        self.tmp.cleanup()

    def run_job(self, command, minutes=10, margin=60, deadline=None, env_extra=None):
        env, data, digest = bundle_env(self.repo, ['serving/bench', 'serving/patches'], command,
                                       deadline=deadline, minutes=minutes, margin=margin)
        env.update(env_extra or {})
        runner = batch_runner.Runner(env, root=str(self.root))
        command = runner.prepare(env)
        if command:
            job_env = dict(os.environ, **env)
            batch_runner.take_env(job_env)  # as main() does to os.environ
            runner.run_job(command, job_env)
        return runner, digest

    def test_job_waits_for_uploads(self):
        env, data, digest = bundle_env(self.repo, ['serving/bench'], 'cat late/big.txt > "$JOB_OUT/got.txt"')
        env['MSOKC_UPLOADS'] = '64'
        runner = batch_runner.Runner(env, root=str(self.root))
        job_env = dict(os.environ, **env)
        batch_runner.take_env(job_env)
        worker = threading.Thread(target=runner.start, args=(env, job_env), daemon=True)
        worker.start()
        for _ in range(200):
            if runner.state == 'uploading':
                break
            time.sleep(0.01)
        self.assertEqual(runner.state, 'uploading')
        self.assertIsNone(runner.job_started)  # nothing runs before the files land
        body = b'late file\n'
        code, _ = runner.accept_upload('late/big.txt', len(body), hashlib.sha256(body).hexdigest(), io.BytesIO(body))
        self.assertEqual(code, 200)
        self.assertEqual(runner.close_uploads()[0], 200)
        worker.join(20)
        self.assertEqual((runner.state, runner.exit_code), ('done', 0))
        self.assertEqual(Path(runner.out, 'got.txt').read_bytes(), body)

    def test_uploads_that_never_close_fail_the_run(self):
        env, data, digest = bundle_env(self.repo, ['serving/bench'], 'echo should not run')
        env.update(MSOKC_UPLOADS='64', MSOKC_UPLOAD_WAIT='0.3')
        runner = batch_runner.Runner(env, root=str(self.root))
        runner.start(env, dict(os.environ))
        self.assertEqual(runner.state, 'error')
        self.assertIn('uploads did not close', runner.error)
        self.assertIsNone(runner.job_started)

    def test_done(self):
        runner, digest = self.run_job('cat serving/bench/a.py > "$JOB_OUT/copy.py"; echo finished')
        status = runner.status()
        self.assertEqual((status['state'], status['exit_code']), ('done', 0))
        self.assertEqual(status['bundle_sha256'], digest)
        self.assertEqual(Path(runner.out, 'copy.py').read_text(), 'print("bench")\n')
        self.assertIn('finished', status['log_tail'])
        self.assertEqual(json.loads(Path(runner.out, 'runner_status.json').read_text())['state'], 'done')

    def test_failed_exit_code(self):
        runner, _ = self.run_job('echo nope; exit 7')
        self.assertEqual((runner.state, runner.exit_code), ('failed', 7))

    def test_job_sees_no_runner_secrets(self):
        runner, _ = self.run_job('env > "$JOB_OUT/env.txt"', env_extra={'RUNPOD_API_KEY': 'podkey-xyz'})
        seen = Path(runner.out, 'env.txt').read_text()
        self.assertNotIn('MSOKC_', seen)
        self.assertNotIn('podkey-xyz', seen)
        self.assertIn('JOB_OUT=', seen)

    def test_time_limit_kills_the_job(self):
        started = time.monotonic()
        runner, _ = self.run_job('sleep 60', deadline=time.time() + 3, margin=1)
        self.assertEqual(runner.state, 'timeout')
        self.assertLess(time.monotonic() - started, 20)

    def test_bad_checksum(self):
        env, _, _ = bundle_env(self.repo, ['serving/bench'], 'echo hi')
        env['MSOKC_SHA256'] = '0' * 64
        runner = batch_runner.Runner(env, root=str(self.root))
        self.assertFalse(runner.prepare(env))
        self.assertEqual(runner.state, 'error')
        self.assertIn('SHA-256', runner.error)
        self.assertFalse(Path(runner.src).exists())

    def test_no_time_left(self):
        runner, _ = self.run_job('echo hi', deadline=time.time() + 30, margin=60)
        self.assertEqual(runner.state, 'error')

    def test_unsafe_archives_refused(self):
        for name, kind in (('../evil', tarfile.REGTYPE), ('/abs', tarfile.REGTYPE), ('a/../../b', tarfile.REGTYPE),
                           ('link', tarfile.SYMTYPE), ('hard', tarfile.LNKTYPE), ('dev', tarfile.CHRTYPE)):
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode='w:xz') as tar:
                info = tarfile.TarInfo(name)
                info.type = kind
                info.linkname = '/etc/passwd' if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE) else ''
                tar.addfile(info, io.BytesIO(b'') if kind == tarfile.REGTYPE else None)
            with tempfile.TemporaryDirectory() as dest, self.assertRaises(ValueError, msg=name):
                batch_runner.extract(buffer.getvalue(), dest)

    def test_plan_deadlines(self):
        # a correct clock: the budget is what remains
        self.assertEqual(batch_runner.plan_deadlines(1000 + 600, 30, 60, 1000, 50), (650, 590))
        # a pod clock far behind cannot stretch the budget past MINUTES
        self.assertEqual(batch_runner.plan_deadlines(1000 + 99999, 30, 60, 1000, 50), (50 + 1800, 50 + 1740))
        # a deadline already gone stops at once
        self.assertEqual(batch_runner.plan_deadlines(900, 30, 60, 1000, 50)[0], 50)

    def test_missing_deadline_means_stop_now(self):
        runner = batch_runner.Runner({'MSOKC_SECRET': SECRET}, root=str(self.root))
        self.assertLessEqual(runner.stop_at, time.monotonic())


class SelfStopTests(unittest.TestCase):
    def runner(self, **env):
        base = {'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 600), 'MSOKC_MINUTES': '10',
                'RUNPOD_POD_ID': 'abc123pod', 'RUNPOD_API_KEY': 'podkey-1'}
        base.update(env)
        return batch_runner.Runner(base, root=tempfile.mkdtemp())

    def test_graphql_when_no_runpodctl(self):
        r = self.runner()
        r.stop['runpodctl'] = None
        calls = []
        self.assertEqual(r.stop_pod(ask=lambda pod, key: calls.append((pod, key)) or True), 'graphql')
        self.assertEqual(calls, [('abc123pod', 'podkey-1')])

    def test_runpodctl_both_spellings(self):
        r = self.runner()
        r.stop['runpodctl'] = '/usr/bin/runpodctl'
        argvs = []

        def run(argv, **kwargs):
            argvs.append((argv, kwargs['env']['RUNPOD_API_KEY']))
            return subprocess.CompletedProcess(argv, 0 if argv[1] == 'stop' else 1)
        self.assertEqual(r.stop_pod(run=run, ask=lambda *a: self.fail('GraphQL not needed')), 'runpodctl')
        self.assertEqual([a[0][1:] for a in argvs], [['pod', 'stop', 'abc123pod'], ['stop', 'pod', 'abc123pod']])
        self.assertEqual({a[1] for a in argvs}, {'podkey-1'})

    def test_nothing_without_key_or_id(self):
        for env in ({'RUNPOD_API_KEY': ''}, {'RUNPOD_POD_ID': 'bad id!'}):
            r = self.runner(**env)
            self.assertIsNone(r.stop_pod(run=lambda *a, **k: self.fail('no call'), ask=lambda *a: self.fail('no')))

    def test_hold_stops_at_deadline(self):
        r = self.runner(MSOKC_DEADLINE=str(time.time() - 5))
        results = iter([None, 'graphql'])
        r.stop_pod = lambda: next(results)
        r.hold(sleep=lambda s: None, rounds=2)
        self.assertEqual(r.stop['attempts'], 2)
        self.assertEqual(r.stop['accepted_by'], 'graphql')

    def test_graphql_stop_request(self):
        seen = {}

        class Handler(batch_runner.http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                seen['auth'] = self.headers['Authorization']
                seen['body'] = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                body = json.dumps({'data': {'podStop': {'id': 'abc123pod', 'desiredStatus': 'EXITED'}}}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        server = batch_runner.http.server.HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with mock.patch.object(batch_runner, 'GRAPHQL', 'http://127.0.0.1:%d/graphql' % server.server_port):
                self.assertTrue(batch_runner.graphql_stop('abc123pod', 'podkey-1'))
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(seen['auth'], 'Bearer podkey-1')
        self.assertEqual(seen['body']['variables'], {'id': 'abc123pod'})
        self.assertIn('podStop', seen['body']['query'])


class RunnerProcessTests(unittest.TestCase):
    def test_main_serves_and_runs(self):
        """batch_runner.py as its own process, as the start command runs it."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp, 'repo'))
            env, _, digest = bundle_env(repo, ['serving/bench'], 'echo done > "$JOB_OUT/r.txt"')
            port = free_port()
            env.update(MSOKC_ROOT=str(Path(tmp, 'pod')), MSOKC_BIND='127.0.0.1', MSOKC_PORT=str(port),
                       RUNPOD_API_KEY='podkey-proc')  # no RUNPOD_POD_ID: this runner can never stop a real pod
            base = {k: v for k, v in os.environ.items() if k not in ('RUNPOD_API_KEY', 'RUNPOD_POD_ID')}
            proc = subprocess.Popen([sys.executable, str(batch_pod.RUNNER)], env=dict(base, **env),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                status = None
                for _ in range(100):
                    try:
                        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
                        conn.request('GET', '/status', headers={'X-Job-Secret': SECRET})
                        status = json.loads(conn.getresponse().read())
                        conn.close()
                        if status['state'] in batch_runner.TERMINAL:
                            break
                    except OSError:
                        pass
                    time.sleep(.1)
                self.assertEqual(status['state'], 'done')
                self.assertEqual(status['bundle_sha256'], digest)
                self.assertEqual(Path(tmp, 'pod/out/r.txt').read_text(), 'done\n')
            finally:
                proc.terminate()
                proc.wait(timeout=10)
            self.assertEqual(proc.returncode, 0)  # SIGTERM ends it cleanly, even as PID 1


class TwoGpuTests(unittest.TestCase):
    """Nov 13, lane W: `--count 2` for a two-GPU job that needs the pair on NVLink."""

    def test_count_choices(self):
        base = ['run', '--gpu', 'h200', '--minutes', '10', '--cmd', 'true', '--out', 'o']
        self.assertEqual(batch_pod.parser().parse_args(base + ['--count', '2']).count, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            batch_pod.parser().parse_args(base + ['--count', '4'])

    def test_runner_reads_topology(self):
        topo = batch_runner.parse_topology(ALL_NV)
        self.assertEqual((topo['gpus'], topo['all_pairs_nvlink'], topo['not_nvlink']), (2, True, []))
        topo = batch_runner.parse_topology(PAIR_SYS)
        self.assertFalse(topo['all_pairs_nvlink'])
        self.assertEqual(topo['not_nvlink'], ['GPU0-GPU1:SYS', 'GPU1-GPU0:SYS'])
        self.assertFalse(batch_runner.parse_topology('garbage')['all_pairs_nvlink'])

        class Result:
            stdout = ALL_NV
        facts = batch_runner.topology(run=lambda *a, **k: Result())
        self.assertTrue(facts['all_pairs_nvlink'])
        self.assertIn('NV18', facts['text'])

        def boom(*a, **k):
            raise OSError('no nvidia-smi')
        self.assertEqual(batch_runner.topology(run=boom), {'error': 'OSError'})

    def test_pair_must_be_on_nvlink(self):
        good = {'topology': batch_runner.parse_topology(ALL_NV)}
        self.assertTrue(batch_pod.check_topology(good, 2)['all_pairs_nvlink'])
        with self.assertRaisesRegex(RuntimeError, 'not joined by NVLink.*GPU0-GPU1:SYS'):
            batch_pod.check_topology({'topology': batch_runner.parse_topology(PAIR_SYS)}, 2)
        with self.assertRaisesRegex(RuntimeError, 'no topology'):
            batch_pod.check_topology({}, 2)
        with self.assertRaisesRegex(RuntimeError, 'not joined by NVLink.*OSError'):
            batch_pod.check_topology({'topology': {'error': 'OSError'}}, 2)

    def test_one_and_eight_do_not_fail_on_topology(self):
        self.assertIsNone(batch_pod.check_topology({}, 1))
        with contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
            batch_pod.check_topology({'topology': batch_runner.parse_topology(PAIR_SYS)}, 8)
        self.assertIn('WARNING', err.getvalue() + out.getvalue())

    def test_two_gpus_pass_the_gpu_check(self):
        self.assertEqual(batch_pod.check_gpus({'gpus': H200 * 2}, 'h200', 2), ['NVIDIA H200'] * 2)
        with self.assertRaisesRegex(RuntimeError, 'Wrong GPUs'):
            batch_pod.check_gpus({'gpus': H200}, 'h200', 2)

    def test_status_carries_the_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {'MSOKC_SECRET': SECRET, 'MSOKC_DEADLINE': str(time.time() + 600), 'MSOKC_MINUTES': '10',
                   'MSOKC_MARGIN': '60'}
            runner = batch_runner.Runner(env, root=tmp)
            self.assertIsNone(runner.status()['topology'])  # one GPU: nothing read
            runner.update(gpus=H200 * 2, topo=batch_runner.parse_topology(ALL_NV))
            status = runner.status()
            self.assertTrue(status['topology']['all_pairs_nvlink'])
            self.assertTrue(batch_pod.check_topology(status, 2)['all_pairs_nvlink'])


class MoneyTests(unittest.TestCase):
    def test_floor(self):
        self.assertEqual(batch_pod.MIN_BALANCE, 4.0)
        with self.assertRaisesRegex(batch_pod.Refused, 'under the \\$4.00 floor'):
            batch_pod.money_check(3.99, 0.5, 10, 1)

    def test_run_would_cross_the_floor(self):
        with self.assertRaises(batch_pod.Refused) as caught:
            batch_pod.money_check(4.24, 3.59, 45, 1)  # $2.69 for 45 minutes
        self.assertIn('Top up at least $2.46.', str(caught.exception))  # 4 + 2.6925 - 4.24, rounded up
        self.assertAlmostEqual(batch_pod.money_check(6.70, 3.59, 45, 1), 2.6925)

    def test_hour_of_credit(self):
        with self.assertRaisesRegex(batch_pod.Refused, 'an hour of credit'):
            batch_pod.money_check(20, 28.72, 10, 8)

    def test_price_limits(self):
        with self.assertRaisesRegex(batch_pod.Refused, 'max-price'):
            batch_pod.money_check(100, 5.29, 10, 1, max_price=4)
        with self.assertRaisesRegex(batch_pod.Refused, 'per GPU'):
            batch_pod.money_check(100, 9.0, 10, 1)
        self.assertGreater(batch_pod.money_check(100, 42.32, 10, 8), 0)

    def test_rate(self):
        self.assertAlmostEqual(batch_pod.hourly_rate(3.59, 1, 100), 3.59 + 100 * 0.10 / 730)
        self.assertAlmostEqual(batch_pod.hourly_rate(3.59, 8, 800), 28.72 + 800 * 0.10 / 730)

    def test_read_money_picks_the_cloud(self):
        def api(query, variables, timeout=10):
            if 'gpuTypes' in query:
                return {'gpuTypes': [{'id': variables['id'], 'securePrice': 5.29, 'communityPrice': 3.59,
                                      'lowestPrice': {'uninterruptablePrice': None}}]}
            return {'myself': {'clientBalance': 12.5}}
        with mock.patch.object(runpod_control, 'api', api):
            self.assertEqual(batch_pod.read_money('h200', 1, 'community'), (12.5, 3.59, None))
            self.assertEqual(batch_pod.read_money('h200', 1, 'secure')[1], 5.29)

    def test_mask(self):
        batch_pod.SECRETS.append('f' * 64)
        with mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}):
            text = batch_pod.mask('%s %s rpa_%s hf_%s hf_transfer' % ('f' * 64, FAKE_KEY, 'x' * 30, 'y' * 34))
        self.assertEqual(text, '[masked] [masked] [masked] [masked] hf_transfer')


class GuardTests(unittest.TestCase):
    def test_cap_raised_for_batch_guards_only(self):
        old = runpod_lab_deadline.MAX_SECONDS
        self.assertEqual(old, 100 * 60)
        now = time.time()
        try:
            with self.assertRaises(runpod_lab_deadline.Refused):
                runpod_lab_deadline.resolve_epoch_deadline(now + 200 * 60, now, 50.0)
            batch_pod.raise_guard_cap()
            self.assertEqual(runpod_lab_deadline.resolve_epoch_deadline(now + 200 * 60, now, 50.0), 50.0 + 200 * 60)
            with self.assertRaises(runpod_lab_deadline.Refused):
                runpod_lab_deadline.resolve_epoch_deadline(now + 10 * 3600, now, 50.0)
        finally:
            runpod_lab_deadline.MAX_SECONDS = old

    def test_guard_command_refuses_a_far_deadline_without_api(self):
        old = runpod_lab_deadline.MAX_SECONDS
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(runpod_control, 'api', lambda *a, **k: self.fail('no API call')), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                code = batch_pod.main(['guard', '--pod-id', 'abc123', '--deadline-epoch', str(time.time() + 36000),
                                       '--evidence', str(Path(tmp, 'g.json'))])
            finally:
                runpod_lab_deadline.MAX_SECONDS = old
        self.assertEqual(code, 2)


class CredentialTests(unittest.TestCase):
    def test_env_key_when_no_file(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runpod_control, 'ROOT', Path(tmp)):
            with mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}):
                self.assertEqual(runpod_control.credential(), FAKE_KEY)
            with mock.patch.dict(os.environ, {'RUNPOD_API_KEY': 'not-a-key'}):
                with self.assertRaises(RuntimeError) as caught:
                    runpod_control.credential()
                self.assertNotIn('not-a-key', str(caught.exception))

    def test_file_wins_and_must_be_private(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(runpod_control, 'ROOT', Path(tmp)), \
                mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}):
            path = Path(tmp, 'runpod.env')
            other = 'rpa_' + 'F' * 30
            path.write_text('RUNPOD_API_KEY=%s\n' % other)
            os.chmod(path, 0o600)
            self.assertEqual(runpod_control.credential(), other)
            os.chmod(path, 0o644)
            with self.assertRaises(RuntimeError):
                runpod_control.credential()


class FakeGuard:
    pid = 424242

    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    kill = terminate

    def wait(self, timeout=None):
        return 0


class FakeRunPod:
    """GraphQL as runpod_control.api sees it, with a real batch_runner behind the 'proxy'."""

    def __init__(self, root, balance=50.0, gpus=H200, create_error=None, stop_error=False, unclear=False):
        self.root, self.balance, self.gpus = root, balance, gpus
        self.create_error, self.stop_error, self.unclear = create_error, stop_error, unclear
        self.created, self.stops, self.pods = [], [], {}
        self.server = self.runner = None
        self.port = free_port()  # nothing listens until a pod starts
        self.guard = FakeGuard()

    def api(self, query, variables, timeout=10):
        if 'podFindAndDeployOnDemand' in query:
            return self.create(variables['input'])
        if 'gpuTypes' in query:
            return {'gpuTypes': [{'id': variables['id'], 'displayName': 'H200 SXM', 'securePrice': 5.29,
                                  'communityPrice': 3.59, 'lowestPrice': {'uninterruptablePrice': 3.59}}]}
        if 'pods{id name}}}' in query:  # lab_create.find_pods
            pods = list(self.pods.values())
            if self.unclear and self.created:
                pods.append({'id': 'lostpod1', 'name': self.created[-1]['name']})
            return {'myself': {'pods': [{'id': p['id'], 'name': p['name']} for p in pods]}}
        if 'pod(input' in query:
            return {'pod': self.pods.get(variables['id'])}
        if 'myself' in query:
            return {'myself': {'clientBalance': self.balance, 'pods': list(self.pods.values())}}
        raise AssertionError(query)

    def create(self, spec):
        self.created.append(spec)
        if isinstance(self.create_error, BaseException):
            raise self.create_error
        if self.create_error:
            raise RuntimeError(self.create_error)
        pod_id = 'testpod%d' % len(self.created)
        env = {item['key']: item['value'] for item in spec['env']}
        self.pods[pod_id] = dict(id=pod_id, name=spec['name'], desiredStatus='RUNNING', costPerHr=3.61,
                                 gpuCount=spec['gpuCount'], memoryInGb=1500, env=['%s=%s' % kv for kv in env.items()],
                                 runtime={'uptimeInSeconds': 5}, machine={'gpuDisplayName': 'H200 SXM'})
        runner_env = dict(env, RUNPOD_POD_ID=pod_id, RUNPOD_API_KEY='podkey-test')
        self.runner = batch_runner.Runner(runner_env, root=self.root)
        self.runner.update(gpus=self.gpus, ram={'MemTotal': 2000.0})
        self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        job_env = dict(os.environ, **runner_env)
        batch_runner.take_env(job_env)

        threading.Thread(target=self.runner.start, args=(runner_env, job_env), daemon=True).start()
        pod = self.pods[pod_id]
        return {'podFindAndDeployOnDemand': dict({k: pod[k] for k in ('id', 'name', 'desiredStatus', 'costPerHr',
                                                                         'gpuCount', 'memoryInGb')},
                                                 vcpuCount=16, imageName=spec['imageName'], machine=pod['machine'])}

    def stop_known(self, pod_id):
        self.stops.append(pod_id)
        if self.stop_error:
            raise RuntimeError('Cleanup could not verify shutdown; inspect the account immediately.')
        if pod_id in self.pods:
            self.pods[pod_id].update(desiredStatus='EXITED', runtime=None)
        if self.runner is not None:
            self.runner.kill_job(grace=1)
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.out = Path(self.tmp.name, 'results')

    def tearDown(self):
        self.tmp.cleanup()

    def launch(self, fake, command, *extra):
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(runpod_control, 'api', fake.api), \
                mock.patch.object(lab_create, 'stop_known', fake.stop_known), \
                mock.patch.object(batch_pod, 'proxy_base', lambda pod_id: 'http://127.0.0.1:%d' % fake.port), \
                mock.patch.object(batch_pod, 'arm_guard', lambda *a: fake.guard), \
                mock.patch.object(batch_pod, 'guard_pids', lambda pod_id: []), \
                mock.patch.object(batch_pod, 'REPO', self.repo), \
                mock.patch.multiple(batch_pod, POLL_SECONDS=0.05, API_EVERY=0.2, GONE_EVERY=0.05, GONE_LIMIT=2,
                                    RECHECK_SECONDS=0), \
                mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = batch_pod.main(['run', '--gpu', 'h200', '--minutes', '10', '--path', 'serving/bench',
                                       '--path', 'serving/patches', '--out', str(self.out), '--cmd', command,
                                       *extra])
            finally:
                fake.close()
        return code, stdout.getvalue() + stderr.getvalue()

    def summary(self):
        return json.loads((self.out / 'batch_pod' / 'summary.json').read_text())

    def assert_no_secret_written(self, fake, printed):
        secret = {e['key']: e['value'] for e in fake.created[0]['env']}['MSOKC_SECRET']
        self.assertRegex(secret, r'^[0-9a-f]{64}$')
        self.assertNotIn(secret, printed)
        for path in self.out.rglob('*'):
            if path.is_file():
                data = path.read_bytes()
                self.assertNotIn(secret.encode(), data, path)
                self.assertNotIn(FAKE_KEY.encode(), data, path)

    def test_create_poll_download_stop(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        command = ('mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/result.txt" && '
                   'cp serving/bench/a.py "$JOB_OUT/" && echo finished')
        code, printed = self.launch(fake, command)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'sub' / 'result.txt').read_text(), 'hello')
        self.assertEqual((self.out / 'a.py').read_text(), 'print("bench")\n')
        self.assertIn('finished', (self.out / 'job.log').read_text())
        self.assertEqual(json.loads((self.out / 'runner_status.json').read_text())['state'], 'done')
        summary = self.summary()
        self.assertTrue(summary['stop_verified'])
        self.assertEqual(sorted(f['path'] for f in summary['files']),
                         ['a.py', 'job.log', 'runner_status.json', 'sub/result.txt'])
        self.assertTrue(all(f['verified'] for f in summary['files']))
        self.assertEqual(fake.stops, ['testpod1'])
        self.assertTrue(fake.guard.terminated)
        spec = fake.created[0]
        self.assertEqual((spec['ports'], spec['dockerArgs'], spec['imageName'], spec['volumeInGb'], spec['cloudType']),
                         ('8765/http', batch_pod.BOOT, batch_pod.IMAGES['digest'], 0, 'COMMUNITY'))
        self.assertEqual((spec['gpuTypeId'], spec['gpuCount'], spec['minCudaVersion']), ('NVIDIA H200', 1, '13.0'))
        self.assertLessEqual(batch_pod.request_size(spec), batch_pod.REQUEST_BUDGET)
        self.assertIn('cost so far', printed)
        self.assert_no_secret_written(fake, printed)
        plan = json.loads((self.out / 'batch_pod' / 'plan.json').read_text())
        self.assertEqual(plan['files'], ['serving/bench/a.py', 'serving/bench/new.py', 'serving/patches/p.diff'])

    def test_upload_then_job(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'cat tools/gpu/t.py > "$JOB_OUT/uploaded.txt"', '--upload', 'tools/gpu/t.py')
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'uploaded.txt').read_text(), 't = 1\n')
        self.assertIn('uploaded 1 files', printed)
        plan = json.loads((self.out / 'batch_pod' / 'plan.json').read_text())
        self.assertEqual([u['path'] for u in plan['uploads']], ['tools/gpu/t.py'])
        env = {e['key']: e['value'] for e in fake.created[0]['env']}
        self.assertEqual(env['MSOKC_UPLOADS'], str(len('t = 1\n')))
        self.assert_no_secret_written(fake, printed)

    def test_upload_already_bundled_refused(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'true', '--upload', 'serving/bench/a.py')
        self.assertEqual(code, 2, printed)
        self.assertIn('Already in the bundle', printed)
        self.assertEqual(fake.created, [])

    def test_failed_job_still_fetches_and_stops(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        code, printed = self.launch(fake, 'echo partial > "$JOB_OUT/r.txt"; exit 7')
        self.assertEqual(code, 1)
        self.assertEqual((self.out / 'r.txt').read_text(), 'partial\n')
        self.assertEqual(self.summary()['exit_code'], 7)
        self.assertEqual(fake.stops, ['testpod1'])

    def test_wrong_gpu_stops_the_pod(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), gpus=[{'name': 'NVIDIA H200 NVL'}])
        code, printed = self.launch(fake, 'sleep 30')
        self.assertEqual(code, 1)
        self.assertIn('Wrong GPUs', self.summary()['error'])
        self.assertEqual(fake.stops, ['testpod1'])
        self.assertTrue(self.summary()['stop_verified'])

    def test_pod_leaving_running_stops_it(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        original = fake.create

        def create(spec):
            reply = original(spec)
            fake.pods['testpod1']['desiredStatus'] = 'EXITED'
            return reply
        fake.create = create
        code, _ = self.launch(fake, 'sleep 30')
        self.assertEqual(code, 1)
        self.assertIn('left RUNNING', self.summary()['error'])
        self.assertEqual(fake.stops, ['testpod1'])

    def test_unverified_stop_is_exit_3_and_keeps_the_guard(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), stop_error=True)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 3)
        self.assertIn('STOP NOT VERIFIED', printed)
        self.assertFalse(fake.guard.terminated)
        self.assertTrue(self.summary()['guard_left_armed'])

    def test_low_balance_creates_nothing(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), balance=4.24)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 2)
        self.assertIn('Top up at least', printed)
        self.assertEqual(fake.created, [])

    def test_no_capacity_is_exit_4(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), create_error='Provider rejected the operation; '
                          'no state change confirmed. Categories: capacity')
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 4)
        self.assertEqual(fake.stops, [])

    def test_unclear_reply_stops_the_pod_found_by_name(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), create_error='Provider request failed', unclear=True)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 1)
        self.assertEqual(fake.stops, ['lostpod1'])

    def test_ctrl_c_during_create_still_stops(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')), create_error=KeyboardInterrupt(), unclear=True)
        code, printed = self.launch(fake, 'true')
        self.assertEqual(code, 1)
        self.assertEqual(fake.stops, ['lostpod1'])
        self.assertIn('KeyboardInterrupt', printed)

    def test_out_must_be_new(self):
        self.out.mkdir()
        (self.out / 'old.txt').write_text('x')
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        code, _ = self.launch(fake, 'true')
        self.assertEqual(code, 2)
        self.assertEqual(fake.created, [])

    def test_env_secret_by_name_only(self):
        fake = FakeRunPod(str(Path(self.tmp.name, 'pod')))
        code, _ = self.launch(fake, 'test "$HF_TOKEN" = "{{ RUNPOD_SECRET_hf_token }}"',
                              '--env-secret', 'HF_TOKEN=RUNPOD_SECRET_hf_token')
        self.assertEqual(code, 0)  # the fake passes the reference through; RunPod puts the value there
        env = {e['key']: e['value'] for e in fake.created[0]['env']}
        self.assertEqual(env['HF_TOKEN'], '{{ RUNPOD_SECRET_hf_token }}')
        for bad in ('HF_TOKEN=hf_abc', 'MSOKC_X=RUNPOD_SECRET_a', 'lower=RUNPOD_SECRET_a', 'HF_TOKEN'):
            fresh = FakeRunPod(str(Path(self.tmp.name, 'pod2')))
            self.out = Path(self.tmp.name, 'results-' + str(abs(hash(bad))))
            self.assertEqual(self.launch(fresh, 'true', '--env-secret', bad)[0], 2, bad)
            self.assertEqual(fresh.created, [])


class DownloadSafetyTests(unittest.TestCase):
    def test_bad_names_never_written(self):
        files = {'ok.txt': b'fine', 'deep/x.bin': b'\x00' * 40}
        listing = [{'path': p, 'size': len(d), 'sha256': hashlib.sha256(d).hexdigest()} for p, d in files.items()]
        for bad in ('../evil.txt', '/abs.txt', 'a//b', 'batch_pod/plan.json', 'x\\y', './dot', 'z/../../evil'):
            listing.append({'path': bad, 'size': 4, 'sha256': hashlib.sha256(b'evil').hexdigest()})

        def proxy_get(pod_id, path, secret, timeout=30, headers=None, limit=0):
            if path == '/files':
                return True, 200, json.dumps({'files': listing}).encode()
            rel = urllib.parse.unquote(path[len('/files/'):])
            data = files.get(rel, b'evil')
            start, end = (int(v) for v in headers['Range'][len('bytes='):].split('-'))
            return True, 206, data[start:end + 1]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(batch_pod, 'proxy_get', proxy_get), \
                contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp, 'out')
            out.mkdir()
            saved = batch_pod.download('pod1', SECRET, out, time.time() + 60)
            self.assertEqual(sorted(s[0] for s in saved), ['deep/x.bin', 'ok.txt'])
            written = sorted(str(p.relative_to(tmp)) for p in Path(tmp).rglob('*') if p.is_file())
            self.assertEqual(written, ['out/deep/x.bin', 'out/ok.txt'])

    def test_ranges_cover_big_files(self):
        data = random.Random(2).randbytes(10_000)
        calls = []

        def proxy_get(pod_id, path, secret, timeout=30, headers=None, limit=0):
            start, end = (int(v) for v in headers['Range'][len('bytes='):].split('-'))
            calls.append((start, end))
            return True, 206, data[start:end + 1]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(batch_pod, 'proxy_get', proxy_get), \
                mock.patch.object(batch_pod, 'RANGE_BYTES', 4096):
            dest = Path(tmp, 'f.bin')
            self.assertTrue(batch_pod.fetch_file('pod1', SECRET, 'f.bin', len(data),
                                                 hashlib.sha256(data).hexdigest(), dest, time.time() + 60))
            self.assertEqual(dest.read_bytes(), data)
        self.assertEqual(calls, [(0, 4095), (4096, 8191), (8192, 9999)])


class CommandTests(unittest.TestCase):
    def run_main(self, fake, *argv):
        out = io.StringIO()
        with mock.patch.object(runpod_control, 'api', fake.api), \
                mock.patch.object(lab_create, 'stop_known', fake.stop_known), \
                mock.patch.object(batch_pod, 'proxy_base', lambda pod_id: 'http://127.0.0.1:%d' % fake.port), \
                mock.patch.object(batch_pod, 'guard_pids', lambda pod_id: []), \
                mock.patch.multiple(batch_pod, GONE_EVERY=0.05, GONE_LIMIT=2), \
                mock.patch.dict(os.environ, {'RUNPOD_API_KEY': FAKE_KEY}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            code = batch_pod.main(list(argv))
        return code, out.getvalue()

    def test_status_stop_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = make_repo(Path(tmp, 'repo'))
            fake = FakeRunPod(str(Path(tmp, 'pod')))
            env, _, _ = bundle_env(repo, ['serving/bench'], 'sleep 30')
            fake.create(dict(name='msokc-batch-x', gpuCount=1, imageName='img',
                             env=[dict(key=k, value=v) for k, v in env.items()]))
            try:
                code, printed = self.run_main(fake, 'status', 'testpod1')
                self.assertEqual(code, 0)
                report = json.loads(printed)
                self.assertEqual(report['desiredStatus'], 'RUNNING')
                self.assertTrue(report['runner']['runner'].startswith('batch_runner/'))
                self.assertNotIn(SECRET, printed)
                code, printed = self.run_main(fake, 'list')
                self.assertIn('testpod1', printed)
                self.assertIn('RUNNING and billing', printed)
                code, printed = self.run_main(fake, 'stop', 'testpod1')
                self.assertEqual(code, 0)
                self.assertIn('stop verified', printed)
                self.assertEqual(fake.stops, ['testpod1'])
                self.assertEqual(self.run_main(fake, 'stop', 'nosuchpod')[0], 1)
                self.assertEqual(self.run_main(fake, 'status', 'bad id')[0], 2)
            finally:
                fake.close()


if __name__ == '__main__':
    unittest.main()
