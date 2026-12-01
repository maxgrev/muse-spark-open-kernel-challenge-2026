"""Tests for pod_shared.py, the parts that nebius_pod.py and aws_pod.py share. The sync thread and the whole-run loops are
tested through both tools (test_nebius_pod.py, test_aws_pod.py); this file tests the helpers on their own.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import io
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

REAL_SLEEP = time.sleep

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))

import batch_pod  # noqa: E402
import pod_shared as ps  # noqa: E402


class StripTests(unittest.TestCase):
    def test_comments_and_docstrings_go_and_strings_stay(self):
        src = ('"""module doc"""\n# a comment line\nX = "# not a comment"  # a trailing comment\n\n\ndef f(a):\n    """doc of f"""\n'
               '    return a  # why\n\n\nclass C:\n    """only a docstring"""\n\n\nTEXT = """\n# inside a string\nkept\n"""\n')
        out = ps.strip_source(src)
        self.assertNotIn('module doc', out)
        self.assertNotIn('a comment line', out)
        self.assertNotIn('trailing comment', out)
        self.assertNotIn('doc of f', out)
        self.assertNotIn('why', out)
        self.assertIn('X = "# not a comment"', out)
        self.assertIn('# inside a string\nkept', out)
        self.assertIn('class C:\n    pass', out)
        namespace = {}
        exec(compile(out, 'x', 'exec'), namespace)
        self.assertEqual(namespace['f'](3), 3)
        self.assertEqual(namespace['TEXT'], '\n# inside a string\nkept\n')
        self.assertEqual(ps.ast_without_docstrings(src), ps.ast_without_docstrings(out))

    def test_the_real_runners_keep_their_syntax_and_lose_size(self):
        for name in ('batch_runner.py', 'vast_runner.py'):
            real = (GPU / name).read_text()
            out = ps.strip_source(real)
            compile(out, name, 'exec')
            self.assertLess(len(out), len(real) * 0.9)
            self.assertEqual(ps.ast_without_docstrings(real), ps.ast_without_docstrings(out))

    def test_runners_tar_is_the_same_bytes_every_time_and_strip_is_smaller(self):
        paths = (GPU / 'batch_runner.py', GPU / 'vast_runner.py')
        plain, stripped = ps.runners_tar(paths), ps.runners_tar(paths, strip=True)
        self.assertEqual(plain, ps.runners_tar(paths))
        self.assertEqual(stripped, ps.runners_tar(paths, strip=True))
        self.assertLess(len(stripped), len(plain) - 2000)
        with tarfile.open(fileobj=io.BytesIO(plain), mode='r:xz') as tar:
            self.assertEqual((GPU / 'vast_runner.py').read_bytes(), tar.extractfile('vast_runner.py').read())


class RenderTests(unittest.TestCase):
    def test_render_and_redaction(self):
        files = [dict(path='/opt/msokc/env', perms='0600', content='MSOKC_SECRET=abc\nHF_TOKEN=hf_x\nMSOKC_PORT=8765\n'),
                 dict(path='/opt/msokc/b', perms='0600', content='QUJD', b64=True)]
        text = ps.render(files)
        self.assertTrue(text.startswith('#cloud-config\nwrite_files:\n'))
        self.assertIn('    encoding: b64', text)
        self.assertIn('runcmd:', text)
        shown = ps.render(files, redact=True)
        self.assertNotIn('hf_x', shown)
        self.assertNotIn('abc', shown)
        self.assertIn('MSOKC_PORT=8765', shown)


class SmallChecks(unittest.TestCase):
    def test_credit_from_takes_the_option_then_the_variable(self):
        a = type('A', (), dict(credit=None))()
        self.assertIsNone(ps.credit_from(a, 'X_CREDIT'))
        with mock.patch.dict(os.environ, {'X_CREDIT': '12.5'}):
            self.assertEqual(ps.credit_from(a, 'X_CREDIT'), 12.5)
            a.credit = 3.0
            self.assertEqual(ps.credit_from(a, 'X_CREDIT'), 3.0)
        for bad in ('abc', '-1', 'nan', 'inf'):
            with mock.patch.dict(os.environ, {'X_CREDIT': bad}), self.assertRaises(batch_pod.Refused):
                ps.credit_from(type('A', (), dict(credit=None))(), 'X_CREDIT')

    def test_files_holding_a_secret_or_a_marker_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'a.txt').write_text('fine')
            (root / 'b.txt').write_text('token SECRETVALUE12345 here')
            (root / 'c.txt').write_text('AWS_SECRET_ACCESS_KEY=')
            ps.check_secret_values(root, ['a.txt'], ('SECRETVALUE12345',), (b'AWS_SECRET_ACCESS_KEY',))
            with self.assertRaises(batch_pod.Refused):
                ps.check_secret_values(root, ['b.txt'], ('SECRETVALUE12345',))
            with self.assertRaises(batch_pod.Refused):
                ps.check_secret_values(root, ['c.txt'], (), (b'AWS_SECRET_ACCESS_KEY',))
            ps.check_secret_values(root, ['b.txt'], ('short',))  # values of 8 bytes or fewer are not checked

    def test_sync_defaults(self):
        self.assertEqual(ps.sync_every_for(None, 75), 120)
        self.assertEqual(ps.sync_every_for(None, 20), 0)
        self.assertEqual(ps.sync_every_for(0, 75), 0)
        self.assertIn('files over 64 MB wait for the final download', ps.protection_text(120, 64))

    def test_print_calls_shows_bodies_and_notes(self):
        out = io.StringIO()
        with mock.patch('sys.stdout', out):
            ps.print_calls([('POST', 'https://x/y', {'a': 1}), ('GET', 'https://x/z', 'a note'), ('GET', 'https://x/w', None)])
        text = out.getvalue()
        self.assertIn('1. POST   https://x/y', text)
        self.assertIn('"a": 1', text)
        self.assertIn('(a note)', text)


class GuardHelperTests(unittest.TestCase):
    def test_guard_pids_finds_only_guards_of_that_tool_and_instance(self):
        listing = ('  101 python3 tools/gpu/aws_pod.py guard --instance-id i-0abc1 --region r\n'
                   '  102 python3 tools/gpu/aws_pod.py guard --instance-id i-0abc2 --region r\n'
                   '  103 python3 tools/gpu/nebius_pod.py guard --instance-id i-0abc1\n'
                   '  104 vim aws_pod.py --instance-id i-0abc1\n')
        with mock.patch.object(ps.subprocess, 'run', return_value=type('R', (), dict(stdout=listing))()):
            self.assertEqual(ps.guard_pids('aws_pod.py', 'i-0abc1'), [101])
            self.assertEqual(ps.guard_pids('nebius_pod.py', 'i-0abc1'), [103])

    def test_retire_guards_stops_the_child_and_signals_strays(self):
        class Child:
            terminated = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0
        child, killed = Child(), []
        with mock.patch.object(ps, 'guard_pids', lambda name, ident: [555]), mock.patch.object(ps.os, 'kill', lambda pid, sig: killed.append((pid, sig))):
            ps.retire_guards('aws_pod.py', 'i-0abc1', child)
        self.assertTrue(child.terminated)
        self.assertEqual(killed, [(555, signal.SIGTERM)])

    def test_arm_guard_waits_for_the_evidence_of_its_own_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = Path(tmp)
            script = records / 'fake_guard.py'
            script.write_text('import json, os, sys\nargs = sys.argv\nevidence = args[args.index("--evidence") + 1]\n'
                              'iid = args[args.index("--instance-id") + 1]\n'
                              'open(evidence, "w").write(json.dumps({"state": "armed", "instance_id": iid, "pid": os.getpid()}))\n'
                              'import time; time.sleep(30)\n')
            guard = ps.arm_guard(script, 'i-0abc1', records, ['--region', 'r'])
            try:
                self.assertIsNone(guard.poll())
                self.assertEqual(json.loads((records / 'guard.json').read_text())['pid'], guard.pid)
            finally:
                guard.kill()
                guard.wait()


class LoopTests(unittest.TestCase):
    """The shared loops against a scripted cloud (the two tools test them against their fakes as well)."""

    def test_wait_for_tunnel_gives_up_at_the_deadline_and_names_the_bound(self):
        class Cloud(ps.Cloud):
            poll, api_every, log_every, start_limit = 0.01, 0.01, 0.01, 1000

            def check_alive(self, instance_id):
                return {}

            def tunnel_lines(self, since):
                return ''
        with mock.patch.object(ps, 'say', lambda t: None), mock.patch.object(ps.time, 'sleep', lambda s: REAL_SLEEP(0.001)):
            with self.assertRaises(RuntimeError) as caught:
                ps.wait_for_tunnel(Cloud(), 'i-1', 'ab' * 32, time.time() - 1, 0)
        self.assertIn('deadline came before the runner answered', str(caught.exception))
        with mock.patch.object(ps, 'say', lambda t: None), mock.patch.object(ps.time, 'sleep', lambda s: REAL_SLEEP(0.001)):
            Cloud.start_limit = 0.05
            with self.assertRaises(RuntimeError) as caught:
                ps.wait_for_tunnel(Cloud(), 'i-1', 'ab' * 32, time.time() + 60, 0)
        self.assertIn('did not answer within', str(caught.exception))

    def test_a_log_read_error_is_one_line_and_the_wait_goes_on(self):
        said = []

        class Cloud(ps.Cloud):
            poll, api_every, log_every, start_limit = 0.01, 0.01, 0.01, 0.2

            def check_alive(self, instance_id):
                return {}

            def tunnel_lines(self, since):
                raise RuntimeError('console unreadable')
        with mock.patch.object(ps, 'say', said.append), mock.patch.object(ps.time, 'sleep', lambda s: REAL_SLEEP(0.001)):
            with self.assertRaises(RuntimeError):
                ps.wait_for_tunnel(Cloud(), 'i-1', 'ab' * 32, time.time() + 60, 0)
        self.assertTrue(any(l.startswith('serial log read failed: console unreadable') for l in said))


if __name__ == '__main__':
    unittest.main()
