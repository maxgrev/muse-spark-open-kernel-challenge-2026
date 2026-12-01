#!/usr/bin/env python3
"""Tests for the notes calls of okc_api.py, with urlopen faked: nothing reaches the network."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import okc_api  # noqa: E402

TOKEN = 'fake-token-for-tests-0123456789'


class Reply:
    def __init__(self, data=b'{"ok": true}', status=200):
        self.data, self.status = data, status

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Fake:
    def __init__(self, reply=None):
        self.requests, self.reply = [], reply or Reply()

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        if request.full_url.endswith('/serving'):
            return Reply(b'{"base": {"commit": "abc"}}')
        return self.reply


def run(argv, fake, env=True):
    out, err = io.StringIO(), io.StringIO()
    environ = {'OKC_TOKEN': TOKEN} if env else {}
    code = 0
    with mock.patch.dict(os.environ, environ, clear=True), mock.patch('urllib.request.urlopen', fake), \
            mock.patch.object(sys, 'argv', ['okc_api.py'] + argv), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            okc_api.main()
        except SystemExit as e:
            code = e.code or 0
            if isinstance(code, str):
                err.write(code)
                code = 1
    return code, out.getvalue(), err.getvalue()


class NotesTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = pathlib.Path(self.dir.name)

    def notes(self, text, name='n.md'):
        p = self.d / name
        p.write_bytes(text if isinstance(text, bytes) else text.encode())
        return str(p)

    def test_set_and_replace(self):
        for _ in range(2):  # set and replace are the same call
            fake = Fake()
            code, out, err = run(['serve-notes', 'job1', self.notes('# Patch\nhello')], fake)
            self.assertEqual(code, 0)
            r = fake.requests[0]
            self.assertEqual((r.get_method(), r.full_url), ('POST', okc_api.BASE + '/jobs/job1/notes'))
            self.assertEqual(r.data, json.dumps({'notes': '# Patch\nhello'}).encode())
            self.assertIn('HTTP 200', out)

    def test_remove_sends_empty_text(self):
        fake = Fake()
        code, out, err = run(['serve-notes', 'job1', '--remove'], fake)
        self.assertEqual(code, 0)
        self.assertEqual(fake.requests[0].data, b'{"notes": ""}')

    def test_empty_refused(self):
        fake = Fake()
        code, out, err = run(['serve-notes', 'job1', self.notes('  \n')], fake)
        self.assertNotEqual(code, 0)
        self.assertEqual(fake.requests, [])

    def test_size_limit(self):
        fake = Fake()
        code, _, err = run(['serve-notes', 'j', self.notes(b'a' * 65537)], fake)
        self.assertNotEqual(code, 0)
        self.assertIn('over the 65536', err)
        self.assertEqual(fake.requests, [])
        code, _, _ = run(['serve-notes', 'j', self.notes(b'a ' * 32768)], fake)  # exactly 65,536 bytes
        self.assertEqual(code, 0)

    def test_secret_refused(self):
        for bad in ['api key: ' + 'a1' * 20, 'token=' + 'Ab9' * 12, 'x ' + TOKEN, '-----BEGIN PRIVATE KEY-----']:
            fake = Fake()
            code, _, err = run(['serve-notes', 'j', self.notes(bad)], fake)
            self.assertNotEqual(code, 0, bad)
            self.assertEqual(fake.requests, [])
            self.assertNotIn(TOKEN, err)

    def test_dry_run_sends_nothing_and_needs_no_token(self):
        fake = Fake()
        code, out, err = run(['serve-notes', 'j', self.notes('hi'), '--dry-run'], fake, env=False)
        self.assertEqual(code, 0)
        self.assertEqual(fake.requests, [])
        self.assertIn('POST ' + okc_api.BASE + '/jobs/j/notes', out)
        self.assertIn('2 bytes', out)
        self.assertIn('body: {"notes": "hi"}', out)
        self.assertIn('sha256 8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4', out)

    def test_no_auth_value_printed(self):
        fake = Fake(Reply(b'{"notes": "x"}'))
        out_all = ''
        for argv in (['serve-notes', 'j', self.notes('hi')], ['serve-notes-get', 'j'],
                     ['serve-notes', 'j', self.notes('hi'), '--dry-run']):
            _, out, err = run(argv, fake)
            out_all += out + err
        self.assertNotIn(TOKEN, out_all)
        self.assertNotIn('Bearer', out_all)

    def test_http_error_hides_auth(self):
        import urllib.error

        def boom(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 422, 'bad', {}, io.BytesIO(b'refused'))
        code, out, err = run(['serve-notes', 'j', self.notes('hi')], boom)
        self.assertNotEqual(code, 0)
        self.assertIn('HTTP 422', err)
        self.assertNotIn(TOKEN, err)

    def test_out_saves_reply_and_copy(self):
        fake = Fake(Reply(b'{"saved": true}'))
        run(['serve-notes', 'j', self.notes('hi'), '--out', str(self.d / 'o')], fake)
        self.assertEqual((self.d / 'o' / 'notes-sent.j.md').read_text(), 'hi')
        self.assertEqual((self.d / 'o' / 'notes-reply.j.txt').read_text(), '{"saved": true}')

    def test_get(self):
        for data in (b'{"notes": "abc"}', b'abc'):
            fake = Fake(Reply(data))
            code, out, _ = run(['serve-notes-get', 'j', '--out', str(self.d / 'g')], fake)
            r = fake.requests[0]
            self.assertEqual((r.get_method(), r.full_url, r.data), ('GET', okc_api.BASE + '/jobs/j/notes', None))
            self.assertIn('3 bytes', out)
            self.assertEqual((self.d / 'g' / 'notes.j.md').read_text(), 'abc')


class SubmitTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = pathlib.Path(self.dir.name)
        self.patch = self.d / 'p.diff'
        self.patch.write_text('')
        gate = mock.MagicMock()
        gate.load_rules.return_value = ({}, 'test')
        gate.check_diff.return_value = []
        p = mock.patch.dict(sys.modules, {'rule_gate': gate})
        p.start()
        self.addCleanup(p.stop)

    def body(self, extra=()):
        fake = Fake(Reply(b'{}'))
        run(['serve-check', str(self.patch), '--users', '4', '--no-wait'] + list(extra), fake)
        return [r for r in fake.requests if r.get_method() == 'POST'][0].data

    def test_unchanged_without_flag(self):
        expected = json.dumps({'patch': '', 'mode': 'check', 'base': 'abc', 'users': 4}).encode()
        self.assertEqual(self.body(), expected)

    def test_notes_added_last(self):
        n = self.d / 'n.md'
        n.write_text('why')
        got = json.loads(self.body(['--notes', str(n)]))
        self.assertEqual(got['notes'], 'why')
        self.assertEqual({k: v for k, v in got.items() if k != 'notes'},
                         {'patch': '', 'mode': 'check', 'base': 'abc', 'users': 4})

    def test_notes_checks_apply_to_submit(self):
        n = self.d / 'n.md'
        n.write_bytes(b'a' * 70000)
        fake = Fake(Reply(b'{}'))
        code, _, _ = run(['serve-check', str(self.patch), '--notes', str(n), '--no-wait'], fake)
        self.assertNotEqual(code, 0)
        self.assertEqual([r for r in fake.requests if r.get_method() == 'POST'], [])


if __name__ == '__main__':
    unittest.main()
