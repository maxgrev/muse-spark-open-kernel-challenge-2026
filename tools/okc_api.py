#!/usr/bin/env python3
"""Client for the judge's HTTP API, for machines without the okc binary (it now runs on macOS and Linux:
curl -fsSL https://openkernelchallenge.dev/install.sh | sh).

Needs OKC_TOKEN in the environment; on the Mac, `okc api token` prints it. Never write the token to a file or a commit.

  okc_api.py problems                 today's checks and scored runs left, per board
  okc_api.py check FILE [--no-wait]   post FILE as a check run, off the board, and wait for the result
  okc_api.py status JOB [--wait]      show a run, and save its logs under --out when it has them
  okc_api.py jobs                     recent runs
  okc_api.py board [PROBLEM]          overall board, or one problem's board
  okc_api.py scored FILE              a scored run on the public board; see below
  okc_api.py me                       the account: rules accepted?, serving priority tier
  okc_api.py serve                    the serving track: base, rules, flags, ladder, today's limits
  okc_api.py serve-check PATCH [--users 1|4|16|32] [--flags FLAGS.json] [--no-wait]
                                      an unscored serving run at one load (about 25 minutes)
  okc_api.py serve-scored PATCH [--flags FLAGS.json]   a scored serving run at every load; see below
  okc_api.py serve-board              the serving board (private until the track ends)
  okc_api.py serve-notes JOB FILE [--dry-run] [--out DIR]
                                      set or replace the Markdown notes of a serving run (POST /jobs/JOB/notes,
                                      body {"notes": "<text>"}); at most 65,536 bytes; --dry-run prints the exact body
                                      and sends nothing; JOB --remove sends "" and takes the notes off
  okc_api.py serve-notes-get JOB [--out DIR]   read a run's notes (GET /jobs/JOB/notes)
  serve-check and serve-scored take --notes FILE: the same Markdown, sent as "notes" in the submission body.

The first line of FILE must be `# okc: problem=<board>`. PATCH is a git diff against the base GET /serving names;
FLAGS.json is {"--name": "value" | "" | null} ("" adds a switch, null drops one of the judge's flags).
`scored` and `serve-scored` put a run on a board, so use them only for a file the user named in chat. This client has
no withdraw command on purpose: a withdraw is permanent, and only the user decides it.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

BASE = 'https://openkernelchallenge.dev/api/v1'
ENDED = {'done', 'failed', 'rejected', 'duplicate'}


def call(method, path, body=None):
    token = os.environ.get('OKC_TOKEN')
    if not token:
        sys.exit('OKC_TOKEN is not set. Add it to the environment; `okc api token` on the Mac prints it.')
    request = urllib.request.Request(BASE + path, method=method, headers={
        'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json', 'User-Agent': 'msokc-okc-api/1'})
    if body is not None:
        request.data = json.dumps(body).encode()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        sys.exit('%s %s: HTTP %d: %s' % (method, path, error.code, error.read().decode(errors='replace')[:2000]))
    except urllib.error.URLError as error:
        sys.exit('%s %s: cannot reach the judge (%s). Check that the network settings allow openkernelchallenge.dev.'
                 % (method, path, error.reason))


def call_raw(method, path, body=None):
    """Like call(), but returns (HTTP status, reply bytes); errors exit with the status and the reply, never the header."""
    token = os.environ.get('OKC_TOKEN')
    if not token:
        sys.exit('OKC_TOKEN is not set. Add it to the environment; `okc api token` on the Mac prints it.')
    request = urllib.request.Request(BASE + path, method=method, headers={
        'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json', 'User-Agent': 'msokc-okc-api/1'})
    if body is not None:
        request.data = json.dumps(body).encode()
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        sys.exit('%s %s: HTTP %d: %s' % (method, path, error.code, error.read().decode(errors='replace')[:2000]))
    except urllib.error.URLError as error:
        sys.exit('%s %s: cannot reach the judge (%s). Check that the network settings allow openkernelchallenge.dev.'
                 % (method, path, error.reason))


NOTES_MAX = 65536
SECRET_SHAPES = [
    re.compile(r'(?i)(key|token|secret)[^A-Za-z0-9\n]{0,6}[0-9a-f]{32,}'),
    re.compile(r'(?i)(key|token|secret)[^A-Za-z0-9\n]{0,6}[A-Za-z0-9+/_-]{32,}={0,2}'),
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
]


def notes_text(path, remove=False):
    """Read a notes file as UTF-8 and refuse empty, oversize or secret-looking text; --remove gives ""."""
    if remove:
        return ''
    if not path:
        sys.exit('notes: a FILE is needed (or --remove)')
    data = pathlib.Path(path).read_bytes()
    if not data.strip():
        sys.exit('%s: the notes are empty; use --remove to take notes off a run' % path)
    if len(data) > NOTES_MAX:
        sys.exit('%s: %d bytes is over the %d-byte notes limit; nothing sent' % (path, len(data), NOTES_MAX))
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        sys.exit('%s: the notes must be UTF-8 text; nothing sent' % path)
    token = os.environ.get('OKC_TOKEN')
    if (token and token in text) or any(shape.search(text) for shape in SECRET_SHAPES):
        sys.exit('%s: the text holds something that looks like a key or token; nothing sent' % path)
    return text


def problem_of(path):
    first = pathlib.Path(path).read_text().split('\n', 1)[0]
    match = re.fullmatch(r'#\s*okc:\s*problem=(\w+)\s*', first)
    if not match:
        sys.exit('%s: first line must be `# okc: problem=<board>`' % path)
    return match.group(1)


def wait(job):
    misses = 0
    while True:
        try:
            result = call('GET', '/jobs/' + job)
            misses = 0
        except SystemExit as error:  # call() exits on HTTP and network errors; one poll may fail without the run failing
            misses += 1
            if misses > 15:
                raise
            print('%s: poll failed (%s); trying again in 30 s' % (job, error), file=sys.stderr, flush=True)
            time.sleep(30)
            continue
        if result.get('status') in ENDED:
            return result
        print('%s %s' % (job, result.get('status')), file=sys.stderr, flush=True)
        time.sleep(20)


def save(result, out, name):
    """Write the run's JSON, and each long text field in it, as <name>.<job>.* under out."""
    job = result.get('id') or result.get('job_id') or 'job'
    folder = pathlib.Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ('%s.%s.json' % (name, job))).write_text(json.dumps(result, indent=1))
    found = {}

    def walk(value, trail):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, trail + [key])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, trail + [str(index)])
        elif isinstance(value, str) and len(value) > 400:
            found['_'.join(trail)] = value

    walk(result, [])
    for key, text in found.items():
        (folder / ('%s.%s.%s.txt' % (name, job, key))).write_text(text)
    return sorted(found)


def show(result, out, name):
    brief = {k: v for k, v in result.items() if not (isinstance(v, str) and len(v) > 400) and k != 'result'}
    print(json.dumps(brief, indent=1)[:4000])
    inner = result.get('result')
    if isinstance(inner, dict):
        print(json.dumps({k: v for k, v in inner.items() if not isinstance(v, (dict, list, str)) or (isinstance(v, str) and len(v) < 200)}, indent=1)[:4000])
    print('saved long fields:', save(result, out, name))


def serving_body(patch_path, mode, users=None, flags_path=None, notes_path=None):
    """The POST /serving/submissions body; runs our rule gate first, since a 422 wastes a turn."""
    harness = pathlib.Path(__file__).resolve().parents[1] / 'serving' / 'harness'
    sys.path.insert(0, str(harness))
    import rule_gate  # serving/harness/rule_gate.py
    data = pathlib.Path(patch_path).read_bytes()
    rules, source = rule_gate.load_rules()
    fails = rule_gate.check_diff(data, rules)
    for f, n, msg in fails:
        print('FAIL %s:%d: %s' % (f, n, msg), file=sys.stderr)
    if fails:
        sys.exit('the patch fails the rule gate (%s); nothing sent' % source)
    serving = call('GET', '/serving')
    body = {'patch': data.decode(), 'mode': mode, 'base': serving['base']['commit']}
    if mode == 'check':
        body['users'] = int(users or 16)
    if flags_path:
        flags = json.loads(pathlib.Path(flags_path).read_text())
        if not isinstance(flags, dict):
            sys.exit('%s must be a JSON object of flag -> value, "" or null' % flags_path)
        body['flags'] = flags
    if notes_path:
        body['notes'] = notes_text(notes_path)
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['problems', 'check', 'scored', 'status', 'jobs', 'board', 'me', 'serve',
                                            'serve-check', 'serve-scored', 'serve-board', 'serve-notes', 'serve-notes-get'])
    parser.add_argument('target', nargs='?')
    parser.add_argument('notes_file', nargs='?', help='serve-notes: the Markdown file')
    parser.add_argument('--dry-run', action='store_true', help='serve-notes: print the request, send nothing')
    parser.add_argument('--remove', action='store_true', help='serve-notes: send "" to take the notes off')
    parser.add_argument('--notes', help='serve-check, serve-scored: a Markdown notes file sent with the submission')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--no-wait', action='store_true')
    parser.add_argument('--out', default=None, help='folder for logs; default profiles/ beside FILE, or ./profiles')
    parser.add_argument('--users', type=int, choices=[1, 4, 16, 32], help='serve-check: the load to run (default 16)')
    parser.add_argument('--flags', help='serve-check, serve-scored: JSON launch flags')
    args = parser.parse_args()

    if args.command == 'problems':
        problems = call('GET', '/problems')
        for problem in problems if isinstance(problems, list) else problems.get('problems', []):
            limits = problem.get('limits') or {}
            print(problem.get('name'), 'checks left', (limits.get('checks') or {}).get('left'),
                  'scored left', (limits.get('scored') or {}).get('left'))
    elif args.command in ('check', 'scored'):
        body = {'code': pathlib.Path(args.target).read_text()}
        if args.command == 'check':
            body['mode'] = 'check'
        job = call('POST', '/problems/%s/submissions' % problem_of(args.target), body)
        print(json.dumps(job)[:1000], flush=True)
        job_id = job.get('id') or job.get('job_id')
        if job_id and not args.no_wait:
            stem = pathlib.Path(args.target).stem
            show(wait(job_id), args.out or str(pathlib.Path(args.target).parent / 'profiles'), stem)
    elif args.command == 'status':
        result = wait(args.target) if args.wait else call('GET', '/jobs/' + args.target)
        show(result, args.out or 'profiles', 'job')
    elif args.command == 'jobs':
        print(json.dumps(call('GET', '/jobs'), indent=1)[:12000])
    elif args.command == 'me':
        print(json.dumps(call('GET', '/me'), indent=1)[:4000])
    elif args.command == 'serve':
        print(json.dumps(call('GET', '/serving'), indent=1)[:12000])
    elif args.command == 'serve-board':
        print(json.dumps(call('GET', '/serving/leaderboard'), indent=1)[:12000])
    elif args.command == 'serve-notes':
        if not args.target:
            sys.exit('serve-notes JOB FILE [--dry-run] [--out DIR] [--remove]')
        text = notes_text(args.notes_file, args.remove)
        body, path = {'notes': text}, '/jobs/%s/notes' % args.target
        raw = text.encode('utf-8')
        sha = hashlib.sha256(raw).hexdigest()
        if args.dry_run:
            print('POST %s%s\nnotes: %d bytes, sha256 %s\nbody: %s' % (BASE, path, len(raw), sha, json.dumps(body)))
        else:
            status, reply = call_raw('POST', path, body)
            print('HTTP %d\nnotes sent: %d bytes, sha256 %s\nreply: %s' % (status, len(raw), sha, reply.decode(errors='replace')[:4000]))
            if args.out:
                folder = pathlib.Path(args.out)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / ('notes-reply.%s.txt' % args.target)).write_bytes(reply)
                (folder / ('notes-sent.%s.md' % args.target)).write_bytes(raw)
    elif args.command == 'serve-notes-get':
        if not args.target:
            sys.exit('serve-notes-get JOB [--out DIR]')
        status, reply = call_raw('GET', '/jobs/%s/notes' % args.target)
        text = reply.decode(errors='replace')
        try:  # the reply may be JSON ({"notes": ...}) or the Markdown itself
            parsed = json.loads(text)
            if isinstance(parsed, dict) and isinstance(parsed.get('notes'), str):
                text = parsed['notes']
            elif isinstance(parsed, str):
                text = parsed
        except ValueError:
            pass
        raw = text.encode('utf-8')
        print('HTTP %d\nnotes: %d bytes, sha256 %s' % (status, len(raw), hashlib.sha256(raw).hexdigest()))
        if args.out:
            folder = pathlib.Path(args.out)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / ('notes.%s.md' % args.target)).write_bytes(raw)
    elif args.command in ('serve-check', 'serve-scored'):
        mode = 'check' if args.command == 'serve-check' else 'run'
        job = call('POST', '/serving/submissions', serving_body(args.target, mode, args.users, args.flags, args.notes))
        print(json.dumps(job)[:1000], flush=True)
        job_id = job.get('id') or job.get('job_id')
        if job_id and not args.no_wait:
            show(wait(job_id), args.out or str(pathlib.Path(args.target).parent / 'runs'), pathlib.Path(args.target).stem)
    else:
        print(json.dumps(call('GET', '/leaderboard/' + args.target if args.target else '/leaderboard'), indent=1)[:12000])


if __name__ == '__main__':
    main()
