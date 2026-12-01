"""Submit a job to a queue pod and wait for it: for lane agents. Needs no provider key; it cannot create, extend
or destroy a pod (queue_pod.py, the operator's tool, does that).

  python3 tools/gpu/pod_queue.py submit --pod NAME --cmd '...' --minutes M --out DIR
          [--path P ...] [--upload FILE ...] [--upload-ignored results/lab-inputs/F ...] [--keep-sglang] [--who TEXT]
  python3 tools/gpu/pod_queue.py fetch --pod NAME --job ID --out DIR
  python3 tools/gpu/pod_queue.py list --pod NAME
  python3 tools/gpu/pod_queue.py status --pod NAME [--job ID]

`submit` bundles the repo files under each --path (none by default), sends the bundle and the uploads through the
pod's tunnel in pieces, queues the job, waits for it to end, downloads every output file to DIR with SHA-256
checks, and prints the job's exit code and DIR. Jobs run one at a time in the order they were queued, each with
its own limit of M minutes. The pod refuses a job that would end past its deadline after every job ahead of it.

`fetch` downloads the files of a finished job whose `submit` died (a restart of this machine kills the process that
waits), with the same checks as `submit`: a new or empty DIR, every file's SHA-256, queue_job.json in DIR. It
refuses a job that has not ended. `list` marks each ended job whose files nobody has read to the end as
NOT FETCHED (the pod keeps count; a pod without the count shows a dash). The pod's files go with the pod at its
deadline, so fetch before then.

On the pod: the command runs with bash from the bundle's root; results go to $JOB_OUT (job.log there holds the
command's output); $KEEP (/workspace/keep) lives as long as the pod, for what later jobs reuse (weights, built
kernels, a patched SGLang tree); /sgl-workspace/sglang starts as the image ships it unless --keep-sglang.

The pod's address and secret come from ~/.msokc-queue/NAME/pod.json, which queue_pod.py writes owner-only.

Exit codes: 0 the job exited 0 and every file checked out; 1 the job failed, timed out or was killed, or a file
did not check out; 2 refused before the job ran (`fetch`: the job has not ended, or the pod has none such);
3 lost the pod.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import batch_pod as bp
from batch_pod import Refused, mask, say
from batch_runner import safe_relpath
import lab_inputs

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
NAME = re.compile(r'[a-z0-9][a-z0-9-]{0,31}\Z')
TERMINAL = ('done', 'failed', 'timeout', 'killed', 'error', 'refused')
PIECE = 8 << 20  # bytes per PUT or ranged GET: far inside the tunnel's 100-second and 100 MB limits
TRIES = 20
POLL_SECONDS = 5
MIN_MINUTES, MAX_MINUTES = 0.5, 240  # as queue_runner
LOST_LIMIT = 10 * 60
RECORD = 'queue_job.json'
JOB_ID = re.compile(r'j[0-9]{4}\Z')
USER_AGENT = 'msokc-pod-queue/1'


def home():
    return Path(os.environ.get('MSOKC_QUEUE_HOME') or Path.home() / '.msokc-queue')


def load(name):
    """The pod's record: url, secret, instance id, deadline. Refused if missing or not owner-only."""
    if not NAME.fullmatch(name or ''):
        raise Refused('A pod name is up to 32 lowercase letters, digits and hyphens')
    path = home() / name / 'pod.json'
    try:
        info = path.stat()
    except OSError:
        raise Refused('No queue pod named %s is up (no %s)' % (name, path)) from None
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise Refused('%s must be a regular file owned by you and readable by you alone' % path)
    pod = json.loads(path.read_text())
    if not re.fullmatch(r'[0-9a-f]{64}', str(pod.get('secret'))) or not str(pod.get('url', '')).startswith(
            ('https://', 'http://127.0.0.1:')):
        raise Refused('%s is damaged' % path)
    if pod['secret'] not in bp.SECRETS:
        bp.SECRETS.append(pod['secret'])
    return pod


class Pod:
    """HTTP to one queue pod through its tunnel; re-reads pod.json when the tunnel stops answering."""

    def __init__(self, name):
        self.name = name
        self.pod = load(name)

    def reload(self):
        try:
            self.pod = load(self.name)
            return True
        except (Refused, ValueError, OSError):
            return False

    def call(self, method, path, data=None, headers=None, timeout=90, limit=PIECE + (1 << 20)):
        """(answered, status, body bytes). answered is False when the runner did not reply at all."""
        request = urllib.request.Request(self.pod['url'] + path, data=data, method=method, headers=dict(
            {'X-Job-Secret': self.pod['secret'], 'User-Agent': USER_AGENT}, **(headers or {})))
        try:
            response = bp.OPENER.open(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            response = error
        except (urllib.error.URLError, OSError, ValueError):
            return False, None, b''
        try:
            body = response.read(limit + 1) if getattr(response, 'fp', None) else b''
            answered = (response.headers or {}).get('X-Batch-Runner') == '1'
            code = response.getcode()
        except (OSError, ValueError, AttributeError):
            return False, None, b''
        finally:
            try:
                response.close()
            except Exception:
                pass
        return answered, code, body if len(body) <= limit else b''

    def json(self, method, path, payload=None, timeout=90):
        """(status, reply) once the runner answers; retries, following a moved tunnel, until LOST_LIMIT."""
        data = None if payload is None else json.dumps(payload).encode()
        headers = {'Content-Type': 'application/json'} if data is not None else None
        lost = time.monotonic()
        while True:
            answered, code, body = self.call(method, path, data, headers, timeout)
            if answered:
                try:
                    reply = json.loads(body or b'{}')
                except ValueError:
                    reply = {}
                return code, reply if isinstance(reply, dict) else {}
            self.check_deadline()
            if time.monotonic() - lost > LOST_LIMIT:
                raise LostPod('the pod has not answered for %d minutes' % (LOST_LIMIT // 60))
            time.sleep(POLL_SECONDS)
            self.reload()

    def check_deadline(self):
        if time.time() > float(self.pod.get('deadline_epoch', 0)) + 60:
            raise LostPod('the pod\'s deadline has passed')


class LostPod(RuntimeError):
    pass


def default_who():
    return os.environ.get('MSOKC_WHO') or 'pid %d on %s' % (os.getpid(), socket.gethostname())


def send_file(pod, job_id, name, data):
    """PUT DATA as file NAME of the job, in pieces, resuming where the pod says it stands."""
    quoted = urllib.parse.quote(name)
    offset = 0
    for _ in range(TRIES * max(1, len(data) // PIECE + 1)):
        if offset >= len(data):
            return
        piece = data[offset:offset + PIECE]
        code, reply = put_piece(pod, job_id, quoted, offset, piece)
        if code == 200:
            offset = reply.get('got', offset + len(piece))
            continue
        if code in (409, 400) and isinstance(reply.get('got'), int):
            offset = reply['got']  # an earlier try landed, or the pod wants the file again
            if 'job is' in str(reply.get('error')):
                raise Refused('The pod refused %s: %s' % (name, reply.get('error')))
            continue
        raise RuntimeError('The pod refused %s: %s %s' % (name, code, reply.get('error')))
    raise RuntimeError('%s did not land' % name)


def put_piece(pod, job_id, quoted, offset, piece):
    lost = time.monotonic()
    while True:
        answered, code, body = pod.call('PUT', '/jobs/%s/data/%s?offset=%d' % (job_id, quoted, offset), piece,
                                        {'Content-Type': 'application/octet-stream'})
        if answered:
            try:
                return code, json.loads(body or b'{}')
            except ValueError:
                return code, {}
        pod.check_deadline()
        if time.monotonic() - lost > LOST_LIMIT:
            raise LostPod('the pod has not answered for %d minutes' % (LOST_LIMIT // 60))
        time.sleep(POLL_SECONDS)
        pod.reload()


def fetch(pod, job_id, rel, size, digest, dest):
    """Copy one output file in ranges; True if its size and SHA-256 match."""
    part = dest.with_name(dest.name + '.part')
    sha = hashlib.sha256()
    quoted = urllib.parse.quote(rel)
    with part.open('wb') as f:
        offset = 0
        while offset < size:
            end = min(size, offset + PIECE) - 1
            for _ in range(TRIES):
                answered, code, body = pod.call('GET', '/jobs/%s/files/%s' % (job_id, quoted),
                                                headers={'Range': 'bytes=%d-%d' % (offset, end)}, limit=PIECE)
                if answered and code in (200, 206) and len(body) == end - offset + 1:
                    break
                pod.check_deadline()
                time.sleep(POLL_SECONDS)
                pod.reload()
            else:
                raise LostPod('could not download %s' % rel)
            f.write(body)
            sha.update(body)
            offset = end + 1
    if sha.hexdigest() != digest:
        return False
    os.replace(part, dest)
    return True


def download(pod, job_id, out):
    code, reply = pod.json('GET', '/jobs/%s/files' % job_id)
    if code != 200 or not isinstance(reply.get('files'), list):
        raise RuntimeError('The pod did not list the job\'s files (HTTP %s)' % code)
    saved = []
    for item in reply['files']:
        item = item if isinstance(item, dict) else {}
        rel, size, digest = safe_relpath(item.get('path')), item.get('size'), item.get('sha256')
        if rel is None or rel == RECORD or not isinstance(size, int) or size < 0 or not isinstance(digest, str):
            say('skipping a listed file with a bad name or size: %r' % (item.get('path'),))
            continue
        dest = out.joinpath(*rel.split('/'))
        if out.resolve() not in dest.resolve().parents:
            say('skipping %r: it would land outside %s' % (rel, out))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        ok = fetch(pod, job_id, rel, size, digest, dest)
        if not ok:
            part = dest.with_name(dest.name + '.part')
            if part.exists():
                os.replace(part, dest)
            say('WARNING: %s did not match its SHA-256; kept the copy as it came' % rel)
        saved.append(dict(path=rel, size=size, sha256=digest, verified=ok))
    return saved


def cmd_submit(a):
    if not MIN_MINUTES <= a.minutes <= MAX_MINUTES:
        raise Refused('--minutes must be between %g and %g' % (MIN_MINUTES, MAX_MINUTES))
    if not a.cmd.strip() or len(a.cmd) > 8000 or '\x00' in a.cmd:
        raise Refused('--cmd must be a non-empty command under 8,000 characters')
    out = Path(a.out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)
    pod = Pod(a.pod)
    files = bp.repo_files(REPO, a.path) if a.path else []
    bp.check_secrets(REPO, files)
    bundle, digest = bp.build_bundle(REPO, files)
    uploads = []
    if a.upload:
        sent = bp.repo_files(REPO, a.upload)
        bp.check_secrets(REPO, sent)
        uploads += [(rel, (REPO / rel).read_bytes()) for rel in sent]
    ignored = lab_inputs.pick(REPO, a.upload_ignored) if a.upload_ignored else []
    uploads += [(rel, data) for rel, data, _ in ignored]
    names = [rel for rel, _ in uploads]
    twice = sorted({n for n in names if names.count(n) > 1} | (set(names) & set(files)))
    if twice:
        raise Refused('Named twice: %s' % ', '.join(twice))
    spec = dict(who=a.who or default_who(), cmd=a.cmd, minutes=a.minutes, out=str(out), keep_sglang=a.keep_sglang,
                bundle=dict(size=len(bundle), sha256=digest),
                uploads=[dict(path=rel, size=len(data), sha256=hashlib.sha256(data).hexdigest())
                         for rel, data in uploads])
    code, reply = pod.json('PUT', '/jobs', spec)
    if code != 200 or not re.fullmatch(r'j[0-9]{4}', str(reply.get('id'))):
        raise Refused('The pod refused the job: %s' % (reply.get('error') or 'HTTP %s' % code))
    job_id = reply['id']
    say('job %s on %s: %d files in the bundle, %d uploads (%d bytes)' % (job_id, a.pod, len(files), len(uploads),
                                                                         sum(len(d) for _, d in uploads)))
    send_file(pod, job_id, 'bundle', bundle)
    for rel, data in uploads:
        if data:
            send_file(pod, job_id, 'upload/' + rel, data)
    code, reply = pod.json('PUT', '/jobs/%s/submit' % job_id)
    if code != 200:
        raise Refused('The pod refused job %s: %s' % (job_id, reply.get('error') or 'HTTP %s' % code))
    say('job %s queued at place %s' % (job_id, reply.get('position')))
    state = last_line = None
    while True:
        code, status = pod.json('GET', '/jobs/%s' % job_id)
        if code != 200:
            raise LostPod('the pod no longer knows job %s' % job_id)
        if status.get('state') != state or time.monotonic() - (last_line or 0) >= 60:
            state = status.get('state')
            tail = (status.get('log_tail') or '').strip().splitlines()
            say('job %s %s%s' % (job_id, state, (', ' + tail[-1][:160]) if tail and state == 'running' else ''))
            last_line = time.monotonic()
        if state in TERMINAL:
            break
        time.sleep(POLL_SECONDS)
    return collect(pod, a.pod, job_id, status, out,
                   dict(spec, ignored_uploads_sent=[r for r, _, _ in ignored]))


def collect(pod, pod_name, job_id, status, out, spec):
    """Download the ended job's files to OUT, write queue_job.json, say how it ended. Returns the exit code."""
    state = status.get('state')
    out.mkdir(parents=True, exist_ok=True)
    saved = [] if state == 'refused' else download(pod, job_id, out)
    record = dict(pod=pod_name, job=status, spec=spec, files=saved)
    (out / RECORD).write_text(mask(json.dumps(record, indent=2)) + '\n')
    print('job %s %s, exit code %s%s; %d files in %s' % (
        job_id, state, status.get('exit_code'), (' (%s)' % status['error']) if status.get('error') else '',
        len(saved), out))
    if state == 'refused':
        return 2
    if state == 'done' and status.get('exit_code') == 0 and all(f['verified'] for f in saved):
        return 0
    return 1


def cmd_fetch(a):
    if not JOB_ID.fullmatch(a.job):
        raise Refused('A job id is j and four digits')
    out = Path(a.out).absolute()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Refused('--out %s exists and is not empty' % out)
    pod = Pod(a.pod)
    code, status = pod.json('GET', '/jobs/%s' % a.job)
    if code == 404:
        raise Refused('Pod %s has no job %s' % (a.pod, a.job))
    if code != 200:
        raise RuntimeError('The pod did not give job %s (HTTP %s)' % (a.job, code))
    if status.get('state') not in TERMINAL:
        raise Refused('Job %s is %s: it has not ended' % (a.job, status.get('state')))
    say('fetching job %s (%s) from %s' % (a.job, status.get('state'), a.pod))
    return collect(pod, a.pod, a.job, status, out, None)


def cmd_list(a):
    pod = Pod(a.pod)
    code, reply = pod.json('GET', '/jobs')
    left = []
    for job in reply.get('jobs') or []:
        fetched = job.get('fetched')  # None: nothing to fetch yet, or a pod that cannot tell
        if fetched is False:
            left.append(job.get('id'))
        print('%-6s %-9s exit %-4s %7s s  %-11s %-24s %s' % (
            job.get('id'), job.get('state'), job.get('exit_code'), job.get('seconds'),
            {True: 'fetched', False: 'NOT FETCHED', None: '-'}[fetched], str(job.get('who'))[:24],
            str(job.get('cmd'))[:80]))
    if left:
        say('files nobody has fetched: %s; `pod_queue.py fetch --pod %s --job ID --out DIR` downloads them'
            % (', '.join(left), a.pod))
    return 0 if code == 200 else 3


def cmd_status(a):
    pod = Pod(a.pod)
    if a.job:
        code, reply = pod.json('GET', '/jobs/%s' % a.job)
    else:
        code, status = pod.json('GET', '/status')
        reply = dict(queue=status.get('queue'), gpus=status.get('gpus'), deadline_in_s=status.get('deadline_in_s'),
                     instance=pod.pod.get('instance_id'), deadline_utc=time.strftime(
                         '%H:%M', time.gmtime(float(pod.pod.get('deadline_epoch', 0)))))
    print(mask(json.dumps(reply, indent=2)))
    return 0 if code == 200 else 1


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('submit', help='queue one job, wait, download its files')
    s.add_argument('--pod', required=True)
    s.add_argument('--cmd', required=True)
    s.add_argument('--minutes', type=float, required=True, help='the job\'s own limit')
    s.add_argument('--out', required=True, help='new or empty local folder for the results')
    s.add_argument('--path', action='append', help='repo path to bundle (repeat); default none')
    s.add_argument('--upload', action='append', default=[], help='repo file sent beside the bundle (repeat)')
    s.add_argument('--upload-ignored', action='append', default=[], metavar='results/lab-inputs/FILE',
                   help='a git-ignored file under results/lab-inputs/ (repeat)')
    s.add_argument('--keep-sglang', action='store_true', help='start from the SGLang tree the last job left')
    s.add_argument('--who', help='for the queue log; default env MSOKC_WHO, else this process')
    f = sub.add_parser('fetch', help='download the files of a finished job, as submit does')
    f.add_argument('--pod', required=True)
    f.add_argument('--job', required=True)
    f.add_argument('--out', required=True, help='new or empty local folder for the files')
    for name in ('list', 'status'):
        q = sub.add_parser(name)
        q.add_argument('--pod', required=True)
        if name == 'status':
            q.add_argument('--job')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        return dict(submit=cmd_submit, fetch=cmd_fetch, list=cmd_list, status=cmd_status)[a.command](a)
    except Refused as error:
        print(mask(error), file=sys.stderr)
        return 2
    except LostPod as error:
        print('Lost the pod: %s' % mask(error), file=sys.stderr)
        return 3
    except RuntimeError as error:
        print(mask(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
