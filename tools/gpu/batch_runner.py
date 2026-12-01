"""On-pod runner for batch_pod.py: run one job, serve its results over HTTP, stop the pod at the deadline.

The pod's start command only decodes this file from env MSOKC_RUNNER and starts it. Standard library only.

1. It joins the bundle from env MSOKC_B0 .. MSOKC_B<MSOKC_PARTS - 1> (base64), checks its SHA-256 against
   MSOKC_SHA256 and extracts it under /workspace/job/src.
2. It runs the job (env MSOKC_CMD, base64) with bash in that folder. The job writes its results to $JOB_OUT
   (/workspace/job/out); its stdout and stderr go to $JOB_OUT/job.log. The job must end MSOKC_MARGIN seconds
   before the pod deadline, or the runner kills it.
3. From its first second until the pod stops, it serves read-only HTTP on MSOKC_PORT:
     GET /status         state, exit code, times, log tail, GPUs, RAM
     GET /files          each regular file under $JOB_OUT: path, size, SHA-256
     GET /files/<path>   one such file; one "Range: bytes=a-b" is honoured
   Each request must carry header X-Job-Secret equal to env MSOKC_SECRET. No request runs code.
   Only when env MSOKC_UPLOADS holds a byte budget above 0, two more routes take files the bundle could not carry
   (RunPod refuses a create request over 102,400 bytes):
     PUT /upload/<path>  one new file under the extracted bundle; header X-Content-SHA256 must match the body;
                         no hidden names, no overwrite, all files together within the budget
     PUT /upload-done    closes uploads and writes .uploads_done there; the job starts only then
                         (or fails, if uploads stay open MSOKC_UPLOAD_WAIT seconds, default 600)
4. At the deadline (env MSOKC_DEADLINE, epoch seconds, but never more than MSOKC_MINUTES after the runner starts)
   it kills the job and stops this pod with the pod-scoped key RunPod puts in env RUNPOD_API_KEY: runpodctl if the
   pod has it, else the GraphQL podStop mutation. It tries again every 30 s until the stop lands.

The job does not see the MSOKC_* variables or RUNPOD_API_KEY.
"""
import base64
import binascii
import hashlib
import hmac
import http.server
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.parse
import urllib.request

VERSION = 'batch_runner/1'
ROOT = '/workspace/job'
TERMINAL = ('done', 'failed', 'timeout', 'error')
SECRET_FORM = re.compile(r'[0-9a-f]{64}\Z')
SHA256_FORM = re.compile(r'[0-9a-f]{64}\Z')
UPLOADS_DONE = '.uploads_done'
UPLOAD_WAIT = 600
POD_ID = re.compile(r'[A-Za-z0-9]{1,64}\Z')
STOP_QUERY = 'mutation($id:String!){podStop(input:{podId:$id}){id desiredStatus}}'
GRAPHQL = 'https://api.runpod.io/graphql'
IMAGE_TOOLS = ('/opt/sglang/bin', '/usr/local/cuda/bin')
STOP_EVERY = 30
STOP_ROUNDS = 40
TAIL_BYTES = 6000


def plan_deadlines(deadline_epoch, minutes, margin, wall, mono):
    """Monotonic times to stop the pod and to kill the job.

    The wall clock is read once. The budget never exceeds MINUTES from now, so a pod clock that runs behind
    cannot stretch it; a clock that runs ahead only shortens it."""
    budget = max(0.0, min(deadline_epoch - wall, minutes * 60.0))
    stop_at = mono + budget
    return stop_at, stop_at - max(0.0, margin)


def safe_relpath(rel):
    """REL as a clean relative POSIX path, or None if it could leave its folder."""
    if not isinstance(rel, str) or not rel or len(rel) > 1024 or '\x00' in rel or '\\' in rel:
        return None
    parts = rel.split('/')
    if any(part in ('', '.', '..') for part in parts):
        return None
    return rel


def parse_range(value, size):
    """(start, end) for one "bytes=a-b" range, None for no range, 'bad' for one we cannot serve."""
    if not value:
        return None
    match = re.fullmatch(r'bytes=(\d{1,15})-(\d{0,15})', value.strip())
    if not match:
        return 'bad'
    start = int(match[1])
    end = int(match[2]) if match[2] else size - 1
    if start >= size or end < start:
        return 'bad'
    return start, min(end, size - 1)


def extract(data, dest):
    """Unpack a tar archive of regular files and folders under DEST; refuse links, devices and odd names."""
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:*') as tar:
        members = tar.getmembers()
        for member in members:
            if safe_relpath(member.name) is None or not (member.isfile() or member.isdir()):
                raise ValueError('unsafe member %r' % member.name[:80])
        if hasattr(tarfile, 'data_filter'):
            tar.extractall(dest, members=members, filter='data')
        else:
            tar.extractall(dest, members=members)
    return sum(1 for member in members if member.isfile())


def gpu_facts():
    """One entry per GPU from nvidia-smi, or {'error': ...}."""
    tool = shutil.which('nvidia-smi')
    if not tool:
        return {'error': 'nvidia-smi not found'}
    try:
        result = subprocess.run([tool, '--query-gpu=name,memory.total,power.limit',
                                 '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': 'nvidia-smi failed: %s' % type(error).__name__}
    if result.returncode:
        return {'error': 'nvidia-smi exit %d: %s' % (result.returncode, result.stderr.strip()[:200])}
    gpus = []
    for line in result.stdout.strip().splitlines():
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != 3:
            return {'error': 'unexpected nvidia-smi line: %s' % line[:120]}
        entry = {'name': fields[0]}
        for key, text in (('memory_mib', fields[1]), ('power_limit_w', fields[2])):
            try:
                entry[key] = float(text)
            except ValueError:
                entry[key] = None
        gpus.append(entry)
    return gpus


def parse_topology(text):
    """{'gpus': n, 'all_pairs_nvlink': bool, 'not_nvlink': [...]} from `nvidia-smi topo -m` (Nov 13: moved here from
    vast_runner.py so the RunPod runner reports it too; a two-GPU job needs the pair on NVLink)."""
    rows = {}
    header = None
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)  # nvidia-smi underlines the header row with escape codes
    for line in text.splitlines():
        cells = line.split()
        if not cells:
            continue
        if header is None and cells[0].startswith('GPU0'):
            header = [c for c in cells if re.fullmatch(r'GPU\d+', c)]
            continue
        if header and re.fullmatch(r'GPU\d+', cells[0]):
            rows[cells[0]] = cells[1:1 + len(header)]
    if not header or set(rows) != set(header):
        return {'gpus': len(rows), 'all_pairs_nvlink': False, 'not_nvlink': ['unreadable']}
    bad = []
    for name, cells in rows.items():
        for other, cell in zip(header, cells):
            if other != name and not re.fullmatch(r'NV\d+', cell):
                bad.append('%s-%s:%s' % (name, other, cell))
    return {'gpus': len(header), 'all_pairs_nvlink': not bad, 'not_nvlink': sorted(bad)[:20]}


def topology(run=subprocess.run):
    try:
        result = run(['nvidia-smi', 'topo', '-m'], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                     timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'error': type(error).__name__}
    facts = parse_topology(result.stdout)
    facts['text'] = result.stdout[-4000:]
    return facts


def ram_facts():
    """Total and available RAM, and the cgroup limit, in GB (1e9 bytes)."""
    facts = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                key, _, rest = line.partition(':')
                if key in ('MemTotal', 'MemAvailable'):
                    facts[key] = round(int(rest.split()[0]) * 1024 / 1e9, 1)
    except (OSError, ValueError, IndexError):
        pass
    for path in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            with open(path) as f:
                text = f.read().strip()
        except OSError:
            continue
        facts['cgroup_limit'] = None if text == 'max' else round(int(text) / 1e9, 1)
        break
    return facts


def graphql_stop(pod_id, key, timeout=20):
    """Ask RunPod to stop POD_ID with KEY. True if the reply confirms EXITED."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):  # never carry the key to another host
            return None
    body = json.dumps({'query': STOP_QUERY, 'variables': {'id': pod_id}}).encode()
    request = urllib.request.Request(GRAPHQL, data=body, method='POST', headers={
        'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key, 'User-Agent': VERSION})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
        data = json.loads(response.read(100_000))
    pod = ((data or {}).get('data') or {}).get('podStop') or {}
    return pod.get('id') == pod_id and pod.get('desiredStatus') == 'EXITED'


class Runner:
    def __init__(self, env, root=ROOT, wall=time.time, mono=time.monotonic):
        self.lock = threading.Lock()
        self.wall, self.mono = wall, mono
        self.root = root
        self.src = os.path.join(root, 'src')
        self.out = os.path.join(root, 'out')
        self.log_path = os.path.join(self.out, 'job.log')
        self.secret = env.get('MSOKC_SECRET', '')
        self.pod_id = env.get('RUNPOD_POD_ID', '')
        self._pod_key = env.get('RUNPOD_API_KEY', '')
        self.started_wall, self.started_mono = wall(), mono()
        try:
            deadline, minutes = float(env['MSOKC_DEADLINE']), float(env['MSOKC_MINUTES'])
            margin = float(env.get('MSOKC_MARGIN', '300'))
        except (KeyError, ValueError):
            deadline, minutes, margin = self.started_wall, 0.0, 0.0  # no valid deadline: stop at once
        self.stop_at, self.job_deadline = plan_deadlines(deadline, minutes, margin, self.started_wall,
                                                         self.started_mono)
        self.state, self.error, self.exit_code = 'starting', None, None
        self.job_started = self.job_ended = None
        self.bundle_sha256 = None
        self.files_extracted = None
        self.gpus, self.ram, self.topo = None, None, None
        self.proc = None
        self.events = []
        self.stop = {'attempts': 0, 'accepted_by': None, 'runpodctl': shutil.which('runpodctl'),
                     'pod_id': bool(POD_ID.fullmatch(self.pod_id)), 'pod_key': bool(self._pod_key)}
        self.digests = {}
        try:
            self.upload_budget = max(0, int(env.get('MSOKC_UPLOADS', '0')))
        except ValueError:
            self.upload_budget = 0
        self.uploads, self.upload_bytes, self.uploads_done = [], 0, False
        self.uploads_event = threading.Event()
        try:
            self.upload_wait = float(env.get('MSOKC_UPLOAD_WAIT', UPLOAD_WAIT))
        except ValueError:
            self.upload_wait = UPLOAD_WAIT

    # state

    def event(self, text):
        with self.lock:
            self.events = (self.events + ['%.0f %s' % (self.mono() - self.started_mono, text)])[-30:]

    def update(self, **fields):
        with self.lock:
            for key, value in fields.items():
                setattr(self, key, value)

    def fail(self, message):
        self.event('error: ' + message)
        self.update(error=message)
        self.finish('error')
        return False

    def authorized(self, value):
        if value is None or not SECRET_FORM.fullmatch(self.secret):
            return False
        return hmac.compare_digest(value.encode('utf-8', 'replace'), self.secret.encode())

    def log_tail(self):
        try:
            with open(self.log_path, 'rb') as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - TAIL_BYTES))
                return size, f.read().decode('utf-8', 'replace')
        except OSError:
            return 0, ''

    def status(self):
        now = self.mono()
        with self.lock:
            report = {
                'runner': VERSION, 'state': self.state, 'exit_code': self.exit_code, 'error': self.error,
                'elapsed_s': round(now - self.started_mono, 1),
                'job_elapsed_s': None if self.job_started is None else
                round((self.job_ended or now) - self.job_started, 1),
                'deadline_in_s': round(self.stop_at - now, 1),
                'job_deadline_in_s': round(self.job_deadline - now, 1),
                'bundle_sha256': self.bundle_sha256, 'files_extracted': self.files_extracted,
                'gpus': self.gpus, 'ram': self.ram, 'topology': self.topo, 'self_stop': dict(self.stop), 'events': list(self.events),
                'uploads': {'budget': self.upload_budget, 'bytes': self.upload_bytes, 'done': self.uploads_done,
                            'files': [dict(f) for f in self.uploads]}}
        report['log_bytes'], tail = self.log_tail()
        report['log_tail'] = tail.replace(self.secret, '[masked]') if self.secret else tail
        return report

    def finish(self, state):
        """Write the final status beside the results, then publish STATE: a client that sees STATE finds the file."""
        report = self.status()
        report['state'] = state
        try:
            os.makedirs(self.out, exist_ok=True)
            path = os.path.join(self.out, 'runner_status.json')
            with open(path + '.tmp', 'w') as f:
                json.dump(report, f, indent=2)
            os.replace(path + '.tmp', path)
        except OSError:
            pass
        self.update(state=state)
        self.event('state ' + state)

    # files

    def digest(self, path, info):
        key = (info.st_size, info.st_mtime_ns)
        cached = self.digests.get(path)
        if cached and cached[0] == key:
            return cached[1]
        sha = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                sha.update(block)
        self.digests[path] = (key, sha.hexdigest())
        return sha.hexdigest()

    def list_files(self, min_age=None, max_size=None):
        """Each regular file under the output folder. Called with no argument it lists them all, as always. MIN_AGE (a
        number of seconds; Nov 14, for nebius_pod's sync while a job runs) leaves out files changed more recently, so a
        file still being written is neither listed nor hashed, and adds each file's `mtime`. MAX_SIZE (bytes) lists a
        bigger file with `big: true` and no `sha256`, unhashed."""
        base = os.path.realpath(self.out)
        found = []
        if not os.path.isdir(base):
            return found
        now = getattr(self, 'wall', time.time)() if min_age is not None else 0.0  # views of queue_runner have no clock
        for folder, dirs, names in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(folder, d)))
            for name in sorted(names):
                path = os.path.join(folder, name)
                try:
                    info = os.lstat(path)
                    if not stat.S_ISREG(info.st_mode) or name.endswith('.tmp'):
                        continue
                    rel = os.path.relpath(path, base).replace(os.sep, '/')
                    if min_age is None:
                        found.append({'path': rel, 'size': info.st_size, 'sha256': self.digest(path, info)})
                        continue
                    if now - info.st_mtime < min_age:
                        continue
                    entry = {'path': rel, 'size': info.st_size, 'mtime': info.st_mtime}
                    if max_size is not None and info.st_size > max_size:
                        entry.update(sha256=None, big=True)
                    else:
                        entry['sha256'] = self.digest(path, info)
                    found.append(entry)
                except OSError:
                    continue
        return found

    def open_file(self, rel):
        """An open binary file for REL under the output folder, or None. No symlink anywhere in the path."""
        rel = safe_relpath(rel)
        if rel is None:
            return None
        base = os.path.realpath(self.out)
        path = os.path.join(base, *rel.split('/'))
        if os.path.realpath(path) != os.path.normpath(path):
            return None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
        except OSError:
            return None
        try:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                return os.fdopen(fd, 'rb')
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        return None

    # uploads

    def accept_upload(self, rel, size, want_sha, stream):
        """Write one uploaded file under the extracted bundle. Returns (HTTP code, payload)."""
        with self.lock:
            budget, used, done, extracted = self.upload_budget, self.upload_bytes, self.uploads_done, self.files_extracted
        if budget <= 0:
            return 403, {'error': 'uploads are off for this job'}
        if extracted is None:
            return 409, {'error': 'the bundle is not extracted yet'}
        if done:
            return 409, {'error': 'uploads are closed'}
        rel = safe_relpath(rel)
        if rel is None or any(part.startswith('.') for part in rel.split('/')):
            return 404, {'error': 'bad path'}
        if not SHA256_FORM.fullmatch(want_sha or ''):
            return 400, {'error': 'X-Content-SHA256 must be 64 lowercase hex digits'}
        if size is None or size < 0 or used + size > budget:
            return 413, {'error': 'over the upload budget'}
        base = os.path.realpath(self.src)
        path = os.path.join(base, *rel.split('/'))
        parent = os.path.dirname(path)
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError:
            return 409, {'error': 'cannot make the folder'}
        if os.path.realpath(parent) != os.path.normpath(parent):  # no symlink among the folders
            return 404, {'error': 'bad path'}
        if os.path.lexists(path):
            return 409, {'error': 'the file exists'}
        part, sha, left = path + '.part', hashlib.sha256(), size
        try:
            with open(part, 'xb') as f:
                while left > 0:
                    block = stream.read(min(left, 1 << 20))
                    if not block:
                        break
                    sha.update(block)
                    f.write(block)
                    left -= len(block)
            if left or not hmac.compare_digest(sha.hexdigest(), want_sha):
                os.unlink(part)
                return 400, {'error': 'short body or SHA-256 mismatch'}
            os.link(part, path)  # fails rather than overwrite a file that appeared meanwhile
            os.unlink(part)
        except OSError as error:
            try:
                os.unlink(part)
            except OSError:
                pass
            return 409, {'error': 'write failed: %s' % str(error)[:120]}
        with self.lock:
            self.upload_bytes += size
            self.uploads.append({'path': rel, 'size': size, 'sha256': want_sha})
        self.event('upload %s, %d bytes' % (rel, size))
        return 200, {'path': rel, 'size': size, 'sha256': want_sha}

    def close_uploads(self):
        """Write .uploads_done (the list of files) under the bundle and refuse uploads from now on."""
        with self.lock:
            if self.upload_budget <= 0:
                return 403, {'error': 'uploads are off for this job'}
            if self.files_extracted is None:
                return 409, {'error': 'the bundle is not extracted yet'}
            self.uploads_done = True
            files = list(self.uploads)
        marker = os.path.join(self.src, UPLOADS_DONE)
        try:
            with open(marker + '.tmp', 'w') as f:
                json.dump({'files': files}, f)
            os.replace(marker + '.tmp', marker)
        except OSError as error:
            return 409, {'error': 'marker write failed: %s' % str(error)[:120]}
        self.uploads_event.set()
        self.event('uploads closed: %d files' % len(files))
        return 200, {'files': len(files)}

    def wait_uploads(self):
        """Hold the job until the uploads close. True if they did in time, else the run fails."""
        if self.upload_budget <= 0:
            return True
        self.update(state='uploading')
        limit = min(self.upload_wait, max(0.0, self.job_deadline - self.mono()))
        if self.uploads_event.wait(limit):
            return True
        return self.fail('uploads did not close within %.0f s' % limit)

    def start(self, env, base_env):
        """The job's life on this pod: the bundle, any uploads, then the job itself."""
        command = self.prepare(env)
        if command and self.wait_uploads():
            self.run_job(command, base_env)

    # job

    def prepare(self, env):
        self.update(state='preparing')
        try:
            parts = int(env.get('MSOKC_PARTS', ''))
            if not 1 <= parts <= 64:
                raise ValueError
            data = base64.b64decode(''.join(env['MSOKC_B%d' % i] for i in range(parts)), validate=True)
            command = base64.b64decode(env['MSOKC_CMD'], validate=True).decode('utf-8')
        except (KeyError, ValueError, binascii.Error, UnicodeDecodeError):
            return self.fail('bundle or command is missing or not base64')
        if not command.strip():
            return self.fail('the command is empty')
        digest = hashlib.sha256(data).hexdigest()
        if not hmac.compare_digest(digest, env.get('MSOKC_SHA256', '')):
            return self.fail('bundle SHA-256 does not match MSOKC_SHA256')
        self.update(bundle_sha256=digest)
        try:
            count = extract(data, self.src)
        except (tarfile.TarError, ValueError, OSError, EOFError) as error:
            return self.fail('extract failed: %s' % str(error)[:200])
        self.update(files_extracted=count)
        self.event('bundle %s checked, %d files extracted' % (digest[:12], count))
        return command

    def run_job(self, command, base_env):
        os.makedirs(self.out, exist_ok=True)
        remaining = self.job_deadline - self.mono()
        if remaining <= 0:
            return self.fail('no time left for the job before the deadline')
        env = dict(base_env)
        env.update(JOB_OUT=self.out, JOB_SRC=self.src, PYTHONUNBUFFERED='1')
        path = [p for p in env.get('PATH', '/usr/local/bin:/usr/bin:/bin').split(':') if p]
        env['PATH'] = ':'.join([p for p in IMAGE_TOOLS if os.path.isdir(p) and p not in path] + path)
        shell = '/bin/bash' if os.path.exists('/bin/bash') else '/bin/sh'
        with open(self.log_path, 'ab', buffering=0) as log:
            try:
                self.proc = subprocess.Popen([shell, '-c', command], cwd=self.src, env=env,
                                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
            except OSError as error:
                return self.fail('job did not start: %s' % error)
            self.update(state='running', job_started=self.mono())
            self.event('job started, %.0f s allowed' % remaining)
            try:
                code = self.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                self.kill_job()
                self.update(job_ended=self.mono(), error='job killed at its time limit')
                self.event('job killed at its time limit')
                self.finish('timeout')
                return False
        self.update(job_ended=self.mono(), exit_code=code)
        self.event('job ended with exit code %d' % code)
        self.finish('done' if code == 0 else 'failed')
        return code == 0

    def kill_job(self, grace=15):
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=grace)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # the leader may be gone while its children live on
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    # pod stop

    def stop_pod(self, run=subprocess.run, ask=graphql_stop):
        """One round of asking RunPod to stop this pod. Returns the method it accepted, or None."""
        if not POD_ID.fullmatch(self.pod_id) or not self._pod_key:
            return None
        tool = self.stop['runpodctl']
        if tool:
            env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': os.environ.get('HOME', '/root'),
                   'RUNPOD_API_KEY': self._pod_key}
            for argv in ([tool, 'pod', 'stop', self.pod_id], [tool, 'stop', 'pod', self.pod_id]):
                try:
                    if run(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=60).returncode == 0:
                        return 'runpodctl'
                except (OSError, subprocess.TimeoutExpired):
                    pass
        try:
            if ask(self.pod_id, self._pod_key):
                return 'graphql'
        except Exception:  # any network or reply failure: try again next round
            pass
        return None

    def hold(self, sleep=time.sleep, rounds=STOP_ROUNDS):
        """Serve until the deadline, then kill the job and stop the pod; keep serving while the stop lands."""
        while self.mono() < self.stop_at:
            sleep(min(5.0, max(0.05, self.stop_at - self.mono())))
        self.kill_job()
        self.event('deadline reached; stopping the pod')
        for _ in range(rounds):
            method = self.stop_pod()
            with self.lock:
                self.stop['attempts'] += 1
                self.stop['accepted_by'] = self.stop['accepted_by'] or method
            self.event('stop request: %s' % (method or 'not accepted'))
            sleep(STOP_EVERY)


def make_server(runner, port, bind='0.0.0.0'):
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = 'batch-runner'
        sys_version = ''
        timeout = 60

        def log_message(self, *args):  # no access log: it adds nothing and grows forever
            pass

        def end_headers(self):
            self.send_header('X-Batch-Runner', '1')
            self.send_header('Cache-Control', 'no-store')
            super().end_headers()

        def reply(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not runner.authorized(self.headers.get('X-Job-Secret')):
                return self.reply(403, {'error': 'forbidden'})
            path = urllib.parse.urlsplit(self.path).path
            if path == '/status':
                return self.reply(200, runner.status())
            if path == '/files':
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                if not query:
                    return self.reply(200, {'files': runner.list_files()})
                try:
                    min_age = float(query['min_age'][0]) if 'min_age' in query else None
                    max_size = int(query['max_size'][0]) if 'max_size' in query else None
                    if (min_age is not None and not 0 <= min_age <= 86400) or (max_size is not None and max_size < 0):
                        raise ValueError
                except ValueError:
                    return self.reply(400, {'error': 'min_age is 0 to 86400 seconds, max_size is bytes'})
                return self.reply(200, {'files': runner.list_files(min_age, max_size)})
            if path.startswith('/files/'):
                return self.send_file(urllib.parse.unquote(path[len('/files/'):]))
            return self.reply(404, {'error': 'not found'})

        def do_PUT(self):
            if not runner.authorized(self.headers.get('X-Job-Secret')):
                return self.reply(403, {'error': 'forbidden'})
            path = urllib.parse.urlsplit(self.path).path
            if path == '/upload-done':
                return self.reply(*runner.close_uploads())
            if not path.startswith('/upload/'):
                return self.reply(404, {'error': 'not found'})
            try:
                size = int(self.headers.get('Content-Length', ''))
            except ValueError:
                size = None
            code, payload = runner.accept_upload(urllib.parse.unquote(path[len('/upload/'):]), size,
                                                 self.headers.get('X-Content-SHA256'), self.rfile)
            if code != 200:
                self.close_connection = True  # an unread body must not be taken for the next request
            return self.reply(code, payload)

        def send_file(self, rel):
            f = runner.open_file(rel)
            if f is None:
                return self.reply(404, {'error': 'no such file'})
            with f:
                size = os.fstat(f.fileno()).st_size
                span = parse_range(self.headers.get('Range'), size)
                if span == 'bad':
                    self.send_response(416)
                    self.send_header('Content-Range', 'bytes */%d' % size)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                start, end = span or (0, size - 1)
                length = max(0, end - start + 1)
                self.send_response(206 if span else 200)
                self.send_header('Content-Type', 'application/octet-stream')
                self.send_header('Content-Length', str(length))
                if span:
                    self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
                self.end_headers()
                f.seek(start)
                while length > 0:
                    block = f.read(min(length, 1 << 20))
                    if not block:
                        break
                    self.wfile.write(block)
                    length -= len(block)

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server((bind, port), Handler)


def take_env(environ):
    """A copy of ENVIRON for the runner; ENVIRON itself loses the MSOKC_* variables and the pod key, so the job
    and every helper start without them."""
    env = dict(environ)
    for key in list(environ):
        if key.startswith('MSOKC_') or key == 'RUNPOD_API_KEY':
            del environ[key]
    return env


def main():
    env = take_env(os.environ)
    runner = Runner(env, root=env.get('MSOKC_ROOT', ROOT))

    def on_term(signum, frame):  # as PID 1 the default action would be ignored
        runner.kill_job(grace=5)
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    if SECRET_FORM.fullmatch(runner.secret):
        try:
            server = make_server(runner, int(env.get('MSOKC_PORT', '8765')), env.get('MSOKC_BIND', '0.0.0.0'))
            threading.Thread(target=server.serve_forever, daemon=True).start()
        except (OSError, ValueError) as error:
            runner.event('HTTP server failed: %s' % error)
    else:
        runner.event('MSOKC_SECRET is missing or malformed; HTTP stays off')
    facts = gpu_facts()
    runner.update(gpus=facts, ram=ram_facts(), topo=topology() if isinstance(facts, list) and len(facts) > 1 else None)
    runner.start(env, dict(os.environ))
    runner.hold()
    while True:
        time.sleep(3600)


if __name__ == '__main__':
    sys.exit(main())
