"""On-instance queue runner for queue_pod.py: many jobs, one at a time, on a pod that stays up.

The start command decodes batch_runner.py, vast_runner.py and this file into /workspace/job and starts this file.
It keeps everything vast_runner gives a one-job instance: the server on 127.0.0.1 behind a Cloudflare quick tunnel
whose address goes to the container log with an HMAC tag, the per-pod secret on every request, the GPU and topology
facts, the self-destroy at the pod's deadline (env MSOKC_DEADLINE, set before the instance existed) and the
watchdog. No route changes the deadline.

Jobs (all routes need header X-Job-Secret):
  PUT /jobs                      a JSON spec: who, cmd, minutes, out, keep_sglang, bundle {size, sha256},
                                 uploads [{path, size, sha256}]. Returns {id}. Refused (409) when the job, after
                                 every job ahead of it at its full limit, would end past the pod's job deadline.
  PUT /jobs/ID/data/bundle?offset=N            the bundle (tar.xz), in pieces sent in order
  PUT /jobs/ID/data/upload/PATH?offset=N       each upload, the same way; each file's SHA-256 is checked when whole
  PUT /jobs/ID/submit            checks every file, unpacks the bundle and the uploads under the job's src/,
                                 checks the time again and queues the job. Arrival order is submit order.
  GET /jobs, GET /jobs/ID        every job's summary; one job's state, exit code, times, log tail
  GET /jobs/ID/files[/PATH]      the job's output files, with SHA-256; one "Range: bytes=a-b" is honoured
  GET /status                    the pod: batch_runner's fields plus 'queue'

Each job runs with bash in /workspace/queue/ID/src, writes to $JOB_OUT (/workspace/queue/ID/out, its stdout and
stderr in job.log there), and may keep files for later jobs in $KEEP (/workspace/keep), which lives as long as the
pod. Before each job the runner puts back the image's /sgl-workspace/sglang from a copy it took at start, unless
the job's spec says keep_sglang (then the job finds the tree as the last job left it). A job that passes its limit
is killed (state 'timeout'); one that is running at the pod's deadline is killed (state 'killed'). One job's end,
whatever it is, never stops the queue.
"""
import hashlib
import hmac
import http.server
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse

import batch_runner
import vast_runner

QUEUE_VERSION = 'queue_runner/1'
KEEP = '/workspace/keep'
JOBS = '/workspace/queue'
SGLANG = '/sgl-workspace/sglang'
PRISTINE = '/workspace/.sglang-pristine'
TERMINAL = ('done', 'failed', 'timeout', 'killed', 'error', 'refused')
MIN_MINUTES, MAX_MINUTES = 0.5, 240
BUNDLE_LIMIT = 64 << 20
UPLOAD_LIMIT = 1 << 30
PIECE_LIMIT = 16 << 20
RECEIVE_LIMIT = 30 * 60  # a job left half-sent this long is dropped
TAIL_BYTES = 6000
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
JOB_ID = re.compile(r'j[0-9]{4}\Z')


class Job:
    def __init__(self, job_id, spec, root, now):
        self.id = job_id
        self.who = spec['who']
        self.cmd = spec['cmd']
        self.minutes = spec['minutes']
        self.out_hint = spec['out']
        self.keep_sglang = spec['keep_sglang']
        self.dir = os.path.join(root, job_id)
        self.src, self.out = os.path.join(self.dir, 'src'), os.path.join(self.dir, 'out')
        self.parts = os.path.join(self.dir, 'parts')
        self.files = {'bundle': dict(spec['bundle'], path='bundle', got=0, whole=False)}
        for item in spec['uploads']:
            self.files['upload/' + item['path']] = dict(item, got=0, whole=False)
        self.state, self.error, self.exit_code = 'receiving', None, None
        self.created, self.queued_at, self.started, self.ended = now, None, None, None
        self.listed, self.served = None, set()  # the output files a client listed, and those it read to the end

    def fetched(self):
        """True once a client has listed the output and read every listed file to its end; False until then;
        None while there is nothing to fetch (the job has not ended, or was refused)."""
        if self.state not in TERMINAL or self.state == 'refused':
            return None
        return self.listed is not None and set(self.listed) <= self.served

    def summary(self, now):
        return {'id': self.id, 'who': self.who, 'state': self.state, 'exit_code': self.exit_code,
                'error': self.error, 'minutes': self.minutes, 'cmd': self.cmd, 'out': self.out_hint,
                'keep_sglang': self.keep_sglang, 'fetched': self.fetched(),
                'seconds': None if self.started is None else round((self.ended or now) - self.started, 1),
                'waited_s': None if self.queued_at is None else round((self.started or now) - self.queued_at, 1)}


def check_spec(spec):
    """The spec with its types checked, or a reason it is refused."""
    if not isinstance(spec, dict):
        return None, 'the spec is not an object'
    who, cmd, out = spec.get('who'), spec.get('cmd'), spec.get('out', '')
    minutes, keep = spec.get('minutes'), spec.get('keep_sglang', False)
    bundle, uploads = spec.get('bundle'), spec.get('uploads', [])
    if not isinstance(who, str) or not 0 < len(who) <= 80 or not isinstance(out, str) or len(out) > 400:
        return None, 'who and out must be short text'
    if not isinstance(cmd, str) or not cmd.strip() or len(cmd) > 8000 or '\x00' in cmd:
        return None, 'cmd must be a non-empty command under 8,000 characters'
    if not isinstance(minutes, (int, float)) or isinstance(minutes, bool) or not MIN_MINUTES <= minutes <= MAX_MINUTES:
        return None, 'minutes must be between %g and %g' % (MIN_MINUTES, MAX_MINUTES)
    if not isinstance(keep, bool):
        return None, 'keep_sglang must be true or false'
    if (not isinstance(bundle, dict) or not isinstance(bundle.get('size'), int) or
            not 0 < bundle['size'] <= BUNDLE_LIMIT or not SHA256.fullmatch(str(bundle.get('sha256')))):
        return None, 'bundle needs a size up to %d bytes and a sha256' % BUNDLE_LIMIT
    if not isinstance(uploads, list) or len(uploads) > 200:
        return None, 'uploads must be a list of at most 200 files'
    seen, total = set(), 0
    for item in uploads:
        if not isinstance(item, dict):
            return None, 'each upload is an object'
        rel = batch_runner.safe_relpath(item.get('path'))
        if rel is None or any(p.startswith('.') for p in rel.split('/')) or rel in seen:
            return None, 'bad or repeated upload path'
        if not isinstance(item.get('size'), int) or item['size'] < 0 or not SHA256.fullmatch(str(item.get('sha256'))):
            return None, 'each upload needs a size and a sha256'
        seen.add(rel)
        total += item['size']
    if total > UPLOAD_LIMIT:
        return None, 'the uploads hold more than %d bytes' % UPLOAD_LIMIT
    return dict(who=who, cmd=cmd, out=out, minutes=float(minutes), keep_sglang=keep,
                bundle=dict(size=bundle['size'], sha256=bundle['sha256']),
                uploads=[dict(path=i['path'], size=i['size'], sha256=i['sha256']) for i in uploads]), None


class QueueRunner(vast_runner.VastRunner):
    def __init__(self, env, root=batch_runner.ROOT, jobs=JOBS, keep=KEEP, sglang=SGLANG, pristine=PRISTINE,
                 **kwargs):
        super().__init__(env, root=root, **kwargs)
        self.jobs_root, self.keep, self.sglang, self.pristine = jobs, keep, sglang, pristine
        self.jobs, self.order, self.next_id = {}, [], 1
        self.wake = threading.Condition(self.lock)
        self.current = None
        self.sglang_state = 'not checked'

    # the pod

    def status(self):
        report = super().status()
        now = self.mono()
        with self.lock:
            report['queue'] = {'runner': QUEUE_VERSION, 'jobs': len(self.jobs), 'waiting': len(self.order),
                               'running': self.current.id if self.current else None, 'sglang': self.sglang_state,
                               'keep': self.keep, 'job_deadline_in_s': round(self.job_deadline - now, 1)}
        return report

    def _fits(self, minutes, now):
        """(fits, seconds over) for a new job after every job ahead of it at its full limit. Hold the lock."""
        busy = 0.0
        if self.current is not None:
            started = self.current.started if self.current.started is not None else now
            busy = max(0.0, started + self.current.minutes * 60 - now)
        end = now + busy + sum(self.jobs[j].minutes * 60 for j in self.order) + minutes * 60
        return end <= self.job_deadline, end - self.job_deadline

    # receiving

    def new_job(self, spec):
        spec, reason = check_spec(spec)
        if spec is None:
            return 400, {'error': reason}
        now = self.mono()
        self.drop_stale(now)
        with self.lock:
            ok, over = self._fits(spec['minutes'], now)
            if not ok:
                return 409, {'error': 'the job would end %.0f s past the pod\'s job deadline' % over}
            job_id = 'j%04d' % self.next_id
            self.next_id += 1
            job = Job(job_id, spec, self.jobs_root, now)
            self.jobs[job_id] = job
        os.makedirs(job.parts)
        self.event('job %s from %s, %g minutes' % (job_id, job.who, job.minutes))
        return 200, {'id': job_id, 'job_deadline_in_s': round(self.job_deadline - now, 1)}

    def drop_stale(self, now):
        with self.lock:
            stale = [j for j in self.jobs.values() if j.state == 'receiving' and now - j.created > RECEIVE_LIMIT]
            for job in stale:
                job.state, job.error = 'error', 'never submitted'
        for job in stale:
            shutil.rmtree(job.parts, ignore_errors=True)

    def job(self, job_id):
        with self.lock:
            return self.jobs.get(job_id) if JOB_ID.fullmatch(job_id or '') else None

    def receive(self, job, name, offset, length, stream):
        """Write one piece of file NAME at OFFSET. Returns (HTTP code, payload)."""
        with self.lock:
            entry = job.files.get(name)
            if job.state != 'receiving':
                return 409, {'error': 'the job is %s' % job.state}
            if entry is None:
                return 404, {'error': 'no such file in the spec'}
            if offset != entry['got']:
                return 409, {'error': 'offset', 'got': entry['got']}
            if length is None or length < 0 or length > PIECE_LIMIT or entry['got'] + length > entry['size']:
                return 413, {'error': 'piece too big', 'got': entry['got']}
        part = os.path.join(job.parts, hashlib.sha256(name.encode()).hexdigest())
        with open(part, 'ab') as f:
            f.truncate(offset)
            left = length
            while left > 0:
                block = stream.read(min(left, 1 << 20))
                if not block:
                    break
                f.write(block)
                left -= len(block)
        if left:
            return 400, {'error': 'short body', 'got': offset}
        with self.lock:
            entry['got'] = offset + length
            if entry['got'] == entry['size']:
                digest = file_sha256(part)
                if not hmac.compare_digest(digest, entry['sha256']):
                    entry['got'] = 0
                    os.unlink(part)
                    return 400, {'error': 'SHA-256 mismatch; send the file again', 'got': 0}
                entry['whole'] = True
            return 200, {'got': entry['got'], 'whole': entry['whole']}

    def submit(self, job):
        with self.lock:
            if job.state != 'receiving':
                return 409, {'error': 'the job is %s' % job.state}
            missing = [n for n, e in job.files.items() if not e['whole'] and not (e['size'] == 0 and n != 'bundle')]
        if missing:
            return 409, {'error': 'not whole yet: %s' % ', '.join(sorted(missing)[:10])}
        try:
            name = os.path.join(job.parts, hashlib.sha256(b'bundle').hexdigest())
            with open(name, 'rb') as f:
                batch_runner.extract(f.read(), job.src)
            for key, entry in job.files.items():
                if key == 'bundle':
                    continue
                rel = entry['path']
                dest = os.path.join(job.src, *rel.split('/'))
                if os.path.lexists(dest):
                    raise ValueError('upload %s is also in the bundle' % rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                if os.path.realpath(os.path.dirname(dest)) != os.path.normpath(os.path.dirname(dest)):
                    raise ValueError('bad upload path %s' % rel)
                piece = os.path.join(job.parts, hashlib.sha256(key.encode()).hexdigest())
                if entry['size'] == 0:
                    open(dest, 'xb').close()
                else:
                    os.replace(piece, dest)
        except (OSError, ValueError, EOFError, batch_runner.tarfile.TarError) as error:
            with self.lock:
                job.state, job.error = 'error', 'unpack failed: %s' % str(error)[:200]
            return 400, {'error': job.error}
        finally:
            shutil.rmtree(job.parts, ignore_errors=True)
        now = self.mono()
        with self.lock:
            ok, over = self._fits(job.minutes, now)
            if not ok:
                job.state, job.error = 'refused', 'would end %.0f s past the pod\'s job deadline' % over
                return 409, {'error': job.error}
            job.state, job.queued_at = 'queued', now
            self.order.append(job.id)
            position = len(self.order)
            self.wake.notify_all()
        self.event('job %s queued at %d' % (job.id, position))
        return 200, {'id': job.id, 'position': position}

    # running

    def restore_sglang(self, job):
        """Put back the image's SGLang tree unless the job asked to keep it. Returns an error text or None."""
        if not os.path.isdir(self.pristine):
            return None if not os.path.isdir(self.sglang) else 'no copy of the SGLang tree'
        if job.keep_sglang:
            return None
        try:
            if os.path.lexists(self.sglang):
                shutil.rmtree(self.sglang)
            shutil.copytree(self.pristine, self.sglang, symlinks=True)
        except OSError as error:
            return 'SGLang restore failed: %s' % str(error)[:200]
        return None

    def save_sglang(self):
        if not os.path.isdir(self.sglang):
            self.update(sglang_state='absent')
            return
        started = self.mono()
        try:
            if not os.path.isdir(self.pristine):
                shutil.copytree(self.sglang, self.pristine, symlinks=True)
            self.update(sglang_state='copied in %.0f s' % (self.mono() - started))
        except OSError as error:
            shutil.rmtree(self.pristine, ignore_errors=True)
            self.update(sglang_state='copy failed: %s' % str(error)[:120])

    def run_one(self, job, base_env):
        now = self.mono()
        limit = job.minutes * 60
        if now + limit > self.job_deadline:
            with self.lock:
                job.state, job.error, job.ended = 'refused', 'too little time left before the pod\'s deadline', now
            return
        os.makedirs(job.out, exist_ok=True)
        problem = self.restore_sglang(job)
        if problem:
            with self.lock:
                job.state, job.error, job.ended = 'error', problem, self.mono()
            return
        env = dict(base_env)
        env.update(JOB_OUT=job.out, JOB_SRC=job.src, JOB_ID=job.id, KEEP=self.keep, PYTHONUNBUFFERED='1')
        path = [p for p in env.get('PATH', '/usr/local/bin:/usr/bin:/bin').split(':') if p]
        env['PATH'] = ':'.join([p for p in batch_runner.IMAGE_TOOLS if os.path.isdir(p) and p not in path] + path)
        shell = '/bin/bash' if os.path.exists('/bin/bash') else '/bin/sh'
        with open(os.path.join(job.out, 'job.log'), 'ab', buffering=0) as log:
            try:
                proc = subprocess.Popen([shell, '-c', job.cmd], cwd=job.src, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as error:
                with self.lock:
                    job.state, job.error, job.ended = 'error', 'did not start: %s' % error, self.mono()
                return
            with self.lock:
                self.proc, job.state, job.started = proc, 'running', self.mono()
            self.event('job %s started' % job.id)
            try:
                code = proc.wait(timeout=max(0.0, min(limit, self.stop_at - self.mono())))
                state, error = ('done' if code == 0 else 'failed'), None
            except subprocess.TimeoutExpired:
                self.kill_job()
                code, state, error = None, 'timeout', 'killed at its limit of %g minutes' % job.minutes
        if self.mono() >= self.stop_at - 1 and (code is None or code < 0):
            state, error = 'killed', 'killed at the pod\'s deadline'
        with self.lock:
            job.state, job.exit_code, job.error, job.ended = state, code, error, self.mono()
            self.proc = None
        self.event('job %s %s' % (job.id, state))

    def work(self, base_env):
        """Run queued jobs in arrival order until the pod's deadline."""
        os.makedirs(self.keep, exist_ok=True)
        self.save_sglang()
        while self.mono() < self.stop_at:
            with self.lock:
                while not self.order and self.mono() < self.stop_at:
                    self.wake.wait(timeout=1.0)
                if not self.order:
                    break
                job = self.jobs[self.order.pop(0)]
                self.current = job
            try:
                self.run_one(job, base_env)
            except Exception as error:  # one job's trouble never stops the queue
                with self.lock:
                    job.state, job.error, job.ended = 'error', 'runner error: %s' % str(error)[:200], self.mono()
            finally:
                with self.lock:
                    self.current = None
        with self.lock:
            for job_id in self.order:
                self.jobs[job_id].state, self.jobs[job_id].error = 'killed', 'the pod\'s deadline came first'
            self.order = []

    def job_status(self, job):
        report = job.summary(self.mono())
        try:
            with open(os.path.join(job.out, 'job.log'), 'rb') as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - TAIL_BYTES))
                tail = f.read().decode('utf-8', 'replace')
        except OSError:
            tail = ''
        report['log_tail'] = tail.replace(self.secret, '[masked]') if self.secret else tail
        with self.lock:
            report['files_received'] = {n: [e['got'], e['size']] for n, e in job.files.items()} \
                if job.state == 'receiving' else None
        return report

    def output(self, job):
        """A batch_runner.Runner view of the job's output folder, for its listing and file serving."""
        view = batch_runner.Runner.__new__(batch_runner.Runner)
        view.out, view.digests = job.out, self.digests
        return view


def file_sha256(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def make_server(runner, port, bind='127.0.0.1'):
    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = 'queue-runner'
        sys_version = ''
        timeout = 90

        def log_message(self, *args):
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

        def route(self):
            split = urllib.parse.urlsplit(self.path)
            return split.path, urllib.parse.parse_qs(split.query)

        def do_GET(self):
            if not runner.authorized(self.headers.get('X-Job-Secret')):
                return self.reply(403, {'error': 'forbidden'})
            path, _ = self.route()
            if path == '/status':
                return self.reply(200, runner.status())
            if path == '/jobs':
                now = runner.mono()
                with runner.lock:
                    jobs = list(runner.jobs.values())
                return self.reply(200, {'jobs': [j.summary(now) for j in jobs]})
            parts = path.split('/', 4)  # '', 'jobs', ID, 'files', PATH
            if len(parts) < 3 or parts[1] != 'jobs':
                return self.reply(404, {'error': 'not found'})
            job = runner.job(parts[2])
            if job is None:
                return self.reply(404, {'error': 'no such job'})
            if len(parts) == 3:
                return self.reply(200, runner.job_status(job))
            if parts[3] != 'files':
                return self.reply(404, {'error': 'not found'})
            if job.state not in TERMINAL:
                return self.reply(409, {'error': 'the job is %s' % job.state})
            view = runner.output(job)
            if len(parts) == 4:
                files = view.list_files()
                job.listed = [f.get('path') for f in files]
                job.served.update(f.get('path') for f in files if f.get('size') == 0)  # nothing to read
                return self.reply(200, {'files': files})
            return self.send_file(view, urllib.parse.unquote(parts[4]), job)

        def do_PUT(self):
            if not runner.authorized(self.headers.get('X-Job-Secret')):
                return self.reply(403, {'error': 'forbidden'})
            path, query = self.route()
            try:
                length = int(self.headers.get('Content-Length', ''))
            except ValueError:
                length = None
            if path == '/jobs':
                if length is None or not 0 < length <= 1 << 20:
                    self.close_connection = True
                    return self.reply(413, {'error': 'the spec must be under 1 MiB'})
                try:
                    spec = json.loads(self.rfile.read(length))
                except ValueError:
                    return self.reply(400, {'error': 'the spec is not JSON'})
                return self.reply(*runner.new_job(spec))
            parts = path.split('/', 4)  # '', 'jobs', ID, 'data'|'submit', NAME
            job = runner.job(parts[2]) if len(parts) >= 4 and parts[1] == 'jobs' else None
            if job is None:
                self.close_connection = True
                return self.reply(404, {'error': 'no such job'})
            if parts[3] == 'submit' and len(parts) == 4:
                return self.reply(*runner.submit(job))
            if parts[3] == 'data' and len(parts) == 5:
                try:
                    offset = int(query.get('offset', ['0'])[0])
                except ValueError:
                    offset = -1
                code, payload = runner.receive(job, urllib.parse.unquote(parts[4]), offset, length, self.rfile)
                if code != 200:
                    self.close_connection = True
                return self.reply(code, payload)
            self.close_connection = True
            return self.reply(404, {'error': 'not found'})

        def send_file(self, view, rel, job=None):
            f = view.open_file(rel)
            if f is None:
                return self.reply(404, {'error': 'no such file'})
            with f:
                size = os.fstat(f.fileno()).st_size
                span = batch_runner.parse_range(self.headers.get('Range'), size)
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
                if job is not None and length == 0 and end >= size - 1:
                    job.served.add(rel)

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server((bind, port), Handler)


def main():
    env = vast_runner.take_env(os.environ)
    runner = QueueRunner(env, root=env.get('MSOKC_ROOT', batch_runner.ROOT), jobs=env.get('MSOKC_JOBS', JOBS),
                         keep=env.get('MSOKC_KEEP', KEEP), sglang=env.get('MSOKC_SGLANG', SGLANG),
                         pristine=env.get('MSOKC_PRISTINE', PRISTINE))
    vast_runner.emit('MSOKC-START %s instance %s' % (QUEUE_VERSION, runner.pod_id if runner.stop['pod_id']
                                                     else 'unknown'))
    if runner.stop['pod_id'] and runner.stop['pod_key'] and os.fork() == 0:
        try:
            vast_runner.watchdog(runner.pod_id, runner._pod_key, runner.stop_at)
        finally:
            os._exit(0)

    def on_term(signum, frame):
        runner.kill_job(grace=5)
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    port = int(env.get('MSOKC_PORT', '8765'))
    if batch_runner.SECRET_FORM.fullmatch(runner.secret):
        try:
            server = make_server(runner, port, env.get('MSOKC_BIND', '127.0.0.1'))
            threading.Thread(target=server.serve_forever, daemon=True).start()
        except (OSError, ValueError) as error:
            runner.event('HTTP server failed: %s' % error)
        binary = os.path.join(runner.root, 'cloudflared')
        if vast_runner.fetch_cloudflared(binary):
            threading.Thread(target=vast_runner.run_tunnel, args=(runner, binary, port), daemon=True).start()
        else:
            runner.event('cloudflared download failed or its SHA-256 did not match')
            vast_runner.emit('MSOKC-TUNNEL-FAILED download')
    else:
        runner.event('MSOKC_SECRET is missing or malformed; HTTP stays off')

    def beat():
        while True:
            vast_runner.emit(runner.heartbeat_line())
            time.sleep(vast_runner.HEARTBEAT)
    threading.Thread(target=beat, daemon=True).start()
    runner.update(gpus=batch_runner.gpu_facts(), ram=batch_runner.ram_facts(), state='serving')
    if env.get('MSOKC_TOPO') == '1':
        runner.update(topo=vast_runner.topology())
    threading.Thread(target=runner.work, args=(dict(os.environ),), daemon=True).start()
    runner.hold()
    while True:
        time.sleep(3600)


if __name__ == '__main__':
    sys.exit(main())
