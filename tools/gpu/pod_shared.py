"""Parts that nebius_pod.py and aws_pod.py share (moved out of nebius_pod.py on Nov 14; tests in
tests/test_pod_shared.py and in both tools' test files).

  - the sync thread (`Syncer`): copies a running job's output files to --out, so a preempted machine loses less;
  - the cloud-init text (`render`, `runners_tar`) and the printing of planned API calls;
  - small checks: the credit, uploads, and tokens in bundle files;
  - the wait loops and the end of a run (`wait_for_tunnel`, `wait_for_job`, `conclude`). A tool passes a `Cloud`
    object that knows its own API: how to read the machine's state, the console or log lines, and how to delete.
"""
import ast
import base64
import hashlib
import io
import json
import lzma
import math
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
import tokenize
import urllib.parse
from pathlib import Path

import batch_pod as bp
import job_record
import lab_inputs
import vast_pod as vp
from batch_pod import Refused, describe, mask, say
from batch_runner import safe_relpath

RECORDS = vp.RECORDS


class VMStopped(RuntimeError):
    """The machine left RUNNING after it ran: the cloud took it back, or something stopped it."""


# sync while the job runs

SYNC_MIN_AGE = 30  # seconds a file must stay unchanged before the sync takes it
SYNC_DEFAULT_SECONDS = 120
SYNC_DEFAULT_FOR_MINUTES = 20  # the default sync is on for runs longer than this
SYNC_MIN_EVERY = 10


def sync_every_for(every, minutes):
    """Seconds between syncs: EVERY if given (0 = off), else 120 for a run of more than 20 minutes, else off."""
    if every is None:
        return SYNC_DEFAULT_SECONDS if minutes > SYNC_DEFAULT_FOR_MINUTES else 0
    return every


def sync_fetch(pod_id, secret, rel, size, digest, dest, stop_by, stop):
    """Copy one file in ranges, as batch_pod.fetch_file does, into a staging name of its own, so the final download never
    shares a half-written file with the sync. True if size and SHA-256 match. STOP (an Event) abandons the copy."""
    part = dest.with_name(dest.name + '.sync.part')
    sha = hashlib.sha256()
    quoted = urllib.parse.quote(rel)
    try:
        with part.open('wb') as f:
            offset = 0
            while offset < size:
                end = min(size, offset + bp.RANGE_BYTES) - 1
                for _ in range(2):
                    if stop.is_set() or time.time() >= stop_by:
                        raise RuntimeError('the sync was stopped')
                    answered, code, body = bp.proxy_get(pod_id, '/files/' + quoted, secret, timeout=90,
                                                        headers={'Range': 'bytes=%d-%d' % (offset, end)},
                                                        limit=bp.RANGE_BYTES)
                    if answered and code in (200, 206) and len(body) == end - offset + 1:
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('could not copy %s' % rel)
                f.write(body)
                sha.update(body)
                offset = end + 1
        if sha.hexdigest() != digest or stop.is_set():
            return False
        os.replace(part, dest)
        return True
    finally:
        try:
            part.unlink()
        except OSError:
            pass


class Syncer:
    """While the job runs: every EVERY seconds, list the job's output folder through the tunnel (the runner leaves out files
    changed in the last SYNC_MIN_AGE seconds and does not hash files over MAX_MB) and copy each file that is new or changed,
    checking SHA-256. It runs in a thread of its own and never raises: an error is one log line, and the next tick tries
    again. The final download still runs afterwards and overwrites."""

    def __init__(self, instance_id, secret, out, every, max_mb, stop_by):
        self.id, self.secret, self.out = instance_id, secret, Path(out)
        self.every, self.max_bytes, self.stop_by = every, int(max_mb * 1_000_000), stop_by
        self.max_mb = max_mb
        self.have = {}  # path -> (size, sha256) of what is saved in OUT
        self.skipped = {}  # path -> size of files over the size limit, left to the final download
        self.stop = threading.Event()
        self.thread = None
        self.last_sync = None  # wall time of the last tick that listed the folder
        self.ticks = self.errors = 0

    def start(self):
        if self.thread is None and self.every > 0:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def run(self):
        while not self.stop.wait(self.every):
            self.tick()

    def finish(self, wait=30):
        """Stop the thread and wait for it (a copy in flight is abandoned)."""
        self.stop.set()
        if self.thread is not None:
            self.thread.join(wait)

    def saved(self):
        return [(rel, size, sha, True) for rel, (size, sha) in sorted(self.have.items())]

    def tick(self):
        try:
            self.ticks += 1
            self.once()
        except Exception as error:  # a sync error never fails or slows the run
            self.errors += 1
            say('sync: tick failed, trying again in %g s: %s' % (self.every, describe(error)))

    def once(self):
        answered, code, body = bp.proxy_get(self.id, '/files?min_age=%g&max_size=%d' % (SYNC_MIN_AGE, self.max_bytes),
                                            self.secret, timeout=30)
        if not answered or code != 200:
            raise RuntimeError('the runner did not list its files (HTTP %s)' % code)
        listing = json.loads(body).get('files')
        if not isinstance(listing, list):
            raise RuntimeError('the runner sent a bad file list')
        self.last_sync = time.time()
        fresh, nbytes = 0, 0
        for item in listing:
            if self.stop.is_set():
                return
            item = item if isinstance(item, dict) else {}
            rel, size, digest = safe_relpath(item.get('path')), item.get('size'), item.get('sha256')
            if rel is None or rel.split('/')[0] == RECORDS or not isinstance(size, int) or size < 0:
                continue
            if item.get('big') or size > self.max_bytes:
                if rel not in self.skipped:
                    say('sync: skipped %s (%.0f MB, over %.0f MB); the final download takes it' % (rel, size / 1e6,
                                                                                                    self.max_mb))
                self.skipped[rel] = size
                continue
            if not isinstance(digest, str) or self.have.get(rel) == (size, digest):
                continue
            dest = self.out.joinpath(*rel.split('/'))
            if self.out.resolve() not in dest.resolve().parents:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if sync_fetch(self.id, self.secret, rel, size, digest, dest, self.stop_by, self.stop):
                self.have[rel] = (size, digest)
                fresh += 1
                nbytes += size
            elif not self.stop.is_set():
                say('sync: %s changed while it was copied; next tick' % rel)
        if fresh:
            say('sync: saved %d new or changed files (%.1f MB); %d files safe in %s' % (fresh, nbytes / 1e6,
                                                                                         len(self.have), self.out))


def protection_text(every, max_mb):
    return ('sync every %g s: files finished before the last sync are safe in --out; the arm running when the VM stops is '
            'lost; a file must stay unchanged for %d s to be taken; files over %g MB wait for the final download and are lost '
            'if the VM stops first' % (every, SYNC_MIN_AGE, max_mb))


# the machine's start-up text (cloud-init)

SECRET_KEYS = ('HF_TOKEN', 'MSOKC_SECRET', 'PROBE_KEY')


def strip_source(text):
    """Python source TEXT without comments and docstrings, and otherwise as it was (no re-printing, so the syntax stays what
    the author wrote: the interpreter on the machine may be older than this one). Comments are cut with the tokenizer, so a
    # inside a string stays; a docstring that is a whole body becomes `pass`."""
    tree = ast.parse(text)
    lines = text.split('\n')
    delete, replace = set(), {}  # 0-based line numbers
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant)
                    and isinstance(first.value.value, str)):
                for n in range(first.lineno - 1, first.end_lineno):
                    delete.add(n)
                if len(node.body) == 1:
                    replace[first.lineno - 1] = ' ' * first.col_offset + 'pass'
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            line, col = token.start
            kept = lines[line - 1][:col].rstrip()
            if kept:
                lines[line - 1] = kept
            else:
                delete.add(line - 1)
    out = []
    for n, line in enumerate(lines):
        if n in replace:
            out.append(replace[n])
        elif n not in delete:
            out.append(line)
    return '\n'.join(out)


def ast_without_docstrings(text):
    """ast.dump of TEXT with docstrings dropped (a test compares it with that of strip_source(TEXT))."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(getattr(first, 'value', None), ast.Constant)
                    and isinstance(first.value.value, str)):
                if len(node.body) > 1:
                    node.body.pop(0)
                else:
                    node.body[0] = ast.Pass()
    return ast.dump(tree)


def runners_tar(paths, strip=False):
    """tar.xz of the runner files in PATHS, the same bytes on every build. STRIP removes comments and docstrings first."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:xz', preset=9 | lzma.PRESET_EXTREME, format=tarfile.PAX_FORMAT) as tar:
        for path in paths:
            data = path.read_bytes()
            if strip:
                data = strip_source(data.decode()).encode()
            info = tarfile.TarInfo(path.name)
            info.size, info.mtime, info.mode, info.uid, info.gid = len(data), 0, 0o644, 0, 0
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def render(files, redact=False):
    """cloud-config text for FILES. REDACT hides secrets and collapses long values: for printing only."""
    lines = ['#cloud-config', 'write_files:']
    for f in files:
        content = f['content']
        if redact:
            if f['path'] == '/opt/msokc/env':
                shown = []
                for line in content.splitlines():
                    key, _, value = line.partition('=')
                    shown.append('%s=%s' % (key, '<hidden, %d chars>' % len(value) if key in SECRET_KEYS or len(value) > 120
                                            else value))
                content = '\n'.join(shown) + '\n'
            elif f.get('b64') or len(content) > 4000 and '\n' not in content.strip():
                content = '<%d chars of base64: the two runners as tar.xz, sha256 %s>\n' % (
                    len(content), hashlib.sha256(base64.b64decode(content)).hexdigest()[:16] if f.get('b64') else '-')
            elif f['path'] == '/opt/msokc/pad':
                content = '<padding, %d chars>\n' % len(content)
        lines += ['  - path: %s' % f['path'], '    owner: root:root', '    permissions: "%s"' % f['perms']]
        if f.get('b64'):
            lines.append('    encoding: b64')
        lines.append('    content: |')
        body = content if content.endswith('\n') else content + '\n'
        lines += [('      ' + line) if line else '' for line in body.splitlines()]
    lines += ['runcmd:', '  - [ bash, -c, "nohup setsid bash /opt/msokc/boot.sh > /var/log/msokc-boot.log 2>&1 &" ]']
    return '\n'.join(lines) + '\n'


def print_calls(calls):
    for number_, (method, url, extra) in enumerate(calls, 1):
        print('  %2d. %-6s %s' % (number_, method, url))
        if isinstance(extra, dict):
            print('        body: ' + json.dumps(extra, indent=2).replace('\n', '\n        '))
        elif extra:
            print('        (%s)' % extra)


# small checks

def credit_from(a, env_name):
    """The balance the owner gave: --credit, else the environment variable ENV_NAME; None when neither is set."""
    value = a.credit if a.credit is not None else os.environ.get(env_name)
    if value in (None, ''):
        return None
    try:
        credit = float(value)
    except ValueError:
        raise Refused('The credit must be a number of dollars') from None
    if not math.isfinite(credit) or credit < 0:
        raise Refused('The credit must be a number of dollars, zero or more')
    return credit


def check_secret_values(root, files, values, markers=()):
    """Refuse a bundle file that holds one of VALUES (longer than 8 bytes) or one of the byte strings MARKERS."""
    values = [v.encode() for v in values if len(v) > 8]
    for name in files:
        data = (root / name).read_bytes()
        if any(v in data for v in values) or any(m in data for m in markers):
            raise Refused('Refusing %s: it holds a credential this tool uses' % name)


def read_uploads(a, files, repo, check_mine):
    """(uploads, ignored): [(path, bytes, sha256)] for --upload files and --upload-ignored files, after the checks.
    CHECK_MINE(repo, names) is the tool's own check for tokens it knows of (it raises Refused)."""
    uploads = []
    ignored = lab_inputs.pick(repo, a.upload_ignored) if a.upload_ignored else []
    if a.upload:
        sent = bp.repo_files(repo, a.upload)
        bp.check_secrets(repo, sent)
        check_mine(repo, sent)
        twice = sorted(set(sent) & set(files))
        if twice:
            raise Refused('Already in the bundle, so not uploaded as well: %s' % ', '.join(twice))
        for rel in sent:
            data = (repo / rel).read_bytes()
            uploads.append((rel, data, hashlib.sha256(data).hexdigest()))
    twice = sorted(set(r for r, _, _ in ignored) & (set(files) | set(r for r, _, _ in uploads)))
    if twice:
        raise Refused('Named twice: %s' % ', '.join(twice))
    uploads += ignored
    if sum(len(d) for _, d, _ in uploads) > bp.UPLOAD_LIMIT:
        raise Refused('The uploads hold more than %d bytes' % bp.UPLOAD_LIMIT)
    return uploads, ignored


# the off-instance guard: a process that deletes the machine at the deadline even if the launcher is gone

def arm_guard(script, instance_id, records, command_args):
    """Start `python SCRIPT guard ...` in a session of its own and wait until it writes its `armed` evidence."""
    evidence, log_path = records / 'guard.json', records / 'guard.log'
    with log_path.open('a' if log_path.exists() else 'x') as log:
        command = [sys.executable, str(script), 'guard', '--instance-id', instance_id, '--evidence', str(evidence),
                   *command_args]
        guard = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(200):
        if guard.poll() is not None:
            raise RuntimeError('The deadline guard exited early; see %s' % log_path)
        try:
            state = json.loads(evidence.read_text())
            if state.get('state') == 'armed' and state.get('instance_id') == instance_id and state.get('pid') == guard.pid:
                return guard
        except (OSError, ValueError):
            pass
        time.sleep(.05)
    raise RuntimeError('The deadline guard did not arm')


def guard_pids(script_name, instance_id):
    """Process ids of running guards of this tool for INSTANCE_ID (not this process)."""
    try:
        listed = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    pids = []
    for line in listed.splitlines():
        pid, _, args = line.strip().partition(' ')
        words = args.split()
        if (script_name in args and 'guard' in words and '--instance-id' in words
                and words[words.index('--instance-id') + 1:][:1] == [instance_id] and pid.isdigit()):
            pids.append(int(pid))
    return [p for p in pids if p != os.getpid()]


def retire_guards(script_name, instance_id, guard=None):
    if guard is not None and guard.poll() is None:
        guard.terminate()
        try:
            guard.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guard.kill()
    for pid in guard_pids(script_name, instance_id):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


# the wait loops and the end of a run

class Cloud:
    """What a tool tells the shared loops about its cloud. A subclass sets the plain attributes and fills the methods.
    Properties read the tool's module constants when asked, so a test that changes a constant changes the loop."""
    name = 'Cloud'  # for messages
    provider = ''  # the job record's provider
    poll = 15  # seconds between loop turns
    api_every = 30  # seconds between reads of the machine's state
    log_every = 30  # seconds between reads of the console or log
    start_limit = 30 * 60  # the runner must answer within this
    lost_limit = 5 * 60  # the runner may stay silent this long
    log_name = 'serial log'  # what the console or log is called in messages
    no_credential_text = 'the VM holds no cloud credential: this tool and the guard delete it'
    stop_reason = 'the cloud took it back, or something else stopped it'
    syncer = None  # set by conclude, so a tool can ask for an extra sync (a Spot notice)

    def check_alive(self, instance_id):
        raise NotImplementedError

    def tunnel_lines(self, since):
        raise NotImplementedError

    def file_lines(self, since):
        raise NotImplementedError

    def destroy(self, rec, secret):
        """Delete everything the job made and verify it; True when verified."""
        raise NotImplementedError

    def failed_operation(self, rec):
        return None

    def ran_at(self, rec):
        return rec['created_epoch']

    def watch(self, rec):
        return None

    def spend_line(self, rec, ended, minutes_up, spent, result):
        raise NotImplementedError

    def cost_note_text(self, spent, rate, minutes_up):
        return ('cost so far: about $%.2f ($%.3f/h for %.1f minutes, creation to verified delete) [est]'
                % (spent, rate, minutes_up))

    def retire_guards(self, instance_id, guard=None):
        raise NotImplementedError


def wait_for_tunnel(cloud, instance_id, secret, stop_by, since, watch=None):
    """Read the console or log until the runner's tagged tunnel answers. Returns the runner's first status."""
    started = time.monotonic()
    last_api = last_log = last_line = -1e9
    url = None
    while True:
        now = time.monotonic()
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the runner answered')
        if now - started > cloud.start_limit:
            raise RuntimeError('The runner did not answer within %d minutes' % (cloud.start_limit // 60))
        if now - last_api >= cloud.api_every:
            last_api = now
            cloud.check_alive(instance_id)
            if watch is not None:
                watch()
        if now - last_log >= cloud.log_every:
            last_log = now
            try:
                url = vp.tunnel_from_log(cloud.tunnel_lines(since), secret) or url
            except RuntimeError as error:
                say('%s read failed: %s' % (cloud.log_name, describe(error)))
        if url:
            vp.TUNNELS[instance_id] = url
            status = bp.runner_status(instance_id, secret)
            if status is not None:
                say('runner answered through the tunnel after %d s' % (time.monotonic() - started))
                return status
        if now - last_line >= 60:
            say('waiting for the VM to start (%d s)%s' % (now - started, '; tunnel seen' if url else ''))
            last_line = now
        time.sleep(cloud.poll)


def wait_for_job(cloud, instance_id, secret, gpu, count, stop_by, since, on_answer=None, watch=None):
    """From the runner's first answer until its job ends; returns the last status."""
    status = wait_for_tunnel(cloud, instance_id, secret, stop_by, since, watch)
    say('bundle %s; %s' % (str(status.get('bundle_sha256'))[:12], cloud.no_credential_text))
    if on_answer is not None:
        on_answer()
    last_ok = last_api = time.monotonic()
    last_line = 0.0
    gpus_checked = topo_checked = False
    state = None
    while True:
        now = time.monotonic()
        if status is not None:
            last_ok = now
            if not gpus_checked and status.get('gpus') is not None:
                say('GPUs: %s; RAM %s' % (bp.check_gpus(status, gpu, count), status.get('ram')))
                gpus_checked = True
            if not topo_checked and (count == 1 or (status.get('vast') or {}).get('topology')):
                topo = vp.check_topology(status, count, False)
                if topo:
                    say('topology: %d GPUs, every pair NVLink: %s' % (topo.get('gpus', 0), topo.get('all_pairs_nvlink')))
                topo_checked = True
            if status.get('state') != state or now - last_line >= 60:
                state = status.get('state')
                tail = (status.get('log_tail') or '').strip().splitlines()
                say('state %s, job %s s, %s' % (state, status.get('job_elapsed_s'), tail[-1][:160] if tail else ''))
                last_line = now
            if state in bp.TERMINAL:
                if not gpus_checked:
                    bp.check_gpus(status, gpu, count)
                if not topo_checked:
                    vp.check_topology(status, count, False)
                return status
        elif now - last_ok > cloud.lost_limit:
            try:
                url = vp.tunnel_from_log(cloud.tunnel_lines(since), secret)  # cloudflared may have come back
            except RuntimeError:
                url = None
            if url and url != vp.TUNNELS.get(instance_id):
                say('the tunnel moved; following it')
                vp.TUNNELS[instance_id] = url
                last_ok = now
            else:
                raise RuntimeError('The runner stopped answering for %d minutes' % (cloud.lost_limit // 60))
        if time.time() >= stop_by:
            raise RuntimeError('The deadline came before the job ended')
        if now - last_api >= cloud.api_every:
            last_api = now
            cloud.check_alive(instance_id)
            if watch is not None:
                watch()
        time.sleep(cloud.poll)
        status = bp.runner_status(instance_id, secret)


def conclude(cloud, rec, arm, prepare, upload_cb, stop_by, fresh=False):
    """From the created machine to its verified delete: the job record, the guard, wait, download, delete and verify,
    summary.json and the spend line. `run` and `attach` both end here. Returns the exit code."""
    instance_id, secret, out = rec['id'], rec['secret'], Path(rec['out'])
    label = rec['label']
    records = out / RECORDS
    gpu, count, rate = rec['gpu'], rec['count'], rec['rate_per_hour']
    guard = failure = final = None
    saved = []
    preempted = False
    minutes_ran = 0.0
    via = 'tunnel'
    since = rec['created_epoch']

    def uploaded():
        upload_cb()
        job_record.update(cloud.provider, instance_id, uploads_sent=True)
    watch = cloud.watch(rec)
    syncer = Syncer(instance_id, secret, out, rec['sync_every'], rec.get('sync_max_mb') or 64, stop_by) \
        if rec.get('sync_every') else None
    cloud.syncer = syncer

    def answered():
        if upload_cb:
            uploaded()
        if syncer is not None:
            syncer.start()
    with vp.tunnel_routes():
        try:
            if fresh:
                job_record.write(rec)
            guard = arm()
            prepare(guard)
            final = wait_for_job(cloud, instance_id, secret, gpu, count, stop_by, since,
                                 answered if (upload_cb or syncer) else None, watch)
            if syncer is not None:
                syncer.finish()  # the final download below overwrites what the sync saved
            bp.write_record(records, 'status.json', final)
            say('job %s (exit code %s); downloading' % (final.get('state'), final.get('exit_code')))
            try:
                saved = bp.download(instance_id, secret, out, stop_by)
            except RuntimeError as error:
                say('tunnel download failed (%s); trying the %s' % (describe(error), cloud.log_name))
                saved, via = vp.files_from_log(cloud.file_lines(since), secret, out), cloud.log_name
                if not saved:
                    raise
            say('downloaded %d files to %s (via the %s)' % (len(saved), out, via))
        except BaseException as error:  # Ctrl-C too: the machine must go
            failure = error
            say('ERROR: %s' % describe(error))
            failed_op = cloud.failed_operation(rec)
            if failed_op:
                records.mkdir(parents=True, exist_ok=True)
                bp.write_record(records, 'failed_operation.json', failed_op)
                say('the failed create operation is saved in %s' % (records / 'failed_operation.json'))
            if syncer is not None:
                syncer.finish()
            if not saved and syncer is not None and syncer.have:
                saved, via = syncer.saved(), 'sync'
            if isinstance(error, VMStopped) and final is None:
                preempted = True
                minutes_ran = (time.time() - cloud.ran_at(rec)) / 60
                last = 'none' if syncer is None or syncer.last_sync is None else time.strftime(
                    '%H:%M:%SZ', time.gmtime(syncer.last_sync))
                big = sorted(syncer.skipped) if syncer is not None else []
                say('PREEMPTED: the VM stopped %.0f minutes after it started running, before the job ended (%s). '
                    'Files saved in %s: %d (last sync %s). The arm running at the stop is lost%s. Deleting the VM now.'
                    % (minutes_ran, cloud.stop_reason, out, len(saved), last,
                       '; %d files over the sync size limit are lost too: %s' % (len(big), ', '.join(big[:5])) if big else ''))
            elif not saved and final is None:
                try:
                    saved = vp.files_from_log(cloud.file_lines(since), secret, out)
                    via = cloud.log_name
                    if saved:
                        say('took %d files from the %s' % (len(saved), cloud.log_name))
                except Exception:
                    pass
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            verified = cloud.destroy(rec, secret)
        finally:
            signal.signal(signal.SIGINT, previous)
    ended = time.time()
    if verified:
        cloud.retire_guards(instance_id, guard)
    minutes_up = (ended - rec['created_epoch']) / 60
    spent = rate * minutes_up / 60
    final = final or {}
    result = '%s%s; %s' % (final.get('state') or 'no result', '' if final.get('exit_code') is None else
                           ' (exit %s)' % final.get('exit_code'), 'delete verified' if verified else
                           'DELETE NOT VERIFIED')
    if preempted:
        result = 'preempted after %.0f minutes; %d files synced; %s' % (
            minutes_ran, len(saved), 'delete verified' if verified else 'DELETE NOT VERIFIED')
    elif failure is not None:
        result += '; error: %s' % describe(failure)[:120]
    line = cloud.spend_line(rec, ended, minutes_up, spent, result)
    summary = dict(instance_id=instance_id, label=label, state=final.get('state'), exit_code=final.get('exit_code'),
                   error=None if failure is None else describe(failure), via=via,
                   files=[dict(path=p, size=s, sha256=d, verified=ok) for p, s, d, ok in saved],
                   destroy_verified=verified, guard_left_armed=not verified, minutes_billed=round(minutes_up, 1),
                   rate_per_hour=rate, cost_so_far=round(spent, 2), credit_before=rec.get('credit_before'),
                   spend_line=line, preempted=preempted, preempted_after_minutes=round(minutes_ran, 1) if preempted else None,
                   sync=None if syncer is None else dict(
                       every_s=syncer.every, max_mb=syncer.max_mb, ticks=syncer.ticks, errors=syncer.errors,
                       files_synced=len(syncer.have), skipped_over_limit=dict(sorted(syncer.skipped.items()))))
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'summary.json', summary)
    (records / 'spend_line.md').write_text(mask(line) + '\n')
    if rec.get('spend_file'):
        with open(rec['spend_file'], 'a') as f:
            f.write(mask(line) + '\n')
    say(cloud.cost_note_text(spent, rate, minutes_up))
    print(mask(line))
    if not verified:
        say('DELETE NOT VERIFIED for %s: the off-instance guard stays armed. Check the %s account now.'
            % (instance_id, cloud.name))
        return 3
    job_record.remove(cloud.provider, instance_id)
    if failure is not None or final.get('state') != 'done' or final.get('exit_code') != 0:
        return 1
    return 0
