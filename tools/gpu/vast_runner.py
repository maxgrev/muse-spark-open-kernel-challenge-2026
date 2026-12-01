"""On-instance runner for vast_pod.py: batch_runner's job and HTTP server, plus what Vast.ai needs.

The instance's start command decodes batch_runner.py (env MSOKC_RUNNER) and this file (env MSOKC_VAST_RUNNER)
into /workspace/job and starts this file. Standard library only, apart from one pinned download (cloudflared).

What it adds to batch_runner.Runner:
1. A way home. Vast maps a container port to a random port on a shared IP, and the machine that runs vast_pod.py
   reaches the internet only through an HTTPS proxy on port 443. So the runner serves on 127.0.0.1 only, and a
   Cloudflare quick tunnel (cloudflared, pinned by SHA-256) carries it to https://<words>.trycloudflare.com.
   The runner prints the tunnel's address to the container log, which vast_pod.py reads through Vast's logs API:
     MSOKC-TUNNEL <url> <tag>    tag = HMAC-SHA256(job secret, url), first 32 hex digits
   and prints a heartbeat with the same fields every 30 s, so the address stays in the log's tail.
   Every request through the tunnel still needs the job secret, as on RunPod.
2. A second way home for small results: when the job ends, if all files under $JOB_OUT come to at most
   LOG_LIMIT bytes, it prints them to the container log as gzip and base64 lines (MSOKC-FILE ...). vast_pod.py
   uses them only when the tunnel fails.
3. A self-destroy. At the deadline it destroys its own instance with the per-instance key Vast puts in env
   CONTAINER_API_KEY (DELETE /api/v0/instances/$CONTAINER_ID/), falling back to a stop. Destroy, not stop: Vast
   bills storage while an instance exists. A forked watchdog does the same two minutes later, in case the main
   process hangs.
4. For more than one GPU, `nvidia-smi topo -m` in /status, with all_pairs_nvlink true only when every pair of
   GPUs shows an NV link.

The job sees neither the MSOKC_* variables nor CONTAINER_API_KEY.
"""
import base64
import gzip
import hashlib
import hmac
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import batch_runner

VAST_VERSION = 'vast_runner/1'
API = 'https://console.vast.ai/api/v0'
CLOUDFLARED_URL = 'https://github.com/cloudflare/cloudflared/releases/download/2025.8.0/cloudflared-linux-amd64'
CLOUDFLARED_SHA256 = 'c7d3a69da0f7b9b1bc1ddcb0597d3552bcd7c15f8bbaba463dc489b94b7544ee'  # fetched Nov 12
TUNNEL_URL = re.compile(r'https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com')
INSTANCE_ID = re.compile(r'[0-9]{1,12}\Z')
HEARTBEAT = 30
LOG_LIMIT = 192 * 1024  # bytes of result files the log may carry
LOG_CHUNK = 3000  # base64 characters per log line
WATCHDOG_GRACE = 120
HIDDEN = ('CONTAINER_API_KEY',)


def tag(secret, text):
    return hmac.new(secret.encode(), text.encode(), hashlib.sha256).hexdigest()[:32]


def emit(line):
    """One line to the container log (Vast's logs API reads it)."""
    print(line, flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # never carry the key to another host
        return None


def vast_call(method, instance_id, key, body=None, timeout=20):
    """(HTTP status, reply) for one call on our own instance with the per-instance key."""
    if not INSTANCE_ID.fullmatch(instance_id or '') or not key:
        return None, {}
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request('%s/instances/%s/' % (API, instance_id), data=data, method=method, headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': VAST_VERSION})
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            code, text = response.getcode(), response.read(65536)
    except urllib.error.HTTPError as error:
        code, text = error.code, error.read(65536) if error.fp else b''
    try:
        reply = json.loads(text) if text else {}
    except ValueError:
        reply = {}
    return code, reply if isinstance(reply, dict) else {}


def destroy_self(instance_id, key, call=vast_call):
    """'destroy' when Vast accepts the destroy (or no longer knows the instance), 'stop' when only a stop
    lands, None when neither does."""
    code, reply = call('DELETE', instance_id, key)
    if code == 200 and reply.get('success') is not False:
        return 'destroy'
    if code == 404:
        return 'destroy'  # already gone
    code, reply = call('PUT', instance_id, key, {'state': 'stopped'})
    if code == 200 and reply.get('success') is not False:
        return 'stop'
    return None


parse_topology = batch_runner.parse_topology  # moved to batch_runner.py (Nov 13)
topology = batch_runner.topology


def fetch_cloudflared(dest, url=CLOUDFLARED_URL, digest=CLOUDFLARED_SHA256, opener=urllib.request.urlopen):
    """Download the pinned cloudflared to DEST; True only if its SHA-256 matches."""
    part = dest + '.part'
    sha = hashlib.sha256()
    try:
        with opener(urllib.request.Request(url, headers={'User-Agent': VAST_VERSION}), timeout=120) as response, \
                open(part, 'wb') as f:
            for block in iter(lambda: response.read(1 << 20), b''):
                sha.update(block)
                f.write(block)
    except (OSError, ValueError):
        return False
    if not hmac.compare_digest(sha.hexdigest(), digest):
        os.unlink(part)
        return False
    os.chmod(part, 0o755)
    os.replace(part, dest)
    return True


def result_lines(runner, secret, limit=LOG_LIMIT):
    """Log lines carrying every result file, or [] when they come to more than LIMIT bytes."""
    files = runner.list_files()
    if not files or sum(f['size'] for f in files) > limit:
        return []
    lines = []
    for item in files:
        f = runner.open_file(item['path'])
        if f is None:
            continue
        with f:
            data = f.read(limit + 1)
        if hashlib.sha256(data).hexdigest() != item['sha256']:
            continue  # changed since it was listed
        text = base64.b64encode(gzip.compress(data, 9, mtime=0)).decode()
        parts = [text[i:i + LOG_CHUNK] for i in range(0, len(text), LOG_CHUNK)] or ['']
        for i, part in enumerate(parts):
            lines.append('MSOKC-FILE %d %d %s %d %s %s' % (i, len(parts), item['sha256'], item['size'],
                                                            urllib.parse.quote(item['path']), part))
    manifest = json.dumps(sorted((f['path'], f['size'], f['sha256']) for f in files))
    lines.append('MSOKC-FILES-END %d %s' % (len(files), tag(secret, manifest)))
    return lines


class VastRunner(batch_runner.Runner):
    def __init__(self, env, root=batch_runner.ROOT, **kwargs):
        super().__init__(env, root=root, **kwargs)
        self.pod_id = env.get('CONTAINER_ID', '')
        self._pod_key = env.get('CONTAINER_API_KEY', '')
        self.stop.update(runpodctl=None, pod_id=bool(INSTANCE_ID.fullmatch(self.pod_id)),
                         pod_key=bool(self._pod_key), method='vast destroy')
        self.tunnel = None
        self.topo = None
        self.destroy = destroy_self

    def stop_pod(self, run=None, ask=None):
        """One round of destroying this instance. Returns 'destroy', 'stop' or None."""
        if not INSTANCE_ID.fullmatch(self.pod_id) or not self._pod_key:
            return None
        try:
            return self.destroy(self.pod_id, self._pod_key)
        except Exception:  # any network or reply failure: try again next round
            return None

    def status(self):
        report = super().status()
        with self.lock:
            report['vast'] = {'runner': VAST_VERSION, 'instance_id': self.pod_id, 'tunnel': self.tunnel,
                              'topology': self.topo}
        return report

    def heartbeat_line(self):
        with self.lock:
            url, state = self.tunnel, self.state
        if url:
            return 'MSOKC-HB %.0f %s %s %s' % (self.mono() - self.started_mono, state, url, tag(self.secret, url))
        return 'MSOKC-HB %.0f %s none -' % (self.mono() - self.started_mono, state)


def run_tunnel(runner, binary, port, popen=subprocess.Popen, sleep=time.sleep, rounds=None):
    """Keep a quick tunnel to 127.0.0.1:PORT up; print each new address."""
    done = 0
    while rounds is None or done < rounds:
        done += 1
        try:
            proc = popen([binary, 'tunnel', '--no-autoupdate', '--url', 'http://127.0.0.1:%d' % port],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as error:
            runner.event('cloudflared did not start: %s' % error)
            sleep(30)
            continue
        for line in proc.stdout:
            match = TUNNEL_URL.search(line)
            if match and match.group(0) != runner.tunnel:
                runner.update(tunnel=match.group(0))
                runner.event('tunnel up')
                emit('MSOKC-TUNNEL %s %s' % (match.group(0), tag(runner.secret, match.group(0))))
        proc.wait()
        runner.update(tunnel=None)
        runner.event('tunnel down (cloudflared exit %s)' % proc.returncode)
        emit('MSOKC-TUNNEL-DOWN')
        sleep(10)


def watchdog(instance_id, key, stop_at, mono=time.monotonic, sleep=time.sleep, destroy=destroy_self, rounds=20):
    """The forked second stop: destroy the instance WATCHDOG_GRACE seconds after the deadline."""
    while mono() < stop_at + WATCHDOG_GRACE:
        sleep(min(30.0, max(0.05, stop_at + WATCHDOG_GRACE - mono())))
    for _ in range(rounds):
        try:
            if destroy(instance_id, key) == 'destroy':
                return 'destroy'
        except Exception:
            pass
        sleep(30)
    return None


def take_env(environ):
    """batch_runner.take_env, and CONTAINER_API_KEY leaves ENVIRON too."""
    env = batch_runner.take_env(environ)
    for name in HIDDEN:
        environ.pop(name, None)
    return env


def main():
    env = take_env(os.environ)
    runner = VastRunner(env, root=env.get('MSOKC_ROOT', batch_runner.ROOT))
    emit('MSOKC-START %s instance %s' % (VAST_VERSION, runner.pod_id if runner.stop['pod_id'] else 'unknown'))
    if runner.stop['pod_id'] and runner.stop['pod_key'] and os.fork() == 0:
        try:
            watchdog(runner.pod_id, runner._pod_key, runner.stop_at)
        finally:
            os._exit(0)

    def on_term(signum, frame):  # as PID 1 the default action would be ignored
        runner.kill_job(grace=5)
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)
    port = int(env.get('MSOKC_PORT', '8765'))
    if batch_runner.SECRET_FORM.fullmatch(runner.secret):
        try:
            server = batch_runner.make_server(runner, port, env.get('MSOKC_BIND', '127.0.0.1'))
            threading.Thread(target=server.serve_forever, daemon=True).start()
        except (OSError, ValueError) as error:
            runner.event('HTTP server failed: %s' % error)
        binary = os.path.join(runner.root, 'cloudflared')
        if fetch_cloudflared(binary):
            threading.Thread(target=run_tunnel, args=(runner, binary, port), daemon=True).start()
        else:
            runner.event('cloudflared download failed or its SHA-256 did not match')
            emit('MSOKC-TUNNEL-FAILED download')
    else:
        runner.event('MSOKC_SECRET is missing or malformed; HTTP stays off')

    def beat():
        while True:
            emit(runner.heartbeat_line())
            time.sleep(HEARTBEAT)
    threading.Thread(target=beat, daemon=True).start()
    runner.update(gpus=batch_runner.gpu_facts(), ram=batch_runner.ram_facts())
    if env.get('MSOKC_TOPO') == '1':
        runner.update(topo=topology())
    runner.start(env, dict(os.environ))
    for line in result_lines(runner, runner.secret):
        emit(line)
    runner.hold()
    while True:
        time.sleep(3600)


if __name__ == '__main__':
    sys.exit(main())
