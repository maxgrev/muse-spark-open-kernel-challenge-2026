"""Create a fresh H200 for lab sessions, arm the deadline guard first, wait for SSH, upload and verify the source bundle.

  python3 lab_create.py NAME MINUTES BUNDLE.tar.gz

Why: the retained pod is bound to one machine, and the provider refuses to resume it while another renter holds that
machine's GPU. A new pod starts on any free machine. The cost is the 24 GB image download (10 to 15 minutes at the
hourly rate) and the upload of the small bundle.

What it does, in this order:
  1. refuses to run when a pod of the same name or any state file of this NAME exists, or the balance is under $4;
  2. creates one Secure Cloud H200 (image, 100 GB container disk, 2 GB volume, SSH key only) named msokc-h200-NAME;
  3. arms an off-machine deadline guard of MINUTES minutes within five seconds of the creation reply;
  4. waits (up to 25 minutes) for the public SSH port, pins the host key, writes NAME-endpoint.json;
  5. points lab_target.py at the new pod, so lab_ssh.py, lab_batch.py and lab_stop.py work on it;
  6. uploads the bundle, checks its SHA-256 on the pod, extracts it under /workspace/msokc and runs a GPU smoke test.
Any failure after the creation reply stops the pod and verifies the stop. The pod is left running on success: the
caller runs its batch next and stops the pod when the batch ends.
"""
from pathlib import Path
import hashlib
import ipaddress
import json
import math
import os
import re
import subprocess
import sys
import time

import runpod_control as control
import runpod_lab_deadline as cutoff

GPU = Path(__file__).resolve().parent
RATE_LIMIT = 5.60
MIN_BALANCE = 4.0


STOP_WAITS = (2, 2, 3, 4, 5, 6, 8, 10, 12, 15, 15, 20, 20)  # seconds: about 2 minutes in all


def stop_known(pod_id, waits=STOP_WAITS):
    # RunPod can take 30 s or more to show a stopped pod without a runtime (Nov 12: an 18 s loop
    # gave up on a pod the account showed EXITED a minute later), so keep asking for about 2 minutes.
    for attempt in range(len(waits) + 1):
        try:
            stop = cutoff.bounded_api('stop', pod_id)
            status = cutoff.bounded_api('status', pod_id)
        except Exception:
            stop = status = 'worker_error'
        print(json.dumps({'cleanup_pod_id': pod_id, 'cleanup_stop_result': stop, 'cleanup_status': status,
                          'runtime_verified': status == 'stopped'}), file=sys.stderr, flush=True)
        if status == 'stopped':
            return
        if attempt < len(waits):
            time.sleep(waits[attempt])
    raise RuntimeError('Cleanup could not verify shutdown; inspect the account immediately.')


def find_pods(pod_name):
    pods = control.api('query{myself{pods{id name}}}', {})['myself']['pods']
    return [p['id'] for p in pods if p.get('name') == pod_name and isinstance(p.get('id'), str)
            and re.fullmatch(r'[A-Za-z0-9]{1,64}', p['id'])]


def set_target(pod_id):
    old = (GPU / 'lab_target.py').read_text()
    (GPU / ('lab_target_before_' + time.strftime('%H%M%S') + '.py')).write_text(old)
    new = 'POD="%s"\nEXTERNAL_STOP_SECONDS=100*60\n' % pod_id
    tmp = GPU / 'lab_target.py.tmp'
    tmp.write_text(new)
    os.replace(tmp, GPU / 'lab_target.py')


def main(argv):
    name, minutes, bundle = argv[1], float(argv[2]), Path(argv[3])
    pod_name = 'msokc-h200-' + name
    if not re.fullmatch(r'[a-z0-9]{1,16}', name) or not 5 <= minutes <= 100:
        raise RuntimeError('NAME must be short lowercase letters and digits; MINUTES between 5 and 100')
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    expected = (bundle.parent / (bundle.name.replace('.tar.gz', '') + '.sha256')).read_text().split()[0]
    if digest != expected:
        raise RuntimeError('Bundle checksum does not match its .sha256 file')
    suffixes = ('-external-deadline.json', '-external-deadline.log', '-create-intent.json', '-created.json',
                '-endpoint.json', '-awake.json')
    paths = {s: GPU / (name + s) for s in suffixes}
    if any(p.exists() for p in paths.values()):
        raise RuntimeError('Inspect existing %s state before retrying' % name)
    balance = float(control.api('query{myself{clientBalance}}', {})['myself']['clientBalance'])
    if balance < MIN_BALANCE:
        print('balance %.2f is under the $%.0f minimum' % (balance, MIN_BALANCE), file=sys.stderr)
        return 5
    if find_pods(pod_name):
        raise RuntimeError('A pod with this exact name exists; inspect it before retrying.')
    public_key = (GPU / 'runpod_ed25519.pub').read_text().strip()
    startup = (GPU / 'runpod-start-command.txt').read_text().strip()
    if not public_key.startswith('ssh-ed25519 ') or not startup.startswith('bash -lc '):
        raise RuntimeError('SSH public key or startup command did not match the expected form.')
    with paths['-create-intent.json'].open('x') as intent:
        json.dump({'name': pod_name, 'minutes': minutes, 'balance': balance}, intent)
    spec = dict(name=pod_name, cloudType='SECURE', gpuTypeId='NVIDIA H200', gpuCount=1,
                imageName='lmsysorg/sglang:dev-muse-spark-open', containerDiskInGb=100, volumeInGb=2,
                volumeMountPath='/workspace', ports='22/tcp', dockerArgs=startup,
                env=[dict(key='SSH_PUBLIC_KEY', value=public_key)], supportPublicIp=True)
    deadline = time.time() + minutes * 60
    try:
        result = control.api('mutation($input:PodFindAndDeployOnDemandInput!){podFindAndDeployOnDemand(input:$input)'
                             '{id name desiredStatus costPerHr imageName gpuCount volumeInGb}}',
                             {'input': spec})['podFindAndDeployOnDemand']
    except (RuntimeError, KeyError, TypeError) as error:
        message = str(error)
        print(message, file=sys.stderr)
        matches = find_pods(pod_name)
        for pod_id in matches:
            stop_known(pod_id)
        paths['-create-intent.json'].rename(GPU / (name + '-create-failed-' + time.strftime('%H%M%S') + '.json'))
        if matches:
            raise RuntimeError('Creation reply was uncertain; the pod found by name has been stopped.') from None
        print('no pod was created (%s)' % ('no capacity' if 'capacity' in message else 'provider refusal'),
              file=sys.stderr)
        return 4
    pod_id = result.get('id') if isinstance(result, dict) else None
    if not isinstance(pod_id, str) or not re.fullmatch(r'[A-Za-z0-9]{1,64}', pod_id):
        for found in find_pods(pod_name):
            stop_known(found)
        raise RuntimeError('Creation reply lacked an ID; any pod found by name has been stopped.')
    guard = None
    try:
        if result.get('name') != pod_name or result.get('gpuCount') != 1:
            raise RuntimeError('Created pod does not match the request')
        rate = float(result['costPerHr'])
        if not math.isfinite(rate) or not 0 < rate <= RATE_LIMIT:
            raise RuntimeError('Hourly rate %s is outside the approved limit' % rate)
        with paths['-created.json'].open('x') as f:
            json.dump(result | {'deadline_epoch': deadline}, f, indent=2)
        with paths['-external-deadline.log'].open('x') as log:
            guard = subprocess.Popen([sys.executable, str(GPU / 'runpod_lab_deadline.py'), '--pod-id', pod_id,
                                      '--deadline-epoch', str(deadline), '--evidence',
                                      str(paths['-external-deadline.json'])],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        armed = False
        for _ in range(200):
            if guard.poll() is not None:
                raise RuntimeError('Deadline guard exited early')
            if paths['-external-deadline.json'].exists():
                try:
                    state = json.loads(paths['-external-deadline.json'].read_text())
                except json.JSONDecodeError:  # the guard is still writing the file
                    time.sleep(.05)
                    continue
                if state.get('state') == 'armed' and state.get('pod_id') == pod_id and state.get('pid') == guard.pid:
                    armed = True
                    break
            time.sleep(.05)
        if not armed:
            raise RuntimeError('Deadline guard failed to arm')
        awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-s', '-w', str(guard.pid)], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        paths['-awake.json'].write_text(json.dumps(dict(pid=awake.pid, wait_pid=guard.pid, pod_id=pod_id)))
        print(json.dumps(dict(pod_id=pod_id, rate_per_hour=rate, deadline_epoch=deadline, guard_pid=guard.pid)),
              flush=True)
        # wait for the public SSH port (the first start downloads the image)
        started = time.monotonic()
        endpoint = None
        while time.monotonic() - started < 25 * 60:
            status = control.status(pod_id)
            if status is None or status.get('desiredStatus') != 'RUNNING':
                raise RuntimeError('Pod left the RUNNING state while starting')
            ports = [p for p in ((status.get('runtime') or {}).get('ports') or [])
                     if p.get('privatePort') == 22 and p.get('isIpPublic') and p.get('type') == 'tcp']
            if ports:
                if len(ports) != 1:
                    raise RuntimeError('Ambiguous public SSH endpoint')
                endpoint = dict(ports[0], pod_id=pod_id)
                break
            if int(time.monotonic() - started) % 60 < 5:
                print('%s waiting for the pod to start (%d s)' % (time.strftime('%H:%M:%SZ', time.gmtime()),
                                                                  time.monotonic() - started), flush=True)
            time.sleep(5)
        if endpoint is None:
            raise RuntimeError('Public SSH endpoint did not appear within 25 minutes')
        host, port = endpoint['ip'], endpoint['publicPort']
        if not ipaddress.ip_address(host).is_global or type(port) is not int:
            raise RuntimeError('Invalid provider endpoint')
        known = GPU / 'known_hosts'
        until = time.monotonic() + 360
        while True:
            scan = subprocess.run(['ssh-keyscan', '-T', '3', '-t', 'ed25519', '-p', str(port), host],
                                  capture_output=True, timeout=10)
            lines = [l for l in scan.stdout.decode().splitlines() if l.startswith('[%s]:%d ssh-ed25519 ' % (host, port))]
            if lines:
                break
            if time.monotonic() >= until:
                raise RuntimeError('SSH did not answer within six minutes of the port appearing')
            time.sleep(2)
        old = known.read_text() if known.exists() else ''
        if lines[0] not in old.splitlines():
            with known.open('a') as stream:
                stream.write(lines[0] + '\n')
        with paths['-endpoint.json'].open('x') as f:
            json.dump(endpoint, f, indent=2)
        set_target(pod_id)
        options = ['-i', str(GPU / 'runpod_ed25519'), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
                   '-o', 'StrictHostKeyChecking=yes', '-o', 'UserKnownHostsFile=' + str(known),
                   '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15']
        ssh = ['ssh', *options, '-p', str(port), 'root@' + host]
        destination = '/workspace/msokc/' + bundle.name

        def retry(command, limit, seconds):
            # sshd can accept connections a few seconds before the login key is in place
            stop_at = time.monotonic() + seconds
            while subprocess.run(command, timeout=limit).returncode:
                if time.monotonic() >= stop_at:
                    raise RuntimeError('SSH command kept failing: ' + command[0])
                time.sleep(5)

        retry(ssh + ['mkdir -p /workspace/msokc'], 60, 180)
        retry(['scp', *options, '-P', str(port), str(bundle), 'root@%s:%s' % (host, destination)], 300, 60)
        remote = ('set -e; echo "%s  %s" | sha256sum -c; tar --no-same-owner -xzf %s -C /workspace/msokc; '
                  'find /workspace/msokc/h200-workbench -name "._*" -delete; '
                  'mkdir -p /workspace/msokc/h200-workbench/results/lab; '
                  'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; '
                  'export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH; '
                  'python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), '
                  'torch.cuda.get_device_capability(0))"') % (digest, destination, destination)
        subprocess.run(ssh + [remote], check=True, timeout=300)
        print(json.dumps(dict(pod_id=pod_id, ready=True, endpoint=endpoint, bundle_sha256=digest,
                              seconds_to_ready=round(time.monotonic() - started))), flush=True)
        return 0
    except BaseException:
        stop_known(pod_id)
        raise


if __name__ == '__main__':
    try:
        raise SystemExit(main(sys.argv))
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
