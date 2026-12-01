"""Start and stop a queue pod on Vast.ai: one instance that runs many jobs, one at a time, for lane agents.
The operator's tool; it needs env VAST_API_KEY. Agents use pod_queue.py, which needs no key.

  python3 tools/gpu/queue_pod.py start --name NAME --gpu h200|h100 --count 1|8 --minutes N
          [--offer ID] [--interruptible [--bid X]] [--max-price X] [--disk-gb N] [--min-ram-gb N]
          [--min-reliability R] [--min-down-mbps M] [--any-host] [--allow-no-nvlink] [--spend-file PATH] [--dry-run]
  python3 tools/gpu/queue_pod.py stop --name NAME [--spend-file PATH]
  python3 tools/gpu/queue_pod.py adopt --name NAME [--spend-file PATH]
  python3 tools/gpu/queue_pod.py status --name NAME

`start` stays in the foreground for the pod's whole life (run it in the background):
  1. Prices and picks an offer and checks the credit floor exactly as vast_pod.py run does.
  2. Creates the instance with the deadline (now + N minutes) already in its env, the runners
     (batch_runner, vast_runner, queue_runner) and a fresh per-pod secret. At once it writes the job record
     ~/.msokc-jobs/vast-INSTANCE.json (owner-only; job_record.py), so that `vast_pod.py list` shows the pod and
     `stop` and `adopt` work before pod.json exists. Arms the off-instance guard.
  3. Waits for the tunnel, checks the GPUs (and NVLink on every pair for 8), then writes
     ~/.msokc-queue/NAME/pod.json (owner-only: tunnel address, secret, deadline; no provider key) so that
     pod_queue.py can reach the queue.
  4. Watches the pod: follows the tunnel if it moves (and rewrites pod.json), and appends one line per finished
     job to results/queue/NAME/queue.log.
  5. At N minutes less 20 s, on `stop`, on Ctrl-C, or when the pod dies or stays unreachable for 10 minutes: logs
     the last jobs, destroys the instance and verifies it, writes the pod's spend line (results/queue/NAME/spend.md,
     and --spend-file), and removes pod.json.
The pod destroys itself at the deadline whatever happens here, and the guard does too; nothing on the queue side
can move the deadline.

After a restart of the machine, `start`'s process is gone (and the guard with it) but the pod runs on, and so does
its queue: agents still submit through pod.json, and `pod_queue.py fetch` downloads finished jobs' files.
  stop   destroys the pod by the instance id in pod.json (or the job record) when the controller is dead: the same
         verification, the same spend line, then removes pod.json and the record.
  adopt  does what the dead controller left undone: arms the guard again, follows the tunnel if it moved (and
         rewrites pod.json), logs finished jobs to queue.log, and at N minutes less 20 s, on Ctrl-C or on `stop`
         ends as `start` does. Run it in the background. Refused while a controller lives.

Exit codes: 0 destroy verified; 2 refused before creating anything; 3 destroy NOT verified (the guard stays armed);
4 Vast created no instance; 1 anything else, destroy verified (`adopt` of a pod already gone: 1).
"""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import time
import traceback

import batch_pod as bp
import job_record
from batch_pod import Refused, describe, mask, say
import pod_queue
import vast_pod as vp

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
QUEUE_RUNNER = HERE / 'queue_runner.py'
LABEL_PREFIX = 'msokc-queue-'
QSTART = ("bash -c 'mkdir -p /workspace/job && cd /workspace/job"
          " && printf %s \"$MSOKC_RUNNER\" | base64 -d | gzip -dc > batch_runner.py"
          " && printf %s \"$MSOKC_VAST_RUNNER\" | base64 -d | gzip -dc > vast_runner.py"
          " && printf %s \"$MSOKC_QUEUE_RUNNER\" | base64 -d | gzip -dc > queue_runner.py"
          " && export PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH && exec python3 queue_runner.py'")
WATCH_SECONDS = 15
END_EARLY = 20  # the controller closes the queue this many seconds before the deadline
UNREACHABLE_LIMIT = 10 * 60
FACTS_LIMIT = 180
STOP_WAIT = 8 * 60
LOG_HEADER = ('| UTC end | Pod | Job | Who | State | Exit | Seconds | Output folder | Command |\n'
              '|---|---|---|---|---|---|---|---|---|\n')

STOPPING = []  # set by SIGTERM or SIGINT
OPEN = []  # set once the queue is open; before that a stop request interrupts at once


class StopRequested(Exception):
    pass


def on_stop(signum, frame):
    STOPPING.append(signum)
    if not OPEN:
        raise StopRequested('stopped by the operator before the queue opened')


def margin_for(minutes):
    """Seconds before the deadline by which every job must end, so its files can come home."""
    return int(min(300, max(60, minutes * 12)))


def records_root(name):
    return REPO / 'results' / 'queue' / name


def pod_file(name):
    return pod_queue.home() / name / 'pod.json'


def write_pod(name, pod):
    folder = pod_queue.home() / name
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(pod_queue.home(), 0o700)
    os.chmod(folder, 0o700)
    tmp = folder / 'pod.json.tmp'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(pod, f, indent=2)
    os.replace(tmp, folder / 'pod.json')


def controller_alive(pod):
    pid = pod.get('controller_pid')
    try:
        with open('/proc/%d/cmdline' % int(pid), 'rb') as f:
            words = f.read().split(b'\0')
    except (OSError, TypeError, ValueError):
        return False
    return any(w.endswith(b'queue_pod.py') for w in words) and b'start' in words


def queue_env(secret, deadline, minutes, margin, count):
    bundle, digest = bp.build_bundle(REPO, [])
    env = vp.instance_env(bundle, digest, 'queue', secret, deadline, minutes, margin, count)
    env.append(('MSOKC_QUEUE_RUNNER', base64.b64encode(gzip.compress(QUEUE_RUNNER.read_bytes(), 9,
                                                                       mtime=0)).decode()))
    return env


def queue_body(label, image, disk_gb, env, bid):
    body = vp.create_body(label, image, disk_gb, env, bid)
    body['args_str'] = QSTART
    return body


class Log:
    """results/queue/NAME/queue.log: one line per finished job, each written once."""

    def __init__(self, name, label):
        self.path = records_root(name) / 'queue.log'
        self.label = label
        self.done = set()
        try:  # `adopt` goes on with a log an earlier controller began
            for line in self.path.read_text().splitlines():
                cells = [c.strip() for c in line.split('|')]
                if len(cells) > 4 and cells[2] == label:
                    self.done.add(cells[3])
        except OSError:
            pass

    def add(self, jobs, final=False):
        lines = []
        for job in jobs:
            if not isinstance(job, dict) or job.get('id') in self.done:
                continue
            state = job.get('state')
            if state not in pod_queue.TERMINAL:
                if not final:
                    continue
                state = '%s, then the pod stopped' % state
            self.done.add(job.get('id'))
            cells = [time.strftime('%H:%M:%S', time.gmtime()), self.label, job.get('id'), job.get('who'), state,
                     job.get('exit_code'), job.get('seconds'), job.get('out'), job.get('cmd')]
            lines.append('| ' + ' | '.join(str(c).replace('|', '/').replace('\n', ' ')[:400] for c in cells) + ' |\n')
        if lines:
            new = not self.path.exists()
            with self.path.open('a') as f:
                if new:
                    f.write(LOG_HEADER)
                f.write(mask(''.join(lines)))
        return len(lines)


def poll_jobs(instance_id, secret):
    answered, code, body = bp.proxy_get(instance_id, '/jobs', secret)
    if not answered or code != 200:
        return None
    try:
        return json.loads(body).get('jobs') or []
    except (ValueError, AttributeError):
        return None


def wait_for_facts(instance_id, secret, status, gpu, count, allow_no_nvlink):
    until = time.monotonic() + FACTS_LIMIT
    while status.get('gpus') is None or (count > 1 and not (status.get('vast') or {}).get('topology')):
        if time.monotonic() > until:
            raise RuntimeError('The runner did not report its GPUs within %d s' % FACTS_LIMIT)
        time.sleep(vp.POLL_SECONDS)
        status = bp.runner_status(instance_id, secret) or status
    say('GPUs: %s; RAM %s' % (bp.check_gpus(status, gpu, count), status.get('ram')))
    topo = vp.check_topology(status, count, allow_no_nvlink)
    if topo:
        say('topology: %d GPUs, every pair NVLink: %s' % (topo.get('gpus', 0), topo.get('all_pairs_nvlink')))
    return status


def watch(name, instance_id, secret, deadline, log, pod):
    """Until the deadline, a stop, or a dead or lost pod. Returns why it ended."""
    last_ok = last_api = time.monotonic()
    while True:
        if STOPPING:
            return 'stopped by the operator'
        if time.time() >= deadline - END_EARLY:
            return 'deadline'
        now = time.monotonic()
        if now - last_api >= vp.API_EVERY:
            last_api = now
            try:
                vp.check_alive(instance_id, runner_seen=last_ok)  # a queue that answers is alive, whatever Vast reads
            except RuntimeError as error:
                return 'the pod died: %s' % describe(error)
        jobs = poll_jobs(instance_id, secret)
        if jobs is not None:
            last_ok = now
            log.add(jobs)
        elif now - last_ok > vp.LOST_LIMIT:
            try:
                url = vp.tunnel_from_log(vp.logs_text(instance_id), secret)
            except RuntimeError:
                url = None
            if url and url != vp.TUNNELS.get(instance_id):
                say('the tunnel moved; following it')
                vp.TUNNELS[instance_id] = url
                write_pod(name, dict(pod, url=url))
                pod['url'] = url
            if now - last_ok > UNREACHABLE_LIMIT:
                return 'the queue was unreachable for %d minutes' % (UNREACHABLE_LIMIT // 60)
        time.sleep(WATCH_SECONDS)


def cmd_start(a):
    name, gpu, count, minutes = a.name, a.gpu, a.count, a.minutes
    if not pod_queue.NAME.fullmatch(name):
        raise Refused('--name takes up to 32 lowercase letters, digits and hyphens')
    if not vp.MIN_MINUTES <= minutes <= vp.MAX_MINUTES:
        raise Refused('--minutes must be between %d and %d' % (vp.MIN_MINUTES, vp.MAX_MINUTES))
    if a.bid is not None and not a.interruptible:
        raise Refused('--bid needs --interruptible')
    if pod_file(name).exists():
        try:
            old = json.loads(pod_file(name).read_text())
        except (OSError, ValueError):
            old = {}
        if controller_alive(old):
            raise Refused('Queue pod %s is up already (controller pid %s)' % (name, old.get('controller_pid')))
        raise Refused('%s is left from a pod whose controller is gone; run `queue_pod.py stop --name %s` first'
                      % (pod_file(name), name))
    disk_gb = a.disk_gb or (200 if count == 1 else 800)
    min_ram_gb = a.min_ram_gb if a.min_ram_gb is not None else (1300 if count == 8 else 0)
    vp.credential()
    secret = secrets.token_hex(32)
    bp.SECRETS.append(secret)
    margin = margin_for(minutes)
    label = LABEL_PREFIX + name + '-' + time.strftime('%Y%m%d-%H%M%S', time.gmtime())

    credit = vp.read_credit()
    offers = vp.search(gpu, count, a.interruptible)
    offer = vp.choose(offers, a, disk_gb, min_ram_gb)
    bid = None
    if a.interruptible:
        bid = a.bid if a.bid is not None else offer['min_bid']
        if bid < offer['min_bid']:
            raise Refused('--bid $%.2f is under the offer\'s minimum $%.2f' % (bid, offer['min_bid']))
    trial = queue_body(label, a.image, disk_gb, queue_env(secret, time.time() + minutes * 60, minutes, margin,
                                                          count), bid)
    env_bytes = vp.env_size(trial['env'])
    say('env %d bytes (budget %d)' % (env_bytes, vp.ENV_BUDGET))
    if env_bytes > vp.ENV_BUDGET:
        raise Refused('The env would be %d bytes; Vast refuses more than 32 KB' % env_bytes)
    rate = vp.hourly(offer, disk_gb, bid)
    once = vp.IMAGE_GB * offer['down_per_gb']
    refusal = None
    try:
        cost = vp.money_check(credit, rate, minutes, count, a.max_price, once)
    except Refused as error:
        if not a.dry_run:
            raise
        cost, refusal = rate * minutes / 60 + once, str(error)
    kind = 'interruptible' if a.interruptible else 'on-demand'
    say('credit $%.2f; offer %s: %d x %s %s at $%.2f/h (%s, %s, reliability %.3f); %g minutes cost at most $%.2f, '
        'leaving $%.2f' % (credit, offer['id'], count, vp.GPUS[gpu], kind, rate, offer['where'],
                           'verified' if offer['verified'] else 'unverified', offer['reliability'], minutes, cost,
                           credit - cost))
    plan = dict(name=name, label=label, offer=offer, gpu=vp.GPUS[gpu], count=count, kind=kind, bid=bid,
                minutes=minutes, margin_s=margin, image=bp.IMAGES[a.image], disk_gb=disk_gb, min_ram_gb=min_ram_gb,
                env_bytes=env_bytes, credit=credit, rate_per_hour=rate, planned_cost=round(cost, 2))
    if a.dry_run:
        print(mask(json.dumps(dict(plan, dry_run=True, refused=refusal), indent=2)))
        return 2 if refusal else 0
    records = records_root(name) / label
    records.mkdir(parents=True, exist_ok=True)
    bp.write_record(records, 'plan.json', plan)

    deadline = time.time() + minutes * 60
    body = queue_body(label, a.image, disk_gb, queue_env(secret, deadline, minutes, margin, count), bid)
    created_at = time.time()
    try:
        reply = vp.api('PUT', '/asks/%s/' % offer['id'], body=body, timeout=60)
        instance_id = str(reply.get('new_contract')) if isinstance(reply, dict) else ''
        if not vp.INSTANCE_ID.fullmatch(instance_id) or reply.get('success') is False:
            raise RuntimeError('The creation reply had no instance id')
    except BaseException as error:
        return vp.destroy_found(label, error)

    rec = dict(provider='vast', id=instance_id, label=label, secret=secret, out=str(records_root(name)),
               deadline_epoch=deadline, gpu=gpu, count=count, rate_per_hour=rate, once=once, created_epoch=created_at,
               purpose='queue pod %s' % name, spend_file=str(Path(a.spend_file).absolute()) if a.spend_file else None,
               uploads_sent=True, allow_no_nvlink=a.allow_no_nvlink, kind=kind, where=offer['where'], minutes=minutes,
               credit_before=credit, queue=name, margin_s=margin)
    return supervise(rec, records)


def supervise(rec, records, resumed=False):
    """From the created instance to its verified destroy: the job record, the guard, the tunnel, pod.json, the
    watch, the destroy, the spend line. `start` runs it for a new pod, `adopt` (RESUMED) for one whose controller
    died. Returns the exit code."""
    name, label, instance_id, secret = rec['queue'], rec['label'], rec['id'], rec['secret']
    deadline, margin, gpu, count = rec['deadline_epoch'], rec['margin_s'], rec['gpu'], rec['count']
    rate, once, kind, created_at = rec['rate_per_hour'], rec['once'], rec['kind'], rec['created_epoch']
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, on_stop)
    guard = None
    failure = None
    why = None
    log = Log(name, label)
    pod = None
    with vp.tunnel_routes():
        try:
            job_record.write(rec)
            if resumed:
                vp.retire_guards(instance_id)  # the guard from before the restart is gone; one that is not must not double up
            guard = vp.arm_guard(instance_id, deadline, records)
            say('%s instance %s; guard %d armed for %s UTC'
                % ('adopted' if resumed else 'created', instance_id, guard.pid,
                   time.strftime('%H:%M', time.gmtime(deadline))))
            record = vp.first_record(instance_id)
            if not resumed:
                bp.write_record(records, 'instance.json', dict(
                    {k: record.get(k) for k in ('id', 'label', 'machine_id', 'num_gpus', 'gpu_name', 'dph_total',
                                                'actual_status', 'is_bid', 'disk_space', 'geolocation')},
                    deadline_epoch=deadline, guard_pid=guard.pid, created_epoch=created_at))
                if record.get('label') not in (None, label) or int(vp.number(record.get('num_gpus'), count)) != count:
                    raise RuntimeError('The created instance does not match the request')
                actual = vp.number(record.get('dph_total'), rate)
                if not 0 < actual <= rate * 1.05 + 0.05:
                    raise RuntimeError('The instance costs $%.3f/h; the offer said $%.3f/h' % (actual, rate))
            status = vp.wait_for_tunnel(instance_id, secret, deadline - END_EARLY, gpu, count)
            if STOPPING:
                raise RuntimeError('stopped by the operator before the queue opened')
            status = wait_for_facts(instance_id, secret, status, gpu, count, rec.get('allow_no_nvlink', False))
            pod = dict(name=name, label=label, instance_id=instance_id, url=vp.TUNNELS[instance_id], secret=secret,
                       deadline_epoch=deadline, job_deadline_epoch=deadline - margin, controller_pid=os.getpid(),
                       gpu=vp.GPUS[gpu], count=count, rate_per_hour=rate, created_epoch=created_at,
                       where=rec.get('where', '?'), kind=kind, once=once)
            write_pod(name, pod)
            OPEN.append(1)
            say('queue %s is open until %s UTC (jobs must end by %s): python3 tools/gpu/pod_queue.py submit --pod %s '
                '...' % (name, time.strftime('%H:%M', time.gmtime(deadline)),
                         time.strftime('%H:%M', time.gmtime(deadline - margin)), name))
            why = watch(name, instance_id, secret, deadline, log, pod)
            say('closing the queue: %s' % why)
        except BaseException as error:
            failure = error
            say('ERROR: %s' % describe(error))
        if pod is not None:
            write_pod(name, dict(pod, state='stopping'))
        try:
            jobs = poll_jobs(instance_id, secret) if instance_id in vp.TUNNELS else None
            if jobs:
                log.add(jobs, final=True)
        except Exception:
            pass
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)  # nothing may cut the destroy short
        verified = vp.destroy_and_verify(instance_id, secret)
    ended = time.time()
    if verified:
        vp.retire_guards(instance_id, guard)
        try:
            pod_file(name).unlink()
        except OSError:
            pass
    code = finish(name, label, instance_id, count, gpu, kind, rate, rec.get('where', '?'), created_at, ended, once,
                  len(log.done), verified, failure or why, rec.get('spend_file'), records, rec.get('credit_before'))
    if verified:
        job_record.remove('vast', instance_id)
    return code


def finish(name, label, instance_id, count, gpu, kind, rate, where, created_at, ended, once, jobs, verified, why,
           spend_file, records, credit_before=None):
    minutes_up = (ended - created_at) / 60
    spent = rate * minutes_up / 60 + once
    try:
        credit_now = vp.read_credit()
    except (RuntimeError, Refused):
        credit_now = None
    result = '%d jobs; %s; %s' % (jobs, describe(why) if isinstance(why, BaseException) else (why or 'ended'),
                                  'destroy verified' if verified else 'DESTROY NOT VERIFIED')
    line = vp.spend_line(created_at, ended, instance_id, count, gpu, kind, rate, where, minutes_up, spent,
                         'queue pod %s' % name, result)
    records_root(name).mkdir(parents=True, exist_ok=True)
    spend = records_root(name) / 'spend.md'
    with spend.open('a') as f:
        f.write(mask(line) + '\n')
    if spend_file:
        with open(spend_file, 'a') as f:
            f.write(mask(line) + '\n')
    if records is not None:
        bp.write_record(records, 'summary.json', dict(
            instance_id=instance_id, label=label, jobs_logged=jobs, ended_because=describe(why) if isinstance(
                why, BaseException) else why, destroy_verified=verified, guard_left_armed=not verified,
            minutes_billed=round(minutes_up, 1), rate_per_hour=rate, cost_so_far=round(spent, 2),
            credit_before=credit_before, credit_now=credit_now, spend_line=line))
    say('cost: about $%.2f ($%.3f/h for %.1f minutes, creation to verified destroy); credit now %s'
        % (spent, rate, minutes_up, 'unknown' if credit_now is None else '$%.2f' % credit_now))
    print(mask(line))
    if not verified:
        say('DESTROY NOT VERIFIED for %s: the guard stays armed. Check the Vast account now.' % instance_id)
        return 3
    return 0 if why in ('deadline', 'stopped by the operator') else 1


def pod_from_record(rec):
    """What pod.json would say, from the job record: for a pod whose controller died before it wrote pod.json."""
    return dict(name=rec['queue'], label=rec['label'], instance_id=rec['id'], url=None, secret=rec['secret'],
                deadline_epoch=rec['deadline_epoch'], controller_pid=None, gpu=vp.GPUS[rec['gpu']],
                count=rec['count'], rate_per_hour=rec['rate_per_hour'], created_epoch=rec['created_epoch'],
                where=rec.get('where', '?'), kind=rec.get('kind', 'on-demand'), once=rec.get('once', 0.0))


def record_from_pod(name, pod, spend_file=None):
    """A job record for a pod that started before job records existed."""
    keys = {v: k for k, v in vp.GPUS.items()}
    return dict(provider='vast', id=str(pod['instance_id']), label=pod.get('label'), secret=pod['secret'],
                out=str(records_root(name)), deadline_epoch=pod['deadline_epoch'], gpu=keys.get(pod.get('gpu'), 'h200'),
                count=int(pod.get('count', 1)), rate_per_hour=float(pod.get('rate_per_hour', 0)),
                once=float(pod.get('once', 0.0)), created_epoch=float(pod.get('created_epoch', time.time())),
                purpose='queue pod %s' % name, spend_file=spend_file, uploads_sent=True, allow_no_nvlink=False,
                kind=pod.get('kind', 'on-demand'), where=pod.get('where', '?'), queue=name,
                margin_s=int(pod['deadline_epoch'] - pod.get('job_deadline_epoch', pod['deadline_epoch'] - 60)))


def load_pod(name):
    """(pod.json as a dict or None, the job record or None); Refused if neither exists."""
    try:
        pod = json.loads(pod_file(name).read_text())
    except (OSError, ValueError):
        pod = None
    rec = job_record.find_queue(name)
    if pod is None and rec is None:
        raise Refused('No queue pod named %s is up' % name)
    return pod, rec


def cmd_stop(a):
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    pod, rec = load_pod(a.name)
    pod = pod or pod_from_record(rec)  # the controller died before it wrote pod.json
    if controller_alive(pod):
        say('asking the controller (pid %s) to close the queue and destroy the pod' % pod['controller_pid'])
        os.kill(int(pod['controller_pid']), signal.SIGTERM)
        until = time.monotonic() + STOP_WAIT
        while controller_alive(pod) and time.monotonic() < until:
            time.sleep(2)
        if controller_alive(pod):
            say('the controller is still working after %d minutes; see its output' % (STOP_WAIT // 60))
            return 3
        if pod_file(a.name).exists():
            say('the controller ended without a verified destroy; destroying here')
        else:
            say('stopped; the spend line is in %s' % (records_root(a.name) / 'spend.md'))
            return 0
    else:
        say('no controller runs for %s; destroying the instance by its id' % a.name)
    vp.credential()
    instance_id = str(pod.get('instance_id'))
    if not vp.INSTANCE_ID.fullmatch(instance_id):
        raise Refused('pod.json names no instance')
    bp.SECRETS.append(str(pod.get('secret')))
    if pod.get('url'):
        vp.TUNNELS[instance_id] = pod.get('url')
    log = Log(a.name, pod.get('label'))
    with vp.tunnel_routes():
        try:
            jobs = poll_jobs(instance_id, pod.get('secret')) if pod.get('url') else None
            if jobs:
                log.add(jobs, final=True)
        except Exception:
            pass
        verified = vp.destroy_and_verify(instance_id, pod.get('secret'))
    if verified:
        vp.retire_guards(instance_id)
        try:
            pod_file(a.name).unlink()
        except OSError:
            pass
    records = records_root(a.name) / str(pod.get('label'))
    code = finish(a.name, pod.get('label'), instance_id, int(pod.get('count', 1)),
                  {v: k for k, v in vp.GPUS.items()}.get(pod.get('gpu'), 'h200'), pod.get('kind', 'on-demand'),
                  float(pod.get('rate_per_hour', 0)), pod.get('where', '?'), float(pod.get('created_epoch', time.time())),
                  time.time(), float(pod.get('once', 0.0)), len(log.done), verified, 'stopped by the operator',
                  a.spend_file or (rec or {}).get('spend_file'), records if records.is_dir() else None)
    if verified:
        job_record.remove('vast', instance_id)
    return code


def cmd_adopt(a):
    """Do what a dead controller left undone: the guard, the tunnel, queue.log, and the destroy at the deadline."""
    if not pod_queue.NAME.fullmatch(a.name):
        raise Refused('Bad pod name')
    pod, rec = load_pod(a.name)
    if pod is not None and controller_alive(pod):
        raise Refused('Queue pod %s has a controller (pid %s); `stop` ends it, `adopt` is for a dead one'
                      % (a.name, pod.get('controller_pid')))
    if rec is None:
        rec = record_from_pod(a.name, pod, a.spend_file and str(Path(a.spend_file).absolute()))
    elif a.spend_file:
        rec = dict(rec, spend_file=str(Path(a.spend_file).absolute()))
    vp.credential()
    bp.SECRETS.append(rec['secret'])
    if vp.gone(rec['id']):
        say('instance %s is already gone; removed its pod.json and job record. No spend line: its end time is '
            'unknown; add one from the account.' % rec['id'])
        vp.retire_guards(rec['id'])
        try:
            pod_file(a.name).unlink()
        except OSError:
            pass
        job_record.remove('vast', rec['id'])
        return 1
    records = records_root(a.name) / str(rec['label'])
    records.mkdir(parents=True, exist_ok=True)
    say('adopting queue pod %s (instance %s); run this in the background' % (a.name, rec['id']))
    return supervise(rec, records, resumed=True)


def cmd_status(a):
    pod = pod_queue.load(a.name)
    report = {k: v for k, v in pod.items() if k != 'secret'}
    report['controller_alive'] = controller_alive(pod)
    report['deadline_utc'] = time.strftime('%H:%M:%S', time.gmtime(pod['deadline_epoch']))
    print(mask(json.dumps(report, indent=2)))
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('start', help='create a queue pod and watch it until it ends')
    s.add_argument('--name', required=True)
    s.add_argument('--gpu', choices=sorted(vp.GPUS), required=True)
    s.add_argument('--count', type=int, choices=(1, 8), default=1)
    s.add_argument('--minutes', type=float, required=True, help='the pod\'s whole life; nothing extends it')
    s.add_argument('--offer')
    s.add_argument('--interruptible', action='store_true')
    s.add_argument('--bid', type=float)
    s.add_argument('--max-price', type=float)
    s.add_argument('--disk-gb', type=int, help='default 200 for 1 GPU, 800 for 8')
    s.add_argument('--min-ram-gb', type=int)
    s.add_argument('--min-reliability', type=float, default=0.95)
    s.add_argument('--min-down-mbps', type=float, default=1000)
    s.add_argument('--any-host', action='store_true')
    s.add_argument('--allow-no-nvlink', action='store_true')
    s.add_argument('--image', choices=sorted(bp.IMAGES), default='digest')
    s.add_argument('--spend-file', help='also append the spend line here')
    s.add_argument('--dry-run', action='store_true')
    t = sub.add_parser('stop', help='close the queue, destroy the pod, verify, write the spend line')
    t.add_argument('--name', required=True)
    t.add_argument('--spend-file')
    d = sub.add_parser('adopt', help='take over a pod whose controller died: guard, tunnel, queue.log, destroy')
    d.add_argument('--name', required=True)
    d.add_argument('--spend-file')
    u = sub.add_parser('status')
    u.add_argument('--name', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.command == 'start':
        a.path = a.upload = None
    try:
        return dict(start=cmd_start, stop=cmd_stop, adopt=cmd_adopt, status=cmd_status)[a.command](a)
    except Refused as error:
        print(mask(error), file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(mask(error), file=sys.stderr)
        return 1
    except Exception:
        print(mask(traceback.format_exc()), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
