"""One file per live pod job, outside the repo: what a later process needs to finish the job when the process that
launched it is gone (a restart of the machine kills every local process and keeps the disk).

  ~/.msokc-jobs/<provider>-<id>.json   mode 0600, in a folder of mode 0700 (env MSOKC_JOBS_HOME moves the folder)

vast_pod.py, batch_pod.py and queue_pod.py write the file the moment the pod exists, and remove it after a verified
destroy or stop. `attach` in vast_pod.py and batch_pod.py reads it. The file holds the job secret: nothing here
prints a field of it. Callers print the id and the path only.

Fields: provider ('vast', 'runpod', 'nebius', 'aws' or 'e2e'), id, label, secret, out (the results folder), deadline_epoch, gpu (the tool's
key: h200 or h100), count, rate_per_hour, once (one-off cost, $), created_epoch, purpose, spend_file, uploads_sent,
allow_no_nvlink, kind, where, minutes, credit_before; queue (the pod's name) for a queue pod.
"""
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import threading

# Nov 14: 'nebius' added for nebius_pod.py; its ids look like computeinstance-e00abc..., so NAME now allows '-'
FORMS = {'vast': re.compile(r'[0-9]{1,12}\Z'), 'runpod': re.compile(r'[A-Za-z0-9]{1,64}\Z'),
         'nebius': re.compile(r'computeinstance-[a-z0-9]{3,64}\Z'),
         'aws': re.compile(r'i-[0-9a-f]{8,17}\Z'),  # Nov 14: 'aws' added for aws_pod.py (EC2 instance ids)
         'e2e': re.compile(r'[0-9]{1,12}\Z')}  # Nov 15: 'e2e' added for e2e_pod.py (TIR container ids)
SECRET = re.compile(r'[0-9a-f]{64}\Z')
NAME = re.compile(r'(vast|runpod|nebius|aws|e2e)-([A-Za-z0-9-]{1,80})\.json\Z')
REQUIRED = ('provider', 'id', 'label', 'secret', 'out', 'deadline_epoch', 'gpu', 'count', 'created_epoch')


class NoRecord(Exception):
    """No usable record: missing, damaged, or readable by others. The text names the path, never a field."""


def home():
    return Path(os.environ.get('MSOKC_JOBS_HOME') or Path.home() / '.msokc-jobs')


def path(provider, ident):
    if provider not in FORMS or not FORMS[provider].fullmatch(str(ident)):
        raise NoRecord('Not a %s id: %r' % (provider, ident))
    return home() / ('%s-%s.json' % (provider, ident))


def _private(target, folder=False):
    info = target.stat()
    kind = stat.S_ISDIR(info.st_mode) if folder else stat.S_ISREG(info.st_mode)
    if not kind or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise NoRecord('%s must be %s owned by you and open to you alone' % (target, 'a folder' if folder else
                                                                             'a regular file'))


def write(rec):
    """Write REC atomically, owner-only. Returns the file's path."""
    missing = [k for k in REQUIRED if rec.get(k) is None]
    if missing or not SECRET.fullmatch(str(rec['secret'])):
        raise NoRecord('The job record lacks %s' % (', '.join(missing) or 'a well-formed secret'))
    target = path(rec['provider'], rec['id'])
    folder = target.parent
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    tmp = folder / (target.name + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(dict(rec, version=1), f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    return target


def read(provider, ident):
    """The record as a dict. NoRecord if it is missing, not owner-only, or damaged."""
    target = path(provider, ident)
    try:
        _private(target.parent, folder=True)
        _private(target)
        rec = json.loads(target.read_text())
    except OSError:
        raise NoRecord('No job record for %s %s (no %s)' % (provider, ident, target)) from None
    except ValueError:
        raise NoRecord('%s is damaged' % target) from None
    if (not isinstance(rec, dict) or rec.get('provider') != provider or str(rec.get('id')) != str(ident)
            or any(rec.get(k) is None for k in REQUIRED) or not SECRET.fullmatch(str(rec['secret']))):
        raise NoRecord('%s is damaged' % target)
    return rec


def update(provider, ident, **changes):
    rec = dict(read(provider, ident), **changes)
    return write(rec)


def remove(provider, ident):
    try:
        path(provider, ident).unlink()
    except (OSError, NoRecord):
        pass


def ids(provider):
    """Ids that have a record file, from the file names alone."""
    try:
        names = sorted(p.name for p in home().iterdir())
    except OSError:
        return []
    found = []
    for name in names:
        m = NAME.fullmatch(name)
        if m and m.group(1) == provider:
            found.append(m.group(2))
    return found


def find_queue(name):
    """The record of the queue pod called NAME, or None."""
    for ident in ids('vast'):
        try:
            rec = read('vast', ident)
        except NoRecord:
            continue
        if rec.get('queue') == name:
            return rec
    return None


def known_secrets():
    """Every job secret on disk, so a bundle check can refuse a file that holds one."""
    found = []
    for provider in FORMS:
        for ident in ids(provider):
            try:
                found.append(read(provider, ident)['secret'])
            except NoRecord:
                pass
    return found


def attach_all(script, provider, say, spawn=None):
    """Run `attach ID` for every record of PROVIDER, all at once (each pod has its own deadline). Output lines
    carry the id. Returns {id: exit code}."""
    listed = ids(provider)
    if not listed:
        say('no job records for %s in %s' % (provider, home()))
        return {}
    codes = {}

    def child(ident):
        if spawn is not None:
            codes[ident] = spawn(ident)
            return
        proc = subprocess.Popen([sys.executable, str(script), 'attach', ident], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        for line in proc.stdout:
            print('[%s] %s' % (ident, line.rstrip('\n')), flush=True)
        codes[ident] = proc.wait()
    if spawn is not None:
        for ident in listed:  # tests: in this process, one after the other
            child(ident)
        return codes
    threads = [threading.Thread(target=child, args=(ident,)) for ident in listed]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return codes


def worst(codes):
    """One exit code for many: 3 if any destroy was not verified, else 1 if any run ended badly, else 0."""
    values = list(codes.values())
    return 3 if 3 in values else (1 if any(values) else 0)
