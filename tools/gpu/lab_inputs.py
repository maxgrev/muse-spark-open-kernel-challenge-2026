"""Git-ignored lab inputs (gated model files such as a config or a tokenizer) that a job may upload.

--upload takes only files git would track, so a gated file would need an unignored copy. --upload-ignored takes a
file that must stay ignored, under results/lab-inputs/ only. It travels like any upload, through the tunnel after
the runner answers, never in the create request, and the plan record lists it as ignored.
"""
import hashlib
from pathlib import Path
import subprocess

from batch_pod import Refused, check_secrets

ROOT = 'results/lab-inputs'


def pick(repo, paths):
    """[(repo-relative path, bytes, sha256)] for each named file, or Refused."""
    repo = Path(repo)
    base = (repo / ROOT).resolve()
    chosen = []
    for raw in paths:
        rel = raw.strip()
        while rel.startswith('./'):
            rel = rel[2:]
        parts = rel.split('/')
        if (not rel.startswith(ROOT + '/') or '..' in parts or '' in parts or '\\' in rel
                or any(part.startswith('.') for part in parts)):
            raise Refused('--upload-ignored takes a file under %s/ only: %r' % (ROOT, raw))
        path = repo / rel
        walk = repo
        for part in parts:  # no symlink anywhere on the way
            walk = walk / part
            if walk.is_symlink():
                raise Refused('Refusing %s: a symlink on its path' % rel)
        if not path.is_file() or base not in path.resolve().parents:
            raise Refused('No such regular file under %s/: %s' % (ROOT, rel))
        ignored = subprocess.run(['git', '-C', str(repo), 'check-ignore', '-q', '--', rel], capture_output=True)
        if ignored.returncode != 0:
            raise Refused('%s is not git-ignored; send it with --upload instead' % rel)
        if rel in (r for r, _, _ in chosen):
            continue
        check_secrets(repo, [rel])
        data = path.read_bytes()
        chosen.append((rel, data, hashlib.sha256(data).hexdigest()))
    return chosen
