"""Lab only: find the Hugging Face token without ever printing it, and mask it out of text. Standard library only.

The token is a secret. Rules this module keeps and its callers must keep:
- find_token() returns the value to the caller and nothing else; no function here prints, logs or stores it.
- It looks in the job's own env first, then in the container's start env (/proc/1/environ), reading only the two
  names below (lab_job.read_environ drops every other value unread).
- A caller hands the value to a child process through that child's env, never in argv, never in a file, and never
  runs a shell with -x while the token is set.
- mask() takes the literal value (when the caller still holds it) and anything shaped like a Hugging Face or RunPod key.
"""
import os
import re

NAMES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
SHAPE = re.compile(r"hf_[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9_-]{20,}")
MIN_LITERAL = 8  # a shorter value is not masked as text (it would eat ordinary words); real tokens are 37+ characters


def read_environ(path, keys):
    """Only KEYS from a NUL-separated environ file; every other value is dropped unread."""
    try:
        with open(path, "rb") as f:
            items = f.read().split(b"\0")
    except OSError:
        return {}
    out = {}
    for item in items:
        k, sep, v = item.partition(b"=")
        if sep and k.decode("ascii", "replace") in keys:
            out[k.decode("ascii")] = v.decode("ascii", "replace")
    return out


def find_token(environ=None, proc1="/proc/1/environ"):
    """(source, value): source is 'job env', 'container start env' or None; value is '' when there is none."""
    environ = os.environ if environ is None else environ
    for name in NAMES:
        if environ.get(name):
            return "job env", environ[name]
    got = read_environ(proc1, NAMES)
    for name in NAMES:
        if got.get(name):
            return "container start env", got[name]
    return None, ""


def mask(text, literal=""):
    """TEXT with the literal token (if any) and key-shaped strings replaced by [masked]."""
    if literal and len(literal) >= MIN_LITERAL:
        text = text.replace(literal, "[masked]")
    return SHAPE.sub("[masked]", text)


def mask_tree(root, literal="", suffixes=(".log", ".json", ".txt", ".md", ".tail", ".jsonl", ".csv", ".sh"),
              max_bytes=256 << 20):
    """Rewrite every text file under ROOT that holds the token or a key-shaped string. Returns the paths changed."""
    changed = []
    for base, _, names in os.walk(root):
        for n in names:
            p = os.path.join(base, n)
            if not n.endswith(suffixes):
                continue
            try:
                if os.path.getsize(p) > max_bytes:
                    continue
                with open(p, "rb") as f:
                    raw = f.read()
                text = raw.decode("utf-8", "replace")
                new = mask(text, literal)
                if new != text:
                    with open(p + ".msk", "w") as f:
                        f.write(new)
                    os.replace(p + ".msk", p)
                    changed.append(p)
            except OSError:
                pass
    return changed
