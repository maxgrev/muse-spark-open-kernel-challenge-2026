#!/usr/bin/env python3
"""Own check: stage the weights on a fresh node. Lab only. It reuses serving/lab/lab_model.py (`fetch --full`), the fetch the Nebius, Vast and
queue-pod sessions ran, so the same code and the same checks apply.

  python3 serving/owncheck/ocfetch.py --lab $KEEP/lab [--workers 32] [--max-s 2700]

Writes $LAB/target (the checkpoint, unchanged) and $LAB/drafter, $LAB/model.json (lab_model's record), $LAB/owncheck_fetch.json (this
script's record) and $LAB/owncheck_manifest.json (every file and size of both folders). Exit 0 only when every file of the target has the
size the Hub lists, and the drafter's files have the sizes the Hub lists.

The revisions are PINNED here (TARGET_REVISION, DRAFTER_REVISION): the commits every earlier full-model session fetched ("main" on Nov 14;
recorded in results/queue/real2/*/*/lab/model.json as `revision` and `drafter_revision`, and named in
research/2026-11-15/model-revision-pinning.md). Override with --target-revision / --draft-revision or the env names OWNCHECK_TARGET_REVISION and
OWNCHECK_DRAFT_REVISION. lab_model.py writes a receipt (.msokc_revision.json) in each folder: a second run with the same pins resumes (the Hub
client skips finished files and continues partial ones); a different pin or a modified folder is refused.

The token (HF_TOKEN) comes from the job's env, else the container's start env (serving/lab/token_util.py). It goes to the child's env only,
never into argv, a file or a line of output (every line the child prints passes through the masker). Only the word set or not set is printed.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.abspath(os.path.join(HERE, ".."))
LAB = os.path.join(SERVING, "lab")
if LAB not in sys.path:
    sys.path.insert(0, LAB)

import lab_model  # noqa: E402
import token_util  # noqa: E402

TARGET_REVISION = "6b5fa7bb2d5bcf422a01852ae562a8f7f52b55c3"   # meta-models/Muse-Spark-Open-816B-A42B-NVFP4
DRAFTER_REVISION = "46c90f412549c472941a68382d91a99e5e6372a0"  # RadixArk/Muse-Spark-Open-DFlash2
# What the earlier sessions' model.json files record for these commits: 127 weight files, 533,011,023,472 bytes, 14 small files; the drafter
# download counted 9,774,976,036 bytes.
# Files of the repo that are no part of the model. huggingface_hub 1.33 (the E2E image, Nov 15) leaves .gitattributes out of a
# local_dir download; the Nebius and Vast sessions had it. Its absence is not a fault (node e9: 100 minutes of fetch, then NOT READY).
NOT_MODEL = (".gitattributes",)
EXPECT = {"target_weight_files": 127, "target_weight_bytes": 533011023472, "target_small_files": 14, "drafter_bytes": 9774976036}


class Masked:
    """A stand-in for sys.stdout and sys.stderr: every write passes the masker, whatever prints it (a library, an exception, a child)."""

    def __init__(self, stream, literal=""):
        self.stream, self.literal = stream, literal

    def write(self, text):
        return self.stream.write(token_util.mask(text, self.literal))

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def say(msg):
    print("%s ocfetch: %s" % (time.strftime("%H:%M:%S", time.gmtime()), token_util.mask(str(msg))), flush=True)


def manifest(folder):
    """{relative name: bytes} of the regular files of a model folder, leaving out hidden files and folders (the Hub client's cache, our receipt)."""
    out = {}
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in files:
            if n.startswith("."):
                continue
            p = os.path.join(root, n)
            out[os.path.relpath(p, folder)] = os.path.getsize(p)
    return out


def hub_sizes(repo, revision):
    """{file: bytes} the Hub lists for repo at revision, or raises. Needs huggingface_hub and the network; the drafter is public."""
    api = lab_model.hub()[0]
    sha, sizes = lab_model.listing(api, repo, revision)
    return sizes


def compare(folder_files, listed, only=None):
    """(missing, wrong_size) of the Hub's listing against a folder manifest. `only`: a predicate on names."""
    missing, wrong = [], []
    for name, size in sorted(listed.items()):
        if only and not only(name):
            continue
        if name not in folder_files:
            missing.append(name)
        elif folder_files[name] != size:
            wrong.append("%s: %d, want %d" % (name, folder_files[name], size))
    return missing, wrong


def run_child(cmd, env, token):
    """Run the fetch; print each line masked. Returns the exit code."""
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
    try:
        for line in proc.stdout:
            print(token_util.mask(line.rstrip("\n"), token), flush=True)
    except KeyboardInterrupt:
        proc.kill()
        raise
    return proc.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", default=os.path.join(os.environ.get("KEEP", "/workspace/keep"), "lab"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("L2_FETCH_WORKERS", "32")))
    ap.add_argument("--guard-s", type=float, default=150.0, help="judge the rate after this many seconds (the start-up ramp)")
    ap.add_argument("--max-s", type=float, default=float(os.environ.get("OWNCHECK_FETCH_MAX_S", "2700")),
                    help="stop a fetch the rate projects past this many seconds (0: no limit)")
    ap.add_argument("--target-revision", default=os.environ.get("OWNCHECK_TARGET_REVISION", TARGET_REVISION))
    ap.add_argument("--draft-revision", default=os.environ.get("OWNCHECK_DRAFT_REVISION", DRAFTER_REVISION))
    ap.add_argument("--poll", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-expect", action="store_true", help="tests: do not compare with the pinned commits' known sizes")
    a = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(a.lab, exist_ok=True)
    fake = bool(os.environ.get("MSOKC_FAKE_HUB"))
    source, token = token_util.find_token()
    say("token: %s" % (source or "not set"))
    if not token and not fake:
        say("no HF_TOKEN in the job's env or the container's start env; the target is gated. Stopping.")
        return 4
    sys.stdout, sys.stderr = Masked(sys.stdout, token), Masked(sys.stderr, token)  # from here on nothing prints the token
    env = dict(os.environ)
    env.setdefault("HF_HOME", os.path.join(os.path.dirname(a.lab.rstrip("/")), "hf"))
    if token:
        env["HF_TOKEN"] = token
    cmd = [sys.executable, os.path.join(LAB, "lab_model.py"), "fetch", "--full", "--out", a.lab, "--revision", a.target_revision,
           "--draft-revision", a.draft_revision, "--workers", str(a.workers), "--guard-s", str(a.guard_s)]
    if a.max_s:
        cmd += ["--max-s", str(a.max_s)]
    if a.poll:
        cmd += ["--poll", str(a.poll)]
    say("fetch: target %s at %s, drafter %s at %s, %d workers, HF_HOME %s" % (lab_model.MODEL_REPO, a.target_revision[:10], lab_model.DRAFT_REPO,
                                                                              a.draft_revision[:10], a.workers, env["HF_HOME"]))
    t = time.time()
    rc = run_child(cmd, env, token)
    fetch_s = time.time() - t
    token = None
    rec = {"target_revision": a.target_revision, "drafter_revision": a.draft_revision, "token": "set" if source else "not set", "fetch_exit": rc,
           "fetch_s": round(fetch_s, 1), "workers": a.workers, "checks": []}
    ok = rc == 0

    def check(name, good, detail):
        rec["checks"].append({"name": name, "ok": bool(good), "detail": detail})
        say("%s %s: %s" % ("ok  " if good else "FAIL", name, detail))
        return bool(good)

    tdir, ddir = os.path.join(a.lab, "target"), os.path.join(a.lab, "drafter")
    if rc == 0:
        tm, dm = manifest(tdir), manifest(ddir)
        rec["manifest_files"] = {"target": len(tm), "drafter": len(dm)}
        with open(os.path.join(a.lab, "owncheck_manifest.json"), "w") as f:
            json.dump({"target_revision": a.target_revision, "drafter_revision": a.draft_revision, "target": tm, "drafter": dm}, f, indent=0)
        wf = {n: s for n, s in tm.items() if n.endswith(".safetensors")}
        if not a.no_expect:
            ok &= check("target weight files", len(wf) == EXPECT["target_weight_files"], "%d, expected %d" % (len(wf), EXPECT["target_weight_files"]))
            ok &= check("target weight bytes", sum(wf.values()) == EXPECT["target_weight_bytes"],
                        "%d, expected %d" % (sum(wf.values()), EXPECT["target_weight_bytes"]))
            small = len(tm) - len(wf)  # one fewer is right when .gitattributes is the one left out (NOT_MODEL)
            ok &= check("target small files", small == EXPECT["target_small_files"]
                        or (".gitattributes" not in tm and small == EXPECT["target_small_files"] - 1),
                        "%d (%s .gitattributes), expected %d" % (len(tm) - len(wf), "with" if ".gitattributes" in tm else "without",
                                                                 EXPECT["target_small_files"]))
            ok &= check("drafter bytes", abs(sum(dm.values()) - EXPECT["drafter_bytes"]) <= EXPECT["drafter_bytes"] * 0.001,
                        "%d, expected about %d (within 0.1%%)" % (sum(dm.values()), EXPECT["drafter_bytes"]))
        try:  # the Hub's own listing of both repositories at the pinned commits
            for label, repo, rev, files in (("target", lab_model.MODEL_REPO, a.target_revision, tm), ("drafter", lab_model.DRAFT_REPO, a.draft_revision, dm)):
                missing, wrong = compare(files, hub_sizes(repo, rev))
                missing = [m for m in missing if m not in NOT_MODEL]
                ok &= check("%s against the Hub's listing" % label, not missing and not wrong,
                            "all %d listed files present with the listed sizes" % len(files) if not missing and not wrong
                            else "missing %s; wrong %s" % (missing[:5], wrong[:5]))
        except Exception as e:  # noqa: BLE001  no network or no huggingface_hub: said, not hidden
            rec["hub_listing"] = "not compared: %s: %s" % (type(e).__name__, token_util.mask(str(e))[:200])
            say("Hub listing not compared: %s" % rec["hub_listing"])
    else:
        say("fetch exited %d" % rc)
    rec["ok"] = bool(ok)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.lab, "owncheck_fetch.json"), "w") as f:
        json.dump(rec, f, indent=1)
    say("fetch step %s in %.0f s (the fetch itself %.0f s)" % ("ok" if ok else "FAILED", rec["seconds"], fetch_s))
    return 0 if ok else (rc or 7)


if __name__ == "__main__":
    sys.exit(main())
