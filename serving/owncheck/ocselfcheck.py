#!/usr/bin/env python3
"""Own check: prove the node is ready, in seconds, before a run costs money. Lab only.

  python3 serving/owncheck/ocselfcheck.py --lab $KEEP/lab --out $JOB_OUT/selfcheck.json \
      [--patch FILE]... [--flags FILE]... [--gpus 8] [--src /sgl-workspace/sglang]

Each check prints `ok`, `WARN` or `FAIL` with its detail and seconds. Exit 1 when any check fails. Checks:
  models      file counts and bytes of $LAB/target and $LAB/drafter against the pinned commits' known values (ocfetch.EXPECT)
  gpus        nvidia-smi: count, name, memory, driver; `nvidia-smi topo -m`: every pair of GPUs joined by NVLink (NV#)
  disk, ram   free disk under $KEEP and /, MemAvailable and the host-cache size the tool would choose
  sglang      the image's SGLang tree: commit (judge base 297e54fd), no change to tracked files, `import sglang` resolves to the tree
  rust        the native Rust tree module is in the tree (path, bytes, hash against the Nov 14 record) and imports as the judge's uid 65534
  sandbox     uid, setpriv, `unshare --net`, tree writable: what `--sandbox judge` needs
  inputs      each --patch applies to the tree (git apply --check; nothing changes), each --flags file parses and passes the judge's deny list
  trace       the token-id trace exists and fits the judge's shape (32 conversations, 74,160-id first turns, 12 pieces of 753)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ocfetch  # noqa: E402
import ocserver  # noqa: E402

level2 = ocserver.level2


def run(cmd, timeout=60, **kw):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        return 127, "", "%s: not found" % cmd[0]
    except subprocess.TimeoutExpired:
        return 124, "", "timeout after %s s" % timeout


def check_models(lab, expect=None):
    expect = expect or ocfetch.EXPECT
    tdir, ddir = os.path.join(lab, "target"), os.path.join(lab, "drafter")
    if not os.path.isdir(tdir) or not os.path.isdir(ddir):
        return "FAIL", "no %s or %s: run run_fetch_job.sh first" % (tdir, ddir)
    tm, dm = ocfetch.manifest(tdir), ocfetch.manifest(ddir)
    wf = {n: s for n, s in tm.items() if n.endswith(".safetensors")}
    problems = []
    if len(wf) != expect["target_weight_files"]:
        problems.append("target has %d weight files, expected %d" % (len(wf), expect["target_weight_files"]))
    if sum(wf.values()) != expect["target_weight_bytes"]:
        problems.append("target weights are %d bytes, expected %d" % (sum(wf.values()), expect["target_weight_bytes"]))
    small = len(tm) - len(wf)  # one fewer is right when .gitattributes is the one left out (ocfetch.NOT_MODEL)
    if small != expect["target_small_files"] and not (".gitattributes" not in tm and small == expect["target_small_files"] - 1):
        problems.append("target has %d small files, expected %d" % (len(tm) - len(wf), expect["target_small_files"]))
    if abs(sum(dm.values()) - expect["drafter_bytes"]) > expect["drafter_bytes"] * 0.001:
        problems.append("drafter is %d bytes, expected about %d" % (sum(dm.values()), expect["drafter_bytes"]))
    for need in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        if need not in tm:
            problems.append("target lacks %s" % need)
    if "config.json" not in dm or not any(n.endswith(".safetensors") for n in dm):
        problems.append("drafter lacks config.json or a weight file")
    receipts = []
    for d, repo in ((tdir, "target"), (ddir, "drafter")):
        try:
            with open(os.path.join(d, ".msokc_revision.json")) as f:
                receipts.append("%s %s" % (repo, json.load(f).get("revision", "?")[:10]))
        except (OSError, ValueError):
            problems.append("%s has no revision receipt" % repo)
    detail = "target %d files (%d weights, %.3f GB), drafter %d files (%.3f GB); revisions %s" % (
        len(tm), len(wf), sum(tm.values()) / 1e9, len(dm), sum(dm.values()) / 1e9, ", ".join(receipts))
    return ("FAIL", "; ".join(problems) + " | " + detail) if problems else ("ok", detail)


def parse_topo(text):
    """{(i, j): link} for the GPU rows of `nvidia-smi topo -m` (links: X, NV18, PIX, PHB, SYS, ...)."""
    rows = [ln.split() for ln in text.splitlines() if re.match(r"^GPU\d+\s", ln)]
    links = {}
    for ln in rows:
        i = int(ln[0][3:])
        for j, cell in enumerate(ln[1:1 + len(rows)]):
            links[(i, j)] = cell
    return links, len(rows)


def check_gpus(expected=8, min_mib=140000):
    rc, out, err = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"], 30)
    if rc:
        return "FAIL", "nvidia-smi: %s" % (err.strip()[:150] or "exit %d" % rc)
    gpus = [[x.strip() for x in ln.split(",")] for ln in out.splitlines() if ln.strip()]
    problems, notes = [], []
    if len(gpus) != expected:
        problems.append("%d GPUs, expected %d" % (len(gpus), expected))
    if any("H200" not in g[0] for g in gpus):
        notes.append("not all GPUs are H200 (%s)" % sorted({g[0] for g in gpus}))
    if any(int(g[1]) < min_mib for g in gpus):
        problems.append("a GPU has under %d MiB" % min_mib)
    rc, topo, err = run(["nvidia-smi", "topo", "-m"], 30)
    nv = None
    if rc:
        problems.append("nvidia-smi topo -m: %s" % (err.strip()[:100] or "exit %d" % rc))
    else:
        links, n = parse_topo(topo)
        bad = sorted({c for (i, j), c in links.items() if i != j and not c.startswith("NV")})
        if n != len(gpus):
            problems.append("topology lists %d GPUs" % n)
        if bad:
            problems.append("GPU pairs not joined by NVLink: %s" % bad)
        nv = sorted({c for (i, j), c in links.items() if i != j})
    detail = "%d x %s, %s MiB, driver %s, links %s" % (len(gpus), gpus[0][0] if gpus else "?", gpus[0][1] if gpus else "?",
                                                         gpus[0][2] if gpus else "?", nv)
    if problems:
        return "FAIL", "; ".join(problems) + " | " + detail
    return ("WARN", "; ".join(notes) + " | " + detail) if notes else ("ok", detail)


def check_disk(keep, min_free_gb=50.0, min_root_gb=20.0):
    free = {p: shutil.disk_usage(p).free / 1e9 for p in {keep, "/", "/tmp"} if os.path.exists(p)}
    detail = ", ".join("%s %.0f GB free" % (p, v) for p, v in sorted(free.items()))
    if free.get(keep, 1e9) < min_free_gb or free.get("/", 1e9) < min_root_gb:
        return "FAIL", "too little disk (need %g GB under %s and %g GB on /): %s" % (min_free_gb, keep, min_root_gb, detail)
    return "ok", detail


def check_ram():
    avail = ocserver.mem_available_gb()
    size, note = ocserver.auto_hicache(avail)
    return ("ok" if size == ocserver.HICACHE_JUDGE else "WARN"), "MemAvailable %s GB; --hicache-size would be %d (%s)" % (
        "%.0f" % avail if avail else "?", size, note)


def check_sglang(src, base):
    if not os.path.isdir(os.path.join(src, ".git")) and not os.path.exists(os.path.join(src, ".git")):
        return "FAIL", "%s is not a git checkout" % src
    rc, head, err = run(["git", "-C", src, "rev-parse", "HEAD"])
    if rc:
        return "FAIL", "git rev-parse: %s" % err.strip()[:100]
    head = head.strip()
    rc, st, _ = run(["git", "-C", src, "status", "--short", "--untracked-files=no"])
    problems = []
    if not head.startswith(base[:8]):
        problems.append("tree at %s, judge base %s" % (head[:8], base[:8]))
    if st.strip():
        problems.append("tracked files changed: %s" % st.strip().splitlines()[:3])
    rc, out, err = run([sys.executable, "-c", "import os, sys; sys.path.insert(0, sys.argv[1]); import sglang; print(os.path.realpath(sglang.__file__))",
                        os.path.join(src, "python")], 180, cwd="/tmp")
    got = out.strip().splitlines()[-1] if out.strip() else ""
    if rc or not got.startswith(os.path.realpath(os.path.join(src, "python", "sglang"))):
        problems.append("import sglang found %r (%s)" % (got, err.strip().splitlines()[-1][:120] if err.strip() else "exit %d" % rc))
    detail = "HEAD %s, import from %s" % (head[:12], got or "?")
    return ("FAIL", "; ".join(problems) + " | " + detail) if problems else ("ok", detail)


def check_rust(src, import_check=True):
    mod = ocserver.find_rust_module(src)
    if not mod:
        return "FAIL", ("no native Rust tree module (python/sglang/.../rust_tree_core/mem_cache*.so) in %s: the server would run the Python tree core. "
                        "Do not rebuild or restore the tree from clean sources; use the image's tree (research/2026-11-14/rust-tree-parity.md)" % src)
    detail = "%s, %d bytes, sha256 %s..." % (mod["path"], mod["bytes"], mod["sha256"][:12])
    notes = []
    if mod["sha256"] != ocserver.RUST_MODULE_SHA256:
        notes.append("hash differs from the Nov 14 record %s..." % ocserver.RUST_MODULE_SHA256[:12])
    if import_check:
        pkg = mod["path"].split("python/", 1)[1].rsplit("/", 1)[0].replace("/", ".") + ".mem_cache"
        code = "import sys; sys.path.insert(0, sys.argv[1]); import importlib; importlib.import_module(sys.argv[2]); print('imported')"
        cmd = [sys.executable, "-c", code, os.path.join(src, "python"), pkg]
        who = "root"
        env = dict(os.environ)
        home = None
        if os.getuid() == 0 and shutil.which("setpriv"):
            cmd = ocserver_prefix() + cmd
            who = "uid 65534"
            # As the sandbox does: a fresh HOME that uid 65534 may write. The import makes ~/.cache/sglang, and the job's own HOME
            # (E2E: /home/jovyan, owned by root) refuses that user (node e8, Nov 15: PermissionError).
            home = tempfile.mkdtemp(prefix="oc-rust-home-")
            os.chmod(home, 0o777)
            env["HOME"] = home
        rc, out, err = run(cmd, 240, cwd="/tmp", env=env)
        if home:
            shutil.rmtree(home, ignore_errors=True)
        if rc or "imported" not in out:
            return "FAIL", "import %s as %s failed: %s | %s" % (pkg, who, (err.strip().splitlines() or ["exit %d" % rc])[-1][:160], detail)
        detail += "; imports as %s" % who
    return ("WARN", "; ".join(notes) + " | " + detail) if notes else ("ok", detail)


def ocserver_prefix():
    return ["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs", "--"]


def check_sandbox(src):
    problems, notes = [], []
    uid = os.getuid()
    if uid != 0:
        problems.append("the job runs as uid %d, not root: --sandbox judge needs root (setpriv, unshare), and the tree reset needs a writable tree" % uid)
    if not shutil.which("setpriv"):
        problems.append("setpriv is missing")
    rc, _, err = run(["unshare", "--net", "true"], 20)
    if rc:
        rc2, _, _ = run(["unshare", "--user", "--map-users=all", "--map-groups=all", "--net", "true"], 20)  # the sandbox's second form
        notes.append("`unshare --net` fails (%s); with a user namespace it %s: %s" % (
            err.strip()[:80] or "exit %d" % rc, "works" if rc2 == 0 else "fails too",
            "--sandbox-net ns can run" if rc2 == 0 else "use --sandbox-net guard, or --sandbox none"))
    if not os.access(src, os.W_OK):
        problems.append("%s is not writable by this user" % src)
    detail = "uid %d, setpriv %s, tree writable %s" % (uid, bool(shutil.which("setpriv")), os.access(src, os.W_OK))
    if problems:
        return "FAIL", "; ".join(problems) + " | " + detail
    return ("WARN", "; ".join(notes) + " | " + detail) if notes else ("ok", detail)


def check_inputs(src, patches, flags):
    judge = level2.read_json(level2.API_CACHE)
    problems, done = [], []
    for p in patches:
        if not os.path.exists(p):
            problems.append("patch %s is missing" % p)
            continue
        rc, _, err = run(["git", "-C", src, "apply", "--check", os.path.abspath(p)])
        (problems if rc else done).append("patch %s: %s" % (os.path.basename(p), err.strip()[:120]) if rc else os.path.basename(p))
    for fl in flags:
        try:
            level2.apply_flags(list(judge["launch"]["args"]), level2.load_flags(fl), judge)
            done.append(os.path.basename(fl))
        except Exception as e:  # noqa: BLE001
            problems.append("flags %s: %s" % (os.path.basename(fl), str(e)[:120]))
    return ("FAIL", "; ".join(problems) + " | ok: %s" % done) if problems else ("ok", "applies and parses: %s" % (done or "nothing given"))


def check_trace(path, need=32):
    if not os.path.exists(path):
        return "FAIL", "no trace at %s" % path
    import owncheck
    try:
        convs, meta, warn = owncheck.load_trace(path, "ids", owncheck.FIRST_TURN, owncheck.TURNS, owncheck.NEW_PER_TURN, need)
    except ValueError as e:
        return "FAIL", str(e)[:300]
    text = sum(1 for c in convs if c.get("first_text"))
    detail = "%d conversations (%d with text), %.1f MB, kind %s" % (len(convs), text, os.path.getsize(path) / 1e6, meta.get("trace_kind"))
    if len(convs) < need:
        return "FAIL", "only %d conversations, the 32-user rung needs %d | %s" % (len(convs), need, detail)
    return "ok", detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", default=os.path.join(os.environ.get("KEEP", "/workspace/keep"), "lab"))
    ap.add_argument("--keep", default=os.environ.get("KEEP", "/workspace/keep"))
    ap.add_argument("--src", default="/sgl-workspace/sglang")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--patch", action="append", default=[])
    ap.add_argument("--flags", action="append", default=[])
    ap.add_argument("--trace")
    ap.add_argument("--out")
    ap.add_argument("--only", help="comma list of checks to run")
    ap.add_argument("--min-free-gb", type=float, default=50.0, help="free disk wanted under $KEEP")
    ap.add_argument("--min-root-gb", type=float, default=20.0, help="free disk wanted on /")
    a = ap.parse_args(argv)
    judge = level2.read_json(level2.API_CACHE)
    trace = a.trace or os.path.join(a.lab, "owncheck_trace.json")
    plan = [("models", lambda: check_models(a.lab)), ("gpus", lambda: check_gpus(a.gpus)), ("disk", lambda: check_disk(a.keep, a.min_free_gb, a.min_root_gb)),
            ("ram", check_ram), ("sglang", lambda: check_sglang(a.src, judge["base"]["commit"])), ("rust", lambda: check_rust(a.src)),
            ("sandbox", lambda: check_sandbox(a.src)), ("inputs", lambda: check_inputs(a.src, a.patch, a.flags)),
            ("trace", lambda: check_trace(trace))]
    only = set(a.only.split(",")) if a.only else None
    results, t_all = [], time.time()
    for name, fn in plan:
        if only and name not in only:
            continue
        t = time.time()
        try:
            status, detail = fn()
        except Exception as e:  # noqa: BLE001
            status, detail = "FAIL", "%s: %s" % (type(e).__name__, str(e)[:200])
        secs = round(time.time() - t, 1)
        results.append({"name": name, "status": status, "detail": detail, "seconds": secs})
        print("%-5s %-8s %5.1f s  %s" % (status, name, secs, detail), flush=True)
    bad = [r["name"] for r in results if r["status"] == "FAIL"]
    print("selfcheck: %s in %.0f s%s" % ("FAILED" if bad else "all pass", time.time() - t_all, (" (" + ", ".join(bad) + ")") if bad else ""), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"ok": not bad, "checks": results}, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
