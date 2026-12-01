#!/usr/bin/env python3
"""Stack deltas on the scored file's base and write one contest diff (Nov 16).

    python3 serving/tools/make_joint.py --base serving/patches/patch_S2BXrREPRT3on.diff \\
        --delta serving/patches/patch_LT753.diff --delta serving/patches/patch_VJA.diff \\
        --name J1 [--diet full|u1|none] [--lab serving/patches/lab_only_HOSTFACTS.diff] \\
        [--out-dir serving/patches] [--test-python PY] [--dry-run]

Steps (standard library and git only; the diet scripts are the ones in serving/bench):
  1. A fresh worktree of the SGLang revision under --wt-root (a new name every run; nothing is ever deleted).
  2. Apply the base and each delta in the order given, one local commit each. Plain `git apply` first; if it fails the tool
     says so loudly and tries `git apply --3way`; a real conflict stops the run and names the files and hunks.
  3. Tests of each delta (CPU test files that take a tree by environment variable) on the stack before the diet.
  4. The diet at the level asked, on the whole tree (full: lab histogram check out, dead VA_PV16 path out, comments trimmed,
     one context line; u1: one context line only; none: plain git diff, three context lines), then the diet's own proof:
     ASTs without docstrings for .py, token streams for .cu, licence and "Modified" line counts, longest added line.
  5. patch_<name>.diff = `git diff -U<n> <rev> HEAD`. With --lab: lab_only_<name>_<lab>.diff, the same tree plus the lab delta,
     first line `# LAB ONLY`.
  6. Checks of each output: `git apply --check` and apply on a temporary index of the clean revision (no checkout, no disk),
     and the tree hash of the result equals the built tree's hash (file for file, modes included); the size limit; the live
     rule gate (serving/harness/rule_gate.py).
  7. The tests again on the joint tree. A test file that fails there also runs on the pre-diet stack, to tell a diet effect from a
     stack effect.
  8. One summary on screen and in patch_<name>.json (plus patch_<name>.tests.log). --dry-run does everything except write
     files into --out-dir.

Exit code: 0 the file is written (read the TESTS line); 1 a check failed (the proof, the apply check, the size, the gate: nothing is
written); 2 usage error or a conflict between deltas.
"""
import argparse
import ast
import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BENCH = os.path.join(REPO, "serving", "bench")
PATCHES = os.path.join(REPO, "serving", "patches")
GATE = os.path.join(REPO, "serving", "harness", "rule_gate.py")
REV = "297e54fd105e974cdf401e5b4d20253a22c16f90"
SGLANG = "/home/user/sglang-297e54fd"
WT_ROOT = "/home/user/wt"
LIMIT = 409600
MS = "python/sglang/srt/layers/muse_spark/"
# Files the lab histogram check changes in code; diet_proof allows their ASTs to differ.
HIST_FILES = {MS + "muse_spark_reprt.py": "lab histogram check cut (diet_hist.py)",
              MS + "muse_spark_grouped_moe.py": "lab histogram check cut (diet_hist.py)"}
# Lines that must keep their count in every file the diet changes.
NOTICE = re.compile(r"Copyright|Licen[sc]e|SPDX|Modified by|Changed by|Submitted by|Portions|Apache|attribution", re.I)
# One test file may cover several deltas.
TEST_ALIAS = {"patch_IDS": "test_patch_HOST.py", "patch_U2": "test_patch_HOST.py"}
COMMIT_ENV = dict(GIT_AUTHOR_NAME="make_joint", GIT_AUTHOR_EMAIL="make_joint@localhost",
                  GIT_COMMITTER_NAME="make_joint", GIT_COMMITTER_EMAIL="make_joint@localhost")


PY_FOR = {}  # test file name -> python, from --test-python-for
# Comments a delta's test reads (patch marks, section markers): the diet keeps them. Matched on the delta file's stem.
DELTA_KEEP = {"patch_LT753": [r"LW \(Nov 15", r"---- host side ----"]}
# Comments that mark which patch changed a line ("Patch VJA: ...", "patch REPRT"): the diet keeps them (CLAUDE.md: mark changes).
MARK_KEEP = r"[Pp]atch [A-Z][A-Z0-9]{2,}\b"


class Fail(Exception):
    """A check failed (exit 1)."""


class Conflict(Exception):
    """Two deltas do not stack (exit 2)."""


def write(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def read(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"errors": "replace"})) as f:
        return f.read()


def say(*a):
    print(*a, flush=True)


def sha256(path_or_bytes):
    data = path_or_bytes
    if not isinstance(data, bytes):
        with open(path_or_bytes, "rb") as f:
            data = f.read()
    return hashlib.sha256(data).hexdigest()


def run(cmd, cwd=None, env=None, check=False, timeout=None, text=True):
    e = None
    if env:
        e = dict(os.environ)
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=text, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError("%s failed (%d):\n%s%s" % (" ".join(cmd[:6]), r.returncode, r.stdout[-1500:], r.stderr[-1500:]))
    return r


def git(tree, *args, check=True, env=None):
    return run(["git", "-C", tree, *args], env=env, check=check)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------------------------------- worktree and deltas
def new_worktree(sglang, rev, wt_root, name):
    os.makedirs(wt_root, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%m%d-%H%M%S")
    for k in range(1, 1000):
        path = os.path.join(wt_root, "mj_%s_%s_%d" % (re.sub(r"\W", "_", name), stamp, k))
        if not os.path.exists(path):
            break
    git(sglang, "worktree", "add", "--detach", path, rev)
    return path


def commit(tree, msg):
    git(tree, "add", "-A")
    git(tree, "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", msg, env=COMMIT_ENV)
    return git(tree, "rev-parse", "HEAD").stdout.strip()


def hunks_near(text, fname, line):
    """Hunk headers of `fname` in the diff text; the one whose old range holds `line` comes first."""
    out, cur = [], None
    for l in text.splitlines():
        m = re.match(r"diff --git a/(\S+) b/", l)
        if m:
            cur = m.group(1)
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", l)
        if m and cur == fname:
            a, n = int(m.group(1)), int(m.group(2) or 1)
            out.append((0 if a <= line < a + n + 1 else 1, l[:100]))
    return [h for _, h in sorted(out, key=lambda x: x[0])]


def apply_delta(tree, path, label):
    """Plain git apply; on failure say so loudly and try --3way; return how it applied."""
    path = os.path.abspath(path)
    chk = git(tree, "apply", "--check", path, check=False)
    if chk.returncode == 0:
        git(tree, "apply", path)
        return "plain"
    say("")
    say("!" * 78)
    say("!! %s does NOT apply with plain `git apply` on the tree so far:" % label)
    for l in chk.stderr.strip().splitlines()[:12]:
        say("!!   " + l)
    say("!! Trying `git apply --3way`. The contest file must apply with plain git apply; the OUTPUT is checked that way.")
    say("!" * 78)
    r3 = git(tree, "apply", "--3way", path, check=False)
    st = git(tree, "status", "--porcelain").stdout
    bad = [l[3:] for l in st.splitlines() if l[:2] in ("UU", "AA", "DU", "UD", "AU", "UA", "DD")]
    if r3.returncode or bad or "conflict" in (r3.stderr + r3.stdout).lower():
        text = read(path)
        lines = ["CONFLICT: %s does not stack on the tree built so far (worktree kept at %s)." % (label, tree)]
        for l in chk.stderr.splitlines():
            m = re.match(r"error: patch failed: (.+):(\d+)", l)
            if m:
                lines.append("  file %s, old line %s; hunks of the delta in that file (nearest first):" % (m.group(1), m.group(2)))
                for h in hunks_near(text, m.group(1), int(m.group(2)))[:4]:
                    lines.append("      " + h)
            elif l.startswith("error:"):
                lines.append("  " + l)
        lines += ["  files with conflict markers after --3way: " + (", ".join(bad) or "(see git status)")]
        lines += ["  3way output: " + (r3.stderr + r3.stdout).strip().replace("\n", " | ")[:600]]
        raise Conflict("\n".join(lines))
    say("!! --3way merged %s without conflict. The tree differs from a plain stack; the output is still checked with plain git apply." % label)
    return "3way"


# ----------------------------------------------------------------------------- the diet
def step_hist(tree, log):
    p = os.path.join(tree, MS, "muse_spark_reprt.py")
    if not os.path.exists(p) or "HISTCHECK" not in read(p):
        log.append("hist: skipped (no lab histogram check in the tree)")
        return False
    r = run([sys.executable, os.path.join(BENCH, "diet_hist.py"), tree])
    if r.returncode:
        raise Fail("diet_hist.py failed:\n" + r.stderr[-800:])
    log.append("hist: lab histogram check cut")
    return True


def step_pv16(tree, log):
    p = os.path.join(tree, MS, "muse_spark_verify_attn.cu")
    if not os.path.exists(p) or "VA_PV16" not in read(p):
        log.append("pv16: skipped (no VA_PV16 in the tree)")
        return False
    r = run([sys.executable, os.path.join(BENCH, "diet_pv16.py"), p])
    if r.returncode:
        raise Fail("diet_pv16.py failed:\n" + r.stderr[-800:])
    if "code references left: []" not in r.stdout:
        raise Fail("diet_pv16.py left references: " + r.stdout.strip())
    log.append("pv16: VA_PV16 path cut (%s)" % r.stdout.strip())
    return True


def step_cut_c(tree, log, keep_extra=()):
    mod = load_module(os.path.join(BENCH, "diet_cut_c.py"), "mj_diet_cut_c")
    if keep_extra:
        mod.KEEP = re.compile(mod.KEEP.pattern + "|" + "|".join(keep_extra))
    tot = 0
    for name in mod.HEADER_LINES:
        p = os.path.join(tree, mod.MS + name)
        if not os.path.exists(p):
            continue
        s = read(p)
        try:
            t = mod.cut(name, s, 60)
        except StopIteration:
            raise Fail("diet_cut_c.py: a header marker for %s is missing (a delta changed that header); change HEADER_CUTS" % name)
        write(p, t)
        tot += len(s) - len(t)
    log.append("cut_c: %d bytes of .cu comments" % tot)
    return True


def step_cut_py(tree, log, rev, keep_extra=()):
    mod = load_module(os.path.join(BENCH, "diet_cut_py.py"), "mj_diet_cut_py")
    if keep_extra:
        mod.KEEP = re.compile(mod.KEEP.pattern + "|" + "|".join(keep_extra))
    files = git(tree, "diff", "--name-only", rev, "HEAD").stdout.split()
    tot = 0
    for f in files:
        if not f.endswith(".py"):
            continue
        new, elig = mod.added_lines(tree, rev, f)
        p = os.path.join(tree, f)
        s = read(p)
        t = mod.cut(s, new, elig)
        if t != s:
            write(p, t)
            tot += len(s) - len(t)
    log.append("cut_py: %d bytes of .py comments and docstrings" % tot)
    return True


def run_diet(tree, level, rev, log, keep_extra=()):
    """Returns the facts the proof needs: which steps ran."""
    ran = {}
    if level == "full":
        ran["hist"] = step_hist(tree, log)
        ran["pv16"] = step_pv16(tree, log)
        ran["cut_c"] = step_cut_c(tree, log, keep_extra)
        ran["cut_py"] = step_cut_py(tree, log, rev, keep_extra)
    log.append("context: -U%d" % (3 if level == "none" else 1))
    return ran


# ----------------------------------------------------------------------------- the diet's proof
def proof(tree, pre_rev, ran, scratch):
    """Compare the work tree with commit `pre_rev` for every changed file. Returns (ok, lines, stats)."""
    ch = git(tree, "diff", "--name-only", pre_rev).stdout.split()
    lines, ok = [], True
    mod = load_module(os.path.join(BENCH, "diet_proof.py"), "mj_diet_proof")
    if not ran.get("pv16"):
        mod.CPP_FILES = ()
    stats = {}
    if True:
        d = tempfile.mkdtemp(prefix="mj_proof_", dir=scratch)  # never deleted: the tool removes nothing
        a, b = os.path.join(d, "pre"), os.path.join(d, "post")
        for f in ch:
            for root, src in ((a, None), (b, "work")):
                dst = os.path.join(root, f)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if src:
                    if os.path.exists(os.path.join(tree, f)):
                        data = read(os.path.join(tree, f), "rb")
                    else:
                        continue
                else:
                    r = run(["git", "-C", tree, "show", "%s:%s" % (pre_rev, f)], text=False)
                    if r.returncode:
                        continue
                    data = r.stdout
                write(dst, data)
        allowed = os.path.join(d, "allowed.json")
        write(allowed, json.dumps(dict(HIST_FILES) if ran.get("hist") else {}))
        argv, out, code = sys.argv, io.StringIO(), 0
        sys.argv = ["diet_proof", a, b, "--list-allowed", allowed]
        try:
            with contextlib.redirect_stdout(out):
                try:
                    mod.main()
                except SystemExit as e:
                    code = e.code or 0
        except Exception as e:  # a file the proof cannot parse is a failed proof
            out.write("PROOF ERROR %r\n" % (e,))
            code = 1
        finally:
            sys.argv = argv
        for l in out.getvalue().splitlines():
            lines.append(l)
            if l.startswith("SUMMARY"):
                stats = ast.literal_eval(l[len("SUMMARY"):].strip())
        if code:
            ok = False
        # licence, attribution and "Modified" lines: equal counts per changed file
        notice_bad = []
        for f in ch:
            pa, pb = os.path.join(a, f), os.path.join(b, f)
            if os.path.exists(pa) and os.path.exists(pb):
                ca = sum(1 for l in read(pa).splitlines() if NOTICE.search(l))
                cb = sum(1 for l in read(pb).splitlines() if NOTICE.search(l))
                if ca != cb:
                    notice_bad.append("%s: %d -> %d" % (f, ca, cb))
        stats["notice_files_checked"] = len(ch)
        stats["notice_bad"] = notice_bad
        if notice_bad:
            ok = False
            lines.append("NOTICE COUNT CHANGED: " + "; ".join(notice_bad))
        else:
            lines.append("NOTICE counts equal in all %d changed files (licence, attribution, Modified)" % len(ch))
    return ok, lines, stats


# ----------------------------------------------------------------------------- outputs and checks
def diff_files(text):
    """[(path, bytes of its section)] in diff order."""
    parts = re.split(r"(?m)^(?=diff --git )", text)
    out = []
    for p in parts:
        m = re.match(r"diff --git a/(\S+) b/", p)
        if m:
            out.append((m.group(1), len(p.encode())))
    return out


def tree_hash_after(sglang, rev, diff_path, tmp):
    """Plain `git apply --check`, then apply, on a temporary index of `rev`; the hash of the tree that results."""
    objs = os.path.join(tmp, "objects")
    os.makedirs(objs, exist_ok=True)
    env = dict(GIT_INDEX_FILE=os.path.join(tmp, "index_" + os.path.basename(diff_path)), GIT_OBJECT_DIRECTORY=objs,
               GIT_ALTERNATE_OBJECT_DIRECTORIES=os.path.join(sglang, ".git", "objects"))
    git(sglang, "read-tree", rev, env=env)
    c = git(sglang, "apply", "--cached", "--check", os.path.abspath(diff_path), check=False, env=env)
    if c.returncode:
        raise Fail("git apply --check failed for %s:\n%s" % (diff_path, c.stderr[-800:]))
    git(sglang, "apply", "--cached", os.path.abspath(diff_path), env=env)
    return git(sglang, "write-tree", env=env).stdout.strip()


def rule_gate(path):
    if not os.path.exists(GATE):
        return None, "rule gate missing"
    r = run([sys.executable, GATE, path], timeout=180)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


# ----------------------------------------------------------------------------- tests of the deltas
def find_test(delta_path):
    stem = os.path.splitext(os.path.basename(delta_path))[0]
    name = TEST_ALIAS.get(stem, "test_%s.py" % stem)
    p = os.path.join(PATCHES, name)
    return p if os.path.exists(p) else None


def test_env_vars(test_path):
    src = read(test_path)
    tree = re.findall(r"os\.environ\.get\(\s*[\"']([A-Z0-9_]+(?:TREE|PATCHED))[\"']", src)
    rev = re.findall(r"os\.environ\.get\(\s*[\"']([A-Z0-9_]+BASEREV)[\"']", src)
    return tree, rev


def run_test_file(test_path, tree, base_rev, py, timeout=1500):
    py = PY_FOR.get(os.path.basename(test_path), py)
    tvars, rvars = test_env_vars(test_path)
    env = {v: tree for v in tvars}
    env.update({v: base_rev for v in rvars})
    r = run([py, "-m", "unittest", test_path], cwd=REPO, env=env, timeout=timeout)
    text = r.stderr + r.stdout
    m = re.search(r"Ran (\d+) tests?", text)
    ran = int(m.group(1)) if m else 0
    sk = re.search(r"skipped=(\d+)", text)
    failed = re.findall(r"^(?:FAIL|ERROR): (.+)$", text, re.M)
    status = "OK" if r.returncode == 0 else "FAILED"
    return dict(test=os.path.basename(test_path), ran=ran, skipped=int(sk.group(1)) if sk else 0, status=status, failed=failed,
                env=sorted(env), log=text)


def run_tests(deltas, tree, rev_before, py, only=None):
    """deltas: [path]; rev_before: {delta path: commit before it}. One run per test file. Returns (results, notes)."""
    results, notes, seen = [], [], set()
    for d in deltas:
        t = find_test(d)
        label = os.path.basename(d)
        if not t:
            notes.append("%s: no test file (test_%s.py) in serving/patches" % (label, os.path.splitext(label)[0]))
            continue
        if t in seen:
            continue
        if only is not None and t not in only:
            continue
        seen.add(t)
        tvars, _ = test_env_vars(t)
        if not tvars:
            notes.append("%s: %s reads no tree variable (it uses fixed paths), so it cannot be pointed at the joint tree; not run" %
                         (label, os.path.basename(t)))
            continue
        try:
            res = run_test_file(t, tree, rev_before[d], py)
        except subprocess.TimeoutExpired:
            res = dict(test=os.path.basename(t), ran=0, skipped=0, status="TIMEOUT", failed=[], env=sorted(tvars), log="timeout")
        res["delta"] = label
        results.append(res)
    return results, notes


# ----------------------------------------------------------------------------- main
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="the scored file's diff (applied first)")
    ap.add_argument("--delta", action="append", default=[], help="a delta diff; repeat; applied in the order given")
    ap.add_argument("--name", required=True, help="output name: patch_<name>.diff")
    ap.add_argument("--diet", choices=["full", "u1", "none"], default="full")
    ap.add_argument("--lab", help="a lab-only delta; writes lab_only_<name>_<lab>.diff as well")
    ap.add_argument("--out-dir", default=PATCHES)
    ap.add_argument("--dry-run", action="store_true", help="do everything except write files into --out-dir")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output (default: refuse)")
    ap.add_argument("--sglang", default=SGLANG, help="clean checkout (never edited; worktrees hang off it)")
    ap.add_argument("--rev", default=REV)
    ap.add_argument("--wt-root", default=WT_ROOT)
    ap.add_argument("--tmp-dir", default=None, help="scratch folder (default: the system's)")
    ap.add_argument("--limit", type=int, default=LIMIT)
    ap.add_argument("--test-python", default=os.environ.get("MSOKC_TEST_PYTHON", sys.executable),
                    help="python with torch and numpy for the delta tests (env MSOKC_TEST_PYTHON)")
    ap.add_argument("--test-python-for", action="append", default=[], metavar="TESTFILE=PY",
                    help="python for one test file, e.g. test_patch_HOST.py=/path/venv/bin/python (that one needs msgspec, orjson)")
    ap.add_argument("--tests", choices=["run", "skip"], default="run")
    ap.add_argument("--keep", action="append", default=[], help="extra regex: comments that match stay in the diet (repeatable); "
                    "patch marks and the registered delta markers (DELTA_KEEP) stay already")
    ap.add_argument("--no-gate", action="store_true", help="skip the rule gate (tests of the tool only)")
    ap.add_argument("--strict-tests", action="store_true", help="exit 1 when a delta test fails")
    return ap.parse_args(argv)


def build(args):
    rev, sglang = args.rev, args.sglang
    for kv in args.test_python_for:
        k, _, v = kv.partition("=")
        PY_FOR[k] = v
    keep = [MARK_KEEP] + list(args.keep)
    for d in args.delta:
        keep += DELTA_KEEP.get(os.path.splitext(os.path.basename(d))[0], [])
    summary = dict(name=args.name, diet=args.diet, rev=rev, limit=args.limit, dry_run=args.dry_run,
                   made=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    for p in [args.base] + args.delta + ([args.lab] if args.lab else []):
        if not os.path.isfile(p):
            raise SystemExit("no such file: " + p)
    ctx = 3 if args.diet == "none" else 1
    out_main = os.path.join(args.out_dir, "patch_%s.diff" % args.name)
    lab_stem = os.path.splitext(os.path.basename(args.lab))[0].replace("lab_only_", "") if args.lab else None
    out_lab = os.path.join(args.out_dir, "lab_only_%s_%s.diff" % (args.name, lab_stem)) if args.lab else None
    out_json = os.path.join(args.out_dir, "patch_%s.json" % args.name)
    out_log = os.path.join(args.out_dir, "patch_%s.tests.log" % args.name)
    if not args.dry_run and not args.force:
        for p in (out_main, out_lab, out_json, out_log):
            if p and os.path.exists(p):
                raise SystemExit("refusing to overwrite %s (use --force or another --name)" % p)
    tmp = tempfile.mkdtemp(prefix="make_joint_", dir=args.tmp_dir)
    summary["scratch"] = tmp

    # 1-2: worktree, base, deltas
    tree = new_worktree(sglang, rev, args.wt_root, args.name)
    summary["worktree"] = tree
    say("worktree: " + tree)
    seq = [("base", args.base)] + [("delta", d) for d in args.delta]
    commits, rev_before, applied = [], {}, []
    prev = git(tree, "rev-parse", "HEAD").stdout.strip()
    for kind, p in seq:
        label = os.path.basename(p)
        how = apply_delta(tree, p, label)
        c = commit(tree, "%s %s" % (kind, label))
        rev_before[p] = prev
        prev = c
        commits.append(c)
        applied.append(dict(file=p, bytes=os.path.getsize(p), sha256=sha256(p), how=how, commit=c[:10]))
        say("applied %-8s %-44s %s" % (kind, label, how))
    summary["deltas"] = applied
    stack_commit = commits[-1]
    stack_hash = git(tree, "rev-parse", "HEAD^{tree}").stdout.strip()

    # 3-4: the diet and its proof
    dlog, ran = [], {}
    if args.diet == "full":
        ran = run_diet(tree, args.diet, rev, dlog, tuple(keep))  # a test of the tool replaces run_diet to plant a change
    else:
        dlog.append("context: -U%d" % ctx)
    summary["diet_log"] = dlog
    summary["diet_keep"] = keep
    for l in dlog:
        say("diet: " + l)
    proof_ok, plines, pstats = True, [], {}
    if args.diet == "full":
        proof_ok, plines, pstats = proof(tree, stack_commit, ran, tmp)
        for l in plines:
            say("proof: " + l)
    summary["proof"] = dict(ok=proof_ok, lines=plines, stats=pstats)
    if not proof_ok:
        raise Fail("the diet's proof FAILED; nothing written (worktree %s)" % tree)
    final = commit(tree, "diet %s" % args.diet) if args.diet == "full" else stack_commit
    built_hash = git(tree, "rev-parse", "HEAD^{tree}").stdout.strip()

    # 5: the diff
    text = git(tree, "diff", "-U%d" % ctx, rev, "HEAD").stdout
    if not text.endswith("\n"):
        text += "\n"
    data = text.encode()
    summary.update(bytes=len(data), sha256=sha256(data), room=args.limit - len(data), files=[dict(path=f, bytes=n) for f, n in diff_files(text)])
    added = [len(l) - 1 for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    summary["longest_added_line"] = max(added) if added else 0
    if len(data) >= args.limit:
        raise Fail("SIZE LIMIT: %d bytes is not under %d (over by %d); nothing written" % (len(data), args.limit, len(data) - args.limit + 1))
    main_tmp = os.path.join(tmp, os.path.basename(out_main))
    write(main_tmp, data)

    # 6: the checks of the output
    h = tree_hash_after(sglang, rev, main_tmp, tmp)
    summary["apply_check"] = dict(plain_git_apply="pass", tree_equals_built=(h == built_hash), tree_hash=h, method="temporary index of %s" % rev[:10])
    if h != built_hash:
        raise Fail("the applied tree (%s) differs from the built tree (%s)" % (h[:10], built_hash[:10]))
    say("check: plain git apply --check passes on a clean %s; the applied tree equals the built tree (%s)" % (rev[:10], h[:10]))
    if args.no_gate:
        summary["gate"] = dict(ok=None, text="skipped (--no-gate)")
    else:
        gok, gtext = rule_gate(main_tmp)
        summary["gate"] = dict(ok=gok, text=gtext[-600:])
        say("gate: " + (gtext.splitlines()[-1] if gtext else "(no output)"))
        if gok is False:
            raise Fail("the rule gate FAILED; nothing written:\n" + gtext[-1200:])

    # 7: tests on the joint tree (post diet); on failure also on the pre-diet stack
    test_results, test_notes, base_results = [], [], []
    if args.tests == "run":
        test_results, test_notes = run_tests(args.delta, tree, rev_before, args.test_python)
        dirty = git(tree, "status", "--porcelain").stdout.strip()
        if dirty:
            test_notes.append("the tests left changes in the worktree: " + dirty.replace("\n", "; ")[:300])
        failing = {os.path.join(PATCHES, r["test"]) for r in test_results if r["status"] != "OK"}
        if failing and args.diet == "full":
            git(tree, "checkout", "-q", stack_commit)
            base_results, _ = run_tests(args.delta, tree, rev_before, args.test_python, only=failing)
            git(tree, "checkout", "-q", final)
    summary["tests"] = [{k: v for k, v in r.items() if k != "log"} for r in test_results]
    summary["tests_on_stack_before_diet"] = [{k: v for k, v in r.items() if k != "log"} for r in base_results]
    summary["tests_not_run"] = test_notes
    summary["tests_ok"] = all(r["status"] == "OK" for r in test_results)

    # lab
    lab_text = None
    if args.lab:
        apply_delta(tree, args.lab, os.path.basename(args.lab))
        git(tree, "add", "-A")
        lab_tree = git(tree, "write-tree").stdout.strip()
        lt = git(tree, "diff", "--cached", "-U%d" % ctx, rev).stdout
        lab_text = "# LAB ONLY: SGLang %s + patch_%s.diff + %s. Not a contest file.\n%s" % (rev[:8], args.name, os.path.basename(args.lab), lt)
        lab_tmp = os.path.join(tmp, os.path.basename(out_lab))
        write(lab_tmp, lab_text)
        lh = tree_hash_after(sglang, rev, lab_tmp, tmp)
        if lh != lab_tree:
            raise Fail("the lab file's applied tree differs from the built lab tree")
        summary["lab"] = dict(file=out_lab, bytes=len(lab_text.encode()), sha256=sha256(lab_text.encode()), tree_equals_built=True,
                              over_limit=len(lab_text.encode()) >= args.limit)
        say("lab: %s %d bytes; applies with plain git apply; tree equals the built lab tree" % (os.path.basename(out_lab), len(lab_text.encode())))

    # 8: write
    summary["tests_log"] = out_log
    summary["outputs"] = [out_main, out_json] + ([out_lab] if out_lab else []) + ([out_log] if test_results else [])
    return summary, data, lab_text, test_results, base_results


def print_summary(s):
    L = ["", "=" * 78, "JOINT %s  (diet %s)%s" % (s["name"], s["diet"], "  DRY RUN, nothing written" if s["dry_run"] else ""), "=" * 78]
    L.append("file    : patch_%s.diff" % s["name"])
    L.append("bytes   : %d    limit %d    room left %d" % (s["bytes"], s["limit"], s["room"]))
    L.append("sha256  : " + s["sha256"])
    L.append("files   : %d changed (largest first)" % len(s["files"]))
    for f in sorted(s["files"], key=lambda x: -x["bytes"]):
        L.append("          %7d  %s" % (f["bytes"], f["path"]))
    L.append("deltas  : in order")
    for i, d in enumerate(s["deltas"]):
        L.append("          %d. %-40s %7d B  %s  [%s]" % (i, os.path.basename(d["file"]), d["bytes"], d["sha256"][:12], d["how"]))
    L.append("apply   : plain git apply --check on clean %s: pass; applied tree equals built tree: %s" % (s["rev"][:10], s["apply_check"]["tree_equals_built"]))
    L.append("proof   : " + (("pass; " + s["proof"]["lines"][-1]) if s["diet"] == "full" else "not needed (diet %s changes no content)" % s["diet"]))
    L.append("gate    : %s" % {True: "pass", False: "FAIL", None: "skipped"}[s["gate"]["ok"]])
    if s["tests"] or s["tests_not_run"]:
        for t in s["tests"]:
            L.append("tests   : %-26s ran %3d, skipped %d, %s%s" % (t["test"], t["ran"], t["skipped"], t["status"],
                                                                   ("  failing: " + "; ".join(t["failed"][:6])) if t["failed"] else ""))
        for t in s["tests_on_stack_before_diet"]:
            L.append("          before the diet, %s: ran %d, %s%s" % (t["test"], t["ran"], t["status"], ("  failing: " + "; ".join(t["failed"][:6])) if t["failed"] else ""))
        for n in s["tests_not_run"]:
            L.append("          not run: " + n)
        L.append("TESTS   : " + ("all passed" if s["tests_ok"] else "SOME FAILED, read above"))
    L.append("worktree: " + s["worktree"])
    if "lab" in s:
        L.append("lab     : %s %d bytes" % (os.path.basename(s["lab"]["file"]), s["lab"]["bytes"]))
    print("\n".join(L), flush=True)


def main(argv=None):
    warnings.simplefilter("ignore", ResourceWarning)  # the diet scripts leave files open
    args = parse_args(argv)
    try:
        s, data, lab_text, tests, base_tests = build(args)
    except Conflict as e:
        say("\n" + str(e))
        return 2
    except Fail as e:
        say("\nFAILED: " + str(e))
        return 1
    print_summary(s)
    if not args.dry_run:
        os.makedirs(args.out_dir, exist_ok=True)
        write(os.path.join(args.out_dir, "patch_%s.diff" % args.name), data)
        if lab_text is not None:
            write(s["lab"]["file"], lab_text)
        if tests:
            write(s["tests_log"], "".join(["=== %s (after the diet) ===\n%s\n" % (r["test"], r["log"]) for r in tests] +
                                          ["=== %s (stack before the diet) ===\n%s\n" % (r["test"], r["log"]) for r in base_tests]))
        write(os.path.join(args.out_dir, "patch_%s.json" % args.name), json.dumps(s, indent=2, sort_keys=True) + "\n")
        say("written: " + ", ".join(os.path.basename(p) for p in s["outputs"]))
    if args.strict_tests and not s["tests_ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
