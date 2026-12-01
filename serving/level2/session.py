#!/usr/bin/env python3
"""Session A: the Level 2 arms of the first 8x H200 booking, best value first, inside the job's time.

  session.py run --out OUT --work WORK --trace TRACE [--capture] [--setup-rc N ...]
  session.py deadline --started EPOCH     seconds left, seconds setup may take, the deadline's source
  session.py plan [--capture]             the arm order

session_a.sh calls it. README.md, "The first booking (session A)", says what it runs and writes.
"""
import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.dirname(HERE)
FLAGS = os.path.join(SERVING, "flags")
DIAG = os.path.join(FLAGS, "diag.json")
LADDER = "1:1:2,4:1:1,16:1:1,32:1:1"
# The time model, in seconds; measured values replace the guesses as arms finish.
PRIOR_SLOT = {1: 40.0, 4: 50.0, 16: 90.0, 32: 150.0}  # one conversation per user slot, by load
REP_S = 30.0  # per rep: the warm-up conversation, the cache flush, the benchmark's start
PRIOR_COLD, PRIOR_WARM = 30 * 60.0, 18 * 60.0  # tree, import check, server start and stop, report
PATCH_EXTRA = 3 * 60.0  # a new tree: first imports, new Marlin kernels
CAPTURE_WORK = 5 * 60.0
SAFETY, PAD = 1.10, 120.0
WRAPUP = 120.0  # the session ends this long before the runner's kill
STOP_RESERVE = 240.0  # SIGINT comes this long before the end, so level2.py can stop its server
DEFAULT_MINUTES = 200.0  # no deadline found: 230 pod minutes less the image pull and the runner's margin
SECRET = re.compile(r"hf_[A-Za-z0-9]{30,}|rpa_[A-Za-z0-9_-]{20,}")
LEFTOVER = (b"sglang.launch_server", b"sglang::", b"sglang.benchmark")


class Killed(Exception):
    pass


def utc(t=None):
    t = time.time() if t is None else t
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def scrub(text):
    return SECRET.sub("[masked]", text)


def tail_lines(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 400 * n))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return scrub("\n".join(lines[-n:]) + "\n")


# ---- the plan and the time model ---------------------------------------------

def plan(capture=False):
    f = lambda name: [os.path.join(FLAGS, name)]  # noqa: E731
    # Order by value after the Nov 12 H200 bench (research/2026-11-12/patch-m-h200.md): Patch M2 won at every
    # size and routing, so it runs first after stock; Patch M swung 0.46-1.87x with the routing, so the route
    # capture that decides it comes next, and M alone leaves this session (the one-GPU bench settles it).
    arms = [dict(name="S1", what="stock, the judge's rungs", rungs="judge", fresh=True),
            dict(name="S2", what="stock again: noise and the agreement bar", rungs="judge", lane="stock"),
            dict(name="patch_M2", what="Patch M2: Marlin's sorted path under EP", patch="patch_M2.diff",
                 tree="patch_M2", lane="experts")]
    if capture:
        arms.append(dict(name="capture", what="stock server that returns routed experts", kind="capture"))
    arms += [dict(name="set1", what="flag set 1", flags=f("set1_graphs_mixed.json"), lane="flags"),
             dict(name="set2", what="flag set 2", flags=f("set2_prefill_allreduce.json"), lane="flags"),
             dict(name="set3", what="flag set 3, draft width", flags="set3", lane="flags"),
             dict(name="MM2", what="Patches M and M2: tile height and Marlin's sorted path under EP",
                  patch="patch_MM2.diff", tree="patch_MM2", lane="experts")]
    for a in arms:
        a.update(kind=a.get("kind", "level2"), tree=a.get("tree", "stock"), rungs=a.get("rungs", LADDER),
                 status="planned", reason=None)
    return arms


def set3_choice(summary):
    """flag-candidates.md 3.5: width 6 if the accept length is about 3.2 or less at 16-32 users, 10 only
    if it is 4.5 or more at 1 user, else none. 6 wins if both hold: it gains more."""
    loads = (summary or {}).get("loads") or {}

    def median(keys):
        vals = [r.get("accept_length") for k in keys for r in (loads.get(k) or {}).get("reps", [])
                if not r.get("failed")]
        vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        return statistics.median(vals) if vals else None
    high, low = median(("c16", "c32")), median(("c1",))
    seen = "accept length %s at 16-32 users, %s at 1 user" % tuple("-" if v is None else "%.2f" % v
                                                                    for v in (high, low))
    if high is not None and high <= 3.2:
        return "6", seen, high, low
    if low is not None and low >= 4.5:
        return "10", seen, high, low
    return None, seen + ("" if high or low else ": no data") + "; width 8 stays, no boot", high, low


def rungs_of(spec, judge):
    import level2  # noqa: E402  (beside this file)
    return [(r["c"], r["reps"], r["per_slot"]) for r in level2.parse_rungs(spec, judge)]


def measure(summary, total_s, first, patch):
    """A finished arm's time outside the benchmark, and its seconds per conversation per user slot."""
    per_slot = {r["c"]: r["per_slot"] for r in summary.get("rungs", [])}
    slots, bench = {}, 0.0
    for key, load in summary.get("loads", {}).items():
        c = int(key[1:])
        for rep in load.get("reps", []):
            t = rep.get("elapsed_s") or 0.0
            bench += t
            if not rep.get("failed") and t > 0 and c in per_slot:
                slots.setdefault(c, []).append(max(t - REP_S, 0.5 * t) / per_slot[c])
    return {"overhead_s": max(0.0, total_s - bench), "slots": slots, "first": first, "patch": patch}


def estimate(arm, rungs, measured):
    """(seconds, how) for an arm, from the arms run so far, SAFETY and PAD included."""
    warm = [m["overhead_s"] for m in measured if not m["first"]]
    patch_warm = [m["overhead_s"] for m in measured if not m["first"] and m["patch"]]
    cold = [m["overhead_s"] for m in measured if m["first"]]
    extra = PATCH_EXTRA if arm.get("patch") else 0.0
    if arm.get("patch") and patch_warm:
        over, how = max(patch_warm[-2:]), "start and stop as in the last patch arms"
    elif warm:
        over, how = max(warm[-2:]) + extra, "start and stop as in the last arms"
    elif cold:
        over, how = min(cold[-1], PRIOR_WARM) + extra, "start and stop: the first arm's, at most the guess"
    else:
        over, how = PRIOR_COLD + extra, "start and stop: the first-boot guess"
    if arm["kind"] == "capture":
        work, basis = CAPTURE_WORK, "capture: a guess"
    else:
        slot = {}
        for m in measured:
            for c, vals in m["slots"].items():
                slot.setdefault(c, []).extend(vals)
        work = sum(reps * (REP_S + per * (statistics.mean(slot[c]) if c in slot else PRIOR_SLOT.get(c, 150.0)))
                   for c, reps, per in rungs)
        known = sorted(c for c, _, _ in rungs if c in slot)
        basis = "rungs %s: %s" % (arm["rungs"], "measured at %s users" % known if known else "guessed")
    return SAFETY * (over + work) + PAD, "%s %.0f min, %s %.0f min, +%.0f%% +%.0f min" % (
        how, over / 60, basis, work / 60, 100 * (SAFETY - 1), PAD / 60)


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


def find_deadline(started, env=os.environ, environ="/proc/1/environ", minutes=None):
    """(epoch, source): SESSION_DEADLINE; else the runner's job limit, MSOKC_DEADLINE less MSOKC_MARGIN
    from the container's start env (the runner keeps them out of the job's env); else STARTED plus
    SESSION_MINUTES or DEFAULT_MINUTES."""
    try:
        if env.get("SESSION_DEADLINE"):
            return float(env["SESSION_DEADLINE"]), "SESSION_DEADLINE"
    except ValueError:
        pass
    pod = read_environ(environ, ("MSOKC_DEADLINE", "MSOKC_MINUTES", "MSOKC_MARGIN"))
    try:
        end = float(pod["MSOKC_DEADLINE"])
        if "MSOKC_MINUTES" in pod:
            end = min(end, started + 60 * float(pod["MSOKC_MINUTES"]))
        end -= float(pod.get("MSOKC_MARGIN", 300))
        if started < end < started + 6 * 3600:
            return end, "the pod's deadline less the runner's margin (%s)" % environ
    except (KeyError, ValueError):
        pass
    m = minutes or float(env.get("SESSION_MINUTES") or DEFAULT_MINUTES)
    return started + 60 * m, "the job's start plus %g min" % m


# ---- the machine -------------------------------------------------------------

def nvidia(query):
    try:
        r = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []


def leftovers(proc="/proc"):
    """PIDs of SGLang servers, workers and benchmarks, other than this process."""
    pids = []
    for name in os.listdir(proc):
        if name.isdigit() and int(name) != os.getpid():
            try:
                with open(os.path.join(proc, name, "cmdline"), "rb") as f:
                    cmd = f.read()
            except OSError:
                continue
            if any(x in cmd for x in LEFTOVER):
                pids.append(int(name))
    return pids


def free_gpus(log, wait=180.0):
    """Kill what an earlier arm left, then wait until each GPU holds under 2 GiB. Without nvidia-smi
    (the tests) it does nothing."""
    if shutil.which("nvidia-smi") is None:
        return {"checked": False}
    pids = sorted(set(leftovers()) | {int(p) for p in nvidia("--query-compute-apps=pid") if p.isdigit()})
    for sig in (signal.SIGTERM, signal.SIGKILL) if pids else ():
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        time.sleep(15 if sig == signal.SIGTERM else 0)
        log("sent %s to leftover processes %s" % (sig.name, pids))
    t0, used = time.time(), []
    while time.time() - t0 < wait:
        used = [int(float(x.split(",")[1])) for x in nvidia("--query-gpu=index,memory.used")]
        if not used or max(used) < 2048:  # no answer: nothing to wait for
            break
        time.sleep(5)
    return {"checked": True, "killed": pids, "memory_used_mib": used}


# ---- the session -------------------------------------------------------------

class Session:
    def __init__(self, a):
        self.a = a
        self.out, self.work = os.path.abspath(a.out), os.path.abspath(a.work)
        self.runs, self.trees = os.path.join(self.work, "session_a"), os.path.join(self.work, "trees")
        self.src = os.path.abspath(a.sglang_src or os.path.join(self.work, "sglang"))
        self.started = a.started or time.time()
        end, source = find_deadline(self.started, minutes=a.minutes)
        self.end_by = end - WRAPUP
        self.arms = plan(a.capture)
        self.measured, self.child, self.judge = [], None, None
        self.state = {"schema": "msokc-session/1", "session": "A", "started": utc(self.started), "ended": None,
                      "status": "running", "end_by": utc(self.end_by), "end_by_source": source,
                      "order": [x["name"] for x in self.arms], "arms": self.arms}

    def log(self, text):
        print("%s session: %s" % (utc()[11:19], scrub(text)), flush=True)

    def save(self):
        write_json(os.path.join(self.out, "session.json"), self.state)

    def left(self):
        return self.end_by - time.time()

    def py(self, path):
        return [sys.executable, path] + (["--offline"] if self.a.offline else [])

    def run_proc(self, cmd, log_path, limit):
        """CMD in its own process group. At LIMIT, SIGINT (level2.py then stops its server); STOP_RESERVE
        later, SIGKILL. Returns (exit code, cut)."""
        with open(log_path, "ab") as log:
            self.child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                          cwd=os.path.dirname(log_path))
        cut = False
        while True:
            try:
                code = self.child.wait(timeout=max(1.0, limit - time.time()))
                self.child = None
                return code, cut
            except subprocess.TimeoutExpired:
                if cut:
                    self.kill_child()
                    code, self.child = self.child.returncode, None
                    return code, cut
                cut, limit = True, time.time() + STOP_RESERVE
                self.child.send_signal(signal.SIGINT)

    def kill_child(self, grace=0.0):
        p = self.child
        if p is None or p.poll() is not None:
            return
        try:
            if grace:
                p.send_signal(signal.SIGINT)
                p.wait(grace)
                return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(10)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def copy_run(self, arm):
        """The run folder into OUT/runs/NAME, but the server log's last 200 lines for the whole log."""
        src, dst = os.path.join(self.runs, arm["name"]), os.path.join(self.out, "runs", arm["name"])
        for root, _, names in os.walk(src):
            for name in names:
                path = os.path.join(root, name)
                to = os.path.join(dst, os.path.relpath(path, src))
                os.makedirs(os.path.dirname(to), exist_ok=True)
                if name == "server.log":
                    with open(to + ".tail", "w") as g:
                        g.write(tail_lines(path, 200))
                elif name.endswith(".tmp") or os.path.getsize(path) > 64 << 20:
                    continue
                elif name.endswith(".log"):
                    with open(path, "rb") as f, open(to, "w") as g:
                        g.write(scrub(f.read().decode("utf-8", "replace")))
                else:
                    shutil.copy2(path, to)
        if os.path.isdir(dst):
            arm["run_dir"] = os.path.relpath(dst, self.out)

    def has_data(self, name):
        s = read_json(os.path.join(self.runs, name, "summary.json")) or {}
        return os.path.exists(os.path.join(self.runs, name, "runs_r1.json")) and any(
            not r.get("failed") for load in s.get("loads", {}).values() for r in load.get("reps", []))

    def baseline(self):
        """(stock, stock2) for the reports: S1 and S2, or whichever has data."""
        s1, s2 = self.has_data("S1"), self.has_data("S2")
        return ("S1", "S2" if s2 else None) if s1 else (("S2", None) if s2 else (None, None))

    def resolve(self, arm):
        """ARM's flag files, or (None, why) to skip it."""
        flags = arm.get("flags") or []
        if flags == "set3":
            base = "S1" if self.has_data("S1") else "S2"
            width, why, high, low = set3_choice(read_json(os.path.join(self.runs, base, "summary.json")))
            self.state["set3"] = {"width": width, "why": why, "from": base, "accept_16_32": high, "accept_1": low}
            if width is None:
                return None, why
            flags = [os.path.join(FLAGS, "set3_width%s.json" % width)]
            arm["what"] = "flag set 3: draft width %s (%s)" % (width, why)
        arm["flags"] = [DIAG] + flags
        return arm["flags"], None

    def command(self, arm, port, ready):
        run, tree = os.path.join(self.runs, arm["name"]), os.path.join(self.trees, arm["tree"])
        if arm["kind"] == "capture":
            cmd = self.py(os.path.join(HERE, "capture_routes.py")) + [
                "serve", "--tree", tree, "--sglang-src", self.src, "--out", run, "--trace", self.a.trace,
                "--routes", os.path.join(self.out, "routes")]
            extra = self.a.capture_arg
        else:
            cmd = self.py(self.a.level2) + ["run", "--tree", tree, "--out", run, "--trace", self.a.trace,
                                            "--rungs", arm["rungs"], "--label", arm["name"]]
            if arm.get("patch"):
                cmd += ["--patch", os.path.join(self.a.patches, arm["patch"]), "--sglang-src", self.src, "--force"]
            elif arm.get("fresh") or not os.path.exists(os.path.join(tree, ".level2.json")):
                cmd += ["--stock", "--sglang-src", self.src, "--force"]
            extra = self.a.run_arg
        cmd += ["--port", str(port), "--ready-timeout", str(int(ready))]
        cmd += ["--hf-home", self.a.hf_home] if self.a.hf_home else []
        for f in arm["flags"]:
            cmd += ["--flags", f]
        return cmd + [x for e in extra for x in shlex.split(e)]

    def report(self, arm):
        stock, stock2 = self.baseline()
        if stock in (None, arm["name"]) or not self.has_data(arm["name"]):
            return
        rdir = os.path.join(self.out, "reports")
        os.makedirs(rdir, exist_ok=True)
        flags = {}
        for f in arm["flags"][1:]:
            flags.update(read_json(f) or {})
        desc = "%s: %s%s (session A)" % (arm["name"], arm["what"], "".join(
            " " + (k if v == "" else "%s %s" % (k, v)) for k, v in flags.items()))
        out = os.path.join(rdir, arm["name"])
        cmd = self.py(self.a.level2) + ["report", "--stock", os.path.join(self.runs, stock)] + (
            ["--stock2", os.path.join(self.runs, stock2)] if stock2 else []) + [
            "--cand", os.path.join(self.runs, arm["name"]), "--lane", arm.get("lane") or "unsorted",
            "--description", desc, "--json", out + ".json", "--record", out + ".record.json"]
        with open(out + ".txt", "w") as f:
            try:
                code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=600).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        rep = read_json(out + ".json") or {}
        arm["report"] = {"exit_code": code, "against": [stock, stock2], "verdict": rep.get("verdict"),
                         "estimate": rep.get("estimate"), "problems": rep.get("problems")}

    def run_arm(self, arm, est, index):
        name, t0 = arm["name"], time.time()
        run = os.path.join(self.runs, name)
        shutil.rmtree(run, ignore_errors=True)
        os.makedirs(run)
        arm.update(status="running", started=utc(t0))
        self.save()
        arm["gpus_before"] = free_gpus(self.log)
        first = not self.measured
        limit = self.end_by - STOP_RESERVE
        if not first:  # a hung arm must not eat the rest
            limit = min(limit, t0 + 2 * est)
        ready = max(300.0, min(2400.0 if first else 1800.0, limit - time.time() - 60))
        cmd = self.command(arm, self.a.port_base + 10 * index, ready)
        arm["command"] = " ".join(shlex.quote(x) for x in cmd)
        self.log("%s starts: %s (estimate %.0f min, %.0f min left)" % (name, arm["what"], est / 60, self.left() / 60))
        code, cut = self.run_proc(cmd, os.path.join(run, "level2.log"), limit)
        if cut:
            free_gpus(self.log)
        total = time.time() - t0
        arm.update(exit_code=code, elapsed_min=round(total / 60, 1))
        ready_s = (read_json(os.path.join(run, "run.json")) or {}).get("ready_s")
        if ready_s:
            arm["ready_min"] = round(ready_s / 60, 1)
        if cut:
            arm.update(status="cut", reason="stopped at its time limit; the data are partial")
        elif code:
            arm.update(status="failed", reason="exit code %s; see runs/%s/level2.log" % (code, name))
        else:
            arm["status"] = "ok"
        summary = read_json(os.path.join(run, "summary.json"))
        if summary:
            arm["loads"] = loads = {k: dict(v.get("median") or {}, accept_length=[
                r.get("accept_length") for r in v.get("reps", [])]) for k, v in summary.get("loads", {}).items()}
            bad = [k for k, m in loads.items() if m.get("failed_reps") or m.get("errors") or m.get("wrong_token_count")]
            missing = sorted({"c%d" % c for c, _, _ in rungs_of(arm["rungs"], self.judge)} - set(loads),
                             key=lambda k: int(k[1:]))
            if arm["status"] == "ok" and (bad or missing):
                arm.update(status="partial", reason="problems at %s, missing %s" % (bad or "none", missing or "none"))
            if arm["status"] in ("ok", "partial"):
                self.measured.append(measure(summary, total, first, bool(arm.get("patch"))))
        elif arm["status"] == "ok" and arm["kind"] != "capture":
            arm.update(status="failed", reason="no summary.json")
        if arm["status"] == "failed":
            self.log("%s failed; level2.log ends:\n%s" % (name, tail_lines(os.path.join(run, "level2.log"), 30)))
        self.copy_run(arm)
        if arm["kind"] != "capture":
            self.report(arm)
        arm["ended"] = utc()
        self.log("%s %s in %.1f min%s" % (name, arm["status"], (time.time() - t0) / 60,
                                          "; verdict %s" % arm["report"]["verdict"] if arm.get("report") else ""))
        self.save()

    def setup_done(self):
        """Record setup and the trace; copy the machine record and setup log. Returns why to stop, or None."""
        a = self.a
        self.state["setup"] = {"exit_code": a.setup_rc, "trace_exit_code": a.trace_rc, "started": None, "ended": None}
        if a.setup_started and a.setup_ended:
            self.state["setup"].update(started=utc(a.setup_started), ended=utc(a.setup_ended),
                                       minutes=round((a.setup_ended - a.setup_started) / 60, 1))
        rec = read_json(os.path.join(self.work, "machine_record.json"))
        if rec:
            write_json(os.path.join(self.out, "setup", "machine_record.json"), rec)
            self.state["node"] = rec.get("node")
        logs = os.path.join(self.work, "logs")
        for name in sorted(os.listdir(logs)) if os.path.isdir(logs) else []:
            if name.startswith("setup-") and name.endswith(".log"):
                os.makedirs(os.path.join(self.out, "setup"), exist_ok=True)
                with open(os.path.join(self.out, "setup", name), "w") as f:
                    f.write(tail_lines(os.path.join(logs, name), 2000))
        if a.setup_rc not in (None, 0):
            return "setup failed (exit %s%s)" % (a.setup_rc, ", its time limit" if a.setup_rc == 124 else "")
        if a.trace_rc not in (None, 0) or not os.path.exists(a.trace):
            return "no trace (make_trace.py exit %s)" % a.trace_rc
        return None

    def run(self):
        signal.signal(signal.SIGTERM, self.on_term)
        try:
            self.save()
            stop = first_stop = self.setup_done()
            if stop is None:
                try:
                    import level2  # noqa: E402
                    self.judge, self.state["judge_source"] = level2.load_judge(self.a.offline)
                except Exception as e:  # every arm needs it
                    stop = first_stop = "level2.py could not load the judge's settings: %s" % e
            for i, arm in enumerate(self.arms):
                why = stop or ("not in --only" if self.a.only and arm["name"] not in self.a.only else None)
                if not why and arm["name"] not in ("S1", "S2") and self.baseline()[0] is None:
                    why = "no stock baseline: S1 and S2 have no data, so later arms have nothing to compare with"
                if not why:
                    why = self.resolve(arm)[1]
                if not why:
                    rungs = [] if arm["kind"] == "capture" else rungs_of(arm["rungs"], self.judge)
                    est, how = estimate(arm, rungs, self.measured)
                    arm.update(estimate_min=round(est / 60, 1), estimate_how=how)
                    if est > self.left() - STOP_RESERVE / 2:  # room for a forced stop too
                        why = "not enough time: needs about %.0f min (%s), %.0f min left" % (
                            est / 60, how, self.left() / 60)
                        stop = "skipped with the rest: %s did not fit in the time left" % arm["name"]
                if why:
                    arm.update(status="skipped", reason=why)
                    if why != stop:
                        self.log("%s skipped: %s" % (arm["name"], why))
                    continue
                self.run_arm(arm, est, i)
            self.state["baseline"] = dict(zip(("stock", "stock2"), self.baseline()))
            ran = [x for x in self.arms if x["status"] != "skipped"]
            ok = ran and all(x["status"] == "ok" for x in ran)
            self.state["status"] = first_stop or ("done" if ok else "done with problems" if ran else
                                                  "nothing ran: %s" % (stop or "every arm was skipped"))
            return 0 if ok and not first_stop else 1
        except Killed:
            self.state["status"] = "killed: the job got SIGTERM at its time limit"
            self.kill_child(grace=3.0)
            for arm in self.arms:
                if arm["status"] == "running":
                    arm.update(status="killed", reason="the job got SIGTERM", ended=utc())
                    self.copy_run(arm)
            return 143
        finally:
            self.state["ended"] = utc()
            self.save()
            self.log("status: %s; session.json in %s" % (self.state["status"], self.out))

    def on_term(self, *_):
        if not self.state.get("term"):  # once: a second TERM must not cut the saving short
            self.state["term"] = utc()
            raise Killed()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="run the arms; write OUT/session.json")
    for name in ("--out", "--work", "--trace"):
        p.add_argument(name, required=True)
    p.add_argument("--hf-home", default=os.environ.get("HF_HOME"))
    p.add_argument("--sglang-src", help="SGLang at the judge's commit (default WORK/sglang)")
    p.add_argument("--patches", default=os.path.join(SERVING, "patches"))
    p.add_argument("--capture", action="store_true", help="the route capture as the last arm")
    p.add_argument("--only", type=lambda s: s.split(","), help="only these arms, e.g. S1,S2,MM2")
    p.add_argument("--started", type=float, help="the job's start, epoch seconds")
    p.add_argument("--minutes", type=float, help="the budget from --started when no deadline is found")
    for name in ("--setup-rc", "--trace-rc"):
        p.add_argument(name, type=int)
    for name in ("--setup-started", "--setup-ended"):
        p.add_argument(name, type=float)
    p.add_argument("--offline", action="store_true", help="judge settings from judge_api_cache.json")
    p.add_argument("--run-arg", action="append", default=[], help="more level2.py run flags (tests)")
    p.add_argument("--capture-arg", action="append", default=[], help="more capture_routes.py serve flags")
    p.add_argument("--level2", default=os.path.join(HERE, "level2.py"), help="the level2.py to run (tests)")
    p.add_argument("--port-base", type=int, default=30000, help="arm i serves on this + 10 i")
    p = sub.add_parser("deadline")
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--minutes", type=float)
    sub.add_parser("plan").add_argument("--capture", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(" ".join(x["name"] for x in plan(a.capture)))
        return 0
    if a.cmd == "deadline":
        import level2  # noqa: E402
        end, source = find_deadline(a.started, minutes=a.minutes)
        left = end - WRAPUP - time.time()
        s1 = plan()[0]
        est, _ = estimate(s1, rungs_of(s1["rungs"], level2.load_judge(offline=True)[0]), [])
        print("%d %d %s" % (left, left - est - STOP_RESERVE / 2, source))
        return 0
    for k in ("trace", "level2", "patches", "hf_home"):  # arms run from their own folders
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    return Session(a).run()


if __name__ == "__main__":
    sys.exit(main())
