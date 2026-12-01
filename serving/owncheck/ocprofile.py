#!/usr/bin/env python3
"""Own check: where the host (non-GPU) time goes in a server step. Lab only: never part of a contest patch, never run by the plain own-check.

Used by serving/owncheck/run_profile_job.sh. Three commands:

  ocprofile.py run --out DIR --timeline FILE [--pyspy PATH]   the sampler: waits for the own-check's `server_ready` line in FILE, finds
                                                                the server's processes, then samples until `ladder_end` (or DIR/STOP)
  ocprofile.py summarize --out DIR                            reads DIR and writes DIR/summary.json and DIR/summary.md
  ocprofile.py dry --out DIR [--sampler auto|stub]            the whole thing against the fake server of the own-check tests, no GPU

What it records (DIR/raw/, gzip):
  * py-spy record --format raw, 100 Hz, native frames off, --idle, on the HTTP process (the server's main process: the tokenizer manager
    and its uvicorn loop), the detokenizer, scheduler rank 0 and one other scheduler rank. A second recorder with --gil on the HTTP process
    and on rank 0 shows only what holds the GIL. SGLang names its children with setproctitle: `sglang::scheduler_TP0_EP0`,
    `sglang::detokenizer` (python/sglang/srt/managers/scheduler.py:6294, detokenizer_manager.py:551 at commit 297e54fd).
  * nvidia-smi --query-gpu=index,utilization.gpu,power.draw -lms 200 for every GPU, each line stamped with the time it arrived.
  * /proc, 1 Hz, for every server process: user and system CPU time, voluntary and involuntary context switches (all threads), threads.
py-spy raw output has no time stamps, so the recorders restart at each phase edge the client reports: one file for the first-turn phase of
a repetition (start to the first token of the last first turn) and one for the rest (later turns and decode). Between repetitions (the
cache flush) nothing is recorded.

Cost: py-spy runs with --nonblocking (it does not stop the process to read it; a stack may be torn now and then). Blocking mode, py-spy's
default, stops the target for each sample and is known to slow it by a few percent at 100 Hz; the job runs blocking only with PROFILE_BLOCKING=1.
The sampler's own CPU time (this program and the py-spy children) is in summary.json under meta. Compare tok/s per GPU with an unprofiled run
before you trust a speed from a profiled one.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
TOP = 40
GPU_QUERY = "index,utilization.gpu,power.draw"


def say(msg):
    print("%s ocprofile: %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


# ---- /proc ------------------------------------------------------------------------------------------------------------

def proc_table():
    """{pid: dict(ppid, sid, utime, stime, threads)} from /proc/*/stat."""
    out = {}
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for n in names:
        if not n.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % n) as f:
                s = f.read()
            fl = s[s.rindex(")") + 2:].split()
            out[int(n)] = {"ppid": int(fl[1]), "sid": int(fl[3]), "utime": int(fl[11]), "stime": int(fl[12]), "threads": int(fl[17])}
        except (OSError, ValueError, IndexError):
            continue
    return out


def cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            c = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        if c:
            return c
        with open("/proc/%d/comm" % pid) as f:
            return f.read().strip()
    except OSError:
        return ""


def ctx_switches(pid):
    """(voluntary, involuntary) context switches summed over the process's threads."""
    v = i = 0
    try:
        tids = os.listdir("/proc/%d/task" % pid)
    except OSError:
        return None
    for t in tids:
        try:
            with open("/proc/%d/task/%s/status" % (pid, t)) as f:
                for line in f:
                    if line.startswith("voluntary_ctxt_switches"):
                        v += int(line.split()[1])
                    elif line.startswith("nonvoluntary_ctxt_switches"):
                        i += int(line.split()[1])
        except (OSError, ValueError):
            continue
    return v, i


TITLE = re.compile(r"sglang::(\S+)")


def find_server(root_pid, http_regex, table=None):
    """{pid: role} for the server's processes. The server is the session and the descendants of `root_pid` (the own-check starts it as a
    session leader), plus every process whose command line is an `sglang::` title (SGLang's setproctitle). Role: `http_main` for the main
    process (the one whose command line matches `http_regex`, else the root), `scheduler_TP0_EP0`, `detokenizer`, ... for the titled ones."""
    table = table or proc_table()
    members = set()
    if root_pid in table:
        sid = table[root_pid]["sid"]
        members = {p for p, v in table.items() if v["sid"] == sid or p == root_pid}
        grew = True
        while grew:
            grew = False
            for p, v in table.items():
                if p not in members and v["ppid"] in members:
                    members.add(p)
                    grew = True
    cmds = {p: cmdline(p) for p in table if p in members or True}
    for p, c in cmds.items():
        if c.startswith("sglang::"):
            members.add(p)
    rx = re.compile(http_regex)
    main = None
    for p in sorted(members):
        if rx.search(cmds.get(p, "")) and not cmds[p].startswith("sglang::") and not cmds[p].startswith("py-spy"):
            main = p
            break
    if main is None and root_pid in table:
        main = root_pid
    roles = {}
    for p in sorted(members):
        c = cmds.get(p, "")
        m = TITLE.match(c)
        if p == main:
            roles[p] = "http_main"
        elif m:
            roles[p] = m.group(1)
        else:
            roles[p] = "other:" + (os.path.basename(c.split()[0]) if c.split() else "?") + ":%d" % p
    return roles


def pick_targets(roles, ranks, gil=True):
    """[(label, pid, with_gil_pass)]: the HTTP process, the detokenizer, scheduler rank 0 and one other rank."""
    out, notes = [], []
    byrole = {}
    for p, r in roles.items():
        byrole.setdefault(r, p)
    for p, r in roles.items():
        if r == "http_main":
            out.append(("http_main", p, gil))
    for p, r in roles.items():
        if r == "detokenizer":
            out.append(("detokenizer", p, False))
            break
    else:
        notes.append("no `sglang::detokenizer` process found")
    for k, rank in enumerate(ranks):
        hit = [(p, r) for p, r in roles.items() if re.match(r"scheduler.*_TP%d(_|$)" % rank, r)]
        if hit:
            out.append(("sched_r%d" % rank, hit[0][0], gil and k == 0))
        else:
            notes.append("no scheduler process for TP%d found" % rank)
    if not any(l == "http_main" for l, _, _ in out):
        notes.append("no HTTP (main) process found")
    return out, notes


# ---- recorders --------------------------------------------------------------------------------------------------------

class PySpyRecorder:
    def __init__(self, exe, pid, path, rate, gil, blocking, logf):
        cmd = [exe, "record", "--pid", str(pid), "--rate", str(rate), "--format", "raw", "--output", path]
        cmd += ["--gil"] if gil else ["--idle"]
        if not blocking:
            cmd.append("--nonblocking")
        self.path = path
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=logf)

    def signal_stop(self):
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGINT)
            except OSError:
                pass

    def finish(self, limit=20.0):
        try:
            self.proc.wait(limit)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        return self.proc.returncode


class StubRecorder:
    """No py-spy here (or it could not be installed): sample /proc/PID/task/*/{stat,wchan} at 20 Hz and write the same collapsed format.
    A frame is the thread's kernel wait channel, or `running`. Not a Python profile: it only shows how often threads wait."""

    def __init__(self, pid, path, rate=20.0):
        self.pid, self.path, self.rate = pid, path, rate
        self.stop = threading.Event()
        self.counts = collections.Counter()
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        step = 1.0 / self.rate
        while not self.stop.is_set():
            try:
                for t in os.listdir("/proc/%d/task" % self.pid):
                    try:
                        with open("/proc/%d/task/%s/stat" % (self.pid, t)) as f:
                            s = f.read()
                        state = s[s.rindex(")") + 2:].split()[0]
                        if state == "R":
                            leaf = "running (stub)"
                        else:
                            with open("/proc/%d/task/%s/wchan" % (self.pid, t)) as f:
                                leaf = (f.read().strip() or "0") + " (wchan)"
                        kind = "stub:main" if int(t) == self.pid else "stub:helper"
                        self.counts[(kind, leaf)] += 1
                    except OSError:
                        continue
            except OSError:
                return
            self.stop.wait(step)

    def signal_stop(self):
        self.stop.set()

    def finish(self, limit=5.0):
        self.th.join(limit)
        with open(self.path, "w") as f:
            for (kind, leaf), n in self.counts.items():
                f.write("%s;%s %d\n" % (kind, leaf, n))
        return 0


class CpuSampler(threading.Thread):
    def __init__(self, path, root_pid, http_regex, hz=1.0):
        super().__init__(daemon=True)
        self.path, self.root, self.rx, self.hz = path, root_pid, http_regex, hz
        self.stop_ev = threading.Event()
        self.roles = {}

    def run(self):
        with open(self.path, "w") as f:
            while not self.stop_ev.is_set():
                t = time.time()
                table = proc_table()
                self.roles = find_server(self.root, self.rx, table)
                for pid, role in self.roles.items():
                    v = table.get(pid)
                    cs = ctx_switches(pid)
                    if not v or cs is None:
                        continue
                    f.write(json.dumps({"t": round(t, 3), "pid": pid, "role": role, "user_s": v["utime"] / CLK, "sys_s": v["stime"] / CLK,
                                        "vol": cs[0], "invol": cs[1], "threads": v["threads"]}) + "\n")
                f.flush()
                self.stop_ev.wait(max(0.0, 1.0 / self.hz - (time.time() - t)))


class GpuSampler:
    def __init__(self, path):
        self.path, self.note, self.proc = path, None, None
        try:
            self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=" + GPU_QUERY, "--format=csv,noheader,nounits", "-lms", "200"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            self.note = "nvidia-smi not started: %s" % e
            return
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        with open(self.path, "w") as f:
            for line in self.proc.stdout:
                t = time.time()
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 3:
                    f.write("%.3f,%s,%s,%s\n" % (t, parts[0], parts[1], parts[2]))
                    f.flush()

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def gzip_file(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f, gzip.open(path + ".gz", "wb", 6) as g:
        shutil.copyfileobj(f, g)
    os.unlink(path)
    return path + ".gz"


# ---- the controller ---------------------------------------------------------------------------------------------------

class Profiler:
    def __init__(self, out, timeline, pyspy=None, sampler="auto", rate=100, ranks=(0, 4), http_regex=r"launch_server", gil=True,
                 blocking=False, stub_rate=20.0, wait_ready=None):
        self.out, self.timeline, self.pyspy, self.rate, self.ranks = out, timeline, pyspy, rate, list(ranks)
        self.rx, self.gil, self.blocking, self.stub_rate = http_regex, gil, blocking, stub_rate
        self.raw = os.path.join(out, "raw")
        os.makedirs(self.raw, exist_ok=True)
        self.stop_ev = threading.Event()
        self.notes, self.segments, self.targets = [], [], []
        self.sampler = sampler
        if sampler == "stub":
            self.notes.append("the stub sampler (/proc wait channels at %.0f Hz) ran by request: it shows how often threads wait, not which Python "
                              "frames run." % stub_rate)
        if sampler == "auto":
            self.sampler = "pyspy" if pyspy and os.path.exists(pyspy) else "stub"
            if self.sampler == "stub":
                self.notes.append("py-spy is not available: the stub sampler (/proc wait channels at %.0f Hz) ran instead. It shows how often threads wait, "
                                  "not which Python frames run." % stub_rate)
        if self.sampler == "pyspy" and not (pyspy and os.path.exists(pyspy)):
            self.notes.append("py-spy requested but %r does not exist" % pyspy)
            self.sampler = "stub"
        self.logf = open(os.path.join(self.raw, "pyspy.log"), "a")
        self.version = None
        if self.sampler == "pyspy":
            try:
                self.version = subprocess.run([pyspy, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                self.version = "unknown"
        self.cpu = self.gpu = None
        self.live = []
        self.t_start = None

    # -- the segments
    def start_segment(self, rung, rep, phase):
        self.live = []
        tag = "r%s.rep%s.%s" % (rung, rep, phase)
        for label, pid, with_gil in self.targets:
            for pas in (["all_threads", "gil"] if with_gil else ["all_threads"]):
                if pas == "gil" and self.sampler != "pyspy":
                    continue
                path = os.path.join(self.raw, "%s.%s.%s.txt" % (label, pas, tag))
                try:
                    rec = (PySpyRecorder(self.pyspy, pid, path, self.rate, pas == "gil", self.blocking, self.logf) if self.sampler == "pyspy"
                           else StubRecorder(pid, path, self.stub_rate))
                except OSError as e:
                    self.notes.append("could not start a recorder for %s: %s" % (label, e))
                    continue
                self.live.append((label, pas, rung, rep, phase, path, rec, time.time()))

    def stop_segment(self):
        for x in self.live:
            x[6].signal_stop()
        for label, pas, rung, rep, phase, path, rec, t0 in self.live:
            rc = rec.finish()
            gz = gzip_file(path)
            self.segments.append({"label": label, "pass": pas, "rung": rung, "rep": rep, "phase": phase, "file": os.path.basename(gz) if gz else None,
                                  "rc": rc, "t_started": round(t0, 3), "t_stopped": round(time.time(), 3)})
            if rc not in (0, None) and gz is None:
                self.note_once("py-spy for %s exited with %s and wrote no file (first error: %s)" % (label, rc, self.last_error()))
        self.live = []

    def note_once(self, msg):
        if msg not in self.notes:
            self.notes.append(msg)

    def last_error(self):
        try:
            self.logf.flush()
            with open(self.logf.name) as f:
                lines = [x.strip() for x in f if x.strip() and "rror" in x]
            return lines[-1][:300] if lines else "see raw/pyspy.log"
        except OSError:
            return "see raw/pyspy.log"

    # -- the loop
    def read_events(self, pos):
        evs = []
        try:
            with open(self.timeline, "rb") as f:
                f.seek(pos)
                data = f.read()
        except OSError:
            return evs, pos
        cut = data.rfind(b"\n")
        if cut < 0:
            return evs, pos
        for line in data[:cut].splitlines():
            try:
                evs.append(json.loads(line))
            except ValueError:
                pass
        return evs, pos + cut + 1

    def should_stop(self):
        return self.stop_ev.is_set() or os.path.exists(os.path.join(self.out, "STOP"))

    def run(self):
        self.t_start = time.time()
        pos, root, cur, pending = 0, None, None, []
        while root is None and not self.should_stop():
            evs, pos = self.read_events(pos)
            for e in evs:
                if root is not None:
                    pending.append(e)  # lines after server_ready in the same read: the first repetition may already have started
                elif e.get("ev") == "server_ready":
                    root = e.get("pid")
                if e.get("ev") == "ladder_end":
                    self.stop_ev.set()
            if root is None:
                time.sleep(0.05)
        if root is None:
            self.notes.append("the server never became ready (or its pid was not in the timeline): nothing was sampled")
            return self.finish()
        for _ in range(30):  # the children can be a moment behind /health
            roles = find_server(root, self.rx)
            self.targets, tn = pick_targets(roles, self.ranks, self.gil)
            if not tn or self.should_stop():
                break
            time.sleep(0.1)
        self.notes += tn
        self.roles = roles
        say("server pid %s: %d processes; sampling %s with %s" % (root, len(roles), [(l, p) for l, p, _ in self.targets], self.sampler))
        self.cpu = CpuSampler(os.path.join(self.out, "cpu.jsonl"), root, self.rx)
        self.cpu.start()
        self.gpu = GpuSampler(os.path.join(self.out, "gpu.csv"))
        if self.gpu.note:
            self.notes.append(self.gpu.note)
        while not self.should_stop():
            evs, pos = self.read_events(pos)
            evs, pending = pending + evs, []
            for e in evs:
                ev = e.get("ev")
                if ev == "rep_start":
                    cur = (e.get("rung"), e.get("rep"))
                    self.stop_segment()
                    self.start_segment(cur[0], cur[1], "first_turn")
                elif ev == "first_turn_done" and cur:
                    self.stop_segment()
                    self.start_segment(cur[0], cur[1], "rest")
                elif ev == "rep_end":
                    self.stop_segment()
                    cur = None
                elif ev == "ladder_end":
                    self.stop_ev.set()
            if not evs:
                time.sleep(0.05)
        # a last look at the timeline: events written just before the stop
        evs, pos = self.read_events(pos)
        self.stop_segment()
        return self.finish()

    def finish(self):
        self.stop_segment()
        if self.cpu:
            self.cpu.stop_ev.set()
            self.cpu.join(5)
        if self.gpu:
            self.gpu.stop()
        ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        me = resource.getrusage(resource.RUSAGE_SELF)
        meta = {"sampler": self.sampler, "py_spy": self.version, "rate_hz": self.rate if self.sampler == "pyspy" else self.stub_rate,
                "blocking": self.blocking if self.sampler == "pyspy" else None, "native_frames": False, "idle": True,
                "targets": [{"label": l, "pid": p, "gil_pass": g} for l, p, g in self.targets], "ranks": self.ranks,
                "sampler_cpu_s": {"controller": round(me.ru_utime + me.ru_stime, 2), "children_py_spy_nvidia_smi": round(ch.ru_utime + ch.ru_stime, 2)},
                "sampler_wall_s": round(time.time() - (self.t_start or time.time()), 1), "segments": self.segments,
                "nvidia_smi": "ok" if self.gpu and not self.gpu.note else "missing", "notes": self.notes}
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return meta


# ---- the summary ------------------------------------------------------------------------------------------------------

FRAME_LINE = re.compile(r":\d+\)$")
NATIVE_FILE = re.compile(r"/(torch|triton|flashinfer|sgl_kernel|deep_gemm|deepep|cuda|nccl)[/_.]")
NATIVE_FUNC = re.compile(r"^(synchronize|wait_stream|wait_event|item|tolist|cpu|numpy|record_event|elapsed_time|_sync\w*|cuda_sync\w*)\b")
WAIT_FUNC = re.compile(r"(sleep|select|poll|epoll|recv|accept|wait|acquire|lock|get|park|futex|join|read)\b", re.I)
WAIT_FILE = re.compile(r"(threading|selectors|queue|zmq|asyncio/base_events|multiprocessing/(connection|queues|synchronize)|socket|ssl)")


def strip_line(frame):
    return FRAME_LINE.sub(")", frame)


def classify_leaf(leaf):
    """wait, native, or python. Heuristics on one frame's text: py-spy without native frames shows the Python caller of a C call as the
    leaf, so `native` means a leaf in torch/triton/flashinfer/CUDA-sync code, not a proven C frame."""
    m = re.match(r"(.*?) \((.*?)(?::\d+)?\)$", leaf)
    func, file = (m.group(1), m.group(2)) if m else (leaf, "")
    if "(wchan)" in leaf:  # stub sampler: the kernel's wait channel
        return "wait"
    if "(stub)" in leaf:
        return "python"
    if NATIVE_FUNC.match(func) or NATIVE_FILE.search("/" + file):
        return "native"
    if WAIT_FUNC.search(func) or WAIT_FILE.search(file):
        return "wait"
    return "python"


THREAD_ROOT = re.compile(r"(^|\.)_bootstrap \(.*threading\.py")


def thread_kind(frames):
    if any(THREAD_ROOT.search(f) for f in frames) or (frames and frames[0] == "stub:helper"):
        return "helper_threads"
    return "main_thread"


def read_collapsed(path):
    c = collections.Counter()
    try:
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                stack, _, n = line.rpartition(" ")
                if not n.isdigit() or not stack:
                    continue
                c[tuple(stack.split(";"))] += int(n)
    except (OSError, EOFError):
        pass
    return c


def share(counts, total):
    return {k: round(v / total, 4) for k, v in counts.items()} if total else {}


def profile_of(stacks):
    """The summary of one merged Counter of stacks."""
    total = sum(stacks.values())
    incl, leaf = collections.Counter(), collections.Counter()
    cls, kind_cls, kinds = collections.Counter(), {}, collections.Counter()
    for st, n in stacks.items():
        for f in set(strip_line(x) for x in st):
            incl[f] += n
        leaf[st[-1]] += n
        c = classify_leaf(st[-1])
        k = thread_kind(st)
        cls[c] += n
        kinds[k] += n
        kind_cls.setdefault(k, collections.Counter())[c] += n
    top = lambda cn: [{"frame": f, "samples": n, "share": round(n / total, 4)} for f, n in cn.most_common(TOP)]
    return {"samples": total, "top_inclusive": top(incl), "top_leaf": top(leaf), "leaf_class_share": share(cls, total),
            "by_thread_kind": {k: {"samples": kinds[k], "leaf_class_share": share(kind_cls[k], kinds[k])} for k in kinds}}


def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def interp(series, t):
    """series: sorted [(t, v)]; v at t by linear interpolation, clamped to the ends. None when empty."""
    if not series:
        return None
    if t <= series[0][0]:
        return series[0][1]
    if t >= series[-1][0]:
        return series[-1][1]
    lo, hi = 0, len(series) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if series[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    (t0, v0), (t1, v1) = series[lo], series[hi]
    return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def load_windows(timeline):
    ev = []
    try:
        for line in open(timeline):
            try:
                ev.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        return []
    reps, out = {}, []
    for e in ev:
        if e.get("ev") in ("rep_start", "first_turn_done", "rep_end"):
            reps.setdefault((e["rung"], e["rep"]), {})[e["ev"]] = e["t"]
    for (rung, rep), d in sorted(reps.items()):
        s, m, e = d.get("rep_start"), d.get("first_turn_done"), d.get("rep_end")
        if s is None:
            continue
        if m is not None:
            out.append({"rung": rung, "rep": rep, "phase": "first_turn", "t0": s, "t1": m})
            if e is not None:
                out.append({"rung": rung, "rep": rep, "phase": "rest", "t0": m, "t1": e})
        elif e is not None:
            out.append({"rung": rung, "rep": rep, "phase": "whole_rep_no_first_turn_mark", "t0": s, "t1": e})
    for w in out:
        w["wall_s"] = round(w["t1"] - w["t0"], 3)
    return out


def load_cpu(path):
    by = collections.defaultdict(list)
    try:
        for line in open(path):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            by[(d["pid"], d["role"])].append(d)
    except OSError:
        pass
    return by


def cpu_for(by, windows):
    """Per process over the windows: CPU seconds per wall second (user, system), context switches per second, threads."""
    out = {}
    wall = sum(w["wall_s"] for w in windows)
    for (pid, role), rows in by.items():
        rows.sort(key=lambda r: r["t"])
        acc = collections.Counter()
        for w in windows:
            for k in ("user_s", "sys_s", "vol", "invol"):
                s = [(r["t"], r[k]) for r in rows]
                a, b = interp(s, w["t0"]), interp(s, w["t1"])
                if a is not None:
                    acc[k] += b - a
        if wall <= 0:
            continue
        out["%s:%d" % (role, pid)] = {"cpu_user_per_wall_s": round(acc["user_s"] / wall, 3), "cpu_sys_per_wall_s": round(acc["sys_s"] / wall, 3),
                                      "cpu_total_per_wall_s": round((acc["user_s"] + acc["sys_s"]) / wall, 3),
                                      "voluntary_ctx_switches_per_s": round(acc["vol"] / wall, 1),
                                      "involuntary_ctx_switches_per_s": round(acc["invol"] / wall, 1),
                                      "threads_max": max(r["threads"] for r in rows), "samples_1hz": len(rows)}
    return out


def load_gpu(path):
    by = collections.defaultdict(list)
    try:
        for line in open(path):
            p = line.strip().split(",")
            if len(p) == 4:
                try:
                    by[int(p[1])].append((float(p[0]), float(p[2]), float(p[3]) if p[3] not in ("", "[N/A]") else None))
                except ValueError:
                    pass
    except OSError:
        pass
    return by


def gpu_for(by, windows):
    out = {}
    for g, rows in sorted(by.items()):
        util, power = [], []
        for t, u, pw in rows:
            if any(w["t0"] <= t < w["t1"] for w in windows):
                util.append(u)
                if pw is not None:
                    power.append(pw)
        out[str(g)] = {"samples": len(util), "util_mean": round(sum(util) / len(util), 2) if util else None,
                       "util_p10": round(percentile(util, 10), 2) if util else None,
                       "power_mean_w": round(sum(power) / len(power), 1) if power else None}
    return out


def summarize(out):
    meta = json.load(open(os.path.join(out, "meta.json"))) if os.path.exists(os.path.join(out, "meta.json")) else {"notes": ["no meta.json: the sampler did not finish"]}
    windows = load_windows(os.path.join(out, "timeline.jsonl"))
    cpu, gpu = load_cpu(os.path.join(out, "cpu.jsonl")), load_gpu(os.path.join(out, "gpu.csv"))
    rungs = sorted({w["rung"] for w in windows})
    phases = sorted({w["phase"] for w in windows}, key=lambda p: (p != "first_turn", p))
    res = {"meta": meta, "windows": windows, "phases": {}}
    for rung in rungs + ["all"]:
        for ph in phases:
            ws = [w for w in windows if w["phase"] == ph and (rung == "all" or w["rung"] == rung)]
            if not ws:
                continue
            procs = {}
            for seg in meta.get("segments", []):
                if seg["phase"] != ph or not seg["file"] or (rung != "all" and seg["rung"] != rung):
                    continue
                d = procs.setdefault(seg["label"], {}).setdefault(seg["pass"], collections.Counter())
                d.update(read_collapsed(os.path.join(out, "raw", seg["file"])))
            entry = {"wall_s": round(sum(w["wall_s"] for w in ws), 2), "reps": len(ws),
                     "processes": {lab: {pas: profile_of(c) for pas, c in passes.items()} for lab, passes in sorted(procs.items())},
                     "cpu": cpu_for(cpu, ws), "gpu": gpu_for(gpu, ws)}
            res["phases"]["%s/%s" % (rung, ph)] = entry
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(markdown(res))
    return res


def pct(x):
    return "-" if x is None else "%.0f%%" % (100 * x)


def markdown(res):
    meta = res["meta"]
    L = ["# Profile of the server's host time", "",
         "Lab only. Sampler: **%s**%s, %s Hz, native frames off, --idle %s; GIL pass on the HTTP process and rank 0 only; %s." % (
             meta.get("sampler"), (" (%s)" % meta["py_spy"]) if meta.get("py_spy") else "", meta.get("rate_hz"), "on",
             "py-spy --nonblocking (no stop of the target)" if meta.get("blocking") is False else
             "py-spy blocking (stops the target for each sample)" if meta.get("blocking") else "stub sampler")]
    for n in meta.get("notes", []):
        L.append("- NOTE: " + n)
    L += ["", "Cost of the samplers: this program and its py-spy and nvidia-smi children used %s CPU s over %s s of wall time. py-spy's own cost on "
              "the target is known to be small with --nonblocking and a few percent per target when it stops the process for each sample "
              "(100 Hz, several threads); both are unmeasured here. Compare tok/s per GPU against an unprofiled run before you read a speed from "
              "this one." % (meta.get("sampler_cpu_s"), meta.get("sampler_wall_s")),
          "", "Phases: `first_turn` runs from the repetition's first send to the first token of the last first turn (one per slot); `rest` is "
              "later turns and decode up to the last stream end. Samples are thread samples: every thread of the process is read at each tick, so "
              "idle helper threads count as waiting. `by thread kind` splits them by whether the stack sits under a `threading` bootstrap "
              "(helper thread) or not (the process's main thread: the scheduler's event loop, uvicorn's loop).",
          "Leaf classes are heuristics from the leaf frame's text. `wait`: sleep, select, poll, recv, lock, queue or threading waits (a "
          "non-blocking zmq `recv` that returns at once also counts here). `native`: a leaf in torch, triton, flashinfer, sgl_kernel or a "
          "CUDA-sync call (`synchronize`, `item`, `tolist`, `cpu`): py-spy without native frames shows the Python caller of a C call, so this "
          "is where the host waits on or launches GPU work. `python`: everything else.", ""]
    for key, e in res["phases"].items():
        rung, ph = key.split("/")
        L += ["## rung %s, phase %s: %d rep(s), %.1f s of wall time" % (rung, ph, e["reps"], e["wall_s"]), ""]
        if e["gpu"]:
            L += ["GPU utilization (nvidia-smi, 200 ms): " + ", ".join("GPU%s mean %s p10 %s" % (g, v["util_mean"], v["util_p10"]) for g, v in e["gpu"].items()), ""]
        if e["cpu"]:
            L += ["| process | cpu user s/s | cpu sys s/s | vol ctx/s | invol ctx/s | threads |", "|---|---|---|---|---|---|"]
            for p, v in e["cpu"].items():
                L.append("| %s | %s | %s | %s | %s | %s |" % (p, v["cpu_user_per_wall_s"], v["cpu_sys_per_wall_s"], v["voluntary_ctx_switches_per_s"],
                                                           v["involuntary_ctx_switches_per_s"], v["threads_max"]))
            L.append("")
        for lab, passes in e["processes"].items():
            for pas, pr in passes.items():
                n = TOP if pas != "gil" else 20
                cs = pr["leaf_class_share"]
                L += ["### %s, %s pass: %d samples; leaf in wait %s, native %s, python %s" % (lab, pas, pr["samples"], pct(cs.get("wait")),
                                                                                       pct(cs.get("native")), pct(cs.get("python")))]
                for k, v in pr["by_thread_kind"].items():
                    c = v["leaf_class_share"]
                    L.append("- %s: %d samples; wait %s, native %s, python %s" % (k, v["samples"], pct(c.get("wait")), pct(c.get("native")), pct(c.get("python"))))
                L += ["", "top %d frames by inclusive samples (function and file, lines merged):" % n, ""]
                L += ["%6.1f%%  %s" % (100 * x["share"], x["frame"]) for x in pr["top_inclusive"][:n]]
                L += ["", "top %d leaf frames:" % n, ""]
                L += ["%6.1f%%  %s" % (100 * x["share"], x["frame"]) for x in pr["top_leaf"][:n]]
                L.append("")
    if not res["phases"]:
        L += ["No phase windows: the timeline holds no complete repetition."]
    return "\n".join(L) + "\n"


# ---- dry mode ---------------------------------------------------------------------------------------------------------

STAND_IN = ("import time,hashlib\nwhile True:\n    for _ in range(300): hashlib.sha256(b'x'*4096).digest()\n    time.sleep(0.02)\n")


def spawn_standins(titles=("sglang::scheduler_TP0_EP0", "sglang::scheduler_TP4_EP4", "sglang::detokenizer")):
    """Processes that carry SGLang's titles (argv[0] set with bash's exec -a) and do a little work: stand-ins for the dry mode and the tests."""
    return [subprocess.Popen(["bash", "-c", 'exec -a "$0" python3 -c "$1"', t, STAND_IN], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for t in titles]


def dry(out, sampler="auto", pyspy=None, rungs="2,4"):
    """The whole job against the fake server of the own-check tests: no GPU, no SGLang. Stand-in processes with SGLang's titles are
    started so the discovery by title is exercised. Returns the summary dict."""
    import owncheck
    sys.path.insert(0, os.path.join(HERE, "tests"))
    import fake_generate  # noqa: F401  (checks the file is there)
    os.makedirs(out, exist_ok=True)
    prof = os.path.join(out, "profile")
    os.makedirs(prof, exist_ok=True)
    pyspy = pyspy or shutil.which("py-spy")
    trace = os.path.join(out, "dry_trace.json")
    convs = [{"first": [1000 + i * 3 + k % 7 for k in range(300)], "pieces": [[50 + i + j] * 10 for j in range(4)]} for i in range(8)]
    json.dump({"metadata": {"trace_kind": "dry"}, "conversations": convs}, open(trace, "w"))
    standins = spawn_standins()
    with socket_free_port() as port:
        pass
    timeline = os.path.join(prof, "timeline.jsonl")
    open(timeline, "w").close()
    fake = os.path.join(HERE, "tests", "fake_generate.py")
    p = Profiler(prof, timeline, pyspy=pyspy, sampler=sampler, http_regex="fake_generate", stub_rate=20.0)
    th = threading.Thread(target=p.run, daemon=True)
    th.start()
    time.sleep(0.5)
    argv = ["--name", "dry", "--out", os.path.join(out, "owncheck"), "--trace", trace, "--no-prepare", "--no-gpu-wait", "--rungs", rungs, "--reps", "2",
            "--turns", "3", "--first-turn", "300", "--new-per-turn", "10", "--max-new-tokens", "20", "--poll", "0.1", "--port", str(port),
            "--server-cmd", "{python} %s --step-ms 20 --prefill-ms-per-ktok 2500 --incremental" % fake, "--timeline", timeline]
    a = owncheck.parse_args(argv)
    try:
        owncheck.run(a)
    finally:
        th.join(60)
        for s in standins:
            s.kill()
            s.wait()
    return summarize(prof)


class socket_free_port:
    def __enter__(self):
        import socket
        self.s = socket.socket()
        self.s.bind(("127.0.0.1", 0))
        return self.s.getsockname()[1]

    def __exit__(self, *a):
        self.s.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--timeline", required=True)
    r.add_argument("--pyspy")
    r.add_argument("--sampler", choices=("auto", "pyspy", "stub"), default="auto")
    r.add_argument("--rate", type=int, default=100)
    r.add_argument("--ranks", default="0,4", help="scheduler TP ranks to sample; the first one also gets the GIL pass")
    r.add_argument("--http-regex", default="launch_server")
    r.add_argument("--no-gil", action="store_true")
    r.add_argument("--blocking", action="store_true", help="py-spy's default: stop the target for each sample (more exact, slower)")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    d = sub.add_parser("dry")
    d.add_argument("--out", required=True)
    d.add_argument("--sampler", choices=("auto", "pyspy", "stub"), default="auto")
    d.add_argument("--pyspy")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        os.makedirs(a.out, exist_ok=True)
        p = Profiler(a.out, a.timeline, a.pyspy, a.sampler, a.rate, [int(x) for x in a.ranks.split(",") if x], a.http_regex, not a.no_gil, a.blocking)
        signal.signal(signal.SIGTERM, lambda *x: p.stop_ev.set())
        p.run()
        return 0
    if a.cmd == "summarize":
        summarize(a.out)
        return 0
    res = dry(a.out, a.sampler, a.pyspy)
    print(open(os.path.join(a.out, "profile", "summary.md")).read()[:3000])
    return 0 if res["phases"] else 1


if __name__ == "__main__":
    sys.exit(main())
