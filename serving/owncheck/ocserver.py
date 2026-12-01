"""Own check: the SGLang tree, the server's start, its readiness, the cache flush and the hard kill. Lab only.

`launch(a, judge, out, scratch, log)` is the one place that starts a server. A test passes another function with the same
signature to owncheck.run(); a test of the real path passes --server-cmd, which starts a stand-in program through the same code.
"""
import fnmatch
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.abspath(os.path.join(HERE, ".."))
for p in (os.path.join(SERVING, "level2"), os.path.join(SERVING, "lab")):
    if p not in sys.path:
        sys.path.insert(0, p)

import occpu  # noqa: E402
import level2  # noqa: E402  (serving/level2/level2.py: the judge's launch line, apply_flags, load_flags)

READY_LIMIT = float(os.environ.get("OWNCHECK_READY_LIMIT", "900"))  # 900: the judge's start-up budget (check results, Nov 12). A cold first
# start on E2E reads 543 GB from a network disk and can pass it (node e9, Nov 16): the lab may raise it there.
HICACHE_JUDGE = 160
HICACHE_GB_PER_GPU = 218.18  # host pools a GPU at --hicache-size 160 (93.09 + 66.91 + 58.18 GB, the judge's log)
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}|rpa_[A-Za-z0-9_-]{20,}")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def say(msg):
    print("%s owncheck: %s" % (time.strftime("%H:%M:%S", time.gmtime()), SECRET.sub("[masked]", str(msg))), flush=True)


# ---- the tree --------------------------------------------------------------------------------------------------------

def git(args, cwd, check=True):
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), r.stderr.strip()[-500:]))
    return r.stdout.strip()


def reset_tree(src):
    git(["checkout", "-q", "--", "."], src)
    git(["clean", "-fdq", "python"], src)


def prepare_tree(src, patch=None):
    """The image's SGLang as the judge has it: reset to the image's commit, then the patch (none for stock). No lab hooks.
    The Rust binding must survive the reset (git ignores it): the record holds its path and hash before and after, and a change raises."""
    rust_before = find_rust_module(src)
    reset_tree(src)
    rec = {"src": src, "head": git(["rev-parse", "HEAD"], src, check=False), "patch": None}
    if patch:
        with open(patch, "rb") as f:
            data = f.read()
        rec.update(patch=os.path.basename(patch), patch_sha256=hashlib.sha256(data).hexdigest(), patch_bytes=len(data))
        git(["apply", "--check", os.path.abspath(patch)], src)
        git(["apply", os.path.abspath(patch)], src)
        rec["files"] = git(["diff", "--name-only"], src, check=False).splitlines()
    rec["diffstat"] = git(["diff", "--stat"], src, check=False).splitlines()[-1:]
    rust_after = find_rust_module(src)
    rec["rust_module"] = rust_after
    rec["rust_module_before"] = rust_before
    if rust_before and rust_before != rust_after:
        raise RuntimeError("the reset or the patch changed the native Rust tree module: before %s, after %s" % (rust_before, rust_after))
    if rust_after and (rust_after["sha256"] != RUST_MODULE_SHA256):
        rec["rust_module_note"] = "the binding's hash is not the one recorded on Nov 14 (%s...); check the image" % RUST_MODULE_SHA256[:12]
    return rec


# ---- the native Rust radix tree ----------------------------------------------------------------------------------------
# The image's SGLang tree holds a prebuilt Rust binding (mem_cache*.so under rust_tree_core/). Git ignores it, so `git checkout -- .` and
# `git clean -fd` (no -x) leave it alone, and the reset below keeps it. A tree rebuilt from clean Python sources lacks it; the server then
# logs "Using the Python TreeCore" and runs a slower tree (research/2026-11-14/rust-tree-parity.md). We check twice: the file before and
# after the reset, and the server's own start-up log on every rank.
RUST_MODULE_SHA256 = "2c1e54965c8139358df1ef2a7751620c339ad1ff4988cee54cc35467a8b90f6c"  # the image's binding, 3,399,272 bytes (parity note)
RUST_MODULE_BYTES = 3399272
TREE_CORE_LINE = re.compile(r"\bTP(\d+)\b[^\]]*\].*Tree Core: (\w+)")
PYTHON_TREE_LINE = re.compile(r"Using the Python TreeCore")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_rust_module(src):
    """{path, bytes, sha256} of the Rust binding in the tree, or None. The binding is python/sglang/srt/mem_cache/rust_tree_core/mem_cache*.so."""
    base = os.path.join(src, "python", "sglang")
    for root, _, files in os.walk(base):
        if "rust" not in os.path.relpath(root, base).lower():
            continue
        for n in sorted(files):
            if fnmatch.fnmatch(n, "mem_cache*.so"):
                p = os.path.join(root, n)
                return {"path": os.path.relpath(p, src), "bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    return None


def tree_core_report(log_text, ranks=8):
    """Which tree core each rank's start-up log names. Returns {"ranks": {rank: core}, "python_fallback_lines": n, "ok": bool, "problem": text}.
    ok means `ranks` different ranks all name RustUnifiedTreeCore."""
    cores, fallback = {}, 0
    for line in log_text.splitlines():
        if PYTHON_TREE_LINE.search(line):
            fallback += 1
        m = TREE_CORE_LINE.search(line)
        if m:
            cores[int(m.group(1))] = m.group(2)
    rust = sorted(r for r, c in cores.items() if c == "RustUnifiedTreeCore")
    other = {r: c for r, c in cores.items() if c != "RustUnifiedTreeCore"}
    problem = None
    if other or fallback:
        problem = "ranks %s run %s; %d 'Using the Python TreeCore' lines" % (sorted(other), sorted(set(other.values())), fallback)
    elif len(rust) < ranks:
        problem = "only %d of %d ranks name RustUnifiedTreeCore in the start-up log (%s)" % (len(rust), ranks, "no 'Tree Core:' line at all"
                                                                                        if not cores else "ranks %s" % rust)
    return {"ranks": {str(r): c for r, c in sorted(cores.items())}, "rust_ranks": len(rust), "python_fallback_lines": fallback,
            "ok": problem is None, "problem": problem}


def parse_server_env(items, judge=None):
    """['NAME=VALUE', ...] to a dict for the server's environment. Lab switches only: a secret-looking name or one of the judge's own
    launch variables is refused."""
    out = {}
    own = set(((judge or {}).get("launch") or {}).get("env", {}))
    for it in items or []:
        name, sep, value = it.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("--server-env wants NAME=VALUE, got %r" % name)
        if any(w in name.upper() for w in ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "APIKEY", "API_KEY", "PRIVATE", "AUTH")) or name.endswith("_KEY"):
            raise ValueError("--server-env refuses %s: a name that looks like a secret" % name)
        if name in own:
            raise ValueError("--server-env refuses %s: the judge's launch line sets it" % name)
        out[name] = value
    return out


# ---- the launch line ---------------------------------------------------------------------------------------------------

def mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return None


def auto_hicache(avail_gb, keep_gb=0.0, want=HICACHE_JUDGE):
    """(size, note): the judge's 160 when the RAM holds its host pools (218.2 GB a GPU at 160, 8 GPUs, about 120 GB for the processes
    [est]), else the largest multiple of 8 that fits. Same rule as serving/lab/real_job.py real_hicache."""
    if avail_gb is None:
        return want, "RAM unknown: the judge's size"
    per = HICACHE_GB_PER_GPU / HICACHE_JUDGE
    fit = (avail_gb - 120.0 - keep_gb) / (8 * per)
    if fit >= want:
        return want, "the judge's size fits: %.0f GB free" % avail_gb
    size = max(16, int(fit // 8 * 8))
    return size, "NOT the judge's size: %.0f GB free holds --hicache-size %d, not %d" % (avail_gb, size, want)


def launch_args(a, judge):
    """The judge's launch args, our model folders, the hicache size, then the flags file(s) as a submission sends them."""
    over = {}
    if a.target:
        over["--model-path"] = a.target
    if a.drafter:
        over["--speculative-draft-model-path"] = a.drafter
    hic, note = a.hicache, None
    if str(a.hicache) == "auto":
        hic, note = auto_hicache(mem_available_gb(), a.keep_ram_gb)
    over["--hicache-size"] = str(hic)
    args = level2.apply_flags(list(judge["launch"]["args"]), over, None)
    flags = level2.load_flags(a.flags) if a.flags else {}
    if flags:
        args = level2.apply_flags(args, flags, judge)  # a denied flag raises here, as the API's 422 would
    return args, flags, {"hicache_size": int(hic), "hicache_note": note, "hicache_is_judges": int(hic) == HICACHE_JUDGE}


# ---- http -------------------------------------------------------------------------------------------------------------

def http(url, timeout=30, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    with OPENER.open(req, timeout=timeout) as r:
        return r.status, r.read()


def flush_cache(base, tries=60, wait=0.5):
    """POST /flush_cache until the server says 200 (it refuses while a request is pending). Returns (ok, seconds, tries)."""
    t0 = time.time()
    for k in range(tries):
        try:
            status, _ = http(base + "/flush_cache", 120, data=b"{}")
            if status == 200:
                return True, round(time.time() - t0, 2), k + 1
        except urllib.error.HTTPError:
            pass
        except Exception:  # noqa: BLE001
            pass
        time.sleep(wait)
    return False, round(time.time() - t0, 2), tries


# ---- the server -----------------------------------------------------------------------------------------------------

class Server:
    def __init__(self, proc, base, port, log_path, rec, sandbox=None):
        self.proc, self.base, self.port, self.log_path, self.rec, self.sandbox = proc, base, port, log_path, rec, sandbox

    def alive(self):
        return self.proc is None or self.proc.poll() is None

    def kill(self):
        """The judge's stop: SIGKILL, no SIGINT, no grace. The server's process group, and any process of its session that left the group."""
        rec = {"mode": "SIGKILL to the group", "killed_at": round(time.time(), 3)}
        if self.proc is None:
            return rec
        sid = self.proc.pid
        extra = 0
        try:
            os.killpg(sid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError) as e:
            rec["killpg"] = type(e).__name__
        for pid in session_members(sid):
            try:
                os.kill(pid, signal.SIGKILL)
                extra += 1
            except OSError:
                pass
        rec["killed_outside_group"] = extra
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            rec["leader_still_alive_after_30s"] = True
        return rec


def session_members(sid):
    """Pids whose session id is `sid` (the server was started with start_new_session, so its session id is its pid)."""
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for n in names:
        if not n.isdigit() or int(n) == os.getpid():
            continue
        try:
            with open("/proc/%s/stat" % n) as f:
                s = f.read()
            fields = s[s.rindex(")") + 2:].split()
            if int(fields[3]) == sid:  # state ppid pgrp session ...
                out.append(int(n))
        except (OSError, ValueError, IndexError):
            continue
    return out


def gpu_used_mib(timeout=10):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode:
            return None
        return [int(x) for x in r.stdout.split()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def wait_gpus_free(limit=120.0, under_mib=1024, poll=1.0):
    """After the kill: seconds until every GPU holds under 1 GiB (None when nvidia-smi is missing; `limit` when it never did)."""
    t0 = time.time()
    mib = gpu_used_mib()
    if mib is None:
        return None
    while any(v >= under_mib for v in mib) and time.time() - t0 < limit:
        time.sleep(poll)
        mib = gpu_used_mib() or mib
    return round(time.time() - t0, 1)


def sandbox_module():
    import importlib
    return importlib.import_module("judge_sandbox")


def make_sandbox(a, scratch):
    """The judge's user, network and files for the server (serving/lab/judge_sandbox.py, as arm.py --sandbox judge). Raises SandboxError
    when the container cannot make a network namespace. Returns the Sandbox after it has re-run this program inside the namespace."""
    js = sandbox_module()
    sb = js.Sandbox(os.path.join(os.path.abspath(scratch), "sandbox"), a.sandbox_net, None, a.src,
                    readable=[p for p in (a.target, a.drafter) if p], cold=a.cold_caches)
    sb.require()
    return sb


def launch(a, judge, out, scratch, log=say, sandbox=None):
    """Start the server with the judge's launch line and env plus the flags; wait for it as the judge does. Returns a Server.
    Raises RuntimeError on a crash, on a start past the budget (the judge's `crashed`), or when the start-up log does not show the Rust
    tree core on every rank (`--require-rust-tree`). `--server-env NAME=VALUE` goes to the server's environment only."""
    args, flags, hic = launch_args(a, judge)
    server_env = parse_server_env(getattr(a, "server_env", None), judge)
    opens = list(getattr(a, "server_open", None) or [])
    if a.server_cmd:
        head = level2.fill(a.server_cmd)
    else:
        head = [sys.executable, "-c", level2.BOOT, os.path.join(a.src, "python"), "sglang.launch_server"]
    cpu = getattr(a, "cpu_plan", None)
    if cpu and cpu.get("numa_flag"):
        args = list(args) + list(cpu["numa_flag"])  # lab: the judge's rank-to-node layout; the launch line of a real submission has none
    cmd = head + args + ["--host", "127.0.0.1", "--port", str(a.port)]
    rec = {"flags": flags, **hic, "launch_args": args, "server_env": server_env}
    os.makedirs(scratch, exist_ok=True)
    if sandbox is not None:
        env, _ = sandbox.server_env(os.environ, judge["launch"].get("env", {}), server_env)
        sandbox.prepare(extra_open=opens)
        facts = sandbox.probe(env, a.target, a.drafter)
        if facts["problems"]:
            raise RuntimeError("sandbox: the server's user and files are not the judge's: %s" % "; ".join(facts["problems"]))
        cmd = sandbox.prefix() + cmd
        cwd = sandbox.work
    else:
        env = dict(os.environ)
        env.update(judge["launch"].get("env", {}))
        env.update(HF_HUB_OFFLINE="1", **level2.NO_PROXY)
        env.pop("HF_TOKEN", None)
        env.update(server_env)
        for d in opens:
            os.makedirs(d, exist_ok=True)
        cwd = scratch
    if cpu and cpu.get("numa_flag"):
        found = occpu.numactl_on(env.get("PATH") or os.defpath)
        rec["numactl"] = found
        if not found:
            raise RuntimeError("--numa-bind: numactl is not on the server's PATH, so SGLang would leave every rank unbound (numa_utils._probe_numactl_args)")
    rec["env_names_added"] = sorted(judge["launch"].get("env", {}))
    log_path = os.path.join(scratch, "server.log")
    t0 = time.time()
    with open(log_path, "wb") as lf:  # a fresh log: the tree-core check reads this start only
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd=cwd,
                                preexec_fn=occpu.preexec(cpu["server_cpus"]) if cpu and cpu.get("server_cpus") else None)
    if cpu:
        rec["cpu"] = occpu.record(cpu, proc.pid)
    if sandbox is not None:
        time.sleep(1.0)
        sandbox.after_start(proc.pid)
        rec["sandbox"] = sandbox.rec
    srv = Server(proc, "http://127.0.0.1:%d" % a.port, a.port, log_path, rec, sandbox)
    srv.t_launch = t0
    limit = min(a.ready_timeout, READY_LIMIT) if a.ready_timeout else READY_LIMIT
    try:
        rec.update(wait_ready(srv, t0, limit, log, a.poll))
        require = getattr(a, "require_rust_tree", "auto")
        if require == "auto":
            require = "no" if a.server_cmd else "yes"
        with open(log_path, "rb") as f:
            rep = tree_core_report(f.read().decode("utf-8", "replace"), a.gpus)
        rep["required"] = require == "yes"
        rec["tree_core"] = rep
        if require == "yes" and not rep["ok"]:
            raise RuntimeError("THE SERVER DOES NOT RUN THE RUST TREE CORE: %s. The numbers would not be the judge's: the image's native module "
                               "is missing or not loaded (research/2026-11-14/rust-tree-parity.md). Stopping." % rep["problem"])
        log("tree core: %d of %d ranks RustUnifiedTreeCore" % (rep["rust_ranks"], a.gpus) if rep["ok"] else "WARNING tree core: %s" % rep["problem"])
    except Exception:
        rec["log_tail"] = SECRET.sub("[masked]", level2.tail(log_path, 40))
        srv.kill()  # never leave a server running that the caller cannot reach
        raise
    return srv


def wait_ready(srv, t0, limit, log=say, poll=3.0):
    """The judge's order: /health until 200 (budget `limit`, 900 s), then GET /health_generate (one token, no graph), then
    GET /get_server_info. SGLang's own warm-up runs inside the server before /health answers."""
    ready = None
    while True:
        if srv.proc.poll() is not None:
            raise RuntimeError("server exited with code %s; log tail:\n%s" % (srv.proc.returncode, level2.tail(srv.log_path, 30)))
        if time.time() - t0 > limit:
            raise RuntimeError("server not ready within the %ds startup budget; log tail:\n%s" % (limit, level2.tail(srv.log_path, 30)))
        try:
            if http(srv.base + "/health", 5)[0] == 200:
                ready = time.time() - t0
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(poll)
    log("server answers /health after %.1f s" % ready)
    t1 = time.time()
    http(srv.base + "/health_generate", 600)
    gen = time.time() - t0
    info = {}
    try:
        info = json.loads(http(srv.base + "/get_server_info", 60)[1])
    except Exception as e:  # noqa: BLE001
        info = {"error": str(e)[:200]}
    return {"ready_s": round(ready, 1), "health_generate_s": round(gen, 1), "health_generate_call_s": round(time.time() - t1, 1),
            "within_limit": ready <= READY_LIMIT, "server_info": info}


def memory_split(info):
    st = (info.get("internal_states") or [{}])[0] if isinstance(info, dict) else {}
    mu = st.get("memory_usage") or {}
    return {"weight_gb": mu.get("weight"), "kvcache_gb": mu.get("kvcache"), "token_capacity": mu.get("token_capacity"),
            "token_capacity_swa": mu.get("token_capacity_swa"), "graph_gb": mu.get("graph")}
