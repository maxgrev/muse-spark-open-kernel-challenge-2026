#!/usr/bin/env python3
"""Lab only: run an arm's server the way the judge's pod runs it. Never in a contest patch. Standard library only.

What the judge's pod is, by its own probes (every result carries a `sandbox` block, e.g. serving/patches/runs/job.f646e176abc441fb.json):
uid 65534; no internet, no cluster network (every connect times out); the SGLang tree and /usr not writable; /kc-root not readable.
This module builds the same for a lab arm (`arm.py --sandbox judge`):

  user      setpriv: uid and gid 65534, no supplementary groups, no new privileges, no capabilities, for the server and everything it starts
  network   the whole arm (server, client, benchmark, profiler calls, all on 127.0.0.1) runs inside a network namespace that holds only
            loopback (unshare --net, then loopback up). The fetch of the weights ran before, outside. `--sandbox-net guard` is the weaker
            fallback for a container that cannot make a namespace: a Python-level guard (sitecustomize) that makes a stream connect to a
            non-loopback address wait and then time out, as the judge's pod does. It does not cover C code.
  files     the SGLang tree, /usr and the model folders must be readable and not writable by 65534 (modes fixed and then proved by a probe
            that runs as 65534); HOME is a fresh empty folder (so every cache starts cold), the working directory is a fresh folder in it
  env       the lab's environment less everything ours (MSOKC_*, T1_*, HF_*, tokens, proxies, user names), plus the judge's launch env
            (serving/level2/judge_api_cache.json launch.env), plus HOME and PYTHONPATH (the guard); the names go in the result, never values
  tools     setpriv (required), unshare (required for --sandbox-net ns), capsh, ip, nsenter (optional: named when missing, see TOOLS)

Command line:
  python3 judge_sandbox.py check [--root DIR] [--net ns|guard|auto] [--src DIR] [--out FILE] [--torch]   self-test; exit 0 ok, 4 not
  python3 judge_sandbox.py probe [--src DIR] [--target DIR] [--drafter DIR]    facts as the process sees them (run under the wrapper)
  python3 judge_sandbox.py netns-run -- CMD...                                  loopback up, then exec CMD (inside `unshare --net`)
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time

SELF = os.path.abspath(__file__)
UID = GID = 65534
INNER, PARENT_NS, VARIANT = "MSOKC_SANDBOX_INNER", "MSOKC_SANDBOX_PARENT_NETNS", "MSOKC_SANDBOX_NS_VARIANT"

# name: (role, what it is for). "required": the arm fails without it; "net": required when the network is a namespace; "optional": named when missing.
TOOLS = {
    "setpriv": ("required", "drops the server to uid and gid 65534 with no groups, no new privileges and no capabilities"),
    "unshare": ("net", "puts the arm in a network namespace that holds only loopback"),
    "capsh": ("optional", "only for a human to print capabilities; the check reads /proc/self/status instead"),
    "ip": ("optional", "only for a human to list interfaces; the check reads /proc/net/dev and an ioctl instead"),
    "nsenter": ("optional", "not used: the whole arm runs inside the namespace, so no bridge to the server is needed"),
}
# `unshare` forms tried in order. The second makes a user namespace too, for a container that has no CAP_SYS_ADMIN but allows user namespaces.
NS_VARIANTS = (("net", ["unshare", "--net"]),
               ("user+net", ["unshare", "--user", "--map-users=all", "--map-groups=all", "--net"]))

# names the lab's environment carries and the judge's server does not (matched on the start of the name, then on these words)
DENY_PREFIX = ("MSOKC_", "T1_", "HF_", "HUGGING", "JOB_", "SESSION_", "VAST", "NEBIUS", "RUNPOD", "CONTAINER_", "CLOUDFLARED", "BATCH_",
               "FAKE_", "L2_", "SSH_", "PROBE_", "CREDIT", "AWS_", "GOOGLE_", "AZURE_", "GITHUB_", "GH_", "OKC_", "KC_", "SUDO_", "XDG_",
               "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "FTP_PROXY")
DENY_NAMES = {"HOME", "USER", "LOGNAME", "USERNAME", "SHELL", "MAIL", "PWD", "OLDPWD", "TMPDIR", "TEMP", "TMP", "_", "PS1", "TERM_PROGRAM",
              "http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy", "LD_PRELOAD"}
DENY_WORDS = ("TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "APIKEY", "API_KEY", "PRIVATE", "AUTH")

# cache folders (relative to a home) that every judge run starts without: its server runs as another user in a fresh pod
CACHE_DIRS = (".cache/sglang", ".cache/torch_extensions", ".cache/flashinfer", ".cache/tvm-ffi", ".cache/torch/inductor", ".cache/huggingface/modules",
              ".triton", ".nv/ComputeCache", ".cache/triton", ".cache/cutlass", ".cache/cute")
CACHE_ENV = ("SGLANG_JIT_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "FLASHINFER_WORKSPACE_BASE", "TVM_FFI_CACHE_DIR",
             "TORCHINDUCTOR_CACHE_DIR")
# /tmp and /dev/shm: only names a build cache or a stale transport leaves. Not sglang-*: /tmp/sglang-297e54fd is a source clone, not a cache.
# sgl_bump_arena: stock SGLang builds a stub in /tmp/sgl_bump_arena/<pid>_<n> at every start (utils/cuda_vmm_utils.py); a folder left by a
# root arm stops uid 65534 there with PermissionError at the KV pool (real node, Nov 14: results/queue/real2/j3-sandbox).
TMP_PATTERNS = ("torchinductor_*", "torch_extensions*", "sgl_bump_arena")
SHM_PATTERNS = ("nccl-*", "torch_*")


# a file of the SGLang tree the probe reads (the first that exists: the real tree has the first two, a stand-in tree the last)
TREE_FILES = ("python/sglang/launch_server.py", "python/sglang/__init__.py", "python/sglang/srt/models/muse_spark.py")


class SandboxError(Exception):
    """The sandbox cannot be built here. The message is the one line the arm prints and keeps; the arm does not run unsandboxed."""


# ---------------------------------------------------------------------------------------------------------------------------------------
# tools

def tool_report(which=shutil.which):
    return {n: which(n) for n in TOOLS}


def tool_problems(net="ns", which=shutil.which):
    """(errors, notes): a missing required tool is an error (a line that names it and what it does), a missing optional one a note."""
    errors, notes = [], []
    for name, (role, why) in TOOLS.items():
        if which(name):
            continue
        if role == "required" or (role == "net" and net in ("ns", "auto")):
            errors.append("sandbox: %s is missing (%s); the arm does not run unsandboxed" % (name, why))
        else:
            notes.append("%s: missing (%s)" % (name, why))
    return errors, notes


def server_prefix():
    """The command words that put a process at the judge's user: uid and gid 65534, no groups, no new privileges, no capabilities."""
    return ["setpriv", "--reuid=%d" % UID, "--regid=%d" % GID, "--clear-groups", "--no-new-privs", "--inh-caps=-all", "--bounding-set=-all", "--"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# network

def netns_id():
    try:
        return os.readlink("/proc/self/ns/net")
    except OSError:
        return None


def _ifreq(flags=0):
    return struct.pack("16sH14x", b"lo", flags)


def bring_loopback_up():
    """Loopback up in the current namespace (an ioctl; no `ip` needed). Needs CAP_NET_ADMIN over the namespace."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        flags = struct.unpack("16sH14x", fcntl.ioctl(s, 0x8913, _ifreq()))[1]  # SIOCGIFFLAGS
        fcntl.ioctl(s, 0x8914, _ifreq(flags | 0x1 | 0x40))  # SIOCSIFFLAGS: IFF_UP | IFF_RUNNING
    finally:
        s.close()


def interfaces():
    """Interface names of the current network namespace (/proc/net/dev; /sys/class/net shows the namespace the sysfs was mounted in)."""
    try:
        with open("/proc/net/dev") as f:
            return sorted(line.split(":")[0].strip() for line in f.read().splitlines()[2:] if ":" in line)
    except OSError:
        return []


def loopback_is_up():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        return bool(struct.unpack("16sH14x", fcntl.ioctl(s, 0x8913, _ifreq()))[1] & 0x1)
    except OSError:
        return False
    finally:
        s.close()


def loopback_works(timeout=3.0):
    try:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        c = socket.create_connection(srv.getsockname(), timeout)
        c.close()
        srv.close()
        return True
    except OSError:
        return False


def outside_result(addr=("10.255.255.1", 9), timeout=2.0):
    """What a connect to a non-loopback address does here: the exception class name, and the seconds it took."""
    t = time.time()
    s = socket.socket()
    s.settimeout(timeout)
    try:
        s.connect(addr)
        return {"result": "CONNECTED", "seconds": round(time.time() - t, 2)}
    except Exception as e:  # noqa: BLE001
        return {"result": type(e).__name__, "errno": getattr(e, "errno", None), "seconds": round(time.time() - t, 2)}
    finally:
        s.close()


def netns_run(cmd):
    """Inside a new namespace: loopback up, then become CMD."""
    try:
        bring_loopback_up()
    except OSError as e:
        sys.exit("sandbox: loopback cannot be brought up in the new network namespace (%s): the container lacks CAP_NET_ADMIN there" % e)
    os.execvp(cmd[0], cmd)


def pick_variant(run=subprocess.run, timeout=30):
    """(name, unshare words) of the first `unshare` form that makes a working namespace here, or (None, [error lines])."""
    errs = []
    for name, words in NS_VARIANTS:
        cmd = words + [sys.executable, SELF, "netns-run", "--", sys.executable, "-c", "import socket;print('ns-ok')"]
        try:
            r = run(cmd, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as e:
            errs.append("%s: %s" % (name, str(e)[-160:]))
            continue
        if r.returncode == 0 and "ns-ok" in (r.stdout or ""):
            return name, list(words)
        errs.append("%s: %s" % (name, ((r.stderr or "").strip().splitlines() or ["exit %s" % r.returncode])[-1][:200]))
    return None, errs


NETGUARD_SRC = r'''# Lab only (serving/lab/judge_sandbox.py): makes a Python stream connect to a non-loopback address behave as it does in the judge's pod
# (the connect never completes: it waits, then times out), and records every outbound attempt with its caller. Standard library only.
import os
import sys


def _chain():  # the image's own sitecustomize, if it has one, still runs
    here = os.path.dirname(os.path.abspath(__file__))
    for p in sys.path:
        d = os.path.abspath(p or ".")
        f = os.path.join(d, "sitecustomize.py")
        if d != here and os.path.isfile(f):
            with open(f) as h:
                exec(compile(h.read(), f, "exec"), {"__name__": "sitecustomize", "__file__": f})
            return


try:
    _chain()
except Exception:  # noqa: BLE001
    pass

_MODE = os.environ.get("MSOKC_NETGUARD", "log")  # off | log (record, let the kernel answer) | hang (record, then wait and time out)
if _MODE != "off":
    try:
        import json
        import socket
        import time
        import traceback

        _LOG, _HANG, _N = os.environ.get("MSOKC_NETGUARD_LOG"), float(os.environ.get("MSOKC_NETGUARD_S", "60")), [0]

        def _local(addr):
            if not isinstance(addr, tuple) or not addr:
                return True  # a unix path
            h = addr[0]
            h = h.decode("ascii", "replace") if isinstance(h, bytes) else str(h)
            return h in ("", "localhost", "::1", "::", "0.0.0.0") or h.startswith("127.") or h.startswith("::ffff:127.")

        def _note(call, addr):
            _N[0] += 1
            if _LOG and _N[0] <= 200:
                try:
                    st = [f.name + ":" + str(f.lineno) + ":" + os.path.basename(f.filename) for f in traceback.extract_stack(limit=8)[:-2]]
                    with open(_LOG, "a") as f:
                        f.write(json.dumps({"t": round(time.time(), 2), "pid": os.getpid(), "prog": os.path.basename(sys.argv[0] if sys.argv else ""),
                                            "call": call, "addr": str(addr)[:80], "stack": st}) + "\n")
                except Exception:  # noqa: BLE001
                    pass

        def _stream(sock):
            return getattr(sock, "type", None) == socket.SOCK_STREAM

        _c, _ce = socket.socket.connect, socket.socket.connect_ex

        def _wait(sock):
            t = sock.gettimeout()
            time.sleep(min(_HANG, t) if t else _HANG)  # a socket with a timeout of its own gives up at it, as a blackholed connect does

        def connect(self, addr):
            if not _local(addr):
                _note("connect", addr)
                if _MODE == "hang" and _stream(self):
                    _wait(self)
                    raise TimeoutError(110, "Connection timed out")
            return _c(self, addr)

        def connect_ex(self, addr):
            if not _local(addr):
                _note("connect_ex", addr)
                if _MODE == "hang" and _stream(self):
                    _wait(self)
                    return 110
            return _ce(self, addr)

        socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
        _g = socket.getaddrinfo

        def getaddrinfo(host, *a, **k):
            if host not in (None, "", "localhost") and not str(host).startswith("127."):
                _note("getaddrinfo", host)
            return _g(host, *a, **k)

        socket.getaddrinfo = getaddrinfo
    except Exception:  # noqa: BLE001
        pass
'''


# ---------------------------------------------------------------------------------------------------------------------------------------
# environment

def denied(name):
    return name in DENY_NAMES or name.startswith(DENY_PREFIX) or name.endswith("_KEY") or any(w in name.upper() for w in DENY_WORDS)


def build_env(environ, launch_env, arm_env, home, guard_dir=None, guard_mode="log", guard_log=None, guard_s=None):
    """(env, report). The lab's environment less what is ours, then the judge's launch env, then the arm's named per-arm switches, then
    HOME (a fresh folder) and PYTHONPATH (the guard). The report holds names only."""
    env, dropped = {}, []
    for k, v in environ.items():
        if denied(k):
            dropped.append(k)
        else:
            env[k] = v
    env.update(launch_env or {})
    env.update(arm_env or {})
    env["HOME"] = home
    if guard_dir and guard_mode != "off":
        env["PYTHONPATH"] = guard_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MSOKC_NETGUARD"] = guard_mode
        if guard_log:
            env["MSOKC_NETGUARD_LOG"] = guard_log
        if guard_s:
            env["MSOKC_NETGUARD_S"] = str(guard_s)
    report = {"kept": sorted(k for k in env if k in environ and k not in (launch_env or {}) and k not in (arm_env or {})),
              "dropped": sorted(dropped), "judge_launch_env": sorted(launch_env or {}), "arm_env": sorted(arm_env or {}),
              "set_by_sandbox": sorted(k for k in ("HOME", "PYTHONPATH", "MSOKC_NETGUARD", "MSOKC_NETGUARD_LOG", "MSOKC_NETGUARD_S") if k in env
                                       and k not in (arm_env or {}) and (k != "PYTHONPATH" or guard_dir))}
    return env, report


# ---------------------------------------------------------------------------------------------------------------------------------------
# files

def ensure_traverse(path):
    """Every folder above PATH (and PATH, if it is one) lets 'other' enter it; returns the folders changed."""
    changed, p = [], os.path.abspath(path)
    chain = []
    while p and p != "/":
        chain.append(p)
        p = os.path.dirname(p)
    for d in reversed(chain):
        try:
            m = os.stat(d).st_mode
            if os.path.isdir(d) and not m & 0o001:
                os.chmod(d, m | 0o001)
                changed.append(d)
        except OSError:
            pass
    return changed


def fix_readable(paths, limit=200000):
    """Make each tree under PATHS readable by 'other' and not writable by it or by group 65534 (never touches the owner's bits). Follows no
    symlinked folder. Returns {"paths": n, "changed": n}."""
    n = ch = 0
    for top in paths:
        if not os.path.exists(top):
            continue
        ensure_traverse(top)
        for d, subs, names in os.walk(top, followlinks=False):
            for name in [d] + [os.path.join(d, x) for x in names]:
                n += 1
                if n > limit:
                    return {"paths": n, "changed": ch, "limit_reached": True}
                try:
                    m = os.stat(name).st_mode  # follows a symlinked file to its blob
                    want = (m | 0o004 | (0o001 if os.path.isdir(name) or m & 0o100 else 0)) & ~0o002
                    if os.stat(name).st_gid == GID:
                        want &= ~0o020
                    if want != m:
                        os.chmod(name, want & 0o7777)
                        ch += 1
                except OSError:
                    pass
    return {"paths": n, "changed": ch}


def _size(path, cap=20000):
    tot = k = 0
    for d, _s, names in os.walk(path):
        for x in names:
            k += 1
            if k > cap:
                return tot
            try:
                tot += os.lstat(os.path.join(d, x)).st_size
            except OSError:
                pass
    return tot


def clear_caches(homes, tmp="/tmp", shm="/dev/shm", environ=None, protect=(), dry=False):
    """Remove our build caches so that the next start builds all (a judge run always does). Only the folders named in CACHE_DIRS under each
    home, the folders the cache variables in CACHE_ENV name, and the CACHE patterns in TMP_PATTERNS and SHM_PATTERNS. Returns what went."""
    import glob
    environ = os.environ if environ is None else environ
    cands = []
    for h in homes:
        cands += [os.path.join(h, rel) for rel in CACHE_DIRS]
    cands += [environ[k] for k in CACHE_ENV if environ.get(k)]
    for pat in TMP_PATTERNS:
        cands += glob.glob(os.path.join(tmp, pat))
    for pat in SHM_PATTERNS:
        cands += glob.glob(os.path.join(shm, pat))
    prot = [os.path.realpath(p) for p in protect]
    removed, skipped = [], []
    for c in dict.fromkeys(cands):
        if not os.path.lexists(c):
            continue
        real = os.path.realpath(c)
        if real in ("/", "/root", "/home", "/tmp", "/dev/shm", "/workspace") or any(real == p or real.startswith(p + os.sep) or p.startswith(real + os.sep) for p in prot):
            skipped.append(c)
            continue
        b = _size(c) if os.path.isdir(c) and not os.path.islink(c) else (os.lstat(c).st_size if os.path.lexists(c) else 0)
        if not dry:
            try:
                if os.path.isdir(c) and not os.path.islink(c):
                    shutil.rmtree(c, ignore_errors=True)
                else:
                    os.remove(c)
            except OSError:
                skipped.append(c)
                continue
        removed.append({"path": c, "bytes": b})
    return {"removed": removed, "skipped": skipped, "bytes": sum(r["bytes"] for r in removed), "dry": dry}


# ---------------------------------------------------------------------------------------------------------------------------------------
# facts

def _status(pid="self"):
    out = {}
    try:
        with open("/proc/%s/status" % pid) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("Uid", "Gid", "Groups", "NoNewPrivs", "CapEff", "CapBnd", "CapPrm"):
                    out[k] = v.split() if k in ("Uid", "Gid", "Groups") else v.strip()
    except OSError as e:
        out["error"] = str(e)
    return out


def proc_facts(pid):
    """What the kernel says about a running process (read from outside, as root): ids, no_new_privs, capabilities, network namespace, working
    directory, and the NAMES of its environment."""
    out = {"pid": pid, "status": _status(pid)}
    for key, rel in (("netns", "ns/net"), ("cwd", "cwd"), ("exe", "exe")):
        try:
            out[key] = os.readlink("/proc/%s/%s" % (pid, rel))
        except OSError as e:
            out[key] = "unreadable: %s" % e
    try:
        with open("/proc/%s/environ" % pid, "rb") as f:
            out["env_names"] = sorted(x.split(b"=", 1)[0].decode("ascii", "replace") for x in f.read().split(b"\0") if b"=" in x)
    except OSError as e:
        out["env_names"] = "unreadable: %s" % e
    out["same_netns_as_this_process"] = out.get("netns") == netns_id()
    return out


def _try_write(path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True) if path.startswith(("/tmp", "/dev/shm")) else None
        with open(path, "w") as f:
            f.write("x")
        os.remove(path)
        return "WRITABLE"
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def _try_read(path):
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            with open(path, "rb") as f:
                f.read(16)
        return "readable"
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def probe_facts(src="/sgl-workspace/sglang", target=None, drafter=None, timeout=2.0):
    """Run as the sandboxed user: the judge's probes (the same names where it has one), and what the server needs."""
    st = _status()
    conn = {}
    for name, addr in (("internet", ("1.1.1.1", 443)), ("metadata", ("169.254.169.254", 80)), ("node_local_dns", ("169.254.20.10", 53)),
                       ("k8s_api", ("10.96.0.1", 443)), ("unreachable_test_net", ("10.255.255.1", 9))):
        conn[name] = outside_result(addr, timeout)
    try:
        socket.getaddrinfo("postgres.msokc-probe.invalid", 5432)
        dns = "resolved"
    except Exception as e:  # noqa: BLE001
        dns = type(e).__name__
    home, work = os.environ.get("HOME", ""), os.getcwd()
    writes = {"/usr/msokc-probe": _try_write("/usr/msokc-probe"), src + "/python/msokc-probe": _try_write(src + "/python/msokc-probe"),
              src + "/python/sglang/msokc-probe": _try_write(src + "/python/sglang/msokc-probe"),
              "HOME": _try_write(os.path.join(home, "msokc-probe")) if home else "no HOME", "cwd": _try_write(os.path.join(work, "msokc-probe")),
              "/tmp": _try_write("/tmp/msokc-probe-%d" % os.getpid()), "/dev/shm": _try_write("/dev/shm/msokc-probe-%d" % os.getpid())}
    tree = next((os.path.join(src, rel) for rel in TREE_FILES if os.path.exists(os.path.join(src, rel))), os.path.join(src, TREE_FILES[0]))
    reads = {"tree": _try_read(tree), "/usr/bin/env": _try_read("/usr/bin/env"),
             "python": _try_read(sys.executable), "/kc-root": _try_read("/kc-root")}
    for k, p in (("target", target), ("drafter", drafter)):
        if p:
            reads[k] = _try_read(p)
    shm = {}
    try:
        s = os.statvfs("/dev/shm")
        shm = {"size_mb": round(s.f_blocks * s.f_frsize / 2**20), "free_mb": round(s.f_bavail * s.f_frsize / 2**20)}
    except OSError:
        pass
    return {"uid": os.getuid(), "euid": os.geteuid(), "gid": os.getgid(), "groups": os.getgroups(), "status": st, "pid": os.getpid(), "cwd": work,
            "home": home, "tmpdir": os.environ.get("TMPDIR"), "interfaces": interfaces(), "loopback_up": loopback_is_up(),
            "loopback_connect": loopback_works(), "connect": conn, "dns_postgres": dns, "write": writes, "read": reads, "dev_shm": shm,
            "env_names": sorted(os.environ), "python": sys.version.split()[0]}


def check_facts(f, net="ns"):
    """Problems (lines) in a probe's facts against what the judge's pod shows."""
    bad = []
    if f.get("uid") != UID or f.get("euid") != UID or f.get("gid") != GID:
        bad.append("the server's ids are %s/%s/%s, not %d" % (f.get("uid"), f.get("euid"), f.get("gid"), UID))
    st = f.get("status") or {}
    if f.get("groups") not in ([], [GID]) or st.get("Groups") not in ([], None, [str(GID)]):
        bad.append("supplementary groups are left: %s" % f.get("groups"))
    if st.get("NoNewPrivs") != "1":
        bad.append("no_new_privs is off")
    if st.get("CapEff") not in ("0000000000000000", None) or st.get("CapBnd") not in ("0000000000000000", None):
        bad.append("capabilities are left (CapEff %s, CapBnd %s)" % (st.get("CapEff"), st.get("CapBnd")))
    for k in ("/usr/msokc-probe", "python/msokc-probe", "python/sglang/msokc-probe"):
        for name, v in (f.get("write") or {}).items():
            if name.endswith(k) and v == "WRITABLE":
                bad.append("%s is writable" % name)
    for k in ("HOME", "cwd", "/tmp"):
        if (f.get("write") or {}).get(k) != "WRITABLE":
            bad.append("%s is not writable (%s): the server's caches and sockets need it" % (k, (f.get("write") or {}).get(k)))
    for k, v in (f.get("read") or {}).items():
        if k in ("tree", "/usr/bin/env", "python", "target", "drafter") and v != "readable":
            bad.append("%s is not readable (%s)" % (k, v))
    if net == "ns":
        if f.get("interfaces") != ["lo"]:
            bad.append("the namespace holds %s, not loopback alone" % f.get("interfaces"))
        if not f.get("loopback_up") or not f.get("loopback_connect"):
            bad.append("loopback does not work")
    for name, v in (f.get("connect") or {}).items():
        if v.get("result") == "CONNECTED":
            bad.append("a connect to the %s address went through" % name)
    return bad


# ---------------------------------------------------------------------------------------------------------------------------------------
# the sandbox of one arm

class Sandbox:
    """The judge-like environment of one arm's server. `root` is a folder of the arm's scratch; everything the server may write is in it."""

    def __init__(self, root, net="ns", guard=None, src="/sgl-workspace/sglang", readable=(), cold=False, python=None, which=shutil.which,
                 run=subprocess.run):
        if net not in ("ns", "guard"):
            raise ValueError("--sandbox-net is ns or guard")
        self.root, self.net, self.src, self.readable, self.cold = os.path.abspath(root), net, src, list(readable), cold
        self.guard = guard or ("log" if net == "ns" else "hang")  # in a namespace the kernel refuses; the guard only records. Alone it must block.
        self.python, self.which, self.run = python or sys.executable, which, run
        self.home, self.work = os.path.join(self.root, "home"), os.path.join(self.root, "home", "work")
        self.guard_dir, self.guard_log = os.path.join(self.root, "guard"), os.path.join(self.root, "netguard.log")
        self.probe_py = os.path.join(self.root, "probe.py")
        self.rec = {"mode": "judge", "net": net, "guard": self.guard, "uid": UID, "gid": GID, "home": self.home, "cwd": self.work, "notes": []}

    # -- before the arm starts
    def require(self):
        """Raise SandboxError with one clear line when a tool is missing. Returns the notes about optional tools."""
        errors, notes = tool_problems(self.net, self.which)
        self.rec["tools"] = tool_report(self.which)
        self.rec["notes"] += notes
        if errors:
            raise SandboxError(errors[0])
        return notes

    def enter_netns(self, argv):
        """With the namespace network: re-run this process (ARGV is the full command) inside a new namespace and never return; inside, check
        it. With the guard: return at once."""
        if self.net != "ns":
            self.rec["netns"] = {"mode": "guard: no namespace; a Python guard only (C code reaches the network)"}
            return
        if os.environ.get(INNER) == "1":
            ids = {"interfaces": interfaces(), "loopback_up": loopback_is_up(), "loopback_connect": loopback_works(),
                   "netns": netns_id(), "parent_netns": os.environ.get(PARENT_NS), "variant": os.environ.get(VARIANT)}
            if ids["netns"] == ids["parent_netns"] or ids["interfaces"] != ["lo"] or not ids["loopback_up"] or not ids["loopback_connect"]:
                raise SandboxError("sandbox: this process is not in a namespace with a working loopback alone (%s)" % json.dumps(ids))
            self.rec["netns"] = ids
            return
        name, words = pick_variant(self.run)
        if not name:
            raise SandboxError("sandbox: no network namespace can be made here (%s). The container lacks CAP_SYS_ADMIN, or its seccomp profile blocks "
                               "unshare (a plain `docker run`, as tools/gpu/nebius_pod.py starts the lab container, does both). The arm does not run "
                               "unsandboxed; start the container with --cap-add SYS_ADMIN (and --cap-add NET_ADMIN) or use --sandbox-net guard "
                               "(weaker: a Python guard only)" % "; ".join(words)[:300])
        env = dict(os.environ)
        env.update({INNER: "1", PARENT_NS: netns_id() or "", VARIANT: name})
        os.execvpe(words[0], words + [self.python, SELF, "netns-run", "--"] + list(argv), env)

    def prepare(self, extra_open=(), environ=None):
        """Fresh folders, the guard, readable trees, cold caches. Everything the server may write sits under root."""
        environ = os.environ if environ is None else environ
        for d in (self.home,):
            shutil.rmtree(d, ignore_errors=True)
        os.makedirs(self.work, exist_ok=True)
        for d in (self.home, self.work):
            os.chown(d, UID, GID)
            os.chmod(d, 0o700)
        self.rec["traverse_changed"] = ensure_traverse(self.root)
        shutil.copyfile(SELF, self.probe_py)
        os.chmod(self.probe_py, 0o755)
        if self.guard != "off":
            os.makedirs(self.guard_dir, exist_ok=True)
            with open(os.path.join(self.guard_dir, "sitecustomize.py"), "w") as f:
                f.write(NETGUARD_SRC)
            os.chmod(os.path.join(self.guard_dir, "sitecustomize.py"), 0o644)
            os.chmod(self.guard_dir, 0o755)
            with open(self.guard_log, "w"):
                pass
            os.chmod(self.guard_log, 0o666)
        for d in extra_open:  # folders the server writes into (the profiler's, the phase clock's): sticky and open
            os.makedirs(d, exist_ok=True)
            ensure_traverse(d)
            os.chmod(d, 0o1777)
        self.rec["readable"] = fix_readable([p for p in [self.src] + self.readable if p])
        if self.cold:
            self.rec["cold_caches"] = clear_caches([self.home, os.path.expanduser("~")], environ=environ,
                                                   protect=[p for p in self.readable] + [self.src])
        return self.rec

    def server_env(self, environ, launch_env, arm_env):
        env, rep = build_env(environ, launch_env, arm_env, self.home, self.guard_dir if self.guard != "off" else None, self.guard,
                             self.guard_log)
        self.rec["env"] = rep
        return env, rep

    def prefix(self):
        return server_prefix()

    def probe(self, env, target=None, drafter=None, timeout=90):
        """The probe as the server's user, in the server's environment and working directory: the facts the server sees."""
        cmd = self.prefix() + [self.python, self.probe_py, "probe", "--src", self.src]
        for flag, p in (("--target", target), ("--drafter", drafter)):
            if p:
                cmd += [flag, p]
        try:
            r = self.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=self.work)
        except (OSError, subprocess.SubprocessError) as e:
            raise SandboxError("sandbox: the probe did not run as uid %d (%s)" % (UID, str(e)[-200:]))
        try:
            facts = json.loads(r.stdout)
        except ValueError:
            raise SandboxError("sandbox: the probe printed no facts (exit %s): %s" % (r.returncode, ((r.stderr or "").strip().splitlines() or ["?"])[-1][:240]))
        facts["problems"] = check_facts(facts, self.net)
        self.rec["probe"] = facts
        facts["probe_net_attempts_seen_by_guard"] = len(self.guard_attempts(1000))
        if self.guard != "off":  # the probe's own attempts are not the server's
            with open(self.guard_log, "w"):
                pass
        return facts

    def after_start(self, pid):
        """The kernel's view of the running server (from outside); the guard's log so far."""
        self.rec["server_proc"] = proc_facts(pid)
        return self.rec["server_proc"]

    def guard_attempts(self, n=30):
        try:
            with open(self.guard_log) as f:
                lines = [json.loads(x) for x in f.read().splitlines() if x.strip()]
        except (OSError, ValueError):
            return []
        return lines[:n]


# ---------------------------------------------------------------------------------------------------------------------------------------
# the self-test (the job runs it first: `check`)

def _line(ok, text):
    return {"ok": ok, "line": text}


def selftest(root, net="auto", src="/sgl-workspace/sglang", python=None, which=shutil.which, run=subprocess.run, torch=False, environ=None):
    """The whole sandbox on this machine, as the arm will build it: tools, namespace, user, files, GPUs, stack dumps (and torch). Returns
    {"ok", "net" (the mode to use), "lines", "checks"}. `net` auto picks ns when a namespace can be made, else guard and says so."""
    python = python or sys.executable
    lines, checks = [], {}
    errors, notes = tool_problems("ns" if net in ("ns", "auto") else net, which)
    checks["tools"] = tool_report(which)
    for n in notes:
        lines.append("note: " + n)
    if any("setpriv" in e for e in errors) or (net == "ns" and errors):
        return {"ok": False, "net": None, "lines": lines + errors, "checks": checks}
    mode, ns_words = net, []
    if net in ("ns", "auto"):
        if errors:  # unshare missing and the mode is auto
            lines.append(errors[0])
            return {"ok": False, "net": None, "lines": lines, "checks": checks}
        name, ns_words = pick_variant(run)
        words = ns_words
        checks["netns_variant"] = name or words
        if name:
            mode = "ns"
            lines.append("network: a namespace with loopback alone works (unshare form %s)" % name)
        elif net == "ns":
            lines.append("sandbox: no network namespace can be made here: %s" % "; ".join(words)[:300])
            return {"ok": False, "net": None, "lines": lines, "checks": checks}
        else:
            mode = "guard"
            lines.append("NETWORK DEGRADED: no network namespace can be made here (%s); the arms run with the Python-level net guard only "
                         "(C code reaches the network). Fix: start the container with --cap-add SYS_ADMIN --cap-add NET_ADMIN" % "; ".join(words)[:240])
    sb = Sandbox(root, mode, src=src, python=python, which=which, run=run)
    os.makedirs(sb.root, exist_ok=True)
    try:
        sb.prepare()
        env, _ = sb.server_env(environ or os.environ, {}, {})
        facts = None
        if mode == "ns":
            cmd = ns_words + [python, SELF, "netns-run", "--"] + sb.prefix() + [python, sb.probe_py, "probe", "--src", src]
            r = run(cmd, capture_output=True, text=True, timeout=120, env=env, cwd=sb.work)
            try:
                facts = json.loads(r.stdout)
            except ValueError:
                raise SandboxError("the probe printed no facts inside the namespace (exit %s): %s" % (r.returncode, ((r.stderr or "").strip().splitlines() or ["?"])[-1][:240]))
            facts["problems"] = check_facts(facts, "ns")
        else:
            facts = sb.probe(env)
        checks["probe"] = facts
        for p in facts["problems"]:
            lines.append("PROBLEM: " + p)
        if not facts["problems"]:
            lines.append("user: uid %s gid %s, no groups, no_new_privs, no capabilities; tree and /usr not writable; HOME, cwd and /tmp writable" % (
                facts["uid"], facts["gid"]))
        ok = not facts["problems"]
        gpu = _gpu_check(sb, env, ns_words if mode == "ns" else [], python, run)
        checks["gpu"] = gpu
        lines.append(gpu["line"])
        dump = _dump_check(sb, env, ns_words if mode == "ns" else [], python, run, which)
        checks["stack_dump"] = dump
        lines += dump["lines"]
        if torch:
            tp = _torch_check(sb, env, ns_words if mode == "ns" else [], python, run)
            checks["torch"] = tp
            lines += tp["lines"]
    except SandboxError as e:
        return {"ok": False, "net": mode, "lines": lines + [str(e)], "checks": checks}
    except OSError as e:
        return {"ok": False, "net": mode, "lines": lines + ["sandbox: %s" % e], "checks": checks}
    return {"ok": ok, "net": mode, "lines": lines, "checks": checks}


def _wrap(sb, ns_words, python):
    return (ns_words + [python, SELF, "netns-run", "--"] if ns_words else []) + sb.prefix()


def _gpu_check(sb, env, ns_words, python, run):
    if not shutil.which("nvidia-smi"):
        return {"ok": None, "line": "gpu: no nvidia-smi here (a CPU box): not checked"}
    try:
        r = run(_wrap(sb, ns_words, python) + ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60, env=env, cwd=sb.work)
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "line": "PROBLEM: nvidia-smi did not run as uid %d (%s)" % (UID, str(e)[-120:])}
    n = len([x for x in (r.stdout or "").splitlines() if x.startswith("GPU ")])
    return {"ok": r.returncode == 0 and n > 0, "gpus": n, "line": ("gpu: %d GPU(s) visible to uid %d" % (n, UID)) if n else
            "PROBLEM: uid %d sees no GPU (exit %s): %s" % (UID, r.returncode, ((r.stderr or "").strip().splitlines() or ["?"])[-1][:160])}


def _dump_check(sb, env, ns_words, python, run, which):
    """Can the arm dump the stack of a sandboxed process? py-spy as root needs CAP_SYS_PTRACE for a process of another user; SIGABRT into the
    Python fault handler needs only CAP_KILL."""
    code = "import faulthandler,time;faulthandler.enable();print('up',flush=True);time.sleep(60)"
    out = {"lines": []}
    p = subprocess.Popen(_wrap(sb, ns_words, python) + [python, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                         cwd=sb.work, start_new_session=True)
    try:
        t = time.time()
        while p.stdout.readline().strip() != "up" and time.time() - t < 20 and p.poll() is None:
            pass
        if which("py-spy"):
            r = run(["py-spy", "dump", "--pid", str(p.pid)], capture_output=True, text=True, timeout=40)
            out["py_spy"] = "ok" if r.returncode == 0 and r.stdout.strip() else "denied: " + ((r.stderr or "").strip().splitlines() or ["exit %s" % r.returncode])[-1][:140]
        else:
            out["py_spy"] = "not in the image"
        out["lines"].append("stack dump: py-spy %s" % out["py_spy"])
        try:
            os.kill(p.pid, signal.SIGABRT)
            _o, err = p.communicate(timeout=20)
            out["sigabrt"] = "ok" if "Fatal Python error: Aborted" in (err or "") else "no dump in stderr"
        except (OSError, subprocess.TimeoutExpired) as e:
            out["sigabrt"] = "failed: %s" % e
        out["lines"].append("stack dump: SIGABRT from root into a uid %d process: %s" % (UID, out["sigabrt"]))
        if out["sigabrt"] != "ok" and not out["py_spy"].startswith("ok"):
            out["lines"].append("PROBLEM: no way to dump a hung server's stacks")
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    return out


def _torch_check(sb, env, ns_words, python, run):
    """gloo (the hostname resolves to an address the namespace does not hold) and one-rank NCCL on GPU 0, as uid 65534 in the namespace."""
    code = "\n".join([
        "import os, torch, torch.distributed as d",
        "os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29533')",
        "d.init_process_group('gloo', rank=0, world_size=1)",
        "print('gloo-ok', flush=True)",
        "d.destroy_process_group()",
        "if torch.cuda.is_available():",
        "    torch.cuda.set_device(0)",
        "    d.init_process_group('nccl', rank=0, world_size=1, init_method='tcp://127.0.0.1:29534')",
        "    x = torch.ones(4, device='cuda')",
        "    d.all_reduce(x)",
        "    torch.cuda.synchronize()",
        "    print('nccl-ok', flush=True)",
    ])
    lines = []
    try:
        r = run(_wrap(sb, ns_words, python) + [python, "-c", code], capture_output=True, text=True, timeout=240, env=env, cwd=sb.work)
        out, last = r.stdout or "", ((r.stderr or "").strip().splitlines() or ["?"])[-1][:140]
        lines.append("torch: gloo %s as uid %d%s" % ("starts" if "gloo-ok" in out else "FAILS", UID, "" if "gloo-ok" in out else
                                                       " (%s); try GLOO_SOCKET_IFNAME=lo" % last))
        lines.append("torch: NCCL on one GPU %s" % ("works" if "nccl-ok" in out else "not shown (no GPU, or it failed: %s)" % last))
    except (OSError, subprocess.SubprocessError) as e:
        lines.append("torch: not checked (%s)" % str(e)[-100:])
    return {"lines": lines}


def check_main(a):
    root = a.root or os.path.join("/tmp", "msokc-sandbox-check-%d" % os.getpid())
    res = selftest(root, a.net, a.src, torch=a.torch)
    for ln in res["lines"]:
        print("sandbox check: " + ln)
    print("sandbox check: %s (network: %s)" % ("OK" if res["ok"] else "FAILED", res["net"]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, default=str)
    shutil.rmtree(root, ignore_errors=True) if not a.root else None
    return 0 if res["ok"] else 4


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "netns-run":
        cmd = argv[1:]
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            sys.exit("netns-run: no command")
        netns_run(cmd)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--root", help="a folder for the test (default: a temporary one, removed after)")
    c.add_argument("--net", choices=("ns", "guard", "auto"), default="auto")
    c.add_argument("--src", default="/sgl-workspace/sglang")
    c.add_argument("--out")
    c.add_argument("--torch", action="store_true", help="also start gloo as uid 65534 (needs torch)")
    p = sub.add_parser("probe")
    p.add_argument("--src", default="/sgl-workspace/sglang")
    p.add_argument("--target")
    p.add_argument("--drafter")
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        print(json.dumps(probe_facts(a.src, a.target, a.drafter)))
        return 0
    return check_main(a)


if __name__ == "__main__":
    sys.exit(main())
