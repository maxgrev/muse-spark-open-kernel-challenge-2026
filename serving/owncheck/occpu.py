"""Lab only. CPU sets for the own-check: pin the server's process tree to some CPUs and the load client and harness to the others, and
(optionally) bind ranks to NUMA nodes the way the judge's host does (ranks 0-3 on node 0, 4-7 on node 2).

  --cpu-limit N                  the first N CPUs this process may use go to the server
  --cpu-list A-B,C               an explicit server set
  --cpu-per-node N --cpu-nodes 0,2   the first N CPUs of each named NUMA node (read from /sys) go to the server
  --numa-bind 0,2                add `--numa-node 0 0 0 0 2 2 2 2` to the server's launch line (SGLang's List[int] flag: one node per GPU, in GPU order;
                                 an explicit list skips SGLang's auto-detection, so numactl must be on the server's PATH)
The client and the harness get every allowed CPU the server does not. The sets are recorded in result.json (owncheck.cpu).
"""
import os
import re
import shutil

NODE_ROOT = "/sys/devices/system/node"


def parse_cpu_list(text):
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11]. ValueError on empty, reversed or non-numeric input."""
    out = set()
    if text is None or not str(text).strip():
        raise ValueError("empty CPU list")
    for part in str(text).split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise ValueError("bad CPU list item %r in %r" % (part, text))
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        if hi < lo:
            raise ValueError("reversed range %r" % part)
        out.update(range(lo, hi + 1))
    return sorted(out)


def format_cpu_list(cpus):
    cpus = sorted(cpus)
    runs, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        runs.append(str(cpus[i]) if i == j else "%d-%d" % (cpus[i], cpus[j]))
        i = j + 1
    return ",".join(runs)


def numa_nodes(root=NODE_ROOT):
    """{node id: [cpus]} from <root>/node*/cpulist; {} when the folder is missing."""
    out = {}
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for n in names:
        m = re.fullmatch(r"node(\d+)", n)
        if not m:
            continue
        try:
            with open(os.path.join(root, n, "cpulist")) as f:
                out[int(m.group(1))] = parse_cpu_list(f.read().strip())
        except (OSError, ValueError):
            out[int(m.group(1))] = []
    return out


def requested(a):
    return any(getattr(a, k, None) is not None for k in ("cpu_limit", "cpu_list", "cpu_per_node", "numa_bind"))


def numa_flag(groups, gpus):
    """'0,2' and 8 GPUs -> ['--numa-node', '0','0','0','0','2','2','2','2'] (GPUs split evenly in order over the nodes named)."""
    nodes = [int(x) for x in str(groups).split(",") if x.strip() != ""]
    if not nodes or gpus % len(nodes):
        raise ValueError("--numa-bind %r: %d GPUs do not split over %d nodes" % (groups, gpus, len(nodes)))
    per = gpus // len(nodes)
    return ["--numa-node"] + [str(n) for n in nodes for _ in range(per)]


def plan(a, avail=None, nodes=None):
    """The CPU plan for the options in `a` (an argparse namespace), or None when none is set. Raises ValueError on a plan that cannot work."""
    if not requested(a):
        return None
    avail = sorted(avail if avail is not None else os.sched_getaffinity(0))
    nodes = numa_nodes() if nodes is None else nodes
    modes = [k for k in ("cpu_limit", "cpu_list", "cpu_per_node") if getattr(a, k, None) is not None]
    if len(modes) > 1:
        raise ValueError("give one of --cpu-limit, --cpu-list, --cpu-per-node (got %s)" % ", ".join(modes))
    flag = None
    if getattr(a, "numa_bind", None):
        flag = numa_flag(a.numa_bind, a.gpus)
    if not modes:  # --numa-bind alone: no CPU change
        return {"requested": {"numa_bind": a.numa_bind}, "server_cpus": None, "client_cpus": None, "numa_flag": flag, "avail": avail}
    if modes[0] == "cpu_limit":
        n = int(a.cpu_limit)
        if n < 1 or n >= len(avail):
            raise ValueError("--cpu-limit %d: need 1 to %d (the client needs at least one of the %d allowed CPUs)" % (n, len(avail) - 1, len(avail)))
        server = avail[:n]
    elif modes[0] == "cpu_list":
        server = parse_cpu_list(a.cpu_list)
        bad = [c for c in server if c not in avail]
        if bad:
            raise ValueError("--cpu-list: CPUs %s are not allowed to this process" % format_cpu_list(bad))
    else:
        n = int(a.cpu_per_node)
        names = [int(x) for x in str(getattr(a, "cpu_nodes", None) or "").split(",") if x.strip() != ""]
        if not names:
            raise ValueError("--cpu-per-node needs --cpu-nodes, for instance 0,2")
        server = []
        for nid in names:
            cpus = [c for c in nodes.get(nid, []) if c in avail]
            if len(cpus) < n:
                raise ValueError("NUMA node %d has %d allowed CPUs, %d wanted (nodes seen: %s)" % (nid, len(cpus), n, sorted(nodes)))
            server += cpus[:n]
        server = sorted(set(server))
    client = [c for c in avail if c not in server]
    if not client:
        raise ValueError("the server would take every allowed CPU; the load client needs some")
    if flag:
        for nid in [int(x) for x in str(a.numa_bind).split(",") if x.strip() != ""]:
            if not set(nodes.get(nid, [])) & set(server):
                raise ValueError("--numa-bind node %d has no CPU in the server set: its ranks would get no binding" % nid)
    return {"requested": {k: getattr(a, k, None) for k in ("cpu_limit", "cpu_list", "cpu_per_node", "cpu_nodes", "numa_bind") if getattr(a, k, None)},
            "server_cpus": server, "client_cpus": client, "numa_flag": flag, "avail": avail}


def numactl_on(path):
    """Where `numactl` is on PATH string `path` (None when absent): SGLang's NUMA wrapper needs it on the server's own PATH."""
    return shutil.which("numactl", path=path)


def pin_self(cpus):
    os.sched_setaffinity(0, set(cpus))


def preexec(cpus):
    """A preexec_fn for subprocess.Popen: the child (and its whole tree) starts on `cpus`."""
    cpus = set(cpus)

    def f():
        os.sched_setaffinity(0, cpus)
    return f


def allowed_of(pid):
    """Cpus_allowed_list of a process, from /proc (None when unreadable)."""
    try:
        with open("/proc/%s/status" % pid) as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def record(p, server_pid=None):
    """The part of the plan that goes into result.json."""
    if p is None:
        return None
    return {"requested": p["requested"], "avail": format_cpu_list(p["avail"]),
            "server_cpus": format_cpu_list(p["server_cpus"]) if p["server_cpus"] else None,
            "client_cpus": format_cpu_list(p["client_cpus"]) if p["client_cpus"] else None,
            "numa_flag": p["numa_flag"], "server_pid_cpus_allowed": allowed_of(server_pid) if server_pid else None,
            "harness_pid_cpus_allowed": allowed_of(os.getpid())}
