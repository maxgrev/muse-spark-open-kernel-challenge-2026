#!/usr/bin/env python3
"""Level 2: run stock SGLang or one patch the way the judge does, on one 8xH200 node.

  prepare  make a clean SGLang tree at the judge's commit and apply a patch
  serve    start SGLang from a tree with the judge's flags; stop on Ctrl-C
  bench    drive a running server with SGLang's agentic-trace benchmark
  run      prepare, serve, bench and stop in one go
  report   per-load numbers, agreement with stock, the first-token and
           220-token rules, a score estimate, and a record for expdb.py

Run it with the image's Python. The judge's flags, env and loads come from
the live contest API, or from judge_api_cache.json beside this file when the
site does not answer. Each run writes one folder:

  run.json          what ran: tree, patch hash, command, env names, node, times
  server.log        the server's output
  server_info.json  the server's /get_server_info answer
  gpu_samples.csv   clocks, power and heat every 5 s while the benchmark runs
  bench/cC_rR.*     SGLang's own result (.jsonl) and output (.log) per load and rep
  summary.json      numbers per load and rep
  runs_rR.json      rep R's requests in loadgen's format, for ../harness/agreement.py

The benchmark keeps no per-request latency, so time per output token here is
(last content chunk - first) / (tokens - 1); SGLang's own TPOT also counts the
wait for the closing chunk, under a millisecond more.
"""
import argparse
import datetime
import fnmatch
import hashlib
import json
import math
import os
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "harness"))

import agreement  # noqa: E402  (../harness/agreement.py)
import rule_gate  # noqa: E402  (../harness/rule_gate.py)

API_URL = "https://openkernelchallenge.dev/api/v1/serving"
USER_AGENT = "msokc-level2/1"
API_CACHE = os.path.join(HERE, "judge_api_cache.json")
API_KEYS = ("base", "launch", "launch_flags", "rungs", "check", "concurrency", "reps")
OUTPUT_LEN = 220
GPU_COUNT = 8
LOADS = ("c1", "c4", "c16", "c32")
TREE_META = ".level2.json"
DEFAULT_SERVER_CMD = None  # None: start sglang.launch_server through BOOT
# Put the tree first on sys.path, then run the module. PYTHONPATH alone can lose to an
# editable install whose .pth file moves its own path to the front; spawned workers
# copy the parent's sys.path, so they import the tree too.
BOOT = ("import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
DEFAULT_BENCH_CMD = "{python} -m sglang.benchmark.serving"
NO_PROXY = {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}


class Fail(Exception):
    pass


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_text(cmd, cwd=None, timeout=60):
    """Return a command's stdout, or None if it fails or is missing."""
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def tail(path, n=40):
    try:
        with open(path, "rb") as f:
            lines = f.read().decode("utf-8", "replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return "(no log)"


# ---- judge settings -------------------------------------------------------

def load_judge(offline=False, cache=API_CACHE, url=API_URL, timeout=15):
    """Return (settings, source). Live API first; on any failure, the cache."""
    why = "offline requested"
    if not offline:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            judge = {k: data[k] for k in API_KEYS if k in data}
            if "launch" not in judge or "rungs" not in judge or "base" not in judge:
                raise ValueError("answer lacks base, launch or rungs")
            try:
                old = read_json(cache)
            except (OSError, ValueError):
                old = {}
            if {k: v for k, v in old.items() if k != "_note"} != judge:
                note = "Copy of %s fetched %s; level2.py refreshes it when the site answers." % (
                    url, utc_now()[:10])
                try:
                    write_json(cache, dict(judge, _note=note))
                except OSError:
                    pass
            return judge, "live " + url
        except Exception as e:  # network, proxy, bad JSON
            why = "live fetch failed: %s" % e
    judge = read_json(cache)
    judge.pop("_note", None)
    return judge, "CACHE %s (%s)" % (cache, why)


def parse_rungs(spec, judge):
    """'judge'; 'check' (16 users) or 'check:N' for a check at N users, as the judge
    plans it; or 'C[:REPS[:PER_SLOT]],...' such as '16:1:2,32:1:1'."""
    if spec == "judge":
        src = judge["rungs"]
    elif spec == "check" or spec.startswith("check:"):
        users = spec.split(":", 1)[1] if ":" in spec else "16"
        by_users = judge["check"].get("rungs_by_users")
        if by_users is None:
            if users != "16":
                raise Fail("these judge settings plan checks at 16 users only")
            src = judge["check"]["rungs"]
        elif users not in by_users:
            raise Fail("a check runs at %s users, not %s" % (", ".join(sorted(by_users, key=int)), users))
        else:
            src = by_users[users]
    else:
        src = []
        for part in spec.split(","):
            bits = [int(x) for x in part.strip().split(":")]
            if not 1 <= len(bits) <= 3 or min(bits) < 1:
                raise Fail("bad rung %r; use users[:reps[:conversations per user]]" % part)
            bits += [1, 2][len(bits) - 1:]
            src.append({"concurrency": bits[0], "reps": bits[1], "conversations_per_slot": bits[2]})
    return [{"c": int(r["concurrency"]), "reps": int(r["reps"]),
             "per_slot": int(r["conversations_per_slot"])} for r in src]


# ---- node -----------------------------------------------------------------

GPU_FIELDS = ("index", "name", "pci.bus_id", "power.limit", "clocks.max.sm", "clocks.max.mem",
              "memory.total", "driver_version")


def node_info():
    info = {"hostname": socket.gethostname(), "time": utc_now()}
    out = run_text(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS),
                    "--format=csv,noheader,nounits"])
    info["gpus"] = None if out is None else [
        dict(zip(GPU_FIELDS, (x.strip() for x in line.split(","))))
        for line in out.strip().splitlines()]
    info["topology"] = run_text(["nvidia-smi", "topo", "-m"])
    info["cpus"] = os.cpu_count()
    try:  # the host cache sizes itself from free RAM, so RAM changes the results
        with open("/proc/meminfo") as f:
            mem = dict((x.split(":")[0], int(x.split()[1]) * 1024) for x in f if len(x.split()) >= 2
                       and x.split()[1].isdigit())
        info["ram_total_bytes"], info["ram_available_bytes"] = mem.get("MemTotal"), mem.get("MemAvailable")
    except OSError:
        pass
    return info


def node_label(info):
    gpus = info.get("gpus") or []
    name = gpus[0]["name"] if gpus else "no GPU"
    return "%s (%d x %s)" % (info.get("hostname"), len(gpus), name)


def gpu_processes():
    out = run_text(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader"])
    return [] if out is None else [x.strip() for x in out.strip().splitlines() if x.strip()]


def start_gpu_sampler(path):
    if shutil.which("nvidia-smi") is None:
        return None
    q = "timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used"
    f = open(path, "w")
    try:
        return subprocess.Popen(["nvidia-smi", "--query-gpu=" + q, "--format=csv", "-l", "5"],
                                stdout=f, stderr=subprocess.DEVNULL)
    finally:
        f.close()


def stop_quietly(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---- prepare --------------------------------------------------------------

def git(args, cwd):
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise Fail("git %s failed in %s: %s" % (" ".join(args), cwd, r.stderr.strip()))
    return r.stdout


def prepare_tree(src, tree, commit, patch=None, force=False, offline=False, skip_gate=False):
    """Check out `commit` from the clone at `src` into `tree`, apply `patch`."""
    src, tree = os.path.abspath(src), os.path.abspath(tree)
    if subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"], cwd=src,
                      capture_output=True).returncode:
        raise Fail("%s lacks commit %s; fetch it there first" % (src, commit))
    if os.path.exists(tree):
        if not force:
            raise Fail("%s exists; pass --force to rebuild it" % tree)
        subprocess.run(["git", "worktree", "remove", "--force", tree], cwd=src, capture_output=True)
        if os.path.exists(tree):
            shutil.rmtree(tree)
        subprocess.run(["git", "worktree", "prune"], cwd=src, capture_output=True)
    git(["worktree", "add", "--detach", tree, commit], src)
    meta = {"commit": commit, "made": utc_now(), "source_clone": src,
            "patch": None, "patch_sha256": None}
    if patch:
        patch = os.path.abspath(patch)
        with open(patch, "rb") as f:
            data = f.read()
        rules, rsrc = rule_gate.load_rules(offline=offline)
        fails = rule_gate.check_diff(data, rules)
        meta["rule_gate"] = {"source": rsrc, "problems": len(fails)}
        if fails and not skip_gate:
            lines = ["FAIL %s:%d: %s" % f for f in fails]
            raise Fail("patch fails the rule gate:\n" + "\n".join(lines))
        r = subprocess.run(["git", "apply", "--check", patch], cwd=tree, capture_output=True, text=True)
        if r.returncode:
            raise Fail("patch does not apply: " + r.stderr.strip())
        git(["apply", patch], tree)
        meta.update(patch=patch, patch_sha256=hashlib.sha256(data).hexdigest(),
                    patch_bytes=len(data),
                    diffstat=git(["diff", "--stat"], tree).strip().splitlines()[-1:])
    write_json(os.path.join(tree, TREE_META), meta)
    return meta


# ---- serve ----------------------------------------------------------------

def fill(cmd):
    return [x.replace("{python}", sys.executable) for x in shlex.split(cmd)]


def denied_flag(name, judge):
    """The denied class a flag falls in (the API's launch_flags.denied patterns), or None."""
    denied = (judge.get("launch_flags") or {}).get("denied") or {}
    for why, patterns in denied.items():
        for pat in patterns:
            if fnmatch.fnmatchcase(name, pat):
                return why
    return None


def apply_flags(args, flags, judge=None):
    """Return the judge's args with a submission's flags applied, as the API takes them:
    {"--name": "value"} sets or adds, {"--switch": ""} adds a switch, {"--name": None}
    drops one of the judge's flags. A denied flag raises Fail, as the API's 422 would."""
    out, i, seen = [], 0, set()
    for name in flags:
        if not name.startswith("--"):
            raise Fail("flag %r must start with --" % name)
        why = denied_flag(name, judge or {})
        if why:
            raise Fail("flag %s is denied: %s" % (name, why))
    while i < len(args):
        name = args[i]
        takes_value = i + 1 < len(args) and not args[i + 1].startswith("--")
        value = args[i + 1] if takes_value else None
        i += 2 if takes_value else 1
        if name in flags:
            seen.add(name)
            new = flags[name]
            if new is None:
                continue  # dropped
            out += [name] if new == "" else [name, str(new)]
        else:
            out += [name] if value is None else [name, value]
    for name, new in flags.items():
        if name not in seen and new is not None:
            out += [name] if new == "" else [name, str(new)]
    return out


def load_flags(paths):
    """JSON objects of launch flags, {"--name": "value" | "" | null}, merged in order (a later
    file wins), as one submission's flags. Takes one path, a list of paths, or None."""
    if not paths:
        return {}
    merged = {}
    for path in ([paths] if isinstance(paths, str) else paths):
        flags = read_json(path)
        if not isinstance(flags, dict) or not all(v is None or isinstance(v, (str, int, float))
                                                   for v in flags.values()):
            raise Fail("%s must be a JSON object of flag -> value, \"\" or null" % path)
        merged.update({k: (None if v is None else str(v)) for k, v in flags.items()})
    return merged


def server_command(judge, port, extra_args=(), server_cmd=DEFAULT_SERVER_CMD, tree=None, flags=None):
    if server_cmd:
        head = fill(server_cmd)
    else:
        head = [sys.executable, "-c", BOOT, os.path.join(os.path.abspath(tree), "python"),
                "sglang.launch_server"]
    return (head + apply_flags(list(judge["launch"]["args"]), flags or {}, judge)
            + ["--host", "127.0.0.1", "--port", str(port)] + list(extra_args))


def server_env(judge, tree, extra_env=None, hf_home=None, base=None):
    env = dict(os.environ if base is None else base)
    env.update(judge["launch"].get("env", {}))
    py = os.path.join(os.path.abspath(tree), "python")
    env["PYTHONPATH"] = py + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HUB_OFFLINE"] = "1"
    if hf_home:
        env["HF_HOME"] = hf_home
    env.update(NO_PROXY)
    env.update(extra_env or {})
    return env


def check_import(env, tree, cwd=None):
    """Make sure `import sglang` finds the tree, not the image's own copy."""
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); import sglang; "
            "print(os.path.realpath(sglang.__file__))")
    try:
        r = subprocess.run([sys.executable, "-c", code, os.path.join(os.path.abspath(tree), "python")],
                           env=env, capture_output=True, text=True, timeout=900, cwd=cwd)
    except subprocess.TimeoutExpired:
        raise Fail("import sglang took over 15 minutes")
    got = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    want = os.path.realpath(os.path.join(tree, "python", "sglang")) + os.sep
    if r.returncode or not got.startswith(want):
        raise Fail("import sglang found %r, not the tree %s\n%s" % (got, want, r.stderr[-2000:]))
    return got


def local_get(url, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as r:
        return r.status, r.read()


def wait_ready(proc, url, timeout, log_path, poll=5.0):
    """Wait until /health answers 200 and one /health_generate succeeds."""
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise Fail("server exited with code %s; last log lines:\n%s" % (proc.returncode, tail(log_path)))
        if time.time() - t0 > timeout:
            raise Fail("server not ready after %d s; last log lines:\n%s" % (timeout, tail(log_path)))
        try:
            if local_get(url + "/health", 5)[0] == 200:
                break
        except Exception:
            pass
        time.sleep(poll)
    try:
        local_get(url + "/health_generate", 600)
    except Exception as e:
        raise Fail("server is up but /health_generate failed: %s" % e)
    return time.time() - t0


def server_info(url):
    out = {}
    for path in ("/get_server_info", "/v1/models"):
        try:
            out[path] = json.loads(local_get(url + path, 30)[1])
        except Exception as e:
            out[path] = {"error": str(e)}
    return out


def start_server(judge, tree, run_dir, port, extra_args=(), extra_env=None, hf_home=None, flags=None,
                 server_cmd=DEFAULT_SERVER_CMD, import_check=True):
    # Children start in the run folder: `python -c` and `-m` put the current folder first on
    # sys.path, and a `sglang` folder there (such as the SGLang clone) hides an editable install.
    run_dir = os.path.abspath(run_dir)
    env = server_env(judge, tree, extra_env, hf_home)
    sg = check_import(env, tree, run_dir) if import_check else None
    cmd = server_command(judge, port, extra_args, server_cmd, tree, flags)
    log_path = os.path.join(run_dir, "server.log")
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, cwd=run_dir)
    return proc, cmd, env, sg, log_path


def stop_server(proc, grace=90):
    """Stop the server's whole process group; return GPU processes still alive."""
    def signal_group(sig):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
    if proc.poll() is None:
        signal_group(signal.SIGINT)
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            signal_group(signal.SIGTERM)
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                signal_group(signal.SIGKILL)
                proc.wait(30)
    signal_group(signal.SIGKILL)  # workers can outlive the leader
    left = gpu_processes()
    for _ in range(12):
        if not left:
            break
        time.sleep(5)
        left = gpu_processes()
    return left


# ---- bench ----------------------------------------------------------------

def bench_command(url, trace, c, per_slot, out_file, seed=1234, warmup=1, flush=True,
                  model=None, tokenizer=None, extra=(), bench_cmd=DEFAULT_BENCH_CMD):
    cmd = fill(bench_cmd) + [
        "--backend", "sglang-oai-chat", "--base-url", url,
        "--dataset-name", "agentic-trace", "--dataset-path", trace,
        "--num-prompts", str(c * per_slot), "--max-concurrency", str(c),
        "--sharegpt-output-len", str(OUTPUT_LEN),
        "--output-file", out_file, "--output-details",
        "--seed", str(seed), "--warmup-requests", str(warmup),
        "--cache-report", "--disable-tqdm"]
    if flush:
        cmd.append("--flush-cache")
    if model:
        cmd += ["--model", model]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    return cmd + list(extra)


def trace_rounds(trace_path, n, offset=0, max_turns=None):
    """Rounds per conversation the benchmark will play, as its loader picks them."""
    convs = read_json(trace_path).get("conversations", [])
    if not convs:
        raise Fail("no conversations in %s" % trace_path)
    off = offset % len(convs)
    convs = convs[off:] + convs[:off]
    out = []
    for conv in convs:
        if n > 0 and len(out) >= n:
            break
        rounds = [t["messages"] for t in conv if t.get("messages")]
        if max_turns:
            rounds = rounds[:max_turns]
        if rounds:
            out.append(len(rounds))
    return out


def read_bench_file(path):
    with open(path) as f:
        lines = [x for x in f if x.strip()]
    if not lines:
        raise Fail("%s is empty" % path)
    res = json.loads(lines[-1])
    for k in ("output_lens", "ttfts", "itls", "generated_texts", "errors", "duration"):
        if k not in res:
            raise Fail("%s lacks %r; run the benchmark with --output-details" % (path, k))
    return res


def requests_from(res, rounds_per_conv):
    """One loadgen-style dict per request, keyed by (conversation, turn)."""
    n = len(res["output_lens"])
    keys = [(i, j) for i, r in enumerate(rounds_per_conv) for j in range(r)]
    paired = len(keys) == n
    if not paired:
        keys = [(k, 0) for k in range(n)]
    out = []
    for k in range(n):
        err = res["errors"][k] or None
        n_tok = res["output_lens"][k] or 0
        ttft = res["ttfts"][k] if not err else None
        span = sum(res["itls"][k] or [])
        tpot = span / (n_tok - 1) if n_tok > 1 and span > 0 and not err else None
        out.append({"run_conv": keys[k][0], "turn": keys[k][1], "text": res["generated_texts"][k],
                    "token_ids": None, "error": err, "ttft": ttft, "tpot": tpot,
                    "total": (ttft + span) if ttft is not None else None, "n_tokens": n_tok,
                    "prompt_tokens": (res.get("input_lens") or [None] * n)[k]})
    return out, paired


def percentile(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def load_metrics(res, reqs, gpu_count=GPU_COUNT):
    ok = [r for r in reqs if not r["error"]]
    toks = sum(r["n_tokens"] for r in ok)
    rates = [1.0 / r["tpot"] for r in ok if r["tpot"]]
    e2e = [r["n_tokens"] / r["total"] for r in ok if r["total"]]
    ttfts = [r["ttft"] for r in ok]
    dur = res["duration"]
    cache = res.get("cache_report") or {}
    return {
        "tokens_per_s_per_gpu": toks / dur / gpu_count if dur else None,
        "tokens_per_s_per_user": sum(rates) / len(rates) if rates else None,
        "tokens_per_s_per_user_e2e": sum(e2e) / len(e2e) if e2e else None,
        "ttft_p50": percentile(ttfts, 50), "ttft_p90": percentile(ttfts, 90),
        "ttft_mean": sum(ttfts) / len(ttfts) if ttfts else None,
        "agreement": None, "requests": len(reqs), "errors": len(reqs) - len(ok),
        "wrong_token_count": sum(1 for r in ok if r["n_tokens"] != OUTPUT_LEN),
        "output_tokens": toks, "wall_s": dur,
        "bench_median_tpot_ms": res.get("median_tpot_ms"),
        "bench_output_throughput": res.get("output_throughput"),
        "accept_length": res.get("accept_length"),
        "cache_hit_rate_pct": cache.get("cache_hit_rate_pct"),
    }


def run_bench(url, trace, rungs, run_dir, gpu_count=GPU_COUNT, sampler=True, log=print, **kw):
    """Run every rung and rep; write bench/, summary.json and runs_rR.json."""
    run_dir, trace = os.path.abspath(run_dir), os.path.abspath(trace)
    bdir = os.path.join(run_dir, "bench")
    os.makedirs(bdir, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", **NO_PROXY)
    if kw.get("hf_home"):
        env["HF_HOME"] = kw["hf_home"]
    bench_kw = {k: v for k, v in kw.items() if k != "hf_home"}
    gpu = start_gpu_sampler(os.path.join(run_dir, "gpu_samples.csv")) if sampler else None
    summary = {"trace": os.path.abspath(trace), "trace_sha256": sha256_file(trace),
               "started": utc_now(), "rungs": rungs, "loads": {}}
    by_rep = {}
    try:
        for r in rungs:
            key = "c%d" % r["c"]
            n_conv = r["c"] * r["per_slot"]
            rounds = trace_rounds(trace, n_conv)
            if len(rounds) < n_conv:
                log("warning: %s needs %d conversations; the trace has %d" % (key, n_conv, len(rounds)))
            reps = []
            for rep in range(1, r["reps"] + 1):
                out_file = os.path.join(bdir, "%s_r%d.jsonl" % (key, rep))
                if os.path.exists(out_file):
                    os.remove(out_file)  # the benchmark appends
                cmd = bench_command(url, trace, r["c"], r["per_slot"], out_file, **bench_kw)
                t0 = time.time()
                with open(os.path.join(bdir, "%s_r%d.log" % (key, rep)), "w") as lf:
                    lf.write("$ " + " ".join(shlex.quote(x) for x in cmd) + "\n")
                    lf.flush()
                    code = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                          cwd=run_dir).returncode  # see start_server on cwd
                took = time.time() - t0
                if code or not os.path.exists(out_file):
                    reps.append({"rep": rep, "failed": True, "exit_code": code, "elapsed_s": took})
                    log("%s rep %d: benchmark failed (exit %s); see bench/%s_r%d.log" % (key, rep, code, key, rep))
                    continue
                res = read_bench_file(out_file)
                reqs, paired = requests_from(res, rounds)
                m = load_metrics(res, reqs, gpu_count)
                m.update(rep=rep, elapsed_s=took, paired_by_turn=paired, exit_code=code)
                reps.append(m)
                by_rep.setdefault(rep, {"metrics": {}, "runs": {}})
                by_rep[rep]["metrics"][key] = m
                by_rep[rep]["runs"][key] = reqs
                log("%s rep %d: %d requests, %d errors, %d wrong length, %.1f tok/s/gpu, "
                    "%.1f tok/s/user, ttft p50 %.2fs p90 %.2fs, %.0fs" % (
                        key, rep, m["requests"], m["errors"], m["wrong_token_count"],
                        m["tokens_per_s_per_gpu"] or 0, m["tokens_per_s_per_user"] or 0,
                        m["ttft_p50"] or 0, m["ttft_p90"] or 0, took))
            summary["loads"][key] = {"reps": reps, "median": median_metrics(reps)}
    finally:
        stop_quietly(gpu)
        summary["ended"] = utc_now()
        write_json(os.path.join(run_dir, "summary.json"), summary)
        for rep, d in by_rep.items():
            write_json(os.path.join(run_dir, "runs_r%d.json" % rep),
                       {"meta": {"run_dir": os.path.abspath(run_dir), "rep": rep,
                                 "source": "sglang.benchmark.serving agentic-trace"},
                        "metrics": d["metrics"], "runs": d["runs"]})
    return summary


MEDIAN_KEYS = ("tokens_per_s_per_gpu", "tokens_per_s_per_user", "ttft_p50", "ttft_p90", "ttft_mean")


def median_metrics(reps):
    good = [m for m in reps if not m.get("failed")]
    out = {"reps": len(good), "failed_reps": len(reps) - len(good),
           "errors": sum(m["errors"] for m in good),
           "wrong_token_count": sum(m["wrong_token_count"] for m in good),
           "requests": sum(m["requests"] for m in good)}
    for k in MEDIAN_KEYS:
        vals = [m[k] for m in good if m.get(k) is not None]
        out[k] = statistics.median(vals) if vals else None
        if k == "tokens_per_s_per_gpu" and vals:
            out["spread"] = (max(vals) - min(vals)) / statistics.median(vals) if len(vals) > 1 else None
    return out


# ---- report ---------------------------------------------------------------

def log_interp(points, x):
    """Throughput at interactivity x on a curve of (interactivity, throughput)
    points, linear in log-log space; past the ends, extend the end segment."""
    pts = sorted((p for p in points if p[0] and p[1] and p[0] > 0 and p[1] > 0))
    if not pts or not x or x <= 0:
        return None, "no data"
    if len(pts) == 1:
        return (pts[0][1], "single point") if math.isclose(pts[0][0], x, rel_tol=1e-9) else (None, "one point")
    lx = math.log(x)
    segs = list(zip(pts, pts[1:]))
    for (x0, y0), (x1, y1) in segs:
        if x0 <= x <= x1:
            how = "interpolated"
            break
    else:
        (x0, y0), (x1, y1) = segs[0] if x < pts[0][0] else segs[-1]
        how = "extrapolated"
    if x1 == x0:
        return max(y0, y1), how
    t = (lx - math.log(x0)) / (math.log(x1) - math.log(x0))
    return math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0))), how


def score_estimate(stock, cand):
    """The judge's score as llms.txt states it: at each load, the candidate's
    throughput at stock's per-user speed over stock's throughput, then the
    geometric mean over the loads (stock scores 1.00). How the judge reads the
    candidate's curve between loads is our guess (linear in log-log). A load whose
    first-token time breaks the 2x rule counts as no gain. Returns (score - 1, per load)."""
    curve = [(m["tokens_per_s_per_user"], m["tokens_per_s_per_gpu"]) for m in cand.values()]
    per, ratios = {}, []
    for key in sorted(stock, key=lambda s: int(s[1:])):
        s = stock[key]
        if key not in cand or not s.get("tokens_per_s_per_gpu"):
            continue
        c = cand[key]
        at, how = log_interp(curve, s.get("tokens_per_s_per_user"))
        ratio = at / s["tokens_per_s_per_gpu"] if at else None
        ttft_ok = ttft_rule(s, c)
        if ratio is not None and not ttft_ok:
            ratio = min(ratio, 1.0)
        per[key] = {"ratio_at_stock_interactivity": ratio, "how": how, "ttft_ok": ttft_ok,
                    "same_load_throughput_ratio": ratio_of(c, s, "tokens_per_s_per_gpu"),
                    "same_load_interactivity_ratio": ratio_of(c, s, "tokens_per_s_per_user")}
        if ratio is not None:
            ratios.append(ratio)
    if not ratios or min(ratios) <= 0:
        return None, per
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios)) - 1.0, per


def ratio_of(a, b, k):
    return a[k] / b[k] if a.get(k) and b.get(k) else None


def ttft_rule(stock, cand):
    """The judge allows at most 2x stock's first-token time; which statistic it
    uses is unknown, so both the median and p90 must pass."""
    for k in ("ttft_p50", "ttft_p90"):
        if stock.get(k) and cand.get(k) and cand[k] > 2.0 * stock[k]:
            return False
    return True


def agreement_check(stock_runs, stock2_runs, cand_runs, tol):
    base = agreement.compare_files(stock_runs, stock2_runs)
    cand = agreement.compare_files(stock_runs, cand_runs)
    out = {}
    for k in cand:
        if k in base:
            ok, why = agreement.verdict(cand[k], base[k], tol)
            out[k] = {"ok": ok, "reasons": why, "baseline": base[k], "candidate": cand[k]}
    return out


def build_report(stock_dir, cand_dir, stock2_dir=None, tol=0.05, lane=None, description=None,
                 parent=None, keep_margin=2.0, min_gain=0.02):
    s_sum = read_json(os.path.join(stock_dir, "summary.json"))
    c_sum = read_json(os.path.join(cand_dir, "summary.json"))
    stock = {k: v["median"] for k, v in s_sum["loads"].items()}
    cand = {k: v["median"] for k, v in c_sum["loads"].items()}
    if s_sum.get("trace_sha256") != c_sum.get("trace_sha256"):
        raise Fail("stock and candidate ran different traces")
    # agreement baseline: a second stock server if given, else stock's rep 2
    s_runs = os.path.join(stock_dir, "runs_r1.json")
    if stock2_dir:
        base_runs, base_name = os.path.join(stock2_dir, "runs_r1.json"), "second stock server, rep 1"
    else:
        base_runs, base_name = os.path.join(stock_dir, "runs_r2.json"), "same stock server, rep 2"
    agree = None
    if os.path.exists(base_runs):
        agree = agreement_check(s_runs, base_runs, os.path.join(cand_dir, "runs_r1.json"), tol)
    est, per = score_estimate(stock, cand)
    noise = {k: v.get("spread") for k, v in stock.items()}
    if stock2_dir:
        s2 = read_json(os.path.join(stock2_dir, "summary.json"))
        noise_between = {}
        for k, v in s2["loads"].items():
            r = ratio_of(v["median"], stock.get(k, {}), "tokens_per_s_per_gpu")
            if r is not None:
                noise_between[k] = abs(r - 1.0)
        noise = {"stock_rep_spread": noise, "stock_vs_stock2": noise_between}
    else:
        noise = {"stock_rep_spread": noise}
    worst = max([x for d in noise.values() for x in d.values() if x is not None] or [0.0])
    problems = []
    for k, m in cand.items():
        if m["errors"] or m["wrong_token_count"] or m["failed_reps"]:
            problems.append("%s: %d errors, %d wrong-length replies, %d failed reps" % (
                k, m["errors"], m["wrong_token_count"], m["failed_reps"]))
    if agree is None:
        problems.append("no agreement baseline (%s missing)" % base_runs)
    else:
        for k, v in agree.items():
            if not v["ok"]:
                problems.append("%s agreement: %s" % (k, "; ".join(v["reasons"])))
    for k, v in per.items():
        if not v["ttft_ok"]:
            problems.append("%s: first-token time over 2x stock" % k)
    if problems:
        verdict = "broken"
    elif est is not None and est > max(min_gain, keep_margin * worst):
        verdict = "keep"
    else:
        verdict = "drop"
    c_meta = read_json(os.path.join(cand_dir, "run.json")) if os.path.exists(os.path.join(cand_dir, "run.json")) else {}
    metrics = {}
    for k, m in cand.items():
        if k in LOADS:
            metrics[k] = {"tokens_per_s_per_gpu": m["tokens_per_s_per_gpu"],
                          "tokens_per_s_per_user": m["tokens_per_s_per_user"],
                          "ttft_p50": m["ttft_p50"], "ttft_p90": m["ttft_p90"],
                          "agreement": (agree or {}).get(k, {}).get("candidate", {}).get("exact_match_rate"),
                          "requests": m["requests"]}
    record = {
        "lane": lane or "unsorted",
        "description": description or c_meta.get("label") or os.path.basename(os.path.abspath(cand_dir)),
        "patch_sha256": (c_meta.get("tree") or {}).get("patch_sha256"),
        "parent": parent, "git_commit": c_meta.get("repo_commit"),
        "node": node_label(c_meta.get("node") or {}),
        "metrics": metrics, "noise": noise, "verdict": verdict,
        "score": est,
        "notes": "level2 report: stock %s, candidate %s; agreement baseline: %s; verdict rule: broken on "
                 "any problem, keep if the estimate beats both %.0f%% and %.1fx the worst noise (%.4f), "
                 "else drop. Problems: %s" % (stock_dir, cand_dir, base_name, 100 * min_gain, keep_margin,
                                              worst, "; ".join(problems) or "none"),
    }
    return {"estimate": est, "per_load": per, "agreement": agree, "agreement_baseline": base_name,
            "noise": noise, "problems": problems, "verdict": verdict, "stock": stock,
            "candidate": cand, "record": record}


def print_report(rep, out=None):
    out = out or sys.stdout
    p = lambda s="": print(s, file=out)  # noqa: E731
    p("load  stock tok/s/gpu  cand tok/s/gpu  stock tok/s/user  cand tok/s/user  ttft p50 s/c  at-stock-ratio")
    for k, v in rep["per_load"].items():
        s, c = rep["stock"][k], rep["candidate"][k]
        p("%-5s %15.1f %15.1f %17.1f %16.1f   %5.2f/%5.2f   %s (%s)%s" % (
            k, s["tokens_per_s_per_gpu"] or 0, c["tokens_per_s_per_gpu"] or 0,
            s["tokens_per_s_per_user"] or 0, c["tokens_per_s_per_user"] or 0,
            s["ttft_p50"] or 0, c["ttft_p50"] or 0,
            "%.4f" % v["ratio_at_stock_interactivity"] if v["ratio_at_stock_interactivity"] else "-",
            v["how"], "" if v["ttft_ok"] else "  TTFT OVER 2x"))
    if rep["agreement"]:
        p("agreement (baseline: %s):" % rep["agreement_baseline"])
        for k, v in rep["agreement"].items():
            b, c = v["baseline"], v["candidate"]
            p("  %s %s: stock-stock match %.3f prefix %.3f; candidate-stock match %.3f prefix %.3f" % (
                k, "ok" if v["ok"] else "WORSE", b["exact_match_rate"] or 0, b["mean_prefix_share"] or 0,
                c["exact_match_rate"] or 0, c["mean_prefix_share"] or 0))
    est = rep["estimate"]
    p("score estimate (our guess at the judge's formula): %s" % ("%+.2f%%" % (100 * est) if est is not None else "-"))
    p("noise: %s" % json.dumps(rep["noise"]))
    for x in rep["problems"]:
        p("problem: " + x)
    p("suggested verdict: " + rep["verdict"])


# ---- commands -------------------------------------------------------------

def repo_commit():
    out = run_text(["git", "rev-parse", "HEAD"], cwd=HERE)
    return out.strip() if out else None


def add_server_args(p):
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--hf-home", help="HF cache with both models (default: the env's HF_HOME)")
    p.add_argument("--ready-timeout", type=int, default=5400, help="seconds to wait for the server")
    p.add_argument("--flags", action="append", default=[],
                   help="JSON launch flags as a submission sends them: {\"--name\": \"value\" | \"\" | null}; "
                        "repeat to merge files in order (e.g. ../flags/diag.json then a set); denied ones stop the run")
    p.add_argument("--server-arg", action="append", default=[],
                   help="extra raw server flag for private tests; prefer --flags, which the judge takes")
    p.add_argument("--server-env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--server-cmd", default=DEFAULT_SERVER_CMD,
                   help="replace the launcher (tests); by default the tree goes first on sys.path")
    p.add_argument("--skip-import-check", action="store_true")


def add_bench_args(p):
    p.add_argument("--trace", required=True, help="agentic-trace JSON (make_trace.py)")
    p.add_argument("--rungs", default="judge",
                   help="judge, check (16 users), check:N (N = 1, 4, 16 or 32), or C[:REPS[:PER_SLOT]],...")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--warmup", type=int, default=1, help="warm-up conversations before each rep")
    p.add_argument("--no-flush", action="store_true", help="keep the prefix cache between warm-up and rep")
    p.add_argument("--model", help="model name for the benchmark (default: ask the server)")
    p.add_argument("--tokenizer")
    p.add_argument("--bench-arg", action="append", default=[], help="extra benchmark flag")
    p.add_argument("--bench-cmd", default=DEFAULT_BENCH_CMD)
    p.add_argument("--gpu-count", type=int, default=GPU_COUNT)


def bench_kwargs(a):
    return dict(seed=a.seed, warmup=a.warmup, flush=not a.no_flush, model=a.model,
                tokenizer=a.tokenizer, extra=[x for b in a.bench_arg for x in shlex.split(b)],
                bench_cmd=a.bench_cmd, hf_home=getattr(a, "hf_home", None))


def env_pairs(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise Fail("--server-env wants KEY=VALUE, got %r" % it)
        k, v = it.split("=", 1)
        out[k] = v
    return out


def cmd_prepare(a):
    judge, source = load_judge(a.offline)
    print("judge settings: " + source)
    meta = prepare_tree(a.sglang_src, a.tree, a.commit or judge["base"]["commit"], a.patch,
                        a.force, a.offline, a.skip_gate)
    print("tree ready: %s (commit %s, patch %s)" % (a.tree, meta["commit"][:10],
                                                     meta["patch_sha256"] or "none"))
    return 0


def serve_and(a, judge, run_dir, then):
    """Start the server, record run.json, call then(url), always stop it."""
    os.makedirs(run_dir, exist_ok=True)
    tree = os.path.abspath(a.tree)
    tree_meta = read_json(os.path.join(tree, TREE_META)) if os.path.exists(os.path.join(tree, TREE_META)) else None
    meta = {"label": getattr(a, "label", None), "tree": tree_meta, "tree_path": tree,
            "repo_commit": repo_commit(), "node": node_info(), "started": utc_now(),
            "judge_source": a.judge_source}
    url = "http://127.0.0.1:%d" % a.port
    flags = load_flags(getattr(a, "flags", None))
    meta["flags"] = flags
    proc, cmd, env, sg, log_path = start_server(
        judge, tree, run_dir, a.port, [x for s in a.server_arg for x in shlex.split(s)],
        env_pairs(a.server_env), a.hf_home, flags, a.server_cmd, not a.skip_import_check)
    meta.update(server_cmd=cmd, sglang_imported_from=sg,
                server_env={k: env[k] for k in sorted(set(judge["launch"].get("env", {}))
                                                      | {"PYTHONPATH", "HF_HUB_OFFLINE", "HF_HOME"}
                                                      | set(env_pairs(a.server_env))) if k in env})
    write_json(os.path.join(run_dir, "run.json"), meta)
    left = None
    try:
        meta["ready_s"] = wait_ready(proc, url, a.ready_timeout, log_path)
        print("server ready after %.0f s at %s" % (meta["ready_s"], url))
        write_json(os.path.join(run_dir, "server_info.json"), server_info(url))
        write_json(os.path.join(run_dir, "run.json"), meta)
        return then(url, meta)
    finally:
        left = stop_server(proc)
        meta["ended"] = utc_now()
        meta["gpu_processes_after_stop"] = left
        write_json(os.path.join(run_dir, "run.json"), meta)
        print("server stopped%s" % ("" if not left else "; GPU processes still alive: %s" % left))


def cmd_serve(a):
    judge, a.judge_source = load_judge(a.offline)
    print("judge settings: " + a.judge_source)

    def hold(url, meta):
        print("serving; press Ctrl-C to stop")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0
    return serve_and(a, judge, a.out, hold)


def cmd_bench(a):
    judge, source = load_judge(a.offline)
    print("judge settings: " + source)
    rungs = parse_rungs(a.rungs, judge)
    os.makedirs(a.out, exist_ok=True)
    run_bench(a.url, a.trace, rungs, a.out, a.gpu_count, **bench_kwargs(a))
    return 0


def cmd_run(a):
    judge, a.judge_source = load_judge(a.offline)
    print("judge settings: " + a.judge_source)
    rungs = parse_rungs(a.rungs, judge)
    if a.patch or a.stock:
        prepare_tree(a.sglang_src, a.tree, a.commit or judge["base"]["commit"],
                     None if a.stock else a.patch, a.force, a.offline, a.skip_gate)
    elif not os.path.exists(os.path.join(a.tree, TREE_META)):
        raise Fail("give --patch or --stock, or a tree made by 'prepare'")
    t0 = time.time()

    def bench(url, meta):
        run_bench(url, a.trace, rungs, a.out, a.gpu_count, **bench_kwargs(a))
        return 0
    code = serve_and(a, judge, a.out, bench)
    print("run took %.0f min; folder %s" % ((time.time() - t0) / 60, a.out))
    return code


def cmd_report(a):
    rep = build_report(a.stock, a.cand, a.stock2, a.tol, a.lane, a.description, a.parent)
    print_report(rep)
    if a.json:
        write_json(a.json, rep)
    if a.record:
        write_json(a.record, rep["record"])
        print("expdb record: %s (add it with: python3 ../harness/expdb.py add %s)" % (a.record, a.record))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use judge_api_cache.json, not the live API")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="clean tree at the judge's commit, plus a patch")
    p.add_argument("--sglang-src", required=True, help="a git clone of SGLang that holds the commit")
    p.add_argument("--tree", required=True)
    p.add_argument("--patch")
    p.add_argument("--commit", help="override the judge's commit (tests only)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-gate", action="store_true", help="allow a patch that fails the rule gate")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("serve", help="start a server from a tree; Ctrl-C stops it")
    p.add_argument("--tree", required=True)
    p.add_argument("--out", required=True, help="run folder")
    add_server_args(p)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("bench", help="benchmark a running server")
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--out", required=True, help="run folder")
    add_bench_args(p)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("run", help="prepare, serve, bench, stop")
    p.add_argument("--sglang-src", help="SGLang clone (needed with --patch or --stock)")
    p.add_argument("--tree", required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--patch")
    g.add_argument("--stock", action="store_true", help="no patch: the baseline")
    p.add_argument("--commit")
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-gate", action="store_true")
    p.add_argument("--label", help="short name for the record")
    p.add_argument("--out", required=True, help="run folder")
    add_server_args(p)
    add_bench_args(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="compare a candidate run with stock")
    p.add_argument("--stock", required=True, help="stock run folder")
    p.add_argument("--stock2", help="a second stock run folder (another server start), for noise")
    p.add_argument("--cand", required=True, help="candidate run folder")
    p.add_argument("--tol", type=float, default=0.05, help="agreement slack, as in agreement.py")
    p.add_argument("--lane")
    p.add_argument("--description")
    p.add_argument("--parent")
    p.add_argument("--json", help="write the whole report here")
    p.add_argument("--record", help="write an expdb record here")
    p.set_defaults(fn=cmd_report)

    a = ap.parse_args(argv)
    if a.cmd == "run" and (a.patch or a.stock) and not a.sglang_src:
        ap.error("run needs --sglang-src with --patch or --stock")
    try:
        return a.fn(a)
    except Fail as e:
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
