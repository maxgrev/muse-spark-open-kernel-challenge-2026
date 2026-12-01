#!/usr/bin/env python3
"""Own check: the judge's serving check, run by us on a node we rent. Lab only; never part of a contest patch.

  python3 serving/owncheck/owncheck.py --name stock --patch none --trace $KEEP/lab/owncheck_trace.json --sandbox judge
  python3 serving/owncheck/owncheck.py --name cand --patch serving/patches/patch_S2BXr.diff --flags serving/flags/swa025_lf_pdi16m24.json \
      --trace $KEEP/lab/owncheck_trace.json --sandbox judge --stock-result $JOB_OUT/stock/result.json

In order (each phase timed; result.json is rewritten after every repetition):
  1. trace    read the token-id trace (make_ids_trace.py builds it).
  2. prepare  reset the image's SGLang tree, apply the patch (none: stock).
  3. start    the judge's launch line and env plus the flags file; with --sandbox judge as the judge's user, in a network namespace.
              Wait as the judge does: /health within 900 s, GET /health_generate, GET /get_server_info.
  4. ladder   for each rung, each repetition: POST /flush_cache, then `users` slots, each running its conversations back to back
              against /generate (greedy, 220 new tokens, streamed). Rung fields in the judge's names, median over reps.
  5. kill     SIGKILL to the server's group, as the judge does. Then wait until the GPUs are free.
  6. score    with --stock-result: the frontier score, per-point ratios, the first-token gates, the agreement with stock.

Files in --out: result.json (the judge's saved-result shape: a wrapper with `result`), requests.jsonl (one row a request, with the
reply's token ids), summary.txt, server_info.json, startup.log, server.log.tail. Notes: research/2026-11-16/owncheck.md.
"""
import argparse
import json
import os
import socket
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ocload  # noqa: E402
import ocmetrics as M  # noqa: E402
import occpu  # noqa: E402
import ocprobe  # noqa: E402
import ocserver  # noqa: E402

level2 = ocserver.level2

FIRST_TURN, NEW_PER_TURN, OUTPUT, TURNS = 74160, 753, 220, 13
EST_REP_S = {1: 45.0, 4: 110.0, 16: 350.0, 32: 340.0}   # [est] a rep of stock (the slower build); used only before one rep has run
KILL_RESERVE_S = 120.0                                    # time kept at the end for the kill, the GPU wait and the files
SESSION_DEADLINE_ENV = "SESSION_DEADLINE"


def say(msg):
    ocserver.say(msg)


def expand(p):
    return os.path.expandvars(os.path.expanduser(p)) if p else p


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="owncheck")
    ap.add_argument("--out", help="default: $JOB_OUT/NAME, else ./owncheck_out/NAME")
    ap.add_argument("--patch", default="none", help="a diff against the image's SGLang, or none (stock)")
    ap.add_argument("--flags", action="append", default=[], help="launch-flag JSON file(s), as a submission sends them")
    ap.add_argument("--rungs", default="1,4,16,32", help="users, comma list")
    ap.add_argument("--reps", default="judge", help="judge: 3,3,3,1 as the judge's table says; or N for every rung")
    ap.add_argument("--body", choices=("ids", "text"), default="ids", help="send input_ids (default) or text")
    ap.add_argument("--trace", default=os.environ.get("OWNCHECK_TRACE") or os.path.join(os.environ.get("KEEP", "."), "lab", "owncheck_trace.json"))
    ap.add_argument("--stock-result", help="result.json of this tool run with --patch none and no flags on the same node")
    ap.add_argument("--sandbox", choices=("none", "judge"), default="none", help="judge: the server runs as uid 65534 in a network namespace")
    ap.add_argument("--sandbox-net", choices=("ns", "guard"), default="ns")
    ap.add_argument("--cold-caches", action="store_true", help="clear our build caches before the start, as the judge's fresh pod has none")
    ap.add_argument("--target", default=(os.path.join(os.environ["KEEP"], "lab", "target") if os.environ.get("KEEP") else None))
    ap.add_argument("--drafter", default=(os.path.join(os.environ["KEEP"], "lab", "drafter") if os.environ.get("KEEP") else None))
    ap.add_argument("--src", default="/sgl-workspace/sglang")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--hicache", default="auto", help="auto: the judge's 160 when the RAM holds it; or a number")
    ap.add_argument("--keep-ram-gb", type=float, default=0.0, help="RAM kept free for the weights' page cache when auto sizes the host cache")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between slot starts (the Nov 13 fit found 0.32 s [est]; the judge's value is unknown)")
    ap.add_argument("--conv-offset", type=int, default=0, help="first conversation of the trace the ladder uses")
    ap.add_argument("--deadline", type=float, help="epoch seconds; default $%s. Repetitions that do not fit are skipped." % SESSION_DEADLINE_ENV)
    ap.add_argument("--turns", type=int, default=TURNS)
    ap.add_argument("--first-turn", type=int, default=FIRST_TURN)
    ap.add_argument("--new-per-turn", type=int, default=NEW_PER_TURN)
    ap.add_argument("--max-new-tokens", type=int, default=OUTPUT)
    ap.add_argument("--ready-timeout", type=float, default=ocserver.READY_LIMIT)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--no-flush", action="store_true", help="do not flush the cache between reps (not the judge's way)")
    ap.add_argument("--no-gpu-wait", action="store_true")
    ap.add_argument("--server-cmd", help="tests: a stand-in for the server (the judge's args and --host --port are appended)")
    ap.add_argument("--server-env", action="append", default=[], metavar="NAME=VALUE",
                    help="an environment variable for the server process only (a lab switch such as MSOKC_PL_PROBE=DIR); recorded in result.json. "
                         "The judge sets none, so such a run is not judge-reproducible")
    ap.add_argument("--server-open", action="append", default=[], metavar="DIR",
                    help="a folder the server writes into; made, and with --sandbox judge opened for uid 65534")
    ap.add_argument("--require-rust-tree", choices=("auto", "yes", "no"), default="auto",
                    help="fail when the start-up log does not show RustUnifiedTreeCore on every rank (auto: yes, except with --server-cmd)")
    ap.add_argument("--timeline", help="lab only (serving/owncheck/run_profile_job.sh): append one JSON line a event (server_ready, rep_start, first_turn_done, "
                                       "rep_end) with wall-clock stamps to this file; nothing is written without it")
    ap.add_argument("--cpu-limit", type=int, help="lab: pin the server's whole process tree to the first N allowed CPUs; the client and harness take the rest (serving/owncheck/occpu.py)")
    ap.add_argument("--cpu-list", help="lab: an explicit CPU set for the server, for instance 0-31 (the client and harness take the other allowed CPUs)")
    ap.add_argument("--cpu-per-node", type=int, help="lab: the first N CPUs of each NUMA node in --cpu-nodes go to the server (the judge's host has one group a node)")
    ap.add_argument("--cpu-nodes", help="lab: NUMA node ids for --cpu-per-node, for instance 0,2")
    ap.add_argument("--numa-bind", help="lab: add --numa-node so ranks bind as the judge's host does: 0,2 gives ranks 0-3 on node 0 and 4-7 on node 2")
    ap.add_argument("--est-rep-s", action="append", default=[], metavar="USERS=SECONDS",
                    help="the first-repetition time estimate of a rung, used before one repetition has run (default %s); repeatable, for instance 32=130" % EST_REP_S)
    ap.add_argument("--input-logprob-probe", type=int, default=0, metavar="N",
                    help="lab: send N requests that ask for the log-probabilities of the whole prompt (return_logprob, logprob_start_len 0, top_logprobs_num 20, one new token), "
                         "one at a time, and write device memory before and after each to summary.txt and result.json (serving/owncheck/ocprobe.py). 0: off")
    ap.add_argument("--input-logprob-probe-when", choices=("before", "after"), default="after",
                    help="after: once the ladder ends, server still up (default); before: once the server is ready, before the first rung")
    ap.add_argument("--flush-after-probe", action="store_true", help="GET /flush_cache once the probe ends, so a probe placed before leaves no prefix in the cache for the ladder")
    ap.add_argument("--probe-vocab", type=int, default=ocprobe.DEFAULT_VOCAB, help="the probe's random prompt (only when the trace has no first turn) draws ids below this")
    ap.add_argument("--no-prepare", action="store_true", help="tests: leave the tree as it is")
    ap.add_argument("--keep-tree", action="store_true", help="do not reset the tree after the run")
    return ap


def parse_est(items):
    """['32=130', '16=200'] to {32: 130.0, 16: 200.0}; ValueError on anything else."""
    out = {}
    for it in items or []:
        k, sep, v = str(it).partition("=")
        if not sep or not k.strip().isdigit() or float(v) <= 0:
            raise ValueError("--est-rep-s wants USERS=SECONDS with SECONDS above 0, got %r" % it)
        out[int(k)] = float(v)
    return out


def parse_args(argv=None):
    a = build_parser().parse_args(argv)
    a.est_rep = parse_est(a.est_rep_s)
    for k in ("out", "patch", "trace", "stock_result", "target", "drafter", "src", "timeline"):
        setattr(a, k, expand(getattr(a, k)))
    a.flags = [expand(x) for x in a.flags]
    if not a.out:
        a.out = os.path.join(os.environ.get("JOB_OUT") or "owncheck_out", a.name)
    if a.patch in (None, "", "none"):
        a.patch = None
    if a.deadline is None and os.environ.get(SESSION_DEADLINE_ENV):
        try:
            a.deadline = float(os.environ[SESSION_DEADLINE_ENV])
        except ValueError:
            pass
    return a


# ---- plan and trace ---------------------------------------------------------------------------------------------------

def plan_rungs(a, judge):
    """[{c, reps, per_slot}] in the order given by --rungs, with the judge's reps and conversations a slot."""
    table = {x["c"]: x for x in level2.parse_rungs("judge", judge)}
    out = []
    for u in [int(x) for x in a.rungs.split(",") if x.strip()]:
        t = table.get(u, {"c": u, "reps": 1, "per_slot": 1})
        reps = t["reps"] if a.reps == "judge" else int(a.reps)
        out.append({"c": u, "reps": reps, "per_slot": t["per_slot"]})
    return out


def load_trace(path, mode, first_turn, turns, new_per_turn, need):
    with open(path) as f:
        tr = json.load(f)
    convs = tr["conversations"]
    problems = []
    for i, c in enumerate(convs):
        if mode == "ids" and c.get("varied"):  # make_var_trace.py: own lengths, sent whole
            if not c.get("first") or len(c.get("pieces", [])) < turns - 1 or not all(c["pieces"][:turns - 1]):
                problems.append("conversation %d: varied, but empty or %d pieces" % (i, len(c.get("pieces", []))))
        elif mode == "ids":
            if len(c.get("first", [])) < first_turn:
                problems.append("conversation %d: first turn has %d ids, need %d" % (i, len(c.get("first", [])), first_turn))
            short = [k for k, p in enumerate(c.get("pieces", [])[:turns - 1]) if len(p) < new_per_turn]
            if len(c.get("pieces", [])) < turns - 1 or short:
                problems.append("conversation %d: %d pieces, short ones %s" % (i, len(c.get("pieces", [])), short[:3]))
        else:
            if not c.get("first_text") or len(c.get("piece_texts", [])) < turns - 1:
                problems.append("conversation %d: no text pieces (build the trace with a tokenizer)" % i)
    if problems:
        raise ValueError("the trace does not fit the shape: %s (and %d more)" % (problems[0], len(problems) - 1))
    return convs, tr.get("metadata", {}), (["the trace has %d conversations, the ladder needs %d: the rest wrap round" % (len(convs), need)]
                                           if len(convs) < need else [])


def shape_of(a):
    f, n, o, t = a.first_turn, a.new_per_turn, a.max_new_tokens, a.turns
    prompts = [f + k * (o + n) for k in range(t)]
    total = sum(prompts)
    fresh = f + (t - 1) * n
    return {"turns": t, "output": None, "lengths": "fixed (the judge's: varied)", "first_turn": f, "output_mean": float(o), "new_per_turn": n,
            "tokens_per_conversation": total + t * o}, round(1 - fresh / total, 3)


# ---- stock ------------------------------------------------------------------------------------------------------------

def load_stock(path):
    """A dict: rungs, rows (requests.jsonl beside it, if any), note, gpu_gib, rep_points. `path` is the result.json of this tool or a folder
    holding it. A judge result file has only stock's frontier numbers; those become one rung each and the note says they come from
    another node."""
    if os.path.isdir(path):
        path = os.path.join(path, "result.json")
    with open(path) as f:
        doc = json.load(f)
    res = doc.get("result", doc)
    rows = []
    rp = os.path.join(os.path.dirname(path), "requests.jsonl")
    if os.path.exists(rp):
        with open(rp) as f:
            rows = [json.loads(x) for x in f if x.strip()]
    oc = res.get("owncheck") or {}
    out = {"node": res.get("node"), "bare": not ((res.get("patch") or {}).get("name") or res.get("serving_flags")),
           "rows": rows, "gpu_gib": (res.get("gpu_memory") or {}).get("used_gib_max"), "rep_points": None, "own": bool(oc.get("run"))}
    if oc.get("reps_detail"):
        out["rep_points"] = {d["concurrency"]: [(x["tok_s_per_gpu"], x["tok_s_per_user_e2e"]) for x in d["per_rep"]] for d in oc["reps_detail"]}
    if res.get("rungs"):
        out.update(rungs=res["rungs"], note="own stock run %s" % path if out["own"] else "rungs of %s" % path)
    elif res.get("frontier", {}).get("points"):
        out.update(rungs=[{"concurrency": p["concurrency"], "tok_s_per_gpu": p["stock_tok_s_per_gpu"], "tok_s_per_user_e2e": p["tok_s_per_user"]}
                          for p in res["frontier"]["points"]],
                   note="the judge's stock numbers from %s (another node: not a same-node comparison)" % path)
    else:
        raise ValueError("%s has no rungs" % path)
    return out


# ---- the run ----------------------------------------------------------------------------------------------------------

class Phases:
    def __init__(self):
        self.t0 = time.time()
        self.d = {}
        self.order = []

    def add(self, name, seconds):
        if name not in self.d:
            self.order.append(name)
        self.d[name] = round(self.d.get(name, 0.0) + seconds, 2)

    def span(self, name):
        ph = self

        class _S:
            def __enter__(s):
                s.t = time.time()

            def __exit__(s, *e):
                ph.add(name, time.time() - s.t)
        return _S()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def assemble(a, judge, ctx, rung_reps, all_rows, status, stock=None):
    """The result document from what has run so far. Pure: no server, no files."""
    rungs, pooled, reps_detail = [], [], []
    for p in ctx["plan"]:
        u = p["c"]
        reps = rung_reps.get(u, [])
        if not reps:
            continue
        m = M.rung_metrics(u, [x["metrics"] for x in reps], p["reps"])
        rungs.append(m)
        pooled.append(M.pooled_rung(u, [x["rows"] for x in reps], [x["metrics"]["wall_s"] for x in reps], a.gpus, a.max_new_tokens))
        reps_detail.append({"concurrency": u, "per_rep": [dict({k: M.r(v, 4) if isinstance(v, float) else v for k, v in x["metrics"].items()},
                                                               rep=x["rep"], flush=x["flush"], client=x["client"], first_send_epoch=x["epoch0"])
                                                          for x in reps]})
    shape, hit = shape_of(a)
    errors = sum(x["metrics"]["errors"] for reps in rung_reps.values() for x in reps)
    short = sum(x["metrics"]["short_outputs"] for reps in rung_reps.values() for x in reps)
    srv = ctx.get("server_rec") or {}
    result = {
        "status": status, "passed": None, "node": socket.gethostname(), "image": judge["base"]["image"] + " (assumed: the judge's)",
        "weights": a.target, "gpus": a.gpus, "concurrency": [p["c"] for p in ctx["plan"]], "reps": max((p["reps"] for p in ctx["plan"]), default=0),
        "shape": shape, "expected_cache_hit": hit, "startup_s": srv.get("ready_s"), "pod_s": round(time.time() - ctx["phases"].t0, 1),
        "flags": [], "frontier": None, "short_outputs": short, "serving_flags": srv.get("flags") or {}, "rungs": rungs,
        "patch": ctx.get("tree") and {"files": ctx["tree"].get("files"), "sha256": ctx["tree"].get("patch_sha256"), "name": ctx["tree"].get("patch")},
        "gpu_memory": ctx.get("gpu_memory"),
        **({"input_logprob_probe": ctx["probe"]} if ctx.get("probe") else {}),
        "sandbox": ({"mode": "judge", "uid": srv["sandbox"].get("uid"), "net": srv["sandbox"].get("net"), "guard": srv["sandbox"].get("guard"),
                     "netns": srv["sandbox"].get("netns"), "problems": (srv["sandbox"].get("probe") or {}).get("problems"),
                     "env_names": sorted((srv["sandbox"].get("env") or {}).keys()) if isinstance(srv["sandbox"].get("env"), dict) else None}
                    if srv.get("sandbox") else None),
        "owncheck": {"run": True, "name": a.name, "tool": "serving/owncheck/owncheck.py", "body": a.body, "sandbox": a.sandbox,
                     "trace": {k: ctx.get("trace_meta", {}).get(k) for k in ("trace_kind", "source", "conversations", "ids_builder")},
                     "phases_s": dict(ctx["phases"].d), "phase_order": list(ctx["phases"].order), "errors": errors,
                     "request_rows": len(all_rows), "pooled_over_reps": pooled, "reps_detail": reps_detail,
                     "hicache": {k: srv.get(k) for k in ("hicache_size", "hicache_is_judges", "hicache_note")},
                     "warnings": list(ctx["warnings"]), "stagger_s": a.stagger, "startup": ctx.get("startup"), "stop": ctx.get("stop"),
                     "self_agreement": ctx.get("self_agreement"), "server_env": ctx.get("server_env") or {},
                     "cpu": srv.get("cpu") or occpu.record(ctx.get("cpu")),
                     "tree_core": ctx.get("tree_core"), "rust_module": (ctx.get("tree") or {}).get("rust_module")},
    }
    vs = None
    if stock is not None:
        vs = M.vs_stock(rungs, stock["rungs"])
        fr = M.frontier_score(M.stock_points(rungs), M.stock_points(stock["rungs"]), reps=max((len(v) for v in rung_reps.values()), default=None))
        result["frontier"] = fr
        result["vs_stock"] = vs
        if stock["rep_points"]:
            o_reps = {u: [(x["metrics"]["tok_s_per_gpu"], x["metrics"]["tok_s_per_user_e2e"]) for x in reps] for u, reps in rung_reps.items() if reps}
            result["owncheck"]["paired_frontier_estimate"] = M.paired_frontier(o_reps, stock["rep_points"])
        result["owncheck"]["stock_source"] = stock["note"]
        if stock["rows"] and all_rows:
            result["owncheck"]["agreement_with_stock"] = M.agreement(all_rows, stock["rows"])
        if stock["gpu_gib"] and result.get("gpu_memory"):
            result["gpu_memory"]["over_stock_gb"] = round(result["gpu_memory"]["used_gib_max"] - stock["gpu_gib"], 2)
    result["passed"] = (status == "ok" and errors == 0 and short == 0 and not any(x["truncated"] for x in rungs)
                        and (vs is None or vs["ttft_gates_ok"]) and (not result.get("gpu_memory") or result["gpu_memory"].get("over_stock_gb") is None
                                                                      or result["gpu_memory"]["over_stock_gb"] <= result["gpu_memory"]["limit_gb"]))
    return result


def summary_text(a, res):
    oc = res["owncheck"]
    L = []
    L.append("OWNCHECK %s  status %s  passed %s  node %s" % (a.name, res["status"], res["passed"], res["node"]))
    L.append("patch %s | flags %s | body %s | sandbox %s | trace %s" % (
        (res.get("patch") or {}).get("name") or "none (stock)", json.dumps(res["serving_flags"]) if res["serving_flags"] else "none", a.body, a.sandbox,
        (oc["trace"].get("trace_kind") or oc["trace"].get("source") or "?")))
    ph = oc["phases_s"]
    L.append("time: " + "  ".join("%s %.0f s" % (k, ph[k]) for k in oc["phase_order"]) + "  | total %.0f s" % res["pod_s"])
    L.append("")
    head = "%5s %4s %9s %8s %8s %8s %9s %9s %6s %5s" % ("users", "reps", "tok/s/GPU", "e2e/user", "dec p50", "e2e p50", "ttft1 p90", "ttftN p90", "cache", "acc")
    L.append(head)
    vs = {x["concurrency"]: x for x in (res.get("vs_stock") or {}).get("rungs", [])}
    for x in res["rungs"]:
        L.append("%5d %4d %9.1f %8.1f %8.1f %8.1f %9.3f %9.3f %6.2f %5.1f%s" % (
            x["concurrency"], x["reps"], x["tok_s_per_gpu"] or 0, x["tok_s_per_user_e2e"] or 0, x["tok_s_per_user_p50"] or 0,
            x["tok_s_per_user_e2e_p50"] or 0, x["ttft_first_p90_s"] or 0, x["ttft_later_p90_s"] or 0, x["cache_hit"] or 0, x["acceptance"] or 0,
            "  TRUNCATED" if x["truncated"] else ""))
        v = vs.get(x["concurrency"])
        if v:
            L.append("      vs stock: tok/s/GPU x%s  e2e x%s  first-token p90 x%s  later p90 x%s" % (
                v["tok_s_per_gpu"], v["tok_s_per_user_e2e"], v["ttft_first_p90"], v["ttft_later_p90"]))
    fr = res.get("frontier")
    if fr:
        if fr.get("score") is None:
            L.append("frontier: none (%s)" % fr.get("reason"))
        else:
            L.append("")
            L.append("FRONTIER SCORE %.4f%s  points %s" % (fr["score"], " (partial ladder)" if fr.get("partial") else "",
                                                          " ".join("%d:x%.3f" % (p["concurrency"], p["ratio"]) for p in fr["points"])))
            pf = oc.get("paired_frontier_estimate")
            if pf:
                L.append("  paired by rep [est]: %s -> %.4f" % (pf["per_rep"], pf["geometric_mean"]))
        g = (res.get("vs_stock") or {}).get("ttft_gates")
        if g:
            bad = [x for x in g if not x["ok"]]
            L.append("first-token gates (ours <= %.1fx stock p90): %s" % (res["vs_stock"]["ttft_ratio_limit"],
                                                                         "all pass" if not bad else "FAIL " + ", ".join(
                                                                             "%d %s x%s" % (x["concurrency"], x["which"], x["ratio"]) for x in bad)))
    ag = oc.get("agreement_with_stock")
    if ag:
        f, w = ag["first_turn"], ag["up_to_first_difference"]
        L.append("agreement with stock: first turns identical %s of %s (%s), mean matching prefix %s tokens; walk to first difference: "
                 "%s of %s conversations identical throughout, token agreement %s" % (
                     f["identical"], f["compared"], f["identical_share"], f["mean_matching_prefix_tokens"], w["fully_identical"], w["conversations"],
                     w["token_agreement"]))
    sa = oc.get("self_agreement")
    if sa:
        L.append("noise floor (rep 1 against rep 2 of this run): first turns identical %s, token agreement %s" % (
            sa["first_turn"]["identical_share"], sa["up_to_first_difference"]["token_agreement"]))
    tc = oc.get("tree_core")
    if tc:
        L.append("tree core: %d ranks RustUnifiedTreeCore%s" % (tc["rust_ranks"], "" if tc["ok"] else "  PROBLEM: %s" % tc["problem"]))
    if oc.get("server_env"):
        L.append("server env set by us: " + " ".join("%s=%s" % kv for kv in sorted(oc["server_env"].items())))
    if res.get("gpu_memory"):
        g = res["gpu_memory"]
        L.append("GPU memory after the ladder: max %.1f GiB%s" % (g["used_gib_max"], "" if g.get("over_stock_gb") is None else ", %+.2f GiB over stock" % g["over_stock_gb"]))
    if res.get("input_logprob_probe"):
        L.extend(ocprobe.summary_lines(res["input_logprob_probe"]))
    if oc.get("cpu"):
        c = oc["cpu"]
        L.append("cpu: server %s (pid sees %s) | client+harness %s | numa flag %s" % (c.get("server_cpus"), c.get("server_pid_cpus_allowed"), c.get("client_cpus"),
                                                                                        " ".join(c["numa_flag"]) if c.get("numa_flag") else "none"))
    for w in oc["warnings"]:
        L.append("WARNING: " + w)
    return "\n".join(L) + "\n"


def run(a, launch=ocserver.launch, sandbox=None):
    """The whole check. `launch` is the one function that starts a server (a test passes a stand-in)."""
    ph = Phases()
    os.makedirs(a.out, exist_ok=True)
    scratch = os.path.join(a.out, "scratch")
    os.makedirs(scratch, exist_ok=True)
    judge = level2.read_json(level2.API_CACHE)
    plan = plan_rungs(a, judge)
    need = max(p["c"] * p["per_slot"] for p in plan)
    ctx = {"plan": plan, "phases": ph, "warnings": []}
    write_json(os.path.join(a.out, "args.json"), {k: v for k, v in vars(a).items()})
    rows_path = os.path.join(a.out, "requests.jsonl")
    open(rows_path, "w").close()
    rung_reps, all_rows = {}, []
    stock = None
    status, srv = "ok", None

    def timeline(name, t=None, **kw):
        if not a.timeline:
            return
        with open(a.timeline, "a") as f:
            f.write(json.dumps(dict(ev=name, t=round(t or time.time(), 4), name=a.name, **kw)) + "\n")
            f.flush()

    def save(st):
        res = assemble(a, judge, ctx, rung_reps, all_rows, st, stock)
        write_json(os.path.join(a.out, "result.json"), {"id": "owncheck-" + a.name, "mode": "owncheck", "board": "serving", "users": a.rungs,
                                                       "result": res})
        with open(os.path.join(a.out, "summary.txt"), "w") as f:
            f.write(summary_text(a, res))
        return res

    try:
        ctx["server_env"] = ocserver.parse_server_env(a.server_env, judge)
        ctx["cpu"] = occpu.plan(a)
        a.cpu_plan = ctx["cpu"]
        if ctx["cpu"] and ctx["cpu"]["client_cpus"]:
            occpu.pin_self(ctx["cpu"]["client_cpus"])
            ctx["warnings"].append("CPU sets set by us (%s): server %s, client and harness %s; the judge's pod is not known to match" % (
                ctx["cpu"]["requested"], occpu.format_cpu_list(ctx["cpu"]["server_cpus"] or []), occpu.format_cpu_list(ctx["cpu"]["client_cpus"])))
        if ctx["server_env"]:
            ctx["warnings"].append("server environment set by us (%s): the judge sets none, so this run is not judge-reproducible" % ", ".join(sorted(ctx["server_env"])))
        if os.environ.get("OCLOAD_HISTORY"):
            ctx["warnings"].append("history set by us (OCLOAD_HISTORY=%s): later turns carry a fixed reply, not the server's own" % os.environ.get("OCLOAD_HISTORY"))
        if ocload.body_extra():
            ctx["warnings"].append("extra request fields set by us (OCLOAD_BODY_EXTRA=%s): not the plain body our other runs send" % os.environ.get("OCLOAD_BODY_EXTRA"))
        with ph.span("trace"):
            convs, ctx["trace_meta"], warn = load_trace(a.trace, a.body, a.first_turn, a.turns, a.new_per_turn, need)
            ctx["warnings"] += warn
            if a.stock_result:
                stock = load_stock(a.stock_result)
                if not stock["own"]:
                    ctx["warnings"].append(stock["note"])
                if stock["own"] and not stock["bare"]:
                    ctx["warnings"].append("the reference result is not a bare stock run (it has a patch or flags): the ratios are against that run, not against stock")
                if stock["own"] and stock.get("node") and stock["node"] != socket.gethostname():
                    ctx["warnings"].append("the stock result ran on node %s, this run on %s: node speed moves 2.59-2.72 on one file, so the ratios may be off" % (
                        stock["node"], socket.gethostname()))
        with ph.span("prepare"):
            if a.no_prepare:
                ctx["tree"] = {"note": "tree left as it is (--no-prepare)", "patch": os.path.basename(a.patch) if a.patch else None}
            else:
                ctx["tree"] = ocserver.prepare_tree(a.src, a.patch)
                say("tree ready: patch %s, %s" % (ctx["tree"].get("patch"), ctx["tree"].get("diffstat")))
                if not ctx["tree"].get("rust_module"):
                    ctx["warnings"].append("no native Rust tree module (mem_cache*.so) in the tree: the server will run the Python tree core unless the log says otherwise")
                if ctx["tree"].get("rust_module_note"):
                    ctx["warnings"].append(ctx["tree"]["rust_module_note"])
                if ctx["tree"].get("head") and not ctx["tree"]["head"].startswith(judge["base"]["commit"][:8]):
                    ctx["warnings"].append("the SGLang tree is at %s, not the judge's base %s: this is not the judge's image" % (
                        ctx["tree"]["head"][:8], judge["base"]["commit"][:8]))
        save("running")
        t = time.time()
        try:
            if launch is ocserver.launch:
                srv = launch(a, judge, a.out, scratch, say, sandbox)
            else:
                srv = launch(a, judge, a.out, scratch)
        finally:
            ph.add("start", time.time() - t)
        ctx["server_rec"] = srv.rec
        timeline("server_ready", pid=getattr(getattr(srv, "proc", None), "pid", None), port=getattr(srv, "port", None))
        ctx["tree_core"] = srv.rec.get("tree_core")
        info = srv.rec.pop("server_info", {})
        ctx["startup"] = {"ready_s": srv.rec.get("ready_s"), "health_generate_s": srv.rec.get("health_generate_s"),
                          "within_limit": srv.rec.get("within_limit"), "memory": ocserver.memory_split(info)}
        write_json(os.path.join(a.out, "server_info.json"), info)
        if not srv.rec.get("hicache_is_judges", True):
            ctx["warnings"].append("host cache is --hicache-size %s, not the judge's 160 (%s)" % (srv.rec.get("hicache_size"), srv.rec.get("hicache_note")))
        save("running")
        say("ready in %.1f s; ladder %s" % (srv.rec.get("ready_s") or 0, [(p["c"], p["reps"], p["per_slot"]) for p in plan]))

        def probe(when):
            """Lab only: input log-probability requests with memory readings (ocprobe.py). A failure of the probe is a warning, not a crash."""
            try:
                say("input-logprob probe (%s): %d requests" % (when, a.input_logprob_probe))
                ctx["probe"] = ocprobe.run_probe(srv, convs, a.input_logprob_probe, a.first_turn, when, a.probe_vocab, timeout=a.request_timeout,
                                                 flush=a.flush_after_probe)
                ctx["warnings"].append("input-logprob probe (%s, %d requests) ran: requests ask for prompt log-probabilities, which the judge's ladder may not" % (
                    when, a.input_logprob_probe))
            except Exception as e:  # noqa: BLE001
                ctx["warnings"].append("input-logprob probe failed: %s: %s" % (type(e).__name__, str(e)[:300]))
            save("running")

        if a.input_logprob_probe > 0 and a.input_logprob_probe_when == "before":
            probe("before")
        ladder_t0 = time.time()
        stopped = False
        for p in plan:
            u = p["c"]
            last_wall = None
            for rep in range(1, p["reps"] + 1):
                est = (last_wall * 1.1) if last_wall else (getattr(a, "est_rep", None) or {}).get(u, EST_REP_S.get(u, 400.0))
                if a.deadline and time.time() + est > a.deadline - KILL_RESERVE_S:
                    ctx["warnings"].append("rung %d: rep %d and later skipped, %.0f s needed, %.0f s left before the deadline" % (
                        u, rep, est, a.deadline - KILL_RESERVE_S - time.time()))
                    stopped = True
                    break
                if not srv.alive():
                    raise RuntimeError("the server died during rung %d rep %d" % (u, rep))
                flush = {"skipped": True}
                if not a.no_flush:
                    ok, secs, tries = ocserver.flush_cache(srv.base)
                    flush = {"ok": ok, "seconds": secs, "tries": tries}
                    if not ok:
                        ctx["warnings"].append("rung %d rep %d: /flush_cache did not answer 200 in %d tries: the rep may hit the cache of an earlier one" % (u, rep, tries))
                say("rung %d users, rep %d of %d, %d conversations a slot" % (u, rep, p["reps"], p["per_slot"]))
                t = time.time()
                r = ocload.run_rep(srv.port, convs, u, p["per_slot"], a.turns, a.first_turn, a.new_per_turn, a.max_new_tokens, a.body, a.stagger,
                                   a.request_timeout, rung=u, rep=rep, conv_offset=a.conv_offset,
                                   on_mark=(lambda n, t, u=u, rep=rep: timeline(n, t, rung=u, rep=rep)) if a.timeline else None)
                ph.add("rung_%d" % u, time.time() - t)
                met = M.rep_metrics(r.rows, r.wall, a.gpus, a.max_new_tokens)
                last_wall = r.wall
                lag = r.lag_summary()
                if lag["loop_lag_p99_ms"] > 50:
                    ctx["warnings"].append("rung %d rep %d: the client's loop woke %.0f ms late at p99 (max %.0f ms): the client may limit the numbers" % (
                        u, rep, lag["loop_lag_p99_ms"], lag["loop_lag_max_ms"]))
                if met["errors"]:
                    ctx["warnings"].append("rung %d rep %d: %d requests failed, first: %s" % (
                        u, rep, met["errors"], next((x["error"] for x in r.rows if x["error"]), "?")))
                if met["first_turn_cache_hit"] and met["first_turn_cache_hit"] > 0.05:
                    ctx["warnings"].append("rung %d rep %d: first turns hit the cache (%.2f of their prompt): the flush did not clear it" % (
                        u, rep, met["first_turn_cache_hit"]))
                if r.wrapped:
                    ctx["warnings"].append("rung %d: conversations repeat inside the rung (the trace is too short)" % u)
                rung_reps.setdefault(u, []).append({"rep": rep, "rows": r.rows, "metrics": met, "flush": flush, "client": lag, "epoch0": round(r.epoch0, 3)})
                all_rows.extend(r.rows)
                with open(rows_path, "a") as f:
                    for row in r.rows:
                        f.write(json.dumps(row) + "\n")
                say("  tok/s/GPU %.1f  e2e/user %.1f  decode p50 %.1f  ttft first/later p90 %.2f/%.3f  wall %.1f s" % (
                    met["tok_s_per_gpu"] or 0, met["tok_s_per_user_e2e"] or 0, met["tok_s_per_user_p50"] or 0, met["ttft_first_p90_s"] or 0,
                    met["ttft_later_p90_s"] or 0, met["wall_s"]))
                ctx["self_agreement"] = M.self_agreement(all_rows)
                save("running")
            if stopped:
                break
        ph.add("ladder", time.time() - ladder_t0)
        mib = ocserver.gpu_used_mib()
        if mib:
            ctx["gpu_memory"] = {"used_gib_max": round(max(mib) / 1024.0, 2), "used_gib_per_gpu": [round(v / 1024.0, 2) for v in mib],
                                 "over_stock_gb": None, "limit_gb": 2.0,
                                 "note": "nvidia-smi memory.used after the ladder, server idle [guess: the judge's method is unknown]"}
        if a.input_logprob_probe > 0 and a.input_logprob_probe_when == "after":
            probe("after")
    except Exception as e:  # noqa: BLE001
        status = "crashed" if srv is None else "error"
        ctx["warnings"].append("%s: %s" % (type(e).__name__, str(e)[:600]))
        say("FAILED: %s: %s" % (type(e).__name__, str(e)[:300]))
    finally:
        timeline("ladder_end")
        if srv is not None:
            t = time.time()
            try:
                ctx["stop"] = srv.kill()
                if not a.no_gpu_wait:
                    ctx["stop"]["gpu_free_s"] = ocserver.wait_gpus_free()
                with open(os.path.join(a.out, "server.log.tail"), "w") as f:
                    f.write(ocserver.SECRET.sub("[masked]", level2.tail(srv.log_path, 400)))
            finally:
                ph.add("kill", time.time() - t)
        if not a.no_prepare and not a.keep_tree and ctx.get("tree"):
            try:
                ocserver.reset_tree(a.src)
            except Exception as e:  # noqa: BLE001
                ctx["warnings"].append("tree reset failed: %s" % str(e)[:200])
    res = save(status)
    with open(os.path.join(a.out, "summary.txt")) as f:
        print(f.read(), flush=True)
    return res


def main(argv=None):
    a = parse_args(argv)
    sandbox = None
    if a.sandbox == "judge":
        import importlib
        sys.path.insert(0, os.path.join(ocserver.SERVING, "lab"))
        js = importlib.import_module("judge_sandbox")
        try:
            sandbox = ocserver.make_sandbox(a, os.path.join(a.out, "scratch"))
            sandbox.enter_netns([sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:] if argv is None else argv))
        except js.SandboxError as e:
            os.makedirs(a.out, exist_ok=True)
            say(str(e))
            write_json(os.path.join(a.out, "result.json"), {"id": "owncheck-" + a.name, "mode": "owncheck", "result": {"status": "crashed", "passed": False,
                       "owncheck": {"run": True, "warnings": [str(e)]}}})
            return 11
    res = run(a, sandbox=sandbox)
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
