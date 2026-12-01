#!/usr/bin/env python3
"""Lab only: the real-model session's trace, built from real coding conversations. Never in a contest patch.

  python3 serving/lab/nebius_trace.py --lab /workspace/lab --out /workspace/lab/trace.json [--conversations 40]

The judge's conversations are hidden. This builds ours in the judge's shape from the public set
`nebius/SWE-rebench-openhands-trajectories` (CC-BY-4.0; OpenHands trajectories on real GitHub issues), the way the
Nov 13 route capture and the prompt-lookup study did (research/2026-11-13/expert-balance.md,
research/2026-11-14/prompt-lookup-data.md):

  - one long trajectory a repo, picked by a fixed hash (routes_job.py `scan_and_pick`);
  - flattened to system / user / assistant text (routes_job.py `flatten`), cut into 13 turns (`plan_turns`);
  - turn 0 holds the history up to the first turn's end (at least 74,160 tokens, counted with the model's own
    tokenizer and chat template); each later turn holds only the new user message (the tool output that followed
    the earlier reply). The benchmark adds the server's own reply between turns, so every reply comes from the
    model under test, written at temperature 1.0 over real code, tool output and history. The dataset's own
    replies are not sent; they only fix the turn plan.

The data needs no token: the download is made with token=False and the child's environment holds none.
If the data, the tokenizer or the shapes fail, the trace falls back to lab_trace.py's made-up text and its metadata
says so in `source`, `trace_kind` ("synthetic") and `fallback_reason`; the job copies that into every result.

For tests: --rows-json FILE reads rows (repo, trajectory_id, trajectory, tools), one JSON object a line, in place of
the parquet file.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "level2"))
sys.path.insert(0, os.path.join(HERE, "..", "harness"))

import routes_job as rj  # noqa: E402

DATASET = rj.DATASET
MIN_TURNS = 6          # a conversation with fewer turns than this is dropped
MIN_CONVERSATIONS = 33  # the 32-user load needs 32, and one more serves the warm-up
FIRST_TURN = rj.FIRST_TURN
TURNS = rj.TURNS


def say(msg):
    print("%s nebius_trace: %s" % (time.strftime("%H:%M:%S", time.gmtime()), msg), flush=True)


def conversation(row, tok, first=FIRST_TURN, turns=TURNS, max_len=rj.CONTEXT_CAP, state=None):
    """One trace conversation (a list of turns) from one dataset row, or (None, why). Turn 0: the history up to the first
    turn's end (system, user, and the earlier assistant and user messages). Later turns: the new user message only."""
    state = state if state is not None else {"template": True}
    msgs = rj.flatten(row.get("trajectory") or [], row.get("tools"))
    plan = rj.plan_turns(msgs, lambda s: len(rj.as_ids(tok.encode(s, add_special_tokens=False))), first=first, turns=turns)
    if not plan:
        return None, "no turn plan"
    try:
        runs = rj.turn_runs(msgs, plan, tok, state["template"], max_len)
    except Exception as e:  # noqa: BLE001  a template that refuses these messages: plain role tags
        state["template"] = False
        runs = rj.turn_runs(msgs, plan, tok, False, max_len)
        state["template_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    if len(runs) < MIN_TURNS:
        return None, "%d turns under the context cap (need %d)" % (len(runs), MIN_TURNS)
    if runs[0]["prompt_ids"] < first:
        return None, "first turn %d tokens (need %d)" % (runs[0]["prompt_ids"], first)
    out = []
    for k, run in enumerate(runs):
        lo = 0 if k == 0 else plan[k - 1]["reply"] + 1
        new = [dict(msgs[i]) for i in range(lo, plan[k]["upto"] + 1)]
        out.append({"messages": new, "prompt_tokens": run["prompt_ids"]})
    return out, None


def build(rows, tok, want, budget_s=420.0, workers=8, log=say, now=time.time):
    """(conversations, stats): up to WANT conversations in the judge's shape from ROWS, in row order. Stops at the
    budget. Rows go to a thread pool: the tokenizer runs in Rust and releases the GIL."""
    t0 = now()
    state = {"template": True}
    convs, meta, dropped = [], [], {}
    rows = list(rows)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(conversation, r, tok, FIRST_TURN, TURNS, rj.CONTEXT_CAP, state) for r in rows]
        for r, fut in zip(rows, futures):
            if len(convs) >= want or now() - t0 > budget_s:
                fut.cancel()
                continue
            try:
                conv, why = fut.result(timeout=max(1.0, budget_s - (now() - t0)))
            except Exception as e:  # noqa: BLE001
                conv, why = None, "%s: %s" % (type(e).__name__, str(e)[:120])
            if conv is None:
                dropped[why.split(" (")[0].split(":")[0]] = dropped.get(why.split(" (")[0].split(":")[0], 0) + 1
                continue
            convs.append(conv)
            meta.append({"repo": r.get("repo"), "trajectory_id": r.get("trajectory_id"), "turns": len(conv),
                         "first_turn_tokens": conv[0]["prompt_tokens"], "last_turn_tokens": conv[-1]["prompt_tokens"]})
    stats = {"rows_tried": len(rows), "kept": len(convs), "dropped": dropped, "seconds": round(now() - t0, 1),
             "template": state["template"], "template_error": state.get("template_error"), "conversations": meta}
    if convs:
        firsts = [c[0]["prompt_tokens"] for c in convs]
        stats["first_turn_mean"] = round(sum(firsts) / len(firsts), 1)
        later = [c[k]["prompt_tokens"] - c[k - 1]["prompt_tokens"] for c in convs for k in range(1, len(c))]
        stats["growth_per_turn_mean"] = round(sum(later) / len(later), 1) if later else None
    return convs, stats


def parquet_rows(pf, cols, picks):
    by_group = {}
    for p in picks:
        by_group.setdefault(p["group"], []).append(p["row"])
    for g, idx in sorted(by_group.items()):
        for r in pf.read_row_group(g, columns=cols).take(sorted(idx)).to_pylist():
            yield r


def wait_small(lab, limit):
    import lab_model
    marker = os.path.join(lab, "target", lab_model.SMALL_DONE)
    t0 = time.time()
    while not os.path.exists(marker):
        if time.time() - t0 > limit:
            raise RuntimeError("the tokenizer files never arrived (%d s)" % limit)
        time.sleep(2)


def dataset_trace(a):
    """Real-conversation trace. Returns the metadata dict; raises on any failure (the caller falls back)."""
    import make_trace
    tokdir = a.tokenizer or os.path.join(a.lab, "target")
    if a.rows_json:
        with open(a.rows_json) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        rec = {"dataset": DATASET, "license": "CC-BY-4.0", "rows_file": os.path.basename(a.rows_json)}
        tok = a.fake_tokenizer
    else:
        if os.environ.get("L2_TRACE_NO_NETWORK") == "1":
            raise RuntimeError("the dataset was not fetched: this run has no network (a dry run)")
        if not a.no_wait:  # a lab job that has fetched its weights first (real8) has the tokenizer already
            wait_small(a.lab, a.wait_small)
        rj.need_pyarrow(a.lab)
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        path = hf_hub_download(DATASET, rj.DATASET_FILE, repo_type="dataset", local_dir=os.path.join(a.lab, "ds"), token=False)
        say("dataset file in: %.1f GB, %.0f s, no token" % (os.path.getsize(path) / 1e9, time.time() - t0))
        pf, cols, pick, rec = rj.scan_and_pick(path, a.conversations + 24)  # spare picks: some fail the shape
        rec["download_s"] = round(time.time() - t0, 1)
        rows = parquet_rows(pf, cols, pick)
        tok = rj.load_tokenizer(tokdir)
    chk = rj.tokenizer_check(tok)
    if not chk["ok"]:
        raise RuntimeError("the tokenizer check failed: %s" % json.dumps(chk))
    convs, stats = build(rows, tok, a.conversations, a.budget_s)
    if len(convs) < a.min_conversations:
        raise RuntimeError("only %d of %d conversations in the judge's shape (dropped: %s)" % (
            len(convs), stats["rows_tried"], json.dumps(stats["dropped"])))
    meta = dict(rec, source="public coding trajectories (%s, CC-BY-4.0), cut to the judge's shape; the replies come from the "
                            "model under test" % DATASET, trace_kind="dataset", tokenizer_check=chk,
                target_first_turn=FIRST_TURN, turns=TURNS, build=stats)
    meta.pop("rows_over", None)
    return make_trace.write_trace(a.out, convs, meta)


def synthetic_trace(a, why):
    """lab_trace.py's made-up text, with the metadata naming the fallback."""
    import lab_trace
    cmd = ["--out", a.out, "--conversations", str(a.conversations)]
    tokdir = a.tokenizer or os.path.join(a.lab, "target")
    if os.path.isdir(tokdir):
        cmd += ["--tokenizer", tokdir]
    cmd += a.lab_trace_args.split()
    lab_trace.main(cmd)
    with open(a.out) as f:
        data = json.load(f)
    data["metadata"].update(trace_kind="synthetic", fallback_reason=why[:400],
                            source="SYNTHETIC FALLBACK (made-up text, not real coding conversations): " + why[:300])
    with open(a.out + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(a.out + ".tmp", a.out)
    return data["metadata"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lab", default="/workspace/lab")
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", help="also write the metadata here")
    ap.add_argument("--tokenizer")
    ap.add_argument("--conversations", type=int, default=40)
    ap.add_argument("--min-conversations", type=int, default=MIN_CONVERSATIONS)
    ap.add_argument("--budget-s", type=float, default=420.0, help="time for the shaping; past it the conversations so far count")
    ap.add_argument("--wait-small", type=float, default=300.0)
    ap.add_argument("--no-wait", action="store_true", help="the tokenizer files are in lab/target already: do not wait for the marker")
    ap.add_argument("--rows-json", help="tests: rows from this file in place of the parquet file")
    ap.add_argument("--lab-trace-args", default=os.environ.get("MSOKC_LAB_TRACE_ARGS", ""), help="more arguments for lab_trace.py")
    ap.add_argument("--synthetic", action="store_true", help="skip the data: the made-up trace, named as a choice")
    a = ap.parse_args(argv)
    a.fake_tokenizer = None
    try:
        if a.synthetic:
            raise RuntimeError("asked for the synthetic trace")
        meta = dataset_trace(a)
        say("trace from the dataset: %s" % json.dumps({k: meta.get(k) for k in ("conversations", "turns_min", "turns_max")}))
    except Exception as e:  # noqa: BLE001
        why = "%s: %s" % (type(e).__name__, str(e)[-300:])
        say("FALLBACK to made-up text: %s" % why)
        meta = synthetic_trace(a, why)
    if a.meta:
        with open(a.meta, "w") as f:
            json.dump({k: v for k, v in meta.items() if k != "build"} | {"build_summary": {
                k: (meta.get("build") or {}).get(k) for k in ("rows_tried", "kept", "dropped", "seconds", "first_turn_mean",
                                                              "growth_per_turn_mean")}}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
