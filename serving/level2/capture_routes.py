#!/usr/bin/env python3
"""Real expert routes from a stock server, for ../bench/marlin_tile_ab.py --routing-file.

  capture_routes.py [--offline] serve --tree TREE --out RUN --trace T --routes DIR [level2 server flags]
  capture_routes.py capture --url URL --trace T --routes DIR

`serve` starts the server as level2.py does, with --enable-return-routed-experts and without the host
cache. Each turn goes through /v1/tokenize (the chat template), then /generate with return_routed_experts:
at SGLang 297e54fd, meta_info["routed_experts"] is base64 int32 [prompt + output - 1 - start, layers, 8],
global ids (srt/state_capturer/base.py get_topk, srt/models/muse_spark.py:851). README.md, "The first
booking (session A)", lists the files.
"""
import argparse
import base64
import concurrent.futures
import glob
import hashlib
import json
import os
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import level2  # noqa: E402

FLAG = "--enable-return-routed-experts"
EXPERTS, TOPK, RANKS, WIDTH = 256, 8, 8, 8  # Muse: top 8 of 256 experts over EP8; DFlash verifies 8 tokens


def call(url, path, body=None, timeout=600):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
        return json.loads(r.read())


def decode(b64, rows=None, layers=None, topk=TOPK):
    """[rows, layers, topk] int32 from meta_info["routed_experts"]: by LAYERS (the config's) if they
    divide the ids, else by ROWS (the reply's token counts)."""
    ids = np.frombuffer(base64.b64decode(b64), dtype="<i4").astype(np.int32)
    if layers and ids.size % (layers * topk) == 0:
        return ids.reshape(-1, layers, topk)
    if rows and ids.size % (rows * topk) == 0:
        return ids.reshape(rows, -1, topk)
    raise ValueError("%d ids fit neither %s layers nor %s rows of %d" % (ids.size, layers, rows, topk))


def valid(ids):
    """Rows the bench's loader takes: every id in [0, 256) and no expert twice."""
    s = np.sort(ids, axis=-1)
    return ((s >= 0) & (s < EXPERTS)).all(-1) & ~(s[..., 1:] == s[..., :-1]).any(-1)


def model_layers(hf_home, model):
    """(layer count, MoE layer ids) from the checkpoint's config.json in the HF cache, else (None, None)."""
    root = os.path.join(hf_home or os.environ.get("HF_HOME") or "", "hub", "models--" + model.replace("/", "--"))
    for path in sorted(glob.glob(os.path.join(root, "snapshots", "*", "config.json"))):
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            continue
        text = cfg.get("text_config") or cfg
        kinds = text.get("mlp_layer_types")
        return text.get("num_hidden_layers"), ([i for i, k in enumerate(kinds) if k == "sparse"] if kinds else None)
    return None, None


def pick(layers, n=4):
    """N of LAYERS: the first, the last and evenly between."""
    if len(layers) <= n:
        return list(layers)
    return sorted({layers[round(i * (len(layers) - 1) / (n - 1))] for i in range(n)})


def in_blocks(arrays, width=WIDTH):
    """Rows in blocks of WIDTH, block by block across ARRAYS: the first width x k rows are k requests'
    first blocks, what one verify step over k users holds."""
    out, i = [], 0
    while True:
        part = [a[i:i + width] for a in arrays if len(a) > i]
        if not part:
            return np.concatenate(out) if out else np.zeros((0,) + arrays[0].shape[1:], np.int32)
        out += part
        i += width


def play(url, model, rounds, keep, max_new, layers):
    """One conversation, turn by turn; each reply becomes the next turn's assistant message, as in
    SGLang's agentic-trace benchmark. Returns (turns, error)."""
    history, turns = [], []
    try:
        for j, msgs in enumerate(rounds):
            history += [{"role": m["role"], "content": m["content"]} for m in msgs]
            ids = call(url, "/v1/tokenize", {"model": model, "messages": history})["tokens"]
            start = max(0, len(ids) - keep)
            r = call(url, "/generate", {"input_ids": ids, "return_routed_experts": True,
                                        "routed_experts_start_len": start,
                                        "sampling_params": {"max_new_tokens": max_new, "temperature": 0.0,
                                                            "ignore_eos": True}})
            meta = r.get("meta_info") or {}
            if not meta.get("routed_experts"):
                raise RuntimeError("the reply has no meta_info.routed_experts; is the server up with %s?" % FLAG)
            p, n = meta.get("prompt_tokens") or len(ids), meta.get("completion_tokens") or 0
            routes = decode(meta["routed_experts"], p + n - 1 - start, layers)
            turns.append({"turn": j, "prompt_tokens": p, "completion_tokens": n, "start": start,
                          "cached_tokens": meta.get("cached_tokens"), "rows": len(routes),
                          "rows_expected": p + n - 1 - start, "prompt": routes[:p - start], "out": routes[p - start:]})
            history.append({"role": "assistant", "content": r.get("text") or ""})
    except Exception as e:  # keep the turns done so far
        return turns, "%s: %s" % (type(e).__name__, e)
    return turns, None


def stats(ids):
    """Rows, rows kept, routes per expert, and each EP rank's share of the routes, for [N, 8] ids."""
    ok = ids[valid(ids)]
    per_expert = np.bincount(ok.ravel(), minlength=EXPERTS)
    per_rank = per_expert.reshape(RANKS, -1).sum(1)
    return {"rows": int(len(ids)), "valid_rows": int(len(ok)), "routes_per_expert": per_expert.tolist(),
            "rank_share": [round(float(x) / max(1, per_rank.sum()), 4) for x in per_rank],
            "hottest_expert_routes": int(per_expert.max()) if len(ok) else 0}


def save(path, key, ids):
    import torch  # the image has it; the bench reads this with torch.load(weights_only=True)
    torch.save({key: torch.from_numpy(np.ascontiguousarray(ids))}, path)


def capture(url, trace, routes_dir, conversations=8, turns=4, keep=1024, max_new=220, workers=8, layers=None,
            hf_home=None, model_path=None, log=print):
    """Play the first CONVERSATIONS x TURNS of TRACE; write the routes. Returns 0 if any file was written."""
    os.makedirs(routes_dir, exist_ok=True)
    model = call(url, "/v1/models", timeout=60)["data"][0]["id"]
    n_layers, sparse_cfg = model_layers(hf_home, model_path or model)
    with open(trace, "rb") as f:
        raw = f.read()
    convs = json.loads(raw)["conversations"][:conversations]
    rounds = [[t["messages"] for t in c if t.get("messages")][:turns] for c in convs]
    with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as ex:
        done = list(ex.map(lambda r: play(url, model, r, keep, max_new, n_layers), rounds))
    reqs = sorted(((t["turn"], i, t) for i, (ts, _) in enumerate(done) for t in ts), key=lambda x: x[:2])
    summary = {"model": model, "trace_sha256": hashlib.sha256(raw).hexdigest(), "keep_prompt": keep,
               "max_new_tokens": max_new, "errors": ["conversation %d: %s" % (i, e) for i, (_, e) in enumerate(done) if e],
               "requests": [dict({k: v for k, v in t.items() if k not in ("prompt", "out")}, conversation=i)
                            for _, i, t in reqs], "files": {}}
    if not reqs:
        log("capture: no turn came back: %s" % summary["errors"][:3])
        write(routes_dir, summary)
        return 1
    out = [t["out"] for _, _, t in reqs]
    prompt = np.concatenate([t["prompt"] for _, _, t in reqs])
    count = out[0].shape[1]
    sparse = [l for l in range(count) if valid(np.concatenate([o[:, l] for o in out])).mean() >= 0.9]
    chosen = [int(x) for x in layers.split(",")] if layers else pick(sparse)
    summary.update(layers=count, layers_in_config=n_layers, moe_layers_seen=sparse, moe_layers_in_config=sparse_cfg,
                   saved_layers=chosen, per_layer={})
    dec = in_blocks(out)
    for l in range(count):
        summary["per_layer"][l] = {"decode": stats(dec[:, l]), "prefill": stats(prompt[:, l])}
    for l in chosen:
        for name, rows in (("decode", dec[:, l]), ("prefill", prompt[:, l])):
            keep_rows = rows[valid(rows)]
            path = os.path.join(routes_dir, "%s_layer%02d.pt" % (name, l))
            save(path, "topk_ids", keep_rows.astype(np.int32))
            summary["files"][os.path.basename(path)] = {"layer": l, "rows": int(len(keep_rows)), "dropped": int(len(rows) - len(keep_rows))}
    save(os.path.join(routes_dir, "decode_all_layers.pt"), "topk_ids_by_layer", dec.astype(np.int16))
    summary["files"]["decode_all_layers.pt"] = {"shape": list(dec.shape), "dtype": "int16", "rows": "raw, unchecked"}
    write(routes_dir, summary)
    log("capture: %d turns, %d decode rows, %d prompt rows, %d layers (MoE seen %d); saved layers %s in %s" % (
        len(reqs), len(dec), len(prompt), count, len(sparse), chosen, routes_dir))
    return 0


def write(routes_dir, summary):
    path = os.path.join(routes_dir, "routes_summary.json")
    with open(path + ".tmp", "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    os.replace(path + ".tmp", path)


def cmd_serve(a):
    judge, a.judge_source = level2.load_judge(a.offline)
    why = level2.denied_flag(FLAG, judge)
    if why:
        raise level2.Fail("%s is denied (%s)" % (FLAG, why))
    if not os.path.exists(os.path.join(a.tree, level2.TREE_META)):
        if not a.sglang_src:
            raise level2.Fail("%s is no tree made by level2.py; give --sglang-src to make one" % a.tree)
        level2.prepare_tree(a.sglang_src, a.tree, a.commit or judge["base"]["commit"], None, True, a.offline)
    os.makedirs(a.out, exist_ok=True)
    flags = {FLAG: ""}
    if not a.keep_hicache:
        flags.update({"--enable-hierarchical-cache": None, "--hicache-size": None})
    path = os.path.join(a.out, "capture_flags.json")
    with open(path, "w") as f:
        json.dump(flags, f, indent=1)
    a.flags, a.label = list(a.flags) + [path], "capture"
    args = judge["launch"]["args"]
    model_path = args[args.index("--model-path") + 1] if "--model-path" in args else None
    return level2.serve_and(a, judge, a.out, lambda url, meta: capture(
        url, a.trace, a.routes, a.conversations, a.turns, a.keep_prompt, a.max_new_tokens, a.workers, a.layers,
        a.hf_home, model_path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="judge settings from judge_api_cache.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="capture from a running server")
    c.add_argument("--url", default="http://127.0.0.1:30000")
    c.add_argument("--hf-home", default=os.environ.get("HF_HOME"))
    c.add_argument("--model-path", help="checkpoint id, to read its config from the HF cache")
    s = sub.add_parser("serve", help="start a server as level2.py does, capture, stop it")
    s.add_argument("--tree", required=True)
    s.add_argument("--out", required=True, help="run folder")
    s.add_argument("--sglang-src", help="make the tree from this clone if it is missing")
    s.add_argument("--commit", help="override the judge's commit (tests only)")
    s.add_argument("--keep-hicache", action="store_true", help="keep the judge's host cache flags")
    level2.add_server_args(s)
    for p in (c, s):
        p.add_argument("--trace", required=True)
        p.add_argument("--routes", required=True, help="folder for the .pt files and routes_summary.json")
        p.add_argument("--conversations", type=int, default=8)
        p.add_argument("--turns", type=int, default=4)
        p.add_argument("--keep-prompt", type=int, default=1024, help="routes of this many last prompt tokens per turn")
        p.add_argument("--max-new-tokens", type=int, default=220)
        p.add_argument("--workers", type=int, default=8, help="conversations at once")
        p.add_argument("--layers", help="layer ids to save, e.g. 1,30,61 (default: 4 spread over the MoE layers)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "serve":
            return cmd_serve(a)
        return capture(a.url, a.trace, a.routes, a.conversations, a.turns, a.keep_prompt, a.max_new_tokens,
                       a.workers, a.layers, a.hf_home, a.model_path)
    except level2.Fail as e:
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
