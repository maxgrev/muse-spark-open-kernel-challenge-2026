#!/usr/bin/env python3
"""Lab only: build a cut-down Muse Spark (text layers 0..N-1) and its drafter on a pod. Never in a contest patch.

  plan     read model.safetensors.index.json and config.json, choose N and the shards to fetch, print it all
  fetch    plan, download the kept shards and every small file, then the drafter, and write the lab configs
           (--full: the whole model unchanged, small files first, no config written; for the real-model session)
  headers  save the name, dtype and shape of every checkpoint tensor (for lab_fake.py), with the small files

The target keeps every tensor that is not a text layer >= N (embeddings, final norm, lm_head, the vision and
audio towers). A kept shard can still hold tensors of a dropped layer; lab_hooks.py makes the loader skip them.

Layer count: start at --layers; while no full-attention layer falls in 0..N-1, add one, up to --cap (12).
The drafter keeps its 5 taps, moved inside the cut model (SGLang refuses a tap at or past the target's depth).

Writes into --out: target/ (the model path), drafter/, model.json (the plan, sizes, download speed, both
configs' cut keys, layer kinds of the full and the cut model). Never prints or stores the token.
"""
import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

MODEL_REPO = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"  # gated
DRAFT_REPO = "RadixArk/Muse-Spark-Open-DFlash2"
INDEX = "model.safetensors.index.json"
# The text stack's names in the checkpoint (muse_spark_omni.py passes "model.language_model." names on).
TEXT_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
SMALL_FILE_MAX = 200 << 20  # non-safetensors files above this are left out (and listed)
SECRET = re.compile(r"hf_[A-Za-z0-9]{20,}")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
REVISION_RECEIPT = ".msokc_revision.json"


def say(msg):
    print("%s lab_model: %s" % (time.strftime("%H:%M:%S", time.gmtime()), SECRET.sub("[masked]", str(msg))),
          flush=True)


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(path + ".tmp", path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


# ---- pure parts (tested on the CPU) -------------------------------------------------------------------

def text_config_of(cfg):
    """The dict that holds num_hidden_layers: text_config when nested (MuseSparkConfig), else the top."""
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) and "num_hidden_layers" in tc else cfg


def text_layer(name):
    m = TEXT_LAYER.match(name)
    return int(m.group(1)) if m else None


def census(names):
    """Tensor-name shapes with digits folded, counted: shows what the checkpoint holds besides text layers."""
    out = {}
    for n in names:
        key = ".".join(re.sub(r"\d+", "#", n).split(".")[:5])
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1])[:60])


def quant_excludes(cfg, hf_quant=None):
    """Module patterns the NVFP4 config leaves unquantized (BF16 expert layers among them)."""
    pats = []
    for q in (cfg.get("quantization_config"), (hf_quant or {}).get("quantization"), hf_quant):
        if isinstance(q, dict):
            for key in ("exclude_modules", "ignore", "modules_to_not_convert"):
                if isinstance(q.get(key), list):
                    pats += [p for p in q[key] if isinstance(p, str)]
    return sorted(set(pats))


def _path_match(pattern, prefix):
    """SGLang's _module_path_match, plus shell wildcards as ModelOpt writes them."""
    if any(c in pattern for c in "*?["):
        return fnmatch.fnmatchcase(prefix, pattern) or fnmatch.fnmatchcase(prefix + ".", pattern)
    p, x = pattern.rstrip("."), prefix.rstrip(".")
    return p == x or x.startswith(p + ".") or ("." + p + ".") in ("." + x + ".")


def layer_kinds(tc, excludes, nvfp4=True):
    """One label per text layer: attention/mlp/experts, e.g. 'full/sparse/nvfp4' or 'sliding/sparse/bf16'."""
    n = int(tc["num_hidden_layers"])
    attn = tc.get("layer_types") or ["full_attention"] * n
    mlp = tc.get("mlp_layer_types") or ["sparse"] * n
    out = []
    for i in range(n):
        a = {"full_attention": "full", "sliding_attention": "sliding"}.get(attn[i], attn[i])
        m = mlp[i]
        if m == "sparse":
            prefix = "model.language_model.layers.%d.mlp.experts" % i
            e = "bf16" if (not nvfp4 or any(_path_match(p, prefix) for p in excludes)) else "nvfp4"
        else:
            e = "dense"
        out.append("%s/%s/%s" % (a, m, e))
    return out


def choose_layers(tc, want, cap=12):
    """N >= want with a full-attention layer in 0..N-1, at most cap (and at most the model's depth)."""
    total = int(tc["num_hidden_layers"])
    types = tc.get("layer_types") or ["full_attention"] * total
    n = max(1, min(want, total))
    while "full_attention" not in types[:n] and n < min(cap, total):
        n += 1
    return n, "full_attention" in types[:n]


def plan_cut(weight_map, n):
    """Shards to keep: each file with any tensor that is not a text layer >= n."""
    files, keep, tensors = {}, set(), {"kept": 0, "dropped": 0, "dropped_in_kept_files": 0}
    for name, f in weight_map.items():
        files.setdefault(f, []).append(name)
    for f, names in files.items():
        if any(text_layer(x) is None or text_layer(x) < n for x in names):
            keep.add(f)
    for name, f in weight_map.items():
        late = text_layer(name) is not None and text_layer(name) >= n
        tensors["dropped" if late else "kept"] += 1
        if late and f in keep:
            tensors["dropped_in_kept_files"] += 1
    if not any(text_layer(x) is not None for x in weight_map):
        raise ValueError("no tensor matches %s; the census shows the names" % TEXT_LAYER.pattern)
    return sorted(keep), sorted(set(files) - keep), tensors


def cut_target_config(cfg, n):
    """A copy with num_hidden_layers n and every per-layer list cut to n. Returns (config, cut keys)."""
    out = json.loads(json.dumps(cfg))
    tc = text_config_of(out)
    total = int(tc["num_hidden_layers"])
    cut = []
    for k, v in list(tc.items()):
        if isinstance(v, list) and len(v) == total:
            tc[k] = v[:n]
            cut.append(k)
    tc["num_hidden_layers"] = n
    out["_msokc_lab"] = {"note": "lab only, cut from %d text layers to %d" % (total, n), "per_layer_keys": cut}
    return out, cut


def spread_ids(ids, total, n):
    """Move tap ids from a total-layer model into 0..n-1, keeping their order and spacing."""
    if len(ids) > n:
        raise ValueError("%d taps do not fit in %d layers" % (len(ids), n))
    new = [int(round(i * (n - 1) / max(1, total - 1))) for i in ids]
    for k in range(1, len(new)):
        new[k] = max(new[k], new[k - 1] + 1)
    for k in range(len(new) - 1, -1, -1):
        new[k] = min(new[k], n - 1 - (len(new) - 1 - k))
    return new


def cut_drafter_config(cfg, total, n):
    """A copy whose target_layer_ids (dflash_config or top level) lie inside n layers. Returns (config, change)."""
    out = json.loads(json.dumps(cfg))
    change = {}
    for holder in (out.get("dflash_config"), out):
        if isinstance(holder, dict) and isinstance(holder.get("target_layer_ids"), list):
            old = holder["target_layer_ids"]
            holder["target_layer_ids"] = spread_ids(old, total, n)
            change["target_layer_ids"] = [old, holder["target_layer_ids"]]
        if isinstance(holder, dict) and "num_target_layers" in holder:
            change["num_target_layers"] = [holder["num_target_layers"], n]
            holder["num_target_layers"] = n
    if "target_layer_ids" not in change:
        raise ValueError("the drafter config has no target_layer_ids")
    out["_msokc_lab"] = {"note": "lab only, taps moved inside a %d-layer target" % n}
    return out, change


def filtered_index(index, keep):
    keep = set(keep)
    out = dict(index)
    out["weight_map"] = {k: v for k, v in index["weight_map"].items() if v in keep}
    return out


def plan_from(index, cfg, want, cap, hf_quant=None, sizes=None):
    tc = text_config_of(cfg)
    n, has_full = choose_layers(tc, want, cap)
    keep, drop, tensors = plan_cut(index["weight_map"], n)
    excl = quant_excludes(cfg, hf_quant)
    nvfp4 = True
    full_kinds = layer_kinds(tc, excl, nvfp4)
    sizes = sizes or {}
    return {
        "layers": n, "layers_asked": want, "cap": cap, "has_full_attention": has_full,
        "full_layers": int(tc["num_hidden_layers"]),
        "layer_types_full": tc.get("layer_types"), "mlp_layer_types_full": tc.get("mlp_layer_types"),
        "kinds_full": full_kinds, "kinds_cut": full_kinds[:n], "quant_excludes": excl,
        "keep": keep, "drop_count": len(drop), "tensors": tensors,
        "keep_bytes": sum(sizes.get(f, 0) for f in keep), "all_bytes": sum(sizes.values()),
        "census": census(index["weight_map"]),
    }


# ---- the Hub (on the pod) -----------------------------------------------------------------------------

class FakeHub:
    """Tests only (env MSOKC_FAKE_HUB=DIR): the Hub calls this script makes, served from DIR/<owner>__<name>/."""

    def __init__(self, root):
        self.root = root
        self.delay = float(os.environ.get("MSOKC_FAKE_HUB_DELAY", "0"))

    REVISION = "f" * 40

    def resolve(self, repo, revision=None):
        base = os.path.join(self.root, repo.replace("/", "__"))
        versions = os.path.join(base, ".revisions")
        if os.path.isdir(versions):
            if revision in (None, "main"):
                with open(os.path.join(base, ".head")) as f:
                    revision = f.read().strip()
            if not COMMIT_SHA.fullmatch(revision or ""):
                raise ValueError("fake Hub revision must resolve to a commit SHA")
            path = os.path.join(versions, revision)
            if not os.path.isdir(path):
                raise ValueError("fake Hub revision does not exist")
            return path, revision
        if revision not in (None, "main", self.REVISION):
            raise ValueError("fake Hub revision does not exist")
        return base, self.REVISION

    def repo(self, repo, revision=None):
        return self.resolve(repo, revision)[0]

    def model_info(self, repo, files_metadata=True, token=None, revision=None):
        if os.environ.get("MSOKC_FAKE_HUB_SEEN"):  # tests: did a token reach the Hub call (the word only, never the value)
            with open(os.environ["MSOKC_FAKE_HUB_SEEN"], "a") as f:
                f.write("token=%s\n" % ("set" if token else "none"))
        if os.environ.get("MSOKC_FAKE_HUB_ECHO_TOKEN") and token:  # tests: a library that prints the token into the log
            print("debug: token=%s" % token, flush=True)
        base, resolved = self.resolve(repo, revision)
        sib = [type("S", (), {"rfilename": os.path.relpath(os.path.join(r, f), base),
                               "size": os.path.getsize(os.path.join(r, f))})()
               for r, _, fs in os.walk(base) for f in fs]
        return type("I", (), {"sha": resolved, "siblings": sib})()

    def hf_hub_download(self, repo, name, local_dir, token=None, revision=None):
        os.makedirs(local_dir, exist_ok=True)
        shutil.copy(os.path.join(self.repo(repo, revision), name), os.path.join(local_dir, name))

    def snapshot_download(self, repo, local_dir, allow_patterns=None, max_workers=1, token=None, revision=None):
        hang = os.environ.get("MSOKC_FAKE_HUB_HANG_ONCE")  # a marker path: the first child copies one file and hangs
        n = 0
        for s in self.model_info(repo, revision=revision).siblings:
            if allow_patterns is None or any(fnmatch.fnmatch(s.rfilename, p) for p in allow_patterns):
                time.sleep(self.delay)
                if os.path.exists(os.path.join(local_dir, s.rfilename)):
                    continue  # as the Hub client does: a finished file is not fetched again
                self.hf_hub_download(repo, s.rfilename, local_dir, revision=revision)
                n += 1
                if hang and n == 1 and not os.path.exists(hang):
                    open(hang, "w").close()
                    time.sleep(3600)


def hub():
    if os.environ.get("MSOKC_FAKE_HUB"):
        f = FakeHub(os.environ["MSOKC_FAKE_HUB"])
        return f, f.hf_hub_download, f.snapshot_download
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        import hf_xet  # noqa: F401
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    except ImportError:
        pass
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    return HfApi(), hf_hub_download, snapshot_download


def token():
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def listing(api, repo, revision=None):
    info = api.model_info(repo, files_metadata=True, token=token(), revision=revision)
    if not isinstance(info.sha, str) or not COMMIT_SHA.fullmatch(info.sha):
        raise ValueError("Hub listing did not resolve to an immutable commit SHA")
    if revision and COMMIT_SHA.fullmatch(revision) and info.sha != revision:
        raise ValueError("Hub listing returned a different commit than requested")
    return info.sha, {s.rfilename: (s.size or 0) for s in (info.siblings or [])}


def pinned_revision(repo, revision):
    """Keep old helper callers working, but resolve a branch only once before any files or retries."""
    if isinstance(revision, str) and COMMIT_SHA.fullmatch(revision):
        return revision
    return listing(hub()[0], repo, revision)[0]


def pin_destination(path, repo, revision):
    """Exact-staging CLI only: trust a fresh directory or this same unmodified transaction.

    The Hub client may reuse an old local file after a metadata error, even for
    an explicit SHA. A new receipt must never bless pre-existing unpinned files.
    Legacy window helpers deliberately edit model files and do not use this guard.
    """
    if not isinstance(revision, str) or not COMMIT_SHA.fullmatch(revision):
        raise ValueError("staging destination requires an immutable commit SHA")
    os.makedirs(path, exist_ok=True)
    config = os.path.join(path, "config.json")
    if os.path.exists(config) and "_msokc_lab" in read_json(config):
        raise ValueError("staging destination contains a lab-modified config; use a fresh directory")
    receipt = os.path.join(path, REVISION_RECEIPT)
    expected = {"repo": repo, "revision": revision}
    if os.path.exists(receipt):
        if read_json(receipt) != expected:
            raise ValueError("staging destination revision receipt differs or records modified files")
        return
    if os.listdir(path):
        raise ValueError("nonempty staging destination lacks a revision receipt; use a fresh directory")
    # Exclusive creation makes competing first transactions fail before copying files.
    with open(receipt, "x") as f:
        json.dump(expected, f, sort_keys=True)
        f.write("\n")


def mark_cut_destination(path):
    receipt = os.path.join(path, REVISION_RECEIPT)
    record = read_json(receipt)
    record["source_files_modified"] = True
    write_json(receipt, record)


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def download(repo, local_dir, patterns, need_bytes, guard_s=60.0, max_s=None, workers=16, log=say, poll=5.0,
             stall_s=60.0, restarts=4, revision=None):
    """snapshot_download in a child process, watched: stop it if after GUARD_S seconds the rate projects the
    whole fetch past MAX_S. A child that adds no byte for STALL_S seconds is killed and started again (the Hub
    client resumes; Nov 13: a fetch hung at 9.3 of 9.8 GB for 6 minutes with no retry), at most RESTARTS times.
    Returns {seconds, bytes, mb_s, samples, restarts}."""
    revision = pinned_revision(repo, revision)
    os.makedirs(local_dir, exist_ok=True)
    spec = os.path.join(local_dir, ".msokc_patterns.json")
    write_json(spec, {"repo": repo, "revision": revision, "patterns": patterns, "workers": workers})
    start_bytes = dir_bytes(local_dir)
    t0 = time.time()

    def start():
        return subprocess.Popen([sys.executable, os.path.abspath(__file__), "_download", "--dir", local_dir])
    proc = start()
    samples, stopped = [], None
    last_got, last_change, used = -1, t0, 0
    while proc.poll() is None:
        time.sleep(poll)
        got = dir_bytes(local_dir) - start_bytes
        dt = time.time() - t0
        samples.append([round(dt), got])
        if got != last_got:
            last_got, last_change = got, time.time()
        elif stall_s and time.time() - last_change >= stall_s and proc.poll() is None:
            quiet = time.time() - last_change
            proc.kill()
            proc.wait()
            if used >= restarts:
                stopped = "no new byte for %.0f s at %.1f of %.1f GB after %d restarts" % (quiet, got / 1e9,
                                                                                           need_bytes / 1e9, used)
                break
            used += 1
            log("%s: no new byte for %.0f s at %.1f of %.1f GB; restarting the download (%d of %d)"
                % (repo, quiet, got / 1e9, need_bytes / 1e9, used, restarts))
            proc = start()
            last_change = time.time()
            continue
        if len(samples) % max(1, int(30 / poll)) == 0:
            log("%s: %.1f of %.1f GB in %.0f s (%.0f MB/s)" % (repo, got / 1e9, need_bytes / 1e9, dt,
                                                              got / max(dt, 1) / 1e6))
        if max_s and dt >= guard_s and need_bytes > 0:
            projected = dt * need_bytes / got if got > 0 else float("inf")  # no byte by the guard time: stop too
            if projected > max_s:
                stopped = "projected %.0f s for %.1f GB, over the %.0f s limit" % (projected, need_bytes / 1e9, max_s)
                proc.kill()
                proc.wait()
                break
    secs = time.time() - t0
    try:
        os.remove(spec)
    except OSError:
        pass
    got = dir_bytes(local_dir) - start_bytes
    rec = {"repo": repo, "revision": revision, "seconds": round(secs, 1), "bytes": got, "mb_s": round(got / max(secs, 1e-3) / 1e6, 1),
           "samples": samples[::max(1, len(samples) // 40)], "exit": proc.returncode, "restarts": used}
    if stopped:
        rec["stopped"] = stopped
        raise DownloadStopped(stopped, rec)
    if proc.returncode:
        raise RuntimeError("download of %s exited %s" % (repo, proc.returncode))
    return rec


class DownloadStopped(Exception):
    def __init__(self, msg, rec):
        super().__init__(msg)
        self.rec = rec


def cmd_download_child(a):
    spec = read_json(os.path.join(a.dir, ".msokc_patterns.json"))
    if not isinstance(spec.get("revision"), str) or not COMMIT_SHA.fullmatch(spec["revision"]):
        raise ValueError("download child requires an immutable commit SHA")
    _, _, snapshot_download = hub()
    snapshot_download(spec["repo"], local_dir=a.dir, allow_patterns=spec["patterns"] or None,
                      max_workers=spec["workers"], token=token(), revision=spec["revision"])
    return 0


def small_files(sizes):
    keep = [f for f, s in sizes.items() if not f.endswith(".safetensors") and s <= SMALL_FILE_MAX]
    big = [f for f, s in sizes.items() if not f.endswith(".safetensors") and s > SMALL_FILE_MAX]
    return sorted(keep), sorted(big)


def fetch_small(hf_hub_download, repo, names, local_dir, revision=None):
    revision = pinned_revision(repo, revision)
    for n in names:
        hf_hub_download(repo, n, local_dir=local_dir, token=token(), revision=revision)


def cmd_plan(a, write=True):
    api, hf_hub_download, _ = hub()
    rev, sizes = listing(api, a.repo, getattr(a, "revision", None))
    tdir = os.path.join(a.out, "target")
    pin_destination(tdir, a.repo, rev)
    small = [x for x in (INDEX, "config.json", "hf_quant_config.json") if x in sizes]
    fetch_small(hf_hub_download, a.repo, small, tdir, revision=rev)
    index = read_json(os.path.join(tdir, INDEX))
    cfg = read_json(os.path.join(tdir, "config.json"))
    hq = os.path.join(tdir, "hf_quant_config.json")
    plan = plan_from(index, cfg, a.layers, a.cap, read_json(hq) if os.path.exists(hq) else None, sizes)
    plan.update(repo=a.repo, revision=rev)
    tc = text_config_of(cfg)
    say("layer_types: %s" % tc.get("layer_types"))
    say("mlp_layer_types: %s" % tc.get("mlp_layer_types"))
    say("quant excludes: %s" % plan["quant_excludes"])
    say("cut to %d layers (asked %d, cap %d), full attention inside: %s; kinds %s" % (
        plan["layers"], a.layers, a.cap, plan["has_full_attention"], plan["kinds_cut"]))
    say("keep %d of %d shards, %.1f of %.1f GB; tensors %s" % (
        len(plan["keep"]), len(plan["keep"]) + plan["drop_count"], plan["keep_bytes"] / 1e9,
        plan["all_bytes"] / 1e9, plan["tensors"]))
    say("name census: %s" % json.dumps(plan["census"])[:1500])
    if write:
        write_json(os.path.join(a.out, "model.json"), {"plan": plan})
    return plan, sizes, index, cfg


def cmd_fetch(a):
    t_all = time.time()
    api, hf_hub_download, _ = hub()
    rec_path = os.path.join(a.out, "model.json")
    plan, sizes, index, cfg = cmd_plan(a, write=False)
    drev, dsizes = listing(api, a.draft_repo, getattr(a, "draft_revision", None))
    record = {"plan": plan, "status": "fetching", "drafter_repo": a.draft_repo, "drafter_revision": drev}
    write_json(rec_path, record)
    if not plan["has_full_attention"] and not a.allow_no_full:
        record["status"] = "no full-attention layer within the cap"
        write_json(rec_path, record)
        return 5
    tdir, ddir = os.path.join(a.out, "target"), os.path.join(a.out, "drafter")
    pin_destination(ddir, a.draft_repo, drev)
    small, big = small_files(sizes)
    record["small_files"], record["left_out"] = small, big
    need = plan["keep_bytes"] + sum(sizes[f] for f in small)
    try:
        record["target_download"] = download(a.repo, tdir, plan["keep"] + small, need, a.guard_s, a.max_s,
                                             a.workers, poll=a.poll, revision=plan["revision"])
        say("target: %s" % json.dumps({k: v for k, v in record["target_download"].items() if k != "samples"}))
        record["drafter_download"] = download(a.draft_repo, ddir, [], sum(dsizes.values()), a.guard_s,
                                              a.max_s, a.workers, poll=a.poll, revision=drev)
        say("drafter: %s" % json.dumps({k: v for k, v in record["drafter_download"].items() if k != "samples"}))
    except DownloadStopped as e:
        record.update(status="download stopped: %s" % e, stopped=e.rec)
        write_json(rec_path, record)
        say(record["status"])
        return 6
    # sizes against the listing
    bad = [f for f in plan["keep"] + small
           if not os.path.exists(os.path.join(tdir, f)) or os.path.getsize(os.path.join(tdir, f)) != sizes[f]]
    record["size_mismatches"] = bad[:20]
    # the lab configs
    # Invalidate checkpoint provenance before the first local rewrite, including if it crashes.
    mark_cut_destination(tdir)
    mark_cut_destination(ddir)
    shutil.copy(os.path.join(tdir, "config.json"), os.path.join(tdir, "config.orig.json"))
    cut, keys = cut_target_config(cfg, plan["layers"])
    write_json(os.path.join(tdir, "config.json"), cut)
    shutil.copy(os.path.join(tdir, INDEX), os.path.join(tdir, INDEX + ".orig"))
    write_json(os.path.join(tdir, INDEX), filtered_index(index, plan["keep"]))
    dcfg = read_json(os.path.join(ddir, "config.json"))
    shutil.copy(os.path.join(ddir, "config.json"), os.path.join(ddir, "config.orig.json"))
    dcut, change = cut_drafter_config(dcfg, plan["full_layers"], plan["layers"])
    write_json(os.path.join(ddir, "config.json"), dcut)
    record.update(status="ok" if not bad else "size mismatch", target_dir=tdir, drafter_dir=ddir,
                  per_layer_keys_cut=keys, drafter_change=change, seconds=round(time.time() - t_all, 1),
                  drafter_config_keys=sorted(dcfg.keys()),
                  drafter_dflash_config=dcfg.get("dflash_config"))
    write_json(rec_path, record)
    say("lab configs written: %d layers, cut keys %s, drafter %s" % (plan["layers"], keys, change))
    return 0 if not bad else 7


SMALL_DONE = ".msokc_small_done"  # written into target/ when every small file (config, tokenizer, index) is in


def cmd_fetch_full(a):
    """The whole model, unchanged (--full): the small files first (marker SMALL_DONE, so a tokenizer-sized trace can
    be built while the shards come), then every safetensors file, then the drafter. No config or index is rewritten.
    Rule: the weights stay the checkpoint's own bytes, so each file's size is checked against the Hub's listing."""
    t_all = time.time()
    api, hf_hub_download, _ = hub()
    rec_path = os.path.join(a.out, "model.json")
    tdir, ddir = os.path.join(a.out, "target"), os.path.join(a.out, "drafter")
    os.makedirs(tdir, exist_ok=True)
    rev, sizes = listing(api, a.repo, getattr(a, "revision", None))
    drev, dsizes = listing(api, a.draft_repo, getattr(a, "draft_revision", None))
    pin_destination(tdir, a.repo, rev)
    pin_destination(ddir, a.draft_repo, drev)
    small, left_out = small_files(sizes)
    weights = sorted(f for f in sizes if f.endswith(".safetensors"))
    record = {"full": True, "status": "fetching", "repo": a.repo, "revision": rev,
              "drafter_repo": a.draft_repo, "drafter_revision": drev, "weights_files": len(weights),
              "weights_bytes": sum(sizes[f] for f in weights), "small_files": len(small), "left_out": left_out}
    write_json(rec_path, record)
    say("full fetch: %d weight files, %.1f GB, %d small files" % (len(weights), record["weights_bytes"] / 1e9, len(small)))
    fetch_small(hf_hub_download, a.repo, small, tdir, revision=rev)
    open(os.path.join(tdir, SMALL_DONE), "w").close()
    say("small files in")
    index = read_json(os.path.join(tdir, INDEX))
    cfg = read_json(os.path.join(tdir, "config.json"))
    hq = os.path.join(tdir, "hf_quant_config.json")
    total = int(text_config_of(cfg)["num_hidden_layers"])
    plan = plan_from(index, cfg, total, total, read_json(hq) if os.path.exists(hq) else None, sizes)
    plan.update(repo=a.repo, revision=rev)
    record["plan"] = plan
    try:
        record["target_download"] = download(a.repo, tdir, ["*.safetensors"], record["weights_bytes"], a.guard_s,
                                             a.max_s, a.workers, poll=a.poll, revision=rev)
        say("target: %s" % json.dumps({k: v for k, v in record["target_download"].items() if k != "samples"}))
        record["drafter_download"] = download(a.draft_repo, ddir, [], sum(dsizes.values()), a.guard_s,
                                              a.max_s, a.workers, poll=a.poll, revision=drev)
        say("drafter: %s" % json.dumps({k: v for k, v in record["drafter_download"].items() if k != "samples"}))
    except DownloadStopped as e:
        record.update(status="download stopped: %s" % e, stopped=e.rec)
        write_json(rec_path, record)
        say(record["status"])
        return 6
    bad = [f for f in weights + small
           if not os.path.exists(os.path.join(tdir, f)) or os.path.getsize(os.path.join(tdir, f)) != sizes[f]]
    record["size_mismatches"] = bad[:20]
    record.update(status="ok" if not bad else "size mismatch", target_dir=tdir, drafter_dir=ddir,
                  seconds=round(time.time() - t_all, 1))
    write_json(rec_path, record)
    say("full fetch %s in %.0f s" % (record["status"], record["seconds"]))
    return 0 if not bad else 7


def cmd_headers(a):
    """Every tensor's dtype and shape (safetensors headers, read by range requests) and the small files."""
    api, hf_hub_download, _ = hub()
    rev, sizes = listing(api, a.repo, getattr(a, "revision", None))
    sdir = os.path.join(a.out, "small")
    pin_destination(sdir, a.repo, rev)
    meta = api.get_safetensors_metadata(a.repo, token=token(), revision=rev)
    tensors = {}
    for fname, fm in meta.files_metadata.items():
        for tname, ti in fm.tensors.items():
            tensors[tname] = [fname, ti.dtype, list(ti.shape)]
    os.makedirs(a.out, exist_ok=True)
    import gzip
    with gzip.open(os.path.join(a.out, "headers.json.gz"), "wt") as f:
        json.dump({"repo": a.repo, "revision": rev, "sizes": sizes, "tensors": tensors}, f)
    small, _ = small_files(sizes)
    fetch_small(hf_hub_download, a.repo, small, sdir, revision=rev)
    say("headers: %d tensors in %d files; %d small files in %s" % (len(tensors), len(meta.files_metadata),
                                                                     len(small), sdir))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "fetch"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--layers", type=int, default=8)
        p.add_argument("--cap", type=int, default=12)
        p.add_argument("--repo", default=MODEL_REPO)
        p.add_argument("--draft-repo", default=DRAFT_REPO)
        p.add_argument("--revision", "--target-revision", dest="revision",
                       help="target commit/tag/branch; resolve once to an immutable commit before fetching")
        p.add_argument("--draft-revision", help="drafter commit/tag/branch; resolve once before fetching")
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--guard-s", type=float, default=60.0, help="judge the rate after this many seconds")
        p.add_argument("--max-s", type=float, help="stop a fetch the rate projects past this many seconds")
        p.add_argument("--allow-no-full", action="store_true")
        if name == "fetch":
            p.add_argument("--full", action="store_true", help="the whole model, no cut and no config change (Session B)")
        p.add_argument("--poll", type=float, default=5.0, help=argparse.SUPPRESS)
    p = sub.add_parser("headers")
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default=MODEL_REPO)
    p.add_argument("--revision", "--target-revision", dest="revision",
                   help="target commit/tag/branch; resolve once before reading headers or files")
    p = sub.add_parser("_download")
    p.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        os.makedirs(a.out, exist_ok=True)
        cmd_plan(a)
        return 0
    if a.cmd == "fetch":
        os.makedirs(a.out, exist_ok=True)
        return cmd_fetch_full(a) if a.full else cmd_fetch(a)
    if a.cmd == "headers":
        return cmd_headers(a)
    return cmd_download_child(a)


if __name__ == "__main__":
    sys.exit(main())
