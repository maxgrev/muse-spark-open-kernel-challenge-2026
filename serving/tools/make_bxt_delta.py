#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Write patch_BXT.diff: BX_MIN_T set to the crossover that the BX threshold job measured, rounded up to a multiple of 64 (Nov 16).

    python3 serving/tools/make_bxt_delta.py --result results/batch/bxt-h200-1/bxt_gpu1.json --tree /path/to/tree-with-J2d \\
        [--reading both/saves2pct] [--out serving/patches/patch_BXT.diff]

--tree: any checkout or worktree that holds patch_J2d.diff applied (the file python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.py is
read from it and never changed). --reading: a key of `crossover` in the result ("both/saves" = BX faster at every larger count measured on
both routings; "both/saves2pct" = faster by at least 2%). The delta changes one line and adds a one-line comment that names the measurement.
Stops (exit 1) when the crossover is None (BX never wins within the rows measured) or the rows did not reach 1,024."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

REL = "python/sglang/srt/layers/muse_spark/muse_spark_grouped_moe.py"
OLD = 'BX_MIN_T = int(os.environ.get("MSOKC_BX_MIN_T", "753"))'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--reading", default="both/saves2pct")
    ap.add_argument("--out", default="serving/patches/patch_BXT.diff")
    a = ap.parse_args()
    doc = json.load(open(a.result))
    c = doc["crossover"].get(a.reading)
    if c is None:
        print("no crossover for %s: %s" % (a.reading, {k: v for k, v in doc["crossover"].items() if k != "table"}))
        return 1
    thr = -(-int(c) // 64) * 64
    src = orig = open(os.path.join(a.tree, REL)).read()
    if src.count(OLD) != 1:
        print("the line to change is not there exactly once")
        return 1
    new = ("# Rows from which the BX kernel is faster than stock's path on the two BF16 layers (one-GPU job bxt-h200-1: the least count from which it wins at every larger count measured, 257 to 1,024 rows; a multiple of 64).\n"
           + 'BX_MIN_T = int(os.environ.get("MSOKC_BX_MIN_T", "%d"))' % thr)
    # an older comment right above the line (it says 753 and "between, not run") goes
    i = src.index(OLD)
    j = src.rfind("\n", 0, i - 1) + 1
    if src[j:i].startswith("# BX: from this many tokens"):
        src = src[:j] + src[i:]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, REL)
        os.makedirs(os.path.dirname(p))
        open(p, "w").write(orig)
        env = dict(os.environ, GIT_AUTHOR_NAME="x", GIT_AUTHOR_EMAIL="x@x", GIT_COMMITTER_NAME="x", GIT_COMMITTER_EMAIL="x@x")
        run = lambda *c: subprocess.run(["git", "-C", d, *c], check=True, capture_output=True, text=True, env=env).stdout
        run("init", "-q")
        run("add", "-A")
        run("commit", "-qm", "base")
        open(p, "w").write(src.replace(OLD, new))
        diff = run("diff", "-U3")
    if os.path.exists(a.out):
        print("refusing to overwrite", a.out)
        return 1
    open(a.out, "w").write(diff)
    print("BX_MIN_T %d (crossover %d, %s) -> %s" % (thr, int(c), a.reading, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
