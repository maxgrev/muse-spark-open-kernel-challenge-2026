#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""Take part P28 out of a tree (lane M4B, Nov 19): the exact inverse of P28's commit 314ab227f9 (in /home/user/wt/p28),
matched on code anchors so it applies to the comment-cut trees (OPTd, PTd, PTdD3Y and their M4 joints). Each anchor must
occur exactly once; on any miss nothing is written. `os` stays imported in grouped_moe.py (D3Y and M4 read it).

    python3 serving/tools/p28_revert.py TREE [--check]
"""
import os
import re
import sys

MS = "python/sglang/srt/layers/muse_spark/"
CU = [
    (r"// Modified by team maxgrev, Nov 18 2026 \(part P28\)[^\n]*\n// when its rows fit[^\n]*\n", ""),
    (r"#ifndef OKC_P28\n#define OKC_P28 1\n#endif\n", ""),
    (r"// P28: the second 128 rows[^\n]*\n(//[^\n]*\n)?#define RS_S40 [^\n]*\n#define RS_S48 [^\n]*\n#define RS_S56 [^\n]*\n"
     r"#define RS_O40 [^\n]*\n#define RS_MMA\(NN, ACC, AB, P, \.\.\.\) \\\n[^\n]*\\\n[^\n]*\\\n[^\n]*\\\n  }\n"
     r"RS_MMA\(80, [^\n]*\nRS_MMA\(96, [^\n]*\nRS_MMA\(112, [^\n]*\n", ""),
    (r"  if constexpr \(N == 80\) mma_rs_80\(d, a0, a1, a2, a3, desc, sd\);\n  else if constexpr \(N == 96\) mma_rs_96\(d, a0, a1, a2, a3, desc, sd\);\n"
     r"  else if constexpr \(N == 112\) mma_rs_112\(d, a0, a1, a2, a3, desc, sd\);\n  else mma_rs_128\(d, a0, a1, a2, a3, desc, sd\);\n",
     "  mma_rs_128(d, a0, a1, a2, a3, desc, sd);\n"),
    (r"template <int MODE, int VMASK, int OPT, int NM2 = 128>\n", "template <int MODE, int VMASK, int OPT>\n"),
    (r"keepf\(acc0\[i\]\); if \(i < NM2 / 2\) keepf\(acc1\[i\]\); }", "keepf(acc0[i]); keepf(acc1[i]); }"),
    (r"mma_rs<NM2>\(acc1,", "mma_rs<128>(acc1,"),
    (r"#pragma unroll\n  for \(int i = NM2 / 2; i < NA; \+\+i\) acc1\[i\] = 0\.f;\n", ""),
    (r"      const int n = args\.plan\[4 \* \(idx / NHS\) \+ 2\] - 128;[^\n]*\n      if \(OKC_P28 && n <= 80\)[^\n]*\n"
     r"      else if \(OKC_P28 && n <= 96\)[^\n]*\n      else if \(OKC_P28 && n <= 112\)[^\n]*\n      else (run_task_big<MODE, VMASK, OPT>\(cx, idx, s, ph\);\n)",
     r"      \1"),
]
PY = [
    (r"# Modified by team maxgrev, Nov 18 2026 \(part P28\)[^\n]*\n", ""),
    (r"P28 = os\.environ\.get\(\"MSOKC_P28\", \"1\"\) != \"0\"[^\n]*\n", ""),
    (r', "-DOKC_P28=%d" % int\(P28\)\]', "]"),
]


def apply(src, edits, name):
    for pat, rep in edits:
        ms = list(re.finditer(pat, src))
        if len(ms) != 1:
            raise SystemExit("%s: pattern %r found %d times" % (name, pat[:70], len(ms)))
        src = src[:ms[0].start()] + ms[0].expand(rep) + src[ms[0].end():]
    if "P28" in src or "NM2" in src:
        raise SystemExit("%s: P28 text left after the revert" % name)
    return src


def main():
    tree, check = sys.argv[1], "--check" in sys.argv
    out = {}
    for f, edits in (("muse_spark_grouped_moe.cu", CU), ("muse_spark_grouped_moe.py", PY)):
        p = os.path.join(tree, MS, f)
        out[p] = apply(open(p).read(), edits, f)
    if not check:
        for p, s in out.items():
            open(p, "w").write(s)
    print("P28 revert %s: %s" % ("would apply" if check else "applied", ", ".join(sorted(os.path.basename(p) for p in out))))


if __name__ == "__main__":
    main()
