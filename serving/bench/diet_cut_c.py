#!/usr/bin/env python3
"""Diet step a for the five added .cu files (Nov 16): drop explanatory comments, keep notices and statements about rounding.

usage: diet_cut_c.py <tree> [--trail N]
Per file: (1) header paragraphs named in HEADER_CUTS (first marker line .. last marker line, plus the bare `//` line before the first);
(2) every stand-alone `//` comment block below line HEADER_LINES unless it matches KEEP; (3) trailing `// ...` after code longer
than N characters (default 60) unless it matches KEEP. Code is never touched: serving/bench/diet_proof.py shows the token streams are equal.
"""
import re, sys, os

MS = "python/sglang/srt/layers/muse_spark/"
KEEP = re.compile(r"FP32|FP16|BF16 arith|precision|lossless|E4M3|Copyright|License|SPDX|Modified|Changed by|Submitted|Portions|Apache|MIT|"
                  r"round|accumulat|REP-SPLIT|stock|Marlin|FA3|only queries|atomic|bit-?wise|order of")
HEADER_CUTS = {
    "muse_spark_decode_moe.cu": [("// One persistent CTA per SM", "//   4. after a grid barrier")],
    "muse_spark_verify_attn.cu": [("// VA2 (Nov 13)", "// groups before it exits."), ("// Work split.", "// the page-table entries of each tile")],
    "muse_spark_grouped_moe.cu": [("// Routed experts for the prefill layer", "// Device primitives:")],
}
HEADER_LINES = {"muse_spark_decode_moe.cu": 40, "muse_spark_verify_attn.cu": 40, "muse_spark_grouped_moe.cu": 30,
                "muse_spark_router.cu": 30, "muse_spark_small_gemm.cu": 30}
FULL = re.compile(r"^\s*//")


def cut(name, text, trail):
    L = text.split("\n")
    for a, b in HEADER_CUTS.get(name, []):
        # Nov 16 (round 14): a header already rewritten (marker absent) is skipped, not an error; diet_proof still checks the result.
        i = next((k for k, l in enumerate(L) if l.startswith(a)), None)
        if i is None:
            continue
        j = next(k for k in range(i, len(L)) if L[k].startswith(b))
        # extend over the comment lines that follow the last marker line, up to a bare `//` line
        while j + 1 < len(L) and FULL.match(L[j + 1]) and L[j + 1].strip() != "//" and not L[j + 1].startswith("// Numerics"):
            j += 1
        if L[i - 1].strip() == "//":
            i -= 1
        del L[i:j + 1]
    out, i, hl = [], 0, HEADER_LINES[name]
    while i < len(L):
        if FULL.match(L[i]) and i >= hl:
            j = i
            while j < len(L) and FULL.match(L[j]):
                j += 1
            blk = "\n".join(L[i:j])
            if KEEP.search(blk):
                out += L[i:j]
            i = j
            continue
        l = L[i]
        if i >= hl and "//" in l and not FULL.match(l):
            m = re.search(r"\s+//\s.*$", l)
            if m and '"' not in l[m.start():] and len(m.group(0).strip()) > trail and not KEEP.search(m.group(0)):
                l = l[:m.start()]
        out.append(l)
        i += 1
    return "\n".join(out)


if __name__ == "__main__":
    tree = sys.argv[1]
    trail = int(sys.argv[sys.argv.index("--trail") + 1]) if "--trail" in sys.argv else 60
    tot = 0
    for name in HEADER_LINES:
        p = os.path.join(tree, MS + name)
        s = open(p).read()
        t = cut(name, s, trail)
        open(p, "w").write(t)
        print(f"{name}: {len(s)} -> {len(t)} ({len(s) - len(t)} bytes)")
        tot += len(s) - len(t)
    print("total", tot)
