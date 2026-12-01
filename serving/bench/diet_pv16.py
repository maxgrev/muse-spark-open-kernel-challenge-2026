#!/usr/bin/env python3
"""Diet step: remove the VA_PV16 (FP16 P.V) option from muse_spark_verify_attn.cu. The server's build has VA_PV16 = 0.

usage: diet_pv16.py <path to muse_spark_verify_attn.cu>   (rewrites it in place)
Resolves every `#if VA_PV16` / `#if !VA_PV16` ... `#endif` for the value 0, drops the `#ifndef VA_PV16` default block, turns
`VA_PV16 ? a : b` into b, and deletes the helpers only that path called: f16x2, e4m3x2_to_f16x2, wg_n64h, lds16, sts16.
"""
import re, sys

p = sys.argv[1]
L = open(p).read().split("\n")
out, stack = [], []           # stack: True when the current branch of a VA_PV16 conditional is live
for l in L:
    s = l.strip()
    if re.match(r"#if\s+VA_PV16\b", s):
        stack.append(("pv", False)); continue
    if re.match(r"#if\s+!\s*VA_PV16\b", s):
        stack.append(("pv", True)); continue
    if s.startswith("#if"):
        stack.append(("other", True)); out.append(l); continue
    if s.startswith("#else") and stack and stack[-1][0] == "pv":
        stack[-1] = ("pv", not stack[-1][1]); continue
    if s.startswith("#endif"):
        kind, _ = stack.pop()
        if kind == "other":
            out.append(l)
        continue
    if all(live for _, live in stack):
        out.append(l)
L = out
# the default block `#ifndef VA_PV16 ... #endif` was an "other" conditional: remove it by its first line
i = next(k for k, l in enumerate(L) if l.strip() == "#ifndef VA_PV16")
j = next(k for k in range(i, len(L)) if L[k].strip() == "#endif")
del L[i:j + 1]
L = [l.replace("VA_PV16 ? TT * HD * 2 : 2 * VTB", "2 * VTB") for l in L]
for name in ("f16x2", "e4m3x2_to_f16x2", "wg_n64h", "lds16", "sts16"):
    i = next(k for k, l in enumerate(L) if re.search(r"__device__ __forceinline__ [\w ]+\b%s\(" % name, l))
    if i > 0 and L[i - 1].lstrip().startswith("template") is False and L[i - 1].startswith("// VA_PV16"):
        i -= 1
    if L[i].lstrip().startswith("template") is False and i > 0 and L[i - 1].startswith("// VA_PV16"):
        i -= 1
    # a template line is part of the header of wg_n64h: it is the same line here
    j = i
    while not (L[j] == "}" or (j == i and L[j].rstrip().endswith("}"))):
        j += 1
    if j == i and not L[j].rstrip().endswith("}"):
        raise SystemExit("no end for " + name)
    del L[i:j + 1]
text = "\n".join(L)
rest = [n for n in ("VA_PV16", "f16x2", "e4m3x2_to_f16x2", "wg_n64h", "lds16", "sts16") if re.search(r"\b%s\b" % n, re.sub(r"//.*", "", text))]
print("code references left:", rest)
open(p, "w").write(text)
