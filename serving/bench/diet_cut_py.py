#!/usr/bin/env python3
"""Diet step a for the .py files the stack adds or changes (Nov 16): drop explanatory comments, shorten docstrings.

usage: diet_cut_py.py <tree> <base commit>      (tree = a git worktree whose HEAD holds the untrimmed stack)
Only lines the stack adds are touched (all lines of a new file). Kept: the first three lines of a new file, any comment line with a
notice or a statement about rounding (KEEP), `# noqa`/`# type:`/`# pragma`/`# fmt`/`# pylint` lines. Docstrings: the first paragraph, and
any paragraph that matches KEEP2; a first paragraph over 320 characters ends at its first full sentence line.
Code is not touched: diet_proof.py compares ast.dump with docstrings removed.
"""
import ast, re, subprocess, sys

KEEP = re.compile(r"Copyright|License|SPDX|Modified|Changed by|Submitted|Portions|Apache|MIT|noqa|type:|pragma|fmt:|pylint|"
                  r"FP32|FP16|precision|lossless|E4M3|round|exact|bit-?wise|patch REPRT")
KEEP2 = re.compile(r"FP32|FP16|BF16|precision|lossless|E4M3|round|bit-?wise|MSOKC_[A-Z_]+=|SGLANG_[A-Z_]+=")


def added_lines(tree, base, f):
    out = subprocess.run(["git", "-C", tree, "diff", "-U0", base, "HEAD", "--", f], capture_output=True, text=True).stdout
    new = "new file mode" in out
    s = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        a, n = int(m.group(1)), int(m.group(2) or 1)
        s.update(range(a, a + n))
    return new, s


def shorten_doc(lines):
    """lines: the docstring's source lines (first starts with the opening quotes, last ends with the closing ones)."""
    q = '"""' if '"""' in lines[0] else "'''"
    if len(lines) == 1:
        return lines
    paras, cur = [], []
    for l in lines:
        if l.strip() == "":
            if cur:
                paras.append(cur); cur = []
        else:
            cur.append(l)
    if cur:
        paras.append(cur)
    keep = [paras[0]] + [p for p in paras[1:] if KEEP2.search(" ".join(p))]
    first = keep[0]
    if sum(len(x) for x in first) > 320:
        n, acc = 0, []
        for l in first:
            acc.append(l); n += len(l)
            if l.rstrip().endswith((".", ".%s" % q)) and n > 60:
                break
        keep[0] = acc
    res = []
    for k, p in enumerate(keep):
        if k:
            res.append("")
        res += p
    if not res[-1].rstrip().endswith(q):
        res[-1] = res[-1].rstrip() + q
    elif len(res) == len(lines):
        return lines
    return res


def cut(src, new, elig):
    L = src.split("\n")
    tree = ast.parse(src)
    edits = []  # (start0, end0_exclusive, new_lines)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                a, e = b.lineno, b.end_lineno
                if all((new or k in elig) for k in range(a, e + 1)) and L[a - 1].lstrip().startswith(('"""', "'''", 'r"""')):
                    nl = shorten_doc(L[a - 1:e])
                    if nl != L[a - 1:e]:
                        edits.append((a - 1, e, nl))
    # comment lines: only whole-line comments (full-line blocks) and long trailing ones, found with tokenize
    import tokenize, io
    drop = set()
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for t in toks:
        if t.type != tokenize.COMMENT:
            continue
        r = t.start[0]
        if not (new or r in elig) or (new and r <= 3) or KEEP.search(t.string):
            continue
        line = L[r - 1]
        if line.lstrip().startswith("#"):
            drop.add(r - 1)
        elif len(t.string) > 60:
            edits.append((r - 1, r, [line[:t.start[1]].rstrip()]))
    inside = set()
    for a, e, _ in edits:
        inside.update(range(a, e))
    out, i = [], 0
    edits.sort()
    em = {a: (e, nl) for a, e, nl in edits}
    while i < len(L):
        if i in em:
            e, nl = em[i]
            out += nl; i = e; continue
        if i in drop and i not in inside:
            i += 1; continue
        out.append(L[i]); i += 1
    return "\n".join(out)


if __name__ == "__main__":
    tree, base = sys.argv[1], sys.argv[2]
    files = subprocess.run(["git", "-C", tree, "diff", "--name-only", base, "HEAD"], capture_output=True, text=True).stdout.split()
    tot = 0
    for f in files:
        if not f.endswith(".py"):
            continue
        new, elig = added_lines(tree, base, f)
        p = tree + "/" + f
        s = open(p).read()
        t = cut(s, new, elig)
        if t != s:
            open(p, "w").write(t)
            print(f"{len(s) - len(t):6d}  {f}")
            tot += len(s) - len(t)
    print("total", tot)
