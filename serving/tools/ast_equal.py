#!/usr/bin/env python3
"""ast_equal.py OLD NEW : are two source files equal once comments and docstrings are gone?

.py: compare ast.dump of both files with docstrings stripped (comments never reach the AST).
     On a difference, print the functions (qualified names) whose dump differs.
.cu .cuh .h .cpp .c: compare the token streams after comments and whitespace are removed
     (string and char literals stay as tokens).
Exit 0 if equal, 1 if not. "-" as OLD reads git: pass OLD as REV:path to read `git show REV:path`
from the repo in the env var AST_EQUAL_REPO.
"""
import ast, os, re, subprocess, sys


def read(p):
    if ":" in p and not os.path.exists(p):
        rev, path = p.split(":", 1)
        repo = os.environ.get("AST_EQUAL_REPO", ".")
        return subprocess.run(["git", "-C", repo, "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout
    return open(p).read()


def strip_doc(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) and isinstance(b[0].value.value, str):
                n.body = b[1:] or [ast.Pass()]
    return tree


def funcs(tree):
    out = {}

    def walk(n, pre):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = pre + c.name
                out[q] = ast.dump(c)
                walk(c, q + ".")
            else:
                walk(c, pre)
    walk(tree, "")
    return out


def py_equal(a, b):
    ta, tb = strip_doc(ast.parse(a)), strip_doc(ast.parse(b))
    if ast.dump(ta) == ast.dump(tb):
        return True, []
    fa, fb = funcs(ta), funcs(tb)
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    return False, diff or ["<module level>"]


TOK = re.compile(r'''//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|[A-Za-z_]\w*|\d[\w.']*|\s+|.''', re.S)


def c_tokens(s):
    toks = []
    for m in TOK.finditer(s):
        t = m.group(0)
        if t.startswith("//") or t.startswith("/*") or t.isspace():
            continue
        toks.append(t)
    return toks


def c_equal(a, b):
    ta, tb = c_tokens(a), c_tokens(b)
    if ta == tb:
        return True, []
    i = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
    return False, [f"first token difference at #{i}: {ta[i:i+3]} vs {tb[i:i+3]}"]


def main():
    old, new = sys.argv[1], sys.argv[2]
    a, b = read(old), read(new)
    ext = os.path.splitext(new)[1]
    ok, d = py_equal(a, b) if ext == ".py" else c_equal(a, b)
    if ok:
        print(f"EQUAL {new}")
        return 0
    print(f"DIFFER {new}: " + "; ".join(d))
    return 1


if __name__ == "__main__":
    sys.exit(main())
