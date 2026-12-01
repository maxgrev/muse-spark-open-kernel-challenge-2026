#!/usr/bin/env python3
"""ctok_equal.py OLD NEW : are two files equal once comments, docstrings and layout are gone, with C source read as C?

OLD may be REV:path (read with `git show REV:path` from the repo in env var AST_EQUAL_REPO), as in ast_equal.py.
.cu .cuh .h .c .cpp : the two files must give the same C token stream (see below).
.py : docstrings are dropped, then the two ASTs must be equal node for node, except string constants. A string
      constant that differs must be C source (it holds a preprocessor line or a C keyword) and the two strings must give
      the same C token stream. A differing constant inside an f-string or a '+' concatenation is refused (a token
      could be split between the parts). Docstrings and constants that do not differ never reach the C check.
C token stream: (1) backslash-newline lines are joined (so a // comment ends at the first newline that has no backslash);
  (2) comments go; a comment counts as one space; (3) string and character literals stay whole (escapes, u8/u/U/L
  prefixes, R"d(...)d" raw strings); numbers are pp-numbers; punctuators are matched longest first; (4) a preprocessor
  directive (first token of a line is #) ends with an end-of-directive token, so a directive stays on its own line;
  inside a directive each token also carries "a space or comment came before it" (stringizing and the
  object-like / function-like split of #define read it); outside directives layout is dropped.
Refused (exit 2): __LINE__ anywhere, a #line directive, an unterminated literal or comment.
Exit 0 equal, 1 not equal, 2 refused. Prints one line per file with the first difference.
"""
import ast, os, re, subprocess, sys


class Refuse(Exception):
    pass


PUNCT = sorted("""<<= >>= ... -> ++ -- << >> <= >= == != && || *= /= %= += -= &= ^= |= ## :: <<< >>>
+ - * / % & | ^ ~ ! = < > ? : ; , . ( ) [ ] { } #""".split(), key=len, reverse=True)
PNUM = re.compile(r"\.?[0-9](?:[eEpP][+-]|[A-Za-z0-9_.']|)*")
IDENT = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
STRPFX = re.compile(r'(?:u8|u|U|L)?R"([^()\\ \t\v\f\n]{0,16})\(')


def ctokens(src):
    s = src.replace("\r\n", "\n").replace("\\\n", "")
    i, n = 0, len(s)
    toks, bol, ws, in_dir = [], True, False, False   # bol: only whitespace/comments so far on this logical line
    def emit(t):
        nonlocal bol, ws, in_dir
        if bol and t == "#":
            in_dir = True
        bol = False
        toks.append((t, ws) if in_dir else (t,))
        ws = False
    while i < n:
        c = s[i]
        if c == "\n":
            if in_dir:
                toks.append(("<EOD>",))
            bol, ws, in_dir = True, False, False
            i += 1
        elif c in " \t\v\f":
            ws = True; i += 1
        elif s.startswith("//", i):
            j = s.find("\n", i); i = n if j < 0 else j; ws = True
        elif s.startswith("/*", i):
            j = s.find("*/", i + 2)
            if j < 0: raise Refuse("unterminated comment")
            i = j + 2; ws = True
        else:
            m = STRPFX.match(s, i)
            if m:
                end = s.find(")" + m.group(1) + '"', m.end())
                if end < 0: raise Refuse("unterminated raw string")
                j = end + len(m.group(1)) + 2; emit(s[i:j]); i = j; continue
            m = re.compile(r"(?:u8|u|U|L)?(\"|')").match(s, i)
            if m:
                q = m.group(1); j = m.end()
                while True:
                    if j >= n or s[j] == "\n": raise Refuse("unterminated literal")
                    if s[j] == "\\": j += 2; continue
                    if s[j] == q: j += 1; break
                    j += 1
                emit(s[i:j]); i = j; continue
            m = PNUM.match(s, i) if (c.isdigit() or (c == "." and i + 1 < n and s[i + 1].isdigit())) else None
            if m: emit(m.group()); i = m.end(); continue
            m = IDENT.match(s, i)
            if m:
                if m.group() == "__LINE__": raise Refuse("__LINE__")
                emit(m.group()); i = m.end(); continue
            for p in PUNCT:
                if s.startswith(p, i):
                    emit(p); i += len(p); break
            else:
                emit(c); i += 1
    if in_dir: toks.append(("<EOD>",))
    for k in range(len(toks) - 1):
        if toks[k][0] == "#" and len(toks[k]) == 2 and toks[k + 1][0] == "line": raise Refuse("#line")
    return toks


def looks_c(t):
    return bool(re.search(r"^\s*#\s*(include|define|if|ifdef|ifndef|pragma)\b|\b(__global__|__device__|constexpr|static_assert|typedef|struct)\b", t, re.M))


def strip_doc(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) and isinstance(b[0].value.value, str):
                n.body = b[1:] or [ast.Pass()]
    return tree


def cmp(a, b, parent, diffs, path):
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, ast.AST):
        if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value != b.value:
            if isinstance(parent, (ast.JoinedStr, ast.BinOp, ast.FormattedValue)):
                return f"{path}: differing string inside {type(parent).__name__} (refused)"
            diffs.append((a.value, b.value, getattr(a, "lineno", 0))); return None
        for f in a._fields:
            r = cmp(getattr(a, f, None), getattr(b, f, None), a, diffs, f"{path}.{f}")
            if r: return r
        return None
    if isinstance(a, list):
        if len(a) != len(b): return f"{path}: length {len(a)} vs {len(b)}"
        for k, (x, y) in enumerate(zip(a, b)):
            r = cmp(x, y, parent, diffs, f"{path}[{k}]")
            if r: return r
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def read(p):
    if ":" in p and not os.path.exists(p):
        rev, path = p.split(":", 1)
        return subprocess.run(["git", "-C", os.environ.get("AST_EQUAL_REPO", "."), "show", f"{rev}:{path}"], capture_output=True, text=True, check=True).stdout
    return open(p).read()


def first_diff(x, y):
    for k, (p, q) in enumerate(zip(x, y)):
        if p != q: return f"token {k}: {p} vs {q}"
    return f"length {len(x)} vs {len(y)}"


def main(old, new):
    a, b = read(old), read(new)
    if new.endswith((".cu", ".cuh", ".h", ".c", ".cpp")):
        x, y = ctokens(a), ctokens(b)
        return (0, f"EQUAL {len(x)} C tokens") if x == y else (1, "DIFF " + first_diff(x, y))
    ta, tb = strip_doc(ast.parse(a)), strip_doc(ast.parse(b))
    diffs = []
    r = cmp(ta, tb, None, diffs, "mod")
    if r: return 1, "DIFF " + r
    for u, v, ln in diffs:
        if not looks_c(u) and not looks_c(v): return 2, f"REFUSED string at line {ln} differs and is not C"
        x, y = ctokens(u), ctokens(v)
        if x != y: return 1, f"DIFF string at line {ln}: " + first_diff(x, y)
    return 0, f"EQUAL (AST) + {len(diffs)} differing C strings equal"


if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    try:
        code, msg = main(sys.argv[1], sys.argv[2])
    except Refuse as e:
        code, msg = 2, f"REFUSED {e}"
    print(msg); sys.exit(code)
