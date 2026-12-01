#!/usr/bin/env python3
"""Diet proof (Nov 16): two trees must differ only in comments, docstrings and listed dead lab code.

usage: diet_proof.py <untrimmed tree> <trimmed tree> [--list-allowed FILE]
  .cu .cuh .h .cpp .c : token stream with comments removed, whitespace ignored.
  .py                 : ast.dump with docstrings removed (comments never reach the AST).
Every other changed file must be byte equal. Prints one line per file and a summary; exit 1 if a file differs
and is not in the allowed list (a JSON map: path -> reason).
"""
import ast, json, os, re, subprocess, sys

C_EXT = (".cu", ".cuh", ".h", ".cpp", ".c", ".hpp")


def strip_c(src):
    """Return src with // and /* */ comments removed (strings and char literals kept)."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1]); i = j + 1
        elif src.startswith("//", i):
            j = i
            while j < n and src[j] != "\n":
                j += 2 if (src[j] == "\\" and j + 1 < n) else 1  # a backslash continues a // comment
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(" "); i = j
        else:
            out.append(c); i += 1
    return "".join(out)


TOK = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*|\d[\w.]*|\S')


def c_tokens(src):
    # preprocessor lines keep their newline meaning: mark line ends that follow a '#' directive line
    toks = []
    for line in strip_c(src).split("\n"):
        t = TOK.findall(line)
        if t and t[0] == "#":
            t.append("<EOL>")
        toks += t
    return toks


class Undoc(ast.NodeTransformer):
    def _strip(self, node):
        self.generic_visit(node)
        b = node.body
        if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant) \
                and isinstance(b[0].value.value, str):
            node.body = b[1:] or [ast.Pass()]
        return node
    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _strip


def py_dump(src):
    return ast.dump(Undoc().visit(ast.parse(src)))


CPP_FILES = ("muse_spark_verify_attn.cu",)  # VA_PV16 removed from the trimmed file: compared after the preprocessor, server defines
PV16_DEAD = ("f16x2", "e4m3x2_to_f16x2", "wg_n64h", "lds16", "sts16")


def cpp_tokens(path, defines=()):
    """Token stream of the preprocessed file: `gcc -E` with empty stand-ins for the CUDA headers, comments dropped by cpp."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for h in ("cuda.h", "cuda_bf16.h", "cuda_runtime.h", "stdint.h", "type_traits", "algorithm"):
            open(os.path.join(d, h), "w").close()
        r = subprocess.run(["gcc", "-E", "-P", "-x", "c++", "-std=c++17", "-nostdinc", "-I", d, *defines, path],
                           capture_output=True, text=True, check=True)
    return [t for t in TOK.findall(r.stdout)]


def drop_pv16(toks):
    """The untrimmed side, for the build with VA_PV16 = 0: delete the five helpers only the FP16 path called (named, brace-matched,
    with a `template < int ACC >` head) and fold the constant ternary `0 ? TT * HD * 2 : 2 * VTB` to `2 * VTB`."""
    t = list(toks)
    for name in PV16_DEAD:
        i = next(k for k in range(len(t) - 1) if t[k] == name and t[k + 1] == "(" and t[k - 1] in ("u32", "uint4", "void") or False)
        a = i
        while t[a] != "__device__":
            a -= 1
        if t[a - 1] == ">":                      # template < int ACC >
            while t[a] != "template":
                a -= 1
        k = i
        while t[k] != "{":
            k += 1
        depth = 0
        while True:
            depth += t[k] == "{"; depth -= t[k] == "}"
            k += 1
            if depth == 0:
                break
        del t[a:k]
    s = "\x00".join(t).replace("0\x00?\x00TT\x00*\x00HD\x00*\x002\x00:\x002\x00*\x00VTB", "2\x00*\x00VTB")
    return s.split("\x00")


def changed_files(a, b):
    r = subprocess.run(["diff", "-rq", "-x", ".git", "-x", "__pycache__", a, b], capture_output=True, text=True).stdout
    files = set()
    for line in r.splitlines():
        m = re.match(r"Files (.+) and (.+) differ", line)
        if m:
            files.add(os.path.relpath(m.group(1), a))
        m = re.match(r"Only in (.+): (.+)", line)
        if m:
            d = m.group(1)
            root = a if d.startswith(a) else b
            files.add(os.path.relpath(os.path.join(d, m.group(2)), root))
    return sorted(files)


def main():
    a, b = sys.argv[1], sys.argv[2]
    allowed = {}
    if "--list-allowed" in sys.argv:
        allowed = json.load(open(sys.argv[sys.argv.index("--list-allowed") + 1]))
    stats = dict(c_equal=0, py_equal=0, py_differ=0, other=0, bad=0)
    for f in changed_files(a, b):
        pa, pb = os.path.join(a, f), os.path.join(b, f)
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            print("MISSING  ", f); stats["bad"] += 1; continue
        sa, sb = open(pa, encoding="utf-8").read(), open(pb, encoding="utf-8").read()
        if f.endswith(C_EXT):
            if os.path.basename(f) in CPP_FILES:
                ta, tb = drop_pv16(cpp_tokens(pa)), cpp_tokens(pb)
                if ta == tb:
                    print(f"CPP EQUAL {len(ta):7d} tokens  {f}  (preprocessed, VA_PV16 = 0; the FP16 helpers dropped from the untrimmed side)")
                    stats["c_equal"] += 1
                else:
                    k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                    print(f"CPP DIFFERS {f} at token {k}: {ta[k-3:k+4]} vs {tb[k-3:k+4]}"); stats["bad"] += 1
                continue
            ta, tb = c_tokens(sa), c_tokens(sb)
            if ta == tb:
                print(f"C EQUAL   {len(ta):7d} tokens  {f}"); stats["c_equal"] += 1
            else:
                k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                print(f"C DIFFERS {f} at token {k}: {ta[k-3:k+4]} vs {tb[k-3:k+4]}"); stats["bad"] += 1
        elif f.endswith(".py"):
            da, db = py_dump(sa), py_dump(sb)
            if da == db:
                print(f"PY EQUAL   {len(da):8d} chars  {f}"); stats["py_equal"] += 1
            elif f in allowed:
                print(f"PY DIFFERS (allowed: {allowed[f]})  {f}"); stats["py_differ"] += 1
            else:
                print(f"PY DIFFERS (NOT allowed) {f}"); stats["bad"] += 1
        else:
            print(f"OTHER DIFFERS {f}"); stats["other"] += 1; stats["bad"] += 1
    print("SUMMARY", stats)
    sys.exit(1 if stats["bad"] else 0)


if __name__ == "__main__":
    main()
