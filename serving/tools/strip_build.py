#!/usr/bin/env python3
"""Cut a CUDA source with many build switches down to the code one build compiles.

    python3 serving/tools/strip_build.py SRC.cu OUT.cu -DOKC_WGS=1 -DOKC_B4FIN=1 ...

It runs the C preprocessor in directives-only mode (gcc -E -fdirectives-only), which settles every #if, #ifdef,
#ifndef, #elif and #else for the given defines and the source's own #define defaults, but expands no macro in the
code, so the result stays readable. #include lines are kept as written (hidden from the preprocessor, then put
back); -ffreestanding keeps glibc's stdc-predef.h out, and the compiler's own predefined macros are dropped. Used
for the decode-kernel port: the kernel track's expert source (muse_decode_layer/pub/work_ag34/ag43.py,
MOE_CUDA_SRC) carries dozens of switches, and a readable patch carries only the code its builds use.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

MARK = "__STRIP_BUILD_INCLUDE__"


def strip(source: str, defines) -> str:
    hidden = re.sub(r"(?m)^(\s*)#\s*include\b", r"\1" + MARK, source)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "in.cu")
        src.write_text(hidden)
        gcc = ["gcc", "-E", "-ffreestanding", "-x", "c++"]
        out = subprocess.run(gcc + ["-P", "-fdirectives-only", *defines, str(src)], capture_output=True, text=True)
        if out.returncode:
            raise SystemExit("gcc failed:\n" + out.stderr[:2000])
        builtin = subprocess.run(gcc + ["-dM", "/dev/null"], capture_output=True, text=True).stdout
    known = set(builtin.splitlines())
    lines = [l for l in out.stdout.splitlines() if l not in known]
    text = "\n".join(lines) + "\n"
    return re.sub(r"(?m)^(\s*)" + MARK, r"\1#include", text)


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    src, dst, defines = Path(argv[1]), Path(argv[2]), argv[3:]
    if any(not d.startswith("-D") for d in defines):
        raise SystemExit("only -DNAME[=VALUE] arguments after the two paths")
    text = strip(src.read_text(), defines)
    dst.write_text(text)
    print("%s: %d lines -> %s: %d lines" % (src, src.read_text().count("\n"), dst, text.count("\n")))


if __name__ == "__main__":
    main(sys.argv)
