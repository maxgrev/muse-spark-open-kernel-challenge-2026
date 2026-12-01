#!/usr/bin/env python3
# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
"""List credit and licence lines that the diet dropped (round 3, Nov 16). Run on a tool worktree whose HEAD~1 is the stack before the diet:

    python3 serving/tools/check_credits.py /home/user/wt/mj_J2d_... [REV_BEFORE REV_AFTER]      (default HEAD~1 HEAD)

A line counts when it names a person, repository, commit, licence or the words Idea, upstream, derived, Portions, Submitted by. It is
reported when the stripped line is not in the same file after the diet. Exit 1 if any is. The tool's own notice counter does not know
the word "Idea" (it let a ZhimaoL credit go); this script does."""
import re
import subprocess
import sys

CR = re.compile(r"github\.com|commit [0-9a-f]{7,}|\b[0-9a-f]{10}\b|ZhimaoL|gauravjain|Jain|vjeux|alygg|rohanarun|keell0renz|bet4|Fernandes|"
                r"Matsvei|\bIdea\b|upstream|ring-buddy|SGLang #|#\d{4,}|\bMIT\b|Apache|Copyright|Licen[sc]e|SPDX|Portions|Submitted by|"
                r"Modified by|Changed by|[Dd]erived|attribution|credit", re.I)


def show(wt, rev, f):
    p = subprocess.run(["git", "-C", wt, "show", "%s:%s" % (rev, f)], capture_output=True, text=True)
    return p.stdout.split("\n") if p.returncode == 0 else []


def main(argv):
    wt = argv[1]
    a, b = (argv[2], argv[3]) if len(argv) > 3 else ("HEAD~1", "HEAD")
    files = subprocess.run(["git", "-C", wt, "diff", "--name-only", a, b], capture_output=True, text=True).stdout.split()
    n = 0
    for f in files:
        after = set(x.strip() for x in show(wt, b, f))
        for i, line in enumerate(show(wt, a, f)):
            s = line.strip()
            if re.match(r"(#|//|/\*|\*|\"\"\")", s) or "#" in s or "//" in s:
                if CR.search(s) and s not in after:
                    n += 1
                    print("%s:%d: %s" % (f.split("/")[-1], i + 1, s[:160]))
    print("credit lines that differ:", n)
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
