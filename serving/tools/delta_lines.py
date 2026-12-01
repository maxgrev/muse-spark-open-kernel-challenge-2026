#!/usr/bin/env python3
"""For a delta diff and a tree: list the delta's added code lines that the tree's file does not hold (as a whole
stripped line, comments after '  #' ignored). A hand merge that drops a line shows here."""
import re, sys, os
delta, tree = sys.argv[1], sys.argv[2]
cur = None; missing = {}; total = 0
def norm(l):
    l = l.strip()
    l = re.sub(r"\s+#.*$", "", l) if not l.startswith("#") else l
    return l
cache = {}
def lines_of(path):
    if path not in cache:
        try:
            cache[path] = {norm(x) for x in open(os.path.join(tree, path), errors='replace')}
        except OSError:
            cache[path] = None
    return cache[path]
indoc = False
for raw in open(delta, errors='replace'):
    if raw.startswith('+++ b/'):
        cur = raw[6:].strip(); indoc = False; continue
    if raw.startswith('+++') or raw.startswith('---') or not raw.startswith('+') or cur is None:
        continue
    l = raw[1:].rstrip('\n'); s = l.strip()
    if cur.endswith('.py'):
        q = s.count('"""') + s.count("'''")
        if indoc:
            if q % 2 == 1: indoc = False
            continue
        if q % 2 == 1:
            indoc = True; continue
        if not s or s.startswith('#') or (q >= 2 and s.startswith(('"""', "'''"))):
            continue
    else:
        if not s or s.startswith('//'):
            continue
    total += 1
    have = lines_of(cur)
    if have is None:
        missing.setdefault(cur + ' (FILE MISSING)', []).append(s); continue
    if norm(l) not in have:
        missing.setdefault(cur, []).append(s)
n = sum(len(v) for v in missing.values())
print('%s: %d added code lines, %d not found in the tree' % (os.path.basename(delta), total, n))
for f, v in missing.items():
    print('  ' + f + ': ' + str(len(v)))
    for s in v[:int(sys.argv[3]) if len(sys.argv) > 3 else 6]:
        print('      ' + s[:150])
