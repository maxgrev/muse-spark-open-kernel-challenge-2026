#!/usr/bin/env python3
"""Diet step b: cut REPRT's lab histogram check (MSOKC_REPRT_HISTCHECK) from muse_spark_reprt.py and muse_spark_grouped_moe.py.
usage: diet_hist.py <tree>. The default path never ran it (HISTCHECK is off unless the variable is 1)."""
import sys

ms = sys.argv[1] + "/python/sglang/srt/layers/muse_spark/"
p = ms + "muse_spark_reprt.py"
s = open(p).read()
for old, new in (
    (" MSOKC_REPRT_HISTCHECK=1 (lab) compares route histograms across ranks.\n", "\n"),
    ('HISTCHECK = os.environ.get("MSOKC_REPRT_HISTCHECK", "0") == "1"  # lab: compare every rank\'s route histograms with rank 0\'s\n', ""),
    (",\n                                    hcheck=torch.zeros(1, dtype=torch.int64, device=dev) if HISTCHECK else None)", ")"),
    ("        if HISTCHECK:\n            self._histcheck()\n", ""),
):
    assert s.count(old) == 1, old
    s = s.replace(old, new)
a, b = s.index("    def _histcheck(self):"), s.index("    def _arm(self")
s = s[:a] + s[b:]
s = s.replace("makes a failure raise;\n", "makes a failure raise.\n")
open(p, "w").write(s)
p = ms + "muse_spark_grouped_moe.py"
s = open(p).read()
i = s.index('    if getattr(rep, "hcheck", None) is not None:')
j = s.index('    return b["out"]', i)
open(p, "w").write(s[:i] + s[j:])
