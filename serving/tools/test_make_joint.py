#!/usr/bin/env python3
"""Tests of serving/tools/make_joint.py on a toy repository (no GPU, no SGLang tree, no network).

    python3 serving/tools/test_make_joint.py

Toy repo: a.py and b.py. Toy deltas are made with git diff on copies. Covered: two deltas that stack; a delta that needs --3way
(plain apply fails, the output still applies plain); two that conflict (exit 2, the message names the file and the hunk); the diet's
proof catching a planted code change (direct, and through main); the full diet on a toy (comment cut, proof passes); the size limit;
the refusal to overwrite; the lab file. Scratch folders are never deleted.
"""
import io
import warnings
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_joint as mj  # noqa: E402

warnings.simplefilter("ignore", ResourceWarning)
ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")


def rd(p, mode="r"):
    with open(p, mode) as f:
        return f.read()


def wr(p, s):
    with open(p, "w") as f:
        f.write(s)


def sh(cwd, *cmd):
    r = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True)
    assert r.returncode == 0, (cmd, r.stderr)
    return r.stdout


A = "".join("line%d of a\n" % i for i in range(1, 13))
B = "# Copyright 2026 team maxgrev. Licensed under the Apache License\nimport os\n\n\ndef f():\n    return 1\n"


class Toy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="mj_toy_")
        cls.repo = os.path.join(cls.root, "repo")
        os.makedirs(cls.repo)
        sh(cls.repo, "git", "init", "-q")
        wr(os.path.join(cls.repo, "a.py"), A)
        wr(os.path.join(cls.repo, "b.py"), B)
        sh(cls.repo, "git", "add", "-A")
        sh(cls.repo, "git", "commit", "-q", "-m", "base")
        cls.rev = sh(cls.repo, "git", "rev-parse", "HEAD").strip()

    def make_delta(self, name, edits, new_files=None):
        """A diff against the toy base: edits {file: new text}, new_files {file: text}."""
        w = os.path.join(self.root, "w_" + name)
        sh(self.root, "git", "-C", self.repo, "worktree", "add", "-q", "--detach", w, self.rev)
        for f, t in (edits or {}).items():
            wr(os.path.join(w, f), t)
        for f, t in (new_files or {}).items():
            wr(os.path.join(w, f), t)
        sh(w, "git", "add", "-A")
        d = os.path.join(self.root, name + ".diff")
        wr(d, sh(w, "git", "diff", "--cached", "-U3"))
        return d

    def run_tool(self, name, base, deltas, extra=(), out=None):
        out = out or os.path.join(self.root, "out_" + name)
        argv = ["--base", base, "--name", name, "--sglang", self.repo, "--rev", self.rev, "--wt-root", os.path.join(self.root, "wt"),
                "--tmp-dir", self.root, "--out-dir", out, "--no-gate", "--tests", "skip", "--diet", "none"] + list(extra)
        for d in deltas:
            argv += ["--delta", d]
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = mj.main(argv)
        return code, buf.getvalue(), out

    def lines(self, n_edit, text):
        L = A.splitlines(True)
        for i, t in n_edit.items():
            L[i - 1] = t + "\n"
        return "".join(L)

    # base: a new file, so every later delta stacks on something
    def base(self):
        if not hasattr(self, "_base"):
            Toy._base = self.make_delta("base", None, {"c.py": "# Copyright 2026 team maxgrev. Licensed under the Apache License\nX = 1\nZ = 0\n# explain a thing\nY = 2\n"})
        return Toy._base

    def test_two_deltas_stack(self):
        d1 = self.make_delta("s1", {"a.py": self.lines({2: "line2 changed"}, A)})
        d2 = self.make_delta("s2", {"b.py": B.replace("return 1", "return 2")})
        code, out, od = self.run_tool("S", self.base(), [d1, d2])
        self.assertEqual(code, 0, out)
        j = json.load(open(os.path.join(od, "patch_S.json")))
        data = rd(os.path.join(od, "patch_S.diff"), "rb")
        self.assertEqual(j["bytes"], len(data))
        self.assertEqual(j["sha256"], mj.sha256(data))
        self.assertEqual(j["room"], mj.LIMIT - len(data))
        self.assertEqual([d["how"] for d in j["deltas"]], ["plain"] * 3)
        self.assertTrue(j["apply_check"]["tree_equals_built"])
        self.assertEqual(sorted(f["path"] for f in j["files"]), ["a.py", "b.py", "c.py"])
        # the output applies with plain git apply on the clean rev and gives the stacked files
        w = os.path.join(self.root, "chk_S")
        sh(self.root, "git", "-C", self.repo, "worktree", "add", "-q", "--detach", w, self.rev)
        sh(w, "git", "apply", os.path.join(od, "patch_S.diff"))
        self.assertIn("line2 changed", rd(os.path.join(w, "a.py")))
        self.assertIn("return 2", rd(os.path.join(w, "b.py")))
        self.assertIn("X = 1", rd(os.path.join(w, "c.py")))

    def test_needs_3way(self):
        # d1 edits line 3; d2 edits line 6 with three lines of context that include line 3: plain apply fails, --3way merges
        d1 = self.make_delta("w1", {"a.py": self.lines({3: "line3 changed"}, A)})
        d2 = self.make_delta("w2", {"a.py": self.lines({6: "line6 changed"}, A)})
        code, out, od = self.run_tool("W", self.base(), [d1, d2])
        self.assertEqual(code, 0, out)
        self.assertIn("does NOT apply with plain", out)
        j = json.load(open(os.path.join(od, "patch_W.json")))
        self.assertEqual([d["how"] for d in j["deltas"]], ["plain", "plain", "3way"])
        self.assertTrue(j["apply_check"]["tree_equals_built"])
        w = os.path.join(self.root, "chk_W")
        sh(self.root, "git", "-C", self.repo, "worktree", "add", "-q", "--detach", w, self.rev)
        sh(w, "git", "apply", os.path.join(od, "patch_W.diff"))  # plain
        txt = rd(os.path.join(w, "a.py"))
        self.assertIn("line3 changed", txt)
        self.assertIn("line6 changed", txt)

    def test_conflict(self):
        d1 = self.make_delta("c1", {"a.py": self.lines({5: "five from one"}, A)})
        d2 = self.make_delta("c2", {"a.py": self.lines({5: "five from two"}, A)})
        code, out, od = self.run_tool("C", self.base(), [d1, d2])
        self.assertEqual(code, 2, out)
        self.assertIn("CONFLICT", out)
        self.assertIn("c2.diff", out)
        self.assertIn("a.py", out)
        self.assertIn("@@ -", out)  # the hunk
        self.assertFalse(os.path.exists(os.path.join(od, "patch_C.diff")))

    def worktree_with_stack(self, name):
        w = os.path.join(self.root, "pw_" + name)
        sh(self.root, "git", "-C", self.repo, "worktree", "add", "-q", "--detach", w, self.rev)
        wr(os.path.join(w, "b.py"), B + "\n\ndef g():\n    \"\"\"doc\"\"\"\n    # a comment\n    return 3\n")
        sh(w, "git", "add", "-A")
        sh(w, "git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "stack")
        return w

    def test_proof_accepts_comment_cut_and_catches_code_change(self):
        w = self.worktree_with_stack("p1")
        pre = sh(w, "git", "rev-parse", "HEAD").strip()
        p = os.path.join(w, "b.py")
        s = rd(p)
        open(p, "w").write(s.replace("    # a comment\n", "").replace('    """doc"""\n', ""))  # a comment and a docstring only
        ok, lines, _ = mj.proof(w, pre, {}, self.root)
        self.assertTrue(ok, "\n".join(lines))
        open(p, "w").write(s.replace("    # a comment\n", "").replace("return 3", "return 4"))  # a planted code change
        ok, lines, _ = mj.proof(w, pre, {}, self.root)
        self.assertFalse(ok)
        self.assertTrue(any("NOT allowed" in l for l in lines), lines)

    def test_proof_catches_a_lost_notice(self):
        w = self.worktree_with_stack("p2")
        pre = sh(w, "git", "rev-parse", "HEAD").strip()
        p = os.path.join(w, "b.py")
        wr(p, rd(p).replace("# Copyright 2026 team maxgrev. Licensed under the Apache License\n", ""))
        ok, lines, stats = mj.proof(w, pre, {}, self.root)
        self.assertFalse(ok)
        self.assertTrue(stats["notice_bad"])

    def test_planted_change_in_the_diet_stops_the_run(self):
        d1 = self.make_delta("f1", {"b.py": B + "\n\ndef g():\n    # note\n    return 3\n"})
        real = mj.run_diet

        def planted(tree, level, rev, log, keep=()):
            ran = real(tree, level, rev, log, keep)
            p = os.path.join(tree, "b.py")
            wr(p, rd(p).replace("return 3", "return 4"))
            return ran

        mj.run_diet = planted
        try:
            code, out, od = self.run_tool("F", self.base(), [d1], extra=["--diet", "full"])
        finally:
            mj.run_diet = real
        self.assertEqual(code, 1, out)
        self.assertIn("proof", out.lower())
        self.assertFalse(os.path.exists(os.path.join(od, "patch_F.diff")))

    def test_full_diet_on_toy_cuts_comments_and_proves(self):
        d1 = self.make_delta("g1", {"b.py": B + "\n\ndef g():\n    # a long explanation of the thing that goes on below here\n    return 3\n"})
        code, out, od = self.run_tool("G", self.base(), [d1], extra=["--diet", "full"])
        self.assertEqual(code, 0, out)
        text = rd(os.path.join(od, "patch_G.diff"))
        self.assertNotIn("explanation", text)
        self.assertNotIn("explain a thing", text)
        self.assertIn("Licensed under the Apache License", text)
        self.assertIn("return 3", text)
        j = json.load(open(os.path.join(od, "patch_G.json")))
        self.assertTrue(j["proof"]["ok"])
        self.assertEqual(j["proof"]["stats"]["bad"], 0)

    def test_size_limit(self):
        d1 = self.make_delta("z1", {"a.py": self.lines({2: "line2 z"}, A)})
        code, out, od = self.run_tool("Z", self.base(), [d1], extra=["--limit", "200"])
        self.assertEqual(code, 1, out)
        self.assertIn("SIZE LIMIT", out)
        self.assertFalse(os.path.exists(os.path.join(od, "patch_Z.diff")))
        self.assertFalse(os.path.exists(os.path.join(od, "patch_Z.json")))

    def test_refuses_to_overwrite_and_dry_run_writes_nothing(self):
        d1 = self.make_delta("o1", {"a.py": self.lines({2: "line2 o"}, A)})
        code, out, od = self.run_tool("O", self.base(), [d1], extra=["--dry-run"])
        self.assertEqual(code, 0, out)
        self.assertIn("DRY RUN", out)
        self.assertFalse(os.path.exists(os.path.join(od, "patch_O.diff")))
        code, out, od = self.run_tool("O", self.base(), [d1])
        self.assertEqual(code, 0, out)
        with self.assertRaises(SystemExit):
            self.run_tool("O", self.base(), [d1], out=od)

    def test_lab_file(self):
        d1 = self.make_delta("l1", {"a.py": self.lines({2: "line2 l"}, A)})
        lab = self.make_delta("lab_only_LL", {"b.py": B.replace("return 1", "return 9")})
        code, out, od = self.run_tool("L", self.base(), [d1], extra=["--lab", lab])
        self.assertEqual(code, 0, out)
        text = rd(os.path.join(od, "lab_only_L_LL.diff"))
        self.assertTrue(text.startswith("# LAB ONLY"))
        self.assertIn("return 9", text)
        main = rd(os.path.join(od, "patch_L.diff"))
        self.assertNotIn("return 9", main)
        w = os.path.join(self.root, "chk_L")
        sh(self.root, "git", "-C", self.repo, "worktree", "add", "-q", "--detach", w, self.rev)
        sh(w, "git", "apply", os.path.join(od, "lab_only_L_LL.diff"))
        self.assertIn("return 9", rd(os.path.join(w, "b.py")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
