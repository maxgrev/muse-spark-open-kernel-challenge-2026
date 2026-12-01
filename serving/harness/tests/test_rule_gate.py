import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rule_gate

RULES = {"allowed_prefix": "python/sglang/", "forbidden_prefixes": ["python/sglang/srt/model_loader/"],
         "allowed_suffixes": [".py", ".json", ".cu"], "max_patch_bytes": 5000, "max_line_chars": 100,
         "forbidden_words": ["kc-secret", "SIMULATE"]}


def diff(path="python/sglang/srt/a.py", added=("x = 1",), extra_header="", old=None):
    old = old or path
    body = "".join("+%s\n" % a for a in added)
    return ("diff --git a/%s b/%s\n%sindex 1..2 100644\n--- a/%s\n+++ b/%s\n@@ -1,1 +1,%d @@\n context\n%s"
            % (old, path, extra_header, old, path, 1 + len(added), body)).encode()


def problems(data):
    return [m for _, _, m in rule_gate.check_diff(data, RULES)]


class Gate(unittest.TestCase):
    def test_good(self):
        self.assertEqual(problems(diff()), [])

    def test_paths(self):
        self.assertTrue(any("outside" in m for m in problems(diff("setup.py"))))
        self.assertTrue(any("forbidden" in m for m in problems(diff("python/sglang/srt/model_loader/x.py"))))
        self.assertTrue(any("suffix" in m for m in problems(diff("python/sglang/srt/a.sh"))))
        self.assertTrue(any("unsafe" in m for m in problems(diff("python/sglang/../x.py"))))

    def test_size_and_line(self):
        self.assertTrue(any("bytes" in m for m in problems(diff(added=["y = %d" % i for i in range(1000)]))))
        fails = rule_gate.check_diff(diff(added=["a", "b" * 101]), RULES)
        self.assertEqual([(f, n) for f, n, m in fails if "chars" in m], [("python/sglang/srt/a.py", 8)])

    def test_forbidden_word(self):
        self.assertTrue(any("SIMULATE" in m for m in problems(diff(added=["# SIMULATE"]))))

    def test_empty_new_file_and_symlink(self):
        empty = (b"diff --git a/python/sglang/srt/new.py b/python/sglang/srt/new.py\n"
                 b"new file mode 100644\nindex 0000000..e69de29\n")
        self.assertIn("empty new file", problems(empty))
        full = (b"diff --git a/python/sglang/srt/new.py b/python/sglang/srt/new.py\nnew file mode 100644\n"
                b"index 0000000..1111111\n--- /dev/null\n+++ b/python/sglang/srt/new.py\n@@ -0,0 +1 @@\n+x = 1\n")
        self.assertEqual(problems(full), [])
        self.assertIn("empty new file", problems(empty + full))
        link = full.replace(b"new file mode 100644", b"new file mode 120000")
        self.assertTrue(any("symlink" in m for m in problems(link)))

    def test_forbidden_word_in_context_or_removed_line(self):
        # stock code near a change can carry a forbidden word into the diff's context lines
        data = (b"diff --git a/python/sglang/srt/a.py b/python/sglang/srt/a.py\nindex 1..2 100644\n"
                b"--- a/python/sglang/srt/a.py\n+++ b/python/sglang/srt/a.py\n@@ -1,3 +1,3 @@\n"
                b" if SIMULATE_ACC_LEN > 0:\n-    x = 1\n+    x = 2\n y = 3\n")
        msgs = problems(data)
        self.assertEqual(len(msgs), 1)
        self.assertIn("context line", msgs[0])
        self.assertIn("-U1", msgs[0])
        removed = data.replace(b" if SIMULATE_ACC_LEN > 0:\n-    x = 1", b" z = 0\n-    x = SIMULATE")
        self.assertIn("removed line", problems(removed)[0])

    def test_rename_mode_binary(self):
        self.assertTrue(any("rename" in m for m in problems(diff("python/sglang/b.py", old="python/sglang/a.py"))))
        self.assertTrue(any("mode" in m for m in problems(diff(extra_header="old mode 100644\nnew mode 100755\n"))))
        self.assertTrue(any("mode" in m for m in problems(diff(extra_header="new file mode 120000\n"))))
        self.assertTrue(any("binary" in m for m in problems(diff(extra_header="GIT binary patch\n"))))

    def test_encoded(self):
        b64 = "QUJDREVGR0hJSmtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5QUJDREVGR0hJSmtsbW5vcHFyc3R1dnd4eXowMTIzNDU2Nzg5"
        self.assertTrue(any("base64" in m for m in problems(diff(added=['s = "%s"' % b64]))))
        for code in ("exec(zlib.decompress(x))", "import lzma", "base64.b64decode(s)", "marshal.loads(b)"):
            self.assertTrue(any("decode" in m for m in problems(diff(added=[code]))), code)

    def test_long_plain_identifier_ok(self):
        self.assertEqual(problems(diff(added=["a_" + "b" * 60])), [])

    def test_not_a_diff(self):
        self.assertTrue(problems(b"hello\n"))

    def test_added_triple_plus_line_counted(self):
        # an added line that starts with '++' must be read as content, not a header
        self.assertTrue(any("SIMULATE" in m or "chars" in m for m in problems(diff(added=["++ " + "z" * 120]))))

    def test_cache_fallback(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            cache = os.path.join(d, "c.json")
            json.dump({"rules": RULES}, open(cache, "w"))
            rules, src = rule_gate.load_rules(url="http://127.0.0.1:1/x", cache=cache, timeout=1)
            self.assertEqual(rules, RULES)
            self.assertIn("CACHE", src)

    def test_cli_exit_codes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            rf = os.path.join(d, "r.json"); json.dump({"rules": RULES}, open(rf, "w"))
            good, bad = os.path.join(d, "g.diff"), os.path.join(d, "b.diff")
            open(good, "wb").write(diff()); open(bad, "wb").write(diff("setup.py"))
            self.assertEqual(rule_gate.main([good, "--rules-file", rf]), 0)
            self.assertEqual(rule_gate.main([bad, "--rules-file", rf]), 1)
            self.assertEqual(rule_gate.main([os.path.join(d, "none"), "--rules-file", rf]), 2)


if __name__ == "__main__":
    unittest.main()
