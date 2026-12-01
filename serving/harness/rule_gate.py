#!/usr/bin/env python3
"""Rule gate: check a unified diff against the live Serving Track rules.

Usage: python3 rule_gate.py PATCH.diff [--offline] [--rules-file FILE]
Exit 0 if the patch passes, 1 if it fails, 2 on a usage or read error.
The rules come from the public JSON at the URL below. If the fetch fails,
the script reads rules_cache.json beside it and says so.
"""
import argparse
import json
import os
import re
import sys
import urllib.request

URL = "https://openkernelchallenge.dev/api/v1/serving"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "rules_cache.json")

HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
GITLINE = re.compile(r"^diff --git a/(.*) b/(.*)$")
BAD_HEADERS = ("rename from", "rename to", "copy from", "copy to",
               "similarity index", "dissimilarity index")
B64_RUN = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")
HEX_RUN = re.compile(r"(?:[0-9a-fA-F]{2}){100,}")
ESC_RUN = re.compile(r"(?:\\x[0-9a-fA-F]{2}){40,}")
DECODE_CALLS = re.compile(
    r"\b(?:b64decode|b32decode|b16decode|b85decode|a85decode|decodebytes|"
    r"standard_b64decode|urlsafe_b64decode)\s*\("
    r"|\b(?:zlib|lzma|bz2|gzip)\s*\.\s*(?:decompress|open|decompressobj)\b"
    r"|\bmarshal\s*\.\s*loads\b"
    r"|\bcodecs\s*\.\s*decode\s*\("
    r"|^\s*(?:import|from)\s+(?:zlib|lzma|bz2)\b"
    r"|\bbytes\s*\.\s*fromhex\s*\(")


def load_rules(offline=False, rules_file=None, url=URL, cache=CACHE, timeout=15):
    """Return (rules dict, text saying which source was used)."""
    if rules_file:
        with open(rules_file) as f:
            return json.load(f)["rules"], "file " + rules_file
    if not offline:
        try:
            # The site refuses Python's default client name; send our own, as tools/okc_api.py does.
            request = urllib.request.Request(url, headers={"User-Agent": "msokc-rule-gate/1"})
            with urllib.request.urlopen(request, timeout=timeout) as r:
                rules = json.load(r)["rules"]
            try:
                with open(cache, "w") as f:
                    json.dump({"rules": rules}, f, indent=2, sort_keys=True)
                    f.write("\n")
            except OSError:
                pass
            return rules, "live " + url
        except Exception as e:  # network, proxy, bad JSON
            why = "live fetch failed: %s" % e
    else:
        why = "offline requested"
    with open(cache) as f:
        rules = json.load(f)["rules"]
    return rules, "CACHE %s (%s)" % (cache, why)


def path_problem(path, rules):
    if path == "/dev/null":
        return None
    if path.startswith("/") or ".." in path.split("/"):
        return "unsafe path %r" % path
    if not path.startswith(rules["allowed_prefix"]):
        return "path %r is outside %s" % (path, rules["allowed_prefix"])
    for p in rules["forbidden_prefixes"]:
        if path.startswith(p):
            return "path %r is inside forbidden %s" % (path, p)
    if not any(path.endswith(s) for s in rules["allowed_suffixes"]):
        return "suffix of %r is not allowed" % path
    return None


def encoded_problem(line):
    """Return a reason if an added line looks like encoded or packed code."""
    for m in B64_RUN.finditer(line):
        s = m.group(0)
        if any(c.isdigit() for c in s) and any(c.isupper() for c in s) \
                and any(c.islower() for c in s):
            return "long base64-like run (%d chars)" % len(s)
    if HEX_RUN.search(line):
        return "long hex run"
    if ESC_RUN.search(line):
        return "long run of \\x escapes"
    m = DECODE_CALLS.search(line)
    if m:
        return "decode or decompress call: %r" % m.group(0).strip()
    return None


def check_diff(data, rules):
    """data is bytes. Return a list of (file, line_no, message)."""
    fails = []
    cur = "(patch)"

    def fail(n, msg):
        fails.append((cur, n, msg))

    if len(data) > rules["max_patch_bytes"]:
        fail(0, "patch is %d bytes, limit %d" % (len(data), rules["max_patch_bytes"]))
    text = data.decode("utf-8", errors="replace")
    lines = text.split("\n")
    maxc = rules["max_line_chars"]
    words = rules["forbidden_words"]
    old_left = new_left = 0
    seen_file = False
    new_file = None  # (line number, added lines) for a file the patch creates

    def end_file():
        # the rules ban empty new files (Nov 11)
        if new_file is not None and new_file[1] == 0:
            fail(new_file[0], "empty new file")

    for n, line in enumerate(lines, 1):
        in_hunk = old_left > 0 or new_left > 0
        for w in words:
            if w in line:
                if in_hunk and line[:1] in (" ", ""):
                    # Stock SGLang itself holds some forbidden words (at 297e54fd, "SIMULATE" in 16
                    # files); a hunk near them carries the word in its context lines.
                    fail(n, "forbidden word %r in a context line; regenerate the diff with less "
                            "context (git diff -U1) or move the change" % w)
                elif in_hunk and line[:1] == "-":
                    fail(n, "forbidden word %r in a removed line" % w)
                else:
                    fail(n, "forbidden word %r" % w)
        if in_hunk:
            c = line[:1]
            if c == "+":
                new_left -= 1
                if new_file is not None:
                    new_file = (new_file[0], new_file[1] + 1)
                body = line[1:]
                if len(body) > maxc:
                    fail(n, "added line has %d chars, limit %d" % (len(body), maxc))
                why = encoded_problem(body)
                if why:
                    fail(n, why)
                continue
            if c == "-":
                old_left -= 1
                continue
            if c == " " or line == "":
                old_left -= 1
                new_left -= 1
                continue
            if c == "\\":
                continue
            old_left = new_left = 0  # hunk ended early; read as a header
        m = GITLINE.match(line)
        if m:
            end_file()
            new_file = None
            seen_file = True
            a, b = m.group(1), m.group(2)
            cur = b
            for p in {a, b}:
                why = path_problem(p, rules)
                if why:
                    fail(n, why)
            if a != b:
                fail(n, "rename or path change: %s -> %s" % (a, b))
            continue
        if line.startswith(BAD_HEADERS):
            fail(n, "rename or copy: " + line)
        elif line.startswith(("old mode", "new mode")):
            fail(n, "mode change: " + line)
        elif line.startswith(("new file mode", "deleted file mode")):
            if line.split()[-1] != "100644":
                fail(n, "file mode not 100644 (no symlinks or executables): " + line)
            if line.startswith("new file mode"):
                new_file = (n, 0)
        elif line.startswith("GIT binary patch") or line.startswith("Binary files"):
            fail(n, "binary patch")
        elif line.startswith(("--- ", "+++ ")):
            p = line[4:].split("\t")[0]
            if p.startswith(("a/", "b/")):
                p = p[2:]
            why = path_problem(p, rules)
            if why:
                fail(n, why)
        else:
            h = HUNK.match(line)
            if h:
                old_left = int(h.group(1)) if h.group(1) is not None else 1
                new_left = int(h.group(2)) if h.group(2) is not None else 1
    end_file()
    if not seen_file:
        fail(0, "no 'diff --git' header found: not a git unified diff")
    seen, out = set(), []
    for f in fails:  # a path problem shows in three header lines: report it once
        key = (f[0], f[2])
        if not f[2].startswith(("path", "suffix", "unsafe")) or key not in seen:
            seen.add(key)
            out.append(f)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("patch")
    ap.add_argument("--offline", action="store_true", help="use the cached rules")
    ap.add_argument("--rules-file", help="read rules from this JSON file")
    a = ap.parse_args(argv)
    try:
        with open(a.patch, "rb") as f:
            data = f.read()
        rules, source = load_rules(a.offline, a.rules_file)
    except (OSError, ValueError, KeyError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    print("rules source: " + source)
    fails = check_diff(data, rules)
    for f, n, msg in fails:
        print("FAIL %s:%d: %s" % (f, n, msg))
    print("%s %s (%d bytes, %d problems)" % (
        "FAIL" if fails else "PASS", a.patch, len(data), len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
