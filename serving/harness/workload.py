#!/usr/bin/env python3
"""Write a synthetic stand-in workload of agentic coding conversations.

This is NOT the judge's data. It only has a similar shape: a long system
prompt with tool descriptions, then turns that each add code and tool output,
so the context grows by thousands of tokens per turn. Replace it when we have
better data. Text is made from random words and code-like snippets; size is
set in characters at about 4 characters per token, so token counts are rough.

  python3 workload.py --out convs.json --seed 1 --conversations 8 \\
      --turns 12 --system-tokens 6000 --turn-tokens 3000

Output: {"meta": {...}, "conversations": [{"system": "...", "turns": ["..."]}]}
The same seed gives the same file.
"""
import argparse
import json
import random
import sys

CHARS_PER_TOKEN = 4
WORDS = ("cache index buffer stream parse token queue shard batch layer kernel "
         "config handler router session client server socket retry timeout "
         "metric report result state update merge split filter sort load save "
         "path file line block chunk frame header body field value key").split()
TOOLS = [("read_file", "Read a file from the repository. Args: path, start_line, end_line."),
         ("edit_file", "Replace text in a file. Args: path, old_text, new_text."),
         ("run_shell", "Run a shell command in the sandbox and return its output. Args: command."),
         ("grep", "Search the repository for a pattern. Args: pattern, path."),
         ("list_dir", "List a directory. Args: path."),
         ("run_tests", "Run the test suite or one test file. Args: target.")]


def name(rng, parts=2):
    return "_".join(rng.choice(WORDS) for _ in range(parts))


def code_block(rng, target):
    out = []
    while sum(map(len, out)) < target:
        f, a, b = name(rng), name(rng, 1), name(rng, 1)
        out.append("def %s(%s, %s=None):\n    \"\"\"%s the %s.\"\"\"\n    if %s is None:\n"
                   "        %s = %s_default()\n    for item in %s:\n        %s.append(%s(item))\n"
                   "    return %s\n\n" % (f, a, b, rng.choice(WORDS).title(), name(rng), b, b,
                                          name(rng), a, b, name(rng), b))
    return "".join(out)


def tool_output(rng, target):
    out = []
    while sum(map(len, out)) < target:
        kind = rng.random()
        if kind < 0.4:
            out.append("src/%s/%s.py:%d: %s\n" % (name(rng, 1), name(rng, 1),
                                                 rng.randint(1, 900), name(rng, 3)))
        elif kind < 0.7:
            out.append("test_%s.py::test_%s %s\n" % (name(rng, 1), name(rng),
                                                    rng.choice(["PASSED", "PASSED", "FAILED"])))
        else:
            out.append("    %s = %s(%s)  # %s\n" % (name(rng), name(rng), name(rng, 1), name(rng, 3)))
    return "".join(out)


def system_prompt(rng, target):
    head = "You are a coding agent working in a repository. Use the tools below.\n\nTools:\n"
    for t, d in TOOLS:
        head += "- %s: %s\n" % (t, d)
    head += "\nRules:\n"
    while len(head) < target:
        head += "- When you %s the %s, check the %s first, then %s.\n" % (
            rng.choice(WORDS), name(rng), name(rng), name(rng, 3))
    return head[:target]


def build(seed, conversations, turns, system_tokens, turn_tokens):
    rng = random.Random(seed)
    convs = []
    for i in range(conversations):
        sys_text = system_prompt(rng, system_tokens * CHARS_PER_TOKEN)
        task = "Task %d: fix the %s in %s and add a test.\n" % (i, name(rng), name(rng))
        out = []
        for t in range(turns):
            size = int(turn_tokens * CHARS_PER_TOKEN * rng.uniform(0.6, 1.4))
            code = code_block(rng, size // 2)
            text = ("%sTool result (read_file):\n%s\nTool result (run_tests):\n%s"
                    % (task if t == 0 else "", code, tool_output(rng, size - len(code))))
            out.append(text)
        convs.append({"system": sys_text, "turns": out})
    return convs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--conversations", type=int, default=8)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--system-tokens", type=int, default=6000)
    ap.add_argument("--turn-tokens", type=int, default=3000)
    a = ap.parse_args(argv)
    convs = build(a.seed, a.conversations, a.turns, a.system_tokens, a.turn_tokens)
    meta = {"note": "synthetic stand-in, not the judge's data", "seed": a.seed,
            "chars_per_token_guess": CHARS_PER_TOKEN,
            "approx_final_context_tokens": a.system_tokens + a.turns * (a.turn_tokens + 220)}
    with open(a.out, "w") as f:
        json.dump({"meta": meta, "conversations": convs}, f)
    print("wrote %d conversations to %s (about %d tokens at the last turn)" % (
        len(convs), a.out, meta["approx_final_context_tokens"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
