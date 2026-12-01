#!/usr/bin/env python3
"""Experiment database.

The source of truth is an append-only JSONL file, one record per attempt, so
git diffs show each new line. Queries build an SQLite index in memory from
that file each time. Nothing edits old lines.

Commands (file default: experiments.jsonl beside this script):
  add [FILE]        add a record from a JSON file or stdin (an object or a list)
  list              all records, one line each
  show ID           the full record
  query             filter with --lane --verdict --text --since --until
  best              best kept record per lane and overall
  failed            one line per dropped or broken idea, for agent briefs

For "best", explicit scores take precedence over throughput-only records:
tokens/s and dimensionless scores cannot be compared as numbers. Within each
kind higher is better. Only verdict "keep" counts. Throughput-only comparisons
still require matching workloads; this command cannot establish that match.
"""
import argparse
import datetime
import fcntl
import json
import os
import sqlite3
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "experiments.jsonl")
VERDICTS = ("keep", "drop", "broken")
LOADS = ("c1", "c4", "c16", "c32")
METRIC_KEYS = ("tokens_per_s_per_gpu", "tokens_per_s_per_user", "ttft_p50",
               "ttft_p90", "agreement", "requests")
FIELDS = ("id", "time", "lane", "description", "patch_sha256", "parent",
          "git_commit", "node", "metrics", "noise", "verdict", "notes", "score")


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_all(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError as e:
                    raise ValueError("%s line %d: %s" % (path, n, e))
    return out


def validate(rec):
    if not rec.get("lane"):
        raise ValueError("record needs a lane")
    if rec.get("verdict") not in VERDICTS:
        raise ValueError("verdict must be one of %s" % ", ".join(VERDICTS))
    if not rec.get("description"):
        raise ValueError("record needs a description")
    m = rec.get("metrics", {})
    if not isinstance(m, dict):
        raise ValueError("metrics must be an object keyed by c1, c4, c16, c32")
    for k, v in m.items():
        if k not in LOADS:
            raise ValueError("unknown load %r in metrics" % k)
        if not isinstance(v, dict):
            raise ValueError("metrics.%s must be an object" % k)
        for mk in v:
            if mk not in METRIC_KEYS and not isinstance(v[mk], (int, float, type(None), str)):
                raise ValueError("bad metric %s.%s" % (k, mk))


def add_records(path, recs):
    """Append records under a file lock. Return the list of ids added."""
    ids = []
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        existing = []
        for line in f:
            line = line.strip()
            if line:
                existing.append(json.loads(line))
        have = {r["id"] for r in existing}
        top = 0
        for i in have:
            if i[:1] == "E" and i[1:].isdigit():
                top = max(top, int(i[1:]))
        for rec in recs:
            rec = dict(rec)
            validate(rec)
            if not rec.get("id"):
                top += 1
                rec["id"] = "E%04d" % top
            if rec["id"] in have:
                raise ValueError("id %s already exists" % rec["id"])
            rec.setdefault("time", now())
            have.add(rec["id"])
            f.seek(0, 2)
            f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
            ids.append(rec["id"])
        f.flush()
    return ids


def load_metrics(rec):
    """Read load blocks without rewriting old records with flat diagnostic fields.

    E0084-E0086 bypassed add_records and put summary values under metrics.
    Preserve those values in the raw record, but never treat them as load data.
    New writes still reject them through validate().
    """
    for load, values in (rec.get("metrics") or {}).items():
        if load in LOADS:
            if not isinstance(values, dict):
                raise ValueError("metrics.%s must be an object" % load)
            yield load, values


def score_of(rec):
    if rec.get("score") is not None:
        return float(rec["score"])
    vals = [v.get("tokens_per_s_per_gpu") for _, v in load_metrics(rec)]
    vals = [x for x in vals if isinstance(x, (int, float))]
    return sum(vals) / len(vals) if vals else None


def build_index(recs):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE experiments (id TEXT PRIMARY KEY, time TEXT, lane TEXT,
        description TEXT, patch_sha256 TEXT, parent TEXT, git_commit TEXT, node TEXT,
        verdict TEXT, notes TEXT, score REAL, raw TEXT)""")
    db.execute("""CREATE TABLE metrics (exp_id TEXT, load TEXT, tokens_per_s_per_gpu REAL,
        tokens_per_s_per_user REAL, ttft_p50 REAL, ttft_p90 REAL, agreement REAL,
        requests INTEGER)""")
    for r in recs:
        db.execute("INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
            r["id"], r.get("time"), r.get("lane"), r.get("description"),
            r.get("patch_sha256"), r.get("parent"), r.get("git_commit"), r.get("node"),
            r.get("verdict"), r.get("notes"), score_of(r), json.dumps(r, sort_keys=True)))
        for load, m in load_metrics(r):
            db.execute("INSERT INTO metrics VALUES (?,?,?,?,?,?,?,?)", (
                r["id"], load, *[m.get(k) for k in METRIC_KEYS]))
    return db


def query(recs, lane=None, verdict=None, text=None, since=None, until=None):
    db = build_index(recs)
    where, args = [], []
    if lane:
        where.append("lane = ?"); args.append(lane)
    if verdict:
        where.append("verdict = ?"); args.append(verdict)
    if text:
        where.append("(description LIKE ? OR notes LIKE ? OR id LIKE ?)")
        args += ["%" + text + "%"] * 3
    if since:
        where.append("time >= ?"); args.append(since)
    if until:
        where.append("time < ?"); args.append(until)
    sql = "SELECT raw FROM experiments" + (" WHERE " + " AND ".join(where) if where else "")
    return [json.loads(r["raw"]) for r in db.execute(sql + " ORDER BY time, id", args)]


def best(recs):
    """Return (overall best record or None, {lane: best record}) among kept records."""
    lanes, overall = {}, None
    def rank(record):
        return record.get("score") is not None, score_of(record)

    for r in recs:
        s = score_of(r)
        if r.get("verdict") != "keep" or s is None:
            continue
        if r["lane"] not in lanes or rank(r) > rank(lanes[r["lane"]]):
            lanes[r["lane"]] = r
        if overall is None or rank(r) > rank(overall):
            overall = r
    return overall, lanes


def one_line(r):
    s = score_of(r)
    metric = "score=%.2f" % s if r.get("score") is not None else (
        "mean_tok/s/GPU=%.2f" % s if s is not None else "score=-")
    return "%s  %s  %-10s %-6s %s  %s" % (
        r["id"], (r.get("time") or "")[:16], r.get("lane"), r.get("verdict"),
        metric, r.get("description"))


def failed_lines(recs):
    out = []
    for r in recs:
        if r.get("verdict") in ("drop", "broken"):
            note = " ".join((r.get("notes") or "").split())
            out.append("[%s] %s (%s, %s)%s" % (
                r["lane"], r["description"], r["id"], r["verdict"],
                ": " + note if note else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--file", default=DEFAULT, help="JSONL file (default %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("add"); p.add_argument("json_file", nargs="?")
    sub.add_parser("list")
    p = sub.add_parser("show"); p.add_argument("id")
    p = sub.add_parser("query")
    p.add_argument("--lane"); p.add_argument("--verdict", choices=VERDICTS)
    p.add_argument("--text"); p.add_argument("--since", help="UTC, e.g. 2026-11-10")
    p.add_argument("--until", help="UTC, exclusive")
    sub.add_parser("best")
    sub.add_parser("failed")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "add":
            src = open(a.json_file) if a.json_file else sys.stdin
            data = json.load(src)
            ids = add_records(a.file, data if isinstance(data, list) else [data])
            print("added " + " ".join(ids))
            return 0
        recs = read_all(a.file)
        if a.cmd == "list":
            for r in recs: print(one_line(r))
        elif a.cmd == "show":
            hit = [r for r in recs if r["id"] == a.id]
            if not hit:
                print("no record " + a.id, file=sys.stderr); return 1
            print(json.dumps(hit[0], indent=2, sort_keys=True))
        elif a.cmd == "query":
            for r in query(recs, a.lane, a.verdict, a.text, a.since, a.until):
                print(one_line(r))
        elif a.cmd == "best":
            overall, lanes = best(recs)
            if overall is None:
                print("no kept records"); return 0
            print("overall: " + one_line(overall))
            for lane in sorted(lanes):
                print("lane %s: %s" % (lane, one_line(lanes[lane])))
        elif a.cmd == "failed":
            for line in failed_lines(recs): print(line)
        return 0
    except (OSError, ValueError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
