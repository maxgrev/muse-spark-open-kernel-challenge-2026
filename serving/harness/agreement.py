#!/usr/bin/env python3
"""Compare the outputs of two loadgen runs over the same conversations.

  compare A.json B.json
      Exact-match rate per request, and the first position where outputs
      differ (mean, quartiles, histogram), for each load both files share.
  check --stock1 S1.json --stock2 S2.json --candidate C.json
      Compare candidate vs stock (C against S1) with stock vs stock (S1
      against S2). Print whether the candidate agrees "nearly as well".

Requests pair up by (run_conv, turn). Both runs must use the same
conversation file and the same --per-slot. For fair pairing, run the second
file with loadgen --history-from the first, so prompts match.

Position unit: token ids if both runs have them, else characters.
"Nearly as well" is our guess at the judge's test: the candidate's
exact-match rate may fall below the stock baseline by at most --tol
(default 0.05), and its mean agreeing prefix, as a share of the output,
by at most the same amount. The judge's real test is unknown.
"""
import argparse
import json
import sys


def first_diff(a, b):
    """Index of the first difference, or None if equal."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def seq_of(r, use_ids):
    return r["token_ids"] if use_ids else r["text"]


def pair_runs(ra, rb):
    ia = {(r["run_conv"], r["turn"]): r for r in ra if not r.get("error")}
    ib = {(r["run_conv"], r["turn"]): r for r in rb if not r.get("error")}
    return [(ia[k], ib[k]) for k in sorted(ia) if k in ib], len(ia), len(ib)


def quantile(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def compare_load(ra, rb):
    pairs, na, nb = pair_runs(ra, rb)
    use_ids = bool(pairs) and all(a["token_ids"] and b["token_ids"] for a, b in pairs)
    diffs, prefix_share, match = [], [], 0
    for a, b in pairs:
        sa, sb = seq_of(a, use_ids), seq_of(b, use_ids)
        d = first_diff(sa, sb)
        longest = max(len(sa), len(sb)) or 1
        if d is None:
            match += 1
            prefix_share.append(1.0)
        else:
            diffs.append(d)
            prefix_share.append(d / longest)
    n = len(pairs)
    res = {"pairs": n, "unpaired": (na - n) + (nb - n), "unit": "token" if use_ids else "char",
           "exact_match_rate": match / n if n else None, "exact_matches": match,
           "mean_prefix_share": sum(prefix_share) / n if n else None,
           "differing": len(diffs)}
    if diffs:
        res["first_diff_mean"] = sum(diffs) / len(diffs)
        res["first_diff_quartiles"] = [quantile(diffs, q) for q in (0, .25, .5, .75, 1)]
        top = max(max(diffs), 1)
        bins = [0] * 5  # fifths of the longest first-diff position
        for d in diffs:
            bins[min(4, int(5 * d / (top + 1)))] += 1
        res["first_diff_hist"] = {"bin_width": (top + 1) / 5.0, "counts": bins}
    return res


def compare_files(pa, pb):
    with open(pa) as f: a = json.load(f)["runs"]
    with open(pb) as f: b = json.load(f)["runs"]
    return {k: compare_load(a[k], b[k]) for k in sorted(a, key=lambda s: int(s[1:])) if k in b}


def verdict(cand, base, tol):
    """cand and base are compare_load results. Return (ok, reasons)."""
    reasons, ok = [], True
    if cand["exact_match_rate"] is None or base["exact_match_rate"] is None:
        return False, ["no paired requests"]
    d_rate = base["exact_match_rate"] - cand["exact_match_rate"]
    d_pref = base["mean_prefix_share"] - cand["mean_prefix_share"]
    if d_rate > tol:
        ok = False; reasons.append("exact-match rate %.3f is %.3f below baseline %.3f" % (
            cand["exact_match_rate"], d_rate, base["exact_match_rate"]))
    if d_pref > tol:
        ok = False; reasons.append("mean agreeing prefix %.3f is %.3f below baseline %.3f" % (
            cand["mean_prefix_share"], d_pref, base["mean_prefix_share"]))
    return ok, reasons


def show(name, r):
    if r["exact_match_rate"] is None:
        print("  %s: no paired requests" % name); return
    s = "  %s: %d pairs, exact match %.3f, mean agreeing prefix %.3f" % (
        name, r["pairs"], r["exact_match_rate"], r["mean_prefix_share"])
    if r["differing"]:
        q = r["first_diff_quartiles"]
        s += "; first diff (%s) mean %.1f, min/q1/med/q3/max %s" % (
            r["unit"], r["first_diff_mean"], "/".join("%.0f" % x for x in q))
    print(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--stock1", required=True); p.add_argument("--stock2", required=True)
    p.add_argument("--candidate", required=True); p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "compare":
            res = compare_files(a.a, a.b)
            if a.json:
                print(json.dumps(res, indent=2))
            else:
                for k, r in res.items(): show(k, r)
            return 0
        base = compare_files(a.stock1, a.stock2)
        cand = compare_files(a.stock1, a.candidate)
        allok, out = True, {}
        for k in cand:
            if k not in base:
                continue
            ok, why = verdict(cand[k], base[k], a.tol)
            allok &= ok
            out[k] = {"ok": ok, "reasons": why, "baseline": base[k], "candidate": cand[k]}
        if a.json:
            print(json.dumps({"ok": allok, "loads": out}, indent=2))
        else:
            for k, v in out.items():
                print("%s: %s" % (k, "AGREES NEARLY AS WELL" if v["ok"] else "DISAGREES MORE"))
                show("stock vs stock    ", v["baseline"]); show("candidate vs stock", v["candidate"])
                for w in v["reasons"]: print("    - " + w)
            print("overall: " + ("PASS" if allok and out else "FAIL"))
        return 0 if allok and out else 1
    except (OSError, ValueError, KeyError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
