"""Own check: the judge's numbers from a list of request rows. Pure Python, no GPU, no network.

A request row is a dict (one line of requests.jsonl):
  rung, rep, slot, conv, turn          where it ran
  t_send, t_first, t_last, t_end       seconds from the rep's start: request sent; first output token seen; last chunk that
                                       held a token; stream closed
  sent_tokens                          prompt tokens the client sent (ids mode: exact; text mode: 0 when unknown)
  prompt_tokens, cached_tokens,
  completion_tokens, spec_verify_ct    from the server's meta_info (last chunk)
  output_ids, error

Definitions (guesses are marked [guess]; research/2026-11-16/owncheck.md lists each with its evidence):
  tok_s_per_gpu           (prompt tokens with cached ones + output tokens) / rep wall / gpus. Wall: first send to last stream end.
  tok_s_per_user_e2e      all output tokens / sum of request latencies (latency: send to stream end). Pooled, not a mean of rates.
  tok_s_per_user_p50      median over requests of (n - 1) / (t_last - t_first): decode speed after the first token.
  tok_s_per_user_e2e_p50  median over requests of n / latency.
  ttft_*_p90_s            p90 (linear interpolation) of t_first - t_send: all, turn 0, turns 1 and up.
  cache_hit               sum cached tokens / sum prompt tokens.
  acceptance              sum completion tokens / sum spec_verify_ct (what SGLang calls spec_accept_length).
  rung value over reps    median of the per-rep values [guess: the judge's reps may pool requests instead].
"""
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVING = os.path.abspath(os.path.join(HERE, ".."))
if SERVING not in sys.path:
    sys.path.insert(0, SERVING)

TTFT_RATIO_LIMIT = 2.0
GPUS = 8
OUTPUT_LEN = 220


def percentile(vals, q):
    """q-th percentile with linear interpolation between ranks (numpy's default)."""
    xs = sorted(v for v in vals if v is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def median(vals):
    xs = [v for v in vals if v is not None]
    return statistics.median(xs) if xs else None


def r(x, nd):
    return None if x is None else round(x, nd)


def is_ok(row):
    return not row.get("error") and row.get("t_first") is not None and row.get("t_end") is not None


def derive(row):
    """Per-request figures, or None for a failed request."""
    if not is_ok(row):
        return None
    n = row.get("completion_tokens")
    if n is None:
        n = len(row.get("output_ids") or [])
    ttft = row["t_first"] - row["t_send"]
    latency = row["t_end"] - row["t_send"]
    span = (row["t_last"] if row.get("t_last") is not None else row["t_end"]) - row["t_first"]
    prompt = row.get("prompt_tokens")
    if prompt is None:
        prompt = row.get("sent_tokens") or 0
    return {"n": n, "ttft": ttft, "latency": latency, "span": span, "prompt": prompt,
            "cached": row.get("cached_tokens") or 0, "verify": row.get("spec_verify_ct") or 0, "want": row.get("want"),
            "decode_rate": (n - 1) / span if n > 1 and span > 0 else None,
            "e2e_rate": n / latency if latency > 0 else None, "turn": row["turn"]}


def rep_metrics(rows, wall, gpus=GPUS, expected_out=OUTPUT_LEN):
    """The judge's rung fields for one repetition of one rung. `rows` are the rep's requests; `wall` its seconds."""
    d = [x for x in (derive(row) for row in rows) if x is not None]
    errors = len(rows) - len(d)
    prompt = sum(x["prompt"] for x in d)
    out = sum(x["n"] for x in d)
    lat = sum(x["latency"] for x in d)
    first = [x["ttft"] for x in d if x["turn"] == 0]
    later = [x["ttft"] for x in d if x["turn"] > 0]
    verify = sum(x["verify"] for x in d if x["verify"] > 0)
    out_spec = sum(x["n"] for x in d if x["verify"] > 0)
    acc_each = [x["n"] / x["verify"] for x in d if x["verify"] > 0]
    first_prompt = sum(x["prompt"] for x in d if x["turn"] == 0)
    first_cached = sum(x["cached"] for x in d if x["turn"] == 0)
    return {
        "tok_s_per_gpu": (prompt + out) / wall / gpus if wall else None,
        "tok_s_per_gpu_output_only": out / wall / gpus if wall else None,
        "tok_s_per_user_p50": median([x["decode_rate"] for x in d]),
        "tok_s_per_user_e2e_p50": median([x["e2e_rate"] for x in d]),
        "tok_s_per_user_e2e": out / lat if lat else None,
        "ttft_p90_s": percentile(first + later, 90),
        "ttft_first_p90_s": percentile(first, 90),
        "ttft_later_p90_s": percentile(later, 90),
        "cache_hit": sum(x["cached"] for x in d) / prompt if prompt else None,
        "acceptance": out_spec / verify if verify else None,
        "acceptance_mean_of_requests": statistics.mean(acc_each) if acc_each else None,
        "first_turn_cache_hit": first_cached / first_prompt if first_prompt else None,
        "requests": len(rows), "errors": errors,
        "short_outputs": sum(1 for x in d if x["n"] != (x["want"] if x.get("want") else expected_out)),
        "prompt_tokens": prompt, "output_tokens": out, "latency_sum_s": lat, "wall_s": wall,
    }


RUNG_KEYS = ("tok_s_per_gpu", "tok_s_per_user_p50", "tok_s_per_user_e2e_p50", "tok_s_per_user_e2e", "ttft_p90_s",
             "ttft_first_p90_s", "ttft_later_p90_s", "cache_hit", "acceptance")
ROUND = {"tok_s_per_gpu": 1, "tok_s_per_user_p50": 1, "tok_s_per_user_e2e_p50": 1, "tok_s_per_user_e2e": 1,
         "ttft_p90_s": 3, "ttft_first_p90_s": 3, "ttft_later_p90_s": 3, "cache_hit": 2, "acceptance": 1}


def rung_metrics(users, reps, planned_reps=None):
    """One rung in the judge's field names. `reps` is a list of rep_metrics dicts (the repetitions that finished)."""
    out = {"concurrency": users}
    for k in RUNG_KEYS:
        out[k] = r(median([x.get(k) for x in reps]), ROUND[k])
    out["reps"] = len(reps)
    out["truncated"] = bool(planned_reps and len(reps) < planned_reps)
    tps = [x["tok_s_per_gpu"] for x in reps if x.get("tok_s_per_gpu")]
    med = median(tps)
    out["spread"] = r((max(tps) - min(tps)) / med, 4) if len(tps) > 1 and med else 0.0  # [guess] (max - min) / median
    return out


def pooled_rung(users, row_groups, walls, gpus=GPUS, expected_out=OUTPUT_LEN):
    """The same fields with every rep's requests pooled (a diagnostic: the judge may pool reps instead of taking a median)."""
    rows = [x for g in row_groups for x in g]
    m = rep_metrics(rows, sum(walls), gpus, expected_out)
    out = {"concurrency": users}
    for k in RUNG_KEYS:
        out[k] = r(m.get(k), ROUND[k])
    return out


# ---- the score ---------------------------------------------------------------------------------------------------

def _frontier_module():
    from sim import frontier  # serving/sim/frontier.py, the code the Nov 12-15 forecasts use
    return frontier


def stock_points(rungs):
    """{users: (tok/s per GPU, e2e per user)} from a list of rung dicts."""
    return {int(x["concurrency"]): (float(x["tok_s_per_gpu"]), float(x["tok_s_per_user_e2e"])) for x in rungs}


def judge_stock_points(points):
    """The same from a judge result's frontier.points (its stock numbers)."""
    return {int(p["concurrency"]): (float(p["stock_tok_s_per_gpu"]), float(p["tok_s_per_user"])) for p in points}


def frontier_score(ours, stock, reps=None):
    """The judge's score from our rungs and stock's: our four points joined log-log, clamped below our slowest, read at stock's
    per-user speeds, divided by stock's tok/s per GPU, geometric mean. Both arguments: {users: (tok/s per GPU, e2e per user)}.
    Returns the judge's `frontier` block, or {"score": None, "reason": ...} when the rungs do not allow it."""
    use = sorted(set(ours) & set(stock))
    if len(use) < 2:
        return {"score": None, "reason": "need at least two rungs that both runs have; ours %s, stock %s" % (sorted(ours), sorted(stock))}
    fr = _frontier_module()
    o = {u: ours[u] for u in use}
    s = {u: stock[u] for u in use}
    score, ratios = fr.frontier(o, s)
    points = []
    for u in sorted(s):
        reading, _ = fr.reading(o, s[u][1])
        points.append({"ratio": round(ratios[u], 4), "concurrency": u, "tok_s_per_gpu": round(reading, 1),
                       "tok_s_per_user": round(s[u][1], 1), "stock_tok_s_per_gpu": round(s[u][0], 1)})
    return {"score": round(score, 4), "points": points, "excluded": [], "paired_reps": reps,
            "ttft_ratio_limit": TTFT_RATIO_LIMIT, "partial": len(use) < 4,
            "weights": {str(u): round(w, 4) for u, w in fr.weights(o, s).items()}}


def paired_frontier(ours_reps, stock_reps):
    """[est] The judge's `paired_reps` suggests one curve a repetition. Each argument: {users: [(tok, e2e) per rep]}. A rung with fewer
    reps than the most uses its last. Score of each rep index, then the geometric mean. Not checked against the judge."""
    n = max((len(v) for v in ours_reps.values()), default=0)
    if not n:
        return None
    scores = []
    for k in range(n):
        o = {u: v[min(k, len(v) - 1)] for u, v in ours_reps.items()}
        s = {u: v[min(k, len(v) - 1)] for u, v in stock_reps.items()}
        f = frontier_score(o, s)
        if f["score"] is None:
            return None
        scores.append(f["score"])
    return {"per_rep": scores, "geometric_mean": round(math.exp(sum(math.log(x) for x in scores) / len(scores)), 4)}


def vs_stock(ours_rungs, stock_rungs, limit=TTFT_RATIO_LIMIT):
    """The judge's check block: per rung, our number over stock's at the same concurrency, and the first-token gates."""
    st = {int(x["concurrency"]): x for x in stock_rungs}
    rows, gates = [], []
    for x in ours_rungs:
        s = st.get(x["concurrency"])
        if not s:
            continue

        def ratio(k):
            a, b = x.get(k), s.get(k)
            return round(a / b, 3) if a is not None and b else None
        row = {"stock": {k: s.get(k) for k in ("tok_s_per_gpu", "ttft_first_p90_s", "ttft_later_p90_s", "tok_s_per_user_e2e")},
               "concurrency": x["concurrency"], "tok_s_per_gpu": ratio("tok_s_per_gpu"), "ttft_first_p90": ratio("ttft_first_p90_s"),
               "ttft_later_p90": ratio("ttft_later_p90_s"), "tok_s_per_user_e2e": ratio("tok_s_per_user_e2e")}
        rows.append(row)
        for which in ("ttft_first_p90", "ttft_later_p90"):
            v = row[which]
            gates.append({"concurrency": x["concurrency"], "which": which, "ratio": v, "limit": limit, "ok": v is None or v <= limit})
    return {"note": "not a score: our rung over stock's same rung on the same node (this tool's own stock run)", "rungs": rows,
            "ttft_gates": gates, "ttft_gates_ok": all(g["ok"] for g in gates), "ttft_ratio_limit": limit}


# ---- agreement with stock --------------------------------------------------------------------------------------------

def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _index(rows):
    out = {}
    for x in rows:
        if x.get("error") or x.get("output_ids") is None:
            continue
        out[(x["rung"], x["rep"], x["conv"], x["turn"])] = x["output_ids"]
    return out


def agreement(ours_rows, other_rows, rep_pairs=None):
    """Compare two runs' replies. First turns have identical prompts in both runs, so every first-turn reply is compared. A later
    turn has the same prompt only while every earlier reply of its conversation matched, so a conversation is compared turn by turn
    up to and including its first difference. Keys: (rung, rep, conv, turn); a rep pairs with the same rep number unless `rep_pairs`
    ({our rep: other rep}) says otherwise."""
    a, b = _index(ours_rows), _index(other_rows)
    convs = sorted({(k[0], k[1], k[2]) for k in a})
    first = {"compared": 0, "identical": 0, "prefix_sum": 0, "length_sum": 0}
    walk = {"conversations": 0, "fully_identical": 0, "turns_identical_sum": 0, "turns_compared_sum": 0, "matched": 0, "compared": 0,
            "diff_prefix_sum": 0, "diff_length_sum": 0, "diffs": 0}
    per = {}
    for rung, rep, conv in convs:
        rep_b = (rep_pairs or {}).get(rep, rep)
        if (rung, rep_b, conv, 0) not in b:
            continue
        pr = per.setdefault(rung, {"first": {"compared": 0, "identical": 0, "prefix_sum": 0, "length_sum": 0},
                                   "conversations": 0, "fully_identical": 0, "turns_identical_sum": 0, "matched": 0, "compared": 0})
        walk["conversations"] += 1
        pr["conversations"] += 1
        t, same = 0, 0
        broke = False
        while (rung, rep, conv, t) in a and (rung, rep_b, conv, t) in b:
            x, y = a[(rung, rep, conv, t)], b[(rung, rep_b, conv, t)]
            p, length = common_prefix(x, y), max(len(x), len(y))
            if t == 0:
                for tgt in (first, pr["first"]):
                    tgt["compared"] += 1
                    tgt["identical"] += int(p == length and len(x) == len(y))
                    tgt["prefix_sum"] += p
                    tgt["length_sum"] += length
            walk["turns_compared_sum"] += 1
            for tgt in (walk, pr):
                tgt["matched"] += p
                tgt["compared"] += length
            if p == length and len(x) == len(y):
                same += 1
                t += 1
                continue
            walk["diffs"] += 1
            walk["diff_prefix_sum"] += p
            walk["diff_length_sum"] += length
            broke = True
            break
        walk["turns_identical_sum"] += same
        pr["turns_identical_sum"] += same
        if not broke and same:
            walk["fully_identical"] += 1
            pr["fully_identical"] += 1

    def share(a_, b_):
        return round(a_ / b_, 4) if b_ else None
    out = {
        "first_turn": {"compared": first["compared"], "identical": first["identical"],
                       "identical_share": share(first["identical"], first["compared"]),
                       "mean_matching_prefix_tokens": share(first["prefix_sum"], first["compared"]),
                       "mean_matching_prefix_share": share(first["prefix_sum"], first["length_sum"])},
        "up_to_first_difference": {
            "conversations": walk["conversations"], "fully_identical": walk["fully_identical"],
            "mean_identical_turns": share(walk["turns_identical_sum"], walk["conversations"]),
            "token_agreement": share(walk["matched"], walk["compared"]),
            "mean_matching_prefix_at_first_difference": share(walk["diff_prefix_sum"], walk["diffs"]),
            "conversations_with_a_difference": walk["diffs"]},
        "per_rung": {}}
    for rung, pr in sorted(per.items()):
        f = pr["first"]
        out["per_rung"][str(rung)] = {
            "first_turn_identical_share": share(f["identical"], f["compared"]),
            "first_turn_mean_matching_prefix_tokens": share(f["prefix_sum"], f["compared"]),
            "conversations": pr["conversations"], "fully_identical": pr["fully_identical"],
            "mean_identical_turns": share(pr["turns_identical_sum"], pr["conversations"]),
            "token_agreement": share(pr["matched"], pr["compared"])}
    return out


def self_agreement(rows):
    """Rep 1 against rep 2 of the same run (same conversations, same build): the noise floor for the agreement with stock."""
    reps = sorted({x["rep"] for x in rows})
    if len(reps) < 2:
        return None
    a = [x for x in rows if x["rep"] == reps[0]]
    b = [dict(x, rep=reps[0]) for x in rows if x["rep"] == reps[1]]
    return agreement(a, b)
