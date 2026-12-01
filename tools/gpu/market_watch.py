#!/usr/bin/env python3
"""Watch the price of a whole 8x H200 node on Vast.ai and RunPod. Read-only: it rents nothing.

    python3 tools/gpu/market_watch.py [--max-rate 30] [--max-bid 25] [--min-ram-gb 1500] [--min-down-mbps 2000]
                                      [--every 600] [--hours 1.9] [--log research/2026-11-14/market.jsonl] [--once]

Every --every seconds it reads Vast's free on-demand and interruptible offers for 8 H200 SXM and RunPod's listed price
for 8 H200 in one pod, and appends one JSON line to --log (our own price history). It exits 0 and prints the offer as
soon as one fits: SXM boards, enough RAM for the judge's host cache, a download speed that fetches 543 GB in minutes,
and a price at or under --max-rate (on demand) or --max-bid (the lowest bid Vast takes, plus disk). It exits 3 after
--hours with the cheapest offers it saw. Offers with 1,000 GB of RAM or more are logged as "small RAM": they could
serve with a smaller host cache, which is not the judge's setting.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch_pod as bp  # noqa: E402
import vast_pod as vp  # noqa: E402

DISK_GB = 800  # weights 533 GB, the drafter, the image, room to work
FETCH_GB = 560  # weights, drafter and image: what a session downloads, and some hosts bill each GB
SESSION_MIN = 40  # the short first session: fetch, one arm at two loads with timelines


def vast_rows(min_ram_gb, min_down):
    rows = []
    for kind in ("on-demand", "bid"):
        try:
            offers = vp.search("h200", 8, interruptible=(kind == "bid"))
        except Exception as e:  # a failed read is a gap in the log, not a reason to stop
            rows.append({"kind": kind, "error": type(e).__name__})
            continue
        for o in offers:
            if o["watts"] < vp.SXM_WATTS or o["count"] != 8:
                continue
            rate = vp.hourly(o, DISK_GB, o["min_bid"] if kind == "bid" else None)
            fetch = FETCH_GB * o["down_per_gb"]
            rows.append({"kind": kind, "id": o["id"], "rate": round(rate, 2), "ram_gb": round(o["ram_gb"]),
                         "down_per_gb": round(o["down_per_gb"], 4), "fetch_fee": round(fetch, 2),
                         "session_40min": round(rate * SESSION_MIN / 60 + fetch, 2),
                         "down_mbps": round(o["down_mbps"]), "verified": o["verified"], "nvlink": o["nvlink_gbs"] > 0,
                         "rel": round(o["reliability"], 3), "where": o["where"], "disk_gb": round(o["disk_gb"]),
                         "fits": o["ram_gb"] >= min_ram_gb and o["down_mbps"] >= min_down and o["disk_gb"] >= DISK_GB,
                         "small_ram": 1000 <= o["ram_gb"] < min_ram_gb and o["down_mbps"] >= min_down})
    return rows


def runpod_row():
    try:
        _, per_gpu, listed = bp.read_money("h200", 8, "secure")
        return {"per_gpu": per_gpu, "listed_8": listed}
    except Exception as e:
        return {"error": type(e).__name__}


def poll(a):
    rows = vast_rows(a.min_ram_gb, a.min_down_mbps)
    line = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "vast": rows, "runpod": runpod_row()}
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        with open(a.log, "a") as f:
            f.write(json.dumps(line) + "\n")
    hits = [r for r in rows if r.get("fits") and r["rate"] <= (a.max_bid if r["kind"] == "bid" else a.max_rate)]
    return line, hits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-rate", type=float, default=30.0, help="$ an hour on demand, disk included")
    ap.add_argument("--max-bid", type=float, default=25.0, help="$ an hour at the lowest bid Vast takes, disk included")
    ap.add_argument("--min-ram-gb", type=float, default=1500.0)
    ap.add_argument("--min-down-mbps", type=float, default=2000.0)
    ap.add_argument("--every", type=float, default=600.0)
    ap.add_argument("--hours", type=float, default=1.9)
    ap.add_argument("--log", default="")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    end = time.time() + a.hours * 3600
    best = {}
    while True:
        line, hits = poll(a)
        for r in line["vast"]:
            if "id" in r and (r["id"], r["kind"]) not in best or "id" in r and r["rate"] < best[(r["id"], r["kind"])]["rate"]:
                best[(r["id"], r["kind"])] = r
        if hits:
            print("FIT at %s:" % line["utc"])
            for r in sorted(hits, key=lambda r: r["rate"]):
                print("  ", json.dumps(r))
            return 0
        if a.once or time.time() + a.every > end:
            print("no fit by %s (on demand <= $%.2f or bid <= $%.2f, RAM >= %.0f GB, down >= %.0f Mb/s). Cheapest seen:"
                  % (line["utc"], a.max_rate, a.max_bid, a.min_ram_gb, a.min_down_mbps))
            for r in sorted(best.values(), key=lambda r: r["rate"])[:8]:
                print("  ", json.dumps(r))
            print("   runpod:", json.dumps(line["runpod"]))
            return 3
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
