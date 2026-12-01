#!/usr/bin/env python3
"""Watch Nebius's capacity advisor for a whole 8x H200 node. Read-only (GET): it rents nothing.

    NEBIUS_PRIVATE_KEY="$(cat ~/.msokc-jobs/nebius/private.pem)" python3 tools/gpu/nebius_capacity_watch.py \
        [--every 300] [--hours 1.9] [--log FILE] [--once] [--kinds preemptible,on_demand]

Every --every seconds it reads `GET /capacity/v1/resource-advice` for the tenant (through nebius_pod.capacity_advice)
and appends one JSON line to --log. It exits 0 and prints the row as soon as the 8-GPU H200 preset shows one VM or
more available for a kind named in --kinds in any region; it exits 3 after --hours with what it saw. The key comes from
the environment as for nebius_pod.py and is never printed.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nebius_pod as nb  # noqa: E402

PLATFORM, PRESET = 'gpu-h200-sxm', '8gpu-128vcpu-1600gb'


def read():
    tenant = nb.tenant_of(nb.project_id())
    return nb.capacity_advice(tenant, PLATFORM, PRESET)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--every', type=float, default=300.0)
    ap.add_argument('--hours', type=float, default=1.9)
    ap.add_argument('--log', default='')
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--kinds', default='preemptible,on_demand')
    a = ap.parse_args(argv)
    kinds = [k for k in a.kinds.split(',') if k in nb.AVAILABILITY]
    end = time.time() + a.hours * 3600
    last = {}
    while True:
        stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        try:
            advice = read()
        except Exception as e:  # a failed read is a gap in the log, not a reason to stop
            advice, err = None, type(e).__name__
        if advice is not None:
            last = advice
            if a.log:
                os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
                with open(a.log, 'a') as f:
                    f.write(json.dumps({'utc': stamp, 'advice': advice}) + '\n')
            hits = [(region, kind, row[kind]) for region, row in sorted(advice.items()) for kind in kinds
                    if row.get(kind) and row[kind]['available'] >= 1]
            if hits:
                print('CAPACITY at %s:' % stamp)
                for region, kind, r in hits:
                    print('   %s %s: %d of %d VMs (%s, %s)' % (region, kind, r['available'], r['limit'], r['level'],
                                                               r['data'].lower()))
                return 0
        elif a.log:
            with open(a.log, 'a') as f:
                f.write(json.dumps({'utc': stamp, 'error': err}) + '\n')
        if a.once or time.time() + a.every > end:
            print('no 8x H200 capacity by %s. Last reading:' % stamp)
            for region, row in sorted(last.items()):
                print('   ' + nb.capacity_line(region, row))
            return 3
        time.sleep(a.every)


if __name__ == '__main__':
    sys.exit(main())
