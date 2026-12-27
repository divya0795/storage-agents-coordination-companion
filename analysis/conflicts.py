"""Tally the conflict predicates from action logs and cross-check C1 against the op log.

  python conflicts.py [results_dir]

C1, C2 and C3 are evaluated by the simulator when an action starts (sim/coord.py, execute()) and
stored on the action record. This script tallies them per agent and checks C1 independently:
every C1 action must match exactly one operation whose status is "preempted" and that ended at
the action's start time on the same pg. Exits 1 on any mismatch.
"""
import glob
import json
import os
import sys
from collections import Counter

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
bad = 0
rows = []
for d in sorted(glob.glob(os.path.join(RES, "*", "*", "seed*"))):
    acts = [json.loads(l) for l in open(os.path.join(d, "actions.jsonl"))]
    ops = [json.loads(l) for l in open(os.path.join(d, "ops.jsonl"))]
    started = [a for a in acts if a["status"] == "started"]
    c = Counter()
    for a in started:
        for k in ("c1", "c2", "c3"):
            if a.get(k):
                c[(k, a["agent"])] += 1
    pre = Counter((o["pg"], o["t_end_h"]) for o in ops if o["status"] == "preempted")
    c1 = Counter((a["pg"], a["t_h"]) for a in started if a.get("c1"))
    if pre != c1:
        bad += 1
        print("C1 MISMATCH", d, sum(pre.values()), sum(c1.values()))
    rows.append((os.path.relpath(d, RES), dict(c)))
for r, c in rows:
    print(r, {f"{k}:{a}": v for (k, a), v in sorted(c.items())})
print(f"{len(rows)} runs checked, {bad} C1 mismatches")
sys.exit(1 if bad else 0)
