"""Replay a rule-controller run and record, at each decision epoch, whether one PG could be promoted.

Rule controllers are deterministic, so the replay reproduces the committed run exactly (the script
checks at-risk hours and SSD share against results/none/<arch>/seed<S>/summary.json). At each
epoch it records the PG's read-density rank, whether it is on SSD, and, if it is on HDD, the
simulator's reason a promotion would be refused (cluster.check), plus the fullest SSD on the nodes
that hold its replicas.

  python analysis/hot_pg_replay.py --arch rules_aggr_lease --seed 1 --pg 473
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from cluster import Cluster  # noqa: E402
from coord import RuleController  # noqa: E402
from run import EPOCH_H, load_trace  # noqa: E402

R = os.path.join(HERE, "..", "results", "none")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pg", type=int, default=473)
    a = ap.parse_args()
    ref = json.load(open(os.path.join(R, a.arch, f"seed{a.seed}", "summary.json")))
    cfg = {k: ref["config"][k] for k in ("horizon_h",)}
    hourly, sizes = load_trace(512)
    cl = Cluster(cfg, sizes, hourly, ref["window_start_h"], ref["failure_times_h"])
    ctl = RuleController(lease=a.arch in ("rules_lease", "rules_aggr_lease"), repair_only=a.arch == "repair_only",
                         aggressive=a.arch.startswith("rules_aggr"))
    steps = int(cfg["horizon_h"] * 3600 / cl.dt)
    every = int(EPOCH_H * 3600 / cl.dt)
    log, rows = [], []
    for s in range(steps):
        ev = cl.due_events()
        ctl.tick(cl)
        if ev or s % every == 0:
            p = cl.pgs[a.pg]
            hot = cl.hotness()
            rank = int((hot > hot[a.pg]).sum()) + 1
            reason = None if p.tier == "ssd" else cl.check("tier", a.pg, to="ssd")
            nodes = {cl.drives[r].node for r in p.replicas}
            node_fill = max((min(d.used / d.cap for d in cl.live("ssd") if d.node == n) for n in nodes), default=None)
            ssd_fill = sum(d.used for d in cl.live("ssd")) / sum(d.cap for d in cl.live("ssd"))
            rows.append(dict(t=round(cl.t_h, 2), tier=p.tier, rank=rank, reason=reason,
                             emptiest_ssd_on_worst_node=round(node_fill, 3) if node_fill else None,
                             ssd_fill=round(ssd_fill, 3)))
            ctl.decide(cl, ev, log)
        cl.step()
    summ = cl.summary()
    ok = abs(summ["at_risk_pg_h"] - ref["at_risk_pg_h"]) < 1e-6 and abs(summ["ssd_ops_share"] - ref["ssd_ops_share"]) < 1e-9
    print(f"replay of {a.arch} seed {a.seed}: {'matches' if ok else 'DIFFERS FROM'} the committed run")
    on = [r for r in rows if r["tier"] == "ssd"]
    print(f"pg {a.pg}: on SSD at {len(on)} of {len(rows)} epochs; top-1 hottest at "
          f"{sum(1 for r in rows if r['rank'] == 1)} epochs")
    reasons = {}
    for r in rows:
        if r["tier"] == "hdd":
            reasons[r["reason"] or "promotable"] = reasons.get(r["reason"] or "promotable", 0) + 1
    print("epochs on HDD by promotion status:", reasons)
    first = next((r for r in rows if r["tier"] == "hdd" and r["reason"]), None)
    print("first refusal:", first)
    print("SSD fill at that time and at the end:", first and first["ssd_fill"], rows[-1]["ssd_fill"])


if __name__ == "__main__":
    main()
