"""Reconstruct the SSD tier hour by hour from a run's logs and explain low SSD shares.

For each run, the initial placement is rebuilt with the simulator's own code (no stepping), then
every completed tier move in ops.jsonl is applied at its completion time. For each simulated hour
it reports the SSD byte fill, the share of that hour's foreground operations served by PGs on SSD
(reads once, writes once per replica, as the simulator counts them), and the share an SSD holding
the same bytes would serve if it held that hour's densest PGs (the hour's oracle). It also reports
how much of the SSD holds PGs colder than the hour's median density ("stale" SSD bytes).

  python analysis/tiering_modes.py                 # per-run table (7B designs and rule references)
  python analysis/tiering_modes.py --json out.json

Shares are reconstructions from the trace: they track the simulator's ssd_ops_share (the script
prints both) but ignore replicas lost to failures and moves still in flight.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..", "sim")
sys.path.insert(0, SIM)
from cluster import Cluster  # noqa: E402
from run import load_trace  # noqa: E402

R = os.path.join(HERE, "..", "results")
GB = 1024 ** 3


def reconstruct(run_dir, hourly, sizes):
    s = json.load(open(os.path.join(run_dir, "summary.json")))
    cfg = s["config"]
    cl = Cluster(cfg, sizes, hourly, s["window_start_h"], s["failure_times_h"])
    tier = np.array([1 if p.tier == "ssd" else 0 for p in cl.pgs])
    size = np.array([p.size for p in cl.pgs])
    ssd_cap = cfg["nodes"] * cfg["ssd_per_node"] * cfg["ssd_cap_gb"] * GB
    moves = []
    for line in open(os.path.join(run_dir, "ops.jsonl")):
        o = json.loads(line)
        if o["kind"] == "tier" and o["status"] == "completed":
            moves.append((o["t_end_h"], o["pg"], 1 if o["meta"]["to"] == "ssd" else 0))
    moves.sort()
    rows, i = [], 0
    for h in range(cfg["horizon_h"]):
        while i < len(moves) and moves[i][0] <= h + 0.5:
            tier[moves[i][1]] = moves[i][2]
            i += 1
        x = hourly.get(s["window_start_h"] + h)
        if x is None:
            continue
        ops = x[2] + cfg["replicas"] * x[3]
        tot = ops.sum()
        if tot <= 0:
            continue
        fill_bytes = float((size * cfg["replicas"] * tier).sum())
        share = float(ops[tier == 1].sum() / tot)
        dens = ops / (size / GB)
        order = np.argsort(-dens, kind="stable")
        budget, got = fill_bytes, 0.0
        for j in order:
            need = size[j] * cfg["replicas"]
            if need <= budget:
                budget -= need
                got += ops[j]
        med = np.median(dens)
        stale = float((size * cfg["replicas"] * ((tier == 1) & (dens < med))).sum() / max(fill_bytes, 1.0))
        rows.append(dict(h=h, fill=fill_bytes / ssd_cap, share=share, oracle=float(got / tot), stale=stale, w=float(tot)))
    return s, rows


def summarise(s, rows):
    w = np.array([r["w"] for r in rows])
    f = lambda k, a=0, b=10 ** 9: float(np.average([r[k] for r in rows if a <= r["h"] < b],
                                                   weights=[r["w"] for r in rows if a <= r["h"] < b]))
    first_cap = next((r["h"] for r in rows if r["fill"] >= 0.88), None)
    n_tier = sum(1 for _ in rows)  # hours
    return dict(arch=s["arch"], seed=s["seed"], sim_share=s["ssd_ops_share"], share=f("share"),
                oracle=f("oracle"), gap=f("oracle") - f("share"), share_d1=f("share", 0, 24),
                share_rest=f("share", 24), fill_end=rows[-1]["fill"], fill_max=max(r["fill"] for r in rows),
                hours_at_cap=sum(1 for r in rows if r["fill"] >= 0.88), first_cap_h=first_cap,
                stale=f("stale"), p99=s["p99_ms"], tier_ops=s["started_by_agent"].get("tiering", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--models", default="none,qwen2.5-7b-q4")
    a = ap.parse_args()
    hourly, sizes = load_trace(512)
    out = []
    for m in a.models.split(","):
        for d in sorted(glob.glob(os.path.join(R, m, "*", "seed*"))):
            if not os.path.exists(os.path.join(d, "summary.json")):
                continue
            s, rows = reconstruct(d, hourly, sizes)
            out.append(dict(model=m, **summarise(s, rows)))
    out.sort(key=lambda r: (r["model"], r["arch"], r["seed"]))
    hdr = "model arch seed sim_share share oracle share_d1 share_rest fill_max hours_at_cap first_cap stale p99 tier_ops"
    print(hdr)
    for r in out:
        print(f"{r['model'][:5]:5s} {r['arch']:17s} {r['seed']:2d} {r['sim_share']:.3f} {r['share']:.3f} {r['oracle']:.3f} "
              f"{r['share_d1']:.3f} {r['share_rest']:.3f} {r['fill_max']:.2f} {r['hours_at_cap']:4d} "
              f"{str(r['first_cap_h']):>5s} {r['stale']:.2f} {r['p99']:5.1f} {r['tier_ops']:3d}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
