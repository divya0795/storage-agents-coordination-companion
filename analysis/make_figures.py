"""Draw the paper's figures from the result directories and results/summary.json.

  python make_figures.py [results_dir] [figures_dir]   (defaults ../results and ../../figures)

fig_timeline.pdf  degraded pgs in two failure windows of one seed, per controller, rebuilt from the
                  per-run events.jsonl (replica losses) and ops.jsonl (completed rebuilds). The
                  script prints the area under each curve next to the simulator's own at-risk
                  PG-hours so the reconstruction can be checked.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "..", "figures")
MODEL = "qwen2.5-7b-q4"
SEED = 1
HORIZON = 168.0
STEP = 5 / 60
ORDER = ["repair_only", "rules", "rules_lease", "indep", "bb", "orch", "lease"]
LABEL = {"repair_only": "Repair only", "rules": "Rule loops", "rules_lease": "Rules + leases",
         "indep": "Independent", "bb": "Blackboard", "orch": "Orchestrator", "lease": "Blackboard + leases"}
STYLE = {"rules_lease": ("#7f7f7f", "-"), "indep": ("#d62728", "-"), "bb": ("#ff7f0e", "--"),
         "orch": ("#9467bd", "-."), "lease": ("#1f77b4", "-")}


def run_dir(arch, seed):
    sub = "none" if arch in ("repair_only", "rules", "rules_lease") else MODEL
    return os.path.join(RES, sub, arch, f"seed{seed}")


def degraded_series(d):
    """Missing replicas per pg: +1 at each loss, -1 at each completed rebuild; a pg is degraded
    while its count is positive. Sampled on the simulator's 5-minute grid."""
    ev = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
    ops = [json.loads(l) for l in open(os.path.join(d, "ops.jsonl"))]
    changes = []
    for e in ev:
        if e["type"] == "failed":
            changes += [(e["t_h"], pg, +1) for pg in e["pgs"]]
    for o in ops:
        if o["kind"] == "rebuild" and o["status"] == "completed":
            changes.append((o["t_end_h"], o["pg"], -1))
    changes.sort(key=lambda x: (x[0], -x[2]))
    miss, ts, ys, i = {}, [], [], 0
    n = int(round(HORIZON / STEP))
    for k in range(n):
        t_end = (k + 1) * STEP
        while i < len(changes) and changes[i][0] <= t_end - 1e-9:
            _, pg, dlt = changes[i]
            miss[pg] = max(0, miss.get(pg, 0) + dlt)
            i += 1
        ts.append(t_end)
        ys.append(sum(1 for v in miss.values() if v > 0))
    return ts, ys


def timeline():
    """Two windows of seed 1 around failures where the designs part ways."""
    wins = [(28.0, 40.0), (126.0, 140.0)]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7), sharey=True)
    for arch in ["rules_lease", "indep", "bb", "orch", "lease"]:
        d = run_dir(arch, SEED)
        if not os.path.exists(os.path.join(d, "ops.jsonl")):
            continue
        ts, ys = degraded_series(d)
        area = sum(ys) * STEP
        sim = json.load(open(os.path.join(d, "summary.json")))["at_risk_pg_h"]
        print(f"timeline {arch}: area {area:.1f} PG-h, simulator {sim:.1f} PG-h")
        c, ls = STYLE[arch]
        for ax, (a, b) in zip(axes, wins):
            ax.step(ts, ys, where="post", color=c, linestyle=ls, linewidth=1.1, label=LABEL[arch])
            ax.set_xlim(a, b)
    for ax in axes:
        ax.set_xlabel("Simulated time (h)")
        ax.grid(alpha=0.3, linewidth=0.5)
    axes[0].set_ylabel("Degraded PGs")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "fig_timeline.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    timeline()
