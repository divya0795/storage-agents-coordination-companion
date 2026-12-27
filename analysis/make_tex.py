"""Print the LaTeX rows of the paper's results tables from results/summary.json.

  python make_tex.py [results_dir]     (default ../results; run make_tables.py first)

The rows are pasted into body.tex unchanged; claims-to-experiments.md maps each table to the
summary.json fields printed here.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
S = json.load(open(os.path.join(RES, "summary.json")))
M7 = "qwen2.5-7b-q4"
NAMES = {"repair_only": "Repair only", "rules": "Rule loops", "rules_lease": "Rules + leases",
         "rules_aggr": "Wide rules$^\\dagger$", "rules_aggr_lease": "Wide rules + leases$^\\dagger$",
         "indep": "Independent", "bb": "Blackboard", "orch": "Orchestrator", "lease": "Bb.\\ + leases",
         "bbseq": "Blackboard, in turn$^\\dagger$", "indep_lease": "Local + leases$^\\dagger$",
         "orch_rej": "Orch., reject-list$^\\dagger$", "orch_rx": "Orch., repair exempt$^\\dagger$"}
RULES = ["repair_only", "rules", "rules_lease", "rules_aggr", "rules_aggr_lease"]
MODELS = ["indep", "bb", "orch", "lease", "bbseq", "indep_lease", "orch_rej", "orch_rx"]


def arch(a, key=None):
    key = key or ("none" if a in RULES else M7)
    return S.get(key, {}).get("per_arch", {}).get(a)


def pm(g, m, d):
    v = g.get(m)
    if v is None:
        return "--"
    return f"{v['mean']:.{d}f} $\\pm$ {v['hi'] - v['mean']:.{d}f}"


def mean(g, m, d, scale=1.0):
    v = g.get(m)
    return "--" if v is None else f"{v['mean'] * scale:.{d}f}"


def num(x, d):
    s = f"{x:.{d}f}"
    if s.startswith("-"):
        s = f"$-${s[1:]}"
    return s


def diff(p, m, d, scale=1.0, sep="\\newline "):
    """Mean difference over its 95% interval (two lines in a p-column); bold when the interval excludes 0."""
    v = (p or {}).get(m)
    if v is None:
        return "--"
    mu = num(v['mean_diff'] * scale, d)
    if v["lo"] * v["hi"] > 0:
        mu = f"\\textbf{{{mu}}}"
    return f"{mu}{sep}[{num(v['lo'] * scale, d)}, {num(v['hi'] * scale, d)}]"


def pair(a, ref, key=M7):
    return S.get(key, {}).get("paired", {}).get(f"{a}-vs-{ref}")


def tok(g):
    t = g["tokens_per_day"]["mean"] if g.get("tokens_per_day") else 0
    return "--" if not t else f"{t / 1000:.0f}k"


def main_table():
    print("% ---- tab:main")
    for grp in (RULES, MODELS):
        for a in grp:
            g = arch(a)
            if g is None:
                print(f"% {a}: pending")
                continue
            print(f"{NAMES[a]} & {pm(g, 'at_risk_pg_h', 0)} & {pm(g, 'critical_pg_h', 1)} & "
                  f"{mean(g, 'rebuild_wait_h', 2)} & {pm(g, 'p99_ms', 1)} & {pm(g, 'conflicts_per_day', 1)} & "
                  f"{pm(g, 'tb_moved', 1)} & {tok(g)} \\\\")
        print("\\midrule")


def exposure_table():
    print("% ---- tab:exposure")
    for grp in (RULES, MODELS):
        for a in grp:
            g = arch(a)
            if g is None:
                print(f"% {a}: pending")
                continue
            print(f"{NAMES[a]} & {mean(g, 'lost_replicas', 0)} & {pm(g, 'risk_per_loss_h', 2)} & "
                  f"{mean(g, 'opt_started', 0)} & {mean(g, 'conflict_share', 1, 100)} & "
                  f"{mean(g, 'hdd_fill_std_mean', 3)} \\\\")
        print("\\midrule")


def paired_table():
    print("% ---- tab:paired")
    for ref in ("rules_lease", "rules_aggr_lease"):
        print(f"% against {ref}")
        for a in MODELS:
            p = pair(a, ref)
            if p is None:
                print(f"% {a}: pending")
                continue
            wide = max(abs(p["at_risk_pg_h"]["lo"]), abs(p["at_risk_pg_h"]["hi"])) >= 1000
            name = NAMES[a].replace("Blackboard, in turn", "Bb., in turn")
            print(f"{name} & {diff(p, 'at_risk_pg_h', 0 if wide else 1)} & {diff(p, 'risk_per_loss_h', 2)} & "
                  f"{diff(p, 'p99_ms', 1)} & {diff(p, 'conflicts_per_day', 1)} & {diff(p, 'tb_moved', 1)} \\\\")
        for a in ("indep", "bb", "orch", "lease"):
            p = pair(a, ref)
            if p and p["at_risk_pg_h"].get("p_holm") is not None:
                print(f"%   holm {a}-vs-{ref}: p={p['at_risk_pg_h']['p_t']:.3f} holm={p['at_risk_pg_h']['p_holm']:.3f}"
                      f" sign {p['at_risk_pg_h']['higher_in']}+/{p['at_risk_pg_h']['lower_in']}-")


def factor_table():
    print("% ---- tab:ablation")
    steps = [("bb", "indep", "Blackboard $-$ Independent"),
             ("bbseq", "bb", "In turn $-$ simultaneous (blackboard)"),
             ("bbseq", "indep", "Blackboard in turn $-$ Independent"),
             ("indep_lease", "indep", "Local + leases $-$ Independent"),
             ("lease", "bbseq", "Bb.\\ + leases $-$ Blackboard in turn"),
             ("lease", "indep_lease", "Bb.\\ + leases $-$ Local + leases"),
             ("lease", "rules_aggr_lease", "Bb.\\ + leases $-$ Wide rules + leases")]
    for a, ref, label in steps:
        p = pair(a, ref)
        sign = 1.0
        if p is None:
            p = pair(ref, a)
            sign = -1.0
        if p is None:
            print(f"% {label}: pending")
            continue
        q = p if sign > 0 else {m: (None if v is None else dict(v, mean_diff=-v["mean_diff"], lo=-v["hi"], hi=-v["lo"]))
                                for m, v in p.items()}
        print(f"{label} & {diff(q, 'at_risk_pg_h', 1)} & {diff(q, 'risk_per_loss_h', 2)} & "
              f"{diff(q, 'conflicts_per_day', 1)} & {diff(q, 'p99_ms', 1)} & {diff(q, 'tb_moved', 1)} & "
              f"{diff(q, 'tokens_per_day', 1, 1e-3)} \\\\")


def sens_table():
    print("% ---- tab:sens (panel a: durability and conflicts; panel b: traffic and lease outcomes)")
    keys = [("0.10", "none_bg0.1"), ("0.15", "none_bg0.15"), ("0.25", "none"), ("0.50", "none_bg0.5")]
    for b, k in keys:
        g = {a: arch(a, k) for a in ("repair_only", "rules", "rules_lease")}
        print(f"{b} & {mean(g['repair_only'], 'at_risk_pg_h', 0)} & {mean(g['rules'], 'at_risk_pg_h', 0)} & "
              f"{mean(g['rules_lease'], 'at_risk_pg_h', 0)} & {diff(pair('rules', 'rules_lease', k), 'at_risk_pg_h', 1, sep=' ')} & "
              f"{mean(g['rules'], 'conflicts_per_day', 1)} & {mean(g['rules_lease'], 'conflicts_per_day', 1)} \\\\")
    print("% panel b")
    for b, k in keys:
        g = {a: arch(a, k) for a in ("rules", "rules_lease")}
        print(f"{b} & {mean(g['rules'], 'tb_moved', 1)} & {mean(g['rules_lease'], 'tb_moved', 1)} & "
              f"{mean(g['rules'], 'tb_wasted_total', 2)} & {mean(g['rules_lease'], 'tb_wasted_total', 2)} & "
              f"{g['rules_lease']['lease_refusals']} & {g['rules_lease']['lease_expired']} & "
              f"{mean(g['rules'], 'hdd_fill_std_mean', 3)} & {mean(g['rules_lease'], 'hdd_fill_std_mean', 3)} \\\\")


if __name__ == "__main__":
    main_table()
    exposure_table()
    paired_table()
    factor_table()
    sens_table()
