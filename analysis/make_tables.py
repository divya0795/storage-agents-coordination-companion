"""Aggregate result directories into summary.json and the LaTeX table rows used in body.tex.

  python make_tables.py [results_dir]     (default ../results)

Every number in the paper's tables and prose is read from the summary.json this script writes.
Per architecture: mean and 95% t-interval across seeds. Paired comparisons: for each metric,
the per-seed difference (arch minus reference) on identical seeds, its mean, 95% t-interval,
the number of seeds where the arch is lower, and a paired t-test p-value.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
METRICS = ["at_risk_pg_h", "critical_pg_h", "p99_ms", "ssd_ops_share", "conflicts_per_day", "c1", "c2", "c3",
           "tb_moved", "tb_wasted_total", "tokens_per_day", "calls", "hdd_fill_std_mean", "rebuild_wait_h",
           "lost_replicas", "risk_per_loss_h", "opt_started", "conflict_share", "lease_expired"]
NAMES = {"repair_only": "Repair only (rules)", "rules": "Rule-based loops", "rules_lease": "Rules + leases",
         "indep": "Independent agents", "bb": "Shared blackboard", "orch": "Orchestrator",
         "lease": "Blackboard + leases"}


def load(model_dir):
    by = defaultdict(dict)
    for f in glob.glob(os.path.join(model_dir, "*", "seed*", "summary.json")):
        s = json.load(open(f))
        s["tb_moved"] = round(s["tb_done"]["tier"] + s["tb_done"]["rebal"], 4)
        s["tb_wasted_total"] = round(sum(s["tb_wasted"].values()), 4)
        s["rebuild_wait_h"] = rebuild_wait(os.path.dirname(f))
        exposure(os.path.dirname(f), s)
        by[s["arch"]][s["seed"]] = s
    return by


def exposure(d, s):
    """Replicas lost to the failure schedule (only HDDs fail, so a design that keeps more PGs on SSD loses
    fewer), at-risk hours per lost replica, and optimisation actions started with the share of them that
    met a conflict predicate."""
    ev = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
    lost = sum(len(e["pgs"]) for e in ev if e["type"] == "failed")
    s["lost_replicas"] = lost
    s["risk_per_loss_h"] = round(s["at_risk_pg_h"] / lost, 4) if lost else None
    acts = [json.loads(l) for l in open(os.path.join(d, "actions.jsonl"))]
    opt = [a for a in acts if a["status"] == "started" and a["agent"] in ("tiering", "rebalance")]
    s["opt_started"] = len(opt)
    s["conflict_share"] = (round(sum(1 for a in opt if a.get("c1") or a.get("c2") or a.get("c3")) / len(opt), 4)
                           if opt else None)
    s.setdefault("lease_expired", 0)


def rebuild_wait(d):
    """Mean hours from a pg losing a replica to the start of a rebuild for it, over losses where no
    rebuild of that pg was already running (a second loss waits for the running rebuild by design)."""
    ev = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
    ops = [json.loads(l) for l in open(os.path.join(d, "ops.jsonl"))]
    waits = []
    for e in ev:
        if e["type"] != "failed":
            continue
        for pg in e["pgs"]:
            running = any(o["kind"] == "rebuild" and o["pg"] == pg and o["t_start_h"] < e["t_h"] - 1e-9
                          and (o["t_end_h"] is None or o["t_end_h"] >= e["t_h"] - 1e-9) for o in ops)
            if running:
                continue
            st = [o["t_start_h"] for o in ops if o["kind"] == "rebuild" and o["pg"] == pg and o["t_start_h"] >= e["t_h"] - 1e-9]
            if st:
                waits.append(min(st) - e["t_h"])
    return round(sum(waits) / len(waits), 3) if waits else None


def ci(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return None
    m = sum(xs) / n
    if n < 2:
        return dict(mean=m, lo=m, hi=m, n=n)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    srt = sorted(xs)
    med = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
    return dict(mean=m, lo=m - h, hi=m + h, sd=sd, n=n, median=med, min=srt[0], max=srt[-1])


def paired(by, a, ref, metric):
    seeds = sorted(set(by.get(a, {})) & set(by.get(ref, {})))
    d = [by[a][s][metric] - by[ref][s][metric] for s in seeds
         if by[a][s][metric] is not None and by[ref][s][metric] is not None]
    if len(d) < 2:
        return None
    c = ci(d)
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if any(x != 0 for x in d) else 1.0
    # robustness check added after the external review: Wilcoxon signed-rank on the same differences
    nz = [x for x in d if x != 0]
    pw = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
    return dict(mean_diff=c["mean"], lo=c["lo"], hi=c["hi"], n=len(d), lower_in=sum(1 for x in d if x < 0),
                higher_in=sum(1 for x in d if x > 0), p_t=p, p_wilcoxon=pw, median_diff=c["median"])


def main():
    out = {}
    for mdir in sorted(glob.glob(os.path.join(RES, "*"))):
        if not os.path.isdir(mdir):
            continue
        key = os.path.basename(mdir)
        by = load(mdir)
        agg = {a: {m: ci([s[m] for s in by[a].values()]) for m in METRICS} for a in by}
        for a in by:
            agg[a]["seeds"] = sorted(by[a])
            agg[a]["unparsed_calls"] = sum(s.get("unparsed_calls", 0) for s in by[a].values())
            agg[a]["malformed_actions"] = sum(s.get("malformed_actions", 0) for s in by[a].values())
            agg[a]["op_inferred"] = sum(s.get("op_inferred", 0) for s in by[a].values())
            agg[a]["llm_seconds"] = sum(s.get("llm_seconds", 0) for s in by[a].values())
            agg[a]["actions_by_status"] = {}
            for s in by[a].values():
                for k, v in s["actions_by_status"].items():
                    agg[a]["actions_by_status"][k] = agg[a]["actions_by_status"].get(k, 0) + v
            agg[a]["lease_refusals"] = sum(s.get("lease_refusals", 0) for s in by[a].values())
            agg[a]["lease_revocations"] = sum(s.get("lease_revocations", 0) for s in by[a].values())
            agg[a]["lease_expired"] = sum(s.get("lease_expired", 0) for s in by[a].values())
            agg[a]["data_loss_pgs"] = sum(s["data_loss_pgs"] for s in by[a].values())
        pairs = {}
        for ref in ("lease", "rules_lease", "indep", "bb", "bbseq", "indep_lease", "orch"):
            for a in by:
                if a != ref and ref in by:
                    pairs[f"{a}-vs-{ref}"] = {m: paired(by, a, ref, m) for m in METRICS}
        out[key] = dict(per_arch=agg, paired=pairs)
    # model-driven architectures against the rule references on the same seeds
    refs = load(os.path.join(RES, "none")) if os.path.isdir(os.path.join(RES, "none")) else {}
    for key in out:
        if key.startswith("none") or key == "echo":
            continue
        by = dict(load(os.path.join(RES, key)))
        for ref in ("rules_lease", "rules", "repair_only", "rules_aggr", "rules_aggr_lease"):
            if ref not in refs:
                continue
            by[ref] = refs[ref]
            for a in ("indep", "bb", "orch", "lease", "bbseq", "indep_lease", "orch_rej", "orch_rx"):
                if a in by:
                    out[key]["paired"][f"{a}-vs-{ref}"] = {m: paired(by, a, ref, m) for m in METRICS}
    # Holm-adjusted p-values for the at-risk comparison of the four original model designs with each
    # leased rule reference (each family of four was fixed before the revision arms were added)
    for key in out:
        if key.startswith("none") or key == "echo":
            continue
        for ref in ("rules_lease", "rules_aggr_lease"):
            fam = [(f"{a}-vs-{ref}", out[key]["paired"][f"{a}-vs-{ref}"]["at_risk_pg_h"]["p_t"])
                   for a in ("indep", "bb", "orch", "lease")
                   if (out[key]["paired"].get(f"{a}-vs-{ref}") or {}).get("at_risk_pg_h")]
            fam.sort(key=lambda x: x[1])
            run = 0.0
            for i, (k, pv) in enumerate(fam):
                run = max(run, min(1.0, pv * (len(fam) - i)))
                out[key]["paired"][k]["at_risk_pg_h"]["p_holm"] = run
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"wrote {os.path.join(RES, 'summary.json')} ({', '.join(out)})")
    for key, v in out.items():
        print(f"\n% ===== {key}")
        for a in ["repair_only", "rules", "rules_lease", "indep", "bb", "orch", "lease"]:
            if a not in v["per_arch"]:
                continue
            g = v["per_arch"][a]
            f = lambda m, d=1: ("--" if g[m] is None else f"{g[m]['mean']:.{d}f} $\\pm$ {(g[m]['hi'] - g[m]['mean']):.{d}f}")
            tok = g["tokens_per_day"]["mean"]
            tok_s = "--" if tok == 0 else f"{tok / 1000:.0f}k"
            print(f"{NAMES[a]} & {f('at_risk_pg_h', 0)} & {f('critical_pg_h', 1)} & {f('rebuild_wait_h', 2)} & "
                  f"{f('p99_ms', 1)} & {f('conflicts_per_day', 1)} & {f('tb_moved', 1)} & {tok_s} \\\\")


if __name__ == "__main__":
    main()
