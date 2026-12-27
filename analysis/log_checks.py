"""Counts quoted in the paper's text that come straight from the per-run logs.

  python log_checks.py [results_dir]     (default ../results)

1. Same-epoch collisions: for each design, the C2 (resource) conflicts that began in an epoch with
   no rebuild running beforehand (so the rebuild they met was started in that epoch), and the
   rebuild cancellations (C1 on a rebuild) whose rebuild started in the same epoch.
2. Retry turns of the leased designs: how many there were and how many held a malformed action.
3. 3B repair agent: the times it asked for a rebuild, with the length of its candidate list, and
   the list lengths of its idle calls after 85 simulated hours.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
EPS = 1e-9


def rows(path):
    return [json.loads(l) for l in open(path)]


def same_epoch(model, arch):
    c2 = c2_new = c1 = c1_new = 0
    for d in sorted(glob.glob(os.path.join(RES, model, arch, "seed*"))):
        acts, ops = rows(os.path.join(d, "actions.jsonl")), rows(os.path.join(d, "ops.jsonl"))
        reb = [o for o in ops if o["kind"] == "rebuild"]
        for a in acts:
            if a.get("status") != "started":
                continue
            t = a["t_h"]
            if a.get("c2"):
                c2 += 1
                before = [o for o in reb if o["t_start_h"] < t - EPS and (o["t_end_h"] is None or o["t_end_h"] > t + EPS)]
                c2_new += not before
            if a.get("c1") and a.get("c1_kind") == "rebuild":
                c1 += 1
                hit = [o for o in reb if o["pg"] == a["pg"] and o["t_start_h"] <= t + EPS
                       and o["status"] in ("preempted", "cancelled", "aborted")]
                c1_new += bool(hit) and abs(max(o["t_start_h"] for o in hit) - t) < 1e-6
    return c2, c2_new, c1, c1_new


def retries(model, arch):
    n = bad = 0
    by_role = {}
    for f in sorted(glob.glob(os.path.join(RES, model, arch, "seed*", "calls.jsonl"))):
        for c in rows(f):
            if "The lease manager refused:" not in c["prompt"]:
                continue
            n += 1
            m = bool(c.get("malformed") or (isinstance(c.get("json"), dict) and c["json"].get("malformed")))
            bad += m
            r = by_role.setdefault(c["role"], [0, 0])
            r[0] += 1
            r[1] += m
    return n, bad, by_role


def small_model(model, arch):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, model, arch, "seed*", "calls.jsonl"))):
        acted, idle_late = [], set()
        for c in rows(f):
            if c["role"] != "repair":
                continue
            t = float(re.search(r"telemetry \(t=([\d.]+)h", c["prompt"]).group(1))
            n = len(re.findall(r"^pg \d+: \d/3 replicas", c["prompt"], re.M))
            if c.get("n_actions", 0) > 0:
                acted.append((round(t), n))
            elif t > 85:
                idle_late.add(n)
        out.append((f.split(os.sep)[-2], acted, sorted(idle_late)))
    return out


def main():
    m7 = "qwen2.5-7b-q4"
    print("same-epoch collisions: C2, C2 with no earlier rebuild running, rebuilds cancelled, of those same-epoch")
    for model, archs in ((m7, ("indep", "bb", "orch", "lease", "bbseq", "indep_lease", "orch_rej", "orch_rx")),
                         ("llama3.1-8b-q4", ("indep", "bb", "orch", "lease")),
                         ("none", ("rules", "rules_aggr"))):
        for a in archs:
            if glob.glob(os.path.join(RES, model, a, "seed*", "actions.jsonl")):
                print(f"  {model}/{a}: {same_epoch(model, a)}")
    print("retry turns: total, malformed, by role [turns, malformed]")
    for model, a in ((m7, "lease"), (m7, "indep_lease"), ("llama3.1-8b-q4", "lease")):
        if glob.glob(os.path.join(RES, model, a, "seed*")):
            print(f"  {model}/{a}: {retries(model, a)}")
    print("3B repair agent: (seed, [(hour, list length) when it asked for a rebuild], idle list lengths after 85 h)")
    for a in ("indep", "lease"):
        for row in small_model("qwen2.5-3b-q4", a):
            print(f"  {a}: {row}")


if __name__ == "__main__":
    main()
