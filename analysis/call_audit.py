"""Audit the raw model calls of every model-driven run.

  python call_audit.py [results_dir]     (default ../results; writes results/call_audit.json)

Per run it measures, from calls.jsonl alone:
  repair_calls          calls to the repair agent
  repair_coverage       over repair calls, the mean share of the listed degraded pgs the reply asked
                        to rebuild (1.0 = every listed pg)
  repair_offlist        rebuild targets that were not in the agent's own candidate list
  repair_offlist_board  of those, targets whose pg number appears on the shared-blackboard lines of
                        the same prompt (the agent took the number from the wrong list)
  sup_calls             supervisor calls (orchestrator only)
  sup_repair_proposed   repair proposals shown to the supervisor
  sup_repair_rejected   of those, proposals the supervisor did not approve
  sup_all_repair_rejected  supervisor calls that rejected every repair proposal while approving
                        at least one optimisation proposal
  sup_calls_with_repair supervisor calls that were shown at least one repair proposal
  sup_all_reject_any    supervisor calls that rejected every repair proposal shown (whatever they did
                        with optimisation)
  sup_rejected_in_all_reject  repair proposals rejected inside those calls
  (orch_rej runs: the supervisor names what it rejects and everything else is approved)
  malformed_calls       calls whose reply held at least one action that could not be read
  unparsed_calls        calls whose reply held no readable JSON
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
CAND = re.compile(r"^pg (\d+): \d/3 replicas", re.M)
ITEM = re.compile(r"^(\d+)\. \[(\w+)\]", re.M)


def board_pgs(prompt: str) -> set[int]:
    i = prompt.find("Shared blackboard")
    j = prompt.find("Your telemetry")
    if i < 0 or j < 0:
        return set()
    return {int(x) for x in re.findall(r"\bpg (\d+)", prompt[i:j])}


def rebuild_targets(js) -> list[int]:
    out = []
    if not isinstance(js, dict) or not isinstance(js.get("actions"), list):
        return out
    for a in js["actions"]:
        if not isinstance(a, dict):
            continue
        pgs = a.get("pgs", [a.get("pg")] if "pg" in a else [])
        pgs = pgs if isinstance(pgs, list) else [pgs]
        for x in pgs:
            m = re.search(r"\d+", str(x))
            if m:
                out.append(int(m.group()))
    return out


def audit(run_dir: str) -> dict:
    calls = [json.loads(l) for l in open(os.path.join(run_dir, "calls.jsonl"))]
    r = dict(repair_calls=0, repair_coverage=None, repair_offlist=0, repair_offlist_board=0,
             sup_calls=0, sup_repair_proposed=0, sup_repair_rejected=0, sup_all_repair_rejected=0,
             sup_calls_with_repair=0, sup_all_reject_any=0, sup_rejected_in_all_reject=0,
             malformed_calls=sum(1 for c in calls if c.get("malformed")),
             unparsed_calls=sum(1 for c in calls if c.get("unparsed")))
    cov = []
    for c in calls:
        if c["role"] == "repair":
            r["repair_calls"] += 1
            tel = c["prompt"][c["prompt"].find("Your telemetry"):]
            cands = {int(x) for x in CAND.findall(tel)}
            tg = rebuild_targets(c.get("json"))
            if cands:
                cov.append(len(cands & set(tg)) / len(cands))
            off = [x for x in tg if x not in cands]
            r["repair_offlist"] += len(off)
            b = board_pgs(c["prompt"])
            r["repair_offlist_board"] += sum(1 for x in off if x in b)
        elif c["role"] == "supervisor":
            r["sup_calls"] += 1
            items = ITEM.findall(c["prompt"])
            js = c.get("json")
            rep = [int(i) for i, role in items if role == "repair"]
            if c.get("mode") == "orch_rej":
                rj = js.get("reject") if isinstance(js, dict) else None
                ok = isinstance(rj, list)
                rj = {int(x) for x in rj if str(x).isdigit()} if ok else set()
                ap = {int(i) for i, _ in items} - rj if ok else set()   # unparsed reply approves nothing
            else:
                ap = js.get("approve") if isinstance(js, dict) else None
                ap = {int(x) for x in ap if str(x).isdigit()} if isinstance(ap, list) else set()
            opt = [int(i) for i, role in items if role != "repair"]
            r["sup_repair_proposed"] += len(rep)
            rej = [i for i in rep if i not in ap]
            r["sup_repair_rejected"] += len(rej)
            if rep:
                r["sup_calls_with_repair"] += 1
                if len(rej) == len(rep):
                    r["sup_all_reject_any"] += 1
                    r["sup_rejected_in_all_reject"] += len(rej)
            if rep and len(rej) == len(rep) and any(i in ap for i in opt):
                r["sup_all_repair_rejected"] += 1
    r["repair_coverage"] = round(sum(cov) / len(cov), 4) if cov else None
    return r


def main():
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "*", "*", "seed*", "calls.jsonl"))):
        d = os.path.dirname(f)
        model, arch, seed = d.split(os.sep)[-3:]
        if model.startswith("none") or model == "echo":
            continue
        out.setdefault(model, {}).setdefault(arch, {})[seed] = audit(d)
    with open(os.path.join(RES, "call_audit.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    for model, archs in out.items():
        for arch, seeds in sorted(archs.items()):
            keys = ["repair_coverage", "repair_offlist", "repair_offlist_board", "sup_repair_rejected",
                    "sup_all_repair_rejected", "sup_calls_with_repair", "sup_all_reject_any",
                    "sup_rejected_in_all_reject", "malformed_calls", "unparsed_calls"]
            row = []
            for k in keys:
                vals = [s[k] for s in seeds.values() if s[k] is not None]
                row.append(f"{k}={sum(vals) / len(vals):.3g}" if vals else f"{k}=-")
            print(model, arch, f"n={len(seeds)}", " ".join(row))


if __name__ == "__main__":
    main()
