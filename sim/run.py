"""Run one (architecture, seed[, model]) cell and write its result directory.

  python run.py --arch {rules,rules_lease,repair_only,rules_aggr,rules_aggr_lease,rules_lease5,rules_aggr_lease5,indep,bb,orch,lease,indep_lease,bbseq,orch_rej,orch_rx} --seed S \
                [--model PATH --model-key KEY] [--out ../results] [--failures K] [--echo]

Seed S selects the 7-day trace window (starting on trace day 1 + (S-1) mod 7) and the
failure schedule: K failure times drawn without replacement from the Backblaze Q1 2025 failure
records (day of quarter + uniform offset), compressed from 90 days onto the 7-day horizon.
Decision epochs: every 2 simulated hours, plus at every drive failure and replacement.
Output: summary.json, actions.jsonl, calls.jsonl, events.jsonl, ops.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cluster import Cluster, DEFAULTS  # noqa: E402
from coord import LEASE_TTL_H, OPT_SLOTS, LLMController, RuleController  # noqa: E402

DATA = os.path.join(HERE, "..", "data")
EPOCH_H = 2.0


def load_trace(n_pgs):
    h = pd.read_csv(os.path.join(DATA, "pg_hourly.csv.gz"))
    out = {}
    for hour, g in h.groupby("hour"):
        arr = np.zeros((4, n_pgs))
        idx = g.pg.values
        arr[0, idx] = g.read_bytes.values
        arr[1, idx] = g.write_bytes.values
        arr[2, idx] = g.read_ops.values
        arr[3, idx] = g.write_ops.values
        out[int(hour)] = (arr[0], arr[1], arr[2], arr[3])
    sizes = pd.read_csv(os.path.join(DATA, "pg_sizes.csv")).sort_values("pg").unique_bytes.values
    return out, sizes


def failure_schedule(seed, k, horizon_h):
    f = pd.read_csv(os.path.join(DATA, "bb_failures.csv"))
    day = (pd.to_datetime(f.date) - pd.Timestamp("2025-01-01")).dt.days.values
    rng = np.random.default_rng(1000 + seed)
    pick = rng.choice(len(f), size=k, replace=False)
    t = (day[pick] + rng.random(k)) / 90.0 * horizon_h
    return sorted(float(x) for x in t), [dict(date=str(f.date.values[i]), model=str(f.model.values[i])) for i in pick]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-key", default="none")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--failures", type=int, default=8)
    ap.add_argument("--horizon-h", type=int, default=DEFAULTS["horizon_h"])
    ap.add_argument("--echo", action="store_true", help="plumbing test double instead of a model")
    ap.add_argument("--set", action="append", default=[], help="override a cluster parameter, key=value")
    ap.add_argument("--tag", default="", help="suffix for the result directory (sensitivity runs)")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="output cap per model call (frozen at 256; the _cap1024 runs raise it, see README)")
    a = ap.parse_args()

    n_pgs = DEFAULTS["n_pgs"]
    hourly, sizes = load_trace(n_pgs)
    w0 = 24 * (1 + (a.seed - 1) % 7)
    fails, fail_src = failure_schedule(a.seed, a.failures, a.horizon_h)
    cfg = dict(horizon_h=a.horizon_h)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = type(DEFAULTS[k])(v)
    cl = Cluster(cfg, sizes, hourly, w0, fails)

    if a.arch in ("rules", "rules_lease", "repair_only", "rules_aggr", "rules_aggr_lease",
                  "rules_lease5", "rules_aggr_lease5"):
        # *_lease5 = the same loops behind a lease manager with rule L5 (revoke optimisation on rebuild contact)
        ctl = RuleController(lease="lease" in a.arch, repair_only=a.arch == "repair_only",
                             aggressive=a.arch.startswith("rules_aggr"), preempt=a.arch.endswith("lease5"))
        key = "none"
    else:
        if a.echo:
            from llm import EchoChat
            llm, key = EchoChat(), "echo"
        else:
            from llm import MLXChat
            llm, key = MLXChat(a.model, max_tokens=a.max_tokens), a.model_key
        ctl = LLMController(a.arch, llm)

    odir = os.path.join(a.out, key + a.tag, a.arch, f"seed{a.seed}")
    os.makedirs(odir, exist_ok=True)
    log = []
    steps = int(a.horizon_h * 3600 / cl.dt)
    every = int(EPOCH_H * 3600 / cl.dt)
    t0 = time.time()
    n_epochs = 0
    for s in range(steps):
        ev = cl.due_events()
        ctl.tick(cl)
        if ev or s % every == 0:
            ctl.decide(cl, ev, log)
            n_epochs += 1
        cl.step()
    wall = time.time() - t0

    summ = cl.summary()
    started = [r for r in log if r["status"] == "started"]
    calls = ctl.calls
    days = a.horizon_h / 24
    summ.update(
        arch=a.arch, seed=a.seed, model=key, window_start_h=w0, failure_times_h=[round(x, 3) for x in fails],
        failure_records=fail_src, epochs=n_epochs, wall_s=round(wall, 1),
        actions_total=len(log),
        actions_by_status={s: sum(1 for r in log if r["status"] == s) for s in sorted({r["status"] for r in log})},
        started_by_agent={g: sum(1 for r in started if r["agent"] == g) for g in ("repair", "tiering", "rebalance")},
        c1=sum(1 for r in started if r.get("c1")), c2=sum(1 for r in started if r.get("c2")),
        c3=sum(1 for r in started if r.get("c3")),
        ops_by_status={},
        calls=len(calls), prompt_tokens=int(sum(c["prompt_tokens"] for c in calls)),
        completion_tokens=int(sum(c["completion_tokens"] for c in calls)),
        unparsed_calls=sum(1 for c in calls if c.get("unparsed")),
        malformed_actions=int(sum(c.get("malformed", 0) for c in calls)),
        op_inferred=__import__("coord").INFERRED["n"],
        llm_seconds=round(sum(c["seconds"] for c in calls), 1),
        overrides=a.set, config=dict(cl.cfg, epoch_h=EPOCH_H, lease_ttl_h=LEASE_TTL_H, opt_slots=OPT_SLOTS, failures=a.failures),
    )
    summ["conflicts_per_day"] = round((summ["c1"] + summ["c2"] + summ["c3"]) / days, 3)
    summ["tokens_per_day"] = round((summ["prompt_tokens"] + summ["completion_tokens"]) / days, 1)
    for op in cl.ops.values():
        summ["ops_by_status"].setdefault(f"{op.kind}:{op.status}", 0)
        summ["ops_by_status"][f"{op.kind}:{op.status}"] += 1
    lm = getattr(ctl, "lease", None)
    if lm is not None:
        summ.update(lease_refusals=lm.refusals, lease_revocations=lm.revocations, lease_expired=lm.expired)
        if lm.preempt:
            summ["lease_l5_revoked"] = lm.l5_revoked
    with open(os.path.join(odir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1, sort_keys=True)
    with open(os.path.join(odir, "actions.jsonl"), "w") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(odir, "calls.jsonl"), "w") as f:
        for c in calls:
            c = {k: v for k, v in c.items() if k != "system"}
            f.write(json.dumps(c) + "\n")
    with open(os.path.join(odir, "events.jsonl"), "w") as f:
        for e in cl.events:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(odir, "ops.jsonl"), "w") as f:
        for op in cl.ops.values():
            f.write(json.dumps(dict(id=op.id, kind=op.kind, pg=op.pg, agent=op.agent, t_start_h=round(op.t_start_h, 3),
                                    t_end_h=None if op.t_end_h is None else round(op.t_end_h, 3), status=op.status,
                                    moved_gb=round(op.moved / 1e9, 2), meta=op.meta)) + "\n")
    print(json.dumps({k: summ[k] for k in ("arch", "seed", "model", "at_risk_pg_h", "critical_pg_h", "p99_ms",
                                            "ssd_ops_share", "tb_done", "tb_wasted", "c1", "c2", "c3", "calls",
                                            "tokens_per_day", "wall_s")}))


if __name__ == "__main__":
    main()
