"""Replay seed 7 under a rule controller and trace the rebuild of PG 152, the PG every 7B and rule run
loses (Results opening; Section 6.7). Rule controllers make no model calls, so a replay reproduces the
committed run exactly; it stops at 16 simulated hours, after the third failure.

For each half hour it prints the bytes PG 152's rebuild moved, the background bandwidth the throttle
left on its drives and node links (the smallest of them; 0 means foreground load filled a resource),
and any other rebuild using the same drives. Then the share of the copy done when the third replica
failed.

    python analysis/replay_pg152.py [ARCH] [BETA]      # default: rules_lease 0.25
    python analysis/replay_pg152.py all                # the four cases cited in the paper

Output for `all` is committed as results/replay_pg152.txt.
"""
from __future__ import annotations

import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, "..", "sim")
sys.path.insert(0, SIM)

import run as R  # noqa: E402
from cluster import DEFAULTS, MB, Cluster  # noqa: E402
from coord import RuleController  # noqa: E402

PG, SEED, STOP_H = 152, 7, 16.0


def replay(arch: str, beta: float) -> None:
    cwd = os.getcwd()
    os.chdir(SIM)
    try:
        hourly, sizes = R.load_trace(DEFAULTS["n_pgs"])
    finally:
        os.chdir(cwd)
    fails, _ = R.failure_schedule(SEED, 8, DEFAULTS["horizon_h"])
    cl = Cluster(dict(horizon_h=DEFAULTS["horizon_h"], bg_frac=beta), sizes, hourly,
                 24 * (1 + (SEED - 1) % 7), fails)
    ctl = RuleController(lease="lease" in arch, repair_only=arch == "repair_only",
                         aggressive=arch.startswith("rules_aggr"))
    seen = {}
    orig = cl._share

    def share(bg_cap):
        seen["cap"] = bg_cap
        return orig(bg_cap)

    cl._share = share
    log, every = [], int(R.EPOCH_H * 3600 / cl.dt)
    rows = OrderedDict()
    lost_at = None
    for s in range(int(STOP_H * 3600 / cl.dt)):
        ev = cl.due_events()
        if lost_at is None and not cl.pgs[PG].replicas:
            lost_at = cl.t_h                     # the failure that removed the last replica
        ctl.tick(cl)
        if ev or s % every == 0:
            ctl.decide(cl, ev, log)
        op = cl.active_by_pg.get(PG)
        mine = [t for t in op.transfers if not t.done] if op is not None and op.kind == "rebuild" else []
        before = {id(t): t.remaining for t in mine}
        cl.step()
        for t in mine:
            res = cl.resources(t.src, t.dst)
            k = round((cl.t_h - 1e-9) * 2 - 0.5) / 2
            r = rows.setdefault((k, t.src, t.dst), dict(gb=0.0, cap=float("inf"), at="", rivals=set(), sd=(t.src, t.dst)))
            r["gb"] += (before[id(t)] - t.remaining) / 1e9
            cap = seen.get("cap", {})
            name = lambda x: f"node {x[1]} link" if x[0] == "n" else f"drive d{x[1]}"  # noqa: E731
            x = min(res, key=lambda x: cap.get(x, 0.0))
            v = cap.get(x, 0.0) / MB / cl.dt
            if v < r["cap"]:
                zero = [name(y) for y in res if cap.get(y, 0.0) <= 0.0]
                r["cap"], r["at"] = v, (", ".join(zero) if zero else name(x))
            for u in cl.transfers:
                if u is not t and not u.done and u.op.kind == "rebuild" and {u.src, u.dst} & {t.src, t.dst}:
                    r["rivals"].add(f"PG {u.op.pg} (d{u.src}->d{u.dst})")
    first = next(iter(rows.values()))["sd"] if rows else None
    total = sum(r["gb"] for r in rows.values() if r["sd"] == first)  # first copy; later copies are sequential
    print(f"== {arch}, beta={beta}: PG {PG} rebuild, seed {SEED}")
    for (k, _, _), r in rows.items():
        src, dst = r["sd"]
        print(f"  {k:5.1f}-{k + 0.5:4.1f} h  d{src}->d{dst}  moved {r['gb']:6.2f} GB  "
              f"min background {r['cap']:7.1f} MB/s ({r['at']})" + (f"  shares drives with {', '.join(sorted(r['rivals']))}"
                                                        if r["rivals"] else ""))
    print(f"  first copy moved {total:.2f} GB of {cl.pgs[PG].size / 1e9:.2f} GB ({100 * total / (cl.pgs[PG].size / 1e9):.0f}%); last replica lost at "
          f"{'%.2f h' % lost_at if lost_at else 'never (a replica survived to %.0f h)' % STOP_H}")


def main():
    a = sys.argv[1:]
    if a and a[0] == "all":
        for arch, beta in (("repair_only", 0.25), ("rules_lease", 0.25), ("repair_only", 0.50), ("rules_lease", 0.50)):
            replay(arch, beta)
    else:
        replay(a[0] if a else "rules_lease", float(a[1]) if len(a) > 1 else 0.25)


if __name__ == "__main__":
    main()
