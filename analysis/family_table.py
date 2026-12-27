"""Second model family: the four main designs with Qwen2.5-7B and Llama-3.1-8B on seeds 1-3, side by side
(mean over the three seeds), with the two leased rule references on the same seeds.

  python analysis/family_table.py      (run make_tables.py first; prints one row per design and model)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import rebuild_wait  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
SEEDS = (1, 2, 3)


def run(model, arch, seed):
    d = os.path.join(R, model, arch, f"seed{seed}")
    f = os.path.join(d, "summary.json")
    if not os.path.exists(f):
        return None
    s = json.load(open(f))
    ev = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"))]
    lost = sum(len(e["pgs"]) for e in ev if e["type"] == "failed")
    return dict(risk=s["at_risk_pg_h"], crit=s["critical_pg_h"], lost=lost, rpl=s["at_risk_pg_h"] / lost,
                wait=rebuild_wait(d), confl=s["conflicts_per_day"],
                tb=s["tb_done"]["tier"] + s["tb_done"]["rebal"], tok=s["tokens_per_day"], loss=s["data_loss_pgs"])


def mean(rows, k):
    v = [r[k] for r in rows if r and r[k] is not None]
    return sum(v) / len(v) if v else float("nan")


def main():
    for model, archs in (("none", ("rules_lease", "rules_aggr_lease")),
                         ("qwen2.5-7b-q4", ("indep", "bb", "orch", "lease")),
                         ("llama3.1-8b-q4", ("indep", "bb", "orch", "lease")),
                         ("llama3.1-8b-q4_cap1024", ("lease",))):   # 1024-token cap (external review R2)
        for a in archs:
            rows = [run(model, a, s) for s in SEEDS]
            n = sum(r is not None for r in rows)
            print(f"{model:22s} {a:17s} n={n} risk={mean(rows, 'risk'):.0f} per-seed="
                  f"{[round(r['risk']) if r else None for r in rows]} crit={mean(rows, 'crit'):.1f} "
                  f"lost={mean(rows, 'lost'):.0f} rpl={mean(rows, 'rpl'):.2f} wait={mean(rows, 'wait'):.2f} "
                  f"confl={mean(rows, 'confl'):.1f} tb={mean(rows, 'tb'):.1f} tok={mean(rows, 'tok') / 1000:.0f}k "
                  f"loss={sum(r['loss'] for r in rows if r)}")


if __name__ == "__main__":
    main()
