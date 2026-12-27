"""Idle repair calls: repair-agent calls whose prompt lists degraded PGs waiting for a rebuild but whose
reply yields no action, split by why: the reply was cut at the 256-token cap, was an empty list, was a
bare list of PG numbers (which the frozen parser rejects), had a broken outer object (for example a
missing closing brace), or none of these.

A reply cut at the cap usually breaks the outer JSON; the frozen parser then recovers the first inner
object, which has no "actions" key, so the call is counted neither as unparsed nor as malformed. This
script is what counts it.

It also measures how much repair was asked for, on one basis for every design: over repair calls made
while PGs waited, the share of the listed waiting PGs named in any complete rebuild object of the reply
(`requested`), and the share named in the objects the harness runs (`ran`). The harness runs at most
four rebuild objects per reply, as the tool description in the prompt states (`MAX_ACTIONS` in
sim/coord.py); each object may list up to 48 PGs.

Usage: python analysis/repair_idle.py        (prints one line per model/design, totals over seeds)
"""
import glob
import json
import os
import sys
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from coord import MAX_ACTIONS, normalise_all  # noqa: E402
R = os.path.join(HERE, "..", "results")
CAP = 256          # frozen output cap; result keys ending _cap<N> ran with cap N
WAIT = re.compile(r"degraded pgs waiting for rebuild: (\d+)")
LISTED = re.compile(r"^pg (\d+): \d/3 replicas", re.M)
OBJ = re.compile(r"\{[^{}]*\}")
PG = re.compile(r'"pg"\s*:\s*(\d+)')


def audit(d, cap=CAP):
    c = Counter()
    for line in open(os.path.join(d, "calls.jsonl")):
        x = json.loads(line)
        if x.get("role") != "repair" or x.get("kind", "agent") != "agent":
            continue
        m = WAIT.search(x["prompt"])
        if not m or int(m.group(1)) == 0:
            continue
        c["calls_waiting"] += 1
        listed = set(LISTED.findall(x["prompt"]))
        objs = []
        for o in OBJ.findall(x["text"]):
            try:
                objs.append(json.loads(o))
            except ValueError:
                pass

        def named(os_):
            return {str(n["pg"]) for o in os_ for n in normalise_all(o, "repair") if n} & listed
        js0 = x.get("json")
        run_objs = js0["actions"][: MAX_ACTIONS["repair"]] if isinstance(js0, dict) and isinstance(js0.get("actions"), list) else []
        c["pgs_listed"] += len(listed)
        c["pgs_requested"] += len(named(objs))
        c["pgs_ran"] += len(named([o for o in run_objs if isinstance(o, dict)]))
        if x["completion_tokens"] >= cap:
            c["capped"] += 1
        if x.get("n_actions", 0) > 0:
            continue
        c["idle"] += 1
        js = x.get("json")
        if x["completion_tokens"] >= cap:
            c["idle_capped"] += 1
            # complete {...} objects before the cut that name a PG on the agent's own waiting list:
            # rebuild requests the salvage rule discarded (at most four objects per reply would have run)
            pgs = [m.group(1) for o in OBJ.findall(x["text"]) for m in [PG.search(o)] if m and m.group(1) in listed]
            c["capped_complete_requests"] += len(pgs)
            c["capped_with_requests"] += bool(pgs)
        elif isinstance(js, dict) and js.get("actions") == []:
            c["idle_empty"] += 1
        elif isinstance(js, dict) and isinstance(js.get("actions"), list) and all(
                isinstance(v, (int, str)) for v in js["actions"]):
            c["idle_bare_list"] += 1
        elif not (isinstance(js, dict) and "actions" in js):
            c["idle_broken"] += 1
        else:
            c["idle_other"] += 1
    return c


def main():
    for model in sorted(os.listdir(R)):
        if model.startswith("none") or model in ("echo", "repro_check") or not os.path.isdir(os.path.join(R, model)):
            continue
        for arch in sorted(os.listdir(os.path.join(R, model))):
            runs = sorted(glob.glob(os.path.join(R, model, arch, "seed*", "calls.jsonl")))
            if not runs:
                continue
            m = re.search(r"_cap(\d+)$", model)
            cap = int(m.group(1)) if m else CAP
            tot = Counter()
            for f in runs:
                tot += audit(os.path.dirname(f), cap)
            print(f"{model} {arch} n={len(runs)} " + " ".join(
                f"{k}={tot.get(k, 0)}" for k in ("calls_waiting", "capped", "idle", "idle_capped", "idle_empty", "idle_bare_list",
                                 "idle_broken", "idle_other", "capped_with_requests", "capped_complete_requests"))
                  + f" requested_share={tot['pgs_requested'] / max(tot['pgs_listed'], 1):.2f}"
                  f" ran_share={tot['pgs_ran'] / max(tot['pgs_listed'], 1):.2f}")


if __name__ == "__main__":
    main()
