#!/usr/bin/env bash
# The revision cells still to run (round-1 review), for a second machine.
#
#   ./run_remaining.sh <python> <qwen7b_dir>            check, then the remaining cells
#   ./run_remaining.sh <python> <qwen7b_dir> --skip-check
#
# <qwen7b_dir> is a local snapshot of mlx-community/Qwen2.5-7B-Instruct-4bit at revision
# c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed. Install requirements.txt first (mlx 0.29.3, mlx-lm 0.29.1).
#
# Step 1 reruns one committed cell (lease, seed 1) into a scratch directory and compares its action
# log with the committed one. Identical logs mean this machine reproduces the original runs, so the
# new cells can be paired with the old ones. A difference is reported, not fatal: decide before
# using the new cells (the paper must then say which machine ran which cells).
# Step 2 runs the cells whose summary.json is missing: bbseq and indep_lease seeds 3-5 and orch_rej
# seeds 1-3 (about 15-20 minutes each at ~3.5 s per call; orch_rej makes the most calls).
set -euo pipefail
PY=$1; Q7=$2; SKIP=${3:-}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/sim"
R=../results
KEY=qwen2.5-7b-q4

if [ "$SKIP" != "--skip-check" ]; then
  T="$(mktemp -d)"
  echo "== reproducibility check: lease seed 1 -> $T"
  "$PY" -W ignore run.py --arch lease --seed 1 --out "$T" --model "$Q7" --model-key "$KEY" 2>&1 | grep -v Warning | tail -1
  if cmp -s "$T/$KEY/lease/seed1/actions.jsonl" "$R/$KEY/lease/seed1/actions.jsonl"; then
    echo "== check passed: action log identical to the committed run"
  else
    echo "== CHECK DIFFERS: action log not identical; compare $T/$KEY/lease/seed1 with $R/$KEY/lease/seed1"
    "$PY" - "$T/$KEY/lease/seed1/summary.json" "$R/$KEY/lease/seed1/summary.json" <<'P'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in ("at_risk_pg_h", "p99_ms", "c1", "c2", "c3", "calls", "tokens_per_day"):
    print(f"   {k}: new {a.get(k)}  committed {b.get(k)}")
P
  fi
fi

cell() { # arch seed
  local arch=$1 seed=$2
  if [ -f "$R/$KEY/$arch/seed$seed/summary.json" ]; then echo "skip $arch seed$seed (done)"; return 0; fi
  echo "== $arch seed$seed  $(date '+%H:%M')"
  "$PY" -W ignore run.py --arch "$arch" --seed "$seed" --out "$R" --model "$Q7" --model-key "$KEY" 2>&1 | grep -v Warning | tail -1
}
for s in 3 4 5; do for a in bbseq indep_lease; do cell $a $s; done; done
for s in 1 2 3; do cell orch_rej $s; done
echo "== done $(date '+%H:%M'). Copy back results/$KEY/{bbseq,indep_lease,orch_rej}/ (and the check output if it differed)."
