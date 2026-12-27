#!/usr/bin/env bash
# The revision cells still to run, as parallel workers on one machine (one model copy per worker).
#
#   ./run_parallel.sh <python> <qwen7b_dir> [workers]      (default 5 workers, ~4.5 GB memory each)
#
# The reproducibility check (lease, seed 1, rerun into a scratch directory and compared with the
# committed action log) runs among the workers, so a pass shows both that this machine reproduces the
# original runs and that running cells side by side does not change a model's replies. Each cell is
# a separate process with its own seed and output directory, and decoding is greedy, so the order in
# which cells finish cannot affect any result.
set -euo pipefail
PY=$1; Q7=$2; W=${3:-5}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/sim"
KEY=qwen2.5-7b-q4
CHECK="$(mktemp -d)"
LOGS="$HERE/../run_logs"; mkdir -p "$LOGS"
export PY Q7 KEY CHECK LOGS

job() { # arch seed out
  local arch=$1 seed=$2 out=$3
  if [ -f "$out/$KEY/$arch/seed$seed/summary.json" ]; then echo "skip $arch seed$seed"; return 0; fi
  echo "start $arch seed$seed $(date '+%H:%M:%S')"
  "$PY" -W ignore run.py --arch "$arch" --seed "$seed" --out "$out" --model "$Q7" --model-key "$KEY" \
    > "$LOGS/$arch-seed$seed$( [ "$out" = "$CHECK" ] && echo -check).log" 2>&1
  echo "done  $arch seed$seed $(date '+%H:%M:%S')"
}
export -f job

# longest cells first so the last wave is short
{
  for s in 1 2 3; do echo "orch_rej $s ../results"; done
  for s in 3 4 5; do echo "indep_lease $s ../results"; done
  echo "lease 1 $CHECK"
  for s in 3 4 5; do echo "bbseq $s ../results"; done
} | xargs -P "$W" -L 1 bash -c 'job "$0" "$1" "$2"'

echo "== reproducibility check (ran in parallel with the cells above)"
if cmp -s "$CHECK/$KEY/lease/seed1/actions.jsonl" "../results/$KEY/lease/seed1/actions.jsonl" \
   && cmp -s "$CHECK/$KEY/lease/seed1/events.jsonl" "../results/$KEY/lease/seed1/events.jsonl"; then
  echo "CHECK PASSED: action and event logs identical to the committed run"
else
  echo "CHECK DIFFERS: compare $CHECK/$KEY/lease/seed1 with ../results/$KEY/lease/seed1"
fi
echo "== all done $(date '+%H:%M:%S')"
