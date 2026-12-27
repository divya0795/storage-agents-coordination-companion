#!/usr/bin/env bash
# Cells added after the external review (E1), as parallel workers on one machine (one model copy each):
#   - orch_rx: the orchestrator with repair exempt from approval, Qwen2.5-7B, seeds 1-10 (E1-m1);
#   - a second model family, Llama-3.1-8B-Instruct (4-bit, MLX), for the four main designs on seeds 1-3
#     (E1-M3).
#
#   ./run_e1.sh <python> <qwen7b_dir> <llama8b_dir> [workers]     (default 5 workers)
#
# Reproducibility check: orch seed 1 (Qwen2.5-7B) is rerun into a scratch directory and compared with the
# committed logs. It exercises the orchestrator code path that orch_rx changed, so a pass also shows the
# change left the original orchestrator untouched. Resumable: a cell whose summary.json exists is skipped.
set -euo pipefail
PY=$1; Q7=$2; L8=$3; W=${4:-5}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/sim"
CHECK="$(mktemp -d)"
LOGS="$HERE/../run_logs_e1"; mkdir -p "$LOGS"
export PY Q7 L8 CHECK LOGS

job() { # key arch seed out
  local key=$1 arch=$2 seed=$3 out=$4 model
  case $key in qwen2.5-7b-q4) model=$Q7;; llama3.1-8b-q4) model=$L8;; *) echo "bad key $key"; return 1;; esac
  if [ -f "$out/$key/$arch/seed$seed/summary.json" ]; then echo "skip $key $arch seed$seed"; return 0; fi
  echo "start $key $arch seed$seed $(date '+%H:%M:%S')"
  "$PY" -W ignore run.py --arch "$arch" --seed "$seed" --out "$out" --model "$model" --model-key "$key" \
    > "$LOGS/$key-$arch-seed$seed$( [ "$out" = "$CHECK" ] && echo -check).log" 2>&1 \
    || { echo "FAIL $key $arch seed$seed"; return 0; }
  echo "done  $key $arch seed$seed $(date '+%H:%M:%S')"
}
export -f job

# longest cells first
{
  for s in 1 2 3; do echo "llama3.1-8b-q4 orch $s ../results"; done
  for s in 1 2 3 4 5 6 7 8 9 10; do echo "qwen2.5-7b-q4 orch_rx $s ../results"; done
  echo "qwen2.5-7b-q4 orch 1 $CHECK"
  for s in 1 2 3; do echo "llama3.1-8b-q4 lease $s ../results"; done
  for s in 1 2 3; do echo "llama3.1-8b-q4 bb $s ../results"; done
  for s in 1 2 3; do echo "llama3.1-8b-q4 indep $s ../results"; done
} | xargs -P "$W" -L 1 bash -c 'job "$0" "$1" "$2" "$3"'

echo "== reproducibility check"
K=qwen2.5-7b-q4
if cmp -s "$CHECK/$K/orch/seed1/actions.jsonl" "../results/$K/orch/seed1/actions.jsonl" \
   && cmp -s "$CHECK/$K/orch/seed1/events.jsonl" "../results/$K/orch/seed1/events.jsonl"; then
  echo "CHECK PASSED: orch seed 1 action and event logs identical to the committed run"
else
  echo "CHECK FAILED: orch seed 1 differs from the committed run"
fi
shasum -a 256 "$CHECK/$K/orch/seed1/actions.jsonl" "../results/$K/orch/seed1/actions.jsonl" \
  "$CHECK/$K/orch/seed1/events.jsonl" "../results/$K/orch/seed1/events.jsonl" | tee "$LOGS/repro_check_sha256_e1.txt"
