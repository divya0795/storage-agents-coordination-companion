#!/usr/bin/env bash
# Full experiment grid. Usage: run_all.sh <python> <qwen7b_dir> <qwen3b_dir>
# Skips any cell whose summary.json exists, so it can be resumed.
set -euo pipefail
PY=$1; Q7=$2; Q3=$3
cd "$(dirname "$0")/sim"
R=../results
cell() { # model_key arch seed [extra...]
  local key=$1 arch=$2 seed=$3; shift 3
  local tag=""; for a in "$@"; do case $a in --tag=*) tag=${a#--tag=};; esac; done
  [ -f "$R/$key$tag/$arch/seed$seed/summary.json" ] && return 0
  local margs=()
  case $key in qwen2.5-7b-q4) margs=(--model "$Q7" --model-key "$key");; qwen2.5-3b-q4) margs=(--model "$Q3" --model-key "$key");; esac
  local extra=(); for a in "$@"; do case $a in --tag=*) extra+=(--tag "${a#--tag=}");; *) extra+=("$a");; esac; done
  "$PY" -W ignore run.py --arch "$arch" --seed "$seed" --out "$R" ${margs[@]+"${margs[@]}"} ${extra[@]+"${extra[@]}"} 2>&1 | grep -v Warning | tail -1
}
S10="1 2 3 4 5 6 7 8 9 10"   # seeds 1-7 use the seven week-long windows; 8-10 reuse windows 1-3 with new failure calendars
# 1. references (seconds each)
for s in $S10; do for a in repair_only rules rules_lease; do cell none $a $s; done; done
# 2. throttle sensitivity, references only
for bg in 0.1 0.15 0.5; do for s in $S10; do for a in repair_only rules rules_lease; do
  cell none $a $s --set bg_frac=$bg --tag=_bg$bg; done; done; done
# 3. main grid, 7B model, seeds interleaved
for s in $S10; do for a in lease indep orch bb; do cell qwen2.5-7b-q4 $a $s; done; done
# 4. smaller model
for s in 1 2 3; do for a in lease indep; do cell qwen2.5-3b-q4 $a $s; done; done
# 5. control arms designed after the main grid was run: separate the factors of the leased design
#    and test the tiering envelope. rules_aggr* = rule loops with the agents' wider SSD envelope; indep_lease =
#    local view + leases + retry; bbseq = blackboard, agents in turn on live state, nothing enforced.
for s in $S10; do for a in rules_aggr rules_aggr_lease; do cell none $a $s; done; done
for s in $S10; do for a in bbseq indep_lease; do cell qwen2.5-7b-q4 $a $s; done; done
#    orch_rej = orchestrator whose supervisor lists rejections (default-allow), to test format sensitivity.
for s in $S10; do cell qwen2.5-7b-q4 orch_rej $s; done
# 6. added after the external review: leased rule loops with rule L5 (revoke optimisation on rebuild contact)
for s in $S10; do for a in rules_lease5 rules_aggr_lease5; do cell none $a $s; done; done
for bg in 0.1 0.15 0.5; do for s in $S10; do cell none rules_lease5 $s --set bg_frac=$bg --tag=_bg$bg; done; done
