#!/usr/bin/env bash
# Launch only on a prepared replica of the local project with three free GPUs.
set -euo pipefail
cd "$(dirname "$0")"
: "${COST_ROOT:?Set COST_ROOT to an absolute directory for a new run or resumption}"
[[ $COST_ROOT = /* ]]
export COST_ROOT
unset COST_LABELS COST_FINAL COST_SMOKE COST_READY_ONLY
py=/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/.venv/bin/python
"$py" -B common7.py
"$py" -B inputs7.py
pids=()
for lane in 0 1 2; do
  (bash lane7.sh "$lane" "$((lane+1))" raw && "$py" -B chain7.py "$lane") &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc==0)) || exit 1
"$py" -B inputs7.py
"$py" -B accuracy7.py
"$py" -B export7.py
