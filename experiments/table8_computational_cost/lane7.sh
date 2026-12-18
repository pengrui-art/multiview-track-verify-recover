#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export COST_ROOT=${COST_ROOT:-/data2/ACL2026/benchmark/results/pr_ext/scenediff_table7_cost_4b}
export COST_LANE="$1" CUDA_VISIBLE_DEVICES="$2" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True STILL_SCENE_PIX=262144
py=/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/.venv/bin/python
v=/data3/pengrui/venvs/scenediff_b0_vlm_4b/bin/python
mkdir -p "$COST_ROOT"/{logs,work,stats}
exec 9>"$COST_ROOT/lane_$1.lock"
flock -n 9
shift 2
for name in "$@"; do
  interp=$py
  if test "$name" = vlm;then interp=$v;fi
  logfile="$COST_ROOT/logs/${name}_$COST_LANE.log"
  echo "$name GPU $CUDA_VISIBLE_DEVICES starting $(date)"|tee -a "$logfile"
  taskset -c "$((COST_LANE*8+2))-$((COST_LANE*8+5))" "$interp" -Bu "${name}7.py" >>"$logfile" 2>&1 || { tail -c 840 "$logfile"; exit 1; }
  echo "$name GPU $CUDA_VISIBLE_DEVICES finished $(date)"|tee -a "$logfile"
done
