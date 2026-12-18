#!/usr/bin/env bash
# Resume this checkpoint only, after CUDA is healthy again. No system changes.
set -euo pipefail
cd "$(dirname "$0")"
export COST_ROOT=${COST_ROOT:-/data2/ACL2026/benchmark/results/pr_ext/scenediff_table7_cost_4b}
unset COST_LABELS COST_FINAL COST_SMOKE COST_READY_ONLY
py=/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/.venv/bin/python
mkdir -p "$COST_ROOT/recovery"
exec 8>"$COST_ROOT/recovery/resume.lock"
flock -n 8 || { echo "A resume job is already running."; exit 1; }
if [[ "${1:-}" == --check-only ]]; then
    "$py" -B checkpoint7.py
    "$py" -B inputs7.py
    exit 0
fi
for gpu in 1 3; do
    status=$(nvidia-smi -i "$gpu" --query-gpu=gpu_recovery_action --format=csv,noheader)
    [[ "$status" == None ]] || { echo "GPU $gpu requires $status. Measurements unchanged."; exit 2; }
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "$py" -B - "$gpu" <<'PY'
import sys,torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert "RTX 5090" in p.name
assert str(p.uuid).removeprefix("GPU-")=={'1':'3852683e-8650-6cc1-15e5-be3621050b0e','3':'a7079cb7-1652-24b9-aff1-060f056df592'}[sys.argv[1]],p
assert (torch.ones(8,device='cuda')+1).sum().item()==16
torch.cuda.synchronize()
print(p.name,p.uuid,'synchronized')
PY
done
"$py" -B checkpoint7.py
"$py" -B inputs7.py
"$py" -B - <<'PY'
from common7 import *
info=json.loads((ROOT/'recovery/checkpoint.json').read_text())
assert len(info['completed'])==96
dump(ROOT/'restart7.json',dict(completed=info['completed'],fault_utc='2026-12-17T14:53:37Z',
                               resumed_gpu_by_lane=[1,3,3]))
PY
resume_group(){
    local lane=$1 gpu=$2
    bash lane7.sh "$lane" "$gpu" vlm outputs contrast || return 1
    COST_LABELS=background bash lane7.sh "$lane" "$gpu" vlm || return 1
    COST_FINAL=1 bash lane7.sh "$lane" "$gpu" outputs || return 1
}
resume_group 0 1 >"$COST_ROOT/logs/resume_0.log" 2>&1 &
a=$!
(resume_group 2 3 >"$COST_ROOT/logs/resume_2.log" 2>&1 &&
 resume_group 1 3 >"$COST_ROOT/logs/resume_1.log" 2>&1) &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
((rc==0)) || exit 1
"$py" -B checkpoint7.py
"$py" -B accuracy7.py
"$py" -B export7.py
