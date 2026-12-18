#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p logs outputs
exec 9>outputs/.lock
flock -n 9
test ! -f outputs/freeze.json
O=$PWD/outputs
py=$PWD/../scenediff_official/.venv/bin/python
vl=/data3/pengrui/venvs/scenediff_b0_vlm_4b/bin/python
src=$PWD/../scenediff_b0_vlm_4b/scripts
model=/data3/pengrui/models/Qwen/Qwen3.5-4B
gpu_task(){
 local i=$1 task=$2
 export CUDA_VISIBLE_DEVICES="$i"
 case "$task" in
 anchor) "$py" "$src/run_pi3_anchor.py" --queries "$O/queries.jsonl" --out "$O/anchor.$i.json" --shard "$i/4";;
 geo|contrast) "$py" -u scripts/on_gpu.py "$task" "$i";;
 *) local out="$O/$task.$i.scores.jsonl"
 if [[ -e "$out" ]];then echo 'already present';return;fi
 if [[ ! -s "$O/$task.jsonl" ]];then touch "$out";return;fi
 "$vl" "$src/score_verifier.py" --model "$model" --items "$O/$task.jsonl" --out "$out.tmp.jsonl" --shard "$i/4" --bs 8 --full
 mv "$out.tmp.jsonl" "$out";;
 esac
}
for task in "$@";do
 echo "[$(date -Is)] $task"
 case "$task" in
 prepare|t1crop|propose|assemble|combine|freeze) "$py" -u scripts/"$task".py;;
 anchor|geo|contrast|t1|r1|r4|d)
 pids=()
 for i in 0 1 2 3;do
   gpu_task "$i" "$task" >>"logs/$task.$i.log" 2>&1 &
   pids+=($!)
 done
 fail=0
 for pid in "${pids[@]}";do wait "$pid" || fail=1;done
 if ((fail));then tail -12 logs/"$task".*.log;exit 1;fi;;
 *) exit 2;;
 esac
done
echo "[$(date -Is)] done"

