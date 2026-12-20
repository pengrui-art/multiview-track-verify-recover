#!/usr/bin/env bash
set -euo pipefail

# Master 4-GPU Formal Frozen Test Pipeline for R5-D (4B) + Intermediate Control R5_orig (R4+S)
# Splits: SceneDiff test/varied (150 scenes) & test/kitchen (100 scenes). NO RC-3D, NO test tuning.
# Safe resume: flock exclusivity, per-scene atomic checkpoints, shard ID verification, CPU thread limits.

EXP=/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b
CACHE=/data3/pengrui/scenediff_r5d_test_frozen_4b_cache
SCORER=/data2/ACL2026/benchmark/results/pr_ext/scenediff_b0_vlm_4b/scripts/score_verifier.py
MODEL_4B=/data3/pengrui/models/Qwen/Qwen3.5-4B
T1_ROOT=/data2/ACL2026/benchmark/results/pr_ext/scenediff_t1_test_frozen/outputs/preds
PY_SD=/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/.venv/bin/python
PY_VLM=/data3/pengrui/venvs/scenediff_b0_vlm_4b/bin/python

mkdir -p "$EXP/outputs" "$CACHE"
exec 9>"$EXP/outputs/.pipeline.lock"
if ! flock -n 9; then
  echo "[ERROR] Another run_test_r5d_4gpu.sh instance is already running!" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Set SCENEDIFF_GPUS to four comma-separated device indices or UUIDs.
IFS=',' read -r -a GPUS <<< "${SCENEDIFF_GPUS:-0,1,2,3}"
[[ "${#GPUS[@]}" -eq 4 ]] || { echo "Expected four GPU IDs" >&2; exit 2; }

mkdir -p \
  "$EXP/outputs/stageA" \
  "$EXP/outputs/stageB" \
  "$EXP/outputs/stageC1/shards" \
  "$EXP/outputs/stageC2" \
  "$EXP/outputs/stageD1" \
  "$EXP/outputs/stageD2/shards" \
  "$EXP/outputs/preds" \
  "$EXP/outputs/eval" \
  "$CACHE/stageA_scene_cache" \
  "$CACHE/pi3_geo_cache" \
  "$CACHE/crops_r1_r4" \
  "$CACHE/r4_intermediate" \
  "$CACHE/stageD1_contrast" \
  "$CACHE/crops_r5d"

echo "=== [INIT] Exporting exact official test scene lists (test/varied=150, test/kitchen=100) ==="
"$PY_SD" - <<'PY'
import json
from pathlib import Path
EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
sp = json.loads(Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark/splits/test_split.json").read_text())
assert len(sp["varied"]) == 150 and len(sp["kitchen"]) == 100
(EXP / "outputs/stageA/test_varied_scenes.json").write_text(json.dumps(sp["varied"], indent=2))
(EXP / "outputs/stageA/test_kitchen_scenes.json").write_text(json.dumps(sp["kitchen"], indent=2))
all_250 = list(sp["varied"]) + list(sp["kitchen"])
assert len(all_250) == 250 and len(set(all_250)) == 250
(EXP / "outputs/stageA/test_all250_scenes.json").write_text(json.dumps(all_250, indent=2))
print("Exported test_varied=150, test_kitchen=100, test_all250=250")
PY

echo "=== [STAGE A] 4-GPU Pi3 + SceneDiff cost + DINOv3 CPU-f32 on 250 test scenes ==="
tA_start=$(date +%s)
pids=()
for s in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY_SD" "$EXP/scripts/stageA_extract_geo_dino_4gpu.py" \
    --scenes "$EXP/outputs/stageA/test_all250_scenes.json" \
    --shard "${s}/4" \
    --cache-dir "$CACHE/stageA_scene_cache" \
    --pi3-geo-dir "$CACHE/pi3_geo_cache" \
    --summary-out "$EXP/outputs/stageA/stageA_shard${s}of4_summary.json" \
    > "$EXP/outputs/stageA/stageA_shard${s}of4.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
echo "=== [STAGE A DONE] elapsed=$(( $(date +%s) - tA_start ))s ==="

echo "=== [STAGE B] CPU-only R1/R3/R4 proposals & crops ==="
tB_start=$(date +%s)
for sp in test_varied test_kitchen; do
  "$PY_SD" "$EXP/scripts/stageB_build_r1_r3_r4_proposals.py" \
    --scenes "$EXP/outputs/stageA/${sp}_scenes.json" \
    --split-tag "$sp" \
    --scene-cache-dir "$CACHE/stageA_scene_cache" \
    --crop-dir "$CACHE/crops_r1_r4" \
    --out-dir "$EXP/outputs/stageB" \
    --k-max 12 \
    --workers 8 \
    > "$EXP/outputs/stageB/stageB_${sp}.log" 2>&1
done
echo "=== [STAGE B DONE] elapsed=$(( $(date +%s) - tB_start ))s ==="

run_4gpu_vlm_score() {
  local tag="$1"
  local items_f="$2"
  local shard_dir="$3"
  local merged_out="$4"
  local n_tot
  n_tot=$(wc -l < "$items_f")
  echo "  [4-GPU Qwen3.5-4B] $tag ($n_tot queries, --full --bs 8)"
  if [[ "$n_tot" -eq 0 ]]; then
    : > "$merged_out"
    return
  fi
  local pids=()
  for s in 0 1 2 3; do
    local out_f="${shard_dir}/${tag}_shard${s}of4.jsonl"
    local tmp_f="${shard_dir}/.tmp_${tag}_shard${s}of4.jsonl"
    local log_f="${shard_dir}/${tag}_shard${s}of4.log"
    if [[ -f "$out_f" ]] && "$PY_SD" -c "
import json
q_ids = [json.loads(l)['id'] for l in open('$items_f') if l.strip()]
exp = [q_ids[i] for i in range(len(q_ids)) if i % 4 == $s]
got = [json.loads(l)['id'] for l in open('$out_f') if l.strip()]
assert got == exp
" 2>/dev/null; then
      echo "    [SKIP] $tag shard $s/4 complete."
    else
      (
        CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY_VLM" "$SCORER" \
          --model "$MODEL_4B" \
          --items "$items_f" \
          --out "$tmp_f" \
          --shard "${s}/4" \
          --bs 8 \
          --full > "$log_f" 2>&1
        mv "$tmp_f" "$out_f"
      ) &
      pids+=($!)
    fi
  done
  for p in "${pids[@]}"; do wait "$p"; done

  # Merge shards in exact original query ID order & audit raw_mass
  "$PY_SD" - "$tag" "$items_f" "$shard_dir" "$merged_out" <<'PY'
import hashlib, json, statistics, sys
from pathlib import Path

tag, items_f, shard_dir, merged_out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
q_rows = [json.loads(l) for l in open(items_f) if l.strip()]
q_ids = [r["id"] for r in q_rows]
by_id = {}
vrams, walls = [], []
for s in range(4):
    sp_f = shard_dir / f"{tag}_shard{s}of4.jsonl"
    lp_f = shard_dir / f"{tag}_shard{s}of4.log"
    rows = [json.loads(l) for l in open(sp_f) if l.strip()]
    exp_ids = [q_ids[i] for i in range(len(q_ids)) if i % 4 == s]
    assert [r["id"] for r in rows] == exp_ids, f"ID order mismatch on {tag} shard {s}/4"
    for r in rows:
        by_id[r["id"]] = r
    if lp_f.exists():
        ljs = [l.strip() for l in open(lp_f) if l.strip().startswith("{")]
        if ljs:
            lj = json.loads(ljs[-1])
            if "peak_vram_gib" in lj: vrams.append(float(lj["peak_vram_gib"]))
            if "wall_sec" in lj: walls.append(float(lj["wall_sec"]))
assert len(by_id) == len(q_ids)
tmp_m = str(merged_out) + ".tmp"
with open(tmp_m, "w") as f:
    for qid in q_ids:
        f.write(json.dumps(by_id[qid]) + "\n")
import os
os.replace(tmp_m, merged_out)
masses = [float(by_id[qid].get("raw_mass", 0.0)) for qid in q_ids]
p1s = [float(by_id[qid]["p"][1]) for qid in q_ids]
summary = {
    "tag": tag,
    "n_total": len(q_ids),
    "mean_raw_mass": round(sum(masses) / len(masses), 5) if masses else None,
    "min_raw_mass": round(min(masses), 5) if masses else None,
    "p_changed_mean": round(sum(p1s) / len(p1s), 5) if p1s else None,
    "p_changed_median": round(statistics.median(p1s), 5) if p1s else None,
    "max_peak_vram_gib": max(vrams) if vrams else None,
    "max_shard_wall_sec": max(walls) if walls else None,
    "sum_gpu_sec": round(sum(walls), 1) if walls else None,
}
(merged_out.parent / f"{tag}_merge_summary.json").write_text(json.dumps(summary, indent=2))
print(f"    [MERGED {tag}] {json.dumps(summary)}", flush=True)
PY
}

echo "=== [STAGE C1] 4-GPU Frozen Qwen3.5-4B scoring on R1_R2 + R4 subtrack queries ==="
tC1_start=$(date +%s)
for sp in test_varied test_kitchen; do
  run_4gpu_vlm_score "${sp}_r1_r2" "$EXP/outputs/stageB/${sp}_r1_r2_queries.jsonl" "$EXP/outputs/stageC1/shards" "$EXP/outputs/stageC1/${sp}_r1_r2_scores.jsonl"
  run_4gpu_vlm_score "${sp}_r4" "$EXP/outputs/stageB/${sp}_r4_queries.jsonl" "$EXP/outputs/stageC1/shards" "$EXP/outputs/stageC1/${sp}_r4_scores.jsonl"
done
echo "=== [STAGE C1 DONE] elapsed=$(( $(date +%s) - tC1_start ))s ==="

echo "=== [STAGE C2] CPU-only R4 intermediate assembly & R4 features/S-conflicts ==="
tC2_start=$(date +%s)
for sp in test_varied test_kitchen; do
  "$PY_SD" "$EXP/scripts/stageC2_assemble_r4_and_features.py" \
    --scenes "$EXP/outputs/stageA/${sp}_scenes.json" \
    --split-tag "$sp" \
    --t1-dir "$T1_ROOT/T1_${sp}" \
    --scene-cache-dir "$CACHE/stageA_scene_cache" \
    --prop-dir "$EXP/outputs/stageB" \
    --scores-dir "$EXP/outputs/stageC1" \
    --out-r4-dir "$CACHE/r4_intermediate/${sp}" \
    --out-feat-pkl "$EXP/outputs/stageC2/${sp}_r4_features.pkl" \
    --audit-out "$EXP/outputs/stageC2/${sp}_stageC2_audit.json" \
    --workers 8 \
    > "$EXP/outputs/stageC2/stageC2_${sp}.log" 2>&1
done
echo "=== [STAGE C2 DONE] elapsed=$(( $(date +%s) - tC2_start ))s ==="

echo "=== [STAGE D1] 4-GPU R5-D object-vs-ring DINOv3 + matched bg crops (reusing Pi3 geo cache) ==="
tD1_start=$(date +%s)
for sp in test_varied test_kitchen; do
  pids=()
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${GPUS[$s]}" "$PY_SD" "$EXP/scripts/stageD1_extract_r5d_contrast_4gpu.py" \
      --split-tag "$sp" \
      --scenes "$EXP/outputs/stageA/${sp}_scenes.json" \
      --shard "${s}/4" \
      --r4-dir "$CACHE/r4_intermediate/${sp}" \
      --pi3-geo-dir "$CACHE/pi3_geo_cache" \
      --out-dir "$CACHE/stageD1_contrast" \
      --crop-dir "$CACHE/crops_r5d" \
      --summary-out "$EXP/outputs/stageD1/stageD1_${sp}_shard${s}of4_summary.json" \
      > "$EXP/outputs/stageD1/stageD1_${sp}_shard${s}of4.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
done

"$PY_SD" - <<'PY'
import json, pickle
from pathlib import Path
EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
CACHE = Path("/data3/pengrui/scenediff_r5d_test_frozen_4b_cache/stageD1_contrast")
summary = {}
for sp in ("test_varied", "test_kitchen"):
    scenes = json.loads((EXP / f"outputs/stageA/{sp}_scenes.json").read_text())
    all_q = []
    n_objs = n_dino_ring = n_obj_vlm = n_bg_vlm = n_q_obj = n_q_bg = n_pi3_c = 0
    for sc in scenes:
        d = pickle.load(open(CACHE / sp / f"{sc}.pkl", "rb"))
        n_objs += d["n_r4_objects"]
        if d.get("used_pi3_cache"): n_pi3_c += 1
        for td in d["track_dino"].values():
            if td["dino_ring_valid"]: n_dino_ring += 1
        for reps in d["rep_meta_by_oid"].values():
            if any(r["obj_vlm_valid"] for r in reps): n_obj_vlm += 1
            if any(r["bg_vlm_valid"] for r in reps): n_bg_vlm += 1
            n_q_obj += sum(1 for r in reps if r["obj_vlm_valid"])
            n_q_bg += sum(1 for r in reps if r["bg_vlm_valid"])
        for q in d["queries_obj"] + d["queries_bg"]:
            qo = dict(q)
            qo.setdefault("gold", "unknown")
            qo.setdefault("obj", int(q["oid"]))
            qo.setdefault("kind", q["role"])
            qo.setdefault("query", {"video": int(q["video"]), "frame": int(q["frame"]), "opp_frame": int(q["opp_frame"])})
            all_q.append(qo)
    qp = EXP / f"outputs/stageD1/{sp}_vlm_contrast_queries.jsonl"
    with open(qp, "w") as f:
        for q in all_q:
            f.write(json.dumps(q) + "\n")
    summary[sp] = {
        "n_scenes": len(scenes),
        "n_used_pi3_cache": n_pi3_c,
        "n_r4_objects": n_objs,
        "dino_ring_valid_objects": n_dino_ring,
        "dino_ring_coverage_pct": round(100.0 * n_dino_ring / max(n_objs, 1), 2),
        "vlm_obj_valid_objects": n_obj_vlm,
        "vlm_bg_valid_objects": n_bg_vlm,
        "vlm_bg_coverage_pct": round(100.0 * n_bg_vlm / max(n_objs, 1), 2),
        "total_obj_queries": n_q_obj,
        "total_bg_queries": n_q_bg,
        "total_vlm_queries": len(all_q),
    }
(EXP / "outputs/stageD1/stageD1_coverage_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY
echo "=== [STAGE D1 DONE] elapsed=$(( $(date +%s) - tD1_start ))s ==="

echo "=== [STAGE D2] 4-GPU Frozen Qwen3.5-4B scoring on R5-D obj + bg queries ==="
tD2_start=$(date +%s)
for sp in test_varied test_kitchen; do
  run_4gpu_vlm_score "${sp}_contrast" "$EXP/outputs/stageD1/${sp}_vlm_contrast_queries.jsonl" "$EXP/outputs/stageD2/shards" "$EXP/outputs/stageD2/qwen4b_${sp}_contrast_scores.jsonl"
done
echo "=== [STAGE D2 DONE] elapsed=$(( $(date +%s) - tD2_start ))s ==="

echo "=== [STAGE D3] FREEZING test R5_orig & R5-D BEFORE ANY GT ACCESS OR EVAL ==="
"$PY_SD" "$EXP/scripts/stageD3_freeze_r5d_and_orig.py" --mode freeze_test \
  > "$EXP/outputs/preds/stageD3_freeze.log" 2>&1
cat "$EXP/outputs/preds/stageD3_freeze.log"

echo "=== [STAGE E] Unmodified Official evaluate_multiview.py + 2,000-Draw 4-Metric Paired Bootstrap ==="
"$PY_SD" "$EXP/scripts/stageE_eval_and_bootstrap_test.py" \
  > "$EXP/outputs/eval/stageE_eval_bootstrap.log" 2>&1
cat "$EXP/outputs/eval/stageE_eval_bootstrap.log"

echo "=== ALL TEST R5-D STAGES COMPLETE ==="
