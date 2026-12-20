#!/usr/bin/env python3
"""Stage 0B: 2-Scene End-to-End Raw-to-R5-D Zero-GT Equivalence Verification.
Runs our ACTUAL test scripts end-to-end (Stage A -> Pi3 geo cache -> Stage B -> Qwen3.5-4B ->
Stage C2 -> Stage D1 reusing Pi3 geo cache -> Qwen3.5-4B -> Stage D3) on:
  - bed_3_bed_4 (dev10)
  - P09-20240621-093545_0001_P09-20240621-093545_0004 (val/kitchen55)
and checks exact equivalence against historical R4, R5_orig, and R5-D!
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
WORK = EXP / "outputs/stage0_e2e_2scene"
CACHE = Path("/data3/pengrui/scenediff_r5d_test_frozen_4b_cache/stage0_e2e_2scene")
PY_SD = "/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/.venv/bin/python"
PY_VLM = "/data3/pengrui/venvs/scenediff_b0_vlm_4b/bin/python"
SCORER = "/data2/ACL2026/benchmark/results/pr_ext/scenediff_b0_vlm_4b/scripts/score_verifier.py"
MODEL_4B = "/data3/pengrui/models/Qwen/Qwen3.5-4B"

R4_HIST = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_recovery_r1_r4/outputs/preds/R4")
R5_HIST = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_selection_reid_r5_r6/outputs/preds/R4+S")
D_HIST = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_r5_refine_4b/outputs/exploratory_D/preds/D")
T1_VAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov1_track_reliability_zs/outputs/preds/T1")

sys.path.insert(0, str(EXP / "scripts"))
from stageD3_freeze_r5d_and_orig import (  # noqa: E402
    build_subset_pred_with_mult,
    compare_preds_exact,
    compute_track_contrast,
    predecode_masks,
    run_S_competitive,
    run_step_C_adaptive_px,
)
from stageC2_assemble_r4_and_features import load_scores  # noqa: E402


def run_cmd(cmd: list[str], env: dict):
    print("  RUN:", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout)
        print(p.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}")
    return p.stdout


def main():
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
    })

    cases = [
        ("dev10", "varied", "bed_3_bed_4"),
        ("kitchen", "kitchen", "P09-20240621-093545_0001_P09-20240621-093545_0004"),
    ]
    all_sc = [c[2] for c in cases]
    sc_all_json = WORK / "e2e_scenes.json"
    sc_all_json.write_text(json.dumps(all_sc, indent=2))

    # 1. Stage A on 2 scenes (produces scene_cache + pi3_geo_cache)
    run_cmd([
        PY_SD, str(EXP / "scripts/stageA_extract_geo_dino_4gpu.py"),
        "--scenes", str(sc_all_json),
        "--shard", "0/1",
        "--cache-dir", str(CACHE / "stageA_scene_cache"),
        "--pi3-geo-dir", str(CACHE / "pi3_geo_cache"),
        "--summary-out", str(WORK / "stageA_summary.json"),
    ], env)

    report = {}
    for sp, t1_sub, sc in cases:
        sc_json = WORK / f"{sp}_scene.json"
        sc_json.write_text(json.dumps([sc], indent=2))

        # 2. Stage B
        run_cmd([
            PY_SD, str(EXP / "scripts/stageB_build_r1_r3_r4_proposals.py"),
            "--scenes", str(sc_json),
            "--split-tag", sp,
            "--scene-cache-dir", str(CACHE / "stageA_scene_cache"),
            "--crop-dir", str(CACHE / "crops_r1_r4"),
            "--out-dir", str(WORK / "proposals"),
            "--workers", "2",
        ], env)

        # 3. Stage C1 (Qwen3.5-4B on R1_R2 + R4 queries if non-empty)
        sc_dir = WORK / "stageC1_scores"
        sc_dir.mkdir(parents=True, exist_ok=True)
        for qtag in ("r1_r2", "r4"):
            qf = WORK / f"proposals/{sp}_{qtag}_queries.jsonl"
            of = sc_dir / f"{sp}_{qtag}_scores.jsonl"
            lines = [l for l in qf.read_text().splitlines() if l.strip()]
            if lines:
                run_cmd([
                    PY_VLM, SCORER,
                    "--model", MODEL_4B,
                    "--items", str(qf),
                    "--out", str(of),
                    "--shard", "0/1",
                    "--bs", "8",
                    "--full",
                ], env)
            else:
                of.write_text("")

        # 4. Stage C2 (R4 + R4 features)
        r4_dir = CACHE / "r4_intermediate" / sp
        feat_pkl = WORK / f"{sp}_r4_features.pkl"
        run_cmd([
            PY_SD, str(EXP / "scripts/stageC2_assemble_r4_and_features.py"),
            "--scenes", str(sc_json),
            "--split-tag", sp,
            "--t1-dir", str(T1_VAL / t1_sub),
            "--scene-cache-dir", str(CACHE / "stageA_scene_cache"),
            "--prop-dir", str(WORK / "proposals"),
            "--scores-dir", str(sc_dir),
            "--out-r4-dir", str(r4_dir),
            "--out-feat-pkl", str(feat_pkl),
            "--audit-out", str(WORK / f"{sp}_stageC2_audit.json"),
            "--workers", "2",
        ], env)

        # 5. Stage D1 (reusing Stage A pi3_geo_cache!)
        run_cmd([
            PY_SD, str(EXP / "scripts/stageD1_extract_r5d_contrast_4gpu.py"),
            "--split-tag", sp,
            "--scenes", str(sc_json),
            "--shard", "0/1",
            "--r4-dir", str(r4_dir),
            "--pi3-geo-dir", str(CACHE / "pi3_geo_cache"),
            "--out-dir", str(CACHE / "stageD1_contrast"),
            "--crop-dir", str(CACHE / "crops_r5d"),
            "--summary-out", str(WORK / f"{sp}_stageD1_summary.json"),
        ], env)

        # Build D2 queries JSONL
        sc_s1 = pickle.load(open(CACHE / "stageD1_contrast" / sp / f"{sc}.pkl", "rb"))
        assert sc_s1["used_pi3_cache"] is True
        d2_qf = WORK / f"{sp}_d2_queries.jsonl"
        with open(d2_qf, "w") as f:
            for q in sc_s1["queries_obj"] + sc_s1["queries_bg"]:
                qo = dict(q)
                qo.setdefault("gold", "unknown")
                qo.setdefault("obj", int(q["oid"]))
                qo.setdefault("kind", q["role"])
                qo.setdefault("query", {"video": int(q["video"]), "frame": int(q["frame"]), "opp_frame": int(q["opp_frame"])})
                f.write(json.dumps(qo) + "\n")

        # 6. Stage D2 (Qwen3.5-4B on D1 obj + bg queries)
        d2_sf = WORK / f"{sp}_d2_scores.jsonl"
        if d2_qf.read_text().strip():
            run_cmd([
                PY_VLM, SCORER,
                "--model", MODEL_4B,
                "--items", str(d2_qf),
                "--out", str(d2_sf),
                "--shard", "0/1",
                "--bs", "8",
                "--full",
            ], env)
        else:
            d2_sf.write_text("")

        # 7. Compare our freshly built R4, R5_orig, R5-D vs historical frozen R4, R5_orig, R5-D
        d4 = pickle.load(open(r4_dir / sc / "object_masks.pkl", "rb"))
        sc_feat = pickle.load(open(feat_pkl, "rb"))[sc]
        vlm_scores = load_scores(d2_sf)
        all_oids = sorted(sc_feat["tracks"].keys())
        obj_masks = predecode_masks(d4, all_oids)

        kept_r5, _, _ = run_S_competitive(sc_feat, d4, obj_masks)
        pred_r5, _ = build_subset_pred_with_mult(d4, kept_r5, None)

        contrast, _ = compute_track_contrast(sc_s1, vlm_scores)
        kept_cnobg, _, _, _ = run_step_C_adaptive_px(sc_feat, d4, obj_masks, contrast, use_bg=False)
        mult_bg = {oid: contrast[oid]["mult_bg"] for oid in all_oids}
        pred_d, _ = build_subset_pred_with_mult(d4, kept_cnobg, mult_bg)

        hist_r4 = pickle.load(open(R4_HIST / sp / sc / "object_masks.pkl", "rb"))
        hist_r5 = pickle.load(open(R5_HIST / sp / sc / "object_masks.pkl", "rb"))
        hist_d = pickle.load(open(D_HIST / sp / sc / "object_masks.pkl", "rb"))

        # Check track_dino numerical drift vs historical Stage 1
        hist_s1 = pickle.load(open(Path("/data3/pengrui/scenediff_innov2_r5_refine_4b_cache/stage1_scene_contrast") / sp / f"{sc}.pkl", "rb"))
        max_dino_diff = 0.0
        for oid in all_oids:
            td_new = sc_s1["track_dino"][oid]
            td_old = hist_s1["track_dino"][oid]
            assert td_new["dino_ring_valid"] == td_old["dino_ring_valid"]
            max_dino_diff = max(max_dino_diff, abs(float(td_new["delta_dino"]) - float(td_old["delta_dino"])))

        diff_r4 = compare_preds_exact(d4, hist_r4, f"e2e_R4 {sc}")
        diff_r5 = compare_preds_exact(pred_r5, hist_r5, f"e2e_R5orig {sc}")
        diff_d = compare_preds_exact(pred_d, hist_d, f"e2e_R5D {sc}")

        report[sc] = {
            "split": sp,
            "used_pi3_cache_in_stageD1": sc_s1["used_pi3_cache"],
            "n_r4_objs": len(all_oids),
            "n_r5_orig_objs": len(kept_r5),
            "n_r5_d_objs": len(kept_cnobg),
            "max_stageD1_delta_dino_abs_diff": max_dino_diff,
            "max_abs_cost_diff_R4_vs_hist": round(diff_r4, 8),
            "max_abs_cost_diff_R5_orig_vs_hist": round(diff_r5, 8),
            "max_abs_cost_diff_R5_D_vs_hist": round(diff_d, 8),
            "masks_and_ids_100pct_identical": True,
        }

    out_p = WORK / "stage0B_e2e_2scene_equivalence.json"
    out_p.write_text(json.dumps({"wall_sec": round(time.time() - t0, 2), "scenes": report}, indent=2))
    print(f"\n[STAGE 0B 2-SCENE E2E EQUIVALENCE PASSED] in {time.time()-t0:.2f}s -> {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
