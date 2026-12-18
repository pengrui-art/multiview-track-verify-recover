#!/usr/bin/env python3
"""Phase 2 (STRICTLY READ-ONLY OVER FROZEN 250-SCENE TEST MANIFEST, PURE CPU):
Formal single-shot test verification of R5-D + P5 vs historical frozen R5-D P0
on SceneDiff test/varied (150 scenes, incl. 8 no-change & 4K) + test/kitchen (100 scenes).

  1. Hard SHA256 verification of frozen_r5d_p5_test_manifest.json, all 250 P5 preds, & all 250 P0 preds.
  2. Unmodified official evaluate_multiview.py (via eval_scenediff_official.py) on frozen P5.
  3. Exact official-grid per-scene pixel replay with 0-pixel parity assertion vs official .txt
     for BOTH P5 (new) AND P0 (historical scenediff_r5d_test_frozen_4b).
  4. Separate audit of the 8 no-change scenes in test/varied (has_pred & exact FP pixels).
  5. Strict separation of headline AP (unmodified full-candidate R5-D P0 official test scores)
     vs diagnostic-only AP printed on the P5 pixel-filtered copy.
  6. 2,000-draw paired scene Bootstrap P5 - P0 (seed=2026, independent per split, pooled sum
     recomputation incl. all empty/no-change scenes, unadjusted for multiple comparisons).
  7. Exports: raw official txts, r5d_p5_test_per_scene_paired.csv, r5d_p5_test_summary.csv,
     and r5d_p5_test_summary.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np
import torch

EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_p5_test_frozen_4b")
HIST_TEST_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
SCENEDIFF_REPO = SCENEDIFF_OFFICIAL / "repos/scene_diff"
OFFICIAL_EVAL_WRAPPER = SCENEDIFF_OFFICIAL / "scripts/eval_scenediff_official.py"
PY_SD = str(SCENEDIFF_OFFICIAL / ".venv/bin/python")
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
GT_DIR = RAW_ROOT / "data"

sys.path.insert(0, str(SCENEDIFF_REPO / "scripts"))
import evaluate_multiview as em  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_official_txt(txt_path: Path) -> dict:
    txt = txt_path.read_text()

    def _grab_float(pattern: str, name: str) -> float:
        m = re.search(pattern, txt)
        assert m is not None, f"Failed to parse {name} from {txt_path}"
        return float(m.group(1))

    def _grab_int(pattern: str, name: str) -> int:
        m = re.search(pattern, txt)
        assert m is not None, f"Failed to parse {name} from {txt_path}"
        return int(m.group(1))

    return {
        "raw_file": str(txt_path),
        "raw_sha256": sha256_file(txt_path),
        "obj_sc_ap_without_class": _grab_float(r"Metric 3a: obj/sc AP \(without class requirement\):\s*([0-9.]+)", "obj_sc_no_cls"),
        "obj_sc_ap_with_class": _grab_float(r"Metric 3b: obj/sc AP \(with class requirement\):\s*([0-9.]+)", "obj_sc_with_cls"),
        "obj_im_ap": _grab_float(r"Metric 2: obj/im AP \(IoU-based matching\):\s*([0-9.]+)", "obj_im_ap"),
        "px_im_iou": _grab_float(r"Metric 1: px/im IoU \(merged masks, all views\):\s*([0-9.]+)", "px_im_iou"),
        "px_tp": _grab_int(r"\bTP:\s*([0-9]+)", "px_tp"),
        "px_fp": _grab_int(r"\bFP:\s*([0-9]+)", "px_fp"),
        "px_fn": _grab_int(r"\bFN:\s*([0-9]+)", "px_fn"),
    }


def run_official_eval_wrapper(pred_dir: Path, sets: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_actual = out_dir / f"eval_test_{sets}_frame_dup_1_obj_dup_1.txt"
    json_out = out_dir / f"eval_test_{sets}.json"
    if not (txt_actual.exists() and json_out.exists()):
        cmd = [
            PY_SD,
            str(OFFICIAL_EVAL_WRAPPER),
            "--mode", "eval",
            "--pred-dir", str(pred_dir),
            "--out-dir", str(out_dir),
            "--splits", "test",
            "--sets", sets,
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"
        env["NUMEXPR_NUM_THREADS"] = "4"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Official eval failed (test/{sets} {pred_dir}):\n{proc.stdout}\n{proc.stderr}")
    assert txt_actual.exists(), f"Expected official output missing: {txt_actual}"
    return parse_official_txt(txt_actual)


def compute_px_metrics(tp: int, fp: int, fn: int) -> dict:
    iou = float(tp) / float(max(tp + fp + fn, 1))
    f1 = (2.0 * float(tp)) / float(max(2 * tp + fp + fn, 1))
    prec = float(tp) / float(max(tp + fp, 1))
    rec = float(tp) / float(max(tp + fn, 1))
    return {
        "px_tp": int(tp),
        "px_fp": int(fp),
        "px_fn": int(fn),
        "px_iou": round(iou, 6),
        "px_iou_pct": round(100.0 * iou, 2),
        "px_f1": round(f1, 6),
        "px_f1_pct": round(100.0 * f1, 2),
        "px_prec": round(prec, 6),
        "px_prec_pct": round(100.0 * prec, 2),
        "px_rec": round(rec, 6),
        "px_rec_pct": round(100.0 * rec, 2),
    }


def eval_split_exact_per_scene(
    p0_dir: Path,
    scenes: list[str],
    scene_details: dict,
) -> dict:
    """Exact official-grid (max_length=1024, resample_rate=30) per-scene pixel evaluation for P0 & P5,
    plus resized-grid track disjointness check and per-decision-group TP/FP decomposition."""
    args = types.SimpleNamespace(
        pred_dir=str(p0_dir),
        gt_dir=str(GT_DIR),
        video_dir=str(GT_DIR),
        resample_rate=30,
        max_length=1024,
        iou_threshold=0.5,
        duplicate_match_threshold=1,
        per_frame_duplicate_match_threshold=1,
    )

    per_scene_p0 = {}
    per_scene_p5 = {}
    no_change_rows = []
    decision_groups = {
        k: {"n_tracks": 0, "tp_px": 0, "fp_px": 0}
        for k in ("kept_Z", "vetoed_Z", "added_P5", "rejected_P5_from_D_P4", "rejected_P4_from_D", "dropped_L")
    }
    total_overlap_pixels_all_tracks = 0
    scenes_with_overlap = 0
    total_overlap_pixels_p5 = 0

    for sc in scenes:
        pdir = em.get_prediction_dir(args.pred_dir, sc)
        gdir = Path(args.gt_dir) / sc
        pred_data, gt_data = em.load_scene_data(pdir, gdir)
        target_hw = em.get_target_hw_from_gt(gt_data, args.max_length)
        if target_hw is not None:
            H, W = target_hw
        else:
            src_h, src_w = pred_data.get("H", 1024), pred_data.get("W", 576)
            scale = float(args.max_length) / float(max(src_h, src_w))
            H, W = max(1, int(round(src_h * scale))), max(1, int(round(src_w * scale)))

        scene_gt_objects, _, scene_gt_by_label = em.extract_ground_truth(gt_data, H, W, args.resample_rate)
        gt_merged = {"video_1": {}, "video_2": {}}
        for (_, fi, v), gm in scene_gt_objects.items():
            vname = "video_1" if v == 1 else "video_2"
            gm_b = gm.cpu().numpy().astype(bool) if isinstance(gm, torch.Tensor) else np.asarray(gm, dtype=bool)
            if fi not in gt_merged[vname]:
                gt_merged[vname][fi] = gm_b.copy()
            else:
                gt_merged[vname][fi] |= gm_b

        gt_total_px = sum(int(gm.sum()) for d in gt_merged.values() for gm in d.values())
        gt_objects = int(scene_gt_by_label[0] + scene_gt_by_label[1])
        is_no_change = bool(gt_total_px == 0)

        dets = em.extract_detections(pred_data, H, W)
        masks_by_oid: dict[object, list[tuple[str, int, np.ndarray]]] = {}
        for det in dets:
            oid = det["obj_id"]
            vname = "video_1" if det["video"] == 1 else "video_2"
            fi = int(det["frame_idx"])
            dm = det["mask"].cpu().numpy().astype(bool)
            masks_by_oid.setdefault(oid, []).append((vname, fi, dm))

        sc_rec = scene_details[sc]
        all_oids = [k for k in pred_data.keys() if k not in ("H", "W")]
        assert len(all_oids) == int(sc_rec["N_real_tracks"])
        p5_kept_set = set(sc_rec["p5_kept_oids"])

        # Helper to compute exact union TP/FP/FN and track overlap pixels for a subset of OIDs
        def _eval_subset(kept_oids: list) -> tuple[int, int, int, int]:
            pred_merged = {"video_1": {}, "video_2": {}}
            sum_mask_px = 0
            for oid in kept_oids:
                for vname, fi, dm in masks_by_oid.get(oid, []):
                    sum_mask_px += int(dm.sum())
                    if fi not in pred_merged[vname]:
                        pred_merged[vname][fi] = dm.copy()
                    else:
                        pred_merged[vname][fi] |= dm
            union_px = sum(int(pm.sum()) for d in pred_merged.values() for pm in d.values())
            overlap_px = int(sum_mask_px - union_px)

            tp = fp = fn = 0
            for vname in ("video_1", "video_2"):
                fids = set(pred_merged[vname].keys()) | set(gt_merged[vname].keys())
                for fi in fids:
                    pm = pred_merged[vname].get(fi)
                    gm = gt_merged[vname].get(fi)
                    if pm is None:
                        fn += int(gm.sum())
                    elif gm is None:
                        fp += int(pm.sum())
                    else:
                        tp += int(np.logical_and(pm, gm).sum())
                        fp += int(np.logical_and(pm, ~gm).sum())
                        fn += int(np.logical_and(~pm, gm).sum())
            return tp, fp, fn, overlap_px

        tp0, fp0, fn0, ov0 = _eval_subset(all_oids)
        tp5, fp5, fn5, ov5 = _eval_subset([o for o in all_oids if o in p5_kept_set])
        assert tp0 + fn0 == gt_total_px and tp5 + fn5 == gt_total_px, f"TP+FN != gt_total_px on {sc}"

        total_overlap_pixels_all_tracks += ov0
        total_overlap_pixels_p5 += ov5
        if ov0 > 0:
            scenes_with_overlap += 1

        # Per-track standalone TP/FP pixel accounting grouped by P5 decision
        for oid in all_oids:
            tr_dec = sc_rec["tracks"][str(oid)]["decision"]
            t_tp = t_fp = 0
            for vname, fi, dm in masks_by_oid.get(oid, []):
                gm = gt_merged[vname].get(fi)
                if gm is None:
                    t_fp += int(dm.sum())
                else:
                    t_tp += int(np.logical_and(dm, gm).sum())
                    t_fp += int(np.logical_and(dm, ~gm).sum())
            decision_groups[tr_dec]["n_tracks"] += 1
            decision_groups[tr_dec]["tp_px"] += t_tp
            decision_groups[tr_dec]["fp_px"] += t_fp

        per_scene_p0[sc] = {
            "px_tp": int(tp0),
            "px_fp": int(fp0),
            "px_fn": int(fn0),
            "gt_objects": gt_objects,
            "gt_total_px": int(gt_total_px),
            "is_no_change_gt": is_no_change,
            "kept_tracks": len(all_oids),
            "total_tracks": len(all_oids),
            "empty_after_filter": bool(len(all_oids) == 0),
        }
        per_scene_p5[sc] = {
            "px_tp": int(tp5),
            "px_fp": int(fp5),
            "px_fn": int(fn5),
            "gt_objects": gt_objects,
            "gt_total_px": int(gt_total_px),
            "is_no_change_gt": is_no_change,
            "kept_tracks": len(p5_kept_set),
            "total_tracks": len(all_oids),
            "vetoed_Z": len(sc_rec["vetoed_from_Z_oids"]),
            "added_P5": len(sc_rec["p5_added_oids"]),
            "empty_after_filter": bool(len(p5_kept_set) == 0),
        }

        if is_no_change:
            no_change_rows.append({
                "scene": sc,
                "H_eval": H,
                "W_eval": W,
                "gt_objects": gt_objects,
                "gt_total_px": int(gt_total_px),
                "N_tracks_P0": len(all_oids),
                "kept_tracks_P5": len(p5_kept_set),
                "vetoed_Z": len(sc_rec["vetoed_from_Z_oids"]),
                "added_P5": len(sc_rec["p5_added_oids"]),
                "has_pred_P0": bool(len(all_oids) > 0),
                "has_pred_P5": bool(len(p5_kept_set) > 0),
                "empty_after_filter_P5": bool(len(p5_kept_set) == 0),
                "P0_fp_px": int(fp0),
                "P5_fp_px": int(fp5),
                "delta_fp_px_P5_minus_P0": int(fp5 - fp0),
            })

    # Compute precision for each decision group
    for dec, g in decision_groups.items():
        denom = g["tp_px"] + g["fp_px"]
        g["px_prec_pct"] = round(100.0 * g["tp_px"] / denom, 2) if denom > 0 else None

    return {
        "per_scene_p0": per_scene_p0,
        "per_scene_p5": per_scene_p5,
        "no_change_rows": no_change_rows,
        "decision_groups": decision_groups,
        "resized_grid_overlap_audit": {
            "total_overlap_pixels_all_P0_tracks": int(total_overlap_pixels_all_tracks),
            "total_overlap_pixels_P5_tracks": int(total_overlap_pixels_p5),
            "scenes_with_any_track_overlap": int(scenes_with_overlap),
        },
    }


def aggregate_per_scene(ps: dict[str, dict], scenes: list[str]) -> dict:
    tp = sum(ps[sc]["px_tp"] for sc in scenes)
    fp = sum(ps[sc]["px_fp"] for sc in scenes)
    fn = sum(ps[sc]["px_fn"] for sc in scenes)
    m = compute_px_metrics(tp, fp, fn)
    m["n_scenes"] = len(scenes)
    m["kept_tracks"] = int(sum(ps[sc]["kept_tracks"] for sc in scenes))
    m["total_tracks"] = int(sum(ps[sc]["total_tracks"] for sc in scenes))
    m["kept_fraction_pct"] = round(100.0 * m["kept_tracks"] / max(m["total_tracks"], 1), 2)
    m["empty_scenes_after_filter"] = int(sum(1 for sc in scenes if ps[sc]["empty_after_filter"]))
    return m


def paired_px_bootstrap(
    ps_a: dict[str, dict],
    ps_b: dict[str, dict],
    scenes: list[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    """Exact paired scene Bootstrap for A - B (P5 - P0), recomputing pooled sums over ALL scenes (incl. empty)."""
    n_sc = len(scenes)
    tp_a = np.array([ps_a[s]["px_tp"] for s in scenes], dtype=np.int64)
    fp_a = np.array([ps_a[s]["px_fp"] for s in scenes], dtype=np.int64)
    fn_a = np.array([ps_a[s]["px_fn"] for s in scenes], dtype=np.int64)
    tp_b = np.array([ps_b[s]["px_tp"] for s in scenes], dtype=np.int64)
    fp_b = np.array([ps_b[s]["px_fp"] for s in scenes], dtype=np.int64)
    fn_b = np.array([ps_b[s]["px_fn"] for s in scenes], dtype=np.int64)

    def _calc(tp, fp, fn):
        iou = tp / np.maximum(tp + fp + fn, 1)
        f1 = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / np.maximum(tp + fn, 1)
        return {"px_iou": iou, "px_f1": f1, "px_prec": prec, "px_rec": rec}

    full_a = _calc(tp_a.sum(), fp_a.sum(), fn_a.sum())
    full_b = _calc(tp_b.sum(), fp_b.sum(), fn_b.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_sc, size=(n_boot, n_sc))

    ba = _calc(tp_a[idx].sum(axis=1), fp_a[idx].sum(axis=1), fn_a[idx].sum(axis=1))
    bb = _calc(tp_b[idx].sum(axis=1), fp_b[idx].sum(axis=1), fn_b[idx].sum(axis=1))

    out = {"n_scenes": n_sc, "n_boot": n_boot, "seed": seed, "direction": "P5_minus_P0", "metrics": {}}
    for k in ("px_iou", "px_f1", "px_prec", "px_rec"):
        pt = float(full_a[k] - full_b[k])
        deltas = ba[k] - bb[k]
        lo = float(np.percentile(deltas, 2.5))
        hi = float(np.percentile(deltas, 97.5))
        mean_d = float(np.mean(deltas))
        p_le = float(np.mean(deltas <= 0.0))
        p_ge = float(np.mean(deltas >= 0.0))
        p_two = min(1.0, 2.0 * min(p_le, p_ge))
        ci_incl_zero = bool(lo <= 0.0 <= hi)
        out["metrics"][k] = {
            "point_delta_pt": round(100.0 * pt, 2),
            "point_delta_unrounded": pt,
            "boot_mean_delta_pt": round(100.0 * mean_d, 2),
            "ci95_pt": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
            "ci95_unrounded": [lo, hi],
            "ci_includes_zero": ci_incl_zero,
            "p_two_sided_unadjusted": round(p_two, 4),
            "frac_pos": round(float(np.mean(deltas > 0.0)), 4),
            "frac_neg": round(float(np.mean(deltas < 0.0)), 4),
            "frac_zero": round(float(np.mean(deltas == 0.0)), 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    out_dir = EXP / "outputs"

    print("=== [1/6] Verifying frozen 250-scene P5 manifest & all 500 P0/P5 pred SHA256s ===", flush=True)
    m_path = out_dir / "frozen_r5d_p5_test_manifest.json"
    exp_m_sha = (out_dir / "frozen_r5d_p5_test_manifest.sha256").read_text().strip().split()[0]
    got_m_sha = sha256_file(m_path)
    assert got_m_sha == exp_m_sha, f"Manifest SHA mismatch: {got_m_sha} != {exp_m_sha}"
    manifest = json.loads(m_path.read_text())

    hist_fa = json.loads((HIST_TEST_EXP / "outputs/preds/freeze_audit_test_r5d.json").read_text())
    split_specs = [
        ("test_varied", "varied", manifest["splits"]["test_varied"]),
        ("test_kitchen", "kitchen", manifest["splits"]["test_kitchen"]),
    ]
    assert len(split_specs[0][2]) == 150 and len(split_specs[1][2]) == 100

    n_p5_ver = n_p0_ver = 0
    for sp_tag, _, seqs in split_specs:
        for sc in seqs:
            p5_f = out_dir / "preds/P5" / sp_tag / sc / "object_masks.pkl"
            assert sha256_file(p5_f) == manifest["output_sha256"]["P5"][sp_tag][sc], f"P5 SHA mismatch {sp_tag}/{sc}"
            n_p5_ver += 1
            p0_f = HIST_TEST_EXP / "outputs/preds/R5_D" / sp_tag / sc / "object_masks.pkl"
            assert sha256_file(p0_f) == hist_fa["splits"][sp_tag]["sha256_manifests"]["R5_D"][sc], f"P0 SHA mismatch {sp_tag}/{sc}"
            n_p0_ver += 1
    print(f"  Verified manifest SHA256={got_m_sha}, P5={n_p5_ver}/250, P0={n_p0_ver}/250 -> PASS", flush=True)

    print("=== [2/6] Running unmodified official evaluate_multiview.py on frozen P5 (test/varied & test/kitchen) ===", flush=True)
    official_p5 = {}
    official_p0 = {}
    for sp_tag, official_set, _ in split_specs:
        t_s = time.time()
        official_p5[sp_tag] = run_official_eval_wrapper(
            pred_dir=out_dir / "preds/P5" / sp_tag,
            sets=official_set,
            out_dir=out_dir / "official_eval" / f"P5_R5_D_{sp_tag}",
        )
        hist_txt = HIST_TEST_EXP / "outputs/eval" / f"R5_D_{sp_tag}" / f"eval_test_{official_set}_frame_dup_1_obj_dup_1.txt"
        official_p0[sp_tag] = parse_official_txt(hist_txt)
        print(
            f"  [OFFICIAL {sp_tag:12s}] ({time.time()-t_s:.1f}s) "
            f"P0 pxIoU={100*official_p0[sp_tag]['px_im_iou']:.2f}% (TP={official_p0[sp_tag]['px_tp']} FP={official_p0[sp_tag]['px_fp']} FN={official_p0[sp_tag]['px_fn']}) | "
            f"P5 pxIoU={100*official_p5[sp_tag]['px_im_iou']:.2f}% (TP={official_p5[sp_tag]['px_tp']} FP={official_p5[sp_tag]['px_fp']} FN={official_p5[sp_tag]['px_fn']})",
            flush=True,
        )

    print("=== [3/6] Exact official-grid per-scene pixel replay & 0-pixel parity assertion ===", flush=True)
    replay_by_split = {}
    summary_splits = {}
    paired_csv_rows = []
    summary_csv_rows = []

    for sp_tag, official_set, seqs in split_specs:
        t_s = time.time()
        p0_dir = HIST_TEST_EXP / "outputs/preds/R5_D" / sp_tag
        rep = eval_split_exact_per_scene(p0_dir, seqs, manifest["scene_details"][sp_tag])
        replay_by_split[sp_tag] = rep

        agg_p0 = aggregate_per_scene(rep["per_scene_p0"], seqs)
        agg_p5 = aggregate_per_scene(rep["per_scene_p5"], seqs)

        off0 = official_p0[sp_tag]
        off5 = official_p5[sp_tag]

        # HARD 0-PIXEL PARITY ASSERTIONS
        assert (agg_p0["px_tp"], agg_p0["px_fp"], agg_p0["px_fn"]) == (off0["px_tp"], off0["px_fp"], off0["px_fn"]), (
            f"P0 0-pixel parity FAILED on {sp_tag}: replay={(agg_p0['px_tp'], agg_p0['px_fp'], agg_p0['px_fn'])} "
            f"vs official={(off0['px_tp'], off0['px_fp'], off0['px_fn'])}"
        )
        assert abs(agg_p0["px_iou"] - off0["px_im_iou"]) <= 1e-4, f"P0 IoU parity mismatch on {sp_tag}"

        assert (agg_p5["px_tp"], agg_p5["px_fp"], agg_p5["px_fn"]) == (off5["px_tp"], off5["px_fp"], off5["px_fn"]), (
            f"P5 0-pixel parity FAILED on {sp_tag}: replay={(agg_p5['px_tp'], agg_p5['px_fp'], agg_p5['px_fn'])} "
            f"vs official={(off5['px_tp'], off5['px_fp'], off5['px_fn'])}"
        )
        assert abs(agg_p5["px_iou"] - off5["px_im_iou"]) <= 1e-4, f"P5 IoU parity mismatch on {sp_tag}"

        print(
            f"  [0-PX PARITY {sp_tag:12s}] ({time.time()-t_s:.1f}s) P0=0px err, P5=0px err | "
            f"overlap_px(P0={rep['resized_grid_overlap_audit']['total_overlap_pixels_all_P0_tracks']}, "
            f"P5={rep['resized_grid_overlap_audit']['total_overlap_pixels_P5_tracks']})",
            flush=True,
        )

        # Paired scene Bootstrap P5 - P0 (2,000 draws, seed=2026)
        boot = paired_px_bootstrap(rep["per_scene_p5"], rep["per_scene_p0"], seqs, n_boot=2000, seed=2026)
        # Hard direction check vs official
        off_diff = off5["px_im_iou"] - off0["px_im_iou"]
        rep_diff = boot["metrics"]["px_iou"]["point_delta_unrounded"]
        assert abs(off_diff - rep_diff) <= 1e-4, f"Bootstrap point diff mismatch vs official on {sp_tag}: {off_diff} vs {rep_diff}"
        if abs(off_diff) > 1e-4:
            assert (off_diff > 0) == (rep_diff > 0), f"Direction mismatch on {sp_tag}"

        # No-change vs changed subset breakdown
        nc_scenes = [r["scene"] for r in rep["no_change_rows"]]
        ch_scenes = [sc for sc in seqs if sc not in set(nc_scenes)]
        if sp_tag == "test_varied":
            assert len(nc_scenes) == 8, f"Expected 8 no-change scenes on test_varied, got {len(nc_scenes)}"
        nc_summary = {
            "n_no_change_scenes": len(nc_scenes),
            "n_scenes_has_pred_P0": sum(1 for r in rep["no_change_rows"] if r["has_pred_P0"]),
            "n_scenes_has_pred_P5": sum(1 for r in rep["no_change_rows"] if r["has_pred_P5"]),
            "n_scenes_empty_P5": sum(1 for r in rep["no_change_rows"] if r["empty_after_filter_P5"]),
            "total_tracks_P0_on_no_change": sum(r["N_tracks_P0"] for r in rep["no_change_rows"]),
            "kept_tracks_P5_on_no_change": sum(r["kept_tracks_P5"] for r in rep["no_change_rows"]),
            "total_P0_fp_px_on_no_change": sum(r["P0_fp_px"] for r in rep["no_change_rows"]),
            "total_P5_fp_px_on_no_change": sum(r["P5_fp_px"] for r in rep["no_change_rows"]),
            "delta_fp_px_on_no_change": sum(r["delta_fp_px_P5_minus_P0"] for r in rep["no_change_rows"]),
            "share_of_split_P0_fp_pct": round(100.0 * sum(r["P0_fp_px"] for r in rep["no_change_rows"]) / max(agg_p0["px_fp"], 1), 2),
            "share_of_split_P5_fp_pct": round(100.0 * sum(r["P5_fp_px"] for r in rep["no_change_rows"]) / max(agg_p5["px_fp"], 1), 2),
            "per_scene": rep["no_change_rows"],
        }
        changed_only_p0 = aggregate_per_scene(rep["per_scene_p0"], ch_scenes)
        changed_only_p5 = aggregate_per_scene(rep["per_scene_p5"], ch_scenes)

        # Scene-level change accounting (P5 vs P0)
        n_diff_sc = n_fp_red = n_tp_loss_sc = 0
        top_fp_p5_scenes = sorted(seqs, key=lambda s: rep["per_scene_p5"][s]["px_fp"], reverse=True)[:5]
        for sc in seqs:
            p0s = rep["per_scene_p0"][sc]
            p5s = rep["per_scene_p5"][sc]
            if p5s["kept_tracks"] != p0s["kept_tracks"]:
                n_diff_sc += 1
            if p5s["px_fp"] < p0s["px_fp"]:
                n_fp_red += 1
            if p5s["px_tp"] < p0s["px_tp"]:
                n_tp_loss_sc += 1

            paired_csv_rows.append({
                "split": sp_tag,
                "scene": sc,
                "is_no_change_gt": int(p0s["is_no_change_gt"]),
                "gt_objects": p0s["gt_objects"],
                "gt_total_px": p0s["gt_total_px"],
                "N_tracks_P0": p0s["total_tracks"],
                "kept_tracks_P5": p5s["kept_tracks"],
                "vetoed_Z": p5s["vetoed_Z"],
                "added_P5": p5s["added_P5"],
                "empty_P0": int(p0s["empty_after_filter"]),
                "empty_P5": int(p5s["empty_after_filter"]),
                "P0_tp": p0s["px_tp"],
                "P0_fp": p0s["px_fp"],
                "P0_fn": p0s["px_fn"],
                "P5_tp": p5s["px_tp"],
                "P5_fp": p5s["px_fp"],
                "P5_fn": p5s["px_fn"],
                "delta_tp": p5s["px_tp"] - p0s["px_tp"],
                "delta_fp": p5s["px_fp"] - p0s["px_fp"],
                "delta_fn": p5s["px_fn"] - p0s["px_fn"],
            })

        # Pixel gain/loss summary
        px_delta = {
            "delta_tp_px": int(agg_p5["px_tp"] - agg_p0["px_tp"]),
            "delta_fp_px": int(agg_p5["px_fp"] - agg_p0["px_fp"]),
            "delta_fn_px": int(agg_p5["px_fn"] - agg_p0["px_fn"]),
            "fp_removed_pct_of_P0_fp": round(100.0 * (agg_p0["px_fp"] - agg_p5["px_fp"]) / max(agg_p0["px_fp"], 1), 2),
            "tp_lost_pct_of_P0_tp": round(100.0 * (agg_p0["px_tp"] - agg_p5["px_tp"]) / max(agg_p0["px_tp"], 1), 2),
            "filtered_out_px_precision_pct": (
                round(
                    100.0 * (agg_p0["px_tp"] - agg_p5["px_tp"])
                    / max((agg_p0["px_tp"] - agg_p5["px_tp"]) + (agg_p0["px_fp"] - agg_p5["px_fp"]), 1),
                    2,
                )
            ),
            "official_px_iou_diff_pt_rounded": round(100.0 * (off5["px_im_iou"] - off0["px_im_iou"]), 2),
            "exact_replayed_px_iou_diff_pt": boot["metrics"]["px_iou"]["point_delta_pt"],
            "n_scenes_P5_diff_P0": n_diff_sc,
            "n_scenes_fp_reduced": n_fp_red,
            "n_scenes_tp_lost": n_tp_loss_sc,
        }

        summary_splits[sp_tag] = {
            "official_set": official_set,
            "n_scenes": len(seqs),
            "exact_0px_parity_verified": {"P0_vs_hist_official": True, "P5_vs_new_official": True},
            "headline_AP_always_unmodified_R5_D_P0": {
                "obj_sc_ap_without_class": off0["obj_sc_ap_without_class"],
                "obj_sc_ap_without_class_pct": round(100.0 * off0["obj_sc_ap_without_class"], 2),
                "obj_sc_ap_with_class": off0["obj_sc_ap_with_class"],
                "obj_sc_ap_with_class_pct": round(100.0 * off0["obj_sc_ap_with_class"], 2),
                "obj_im_ap": off0["obj_im_ap"],
                "obj_im_ap_pct": round(100.0 * off0["obj_im_ap"], 2),
                "source_official_txt": off0["raw_file"],
                "source_official_sha256": off0["raw_sha256"],
            },
            "diagnostic_only_AP_on_P5_px_filtered_copy_DO_NOT_USE_AS_HEADLINE": {
                "obj_sc_ap_without_class": off5["obj_sc_ap_without_class"],
                "obj_sc_ap_without_class_pct": round(100.0 * off5["obj_sc_ap_without_class"], 2),
                "obj_sc_ap_with_class": off5["obj_sc_ap_with_class"],
                "obj_sc_ap_with_class_pct": round(100.0 * off5["obj_sc_ap_with_class"], 2),
                "obj_im_ap": off5["obj_im_ap"],
                "obj_im_ap_pct": round(100.0 * off5["obj_im_ap"], 2),
                "source_official_txt": off5["raw_file"],
                "source_official_sha256": off5["raw_sha256"],
            },
            "R5_D_P0_pixel": {**agg_p0, "official_px_im_iou": off0["px_im_iou"], "official_raw_txt": off0["raw_file"]},
            "R5_D_P5_pixel": {**agg_p5, "official_px_im_iou": off5["px_im_iou"], "official_raw_txt": off5["raw_file"]},
            "pixel_gain_loss_P5_minus_P0": px_delta,
            "paired_bootstrap_P5_minus_P0": boot,
            "decision_group_pixel_breakdown": rep["decision_groups"],
            "resized_grid_overlap_audit": rep["resized_grid_overlap_audit"],
            "no_change_scenes_audit": nc_summary,
            "changed_scenes_only_diagnostic": {
                "n_scenes": len(ch_scenes),
                "P0": changed_only_p0,
                "P5": changed_only_p5,
                "delta_iou_pt": round(100.0 * (changed_only_p5["px_iou"] - changed_only_p0["px_iou"]), 2),
            },
            "top5_P5_fp_scenes": [
                {
                    "scene": s,
                    "is_no_change_gt": rep["per_scene_p5"][s]["is_no_change_gt"],
                    "P5_fp_px": rep["per_scene_p5"][s]["px_fp"],
                    "P5_fp_share_pct": round(100.0 * rep["per_scene_p5"][s]["px_fp"] / max(agg_p5["px_fp"], 1), 2),
                    "P5_tp_px": rep["per_scene_p5"][s]["px_tp"],
                    "P0_fp_px": rep["per_scene_p0"][s]["px_fp"],
                    "kept_over_total": f"{rep['per_scene_p5'][s]['kept_tracks']}/{rep['per_scene_p5'][s]['total_tracks']}",
                }
                for s in top_fp_p5_scenes
            ],
        }

        for arm_label, agg_m, off_m, ap_role in (
            ("R5_D_P0", agg_p0, off0, "headline_full_candidate_AP"),
            ("R5_D_P5", agg_p5, off5, "diagnostic_only_px_copy_AP"),
        ):
            summary_csv_rows.append({
                "split": sp_tag,
                "arm": arm_label,
                "n_scenes": len(seqs),
                "official_px_iou_pct": round(100.0 * off_m["px_im_iou"], 2),
                "replayed_px_iou_pct": agg_m["px_iou_pct"],
                "px_f1_pct": agg_m["px_f1_pct"],
                "px_prec_pct": agg_m["px_prec_pct"],
                "px_rec_pct": agg_m["px_rec_pct"],
                "px_tp": agg_m["px_tp"],
                "px_fp": agg_m["px_fp"],
                "px_fn": agg_m["px_fn"],
                "kept_tracks": agg_m["kept_tracks"],
                "total_tracks": agg_m["total_tracks"],
                "kept_fraction_pct": agg_m["kept_fraction_pct"],
                "empty_scenes_after_filter": agg_m["empty_scenes_after_filter"],
                "headline_obj_sc_no_cls_pct": round(100.0 * off0["obj_sc_ap_without_class"], 2),
                "headline_obj_sc_with_cls_pct": round(100.0 * off0["obj_sc_ap_with_class"], 2),
                "headline_obj_im_ap_pct": round(100.0 * off0["obj_im_ap"], 2),
                "ap_role_of_eval_txt": ap_role,
                "eval_txt_obj_sc_no_cls_pct": round(100.0 * off_m["obj_sc_ap_without_class"], 2),
                "eval_txt_obj_sc_with_cls_pct": round(100.0 * off_m["obj_sc_ap_with_class"], 2),
                "eval_txt_obj_im_ap_pct": round(100.0 * off_m["obj_im_ap"], 2),
            })

    print("=== [4/6] Writing per-scene paired CSV & summary CSV ===", flush=True)
    paired_csv_path = out_dir / "r5d_p5_test_per_scene_paired.csv"
    with open(paired_csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_csv_rows)
    assert len(paired_csv_rows) == 250

    summary_csv_path = out_dir / "r5d_p5_test_summary.csv"
    with open(summary_csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_csv_rows)

    print("=== [5/6] Writing machine-readable summary JSON ===", flush=True)
    full_summary = {
        "experiment": "scenediff_r5d_p5_test_frozen_4b",
        "method": "R5-D + P5 (frozen Qwen3.5-4B, pixel-only dual-output readout)",
        "baseline": "R5-D P0 (historical frozen Qwen3.5-4B, scenediff_r5d_test_frozen_4b)",
        "provenance_and_limitations": (
            "Single-shot frozen supplemental test evaluation of P5 on already-tested R5-D. "
            "Historical R5-D test scores were known during P5 validation development; therefore this "
            "is NOT a project-wide blind test. Paired Bootstrap 95% CIs (2,000 draws, seed=2026) "
            "are unadjusted for multiple comparisons. Headline AP metrics ALWAYS come from unmodified "
            "full-candidate frozen R5-D P0; AP values printed on the P5 pixel-filtered copy are strictly diagnostic."
        ),
        "frozen_manifest_path": str(m_path),
        "frozen_manifest_sha256": got_m_sha,
        "wall_sec": round(time.time() - t0, 2),
        "splits": summary_splits,
        "output_files": {
            "per_scene_paired_csv": str(paired_csv_path),
            "summary_csv": str(summary_csv_path),
            "summary_json": str(out_dir / "r5d_p5_test_summary.json"),
        },
    }
    sum_json_path = out_dir / "r5d_p5_test_summary.json"
    sum_json_path.write_text(json.dumps(full_summary, indent=2))

    print("=== [6/6] Final Formal Test Summary ===", flush=True)
    for sp_tag in ("test_varied", "test_kitchen"):
        s = summary_splits[sp_tag]
        p0 = s["R5_D_P0_pixel"]
        p5 = s["R5_D_P5_pixel"]
        b = s["paired_bootstrap_P5_minus_P0"]["metrics"]
        print(f"\n--- {sp_tag} ({s['n_scenes']} scenes) ---", flush=True)
        print(
            f"  P0 : pxIoU={p0['px_iou_pct']:5.2f}% (off {100*p0['official_px_im_iou']:5.2f}%) "
            f"F1={p0['px_f1_pct']:5.2f}% P={p0['px_prec_pct']:5.2f}% R={p0['px_rec_pct']:5.2f}% | "
            f"TP={p0['px_tp']} FP={p0['px_fp']} FN={p0['px_fn']} | kept={p0['kept_tracks']}/{p0['total_tracks']} emp={p0['empty_scenes_after_filter']}",
            flush=True,
        )
        print(
            f"  P5 : pxIoU={p5['px_iou_pct']:5.2f}% (off {100*p5['official_px_im_iou']:5.2f}%) "
            f"F1={p5['px_f1_pct']:5.2f}% P={p5['px_prec_pct']:5.2f}% R={p5['px_rec_pct']:5.2f}% | "
            f"TP={p5['px_tp']} FP={p5['px_fp']} FN={p5['px_fn']} | kept={p5['kept_tracks']}/{p5['total_tracks']} emp={p5['empty_scenes_after_filter']}",
            flush=True,
        )
        print(
            f"  P5-P0: IoU={b['px_iou']['point_delta_pt']:+.2f} pt CI95={b['px_iou']['ci95_pt']} (incl0={b['px_iou']['ci_includes_zero']}, p={b['px_iou']['p_two_sided_unadjusted']}) | "
            f"F1={b['px_f1']['point_delta_pt']:+.2f} CI95={b['px_f1']['ci95_pt']} | "
            f"P={b['px_prec']['point_delta_pt']:+.2f} CI95={b['px_prec']['ci95_pt']} | "
            f"R={b['px_rec']['point_delta_pt']:+.2f} CI95={b['px_rec']['ci95_pt']}",
            flush=True,
        )
        hl = s["headline_AP_always_unmodified_R5_D_P0"]
        dg = s["diagnostic_only_AP_on_P5_px_filtered_copy_DO_NOT_USE_AS_HEADLINE"]
        print(
            f"  Headline AP (R5-D P0): no_cls={hl['obj_sc_ap_without_class_pct']:.2f}% with_cls={hl['obj_sc_ap_with_class_pct']:.2f}% obj/im={hl['obj_im_ap_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  [DIAG ONLY] P5 px-copy AP: no_cls={dg['obj_sc_ap_without_class_pct']:.2f}% with_cls={dg['obj_sc_ap_with_class_pct']:.2f}% obj/im={dg['obj_im_ap_pct']:.2f}%",
            flush=True,
        )
        nc = s["no_change_scenes_audit"]
        if nc["n_no_change_scenes"] > 0:
            print(
                f"  No-change ({nc['n_no_change_scenes']} scenes): has_pred P0={nc['n_scenes_has_pred_P0']}->P5={nc['n_scenes_has_pred_P5']} (empty_P5={nc['n_scenes_empty_P5']}) | "
                f"tracks {nc['total_tracks_P0_on_no_change']}->{nc['kept_tracks_P5_on_no_change']} | "
                f"FP_px {nc['total_P0_fp_px_on_no_change']}->{nc['total_P5_fp_px_on_no_change']} ({nc['delta_fp_px_on_no_change']:+d})",
                flush=True,
            )

    print(f"\n[PHASE 2 TEST EVAL COMPLETE] in {full_summary['wall_sec']}s -> {sum_json_path}", flush=True)


if __name__ == "__main__":
    main()
