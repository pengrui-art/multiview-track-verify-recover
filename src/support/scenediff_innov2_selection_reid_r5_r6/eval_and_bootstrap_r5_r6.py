#!/usr/bin/env python3
"""Stage 4 (CPU-only, strictly read-only over frozen predictions):
Official evaluation (dev10, dev8, val/kitchen55) for all 6 arms (R4, R4+S, R4+S_score,
R4+I, R4+I_dino, R4+S+I) + R0(T1) reference, 2,000-draw paired scene Bootstrap (seed=2026),
P@10/20/50/100, S/S_score old-vs-new TP retention, whole-track no_cls & with_class GT gain/loss,
and per-merge-edge dual-side stacked GT IoU identity purity diagnostics.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
SCENEDIFF_REPO = SCENEDIFF_OFFICIAL / "repos/scene_diff"
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
GT_DIR = RAW_ROOT / "data"
DEV10_JSON = SCENEDIFF_OFFICIAL / "repos/STILL/data/dev_scenes.json"
PY_SD = str(SCENEDIFF_OFFICIAL / ".venv/bin/python")

PREV_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_recovery_r1_r4")
EXP_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_selection_reid_r5_r6")

DEV8_STRICT = [
    "bed_3_bed_4",
    "gas_station_3_gas_station_4",
    "gym_9_gym_10",
    "kitchen_6_kitchen_7",
    "laundry_room_3_laundry_room_4",
    "room_entrance_9_room_entrance_10",
    "street_3_street_4",
    "street_7_street_8",
]

ARMS = ["R4", "R4+S", "R4+S_score", "R4+I", "R4+I_dino", "R4+S+I"]

B1_SCRIPTS = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_b1_counterfactual_geo/scripts")
sys.path.insert(0, str(B1_SCRIPTS))
sys.path.insert(0, str(SCENEDIFF_REPO / "scripts"))
import evaluate_multiview as em  # noqa: E402
from eval_b1 import collect_per_scene_records, compute_ap_from_pairs  # noqa: E402


def parse_eval_txt(txt_path: Path) -> dict:
    text = txt_path.read_text()

    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None

    tp = grab(r"True Positives:\s*(\d+)", int)
    fp = grab(r"False Positives:\s*(\d+)", int)
    fn = grab(r"False Negatives:\s*(\d+)", int)
    px_tp = grab(r"TP:\s*(\d+),\s*FP:\s*\d+,\s*FN:\s*\d+", int)
    px_fp = grab(r"TP:\s*\d+,\s*FP:\s*(\d+),\s*FN:\s*\d+", int)
    px_fn = grab(r"TP:\s*\d+,\s*FP:\s*\d+,\s*FN:\s*(\d+)", int)
    n_gt = (tp + fn) if (tp is not None and fn is not None) else None
    return {
        "scenes_evaluated": grab(r"Scenes:\s*(\d+)", int),
        "px_im_iou": grab(r"Metric 1: px/im IoU .*?:\s*([0-9.]+)", float),
        "px_tp": px_tp,
        "px_fp": px_fp,
        "px_fn": px_fn,
        "obj_im_ap": grab(r"Metric 2: obj/im AP .*?:\s*([0-9.]+)", float),
        "obj_sc_ap_without_class": grab(r"Metric 3a: obj/sc AP \(without class requirement\):\s*([0-9.]+)", float),
        "obj_sc_ap_with_class": grab(r"Metric 3b: obj/sc AP \(with class requirement\):\s*([0-9.]+)", float),
        "obj_tp": tp,
        "obj_fp": fp,
        "obj_fn": fn,
        "total_gt": n_gt,
        "total_candidates": (tp + fp) if (tp is not None and fp is not None) else None,
        "recall_pct": round(100.0 * tp / max(n_gt, 1), 2) if n_gt else 0.0,
        "raw_file": str(txt_path),
    }


def make_limited_env():
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "4"
    return env


def eval_official_kitchen(pred_dir: Path, out_txt_base: Path) -> dict:
    out_txt_base.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY_SD,
        str(SCENEDIFF_REPO / "scripts/evaluate_multiview.py"),
        "--pred_dir", str(pred_dir),
        "--gt_dir", str(GT_DIR),
        "--video_dir", str(GT_DIR),
        "--splits", "val",
        "--sets", "kitchen",
        "--output_path", str(out_txt_base),
        "--visualize", "False",
    ]
    proc = subprocess.run(cmd, cwd=str(SCENEDIFF_REPO), capture_output=True, text=True, env=make_limited_env())
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate_multiview failed ({pred_dir}):\n{proc.stdout}\n{proc.stderr}")
    actual = out_txt_base.parent / f"{out_txt_base.stem}_frame_dup_1_obj_dup_1{out_txt_base.suffix}"
    res = parse_eval_txt(actual)
    m_not = re.search(r"Not predicted:\s*(\d+)\s*scenes", proc.stdout + "\n" + proc.stderr)
    res["not_predicted_scenes"] = int(m_not.group(1)) if m_not else None
    assert res["scenes_evaluated"] == 55 and res["not_predicted_scenes"] == 0, res
    return res


def eval_official_subset(pred_dir: Path, seqs: list[str], out_txt: Path) -> dict:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    helper = f"""
import sys, types
sys.path.insert(0, {str(SCENEDIFF_REPO / 'scripts')!r})
import evaluate_multiview as em
scenes = {seqs!r}
args = types.SimpleNamespace(
    pred_dir={str(pred_dir)!r},
    gt_dir={str(GT_DIR)!r},
    video_dir={str(GT_DIR)!r},
    output_path={str(out_txt)!r},
    resample_rate=30,
    max_length=1024,
    iou_threshold=0.5,
    duplicate_match_threshold=1,
    per_frame_duplicate_match_threshold=1,
    visualize=False,
    mask_background=False,
    crop=False,
)
em.evaluate_all_scenes(scenes, args, {str(out_txt)!r}, visualize=False)
"""
    proc = subprocess.run([PY_SD, "-c", helper], cwd=str(SCENEDIFF_REPO), capture_output=True, text=True, env=make_limited_env())
    if proc.returncode != 0:
        raise RuntimeError(f"evaluate_all_scenes failed ({pred_dir}):\n{proc.stdout}\n{proc.stderr}")
    res = parse_eval_txt(out_txt)
    assert res["scenes_evaluated"] == len(seqs), res
    return res


def eval_one_arm(arm: str, dev10: list[str], eval_dir: Path) -> tuple[str, dict]:
    t0 = time.time()
    # Reuse already-frozen verified R4 official outputs from previous round (after SHA256 match verified in Stage 3)
    if arm == "R4":
        out = {}
        for sp_key, src_name, dst_name in (
            ("dev10", "R4_dev10.txt", "R4_dev10.txt"),
            ("dev8", "R4_dev8.txt", "R4_dev8.txt"),
            ("kitchen", "R4_val_kitchen_frame_dup_1_obj_dup_1.txt", "R4_val_kitchen_frame_dup_1_obj_dup_1.txt"),
        ):
            src = PREV_EXP / "outputs/eval" / src_name
            dst = eval_dir / dst_name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            out[sp_key] = parse_eval_txt(dst)
            if sp_key == "kitchen":
                out[sp_key]["not_predicted_scenes"] = 0
        print(f"  [eval {arm}] Reused SHA-verified R4 official outputs ({time.time()-t0:.1f}s)", flush=True)
        return arm, out

    safe = arm.replace("+", "_")
    d_dev = EXP_ROOT / "outputs/preds" / arm / "dev10"
    d_kit = EXP_ROOT / "outputs/preds" / arm / "kitchen"
    p_d10 = eval_dir / f"{safe}_dev10.txt"
    p_d8 = eval_dir / f"{safe}_dev8.txt"
    p_kit_base = eval_dir / f"{safe}_val_kitchen.txt"
    p_kit_actual = eval_dir / f"{safe}_val_kitchen_frame_dup_1_obj_dup_1.txt"
    r_d10 = parse_eval_txt(p_d10) if p_d10.exists() else eval_official_subset(d_dev, dev10, p_d10)
    r_d8 = parse_eval_txt(p_d8) if p_d8.exists() else eval_official_subset(d_dev, DEV8_STRICT, p_d8)
    if p_kit_actual.exists():
        r_kit = parse_eval_txt(p_kit_actual)
        r_kit["not_predicted_scenes"] = 0
    else:
        r_kit = eval_official_kitchen(d_kit, p_kit_base)
    print(
        f"  [eval {arm}] DONE in {time.time()-t0:.1f}s | "
        f"dev10={100*r_d10['obj_sc_ap_without_class']:.2f}/{100*r_d10['obj_sc_ap_with_class']:.2f} "
        f"px={100*r_d10['px_im_iou']:.2f} | "
        f"kitchen={100*r_kit['obj_sc_ap_without_class']:.2f}/{100*r_kit['obj_sc_ap_with_class']:.2f} "
        f"px={100*r_kit['px_im_iou']:.2f} ({r_kit['obj_tp']}/{r_kit['total_gt']}, {r_kit['total_candidates']}c)",
        flush=True,
    )
    return arm, {"dev10": r_d10, "dev8": r_d8, "kitchen": r_kit}


def compute_patk(rec: dict, scenes: list[str], key: str = "obj_no_cls") -> dict:
    rows = []
    for s in scenes:
        for oid_s, conf, matched in rec[s][key]:
            rows.append((float(conf), s, int(oid_s), bool(matched)))
    rows.sort(key=lambda x: (-x[0], x[1], x[2]))
    n = len(rows)
    out = {"n_candidates": n}
    for k in (10, 20, 50, 100):
        if k > n:
            out[f"P@{k}"] = {"K": k, "note": f"N/A (only {n} candidates)"}
        else:
            top = rows[:k]
            tp = sum(1 for r in top if r[3])
            entry = {"K": k, "tp": tp, "fp": k - tp, "precision_pct": round(100.0 * tp / k, 2)}
            if k == n:
                entry["note"] = "full_candidate_set"
            out[f"P@{k}"] = entry
    return out


def paired_bootstrap_a_minus_b(
    rec_a: dict,
    rec_b: dict,
    scenes: list[str],
    official_a: dict,
    official_b: dict,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    n_sc = len(scenes)
    gt_o_full = sum(rec_a[s]["gt_objects"] for s in scenes)
    gt_r_full = sum(rec_a[s]["gt_regions"] for s in scenes)

    def full_aps(rec):
        return {
            "obj_sc_ap_without_class": compute_ap_from_pairs([(c, y) for s in scenes for _, c, y in rec[s]["obj_no_cls"]], gt_o_full),
            "obj_sc_ap_with_class": compute_ap_from_pairs([(c, y) for s in scenes for _, c, y in rec[s]["obj_with_cls"]], gt_o_full),
            "obj_im_ap": compute_ap_from_pairs([p for s in scenes for p in rec[s]["reg_infos"]], gt_r_full),
        }

    rep_a, rep_b = full_aps(rec_a), full_aps(rec_b)
    for met in ("obj_sc_ap_without_class", "obj_sc_ap_with_class", "obj_im_ap"):
        assert abs(rep_a[met] - official_a[met]) <= 2e-4, f"Replay mismatch A {met}: {rep_a[met]} vs {official_a[met]}"
        assert abs(rep_b[met] - official_b[met]) <= 2e-4, f"Replay mismatch B {met}: {rep_b[met]} vs {official_b[met]}"

    rng = np.random.default_rng(seed)
    d_nc = np.empty(n_boot, dtype=np.float64)
    d_wc = np.empty(n_boot, dtype=np.float64)
    d_im = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_sc, size=n_sc)
        gt_o = gt_r = 0
        anc, bnc, awc, bwc, aim, bim = [], [], [], [], [], []
        for idx in idxs:
            s = scenes[int(idx)]
            sa, sb = rec_a[s], rec_b[s]
            gt_o += sa["gt_objects"]
            gt_r += sa["gt_regions"]
            anc.extend((c, y) for _, c, y in sa["obj_no_cls"])
            bnc.extend((c, y) for _, c, y in sb["obj_no_cls"])
            awc.extend((c, y) for _, c, y in sa["obj_with_cls"])
            bwc.extend((c, y) for _, c, y in sb["obj_with_cls"])
            aim.extend(sa["reg_infos"])
            bim.extend(sb["reg_infos"])
        d_nc[b] = compute_ap_from_pairs(anc, gt_o) - compute_ap_from_pairs(bnc, gt_o)
        d_wc[b] = compute_ap_from_pairs(awc, gt_o) - compute_ap_from_pairs(bwc, gt_o)
        d_im[b] = compute_ap_from_pairs(aim, gt_r) - compute_ap_from_pairs(bim, gt_r)

    out = {}
    for met, arr in (("obj_sc_ap_without_class", d_nc), ("obj_sc_ap_with_class", d_wc), ("obj_im_ap", d_im)):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        obs_d = official_a[met] - official_b[met]
        rep_d = rep_a[met] - rep_b[met]
        assert abs(obs_d - rep_d) <= 4e-4, f"Direction/replay mismatch {met}: {obs_d} vs {rep_d}"
        out[met] = {
            "official_delta_pt": round(100.0 * obs_d, 2),
            "replay_delta_pt": round(100.0 * rep_d, 2),
            "boot_mean_delta_pt": round(100.0 * float(arr.mean()), 2),
            "ci95_pt": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
            "ci_includes_zero": bool(lo <= 0.0 <= hi),
            "p_gt_0": round(float((arr > 0.0).mean()), 4),
            "p_eq_0": round(float((arr == 0.0).mean()), 4),
            "p_lt_0": round(float((arr < 0.0).mean()), 4),
            "n_boot": n_boot,
            "seed": seed,
        }
    return out


def gt_change_type(gt_obj_v: dict) -> str:
    f1 = bool(gt_obj_v["frames"].get("video_1"))
    f2 = bool(gt_obj_v["frames"].get("video_2"))
    if f1 and f2:
        return "moved"
    if f1:
        return "removed"
    return "added"


def compute_single_video_stacked_iou(pred_frames: dict, gt_frames: dict, H: int, W: int) -> float:
    f_all = set(pred_frames.keys()) | set(gt_frames.keys())
    if not f_all:
        return 0.0
    inter = union = 0.0
    for f in f_all:
        pm = pred_frames.get(f)
        gm = gt_frames.get(f)
        if pm is None and gm is None:
            continue
        if pm is None:
            union += float(gm.sum())
        elif gm is None:
            union += float(pm.sum())
        else:
            inter += float(np.logical_and(pm, gm).sum())
            union += float(np.logical_or(pm, gm).sum())
    return float(inter / union) if union > 0.0 else 0.0


def load_scene_gt_cache(seqs: list[str]) -> dict:
    cache = {}
    for sc in seqs:
        gt_data = pickle.load(open(GT_DIR / sc / "segments.pkl", "rb"))
        target_hw = em.get_target_hw_from_gt(gt_data, 1024)
        assert target_hw is not None, f"Missing target_hw for {sc}"
        H, W = target_hw
        scene_gt_objects, scene_gt_labels, _ = em.extract_ground_truth(gt_data, H, W, 30)
        gt_objects = em.organize_gt_objects(scene_gt_objects, scene_gt_labels)
        gt_types = {gid: gt_change_type(gv) for gid, gv in gt_objects.items()}
        cache[sc] = {"H": H, "W": W, "gt_objects": gt_objects, "gt_types": gt_types}
    return cache


def collect_exact_matches_both_modes(pred_dir: Path, seqs: list[str], gt_cache: dict) -> dict:
    """Exact official no_cls AND with_class matching returning matched unique GT keys + per-object details."""
    args = type("A", (), {"iou_threshold": 0.5, "duplicate_match_threshold": 1})()
    matched_no_cls = set()
    matched_with_cls = set()
    obj_no_cls = {}
    obj_with_cls = {}
    gt_type_map = {}

    for sc in seqs:
        gc = gt_cache[sc]
        H, W, gt_objects = gc["H"], gc["W"], gc["gt_objects"]
        for gid, gtype in gc["gt_types"].items():
            gt_type_map[f"{sc}|gt{gid}"] = gtype

        pred_data = pickle.load(open(pred_dir / sc / "object_masks.pkl", "rb"))
        pf = {k: v for k, v in pred_data.items() if k not in ("H", "W") and ("video_1" in v or "video_2" in v)}
        for k, v in pf.items():
            v["confidence"] = em.compute_object_confidence(v)
            v["label"] = 1 if (v.get("video_1") and v.get("video_2")) else 0

        p_sorted = sorted(pf.items(), key=lambda x: x[1]["confidence"], reverse=True)

        seen_nc = set()
        for oid, ov in p_sorted:
            mg, miou = em.match_object_to_gt_overall_iou(ov, gt_objects, args, H, W, required_label=None)
            is_tp = False
            g_key = None
            if mg is not None and mg not in seen_nc:
                seen_nc.add(mg)
                is_tp = True
                g_key = f"{sc}|gt{mg}"
                matched_no_cls.add(g_key)
            obj_no_cls[f"{sc}|o{oid}"] = {
                "matched": is_tp,
                "gt_key": g_key,
                "conf": round(float(ov["confidence"]), 6),
                "label": int(ov["label"]),
                "max_iou": round(float(miou), 4),
            }

        seen_wc = set()
        for oid, ov in p_sorted:
            mg, miou = em.match_object_to_gt_overall_iou(ov, gt_objects, args, H, W, required_label=ov["label"])
            is_tp = False
            g_key = None
            if mg is not None and mg not in seen_wc:
                seen_wc.add(mg)
                is_tp = True
                g_key = f"{sc}|gt{mg}"
                matched_with_cls.add(g_key)
            obj_with_cls[f"{sc}|o{oid}"] = {
                "matched": is_tp,
                "gt_key": g_key,
                "conf": round(float(ov["confidence"]), 6),
                "label": int(ov["label"]),
                "max_iou": round(float(miou), 4),
            }

    return {
        "matched_no_cls": sorted(matched_no_cls),
        "matched_with_cls": sorted(matched_with_cls),
        "obj_no_cls": obj_no_cls,
        "obj_with_cls": obj_with_cls,
        "gt_type_map": gt_type_map,
    }


def summarize_gt_diff(set_a: set, set_b: set, gt_type_map: dict) -> dict:
    gained = sorted(set_a - set_b)
    lost = sorted(set_b - set_a)

    def by_type(keys):
        c = {"moved": 0, "added": 0, "removed": 0}
        for k in keys:
            t = gt_type_map.get(k, "unknown")
            c[t] = c.get(t, 0) + 1
        return c

    return {
        "a_tp": len(set_a),
        "b_tp": len(set_b),
        "net_delta": len(set_a) - len(set_b),
        "gained_count": len(gained),
        "gained_by_gt_type": by_type(gained),
        "gained_keys": gained,
        "lost_count": len(lost),
        "lost_by_gt_type": by_type(lost),
        "lost_keys": lost,
    }


def audit_merge_edges_dual_side_gt(
    arm_name: str,
    split_tag: str,
    seqs: list[str],
    freeze_audit: dict,
    arm_matches: dict,
    gt_cache: dict,
) -> dict:
    """For EVERY merge edge (u, w), compute separate video_1 & video_2 stacked GT IoUs and classify identity purity."""
    merge_key = {"R4+I": "I_merges", "R4+I_dino": "I_dino_merges", "R4+S+I": "R6_merges"}[arm_name]
    counts = {
        "total_merges": 0,
        "true_same_moved_gt": 0,            # BOTH side u (v1 > 0.5) AND side w (v2 > 0.5) match the EXACT SAME moved GT
        "same_moved_gt_partial_side": 0,    # Same moved GT has >0 overlap on BOTH sides, but at least one side <= 0.5 (ambiguity / partial support!)
        "one_side_gt_only_dominated": 0,    # Only ONE side overlaps a GT (other side = 0 overlap with that GT)
        "diff_gt_mismerge": 0,              # Side u (>0.5) and side w (>0.5) match TWO DIFFERENT GTs
        "both_fp_merge": 0,                 # Neither side matches (>0.5) and no same-GT dual overlap
        "official_no_cls_tp_merges": 0,
        "official_with_cls_tp_merges": 0,
    }
    edge_records = []

    for sc in seqs:
        sc_aud = freeze_audit["per_scene"][sc]
        merges = sc_aud[merge_key]
        if not merges:
            continue
        gc = gt_cache[sc]
        H, W, gt_objects, gt_types = gc["H"], gc["W"], gc["gt_objects"], gc["gt_types"]
        pred_arm = pickle.load(open(EXP_ROOT / f"outputs/preds/{arm_name}/{split_tag}/{sc}/object_masks.pkl", "rb"))
        new_to_orig = sc_aud["new_to_orig_oid_maps"][arm_name]
        pair_to_new_oid = {tuple(v): int(k) for k, v in new_to_orig.items() if len(v) == 2}

        for e in merges:
            u_oid, w_oid = int(e["u_oid"]), int(e["w_oid"])
            new_oid = pair_to_new_oid[(u_oid, w_oid)]
            ov = pred_arm[new_oid]
            pm_by_v = em.build_pred_masks_by_video(ov, H, W)
            pf1 = pm_by_v.get("video_1", {})
            pf2 = pm_by_v.get("video_2", {})

            # Compute per-GT v1_iou, v2_iou, merged_iou
            per_gt = {}
            for gid, gv in gt_objects.items():
                i1 = compute_single_video_stacked_iou(pf1, gv["frames"].get("video_1", {}), H, W)
                i2 = compute_single_video_stacked_iou(pf2, gv["frames"].get("video_2", {}), H, W)
                im = em.compute_stacked_mask_iou(pm_by_v, gv, H, W)
                per_gt[gid] = (i1, i2, im, gt_types[gid])

            best_v1_gid = max(per_gt.keys(), key=lambda g: per_gt[g][0]) if per_gt else None
            best_v2_gid = max(per_gt.keys(), key=lambda g: per_gt[g][1]) if per_gt else None
            best_m_gid = max(per_gt.keys(), key=lambda g: per_gt[g][2]) if per_gt else None

            v1_iou = per_gt[best_v1_gid][0] if best_v1_gid is not None else 0.0
            v2_iou = per_gt[best_v2_gid][1] if best_v2_gid is not None else 0.0
            m_iou = per_gt[best_m_gid][2] if best_m_gid is not None else 0.0

            # Dual-side purity classification
            same_moved_strict = [g for g, (i1, i2, im, gt) in per_gt.items() if gt == "moved" and i1 > 0.5 and i2 > 0.5]
            same_moved_partial = [g for g, (i1, i2, im, gt) in per_gt.items() if gt == "moved" and i1 > 0.0 and i2 > 0.0 and not (i1 > 0.5 and i2 > 0.5) and (i1 > 0.5 or i2 > 0.5 or im > 0.5)]

            if same_moved_strict:
                cat = "true_same_moved_gt"
                ref_g = max(same_moved_strict, key=lambda g: per_gt[g][2])
            elif best_v1_gid is not None and best_v2_gid is not None and v1_iou > 0.5 and v2_iou > 0.5 and best_v1_gid != best_v2_gid:
                cat = "diff_gt_mismerge"
                ref_g = best_m_gid
            elif same_moved_partial:
                cat = "same_moved_gt_partial_side"
                ref_g = max(same_moved_partial, key=lambda g: per_gt[g][2])
            elif (v1_iou > 0.5) or (v2_iou > 0.5) or (m_iou > 0.5):
                cat = "one_side_gt_only_dominated"
                ref_g = best_m_gid if m_iou > 0.5 else (best_v1_gid if v1_iou >= v2_iou else best_v2_gid)
            else:
                cat = "both_fp_merge"
                ref_g = best_m_gid

            nc_info = arm_matches["obj_no_cls"][f"{sc}|o{new_oid}"]
            wc_info = arm_matches["obj_with_cls"][f"{sc}|o{new_oid}"]
            counts["total_merges"] += 1
            counts[cat] += 1
            if nc_info["matched"]:
                counts["official_no_cls_tp_merges"] += 1
            if wc_info["matched"]:
                counts["official_with_cls_tp_merges"] += 1

            edge_records.append({
                "scene": sc,
                "u_oid_r4": u_oid,
                "w_oid_r4": w_oid,
                "merged_oid": new_oid,
                "purity_category": cat,
                "cos_proto": e.get("cos_proto"),
                "p_reid": e.get("p_reid"),
                "M_score": e.get("M_score"),
                "best_v1_gt": f"{sc}|gt{best_v1_gid}" if (best_v1_gid is not None and v1_iou > 0) else None,
                "best_v1_iou": round(v1_iou, 4),
                "best_v2_gt": f"{sc}|gt{best_v2_gid}" if (best_v2_gid is not None and v2_iou > 0) else None,
                "best_v2_iou": round(v2_iou, 4),
                "ref_gt": f"{sc}|gt{ref_g}" if (ref_g is not None and per_gt[ref_g][2] > 0) else None,
                "ref_gt_type": per_gt[ref_g][3] if (ref_g is not None and per_gt[ref_g][2] > 0) else None,
                "ref_v1_iou": round(per_gt[ref_g][0], 4) if ref_g is not None else 0.0,
                "ref_v2_iou": round(per_gt[ref_g][1], 4) if ref_g is not None else 0.0,
                "ref_merged_iou": round(per_gt[ref_g][2], 4) if ref_g is not None else 0.0,
                "official_no_cls_matched": nc_info["matched"],
                "official_no_cls_gt": nc_info["gt_key"],
                "official_with_cls_matched": wc_info["matched"],
                "official_with_cls_gt": wc_info["gt_key"],
            })

    return {"summary_counts": counts, "edges": edge_records}


def main():
    t0 = time.time()
    dev10 = sorted(json.loads(DEV10_JSON.read_text()))
    kitchen55 = sorted(json.loads((RAW_ROOT / "splits/val_split.json").read_text())["kitchen"])
    eval_dir = EXP_ROOT / "outputs/eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run official evaluations (R4 reused after SHA verify; 5 new arms run concurrently with 4 threads each)
    print("[stage4] Running official evaluations across 6 arms (5 concurrent workers, OMP=4)...", flush=True)
    official = {"dev10": {}, "dev8": {}, "kitchen": {}}
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(eval_one_arm, arm, dev10, eval_dir) for arm in ARMS]
        for fut in futs:
            arm, res = fut.result()
            for sp in ("dev10", "dev8", "kitchen"):
                official[sp][arm] = res[sp]

    # Also load R0 (T1) official results for reference comparison
    r0_official = {}
    for sp, fn in (
        ("dev10", "R0_dev10.txt"),
        ("dev8", "R0_dev8.txt"),
        ("kitchen", "R0_val_kitchen_frame_dup_1_obj_dup_1.txt"),
    ):
        r0_official[sp] = parse_eval_txt(PREV_EXP / "outputs/eval" / fn)

    # 2. Verify px/im IoU exact pixel TP/FP/FN invariance for I arms!
    for sp in ("dev10", "dev8", "kitchen"):
        for a, base in (("R4+I", "R4"), ("R4+I_dino", "R4"), ("R4+S+I", "R4+S")):
            assert official[sp][a]["px_tp"] == official[sp][base]["px_tp"], f"px_tp mismatch {sp} {a} vs {base}"
            assert official[sp][a]["px_fp"] == official[sp][base]["px_fp"], f"px_fp mismatch {sp} {a} vs {base}"
            assert official[sp][a]["px_fn"] == official[sp][base]["px_fn"], f"px_fn mismatch {sp} {a} vs {base}"
    print("[stage4] Verified BIT-EXACT px_tp/px_fp/px_fn invariance for R4+I==R4, R4+I_dino==R4, R4+S+I==R4+S!", flush=True)

    # 3. Collect per-scene replay records for all 6 arms + R0 (T1) on dev10 & kitchen55 (parallelized)
    print("[stage4] Collecting per-scene official replay records for Bootstrap & P@K...", flush=True)
    recs = {"dev10": {}, "kitchen": {}}
    rec_jobs = [
        ("dev10", "R0", PREV_EXP / "outputs/preds/R0/dev10", dev10),
        ("kitchen", "R0", PREV_EXP / "outputs/preds/R0/kitchen", kitchen55),
    ]
    for arm in ARMS:
        rec_jobs.append(("dev10", arm, EXP_ROOT / f"outputs/preds/{arm}/dev10", dev10))
        rec_jobs.append(("kitchen", arm, EXP_ROOT / f"outputs/preds/{arm}/kitchen", kitchen55))
    with ThreadPoolExecutor(max_workers=7) as ex:
        futs = [(sp, arm, ex.submit(collect_per_scene_records, pdir, seqs)) for sp, arm, pdir, seqs in rec_jobs]
        for sp, arm, fut in futs:
            recs[sp][arm] = fut.result()

    # 4. P@10/20/50/100 (both no_cls and with_class)
    patk = {"dev10": {}, "dev8": {}, "kitchen": {}}
    for sp, seqs, rec_sp in (("dev10", dev10, "dev10"), ("dev8", DEV8_STRICT, "dev10"), ("kitchen", kitchen55, "kitchen")):
        for arm in ARMS:
            patk[sp][arm] = {
                "no_cls": compute_patk(recs[rec_sp][arm], seqs, "obj_no_cls"),
                "with_cls": compute_patk(recs[rec_sp][arm], seqs, "obj_with_cls"),
            }

    # 5. 2,000-draw paired scene Bootstrap (seed=2026)
    pairs_boot = [
        ("R4+S", "R4"),
        ("R4+S", "R4+S_score"),
        ("R4+S_score", "R4"),
        ("R4+I", "R4"),
        ("R4+I", "R4+I_dino"),
        ("R4+I_dino", "R4"),
        ("R4+S+I", "R4+S"),
        ("R4+S+I", "R4+I"),
        ("R4+S+I", "R4"),
        ("R4+S+I", "R0"),
        ("R4+S", "R0"),
        ("R4+I", "R0"),
    ]
    boot = {"dev10": {}, "dev8": {}, "kitchen": {}}
    for sp, seqs, rec_sp in (("dev10", dev10, "dev10"), ("dev8", DEV8_STRICT, "dev10"), ("kitchen", kitchen55, "kitchen")):
        for a, b in pairs_boot:
            off_a = r0_official[sp] if a == "R0" else official[sp][a]
            off_b = r0_official[sp] if b == "R0" else official[sp][b]
            boot[sp][f"{a}_minus_{b}"] = paired_bootstrap_a_minus_b(
                recs[rec_sp][a], recs[rec_sp][b], seqs, off_a, off_b, n_boot=2000, seed=2026
            )

    # 6. Post-freeze GT Diagnostics: exact no_cls & with_class GT gain/loss, T1/R4 retention, and dual-side merge purity!
    print("[stage4] Running post-freeze GT gain/loss & dual-side merge purity diagnostics...", flush=True)
    gt_cache_dev10 = load_scene_gt_cache(dev10)
    gt_cache_kit = load_scene_gt_cache(kitchen55)

    matches = {"dev10": {}, "kitchen": {}}
    matches["dev10"]["R0"] = collect_exact_matches_both_modes(PREV_EXP / "outputs/preds/R0/dev10", dev10, gt_cache_dev10)
    matches["kitchen"]["R0"] = collect_exact_matches_both_modes(PREV_EXP / "outputs/preds/R0/kitchen", kitchen55, gt_cache_kit)
    for arm in ARMS:
        matches["dev10"][arm] = collect_exact_matches_both_modes(EXP_ROOT / f"outputs/preds/{arm}/dev10", dev10, gt_cache_dev10)
        matches["kitchen"][arm] = collect_exact_matches_both_modes(EXP_ROOT / f"outputs/preds/{arm}/kitchen", kitchen55, gt_cache_kit)

    def subset_matches(m_full: dict, seqs: list[str]) -> dict:
        ss = set(seqs)
        return {
            "matched_no_cls": [k for k in m_full["matched_no_cls"] if k.split("|")[0] in ss],
            "matched_with_cls": [k for k in m_full["matched_with_cls"] if k.split("|")[0] in ss],
            "gt_type_map": {k: v for k, v in m_full["gt_type_map"].items() if k.split("|")[0] in ss},
        }

    gt_diag = {"dev10": {}, "dev8": {}, "kitchen": {}}
    diff_pairs = [
        ("R4", "R0"),
        ("R4+S", "R4"),
        ("R4+S_score", "R4"),
        ("R4+S", "R4+S_score"),
        ("R4+S", "R0"),
        ("R4+I", "R4"),
        ("R4+I_dino", "R4"),
        ("R4+I", "R4+I_dino"),
        ("R4+I", "R0"),
        ("R4+S+I", "R4+S"),
        ("R4+S+I", "R4+I"),
        ("R4+S+I", "R4"),
        ("R4+S+I", "R0"),
    ]
    for sp, seqs, m_sp in (("dev10", dev10, "dev10"), ("dev8", DEV8_STRICT, "dev10"), ("kitchen", kitchen55, "kitchen")):
        m_sub = {a: subset_matches(matches[m_sp][a], seqs) for a in (["R0"] + ARMS)}
        gtm = m_sub["R4"]["gt_type_map"]
        # R0 TP vs R4 newly recovered GT sets
        r0_nc = set(m_sub["R0"]["matched_no_cls"])
        r4_nc = set(m_sub["R4"]["matched_no_cls"])
        r4_new_nc = r4_nc - r0_nc

        retention = {}
        for arm in ARMS:
            a_nc = set(m_sub[arm]["matched_no_cls"])
            a_wc = set(m_sub[arm]["matched_with_cls"])
            retention[arm] = {
                "r0_tp_retained": len(a_nc & r0_nc),
                "r0_tp_lost": len(r0_nc - a_nc),
                "r0_tp_lost_keys": sorted(r0_nc - a_nc),
                "r4_newly_recovered_retained": len(a_nc & r4_new_nc),
                "r4_newly_recovered_lost": len(r4_new_nc - a_nc),
                "r4_newly_recovered_lost_keys": sorted(r4_new_nc - a_nc),
                "new_gt_beyond_r4_no_cls": sorted(a_nc - r4_nc),
                "total_no_cls_tp": len(a_nc),
                "total_with_cls_tp": len(a_wc),
            }

        diffs = {}
        for a, b in diff_pairs:
            diffs[f"{a}_vs_{b}"] = {
                "no_cls": summarize_gt_diff(set(m_sub[a]["matched_no_cls"]), set(m_sub[b]["matched_no_cls"]), gtm),
                "with_cls": summarize_gt_diff(set(m_sub[a]["matched_with_cls"]), set(m_sub[b]["matched_with_cls"]), gtm),
            }
        gt_diag[sp] = {"t1_and_r4_tp_retention": retention, "pairwise_gt_diffs": diffs}

    # Dual-side stacked GT IoU identity purity audit for every merge edge
    fa_dev10 = json.loads((EXP_ROOT / "outputs/preds/freeze_audit_dev10.json").read_text())
    fa_kit = json.loads((EXP_ROOT / "outputs/preds/freeze_audit_kitchen.json").read_text())
    merge_purity = {"dev10": {}, "dev8": {}, "kitchen": {}}
    for arm in ("R4+I", "R4+I_dino", "R4+S+I"):
        merge_purity["dev10"][arm] = audit_merge_edges_dual_side_gt(arm, "dev10", dev10, fa_dev10, matches["dev10"][arm], gt_cache_dev10)
        merge_purity["dev8"][arm] = audit_merge_edges_dual_side_gt(arm, "dev10", DEV8_STRICT, fa_dev10, matches["dev10"][arm], gt_cache_dev10)
        merge_purity["kitchen"][arm] = audit_merge_edges_dual_side_gt(arm, "kitchen", kitchen55, fa_kit, matches["kitchen"][arm], gt_cache_kit)

    # Save summaries
    ablation_summary = {
        "experiment": "scenediff_innov2_selection_reid_r5_r6",
        "budget_dedup_params_B": 6.98,
        "arms": ARMS,
        "r0_reference_official": r0_official,
        "official": official,
        "precision_at_k": patk,
        "paired_bootstrap_2000_seed2026": boot,
        "wall_sec": round(time.time() - t0, 2),
    }
    (eval_dir / "r5_r6_ablation_summary.json").write_text(json.dumps(ablation_summary, indent=2))

    mech_diag = {
        "gt_gain_loss_and_retention": gt_diag,
        "merge_edge_dual_side_gt_purity": merge_purity,
    }
    (eval_dir / "r5_r6_mechanism_diagnostics.json").write_text(json.dumps(mech_diag, indent=2))
    print(f"[stage4] ALL EVALUATIONS & DIAGNOSTICS DONE in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
