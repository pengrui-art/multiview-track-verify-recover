#!/usr/bin/env python3
"""Stage E (CPU-only, strictly read-only over frozen predictions AFTER Stage D3 freeze):
1. Verify frozen SHA256 manifests for R5-D and R5_orig on test/varied (150) & test/kitchen (100).
2. Run unmodified official evaluate_multiview.py (via eval_scenediff_official.py, thr=None, IoU>0.5, dup=1)
   on R5-D and R5_orig; load verified historical frozen B0 and T1-4B official results.
3. Run 2,000-draw paired scene Bootstrap (seed=2026, incl. all 8 empty no-change scenes, independent
   official matching, exact summed per-scene pixel TP/FP/FN -> px/im IoU, hard non-resampled replay
   assertion <= 2e-4 & sign check) for:
     - R5_D - T1
     - R5_D - R5_orig
     - R5_D - B0
     - R5_orig - T1
4. Compute P@10/20/50/100, candidate counts, TP/FP/FN, Recall, pixel TP/FP/FN, and post-freeze
   unique-GT gained/lost diagnostics broken down by GT change type (added / removed / moved).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import sys
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
SCENEDIFF_REPO = SCENEDIFF_OFFICIAL / "repos/scene_diff"
OFFICIAL_EVAL_WRAPPER = SCENEDIFF_OFFICIAL / "scripts/eval_scenediff_official.py"
PY_SD = str(SCENEDIFF_OFFICIAL / ".venv/bin/python")
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
GT_DIR = RAW_ROOT / "data"

B0_PRED_DIR = SCENEDIFF_OFFICIAL / "outputs/scenediff_pred"
B0_EVAL_DIR = SCENEDIFF_OFFICIAL / "outputs/eval"
T1_TEST_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_t1_test_frozen")
EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")

B1_SCRIPTS = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_b1_counterfactual_geo/scripts")
R5_SCRIPTS = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_selection_reid_r5_r6/scripts")
sys.path.insert(0, str(B1_SCRIPTS))
sys.path.insert(0, str(SCENEDIFF_REPO / "scripts"))
sys.path.insert(0, str(R5_SCRIPTS))
import evaluate_multiview as em  # noqa: E402
from eval_b1 import compute_ap_from_pairs  # noqa: E402
from eval_and_bootstrap_r5_r6 import compute_patk, parse_eval_txt  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_frozen_sha(freeze_audit: dict, sp: str, arm: str, pred_dir: Path):
    shas = freeze_audit["splits"][sp]["sha256_manifests"][arm]
    for sc, exp_sha in shas.items():
        p = pred_dir / sc / "object_masks.pkl"
        assert p.exists(), f"Missing frozen file: {p}"
        got = sha256_file(p)
        assert got == exp_sha, f"SHA mismatch on {arm}/{sp}/{sc}: {got} != {exp_sha}"


def run_official_eval_wrapper(pred_dir: Path, splits: str, sets: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_actual = out_dir / f"eval_{splits}_{sets}_frame_dup_1_obj_dup_1.txt"
    json_out = out_dir / f"eval_{splits}_{sets}.json"
    if txt_actual.exists() and json_out.exists():
        res = json.loads(json_out.read_text())
        parsed = parse_eval_txt(txt_actual)
        res.update(parsed)
        return res
    cmd = [
        PY_SD,
        str(OFFICIAL_EVAL_WRAPPER),
        "--mode", "eval",
        "--pred-dir", str(pred_dir),
        "--out-dir", str(out_dir),
        "--splits", splits,
        "--sets", sets,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Official eval failed ({splits}/{sets} {pred_dir}):\n{proc.stdout}\n{proc.stderr}")
    res = json.loads(json_out.read_text())
    parsed = parse_eval_txt(txt_actual)
    res.update(parsed)
    return res


def get_gt_change_types(scene_names: list[str]) -> dict[str, str]:
    """Post-freeze read-only GT change-type map: 'scene|gt<orig_idx>' -> 'added' | 'removed' | 'moved'."""
    out = {}
    for sc in scene_names:
        seg = pickle.load(open(GT_DIR / sc / "segments.pkl", "rb"))
        for obj in seg.get("objects", []):
            ok = obj["original_obj_idx"]
            iv1 = bool(obj.get("in_video1", False))
            iv2 = bool(obj.get("in_video2", False))
            if iv1 and iv2:
                ctype = "moved"
            elif iv1 and not iv2:
                ctype = "removed"
            elif (not iv1) and iv2:
                ctype = "added"
            else:
                ctype = "other"
            out[f"{sc}|gt{ok}"] = ctype
    return out


def collect_per_scene_records_with_px(pred_dir: Path, scene_names: list[str]) -> dict:
    """Exact official per-scene evaluator returning AP tuples, matched unique GT IDs, AND exact pixel TP/FP/FN."""
    args = types.SimpleNamespace(
        pred_dir=str(pred_dir),
        gt_dir=str(GT_DIR),
        video_dir=str(GT_DIR),
        resample_rate=30,
        max_length=1024,
        iou_threshold=0.5,
        duplicate_match_threshold=1,
        per_frame_duplicate_match_threshold=1,
    )
    per_scene = {}
    for scene_name in scene_names:
        pdir = em.get_prediction_dir(args.pred_dir, scene_name)
        gdir = Path(args.gt_dir) / scene_name
        pred_data, gt_data = em.load_scene_data(pdir, gdir)
        target_hw = em.get_target_hw_from_gt(gt_data, args.max_length)
        if target_hw is not None:
            H, W = target_hw
        else:
            src_h, src_w = pred_data.get("H", 1024), pred_data.get("W", 576)
            scale = float(args.max_length) / float(max(src_h, src_w))
            H, W = max(1, int(round(src_h * scale))), max(1, int(round(src_w * scale)))

        scene_gt_objects, scene_gt_labels, scene_gt_by_label = em.extract_ground_truth(gt_data, H, W, args.resample_rate)
        scene_region_dets = em.extract_detections(pred_data, H, W)

        pred_merged = {"video_1": {}, "video_2": {}}
        gt_merged = {"video_1": {}, "video_2": {}}
        for det in scene_region_dets:
            vname = "video_1" if det["video"] == 1 else "video_2"
            fi = det["frame_idx"]
            dm = det["mask"].cpu().numpy().astype(bool)
            if fi not in pred_merged[vname]:
                pred_merged[vname][fi] = dm.copy()
            else:
                pred_merged[vname][fi] |= dm
        for (_, fi, v), gm in scene_gt_objects.items():
            vname = "video_1" if v == 1 else "video_2"
            gm_b = gm.cpu().numpy().astype(bool) if isinstance(gm, torch.Tensor) else np.asarray(gm, dtype=bool)
            if fi not in gt_merged[vname]:
                gt_merged[vname][fi] = gm_b.copy()
            else:
                gt_merged[vname][fi] |= gm_b

        px_tp = px_fp = px_fn = 0
        for vname in ("video_1", "video_2"):
            fids = set(pred_merged[vname].keys()) | set(gt_merged[vname].keys())
            for fi in fids:
                pm = pred_merged[vname].get(fi)
                gm = gt_merged[vname].get(fi)
                if pm is None:
                    px_fn += int(gm.sum())
                elif gm is None:
                    px_fp += int(pm.sum())
                else:
                    px_tp += int(np.logical_and(pm, gm).sum())
                    px_fp += int(np.logical_and(pm, ~gm).sum())
                    px_fn += int(np.logical_and(~pm, gm).sum())

        scene_gt_matched = {k: 0 for k in scene_gt_objects.keys()}
        reg_infos = []
        em.match_detections_to_gt(scene_region_dets, scene_gt_objects, scene_gt_labels, scene_gt_matched, reg_infos, scene_name, args)

        pred_filtered = {}
        for obj_k, obj_v in pred_data.items():
            if obj_k in ("H", "W"):
                continue
            has1 = "video_1" in obj_v and len(obj_v["video_1"]) > 0
            has2 = "video_2" in obj_v and len(obj_v["video_2"]) > 0
            if not (has1 or has2):
                continue
            entry = dict(obj_v)
            entry["label"] = 1 if (has1 and has2) else 0
            entry["confidence"] = em.compute_object_confidence(obj_v)
            pred_filtered[obj_k] = entry

        obj_nc, obj_wc = [], []
        em.evaluate_object_level(pred_filtered, scene_gt_objects, scene_gt_labels, obj_nc, obj_wc, scene_name, H, W, args)

        matched_gt_nc, matched_gt_wc = set(), set()
        for d in obj_nc:
            if d.get("matched") and d.get("matched_gt_id") is not None:
                matched_gt_nc.add(f"{scene_name}|gt{d['matched_gt_id']}")
        for d in obj_wc:
            if d.get("matched") and d.get("matched_gt_id") is not None:
                matched_gt_wc.add(f"{scene_name}|gt{d['matched_gt_id']}")

        if not matched_gt_nc and any(d.get("matched") for d in obj_nc):
            gt_objs_org = em.organize_gt_objects(scene_gt_objects, scene_gt_labels)
            used_nc, used_wc = set(), set()
            for obj_k in sorted(pred_filtered.keys(), key=lambda k: -pred_filtered[k]["confidence"]):
                ov = pred_filtered[obj_k]
                best_g, best_iou = em.match_object_to_gt_overall_iou(ov, gt_objs_org, args, H, W, required_label=None)
                if best_g is not None and best_iou >= args.iou_threshold and best_g not in used_nc:
                    used_nc.add(best_g)
                    matched_gt_nc.add(f"{scene_name}|gt{best_g}")
                best_gw, best_iouw = em.match_object_to_gt_overall_iou(ov, gt_objs_org, args, H, W, required_label=ov["label"])
                if best_gw is not None and best_iouw >= args.iou_threshold and best_gw not in used_wc:
                    used_wc.add(best_gw)
                    matched_gt_wc.add(f"{scene_name}|gt{best_gw}")

        per_scene[scene_name] = {
            "px_tp": int(px_tp),
            "px_fp": int(px_fp),
            "px_fn": int(px_fn),
            "gt_regions": int(len(scene_gt_objects)),
            "gt_objects": int(scene_gt_by_label[0] + scene_gt_by_label[1]),
            "reg_infos": [(float(d["confidence"]), bool(d["gt_matched"])) for d in reg_infos],
            "obj_no_cls": [(str(d["obj_id"]), float(d["confidence"]), bool(d["matched"])) for d in obj_nc],
            "obj_with_cls": [(str(d["obj_id"]), float(d["confidence"]), bool(d["matched"])) for d in obj_wc],
            "matched_gt_nc": sorted(matched_gt_nc),
            "matched_gt_wc": sorted(matched_gt_wc),
        }
    return per_scene


def paired_bootstrap_4metrics(
    rec_a: dict,
    rec_b: dict,
    scenes: list[str],
    off_a: dict,
    off_b: dict,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict:
    n_sc = len(scenes)
    gt_o_full = sum(rec_a[s]["gt_objects"] for s in scenes)
    gt_r_full = sum(rec_a[s]["gt_regions"] for s in scenes)

    def full_metrics(rec):
        tp = sum(rec[s]["px_tp"] for s in scenes)
        fp = sum(rec[s]["px_fp"] for s in scenes)
        fn = sum(rec[s]["px_fn"] for s in scenes)
        return {
            "obj_sc_ap_without_class": compute_ap_from_pairs([(c, y) for s in scenes for _, c, y in rec[s]["obj_no_cls"]], gt_o_full),
            "obj_sc_ap_with_class": compute_ap_from_pairs([(c, y) for s in scenes for _, c, y in rec[s]["obj_with_cls"]], gt_o_full),
            "obj_im_ap": compute_ap_from_pairs([p for s in scenes for p in rec[s]["reg_infos"]], gt_r_full),
            "px_im_iou": float(tp) / float(max(tp + fp + fn, 1)),
        }

    rep_a, rep_b = full_metrics(rec_a), full_metrics(rec_b)
    for met in ("obj_sc_ap_without_class", "obj_sc_ap_with_class", "obj_im_ap", "px_im_iou"):
        assert abs(rep_a[met] - off_a[met]) <= 2e-4, f"Replay mismatch A {met}: {rep_a[met]} vs {off_a[met]}"
        assert abs(rep_b[met] - off_b[met]) <= 2e-4, f"Replay mismatch B {met}: {rep_b[met]} vs {off_b[met]}"

    rng = np.random.default_rng(seed)
    d_nc = np.empty(n_boot, dtype=np.float64)
    d_wc = np.empty(n_boot, dtype=np.float64)
    d_im = np.empty(n_boot, dtype=np.float64)
    d_px = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idxs = rng.integers(0, n_sc, size=n_sc)
        gt_o = gt_r = 0
        anc, bnc, awc, bwc, aim, bim = [], [], [], [], [], []
        atp = afp = afn = btp = bfp = bfn = 0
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
            atp += sa["px_tp"]; afp += sa["px_fp"]; afn += sa["px_fn"]
            btp += sb["px_tp"]; bfp += sb["px_fp"]; bfn += sb["px_fn"]
        d_nc[b] = compute_ap_from_pairs(anc, gt_o) - compute_ap_from_pairs(bnc, gt_o)
        d_wc[b] = compute_ap_from_pairs(awc, gt_o) - compute_ap_from_pairs(bwc, gt_o)
        d_im[b] = compute_ap_from_pairs(aim, gt_r) - compute_ap_from_pairs(bim, gt_r)
        d_px[b] = (float(atp) / float(max(atp + afp + afn, 1))) - (float(btp) / float(max(btp + bfp + bfn, 1)))

    out = {}
    for met, arr in (
        ("obj_sc_ap_without_class", d_nc),
        ("obj_sc_ap_with_class", d_wc),
        ("obj_im_ap", d_im),
        ("px_im_iou", d_px),
    ):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        obs_d = off_a[met] - off_b[met]
        rep_d = rep_a[met] - rep_b[met]
        mean_d = float(arr.mean())
        assert abs(obs_d - rep_d) <= 4e-4, f"Sign/replay mismatch {met}: {obs_d} vs {rep_d}"
        if abs(obs_d) > 2e-3:
            assert (obs_d > 0 and mean_d > 0) or (obs_d < 0 and mean_d < 0), (
                f"Bootstrap sign mismatch {met}: obs={obs_d}, boot_mean={mean_d}"
            )
        out[met] = {
            "official_delta_pt": round(100.0 * obs_d, 2),
            "replay_delta_pt": round(100.0 * rep_d, 2),
            "boot_mean_delta_pt": round(100.0 * mean_d, 2),
            "ci95_pt": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
            "ci_includes_zero": bool(lo <= 0.0 <= hi),
            "p_gt_0": round(float((arr > 0.0).mean()), 4),
            "p_eq_0": round(float((arr == 0.0).mean()), 4),
            "p_lt_0": round(float((arr < 0.0).mean()), 4),
            "n_boot": n_boot,
            "seed": seed,
        }
    return out


def gt_diff_with_types(rec_a: dict, rec_b: dict, scenes: list[str], gt_types: dict[str, str]) -> dict:
    a_nc = {g for s in scenes for g in rec_a[s]["matched_gt_nc"]}
    b_nc = {g for s in scenes for g in rec_b[s]["matched_gt_nc"]}
    a_wc = {g for s in scenes for g in rec_a[s]["matched_gt_wc"]}
    b_wc = {g for s in scenes for g in rec_b[s]["matched_gt_wc"]}
    g_nc = sorted(a_nc - b_nc)
    l_nc = sorted(b_nc - a_nc)
    g_wc = sorted(a_wc - b_wc)
    l_wc = sorted(b_wc - a_wc)
    return {
        "no_cls_a": len(a_nc),
        "no_cls_b": len(b_nc),
        "no_cls_gained_n": len(g_nc),
        "no_cls_lost_n": len(l_nc),
        "no_cls_gained_by_type": dict(Counter(gt_types.get(g, "unknown") for g in g_nc)),
        "no_cls_lost_by_type": dict(Counter(gt_types.get(g, "unknown") for g in l_nc)),
        "with_cls_a": len(a_wc),
        "with_cls_b": len(b_wc),
        "with_cls_gained_n": len(g_wc),
        "with_cls_lost_n": len(l_wc),
        "with_cls_gained_by_type": dict(Counter(gt_types.get(g, "unknown") for g in g_wc)),
        "with_cls_lost_by_type": dict(Counter(gt_types.get(g, "unknown") for g in l_wc)),
    }


def main():
    t0 = time.time()
    freeze_audit = json.loads((EXP / "outputs/preds/freeze_audit_test_r5d.json").read_text())
    assert freeze_audit.get("frozen_before_test_eval") is True

    test_sp = json.loads((RAW_ROOT / "splits/test_split.json").read_text())
    assert len(test_sp["varied"]) == 150 and len(test_sp["kitchen"]) == 100

    eval_dir = EXP / "outputs/eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen SHA256 before running official eval
    for subset in ("varied", "kitchen"):
        sp = f"test_{subset}"
        for arm in ("R5_orig", "R5_D"):
            verify_frozen_sha(freeze_audit, sp, arm, EXP / "outputs/preds" / arm / sp)
    print("[Stage E] All 500 frozen test prediction files verified SHA256-exact!", flush=True)

    # 2. Run unmodified official evaluate_multiview.py on R5_orig & R5_D across test/varied & test/kitchen
    official_jobs = [
        ("R5_D", "varied", EXP / "outputs/preds/R5_D/test_varied", eval_dir / "R5_D_test_varied"),
        ("R5_orig", "varied", EXP / "outputs/preds/R5_orig/test_varied", eval_dir / "R5_orig_test_varied"),
        ("R5_D", "kitchen", EXP / "outputs/preds/R5_D/test_kitchen", eval_dir / "R5_D_test_kitchen"),
        ("R5_orig", "kitchen", EXP / "outputs/preds/R5_orig/test_kitchen", eval_dir / "R5_orig_test_kitchen"),
    ]
    official = {"test_varied": {}, "test_kitchen": {}}

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            (arm, subset): ex.submit(run_official_eval_wrapper, pdir, "test", subset, odir)
            for arm, subset, pdir, odir in official_jobs
        }
        for (arm, subset), fut in futs.items():
            res = fut.result()
            official[f"test_{subset}"][arm] = res
            print(
                f"  [OFFICIAL {arm:8s} test/{subset:7s}] "
                f"no_cls={100*res['obj_sc_ap_without_class']:.2f}% "
                f"with_cls={100*res['obj_sc_ap_with_class']:.2f}% "
                f"obj/im={100*res['obj_im_ap']:.2f}% "
                f"px/im={100*res['px_im_iou']:.2f}% "
                f"TP={res['obj_tp']}/{res['total_gt']} FP={res['obj_fp']} C={res['total_candidates']}",
                flush=True,
            )

    # Load verified historical frozen B0 & T1-4B official results
    for subset in ("varied", "kitchen"):
        sp = f"test_{subset}"
        b0_txt = B0_EVAL_DIR / f"eval_test_{subset}_frame_dup_1_obj_dup_1.txt"
        t1_txt = T1_TEST_ROOT / f"outputs/eval/test_{subset}/eval_test_{subset}_frame_dup_1_obj_dup_1.txt"
        b0_r = parse_eval_txt(b0_txt)
        t1_r = parse_eval_txt(t1_txt)
        b0_r["not_predicted_scenes"] = 0
        t1_r["not_predicted_scenes"] = 0
        official[sp]["B0"] = b0_r
        official[sp]["T1"] = t1_r

    # 3. Collect per-scene records (incl. exact pixel TP/FP/FN & matched GTs) for all 4 arms on both splits
    pred_dirs = {
        "test_varied": {
            "B0": B0_PRED_DIR,
            "T1": T1_TEST_ROOT / "outputs/preds/T1_test_varied",
            "R5_orig": EXP / "outputs/preds/R5_orig/test_varied",
            "R5_D": EXP / "outputs/preds/R5_D/test_varied",
        },
        "test_kitchen": {
            "B0": B0_PRED_DIR,
            "T1": T1_TEST_ROOT / "outputs/preds/T1_test_kitchen",
            "R5_orig": EXP / "outputs/preds/R5_orig/test_kitchen",
            "R5_D": EXP / "outputs/preds/R5_D/test_kitchen",
        },
    }

    recs = {"test_varied": {}, "test_kitchen": {}}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {}
        for subset in ("varied", "kitchen"):
            sp = f"test_{subset}"
            seqs = test_sp[subset]
            for arm, pdir in pred_dirs[sp].items():
                futs[(sp, arm)] = ex.submit(collect_per_scene_records_with_px, pdir, seqs)
        for (sp, arm), fut in futs.items():
            recs[sp][arm] = fut.result()

    # 4. 2,000-draw 4-metric paired Bootstrap + P@K + GT gained/lost by change type
    bootstrap = {}
    patk = {}
    gt_diag = {}
    split_meta = {}

    comparisons = [
        ("R5_D_minus_T1", "R5_D", "T1"),
        ("R5_D_minus_R5_orig", "R5_D", "R5_orig"),
        ("R5_D_minus_B0", "R5_D", "B0"),
        ("R5_orig_minus_T1", "R5_orig", "T1"),
    ]

    for subset in ("varied", "kitchen"):
        sp = f"test_{subset}"
        seqs = test_sp[subset]
        gt_types = get_gt_change_types(seqs)
        no_chg = [s for s in seqs if recs[sp]["R5_D"][s]["gt_objects"] == 0]
        split_meta[sp] = {
            "n_scenes": len(seqs),
            "n_no_change_scenes": len(no_chg),
            "total_gt_objects": sum(recs[sp]["R5_D"][s]["gt_objects"] for s in seqs),
            "total_gt_regions": sum(recs[sp]["R5_D"][s]["gt_regions"] for s in seqs),
            "gt_objects_by_change_type": dict(Counter(gt_types.values())),
        }

        bootstrap[sp] = {}
        for cname, a_k, b_k in comparisons:
            bootstrap[sp][cname] = paired_bootstrap_4metrics(
                recs[sp][a_k], recs[sp][b_k], seqs, official[sp][a_k], official[sp][b_k], 2000, 2026
            )

        patk[sp] = {arm: compute_patk(recs[sp][arm], seqs) for arm in ("B0", "T1", "R5_orig", "R5_D")}
        gt_diag[sp] = {
            "R5_D_vs_T1": gt_diff_with_types(recs[sp]["R5_D"], recs[sp]["T1"], seqs, gt_types),
            "R5_D_vs_R5_orig": gt_diff_with_types(recs[sp]["R5_D"], recs[sp]["R5_orig"], seqs, gt_types),
            "R5_D_vs_B0": gt_diff_with_types(recs[sp]["R5_D"], recs[sp]["B0"], seqs, gt_types),
            "R5_orig_vs_T1": gt_diff_with_types(recs[sp]["R5_orig"], recs[sp]["T1"], seqs, gt_types),
        }

        # Add exact summed pixel stats from records (cross-checked vs official txt)
        for arm in ("B0", "T1", "R5_orig", "R5_D"):
            tp = sum(recs[sp][arm][s]["px_tp"] for s in seqs)
            fp = sum(recs[sp][arm][s]["px_fp"] for s in seqs)
            fn = sum(recs[sp][arm][s]["px_fn"] for s in seqs)
            official[sp][arm]["px_tp_replay"] = int(tp)
            official[sp][arm]["px_fp_replay"] = int(fp)
            official[sp][arm]["px_fn_replay"] = int(fn)

    summary = {
        "task": "scenediff_r5d_test_frozen_4b",
        "protocol": "Single-shot frozen test evaluation: ONLY main method R5-D + pre-registered intermediate control R5_orig (R4+S) + cached B0 & T1-4B baselines. thr=None, IoU>0.5, dup=1, NO RC-3D, NO tuning.",
        "exact_dedup_params": 6979645778,
        "split_meta": split_meta,
        "official": official,
        "paired_bootstrap_2000_seed2026": bootstrap,
        "patk": patk,
        "gt_gain_loss_diagnostics": gt_diag,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_p = eval_dir / "r5d_test_frozen_4b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[STAGE E TEST EVAL & BOOTSTRAP COMPLETE] in {summary['wall_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
