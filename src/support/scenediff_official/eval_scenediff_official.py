#!/usr/bin/env python3
"""Official SceneDiff multiview evaluator wrapper with strict completeness, integrity, and sanity verification.

Calls `repos/scene_diff/scripts/evaluate_multiview.py` directly without altering official
evaluation logic, and rejects incomplete/missing/corrupted prediction sets by default.
"""
import argparse
import json
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORK_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
REPO_ROOT = WORK_ROOT / "repos/scene_diff"
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")


def ensure_data_symlink():
    link_dir = REPO_ROOT / "data"
    link_dir.mkdir(exist_ok=True)
    link_path = link_dir / "scenediff_benchmark"
    if not link_path.exists():
        link_path.symlink_to(RAW_ROOT)


def get_expected_scenes(splits: str, sets: str):
    val_sp = json.loads((RAW_ROOT / "splits/val_split.json").read_text())
    test_sp = json.loads((RAW_ROOT / "splits/test_split.json").read_text())
    val_sp["all"] = val_sp["varied"] + val_sp["kitchen"]
    test_sp["all"] = test_sp["varied"] + test_sp["kitchen"]
    if splits == "val":
        scenes = list(val_sp[sets])
    elif splits == "test":
        scenes = list(test_sp[sets])
    else:
        scenes = list(val_sp[sets]) + list(test_sp[sets])
    assert len(scenes) == len(set(scenes)), "Duplicate scenes in split file!"
    return scenes


def audit_prediction_dir(pred_dir: Path, expected_scenes):
    """Verify every expected scene has a readable, non-corrupt object_masks.pkl."""
    missing = []
    corrupted = []
    for s in expected_scenes:
        p = pred_dir / s / "object_masks.pkl"
        if not p.exists():
            missing.append(s)
            continue
        try:
            with open(p, "rb") as f:
                data = pickle.load(f)
            if not isinstance(data, dict) or "H" not in data or "W" not in data:
                corrupted.append((s, "missing H/W keys or non-dict"))
        except Exception as e:
            corrupted.append((s, f"{type(e).__name__}: {e}"))
    return missing, corrupted


def parse_eval_txt(txt_path: Path):
    text = txt_path.read_text()
    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    return {
        "scenes_evaluated": grab(r"Scenes:\s*(\d+)", int),
        "duplicate_match_threshold": grab(r"Duplicate match threshold:\s*(\d+)", int),
        "per_frame_duplicate_threshold": grab(r"Per-frame duplicate threshold:\s*(\d+)", int),
        "iou_threshold": grab(r"IoU threshold:\s*([0-9.]+)", float),
        "px_im_iou": grab(r"Metric 1: px/im IoU .*?:\s*([0-9.]+)", float),
        "obj_im_ap": grab(r"Metric 2: obj/im AP .*?:\s*([0-9.]+)", float),
        "obj_sc_ap_without_class": grab(r"Metric 3a: obj/sc AP \(without class requirement\):\s*([0-9.]+)", float),
        "obj_sc_ap_with_class": grab(r"Metric 3b: obj/sc AP \(with class requirement\):\s*([0-9.]+)", float),
        "obj_tp": grab(r"True Positives:\s*(\d+)", int),
        "obj_fp": grab(r"False Positives:\s*(\d+)", int),
        "obj_fn": grab(r"False Negatives:\s*(\d+)", int),
        "raw_file": str(txt_path),
    }


def run_official_eval(pred_dir: Path, splits: str, sets: str, out_base: Path, python_bin: str):
    expected_scenes = get_expected_scenes(splits, sets)
    missing, corrupted = audit_prediction_dir(pred_dir, expected_scenes)
    if missing or corrupted:
        raise RuntimeError(
            f"Prediction integrity check FAILED for {splits}/{sets} (expected {len(expected_scenes)} scenes): "
            f"missing={len(missing)} {missing[:5]}, corrupted={len(corrupted)} {corrupted[:5]}"
        )

    ensure_data_symlink()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        str(REPO_ROOT / "scripts/evaluate_multiview.py"),
        "--pred_dir", str(pred_dir),
        "--gt_dir", str(RAW_ROOT / "data"),
        "--video_dir", str(RAW_ROOT / "data"),
        "--splits", splits,
        "--sets", sets,
        "--output_path", str(out_base),
        "--visualize", "False",
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"evaluate_multiview.py failed with code {proc.returncode}")

    actual_out = out_base.parent / f"{out_base.stem}_frame_dup_1_obj_dup_1{out_base.suffix}"
    res = parse_eval_txt(actual_out)
    m_not = re.search(r"Not predicted:\s*(\d+)\s*scenes", proc.stdout)
    res["not_predicted_scenes"] = int(m_not.group(1)) if m_not else None
    res["expected_scenes"] = len(expected_scenes)
    res["split"] = splits
    res["set"] = sets
    if res["scenes_evaluated"] != len(expected_scenes) or res["not_predicted_scenes"] != 0:
        raise RuntimeError(f"Denominator mismatch: {res}")
    return res


def build_sanity_predictions(sanity_dir: Path, mode: str, splits: str, sets: str):
    scenes = get_expected_scenes(splits, sets)
    for scene in scenes:
        gt = pickle.load(open(RAW_ROOT / "data" / scene / "segments.pkl", "rb"))
        H, W = 518, 294
        for vk in ("video1_objects", "video2_objects"):
            for _, frames in gt.get(vk, {}).items():
                for _, meta in frames.items():
                    if "size" in meta and len(meta["size"]) >= 2:
                        W, H = int(meta["size"][0]), int(meta["size"][1])
                        break
                break
        om = {"H": H, "W": W}
        if mode == "oracle":
            for obj in gt.get("objects", []):
                ok = obj["original_obj_idx"]
                iv1, iv2 = obj.get("in_video1", False), obj.get("in_video2", False)
                if not (iv1 or iv2):
                    continue
                entry = {}
                if iv1 and ok in gt["video1_objects"]:
                    v1 = {}
                    for fi, rle in gt["video1_objects"][ok].items():
                        fi_i = int(fi)
                        if fi_i % 30 == 0:
                            v1[fi_i // 30] = {"mask": rle, "cost": 1.0}
                    if v1:
                        entry["video_1"] = v1
                if iv2 and ok in gt["video2_objects"]:
                    v2 = {}
                    for fi, rle in gt["video2_objects"][ok].items():
                        fi_i = int(fi)
                        if fi_i % 30 == 0:
                            v2[fi_i // 30] = {"mask": rle, "cost": 1.0}
                    if v2:
                        entry["video_2"] = v2
                if entry:
                    om[ok] = entry
        dst = sanity_dir / scene / "object_masks.pkl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            pickle.dump(om, f)
    return len(scenes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="eval", choices=["eval", "sanity_check"])
    ap.add_argument("--pred-dir", default=str(WORK_ROOT / "outputs/scenediff_pred"))
    ap.add_argument("--out-dir", default=str(WORK_ROOT / "outputs/eval"))
    ap.add_argument("--splits", default="val", choices=["val", "test", "all"])
    ap.add_argument("--sets", default="varied", choices=["varied", "kitchen", "all"])
    args = ap.parse_args()

    py = sys.executable
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "sanity_check":
        report = {"note": "EVALUATOR VERIFICATION ONLY (NOT MODEL SCORES)"}
        empty_dir = WORK_ROOT / "outputs/_sanity_empty"
        oracle_dir = WORK_ROOT / "outputs/_sanity_oracle"
        miss_dir = WORK_ROOT / "outputs/_sanity_missing_reject"
        corrupt_dir = WORK_ROOT / "outputs/_sanity_corrupt_reject"

        # 1) Empty predictions across all 4 official splits
        for sp, st in [("val", "varied"), ("val", "kitchen"), ("test", "varied"), ("test", "kitchen")]:
            build_sanity_predictions(empty_dir, "empty", sp, st)
            res = run_official_eval(empty_dir, sp, st, out_dir / f"sanity_empty_{sp}_{st}.txt", py)
            assert res["px_im_iou"] == 0.0 and res["obj_im_ap"] == 0.0 and res["obj_sc_ap_without_class"] == 0.0 and res["obj_sc_ap_with_class"] == 0.0
            report[f"empty_{sp}_{st}"] = res
            print(f"[SANITY empty {sp}/{st}] scenes={res['scenes_evaluated']} fn={res['obj_fn']} px_iou={res['px_im_iou']}", flush=True)

        # 2) GT-oracle replay on val/varied
        build_sanity_predictions(oracle_dir, "oracle", "val", "varied")
        res_o = run_official_eval(oracle_dir, "val", "varied", out_dir / "sanity_oracle_val_varied.txt", py)
        assert res_o["px_im_iou"] == 1.0 and res_o["obj_im_ap"] == 1.0
        assert res_o["obj_sc_ap_without_class"] == 1.0 and res_o["obj_sc_ap_with_class"] == 1.0
        assert res_o["obj_fn"] == 0 and res_o["obj_fp"] == 0
        report["oracle_val_varied"] = res_o
        print(f"[SANITY oracle val/varied] ALL 4 METRICS = 1.0000 (tp={res_o['obj_tp']}, fn={res_o['obj_fn']})", flush=True)

        # 3) Missing-prediction rejection test (drop 1 scene from val/varied -> must raise)
        if miss_dir.exists():
            shutil.rmtree(miss_dir)
        build_sanity_predictions(miss_dir, "empty", "val", "varied")
        dropped = get_expected_scenes("val", "varied")[0]
        shutil.rmtree(miss_dir / dropped)
        try:
            run_official_eval(miss_dir, "val", "varied", out_dir / "sanity_should_not_exist.txt", py)
            raise AssertionError("Missing-prediction rejection FAILED: evaluator accepted 49/50 scenes!")
        except RuntimeError as e:
            report["missing_rejection_test"] = {"passed": True, "dropped_scene": dropped, "error_message": str(e)}
            print(f"[SANITY missing_rejection] PASSED: rejected 49/50 ({e})", flush=True)

        # 4) Corrupted-pickle rejection test -> must raise
        if corrupt_dir.exists():
            shutil.rmtree(corrupt_dir)
        build_sanity_predictions(corrupt_dir, "empty", "val", "varied")
        corrupt_scene = get_expected_scenes("val", "varied")[0]
        (corrupt_dir / corrupt_scene / "object_masks.pkl").write_bytes(b"NOT_A_VALID_PICKLE")
        try:
            run_official_eval(corrupt_dir, "val", "varied", out_dir / "sanity_should_not_exist2.txt", py)
            raise AssertionError("Corrupted-file rejection FAILED!")
        except RuntimeError as e:
            report["corrupt_rejection_test"] = {"passed": True, "corrupted_scene": corrupt_scene, "error_message": str(e)}
            print(f"[SANITY corrupt_rejection] PASSED: rejected corrupted file ({e})", flush=True)

        # Clean up temporary sanity prediction dirs to save disk space
        for d in (empty_dir, oracle_dir, miss_dir, corrupt_dir):
            if d.exists():
                shutil.rmtree(d)

        (out_dir / "scenediff_evaluator_sanity.json").write_text(json.dumps(report, indent=2))
        print("[SCENEDIFF EVALUATOR SANITY ALL PASSED]", flush=True)
        return

    res = run_official_eval(Path(args.pred_dir), args.splits, args.sets, out_dir / f"eval_{args.splits}_{args.sets}.txt", py)
    summary_path = out_dir / f"eval_{args.splits}_{args.sets}.json"
    summary_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
