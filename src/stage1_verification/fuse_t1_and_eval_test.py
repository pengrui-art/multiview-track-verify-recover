#!/usr/bin/env python3
"""Frozen zero-shot T1 score fusion, strict val replay verification (55.36% / 31.43%),
bit-exact non-cost-field invariance audit, unmodified official SceneDiff test evaluation
(test/varied 150 & test/kitchen 100), and sign-verified 2,000-draw paired scene Bootstrap (T1 - B0).

EXACT FROZEN T1 FORMULA (verified bit-exact against scenediff_innov1_track_reliability_zs T1):
  c0 = max(float(m["cost"]), 1e-6)
  s_A1 = (float(crop_scores[qid]["p"][1]) if qid in crop_scores else 1.0) * c0
  r_T1 = round(float(L_v / max(T_v, 1)), 6)   # L_v = len(d[vk]), T_v = len(cached video{v}_frames)
  s_T1 = r_T1 * s_A1
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
B0_PRED_DIR = SCENEDIFF_OFFICIAL / "outputs/scenediff_pred"
B0_EVAL_DIR = SCENEDIFF_OFFICIAL / "outputs/eval"
FRAMES_DIR = SCENEDIFF_OFFICIAL / "cache/scenediff_frames"
OFFICIAL_EVAL_WRAPPER = SCENEDIFF_OFFICIAL / "scripts/eval_scenediff_official.py"
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
PY_SD = str(SCENEDIFF_OFFICIAL / ".venv/bin/python")

B0_VLM_ZS_DIR = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_b0_vlm_4b/outputs/scores/zeroshot")
VAL_T1_REF_DIR = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov1_track_reliability_zs/outputs/preds/T1")
ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_t1_test_frozen")

B1_SCRIPTS = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_b1_counterfactual_geo/scripts")
sys.path.insert(0, str(B1_SCRIPTS))
from eval_b1 import collect_per_scene_records, compute_ap_from_pairs  # noqa: E402


def load_crop_scores(path: Path) -> dict[str, dict]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            assert r["id"] not in out, f"Duplicate score id: {r['id']}"
            out[r["id"]] = r
    return out


def build_t1_preds_and_audit(
    seqs: list[str],
    crop_scores: dict[str, dict],
    out_dir: Path,
    ref_t1_dir: Path | None = None,
) -> dict:
    """Build T1 object_masks.pkl files and perform strict bit-exact non-cost-field invariance audit."""
    total_objs = 0
    total_masks = 0
    has_place_masks = 0
    fallback_b0_masks = 0
    max_cost_diff_vs_ref = 0.0
    max_s_above_c0 = 0.0
    min_s = float("inf")
    max_s = float("-inf")
    invariance_failures = 0
    non_cost_keys_seen = set()
    p_place_vals = []
    r_t1_vals = []

    for seq in seqs:
        om_b0 = pickle.load(open(B0_PRED_DIR / seq / "object_masks.pkl", "rb"))
        frames = {
            v: sorted((FRAMES_DIR / seq / f"video{v}_frames").glob("*.jpg"))
            for v in (1, 2)
        }
        T_by_v = {1: len(frames[1]), 2: len(frames[2])}
        assert T_by_v[1] > 0 and T_by_v[2] > 0, f"Missing frames for {seq}"

        new_om = {"H": om_b0.get("H"), "W": om_b0.get("W")}
        ref_om = pickle.load(open(ref_t1_dir / seq / "object_masks.pkl", "rb")) if ref_t1_dir else None

        for oid, d in om_b0.items():
            if oid in ("H", "W"):
                continue
            total_objs += 1
            nd = {}
            for vk, fr in d.items():
                v = 1 if vk == "video_1" else 2
                L_v = len(fr)
                T_v = T_by_v[v]
                r_T1 = round(float(L_v / max(T_v, 1)), 6)
                nd[vk] = {}
                for f_key, m in fr.items():
                    total_masks += 1
                    qid = f"{seq}|o{oid}|{v}:{int(f_key)}"
                    c0 = max(float(m["cost"]), 1e-6)
                    cr = crop_scores.get(qid)
                    if cr is None:
                        fallback_b0_masks += 1
                        s_a1 = 1.0 * c0
                    else:
                        has_place_masks += 1
                        pp = float(cr["p"][1])
                        p_place_vals.append(pp)
                        s_a1 = pp * c0
                    s_t1 = float(r_T1 * s_a1)
                    assert np.isfinite(s_t1) and 0.0 <= s_t1 <= c0 + 1e-9, (
                        f"Invalid T1 score on {qid}: s_t1={s_t1}, c0={c0}, r_T1={r_T1}"
                    )
                    max_s_above_c0 = max(max_s_above_c0, s_t1 - c0)
                    min_s = min(min_s, s_t1)
                    max_s = max(max_s, s_t1)
                    r_t1_vals.append(r_T1)

                    new_m = dict(m, cost=s_t1)
                    # Bit-exact non-cost-field invariance check against B0
                    if set(new_m.keys()) != set(m.keys()):
                        invariance_failures += 1
                    for k_fld in m.keys():
                        if k_fld == "cost":
                            continue
                        non_cost_keys_seen.add(k_fld)
                        if new_m[k_fld] != m[k_fld]:
                            invariance_failures += 1

                    if ref_om is not None:
                        s_ref = float(ref_om[oid][vk][f_key]["cost"])
                        max_cost_diff_vs_ref = max(max_cost_diff_vs_ref, abs(s_t1 - s_ref))

                    nd[vk][f_key] = new_m
            new_om[oid] = nd

        # Scene-level structural invariance checks against B0
        assert set(new_om.keys()) == set(om_b0.keys()), f"Object key mismatch on {seq}"
        assert new_om["H"] == om_b0["H"] and new_om["W"] == om_b0["W"], f"H/W mismatch on {seq}"

        dst = out_dir / seq / "object_masks.pkl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(new_om, open(dst, "wb"))

    assert invariance_failures == 0, f"Non-cost-field invariance failures: {invariance_failures}"
    p_arr = np.array(p_place_vals, dtype=np.float64) if p_place_vals else np.array([0.0])
    r_arr = np.array(r_t1_vals, dtype=np.float64) if r_t1_vals else np.array([0.0])
    out = {
        "scenes": len(seqs),
        "candidate_objects": total_objs,
        "total_masks": total_masks,
        "valid_local_place_masks": has_place_masks,
        "valid_local_place_coverage": round(has_place_masks / max(total_masks, 1), 4),
        "fallback_b0_masks": fallback_b0_masks,
        "fallback_b0_rate": round(fallback_b0_masks / max(total_masks, 1), 4),
        "p_place_mean_valid": round(float(p_arr.mean()), 5),
        "p_place_median_valid": round(float(np.median(p_arr)), 5),
        "r_T1_mean": round(float(r_arr.mean()), 5),
        "r_T1_median": round(float(np.median(r_arr)), 5),
        "score_min": round(float(min_s), 8) if total_masks else None,
        "score_max": round(float(max_s), 8) if total_masks else None,
        "max_score_above_c0": float(max_s_above_c0),
        "non_cost_fields_checked_bit_exact": sorted(non_cost_keys_seen),
        "invariance_failures": invariance_failures,
    }
    if ref_t1_dir is not None:
        out["max_cost_abs_diff_vs_ref_val_T1"] = float(max_cost_diff_vs_ref)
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
    """Explicit A - B paired scene-level Bootstrap (including no-change scenes where gt_objects==0).
    Verifies non-resampled replay AP matches official AP for BOTH A and B (<= 2e-4)
    and verifies sign consistency against official AP(A) - AP(B).
    """
    n_sc = len(scenes)
    no_change_scenes = [s for s in scenes if rec_a[s]["gt_objects"] == 0]
    for s in scenes:
        assert rec_a[s]["gt_objects"] == rec_b[s]["gt_objects"]
        assert rec_a[s]["gt_regions"] == rec_b[s]["gt_regions"]

    gt_o_full = sum(rec_a[s]["gt_objects"] for s in scenes)
    gt_r_full = sum(rec_a[s]["gt_regions"] for s in scenes)

    def full_aps(rec):
        return {
            "obj_sc_ap_without_class": compute_ap_from_pairs(
                [(c, y) for s in scenes for _, c, y in rec[s]["obj_no_cls"]], gt_o_full
            ),
            "obj_sc_ap_with_class": compute_ap_from_pairs(
                [(c, y) for s in scenes for _, c, y in rec[s]["obj_with_cls"]], gt_o_full
            ),
            "obj_im_ap": compute_ap_from_pairs(
                [p for s in scenes for p in rec[s]["reg_infos"]], gt_r_full
            ),
        }

    rep_a = full_aps(rec_a)
    rep_b = full_aps(rec_b)
    replay_audit = {}
    for met in ("obj_sc_ap_without_class", "obj_sc_ap_with_class", "obj_im_ap"):
        da = abs(rep_a[met] - official_a[met])
        db = abs(rep_b[met] - official_b[met])
        assert da <= 2e-4, f"Replay mismatch T1 {met}: {rep_a[met]} vs {official_a[met]}"
        assert db <= 2e-4, f"Replay mismatch B0 {met}: {rep_b[met]} vs {official_b[met]}"
        replay_audit[met] = {
            "replay_T1": round(rep_a[met], 4),
            "official_T1": official_a[met],
            "abs_diff_T1": round(da, 5),
            "replay_B0": round(rep_b[met], 4),
            "official_B0": official_b[met],
            "abs_diff_B0": round(db, 5),
            "non_resampled_delta_pt": round((rep_a[met] - rep_b[met]) * 100.0, 2),
            "official_delta_pt": round((official_a[met] - official_b[met]) * 100.0, 2),
        }

    rng = np.random.default_rng(seed)
    d_nc = np.empty(n_boot, dtype=np.float64)
    d_wc = np.empty(n_boot, dtype=np.float64)
    d_im = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n_sc, size=n_sc)
        gt_o = 0
        gt_r = 0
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

    def summarize_draws(arr: np.ndarray, met: str) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        mean_d = float(arr.mean())
        obs_d = official_a[met] - official_b[met]
        if abs(obs_d) > 5e-4:
            assert (obs_d > 0 and mean_d > 0) or (obs_d < 0 and mean_d < 0), (
                f"Bootstrap sign mismatch on {met}: obs={obs_d}, boot_mean={mean_d}"
            )
        return {
            "official_delta_pt": round(obs_d * 100.0, 2),
            "replay_delta_pt": round((rep_a[met] - rep_b[met]) * 100.0, 2),
            "boot_mean_delta_pt": round(mean_d * 100.0, 2),
            "ci95_pt": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
            "p_gt_0": round(float(np.mean(arr > 0.0)), 4),
            "p_eq_0": round(float(np.mean(arr == 0.0)), 4),
            "p_lt_0": round(float(np.mean(arr < 0.0)), 4),
            "n_boot": n_boot,
            "seed": seed,
        }

    return {
        "n_scenes": n_sc,
        "n_no_change_scenes": len(no_change_scenes),
        "total_gt_objects": gt_o_full,
        "total_gt_regions": gt_r_full,
        "replay_audit": replay_audit,
        "T1_minus_B0": {
            "obj_sc_ap_without_class": summarize_draws(d_nc, "obj_sc_ap_without_class"),
            "obj_sc_ap_with_class": summarize_draws(d_wc, "obj_sc_ap_with_class"),
            "obj_im_ap": summarize_draws(d_im, "obj_im_ap"),
        },
    }


def run_official_eval_wrapper(pred_dir: Path, splits: str, sets: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"Official eval failed ({splits}/{sets}):\n{proc.stdout}\n{proc.stderr}")
    return json.loads((out_dir / f"eval_{splits}_{sets}.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["verify_val", "run_test"])
    args = ap.parse_args()

    if args.mode == "verify_val":
        val_sp = json.loads((RAW_ROOT / "splits/val_split.json").read_text())
        vroot = ROOT / "outputs/val_replay_check"
        vroot.mkdir(parents=True, exist_ok=True)
        report = {}
        expected = {"varied": 0.5536, "kitchen": 0.3143}
        for subset in ("varied", "kitchen"):
            seqs = val_sp[subset]
            scores = load_crop_scores(B0_VLM_ZS_DIR / f"zs_val_{subset}_crop.jsonl")
            pdir = vroot / f"preds_{subset}"
            aud = build_t1_preds_and_audit(seqs, scores, pdir, ref_t1_dir=VAL_T1_REF_DIR / subset)
            assert aud["max_cost_abs_diff_vs_ref_val_T1"] == 0.0, f"Val drift on {subset}: {aud}"
            rec = collect_per_scene_records(pdir, seqs)
            gt_o = sum(rec[s]["gt_objects"] for s in seqs)
            ap_no = compute_ap_from_pairs([(c, y) for s in seqs for _, c, y in rec[s]["obj_no_cls"]], gt_o)
            assert abs(ap_no - expected[subset]) <= 1e-4, f"Val AP mismatch {subset}: {ap_no} vs {expected[subset]}"
            report[subset] = {
                "build_audit": aud,
                "replayed_obj_sc_ap_no_cls": round(ap_no, 4),
                "expected_official_T1": expected[subset],
                "exact_bit_match_with_ref_T1": aud["max_cost_abs_diff_vs_ref_val_T1"] == 0.0,
            }
        (vroot / "val_replay_verification.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        return

    # mode == "run_test"
    t0 = time.time()
    test_sp = json.loads((RAW_ROOT / "splits/test_split.json").read_text())
    val_sp = json.loads((RAW_ROOT / "splits/val_split.json").read_text())
    assert len(test_sp["varied"]) == 150 and len(test_sp["kitchen"]) == 100

    eval_dir = ROOT / "outputs/eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment": "scenediff_t1_test_frozen",
        "protocol": "Single frozen zero-shot T1 (B0 cost * p_place [fallback B0] * round(L_v/T_v, 6)), thr=None, 6.980B dedup",
        "frozen_models": {
            "SceneDiff_B0": "Pi3 + SAM ViT-H + DINOv3 ViT-H/16+ (2.440B)",
            "Qwen3.5-4B_zeroshot": "/data3/pengrui/models/Qwen/Qwen3.5-4B (4.539B, enable_thinking=False, --full, NO LoRA)",
        },
        # A fresh test run has no historical validation cache for the parity check.
        "val_replay_verification": (
            json.loads(val_report.read_text()) if
            (val_report := ROOT / "outputs/val_replay_check/val_replay_verification.json").is_file()
            else None
        ),
        "splits": {},
    }

    for subset in ("varied", "kitchen"):
        seqs = test_sp[subset]
        b0_off = json.loads((B0_EVAL_DIR / f"eval_test_{subset}.json").read_text())
        scores = load_crop_scores(ROOT / f"outputs/qwen_scores/zs_test_{subset}_crop.jsonl")
        pred_dir = ROOT / f"outputs/preds/T1_test_{subset}"

        print(f"[T1 test/{subset}] Fusing & auditing {len(seqs)} scenes...", flush=True)
        build_aud = build_t1_preds_and_audit(seqs, scores, pred_dir, ref_t1_dir=None)
        print(f"[T1 test/{subset}] Build audit OK: {json.dumps(build_aud)}", flush=True)

        print(f"[T1 test/{subset}] Running unmodified official evaluate_multiview.py...", flush=True)
        ev_t0 = time.time()
        t1_off = run_official_eval_wrapper(pred_dir, "test", subset, eval_dir / f"test_{subset}")
        ev_sec = round(time.time() - ev_t0, 2)
        print(
            f"[T1 test/{subset}] Official DONE ({ev_sec}s): "
            f"px/im={t1_off['px_im_iou']*100:.2f}% obj/im={t1_off['obj_im_ap']*100:.2f}% "
            f"obj/sc(no_cls)={t1_off['obj_sc_ap_without_class']*100:.2f}% (B0 {b0_off['obj_sc_ap_without_class']*100:.2f}%, "
            f"delta={(t1_off['obj_sc_ap_without_class']-b0_off['obj_sc_ap_without_class'])*100:+.2f}pt) "
            f"obj/sc(with_cls)={t1_off['obj_sc_ap_with_class']*100:.2f}%",
            flush=True,
        )

        print(f"[T1 test/{subset}] Running 2,000-draw paired scene Bootstrap (T1 - B0, seed=2026)...", flush=True)
        bt_t0 = time.time()
        rec_t1 = collect_per_scene_records(pred_dir, seqs)
        rec_b0 = collect_per_scene_records(B0_PRED_DIR, seqs)
        boot = paired_bootstrap_a_minus_b(rec_t1, rec_b0, seqs, t1_off, b0_off, n_boot=2000, seed=2026)
        bt_sec = round(time.time() - bt_t0, 2)
        print(f"[T1 test/{subset}] Bootstrap DONE ({bt_sec}s): {json.dumps(boot['T1_minus_B0']['obj_sc_ap_without_class'])}", flush=True)

        summary["splits"][f"test_{subset}"] = {
            "build_and_invariance_audit": build_aud,
            "official_B0_cached": b0_off,
            "official_T1": t1_off,
            "absolute_lift_T1_minus_B0_pt": {
                "px_im_iou": round((t1_off["px_im_iou"] - b0_off["px_im_iou"]) * 100.0, 2),
                "obj_im_ap": round((t1_off["obj_im_ap"] - b0_off["obj_im_ap"]) * 100.0, 2),
                "obj_sc_ap_without_class": round((t1_off["obj_sc_ap_without_class"] - b0_off["obj_sc_ap_without_class"]) * 100.0, 2),
                "obj_sc_ap_with_class": round((t1_off["obj_sc_ap_with_class"] - b0_off["obj_sc_ap_with_class"]) * 100.0, 2),
            },
            "paired_bootstrap_2000_seed2026": boot,
            "timing_sec": {"official_eval": ev_sec, "paired_bootstrap": bt_sec},
        }

    summary["total_eval_stage_wall_sec"] = round(time.time() - t0, 2)
    out_json = eval_dir / "t1_test_frozen_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved complete test summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
