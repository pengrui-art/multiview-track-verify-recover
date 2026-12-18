#!/usr/bin/env python3
"""Tier B Experiment 1 (CPU-only, exact official SceneDiff evaluator parity):
1. Stage 1 theoretical & data-driven fusion rules on Val (50 SD-V, 55 SD-K) and Test (150 SD-V, 100 SD-K):
   - B0 (base only)
   - T1 (Eq. 9, Shafer-discounted belief product)
   - DS-Combine (Dempster's rule combining base mass with Shafer-discounted VLM mass)
   - Val-fitted L2-regularized log-odds / logistic meta-fusion (fit strictly on 105 val scenes, evaluated on 250 test scenes)
2. Support normalization & two-visit move-track penalty analysis on Test (250 scenes, Scene AP + Type AP + move ranks):
   - Per-visit normalized support r_{p,v} = L_{p,v} / T_v (Eq. 9)
   - Unnormalized raw frame count L_{p,v}
   - Total-video normalized (L_{p,1}+L_{p,2}) / (T_1+T_2)
   - Capped two-visit sum min(1, r_{p,1}+r_{p,2})
   - Max-visit support max_v r_{p,v}
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENCV_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(1)
import numpy as np
from scipy.optimize import minimize

ROOT = Path("/data2/ACL2026/paper/information_fusion")
OUT_DIR = ROOT / "revision_tierB"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from validation_replay import SD, BASE, DATA, ARGS, em, VIDEOS  # noqa: E402

FRAMES_DIR = SD / "cache/scenediff_frames"
PRED_B0 = SD / "outputs/scenediff_pred"
VAL_SPLIT = json.loads((DATA / "splits/val_split.json").read_text())
TEST_SPLIT = json.loads((DATA / "splits/test_split.json").read_text())


def compute_ap_from_flags(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    order = np.argsort(-scores, kind="mergesort")
    tp = is_tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(1.0 - tp)
    rec = cum_tp / max(n_gt, 1)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_pool(scene_tracks: dict[str, list[dict]], scene_n_gt: dict[str, int],
              scenes: list[str], score_key: str, type_aware: bool = False) -> float:
    """Exact SceneDiff pooled AP over a list of scenes (handles duplicate scenes in bootstrap)."""
    all_scores = []
    all_tp = []
    total_gt = 0
    for sc in scenes:
        total_gt += scene_n_gt[sc]
        trs = sorted(scene_tracks[sc], key=lambda r: -r[score_key])
        matched = set()
        for r in trs:
            all_scores.append(r[score_key])
            g = r["gt_typed"] if type_aware else r["gt"]
            ok = False
            if g is not None and g not in matched:
                matched.add(g)
                ok = True
            all_tp.append(1 if ok else 0)
    return 100.0 * compute_ap_from_flags(
        np.asarray(all_scores, dtype=np.float64),
        np.asarray(all_tp, dtype=np.int32),
        total_gt,
    )


def paired_bootstrap_ci(scene_tracks, scene_n_gt, scenes, key_a, key_b,
                        type_aware=False, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(scenes)
    base_a = eval_pool(scene_tracks, scene_n_gt, scenes, key_a, type_aware=type_aware)
    base_b = eval_pool(scene_tracks, scene_n_gt, scenes, key_b, type_aware=type_aware)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draw = [scenes[i] for i in idx]
        a = eval_pool(scene_tracks, scene_n_gt, draw, key_a, type_aware=type_aware)
        bb = eval_pool(scene_tracks, scene_n_gt, draw, key_b, type_aware=type_aware)
        deltas[b] = a - bb
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(
        ap_a=round(base_a, 4),
        ap_b=round(base_b, 4),
        delta=round(base_a - base_b, 4),
        ci95=[round(float(lo), 4), round(float(hi), 4)],
        ci_includes_zero=bool(lo <= 0.0 <= hi),
    )


def load_vlm_local_scores(is_test: bool, split: str) -> dict[str, float]:
    if is_test:
        p = BASE / f"scenediff_t1_test_frozen/outputs/qwen_scores/zs_test_{split}_crop.jsonl"
    else:
        p = BASE / f"scenediff_b0_vlm_4b/outputs/scores/zeroshot/zs_val_{split}_crop.jsonl"
    out = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        pv = r["p"]
        out[r["id"]] = float(pv[1] if isinstance(pv, list) else pv["changed"])
    return out


def _process_one_scene_exp1(args):
    sc, local_q_sub = args
    cv2.setNumThreads(1)
    base, gt = em.load_scene_data(PRED_B0 / sc, DATA / "data" / sc)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(base["H"], base["W"])
        hw = tuple(max(1, round(base[k] * scale)) for k in ("H", "W"))
    obj, labels, counts = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(obj, labels)
    n_gt = len(truth)
    T = {
        1: len(list((FRAMES_DIR / sc / "video1_frames").glob("*.jpg"))),
        2: len(list((FRAMES_DIR / sc / "video2_frames").glob("*.jpg"))),
    }
    rows = []
    for oid, track in base.items():
        if oid in ("H", "W"):
            continue
        oid_int = int(oid)
        match, iou = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw)
        gt_id = None if match is None else str(match)
        gt_type = None if match is None else int(truth[match]["label"])
        n1 = len(track.get("video_1", {}))
        n2 = len(track.get("video_2", {}))
        pred_type = 1 if ("video_1" in track and "video_2" in track) else 0
        match_ty, _ = em.match_object_to_gt_overall_iou(track, truth, ARGS, *hw, required_label=pred_type)
        gt_typed_id = None if match_ty is None else str(match_ty)
        r1 = n1 / max(T[1], 1)
        r2 = n2 / max(T[2], 1)

        obs = []
        for v_idx, vk in ((1, "video_1"), (2, "video_2")):
            vd = track.get(vk, {})
            Lv = len(vd)
            rv = Lv / max(T[v_idx], 1)
            for fk, fd in vd.items():
                f_int = int(fk)
                c = float(fd["cost"])
                qid = f"{sc}|o{oid_int}|{v_idx}:{f_int}"
                paired = qid in local_q_sub
                q = local_q_sub[qid] if paired else 1.0
                obs.append(dict(v=v_idx, f=f_int, c=c, q=q, paired=paired, Lv=Lv, Tv=T[v_idx], rv=rv))

        if not obs:
            continue

        b0_score = float(np.mean([o["c"] for o in obs]))
        t1_score = float(np.mean([o["rv"] * max(o["c"], 1e-6) * o["q"] for o in obs]))

        ds_clip_vals = []
        ds_norm_vals = []
        for o in obs:
            bc1 = min(1.0 - 1e-6, max(1e-6, o["c"]))
            bc2 = max(1e-6, o["c"]) / (max(1e-6, o["c"]) + 0.5)
            if o["paired"]:
                m2_c = o["rv"] * o["q"]
                m2_s = o["rv"] * (1.0 - o["q"])
                m2_t = 1.0 - o["rv"]
            else:
                m2_c, m2_s, m2_t = 0.0, 0.0, 1.0
            for bc, dst in ((bc1, ds_clip_vals), (bc2, ds_norm_vals)):
                K = bc * m2_s + (1.0 - bc) * m2_c
                denom = max(1.0 - K, 1e-9)
                bel_c = (bc * (m2_c + m2_t)) / denom
                dst.append(bel_c)

        raw_L_score = float(np.mean([o["Lv"] * max(o["c"], 1e-6) * o["q"] for o in obs]))
        r_tot = (n1 + n2) / max(T[1] + T[2], 1)
        tot_norm_score = float(np.mean([r_tot * max(o["c"], 1e-6) * o["q"] for o in obs]))
        r_sum_cap = min(1.0, r1 + r2)
        sum_cap_score = float(np.mean([r_sum_cap * max(o["c"], 1e-6) * o["q"] for o in obs]))
        r_max = max(r1, r2)
        max_visit_score = float(np.mean([r_max * max(o["c"], 1e-6) * o["q"] for o in obs]))

        mean_c = max(b0_score, 1e-6)
        mean_r = max(float(np.mean([o["rv"] for o in obs])), 1e-6)
        paired_qs = [o["q"] for o in obs if o["paired"]]
        has_paired = 1.0 if paired_qs else 0.0
        mean_q = float(np.mean(paired_qs)) if paired_qs else 0.5
        q_clip = min(1.0 - 1e-5, max(1e-5, mean_q))
        logit_q = math.log(q_clip / (1.0 - q_clip))

        rows.append(dict(
            scene=sc, oid=oid_int, gt=gt_id, gt_typed=gt_typed_id, gt_type=gt_type,
            pred_type=pred_type, iou=float(iou), n1=n1, n2=n2, T1=T[1], T2=T[2],
            r1=r1, r2=r2, is_two_visit=(n1 > 0 and n2 > 0),
            b0=b0_score, t1=t1_score, ds_clip=float(np.mean(ds_clip_vals)), ds_norm=float(np.mean(ds_norm_vals)),
            raw_L=raw_L_score, tot_norm=tot_norm_score, sum_cap=sum_cap_score, max_visit=max_visit_score,
            feats=[math.log(mean_c), math.log(mean_r), logit_q, has_paired],
        ))
    return sc, n_gt, rows


def build_split_records(is_test: bool, split: str):
    scenes = (
        json.loads((BASE / f"scenediff_r5d_test_frozen_4b/outputs/stageA/test_{split}_scenes.json").read_text())
        if is_test else VAL_SPLIT[split]
    )
    local_q = load_vlm_local_scores(is_test, split)
    by_sc_q = defaultdict(dict)
    for k, v in local_q.items():
        by_sc_q[k.split("|", 1)[0]][k] = v
    scene_tracks: dict[str, list[dict]] = {}
    scene_n_gt: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        for sc, n_gt, rows in ex.map(_process_one_scene_exp1, [(sc, by_sc_q[sc]) for sc in scenes]):
            scene_n_gt[sc] = n_gt
            scene_tracks[sc] = rows
    return scenes, scene_tracks, scene_n_gt


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, reg_lambda: float = 1.0) -> tuple[np.ndarray, float]:
    """Standard L2-regularized logistic regression (exact BFGS, zero external deps)."""
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    d = Xs.shape[1]

    def loss_and_grad(theta):
        w, b = theta[:d], theta[d]
        z = Xs @ w + b
        # stable log(1 + exp(z))
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (reg_lambda / len(y)) * np.sum(w * w)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        diff = (p - y) / len(y)
        gw = Xs.T @ diff + (reg_lambda / len(y)) * w
        gb = float(np.sum(diff))
        return float(loss), np.concatenate([gw, [gb]])

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS")
    assert res.success, res.message
    w_s, b_s = res.x[:d], float(res.x[d])
    w = w_s / sd
    b = b_s - float(np.dot(w_s, mu / sd))
    return w, b


def apply_logistic(scene_tracks: dict[str, list[dict]], w: np.ndarray, b: float, key: str):
    for rows in scene_tracks.values():
        for r in rows:
            z = float(np.dot(w, r["feats"]) + b)
            r[key] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def main():
    print("Loading validation & test splits with official SceneDiff matcher...", flush=True)
    val_v_sc, val_v_tr, val_v_ng = build_split_records(False, "varied")
    val_k_sc, val_k_tr, val_k_ng = build_split_records(False, "kitchen")
    tst_v_sc, tst_v_tr, tst_v_ng = build_split_records(True, "varied")
    tst_k_sc, tst_k_tr, tst_k_ng = build_split_records(True, "kitchen")

    # 1. Exact parity check against paper Tables 2 & 4
    checks = [
        ("val_varied B0", eval_pool(val_v_tr, val_v_ng, val_v_sc, "b0"), 44.63),
        ("val_varied T1", eval_pool(val_v_tr, val_v_ng, val_v_sc, "t1"), 55.36),
        ("val_kitchen B0", eval_pool(val_k_tr, val_k_ng, val_k_sc, "b0"), 15.11),
        ("val_kitchen T1", eval_pool(val_k_tr, val_k_ng, val_k_sc, "t1"), 31.43),
        ("test_varied B0", eval_pool(tst_v_tr, tst_v_ng, tst_v_sc, "b0"), 24.01),
        ("test_varied T1", eval_pool(tst_v_tr, tst_v_ng, tst_v_sc, "t1"), 37.77),
        ("test_varied T1 Type", eval_pool(tst_v_tr, tst_v_ng, tst_v_sc, "t1", True), 30.63),
        ("test_kitchen B0", eval_pool(tst_k_tr, tst_k_ng, tst_k_sc, "b0"), 12.07),
        ("test_kitchen T1", eval_pool(tst_k_tr, tst_k_ng, tst_k_sc, "t1"), 26.21),
        ("test_kitchen T1 Type", eval_pool(tst_k_tr, tst_k_ng, tst_k_sc, "t1", True), 20.61),
    ]
    print("=== Parity Check ===")
    for name, got, exp in checks:
        print(f"  {name:24s}: got={got:6.2f}%  expected={exp:6.2f}%  diff={got-exp:+.4f}")
        assert abs(got - exp) < 0.02, f"Parity mismatch on {name}: {got} vs {exp}"

    # 2. Fit L2-regularized logistic meta-fusion STRICTLY on validation (105 scenes, 939 tracks)
    X_val, y_val = [], []
    for tr_dict in (val_v_tr, val_k_tr):
        for rows in tr_dict.values():
            for r in rows:
                X_val.append(r["feats"])
                y_val.append(1.0 if r["gt"] is not None else 0.0)
    X_val = np.asarray(X_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.float64)
    w_log, b_log = fit_logistic_l2(X_val, y_val, reg_lambda=1.0)
    print(f"\nVal-fitted Logistic Meta-Fusion (n={len(y_val)}, pos={int(y_val.sum())}):")
    print(f"  weights [log_c, log_r, logit_q, has_paired] = {[round(float(x), 4) for x in w_log]}, bias = {b_log:.4f}")

    # Also fit without intercept / pure 3-feature [log_c, log_r, logit_q]
    for tr_dict in (val_v_tr, val_k_tr, tst_v_tr, tst_k_tr):
        apply_logistic(tr_dict, w_log, b_log, "log_meta")

    # Also compute Dempster's rule WITH support discounting applied to unpaired too (or standard DS)
    # Already computed ds_clip and ds_norm above!

    # 3. Evaluate all methods on val and test with paired bootstrap vs T1
    methods = [
        ("b0", "Local SceneDiff (B0)"),
        ("t1", "T1: Shafer-discounted belief product (Eq. 9)"),
        ("ds_norm", "Dempster combination (normalized base + discounted VLM)"),
        ("ds_clip", "Dempster combination (clipped base + discounted VLM)"),
        ("log_meta", "Val-fitted L2 logistic meta-fusion"),
        ("raw_L", "Unnormalized frame count L_{p,v}"),
        ("tot_norm", "Total-video normalized (L1+L2)/(T1+T2)"),
        ("sum_cap", "Capped two-visit sum min(1, r1+r2)"),
        ("max_visit", "Max-visit support max(r1, r2)"),
    ]

    report = {
        "logistic_meta_weights": {
            "features": ["log_c", "log_r", "logit_q", "has_paired"],
            "weights": [round(float(x), 6) for x in w_log],
            "bias": round(float(b_log), 6),
            "n_val_tracks": int(len(y_val)),
            "n_val_pos": int(y_val.sum()),
        },
        "splits": {},
        "move_track_diagnostics": {},
    }

    for sp_name, scs, trs, ng in [
        ("val_varied", val_v_sc, val_v_tr, val_v_ng),
        ("val_kitchen", val_k_sc, val_k_tr, val_k_ng),
        ("test_varied", tst_v_sc, tst_v_tr, tst_v_ng),
        ("test_kitchen", tst_k_sc, tst_k_tr, tst_k_ng),
    ]:
        print(f"\n=== {sp_name} ({len(scs)} scenes, {sum(ng.values())} GT) ===")
        sp_out = {}
        for key, label in methods:
            sc_ci = paired_bootstrap_ci(trs, ng, scs, key, "t1", type_aware=False)
            ty_ci = paired_bootstrap_ci(trs, ng, scs, key, "t1", type_aware=True)
            sp_out[key] = dict(label=label, scene_ap=sc_ci, type_ap=ty_ci)
            print(
                f"  {key:10s} | Scene AP={sc_ci['ap_a']:6.2f}% (vs T1 {sc_ci['delta']:+6.2f} {sc_ci['ci95']}) "
                f"| Type AP={ty_ci['ap_a']:6.2f}% (vs T1 {ty_ci['delta']:+6.2f} {ty_ci['ci95']})"
            )
        report["splits"][sp_name] = sp_out

        # Move-track diagnostics: inspect two-visit tracks matching GT moves
        if sp_name.startswith("test_"):
            two_visit_gt_moves = []
            one_visit_gt_nonmoves = []
            for sc in scs:
                rows = trs[sc]
                ranks_t1 = {r["oid"]: rk for rk, r in enumerate(sorted(rows, key=lambda x: -x["t1"]), 1)}
                ranks_sc = {r["oid"]: rk for rk, r in enumerate(sorted(rows, key=lambda x: -x["sum_cap"]), 1)}
                ranks_mv = {r["oid"]: rk for rk, r in enumerate(sorted(rows, key=lambda x: -x["max_visit"]), 1)}
                for r in rows:
                    if r["gt"] is not None and r["is_two_visit"]:
                        two_visit_gt_moves.append(dict(
                            scene=sc, oid=r["oid"], gt_type=r["gt_type"],
                            r1=r["r1"], r2=r["r2"],
                            r_mean=(r["n1"]*r["r1"] + r["n2"]*r["r2"])/(r["n1"]+r["n2"]),
                            rank_t1=ranks_t1[r["oid"]],
                            rank_sum_cap=ranks_sc[r["oid"]],
                            rank_max_visit=ranks_mv[r["oid"]],
                        ))
                    elif r["gt"] is not None and not r["is_two_visit"]:
                        one_visit_gt_nonmoves.append(r["r1"] if r["n1"] > 0 else r["r2"])
            n_tv = len(two_visit_gt_moves)
            mean_r_tv = float(np.mean([x["r_mean"] for x in two_visit_gt_moves])) if n_tv else 0.0
            mean_r_ov = float(np.mean(one_visit_gt_nonmoves)) if one_visit_gt_nonmoves else 0.0
            med_rk_t1 = float(np.median([x["rank_t1"] for x in two_visit_gt_moves])) if n_tv else 0.0
            med_rk_sc = float(np.median([x["rank_sum_cap"] for x in two_visit_gt_moves])) if n_tv else 0.0
            report["move_track_diagnostics"][sp_name] = dict(
                n_two_visit_matched_tracks=n_tv,
                mean_effective_support_two_visit=round(mean_r_tv, 4),
                mean_effective_support_one_visit=round(mean_r_ov, 4),
                median_scene_rank_t1=med_rk_t1,
                median_scene_rank_sum_cap=med_rk_sc,
            )
            print(f"  [Move diag] two-visit matched={n_tv}, mean eff support: two-visit={mean_r_tv:.3f} vs one-visit={mean_r_ov:.3f}, "
                  f"median rank: T1={med_rk_t1:.1f} vs sum_cap={med_rk_sc:.1f}")

    out_path = OUT_DIR / "exp1_stage1_fusion_and_support.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
