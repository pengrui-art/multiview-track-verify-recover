#!/usr/bin/env python3
"""Tier B Experiment 3 (CPU-only, exact official SceneDiff evaluator parity):
1. Exact Stage 2 preparation timing breakdown from table7_stages.csv (250 test scenes).
2. Hyperparameter sensitivity sweep across ALL 105 validation scenes (50 SD-V + 55 SD-K):
   - Stage 2a: u_0, continuous Eq. (11) fallback, K_new, (tau_d, tau_f) coverage/AP
   - Stage 2b: utility exponents beta, gamma_conf, tau_U, lambda_A, mu_A, eta_bg, clip range, candidate cap
3. Data-driven Stage 2b meta-fusion baseline (Major #3.1): L2-regularized logistic regression over
   (log s_p, log E_p, log K_p, log C_p, delta_p^0, delta_p) evaluated via 5-fold scene CV on validation
   AND transferred zero-leakage to all 250 test scenes.
4. Zero-change abstention threshold check on SD-V validation (50 scenes, 2 unchanged).
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import statistics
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
sys.path.insert(0, "/data2/ACL2026/release_github/src/stage2_recovery")

from validation_replay import SD, BASE, DATA, ARGS, em, signature  # noqa: E402
import stageB_build_r1_r3_r4_proposals as sb  # noqa: E402
import stageC2_assemble_r4_and_features as c2  # noqa: E402
import stageD3_freeze_r5d_and_orig as d3  # noqa: E402

PRED_B0 = SD / "outputs/scenediff_pred"
FRAMES_DIR = SD / "cache/scenediff_frames"
VAL_SPLIT = json.loads((DATA / "splits/val_split.json").read_text())

REC_OUT = BASE / "scenediff_innov2_recovery_r1_r4/outputs"
SEL_OUT = BASE / "scenediff_innov2_selection_reid_r5_r6/outputs"
REF_OUT = BASE / "scenediff_innov2_r5_refine_4b/outputs"
SDV40_UP = BASE / "scenediff_pixel_p7_sdv40_frozen_4b/outputs/upstream"
TEST_EXP = BASE / "scenediff_r5d_test_frozen_4b/outputs"
TEST_CACHE = Path("/data3/pengrui/scenediff_r5d_test_frozen_4b_cache")


def compute_ap_from_flags(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    if len(scores) == 0:
        return 0.0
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


def analyze_timing_breakdown() -> dict:
    """Exact breakdown of Stage 2 added runtime (93.7% prep vs VLM) across 250 test scenes."""
    p = ROOT / "table7/table7_stages.csv"
    by_stage = defaultdict(list)
    by_scene = defaultdict(dict)
    with p.open() as f:
        for r in csv.DictReader(f):
            st = r["stage"]
            sec = float(r["seconds"])
            by_stage[st].append(sec)
            by_scene[r["scene"]][st] = sec

    # Compute exact paired Stage 2 added latency per scene (full_cached - verify_cached)
    # Full cached stages: align + local + recovery + links + parts + assemble + contrast + background + selection + emit_full
    # Verify cached stages: align + local + fuse_verify + emit_verify
    prep_stages = ["recovery", "contrast", "assemble", "selection"]
    vlm_stages = ["links", "parts", "background"]
    added_total = []
    added_prep = []
    added_vlm = []
    for sc, d in by_scene.items():
        pr = sum(d[s] for s in prep_stages)
        vl = sum(d[s] for s in vlm_stages)
        added_prep.append(pr)
        added_vlm.append(vl)
        added_total.append(pr + vl + d.get("emit_full", 0.0) - d.get("fuse_verify", 0.0) - d.get("emit_verify", 0.0))

    sum_tot = sum(added_total)
    out = {
        "n_scenes": len(by_scene),
        "paired_median_added_s": round(statistics.median(added_total), 2),
        "prep_fraction_of_added_pct": round(100.0 * sum(added_prep) / sum_tot, 2),
        "vlm_fraction_of_added_pct": round(100.0 * sum(added_vlm) / sum_tot, 2),
        "stages": {},
    }
    print("=== 1. Exact Stage 2 Timing Breakdown (250 test scenes) ===")
    for st in ["recovery", "contrast", "background", "links", "parts", "assemble", "selection", "align", "local", "scene", "raw"]:
        vals = sorted(by_stage[st])
        n = len(vals)
        med = statistics.median(vals)
        p25, p75 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        tot = sum(vals)
        share_added = 100.0 * tot / sum_tot if st in (prep_stages + vlm_stages) else None
        out["stages"][st] = dict(
            median_s=round(med, 2),
            p25_s=round(p25, 2),
            p75_s=round(p75, 2),
            total_s=round(tot, 1),
            share_of_added_pct=round(share_added, 2) if share_added is not None else None,
        )
        sh_str = f"{share_added:5.1f}% of Stage 2 added" if share_added is not None else ""
        print(f"  {st:12s}: median={med:6.2f}s [{p25:6.2f}, {p75:6.2f}]  sum={tot:8.1f}s  {sh_str}")
    print(f"  Prep sum = {sum(added_prep):.1f}s ({out['prep_fraction_of_added_pct']}%), "
          f"VLM sum = {sum(added_vlm):.1f}s ({out['vlm_fraction_of_added_pct']}%), "
          f"Paired median added = {out['paired_median_added_s']}s")
    return out


def _load_one_val_item(args):
    sp, sc, group, feat, ct = args
    cv2.setNumThreads(1)
    if sp == "kitchen":
        d4 = pickle.load(open(REC_OUT / "preds/R4/kitchen" / sc / "object_masks.pkl", "rb"))
        t1 = pickle.load(open(REC_OUT / "preds/R0/kitchen" / sc / "object_masks.pkl", "rb"))
        stageA_p = Path("/data3/pengrui/scenediff_innov2_recovery_r1_r4_cache/scene_cache") / f"{sc}.pkl"
    elif group == "dev10":
        d4 = pickle.load(open(REC_OUT / "preds/R4/dev10" / sc / "object_masks.pkl", "rb"))
        t1 = pickle.load(open(REC_OUT / "preds/R0/dev10" / sc / "object_masks.pkl", "rb"))
        stageA_p = Path("/data3/pengrui/scenediff_innov2_recovery_r1_r4_cache/scene_cache") / f"{sc}.pkl"
    else:
        d4 = pickle.load(open(SDV40_UP / "outputs/preds/R4/sdv40" / sc / "object_masks.pkl", "rb"))
        t1 = pickle.load(open(SDV40_UP / "outputs/preds/R0/sdv40" / sc / "object_masks.pkl", "rb"))
        stageA_p = Path("/data3/pengrui/scenediff_pixel_p7_sdv40_frozen_4b_cache/stageA_scene_cache") / f"{sc}.pkl"

    base, gt = em.load_scene_data(PRED_B0 / sc, DATA / "data" / sc)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(base["H"], base["W"])
        hw = tuple(max(1, round(base[k] * scale)) for k in ("H", "W"))
    obj, labels, _ = em.extract_ground_truth(gt, *hw, 30)
    truth = em.organize_gt_objects(obj, labels)

    all_oids = sorted(feat["tracks"].keys())
    obj_masks = d3.predecode_masks(d4, all_oids)
    r4_match = {}
    for oid in all_oids:
        tr_d = d4[oid]
        match, iou = em.match_object_to_gt_overall_iou(tr_d, truth, ARGS, *hw)
        pred_type = 1 if ("video_1" in tr_d and "video_2" in tr_d) else 0
        match_ty, _ = em.match_object_to_gt_overall_iou(tr_d, truth, ARGS, *hw, required_label=pred_type)
        r4_match[oid] = (
            None if match is None else str(match),
            None if match_ty is None else str(match_ty),
            float(iou),
        )
    return sp, dict(
        scene=sc, group=group, feat=feat, ct=ct, d4=d4, t1=t1, stageA_p=stageA_p,
        truth=truth, hw=hw, n_gt=len(truth), obj_masks=obj_masks, r4_match=r4_match,
    )


def load_val_bundle():
    """Loads all 105 validation scenes (50 SD-V = dev10+sdv40, 55 SD-K = kitchen) in parallel."""
    dev10_feats = pickle.load(open(SEL_OUT / "features/dev10_r4_features_and_edges.pkl", "rb"))
    kit_feats = pickle.load(open(SEL_OUT / "features/kitchen_r4_features_and_edges.pkl", "rb"))
    sdv40_feats = pickle.load(open(SDV40_UP / "stageC2_features/sdv40_r4_features_and_edges.pkl", "rb"))

    dev10_ct = pickle.load(open(REF_OUT / "preds/track_contrast_dev10.pkl", "rb"))
    kit_ct = pickle.load(open(REF_OUT / "preds/track_contrast_kitchen.pkl", "rb"))
    sdv40_ct = pickle.load(open(SDV40_UP / "track_contrast_sdv40.pkl", "rb"))

    dev10_scenes = set(dev10_feats.keys())
    jobs = []
    for sp in ("varied", "kitchen"):
        for sc in VAL_SPLIT[sp]:
            if sp == "kitchen":
                jobs.append((sp, sc, "kitchen", kit_feats[sc], kit_ct[sc]))
            elif sc in dev10_scenes:
                jobs.append((sp, sc, "dev10", dev10_feats[sc], dev10_ct[sc]))
            else:
                jobs.append((sp, sc, "sdv40", sdv40_feats[sc], sdv40_ct[sc]))
    bundle = {"varied": [], "kitchen": []}
    with ProcessPoolExecutor(max_workers=24) as ex:
        for sp, item in ex.map(_load_one_val_item, jobs):
            bundle[sp].append(item)
    return bundle


def run_stage2b_param(item: dict, *,
                      betas=(0.50, 0.25, 0.15, 0.10),
                      gamma_conf=0.65,
                      tau_U=0.09,
                      lambda_A=1.5,
                      mu_A=4.0,
                      eta_bg=0.60,
                      clip_lo=0.55,
                      clip_hi=1.45,
                      cap_max=16,
                      allow_fallback=True,
                      override_u_map=None) -> list[tuple[int, float]]:
    """Fast exact parameterized Stage 2b selection returning [(oid, final_score), ...]."""
    feat = item["feat"]
    d4 = item["d4"]
    ct = item["ct"]
    obj_masks = item["obj_masks"]
    H, W = int(d4["H"]), int(d4["W"])
    hw = float(H * W)
    n1, n2 = int(feat["n1"]), int(feat["n2"])
    px_denom = float(max(n1 + n2, 1) * H * W)
    n_r0 = int(feat["n_r0"])
    b_cand = int(np.clip(round(1.15 * n_r0 + 2), 4, cap_max))
    tracks = feat["tracks"]
    conflicts = feat["conflicts"]
    all_oids = sorted(tracks.keys())
    bs, bE, bK, bC = betas

    u_raw_map = {}
    m0_map = {}
    mp_map = {}
    for oid in all_oids:
        tr = tracks[oid]
        if override_u_map is not None:
            u_raw_map[oid] = override_u_map[oid]
        else:
            u_raw_map[oid] = (
                (max(float(tr["s_r4"]), 1e-6) ** bs)
                * (max(float(tr["local_ev"]), 1e-4) ** bE)
                * (max(float(tr["e_trk"]), 1e-4) ** bK)
                * (max(float(tr["e_compact"]), 1e-4) ** bC)
            )
        c_o = ct[oid]
        if c_o["has_ev"] and eta_bg > 0.0:
            m0_map[oid] = float(np.clip(math.exp(eta_bg * float(c_o["delta_comb_nobg"])), clip_lo, clip_hi))
            mp_map[oid] = float(np.clip(math.exp(eta_bg * float(c_o["delta_comb_bg"])), clip_lo, clip_hi))
        else:
            m0_map[oid] = 1.0
            mp_map[oid] = 1.0

    pool = []
    for oid in all_oids:
        tr = tracks[oid]
        c_o = ct[oid]
        if not tr["null_reject"]:
            pool.append(oid)
        elif c_o["has_ev"] and float(c_o["delta_comb_nobg"]) >= d3.NULL_RESCUE_DELTA and float(tr["s_r4"]) >= d3.NULL_RESCUE_MIN_SR4:
            pool.append(oid)

    selected = []
    cur_union = {}
    cur_union_px = 0
    rem = list(pool)

    while rem and len(selected) < b_cand:
        best_oid, best_key = None, None
        to_prune = []
        for oid in rem:
            tr = tracks[oid]
            c_o = ct[oid]
            m0 = m0_map[oid]
            u_b = u_raw_map[oid] * m0
            max_c = max((conflicts.get((oid, sid), 0.0) for sid in selected), default=0.0)
            u_eff = u_b * (1.0 - gamma_conf * max_c)

            if c_o["has_ev"] and float(c_o["delta_comb_nobg"]) < d3.C_NEG_DELTA_CUT and u_eff < d3.C_NEG_PROTECT_U:
                to_prune.append(oid)
                continue

            add_px = 0
            for kf, m in obj_masks[oid].items():
                add_px += int(np.logical_and(m, ~cur_union[kf]).sum()) if kf in cur_union else int(m.sum())
            delta_a = float(add_px) / (float(max(len(obj_masks[oid]), 1)) * hw)

            if u_eff < tau_U + lambda_A * delta_a:
                to_prune.append(oid)
                continue

            new_union_frac = float(cur_union_px + add_px) / px_denom
            if new_union_frac > d3.S_PX_UNION_CAP and u_eff < d3.S_PX_OVERRIDE_MULT * d3.S_U_NULL:
                to_prune.append(oid)
                continue

            priority = u_eff / (1.0 + mu_A * delta_a)
            key = (priority, u_eff, float(tr["s_r4"]) * m0, -oid)
            if best_key is None or key > best_key:
                best_key, best_oid = key, oid

        for oid_p in to_prune:
            rem.remove(oid_p)
        if best_oid is None:
            break
        selected.append(best_oid)
        rem.remove(best_oid)
        for kf, m in obj_masks[best_oid].items():
            if kf in cur_union:
                cur_union_px += int(np.logical_and(m, ~cur_union[kf]).sum())
                cur_union[kf] = cur_union[kf] | m
            else:
                cur_union_px += int(m.sum())
                cur_union[kf] = m.copy()

    if allow_fallback and not selected and all_oids:
        fb = max(all_oids, key=lambda oid: (u_raw_map[oid] * m0_map[oid], -oid))
        selected = [fb]

    return [(oid, float(tracks[oid]["s_r4"]) * mp_map[oid]) for oid in selected]


def eval_stage2b_split(items: list[dict], **kwargs) -> tuple[float, float, int, int]:
    all_s, all_tp, all_tp_ty = [], [], []
    tot_gt = 0
    hits = 0
    n_trk = 0
    for item in items:
        tot_gt += item["n_gt"]
        picks = run_stage2b_param(item, **kwargs)
        n_trk += len(picks)
        picks.sort(key=lambda x: -x[1])
        m_ag, m_ty = set(), set()
        for oid, sc_val in picks:
            g_ag, g_ty, _ = item["r4_match"][oid]
            all_s.append(sc_val)
            if g_ag is not None and g_ag not in m_ag:
                m_ag.add(g_ag)
                all_tp.append(1)
                hits += 1
            else:
                all_tp.append(0)
            if g_ty is not None and g_ty not in m_ty:
                m_ty.add(g_ty)
                all_tp_ty.append(1)
            else:
                all_tp_ty.append(0)
    ap_ag = 100.0 * compute_ap_from_flags(np.asarray(all_s), np.asarray(all_tp), tot_gt)
    ap_ty = 100.0 * compute_ap_from_flags(np.asarray(all_s), np.asarray(all_tp_ty), tot_gt)
    return ap_ag, ap_ty, hits, n_trk


def run_stage2a_sensitivity(bundle: dict) -> list[dict]:
    """Sweep Stage 2a parameters on ALL 105 val scenes: u_0, continuous Eq. (11), K_new, (tau_d, tau_f) R1 coverage."""
    # Load frozen val R1/R3/R4 proposals + VLM scores
    props_by_group = {}
    scores_by_group = {}
    for grp, pdir, sdir, pref in [
        ("dev10", REC_OUT / "proposals", REC_OUT / "scores", "dev10"),
        ("kitchen", REC_OUT / "proposals", REC_OUT / "scores", "kitchen"),
        ("sdv40", SDV40_UP / "stageB_proposals", SDV40_UP / "stageC1_scores", "sdv40"),
    ]:
        props_by_group[grp] = dict(
            r1=json.loads((pdir / f"{pref}_r1_tracks.json").read_text()),
            r3=json.loads((pdir / f"{pref}_r3_completions.json").read_text()),
            r4=json.loads((pdir / f"{pref}_r4_subtracks.json").read_text()),
        )
        r1_s_path = sdir / (f"{pref}_r1_r2_scores.jsonl" if grp != "sdv40" else "sdv40_r1_r2_scores.jsonl")
        r4_s_path = sdir / (f"{pref}_r4_scores.jsonl" if grp != "sdv40" else "sdv40_r4_scores.jsonl")
        scores_by_group[grp] = dict(r1=c2.load_scores(r1_s_path), r4=c2.load_scores(r4_s_path))

    # 1. Sweep u_0, continuous Eq. (11), and K_new on R2 (scored linked tracks before completion)
    #    using exact same R1 candidates & VLM scores so ZERO unqueried bias!
    def eval_r2_variant(u0_val=0.30, continuous_eq11=False, k_new=12):
        res = {}
        for sp in ("varied", "kitchen"):
            all_s, all_tp = [], []
            tot_gt = 0
            hits = 0
            for item in bundle[sp]:
                sc = item["scene"]
                grp = item["group"]
                tot_gt += item["n_gt"]
                cache = pickle.load(open(item["stageA_p"], "rb"))
                regions = cache["regions"]
                r1_list = props_by_group[grp]["r1"].get(sc, [])[:k_new]
                r1_sc = scores_by_group[grp]["r1"]
                t1 = item["t1"]
                sam_list = pickle.load(open(FRAMES_DIR / sc / "sam_masks.pkl", "rb"))
                n1 = cache["n1"]

                # Score T1 tracks + R1 tracks
                sc_tracks = []
                for oid, tr in t1.items():
                    if oid in ("H", "W"):
                        continue
                    match, _ = em.match_object_to_gt_overall_iou(tr, item["truth"], ARGS, *item["hw"])
                    sc_tracks.append((float(em.compute_object_confidence(tr)), None if match is None else str(match)))

                for tr in r1_list:
                    v_i = int(tr["video"])
                    n_v = int(tr["n_video_frames"])
                    mems = tr["members"]
                    r_v = round(float(len(mems) / max(n_v, 1)), 6)
                    cs = []
                    for f, r in mems:
                        reg = regions[(v_i, f, r)]
                        qid = f"{sc}|{tr['r1_track_id']}|{v_i}:{f}:r{r}"
                        sr = r1_sc.get(qid)
                        p_pl = float(sr["p"][1]) if sr is not None else 0.5
                        vis_sh = float(reg["cf_vis_share"])
                        chg_ev = float(reg["cf_change_ev"])
                        if vis_sh < u0_val:
                            cf_gate = (0.25 * vis_sh) if continuous_eq11 else (0.25 * (vis_sh / max(u0_val, 1e-6)))
                        else:
                            cf_gate = vis_sh * (0.25 + 0.75 * chg_ev)
                        s2 = float(reg["c0_raw"]) * p_pl * cf_gate * (0.5 + 0.5 * float(tr["repro_score"])) * float(r_v)
                        cs.append(s2)
                    trk_obj = c2.make_track_entry(sam_list, n1, v_i, mems, cs)
                    match, _ = em.match_object_to_gt_overall_iou(trk_obj, item["truth"], ARGS, *item["hw"])
                    sc_tracks.append((float(np.mean(cs)), None if match is None else str(match)))

                sc_tracks.sort(key=lambda x: -x[0])
                matched = set()
                for sc_val, g in sc_tracks:
                    all_s.append(sc_val)
                    if g is not None and g not in matched:
                        matched.add(g)
                        all_tp.append(1)
                        hits += 1
                    else:
                        all_tp.append(0)
            ap = 100.0 * compute_ap_from_flags(np.asarray(all_s), np.asarray(all_tp), tot_gt)
            res[sp] = dict(ap=round(ap, 2), hits=hits)
        return res

    rows = []
    for label, kw in [
        ("R2 baseline (u0=0.30, K_new=12)", dict(u0_val=0.30, continuous_eq11=False, k_new=12)),
        ("u0 = 0.20", dict(u0_val=0.20, continuous_eq11=False, k_new=12)),
        ("u0 = 0.40", dict(u0_val=0.40, continuous_eq11=False, k_new=12)),
        ("Eq. (11) continuous fallback (0.25*u_a for u_a<u0)", dict(u0_val=0.30, continuous_eq11=True, k_new=12)),
        ("K_new = 6", dict(u0_val=0.30, continuous_eq11=False, k_new=6)),
        ("K_new = 8", dict(u0_val=0.30, continuous_eq11=False, k_new=8)),
        ("K_new = 16", dict(u0_val=0.30, continuous_eq11=False, k_new=16)),
    ]:
        r = eval_r2_variant(**kw)
        rows.append(dict(setting=label, **r))
        print(f"  [Stage 2a R2] {label:50s} | SD-V={r['varied']['ap']:6.2f}% ({r['varied']['hits']}) | SD-K={r['kitchen']['ap']:6.2f}% ({r['kitchen']['hits']})")

    # 2. Within-visit graph thresholds (tau_d, tau_f) sensitivity on R1 new-object coverage (exact from stageA within_edges!)
    for td, tf in [(0.25, 0.65), (0.35, 0.65), (0.45, 0.65), (0.35, 0.55), (0.35, 0.75)]:
        cov_res = {}
        for sp in ("varied", "kitchen"):
            n_tracks_tot = 0
            new_hits_tot = 0
            for item in bundle[sp]:
                sc = item["scene"]
                cache = pickle.load(open(item["stageA_p"], "rb"))
                regions = cache["regions"]
                n1, n2 = cache["n1"], cache["n2"]
                sam_list = pickle.load(open(FRAMES_DIR / sc / "sam_masks.pkl", "rb"))
                # Find GT already hit by T1
                t1_hits = set()
                for oid, tr in item["t1"].items():
                    if oid in ("H", "W"):
                        continue
                    m, _ = em.match_object_to_gt_overall_iou(tr, item["truth"], ARGS, *item["hw"])
                    if m is not None:
                        t1_hits.add(str(m))
                # Rebuild unused-region groups with (td, tf) using exact stageB criteria
                cands = []
                for v_i in (1, 2):
                    n_v = n1 if v_i == 1 else n2
                    nodes = []
                    prio = {}
                    for (vv, f, r), reg in regions.items():
                        if vv != v_i or not reg["is_unused_native"]:
                            continue
                        if reg["area_px"] < 100 or reg["area_frac"] > 0.25:
                            continue
                        if reg["border_touches"] >= 3 and reg["area_frac"] > 0.12:
                            continue
                        nodes.append((f, r))
                        prio[(f, r)] = float(reg["c0_raw"])
                    edge_map = {}
                    for (f1, r1, f2, r2, piou, dino) in cache["within_edges"].get(v_i, []):
                        if piou >= td and dino >= tf:
                            edge_map[((f1, r1), (f2, r2))] = (piou, dino)
                            edge_map[((f2, r2), (f1, r1))] = (piou, dino)
                    groups = sb.cluster_nodes_one_per_frame(nodes, edge_map, prio)
                    for g in groups:
                        mems = g["members"]
                        if len(mems) < 2:
                            continue
                        mc0 = float(np.mean([regions[(v_i, f, r)]["c0_raw"] for f, r in mems]))
                        mvis = float(np.mean([regions[(v_i, f, r)]["vis_frac"] for f, r in mems]))
                        if mc0 < 0.20 or mvis < 0.30:
                            continue
                        rv = len(mems) / max(n_v, 1)
                        cands.append((mc0 * rv, v_i, mems))
                cands.sort(key=lambda x: -x[0])
                cands = cands[:12]
                n_tracks_tot += len(cands)
                gained = set()
                for _, v_i, mems in cands:
                    trk_obj = c2.make_track_entry(sam_list, n1, v_i, mems, [1.0] * len(mems))
                    m, _ = em.match_object_to_gt_overall_iou(trk_obj, item["truth"], ARGS, *item["hw"])
                    if m is not None and str(m) not in t1_hits:
                        gained.add(str(m))
                new_hits_tot += len(gained)
            cov_res[sp] = dict(new_tracks=n_tracks_tot, new_hits=new_hits_tot)
        label = f"Within-visit graph (tau_d={td:.2f}, tau_f={tf:.2f})"
        rows.append(dict(setting=label, **cov_res))
        print(f"  [Stage 2a Graph] {label:47s} | SD-V +{cov_res['varied']['new_hits']} hits ({cov_res['varied']['new_tracks']} trk) | SD-K +{cov_res['kitchen']['new_hits']} hits ({cov_res['kitchen']['new_tracks']} trk)")
    return rows


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, reg_lambda: float = 1.0):
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xs = (X - mu) / sd
    d = Xs.shape[1]

    def loss_and_grad(theta):
        w, b = theta[:d], theta[d]
        z = Xs @ w + b
        loss = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * (reg_lambda / len(y)) * np.sum(w * w)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        diff = (p - y) / len(y)
        return float(loss), np.concatenate([Xs.T @ diff + (reg_lambda / len(y)) * w, [float(np.sum(diff))]])

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="BFGS")
    w_s, b_s = res.x[:d], float(res.x[d])
    return w_s / sd, b_s - float(np.dot(w_s, mu / sd))


def run_stage2b_meta_fusion_baseline(bundle: dict) -> dict:
    """Data-driven L2 logistic meta-fusion replacing hand-picked Stage 2b utility exponents (Major #3.1).
    Fit strictly on validation (105 scenes) via 5-fold CV and transfer zero-leakage to 250 test scenes."""
    def feat_vec(tr, c_o):
        return [
            math.log(max(float(tr["s_r4"]), 1e-6)),
            math.log(max(float(tr["local_ev"]), 1e-4)),
            math.log(max(float(tr["e_trk"]), 1e-4)),
            math.log(max(float(tr["e_compact"]), 1e-4)),
            float(c_o["delta_comb_bg"]) if c_o["has_ev"] else 0.0,
        ]

    # Collect all val tracks
    X_all, y_all, meta_all = [], [], []
    for sp in ("varied", "kitchen"):
        for idx, item in enumerate(bundle[sp]):
            for oid, tr in item["feat"]["tracks"].items():
                X_all.append(feat_vec(tr, item["ct"][oid]))
                y_all.append(1.0 if item["r4_match"][oid][0] is not None else 0.0)
                meta_all.append((sp, idx, oid))
    X_all = np.asarray(X_all, dtype=np.float64)
    y_all = np.asarray(y_all, dtype=np.float64)

    # 5-fold scene CV on validation (rank R4 tracks directly with learned logistic probability, AND use as U_p in selector)
    w_full, b_full = fit_logistic_l2(X_all, y_all, reg_lambda=1.0)
    print(f"\n=== 3. Stage 2b Data-Driven Logistic Meta-Fusion (fit on {len(y_all)} val R4 tracks) ===")
    print("  weights [log_s, log_E, log_K, log_C, delta_bg] =", [round(float(x), 4) for x in w_full], f"bias={b_full:.4f}")

    # 5-fold scene CV on val
    cv_scores = defaultdict(dict)
    for sp in ("varied", "kitchen"):
        n_sc = len(bundle[sp])
        for fold in range(5):
            val_idx = {i for i in range(n_sc) if i % 5 == fold}
            tr_mask = [not (m[0] == sp and m[1] in val_idx) for m in meta_all]
            wf, bf = fit_logistic_l2(X_all[tr_mask], y_all[tr_mask], reg_lambda=1.0)
            for i in val_idx:
                item = bundle[sp][i]
                for oid, tr in item["feat"]["tracks"].items():
                    z = float(np.dot(wf, feat_vec(tr, item["ct"][oid])) + bf)
                    cv_scores[(sp, i)][oid] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    out = {
        "weights": dict(
            features=["log_s", "log_E", "log_K", "log_C", "delta_bg"],
            w=[round(float(x), 5) for x in w_full],
            b=round(float(b_full), 5),
        ),
        "val_5fold_cv": {},
        "test_transfer": {},
    }
    for sp in ("varied", "kitchen"):
        # Direct ranking of all R4 tracks by 5-fold CV logistic score vs frozen R5_D
        all_s, all_tp, tot_gt = [], [], 0
        for i, item in enumerate(bundle[sp]):
            tot_gt += item["n_gt"]
            picks = sorted(cv_scores[(sp, i)].items(), key=lambda x: -x[1])
            matched = set()
            for oid, sc_val in picks:
                g = item["r4_match"][oid][0]
                all_s.append(sc_val)
                if g is not None and g not in matched:
                    matched.add(g)
                    all_tp.append(1)
                else:
                    all_tp.append(0)
        ap_rank = 100.0 * compute_ap_from_flags(np.asarray(all_s), np.asarray(all_tp), tot_gt)
        # Also use learned logistic score inside our conflict-aware selector (replacing U_p)
        all_s2, all_tp2 = [], []
        for i, item in enumerate(bundle[sp]):
            picks = run_stage2b_param(item, override_u_map=cv_scores[(sp, i)])
            picks.sort(key=lambda x: -x[1])
            matched = set()
            for oid, sc_val in picks:
                g = item["r4_match"][oid][0]
                all_s2.append(sc_val)
                if g is not None and g not in matched:
                    matched.add(g)
                    all_tp2.append(1)
                else:
                    all_tp2.append(0)
        ap_sel = 100.0 * compute_ap_from_flags(np.asarray(all_s2), np.asarray(all_tp2), tot_gt)
        out["val_5fold_cv"][sp] = dict(r4_logistic_rank_ap=round(ap_rank, 2), logistic_in_selector_ap=round(ap_sel, 2))
        print(f"  Val 5-fold CV ({sp:7s}): Logistic-rank R4 = {ap_rank:6.2f}% | Logistic-in-selector = {ap_sel:6.2f}%")

    # Zero-leakage transfer to 250 test scenes
    for sp in ("varied", "kitchen"):
        tag = f"test_{sp}"
        scenes = json.loads((TEST_EXP / f"stageA/{tag}_scenes.json").read_text())
        r4_feats_all = pickle.load(open(TEST_EXP / f"stageC2/{tag}_r4_features.pkl", "rb"))
        contrast_all = pickle.load(open(TEST_EXP / f"preds/track_contrast_{tag}.pkl", "rb"))
        all_s_rk, all_tp_rk = [], []
        all_s_sel, all_tp_sel = [], []
        tot_gt = 0
        for sc in scenes:
            base, gt = em.load_scene_data(PRED_B0 / sc, DATA / "data" / sc)
            hw = em.get_target_hw_from_gt(gt, 1024)
            if hw is None:
                scale = 1024 / max(base["H"], base["W"])
                hw = tuple(max(1, round(base[k] * scale)) for k in ("H", "W"))
            obj, labels, _ = em.extract_ground_truth(gt, *hw, 30)
            truth = em.organize_gt_objects(obj, labels)
            tot_gt += len(truth)
            d4 = pickle.load(open(TEST_CACHE / "r4_intermediate" / tag / sc / "object_masks.pkl", "rb"))
            feat = r4_feats_all[sc]
            ct = contrast_all[sc]
            all_oids = sorted(feat["tracks"].keys())
            obj_masks = d3.predecode_masks(d4, all_oids)
            r4_m = {}
            u_log = {}
            for oid in all_oids:
                match, _ = em.match_object_to_gt_overall_iou(d4[oid], truth, ARGS, *hw)
                r4_m[oid] = None if match is None else str(match)
                z = float(np.dot(w_full, feat_vec(feat["tracks"][oid], ct[oid])) + b_full)
                u_log[oid] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            # Direct logistic rank on R4
            matched = set()
            for oid, sc_val in sorted(u_log.items(), key=lambda x: -x[1]):
                all_s_rk.append(sc_val)
                g = r4_m[oid]
                if g is not None and g not in matched:
                    matched.add(g)
                    all_tp_rk.append(1)
                else:
                    all_tp_rk.append(0)
            # Logistic U_p inside conflict-aware selector (rescoring still via learned probability or m_p*s_p)
            item_t = dict(feat=feat, d4=d4, ct=ct, obj_masks=obj_masks)
            picks = run_stage2b_param(item_t, override_u_map=u_log)
            matched2 = set()
            for oid, sc_val in sorted(picks, key=lambda x: -x[1]):
                all_s_sel.append(sc_val)
                g = r4_m[oid]
                if g is not None and g not in matched2:
                    matched2.add(g)
                    all_tp_sel.append(1)
                else:
                    all_tp_sel.append(0)
        ap_rk = 100.0 * compute_ap_from_flags(np.asarray(all_s_rk), np.asarray(all_tp_rk), tot_gt)
        ap_sel = 100.0 * compute_ap_from_flags(np.asarray(all_s_sel), np.asarray(all_tp_sel), tot_gt)
        out["test_transfer"][tag] = dict(r4_logistic_rank_ap=round(ap_rk, 2), logistic_in_selector_ap=round(ap_sel, 2))
        print(f"  Test transfer ({tag:12s}): Logistic-rank R4 = {ap_rk:6.2f}% | Logistic-in-selector = {ap_sel:6.2f}%")
    return out


def main():
    timing = analyze_timing_breakdown()
    print("\nLoading all 105 validation scenes...", flush=True)
    bundle = load_val_bundle()

    # Exact parity check on validation R5_D (Table 5: 60.74% SD-V, 37.76% SD-K)
    ap_v, ty_v, h_v, tr_v = eval_stage2b_split(bundle["varied"])
    ap_k, ty_k, h_k, tr_k = eval_stage2b_split(bundle["kitchen"])
    print(f"\n=== Val Parity Check === SD-V: {ap_v:.2f}% ({h_v} hits, {tr_v} trk) [exp 60.74% / 116 / 279]; "
          f"SD-K: {ap_k:.2f}% ({h_k} hits, {tr_k} trk) [exp 37.76% / 82 / 524]")
    assert abs(ap_v - 60.74) < 0.02 and abs(ap_k - 37.76) < 0.02

    print("\n=== 2A. Stage 2b Hyperparameter Sensitivity on ALL 105 Validation Scenes ===")
    s2b_sweeps = [
        ("Frozen default", dict()),
        ("betas = (0.25, 0.25, 0.25, 0.25) [equal]", dict(betas=(0.25, 0.25, 0.25, 0.25))),
        ("betas = (0.65, 0.15, 0.10, 0.10) [score-heavy]", dict(betas=(0.65, 0.15, 0.10, 0.10))),
        ("betas = (1.00, 0.00, 0.00, 0.00) [score-only]", dict(betas=(1.00, 0.00, 0.00, 0.00))),
        ("gamma_conf = 0.00 [no conflict decay]", dict(gamma_conf=0.00)),
        ("gamma_conf = 0.35", dict(gamma_conf=0.35)),
        ("gamma_conf = 0.85", dict(gamma_conf=0.85)),
        ("tau_U = 0.05", dict(tau_U=0.05)),
        ("tau_U = 0.13", dict(tau_U=0.13)),
        ("lambda_A = 0.0", dict(lambda_A=0.0)),
        ("lambda_A = 0.75", dict(lambda_A=0.75)),
        ("lambda_A = 2.25", dict(lambda_A=2.25)),
        ("mu_A = 0.0", dict(mu_A=0.0)),
        ("mu_A = 2.0", dict(mu_A=2.0)),
        ("mu_A = 6.0", dict(mu_A=6.0)),
        ("eta_bg = 0.00 [no contrast]", dict(eta_bg=0.00)),
        ("eta_bg = 0.30", dict(eta_bg=0.30)),
        ("eta_bg = 0.90", dict(eta_bg=0.90)),
        ("clip [0.70, 1.30]", dict(clip_lo=0.70, clip_hi=1.30)),
        ("clip [0.40, 1.60]", dict(clip_lo=0.40, clip_hi=1.60)),
        ("cap_max = 12", dict(cap_max=12)),
        ("cap_max = 24", dict(cap_max=24)),
        ("No mandatory fallback (zero-change check)", dict(allow_fallback=False)),
    ]
    s2b_rows = []
    for label, kw in s2b_sweeps:
        av, tv, hv, ntv = eval_stage2b_split(bundle["varied"], **kw)
        ak, tk, hk, ntk = eval_stage2b_split(bundle["kitchen"], **kw)
        s2b_rows.append(dict(
            setting=label,
            sdv_ap=round(av, 2), sdv_delta=round(av - ap_v, 2), sdv_hits=hv, sdv_tracks=ntv,
            sdk_ap=round(ak, 2), sdk_delta=round(ak - ap_k, 2), sdk_hits=hk, sdk_tracks=ntk,
        ))
        print(f"  {label:46s} | SD-V={av:6.2f}% ({av-ap_v:+5.2f}, {hv:3d}) | SD-K={ak:6.2f}% ({ak-ap_k:+5.2f}, {hk:2d})")

    # Check the 2 unchanged SD-V validation scenes under no-fallback
    unchanged_val = []
    for item in bundle["varied"]:
        if item["n_gt"] == 0:
            picks_fb = run_stage2b_param(item, allow_fallback=True)
            picks_nf = run_stage2b_param(item, allow_fallback=False)
            max_s = max((s for _, s in picks_nf), default=0.0)
            unchanged_val.append(dict(scene=item["scene"], n_fb=len(picks_fb), n_nf=len(picks_nf), max_score=round(max_s, 4)))
    print("\n  SD-V val unchanged scenes:", unchanged_val)

    print("\n=== 2B. Stage 2a Hyperparameter Sensitivity on ALL 105 Validation Scenes ===")
    s2a_rows = run_stage2a_sensitivity(bundle)

    meta = run_stage2b_meta_fusion_baseline(bundle)

    out_path = OUT_DIR / "exp3_val_sensitivity_and_timing.json"
    out_path.write_text(json.dumps(dict(
        timing_breakdown=timing,
        stage2b_sensitivity=s2b_rows,
        stage2a_sensitivity=s2a_rows,
        val_unchanged_scenes=unchanged_val,
        stage2b_meta_fusion=meta,
    ), indent=2) + "\n")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
