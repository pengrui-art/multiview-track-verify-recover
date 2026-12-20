#!/usr/bin/env python3
"""Tier B Experiment 2 (CPU-only, exact official SceneDiff evaluator parity, zero mutation of frozen outputs):
1. Test-set step-by-step recovery attribution (B0 -> T1 -> R1 Link -> R2 Score -> R3 Fill -> R4 Split -> R5_D Select/Rescore)
   on 150 SD-V + 100 SD-K test scenes (Scene AP, Type AP, Tracks, Hits, G, L vs T1).
2. De-confounded Stage 2b 2x2x2 ablation on test (Area penalty: fixed vs marginal) x (m^0 selection contrast: off vs on)
   x (m_p post-selection rescoring: off vs on) with 2,000-draw paired scene bootstrap CIs (seed 2026).
3. Simple selector baseline (Linear & Gaussian Soft-NMS over R4) vs conflict-aware selection on test.
4. Zero-change abstention ablation on SD-V test (no mandatory top-1 fallback + val-selected scene score threshold).
5. Retain two-visit parent tracks on split (Major #5.2) on BOTH validation (105 scenes) & test (250 scenes).
6. Appendix A.2 within_edges lookup fix check (Minor #3.3) on test (250 scenes).
"""
from __future__ import annotations

import copy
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

ROOT = Path("/data2/ACL2026/paper/information_fusion")
OUT_DIR = ROOT / "revision_tierB"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/data2/ACL2026/release_github/src/stage2_recovery")

from validation_replay import SD, BASE, DATA, ARGS, em, signature, VIDEOS  # noqa: E402
import stageC2_assemble_r4_and_features as c2  # noqa: E402
import stageD3_freeze_r5d_and_orig as d3  # noqa: E402

TEST_EXP = BASE / "scenediff_r5d_test_frozen_4b/outputs"
TEST_CACHE = Path("/data3/pengrui/scenediff_r5d_test_frozen_4b_cache")
T1_EXP = BASE / "scenediff_t1_test_frozen/outputs/preds"
PRED_B0 = SD / "outputs/scenediff_pred"
FRAMES_DIR = SD / "cache/scenediff_frames"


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


def _load_one_scene_truth(sc: str):
    cv2.setNumThreads(1)
    base, gt = em.load_scene_data(PRED_B0 / sc, DATA / "data" / sc)
    hw = em.get_target_hw_from_gt(gt, 1024)
    if hw is None:
        scale = 1024 / max(base["H"], base["W"])
        hw = tuple(max(1, round(base[k] * scale)) for k in ("H", "W"))
    obj, labels, counts = em.extract_ground_truth(gt, *hw, 30)
    tr = em.organize_gt_objects(obj, labels)
    return sc, tr, hw


class SceneMatcherCache:
    """Caches official SceneDiff GT and per-track mask match results keyed by exact RLE signature."""

    def __init__(self, scenes: list[str]):
        self.truth = {}
        self.hw = {}
        self.n_gt = {}
        self.is_unchanged = {}
        self.sig_cache = {}
        with ProcessPoolExecutor(max_workers=24) as ex:
            for sc, tr, hw in ex.map(_load_one_scene_truth, scenes):
                self.truth[sc] = tr
                self.hw[sc] = hw
                self.n_gt[sc] = len(tr)
                self.is_unchanged[sc] = (len(tr) == 0)
                self.sig_cache[sc] = {}

    def score_scene_pred(self, sc: str, pred: dict) -> list[dict]:
        tr = self.truth[sc]
        hw = self.hw[sc]
        sc_cache = self.sig_cache[sc]
        rows = []
        for k, track in pred.items():
            if k in ("H", "W"):
                continue
            sig = signature(track)
            if sig not in sc_cache:
                match, iou = em.match_object_to_gt_overall_iou(track, tr, ARGS, *hw)
                pred_type = 1 if ("video_1" in track and "video_2" in track) else 0
                match_ty, _ = em.match_object_to_gt_overall_iou(track, tr, ARGS, *hw, required_label=pred_type)
                gt_type = None if match is None else int(tr[match]["label"])
                sc_cache[sig] = (
                    None if match is None else str(match),
                    None if match_ty is None else str(match_ty),
                    float(iou),
                    pred_type,
                    gt_type,
                )
            gt_id, gt_typed_id, iou, pred_type, gt_type = sc_cache[sig]
            rows.append(dict(
                oid=int(k),
                gt=gt_id,
                gt_typed=gt_typed_id,
                iou=iou,
                pred_type=pred_type,
                gt_type=gt_type,
                score=float(em.compute_object_confidence(track)),
            ))
        return rows


def eval_records(scene_rows: dict[str, list[dict]], matcher: SceneMatcherCache,
                 scenes: list[str], type_aware: bool = False) -> dict:
    all_scores = []
    all_tp = []
    total_gt = 0
    hits_set = set()
    n_tracks = 0
    unchanged_preds = 0
    unchanged_nonempty = 0
    for sc in scenes:
        total_gt += matcher.n_gt[sc]
        trs = sorted(scene_rows[sc], key=lambda r: -r["score"])
        n_tracks += len(trs)
        if matcher.is_unchanged[sc]:
            unchanged_preds += len(trs)
            if trs:
                unchanged_nonempty += 1
        matched = set()
        for r in trs:
            all_scores.append(r["score"])
            g = r["gt_typed"] if type_aware else r["gt"]
            ok = False
            if g is not None and g not in matched:
                matched.add(g)
                hits_set.add((sc, g))
                ok = True
            all_tp.append(1 if ok else 0)
    ap = 100.0 * compute_ap_from_flags(
        np.asarray(all_scores, dtype=np.float64),
        np.asarray(all_tp, dtype=np.int32),
        total_gt,
    )
    return dict(
        ap=ap,
        hits=len(hits_set),
        hits_set=hits_set,
        n_tracks=n_tracks,
        fp=n_tracks - len(hits_set),
        unchanged_preds=unchanged_preds,
        unchanged_nonempty=unchanged_nonempty,
    )


def paired_boot_delta(rows_a, rows_b, matcher, scenes, type_aware=False, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(scenes)
    ea = eval_records(rows_a, matcher, scenes, type_aware)["ap"]
    eb = eval_records(rows_b, matcher, scenes, type_aware)["ap"]
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = [scenes[i] for i in rng.integers(0, n, size=n)]
        # Fast pooled evaluation on bootstrap draw (allow duplicate scenes cleanly via unique scene-instance index)
        sa, ta, sb, tb = [], [], [], []
        tot_gt = 0
        for sc in draw:
            tot_gt += matcher.n_gt[sc]
            for rows, s_dst, t_dst in ((rows_a[sc], sa, ta), (rows_b[sc], sb, tb)):
                matched = set()
                for r in sorted(rows, key=lambda x: -x["score"]):
                    s_dst.append(r["score"])
                    g = r["gt_typed"] if type_aware else r["gt"]
                    ok = False
                    if g is not None and g not in matched:
                        matched.add(g)
                        ok = True
                    t_dst.append(1 if ok else 0)
        apa = 100.0 * compute_ap_from_flags(np.asarray(sa), np.asarray(ta), tot_gt)
        apb = 100.0 * compute_ap_from_flags(np.asarray(sb), np.asarray(tb), tot_gt)
        deltas[b] = apa - apb
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(
        ap_a=round(ea, 4),
        ap_b=round(eb, 4),
        delta=round(ea - eb, 4),
        ci95=[round(float(lo), 4), round(float(hi), 4)],
        ci_includes_zero=bool(lo <= 0.0 <= hi),
    )


def assemble_steps_one_scene(sc, t1_om, sam_list, cache, r1_tracks, r3_comps, r4_props, r1_scores, r4_scores,
                             keep_two_visit_parent: bool = False):
    """Returns om_r1, om_r2, om_r3, om_r4 (optionally keeping retired two-visit parents on split)."""
    regions = cache["regions"]
    n1 = cache["n1"]
    orig_oids = [int(k) for k in t1_om.keys() if k not in ("H", "W")]
    next_oid = (max(orig_oids) + 1) if orig_oids else 0

    om_r1 = copy.deepcopy(t1_om)
    om_r2 = copy.deepcopy(t1_om)
    sc_new_meta = []

    for tr in r1_tracks:
        oid_new = next_oid
        next_oid += 1
        v_i = int(tr["video"])
        n_v = int(tr["n_video_frames"])
        mems = tr["members"]
        r_v = round(float(len(mems) / max(n_v, 1)), 6)

        c_r1 = []
        c_r2 = []
        for f, r in mems:
            reg = regions[(v_i, f, r)]
            c_r1.append(float(reg["c0_raw"]))
            qid = f"{sc}|{tr['r1_track_id']}|{v_i}:{f}:r{r}"
            s_rec = r1_scores.get(qid)
            p_pl = float(s_rec["p"][1]) if s_rec is not None else None
            _, s2 = c2.compute_cf_gate_and_r2_score(reg, p_pl, float(tr["repro_score"]), r_v)
            c_r2.append(s2)

        om_r1[oid_new] = c2.make_track_entry(sam_list, n1, v_i, mems, c_r1)
        om_r2[oid_new] = c2.make_track_entry(sam_list, n1, v_i, mems, c_r2)
        sc_new_meta.append({"oid": oid_new, "video": v_i, "members": mems})

    # R3 completion
    om_r3 = copy.deepcopy(om_r2)
    by_oid_v = defaultdict(list)
    claimed_vfr = {}
    for cp in r3_comps:
        by_oid_v[(cp["oid"], cp["video"])].append(cp)
        claimed_vfr[(cp["video"], cp["frame"], cp["rid"])] = cp["oid"]
    for (oid, v_i), cplist in sorted(by_oid_v.items()):
        vk = "video_1" if v_i == 1 else "video_2"
        orig_conf = c2.obj_mean_conf(t1_om[oid])
        for cp in cplist:
            f_m, ru = cp["frame"], cp["rid"]
            idx = f_m if v_i == 1 else (n1 + f_m)
            m_bool = (sam_list[idx] == ru)
            om_r3[oid][vk][int(f_m)] = {
                "mask": c2.encode_rle_from_bool(m_bool),
                "mask_size": int(m_bool.sum()),
                "cost": float(orig_conf),
            }
    for meta in sc_new_meta:
        oid_n = meta["oid"]
        v_i = meta["video"]
        vk = "video_1" if v_i == 1 else "video_2"
        mems = meta["members"]
        hit_fs = [f for f, r in mems if (v_i, f, r) in claimed_vfr]
        if not hit_fs:
            continue
        rem_cnt = len(mems) - len(hit_fs)
        if rem_cnt < 2 or (len(hit_fs) / float(len(mems))) >= 0.5:
            del om_r3[oid_n]
        else:
            for f_rm in hit_fs:
                del om_r3[oid_n][vk][int(f_rm)]

    # R4 split / trim
    om_r4 = copy.deepcopy(om_r3)
    r4_next_oid = (max(int(k) for k in om_r4.keys() if k not in ("H", "W")) + 1) if len(om_r4) > 2 else 0
    retained_two_visit_parents = []

    for p_prop in r4_props:
        p_oid = int(p_prop["parent_oid"])
        if p_oid not in om_r4:
            continue
        side_actions = {}
        for v_str, decomp in p_prop["side_decomps"].items():
            v_i = int(v_str)
            n_v = int(decomp["n_video_frames"])
            eval_subs = []
            for sub in decomp["sub_tracks"]:
                mems = sub["members"]
                r_v = round(float(len(mems) / max(n_v, 1)), 6)
                ps, r2s = [], []
                for f, r in mems:
                    reg = regions[(v_i, f, r)]
                    qid = f"{sc}|{sub['sub_id']}|{v_i}:{f}:r{r}"
                    sr = r4_scores.get(qid)
                    p_pl = float(sr["p"][1]) if sr is not None else None
                    if p_pl is not None:
                        ps.append(p_pl)
                    _, s2 = c2.compute_cf_gate_and_r2_score(reg, p_pl, float(sub["repro_score"]), r_v)
                    r2s.append(s2)
                mean_p = float(np.mean(ps)) if ps else None
                eval_subs.append({
                    **sub,
                    "mean_p_place": round(mean_p, 4) if mean_p is not None else None,
                    "frame_costs_r2": r2s,
                    "is_changed_multi": (sub["length"] >= 2) and (
                        (mean_p is not None and mean_p >= 0.45) or (sub["mean_c0_raw"] >= 0.35)
                    ),
                    "is_static_sibling": (
                        (mean_p is not None and mean_p < 0.25)
                        and (sub["mean_cf_vis_share"] >= 0.30)
                        and (sub["mean_cf_change_ev"] < 0.35)
                        and (sub["px_share"] >= 0.20)
                    ),
                })
            changed_multi = [s for s in eval_subs if s["is_changed_multi"]]
            static_sibs = [s for s in eval_subs if s["is_static_sibling"] and not s["is_changed_multi"]]
            if len(changed_multi) >= 2:
                side_actions[v_i] = ("split_into_children", changed_multi)
            elif len(changed_multi) == 1 and len(static_sibs) >= 1:
                side_actions[v_i] = ("trim_static_sibling", changed_multi[0], static_sibs)

        if not side_actions:
            continue
        has_split = any(act[0] == "split_into_children" for act in side_actions.values())
        parent_orig_conf = c2.obj_mean_conf(om_r4[p_oid])
        present_vs = [v for v, vk in ((1, "video_1"), (2, "video_2")) if vk in om_r4[p_oid] and len(om_r4[p_oid][vk]) > 0]

        if not has_split:
            for v_i, act in side_actions.items():
                vk = "video_1" if v_i == 1 else "video_2"
                keep_sub = act[1]
                new_side_dict = {}
                for f, r in keep_sub["members"]:
                    idx = f if v_i == 1 else (n1 + f)
                    m_bool = (sam_list[idx] == r)
                    new_side_dict[int(f)] = {
                        "mask": c2.encode_rle_from_bool(m_bool),
                        "mask_size": int(m_bool.sum()),
                        "cost": float(parent_orig_conf),
                    }
                om_r4[p_oid][vk] = new_side_dict
        else:
            parent_snapshot = copy.deepcopy(om_r4[p_oid])
            if keep_two_visit_parent and len(present_vs) == 2:
                # KEEP the original two-visit parent track alongside split children as a competing explanation!
                retained_two_visit_parents.append(p_oid)
            else:
                del om_r4[p_oid]
            for v_i in present_vs:
                vk = "video_1" if v_i == 1 else "video_2"
                if v_i in side_actions and side_actions[v_i][0] == "split_into_children":
                    for ch_sub in side_actions[v_i][1]:
                        c_oid = r4_next_oid
                        r4_next_oid += 1
                        om_r4[c_oid] = c2.make_track_entry(sam_list, n1, v_i, ch_sub["members"], ch_sub["frame_costs_r2"])
                elif v_i in side_actions and side_actions[v_i][0] == "trim_static_sibling":
                    keep_sub = side_actions[v_i][1]
                    c_oid = r4_next_oid
                    r4_next_oid += 1
                    om_r4[c_oid] = c2.make_track_entry(sam_list, n1, v_i, keep_sub["members"], [parent_orig_conf] * len(keep_sub["members"]))
                else:
                    c_oid = r4_next_oid
                    r4_next_oid += 1
                    om_r4[c_oid] = {vk: copy.deepcopy(parent_snapshot[vk])}

    return om_r1, om_r2, om_r3, om_r4, retained_two_visit_parents


def run_deconfounded_selector(sc_feat: dict, d4: dict, obj_masks: dict, contrast: dict,
                              use_marginal_area: bool, use_m0_sel: bool, use_mp_rescore: bool,
                              allow_fallback: bool = True):
    """Unified parameterized selector allowing exact independent toggling of:
    - use_marginal_area: False -> R5_orig fixed tau=0.09 & 1+3*a_mean; True -> marginal area da (Eq. 16), tau+1.5*da & 1+4*da
    - use_m0_sel: False -> m_p^0 = 1.0 & no rescue/neg-cut; True -> exact fixed-ref m_p^0, rescue & neg-cut
    - use_mp_rescore: False -> final score = s_p; True -> final score = m_p * s_p
    - allow_fallback: False -> allows empty scene prediction (zero-change abstention)
    """
    H, W = int(d4["H"]), int(d4["W"])
    hw = float(H * W)
    n1, n2 = int(sc_feat["n1"]), int(sc_feat["n2"])
    px_denom = float(max(n1 + n2, 1) * H * W)
    n_r0 = int(sc_feat["n_r0"])
    b_cand = int(np.clip(round(1.15 * n_r0 + 2), 4, 16))
    tracks = sc_feat["tracks"]
    conflicts = sc_feat["conflicts"]
    all_oids = sorted(tracks.keys())

    # Eligible pool
    pool = []
    for oid in all_oids:
        tr = tracks[oid]
        ct = contrast.get(oid, {"has_ev": False, "delta_comb_nobg": 0.0, "mult_nobg": 1.0, "mult_bg": 1.0})
        if not tr["null_reject"]:
            pool.append(oid)
        elif use_m0_sel and ct["has_ev"] and float(ct["delta_comb_nobg"]) >= d3.NULL_RESCUE_DELTA and float(tr["s_r4"]) >= d3.NULL_RESCUE_MIN_SR4:
            pool.append(oid)

    selected = []
    cur_union = {}
    cur_union_px = 0
    rem = list(pool)

    while rem and len(selected) < b_cand:
        best_oid, best_key, best_u_eff = None, None, -1.0
        to_prune_now = []
        for oid in rem:
            tr = tracks[oid]
            ct = contrast.get(oid, {"has_ev": False, "delta_comb_nobg": 0.0, "mult_nobg": 1.0, "mult_bg": 1.0})
            m0 = float(ct["mult_nobg"]) if use_m0_sel else 1.0
            u_b = float(tr["u_raw"]) * m0
            max_c = max((conflicts.get((oid, sid), 0.0) for sid in selected), default=0.0)
            u_eff = u_b * (1.0 - d3.S_CONFLICT_GAMMA * max_c)

            if use_m0_sel and ct["has_ev"] and float(ct["delta_comb_nobg"]) < d3.C_NEG_DELTA_CUT and u_eff < d3.C_NEG_PROTECT_U:
                to_prune_now.append(oid)
                continue

            if use_marginal_area:
                add_px = 0
                for kf, m in obj_masks[oid].items():
                    add_px += int(np.logical_and(m, ~cur_union[kf]).sum()) if kf in cur_union else int(m.sum())
                delta_a = float(add_px) / (float(max(len(obj_masks[oid]), 1)) * hw)
                tau_req = d3.C_TAU_BASE + d3.C_LAMBDA_PX * delta_a
                if u_eff < tau_req:
                    to_prune_now.append(oid)
                    continue
                new_union_frac = float(cur_union_px + add_px) / px_denom
                if new_union_frac > d3.S_PX_UNION_CAP and u_eff < d3.S_PX_OVERRIDE_MULT * d3.S_U_NULL:
                    to_prune_now.append(oid)
                    continue
                priority = u_eff / (1.0 + d3.C_AREA_WEIGHT * delta_a)
            else:
                if u_eff < d3.S_U_NULL:
                    to_prune_now.append(oid)
                    continue
                priority = u_eff / (1.0 + d3.S_AREA_BETA * float(tr["a_mean"]))

            key = (priority, u_eff, float(tr["s_r4"]) * m0, -oid)
            if best_key is None or key > best_key:
                best_key, best_oid, best_u_eff = key, oid, u_eff

        for oid_p in to_prune_now:
            rem.remove(oid_p)
        if best_oid is None:
            break

        # For fixed-area arm, mirror exact R5_orig post-pick pixel union cap check
        if not use_marginal_area:
            add_px = 0
            for kf, m in obj_masks[best_oid].items():
                add_px += int(np.logical_and(m, ~cur_union[kf]).sum()) if kf in cur_union else int(m.sum())
            new_union_frac = float(cur_union_px + add_px) / px_denom
            if new_union_frac > d3.S_PX_UNION_CAP and best_u_eff < d3.S_PX_OVERRIDE_MULT * d3.S_U_NULL:
                rem.remove(best_oid)
                continue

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
        fb = max(
            all_oids,
            key=lambda oid: (
                float(tracks[oid]["u_raw"]) * (float(contrast.get(oid, {}).get("mult_nobg", 1.0)) if use_m0_sel else 1.0),
                float(tracks[oid]["s_r4"]),
                -oid,
            ),
        )
        selected = [fb]

    mult_map = None
    if use_mp_rescore:
        mult_map = {oid: float(contrast.get(oid, {}).get("mult_bg", 1.0)) for oid in selected}
    pred, _ = d3.build_subset_pred_with_mult(d4, selected, mult_map)
    return pred


def run_soft_nms_selector(sc_feat: dict, d4: dict, mode: str = "gaussian", sigma: float = 0.5):
    """Simple Soft-NMS baseline on R4 using only s_r4 and pairwise conflicts kappa_{pj} (no utility factors or area penalty)."""
    tracks = sc_feat["tracks"]
    conflicts = sc_feat["conflicts"]
    n_r0 = int(sc_feat["n_r0"])
    b_cand = int(np.clip(round(1.15 * n_r0 + 2), 4, 16))
    scores = {oid: float(tr["s_r4"]) for oid, tr in tracks.items()}
    rem = list(scores.keys())
    selected = []
    final_scores = {}

    while rem and len(selected) < b_cand:
        best = max(rem, key=lambda o: (scores[o], -o))
        if scores[best] <= 1e-6:
            break
        selected.append(best)
        final_scores[best] = scores[best]
        rem.remove(best)
        for o in rem:
            k = conflicts.get((o, best), 0.0)
            if k > 0.0:
                if mode == "gaussian":
                    scores[o] *= math.exp(-(k * k) / sigma)
                else:
                    scores[o] *= max(0.0, 1.0 - k)

    # Apply decayed scores as ratio multiplier on d4 track costs
    mult_map = {
        oid: (final_scores[oid] / max(float(tracks[oid]["s_r4"]), 1e-9))
        for oid in selected
    }
    pred, _ = d3.build_subset_pred_with_mult(d4, selected, mult_map)
    return pred


def extract_features_fixed_within_lookup(sc, d0, d4, sam, c):
    """Same as stageC2.extract_r4_features_one_scene, but fixes the within_edges dict lookup!"""
    sc_feat = c2.extract_r4_features_one_scene(sc, d4, d0, c, sam)
    # Recompute stab, e_trk, u_raw with actual within_edges dict {1: [(f1,r1,f2,r2,piou,dino), ...], 2: [...]}
    within_lookup = {}
    we = c.get("within_edges", {})
    if isinstance(we, dict):
        for v_idx, elist in we.items():
            for e in elist:
                f1, r1, f2, r2, piou, dino = e
                ka = (int(v_idx), int(f1), int(r1))
                kb = (int(v_idx), int(f2), int(r2))
                sc_e = 0.5 * (float(piou) + float(dino))
                within_lookup[(ka, kb)] = sc_e
                within_lookup[(kb, ka)] = sc_e
    n1 = int(c["n1"])
    H, W = int(d4["H"]), int(d4["W"])
    for oid, tr in sc_feat["tracks"].items():
        if tr["len_tot"] <= 1:
            continue
        frame_rks = {}
        frame_feats = {}
        for vk in ("video_1", "video_2"):
            v_idx = 1 if vk == "video_1" else 2
            for f_idx_raw, ent in sorted(d4[oid].get(vk, {}).items(), key=lambda x: int(x[0])):
                f_idx = int(f_idx_raw)
                m = c2.decode_mask(ent["mask"])
                sf = sam[f_idx if v_idx == 1 else n1 + f_idx]
                rids, cnts = np.unique(sf[m], return_counts=True)
                matched = [(cnt, (v_idx, f_idx, int(rid)), c["regions"][(v_idx, f_idx, int(rid))])
                           for rid, cnt in zip(rids.tolist(), cnts.tolist())
                           if (v_idx, f_idx, int(rid)) in c["regions"] and cnt >= 0.5 * c["regions"][(v_idx, f_idx, int(rid))]["area_px"]]
                if not matched:
                    pos = [(cnt, (v_idx, f_idx, int(rid))) for rid, cnt in zip(rids.tolist(), cnts.tolist())
                           if (v_idx, f_idx, int(rid)) in c["regions"]]
                    if pos:
                        cnt, rk = max(pos, key=lambda x: x[0])
                        matched.append((cnt, rk, c["regions"][rk]))
                if matched:
                    wsum = float(sum(w for w, _, _ in matched))
                    vec = sum(w * reg["dino_feat_f16"].astype(np.float32) for w, _, reg in matched) / wsum
                    vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
                    frame_feats[(v_idx, f_idx)] = vec
                    frame_rks[(v_idx, f_idx)] = [rk for _, rk, _ in matched]
        edge_scores = []
        for v_idx in (1, 2):
            f_list = sorted([f for (vv, f) in frame_rks.keys() if vv == v_idx])
            for ia in range(len(f_list)):
                for ib in range(ia + 1, len(f_list)):
                    best_e = None
                    for ka in frame_rks[(v_idx, f_list[ia])]:
                        for kb in frame_rks[(v_idx, f_list[ib])]:
                            val = within_lookup.get((ka, kb))
                            if val is not None and (best_e is None or val > best_e):
                                best_e = val
                    if best_e is not None:
                        edge_scores.append(best_e)
                    elif (v_idx, f_list[ia]) in frame_feats and (v_idx, f_list[ib]) in frame_feats:
                        dc = float(np.dot(frame_feats[(v_idx, f_list[ia])], frame_feats[(v_idx, f_list[ib])]))
                        edge_scores.append(0.5 * max(0.0, dc))
        stab = float(np.clip(np.mean(edge_scores), 0.0, 1.0)) if edge_scores else 0.50
        e_trk = (0.35 + 0.65 * math.sqrt(max(tr["len_frac"], 0.0))) * (0.50 + 0.50 * stab)
        u_raw = (
            (max(tr["s_r4"], 1e-6) ** 0.50)
            * (max(tr["local_ev"], 1e-4) ** 0.25)
            * (max(e_trk, 1e-4) ** 0.15)
            * (max(tr["e_compact"], 1e-4) ** 0.10)
        )
        tr["stab"] = round(stab, 6)
        tr["e_trk"] = round(e_trk, 6)
        tr["u_raw"] = round(u_raw, 6)
    return sc_feat


def _process_one_test_scene_exp2(args):
    sc, tag, tr, hw, r1_sc, r3_sc, r4_sc, r1_scores_sub, r4_scores_sub, sc_feat, sc_contrast = args
    cv2.setNumThreads(1)
    sig_cache = {}

    def score_pred(pred: dict) -> list[dict]:
        rows = []
        for k, track in pred.items():
            if k in ("H", "W"):
                continue
            sig = signature(track)
            if sig not in sig_cache:
                match, iou = em.match_object_to_gt_overall_iou(track, tr, ARGS, *hw)
                pred_type = 1 if ("video_1" in track and "video_2" in track) else 0
                match_ty, _ = em.match_object_to_gt_overall_iou(track, tr, ARGS, *hw, required_label=pred_type)
                gt_type = None if match is None else int(tr[match]["label"])
                sig_cache[sig] = (
                    None if match is None else str(match),
                    None if match_ty is None else str(match_ty),
                    float(iou),
                    pred_type,
                    gt_type,
                )
            gt_id, gt_typed_id, iou, pred_type, gt_type = sig_cache[sig]
            rows.append(dict(
                oid=int(k), gt=gt_id, gt_typed=gt_typed_id, iou=iou,
                pred_type=pred_type, gt_type=gt_type,
                score=float(em.compute_object_confidence(track)),
            ))
        return rows

    b0_om = pickle.load(open(PRED_B0 / sc / "object_masks.pkl", "rb"))
    t1_om = pickle.load(open(T1_EXP / f"T1_{tag}" / sc / "object_masks.pkl", "rb"))
    sam_list = pickle.load(open(FRAMES_DIR / sc / "sam_masks.pkl", "rb"))
    cache = pickle.load(open(TEST_CACHE / "stageA_scene_cache" / f"{sc}.pkl", "rb"))
    d4_frozen = pickle.load(open(TEST_CACHE / "r4_intermediate" / tag / sc / "object_masks.pkl", "rb"))

    all_oids = sorted(sc_feat["tracks"].keys())
    obj_masks = d3.predecode_masks(d4_frozen, all_oids)

    out = {}
    om_r1, om_r2, om_r3, om_r4, _ = assemble_steps_one_scene(
        sc, t1_om, sam_list, cache, r1_sc, r3_sc, r4_sc,
        r1_scores_sub, r4_scores_sub, keep_two_visit_parent=False,
    )
    out["B0"] = score_pred(b0_om)
    out["T1"] = score_pred(t1_om)
    out["R1_link"] = score_pred(om_r1)
    out["R2_score"] = score_pred(om_r2)
    out["R3_fill"] = score_pred(om_r3)
    out["R4_split"] = score_pred(om_r4)

    for name, marg, m0, mp in [
        ("S_orig_fixed_nocontrast", False, False, False),
        ("S_fixed_m0_only", False, True, False),
        ("S_fixed_mp_only", False, False, True),
        ("S_fixed_both_contrast", False, True, True),
        ("S_marg_nocontrast", True, False, False),
        ("S_marg_m0_only", True, True, False),
        ("S_marg_mp_only", True, False, True),
        ("R5_D_full", True, True, True),
    ]:
        pred = run_deconfounded_selector(sc_feat, d4_frozen, obj_masks, sc_contrast, marg, m0, mp, allow_fallback=True)
        out[name] = score_pred(pred)

    out["SoftNMS_gauss"] = score_pred(run_soft_nms_selector(sc_feat, d4_frozen, "gaussian", 0.5))
    out["SoftNMS_linear"] = score_pred(run_soft_nms_selector(sc_feat, d4_frozen, "linear", 0.5))
    out["R5_D_no_fallback"] = score_pred(
        run_deconfounded_selector(sc_feat, d4_frozen, obj_masks, sc_contrast, True, True, True, allow_fallback=False)
    )

    _, _, _, om_r4_kp, ret_ps = assemble_steps_one_scene(
        sc, t1_om, sam_list, cache, r1_sc, r3_sc, r4_sc,
        r1_scores_sub, r4_scores_sub, keep_two_visit_parent=True,
    )
    if ret_ps:
        kp_feat = c2.extract_r4_features_one_scene(sc, om_r4_kp, t1_om, cache, sam_list)
        kp_masks = d3.predecode_masks(om_r4_kp, sorted(kp_feat["tracks"].keys()))
        pred_kp = run_deconfounded_selector(kp_feat, om_r4_kp, kp_masks, sc_contrast, True, True, True, allow_fallback=True)
        out["R4_keep_2v_parent"] = score_pred(om_r4_kp)
        out["R5_D_keep_2v_parent"] = score_pred(pred_kp)
    else:
        out["R4_keep_2v_parent"] = out["R4_split"]
        out["R5_D_keep_2v_parent"] = out["R5_D_full"]

    fixed_feat = extract_features_fixed_within_lookup(sc, t1_om, d4_frozen, sam_list, cache)
    pred_wfix = run_deconfounded_selector(fixed_feat, d4_frozen, obj_masks, sc_contrast, True, True, True, allow_fallback=True)
    out["R5_D_fixed_edge_lookup"] = score_pred(pred_wfix)
    return sc, len(ret_ps), out


def main():
    report = {"splits": {}, "zero_change_abstention": {}}

    for sp in ("varied", "kitchen"):
        tag = f"test_{sp}"
        scenes = json.loads((TEST_EXP / f"stageA/{tag}_scenes.json").read_text())
        print(f"\n================ {tag} ({len(scenes)} scenes) ================", flush=True)
        matcher = SceneMatcherCache(scenes)

        r1_all = json.loads((TEST_EXP / f"stageB/{tag}_r1_tracks.json").read_text())
        r3_all = json.loads((TEST_EXP / f"stageB/{tag}_r3_completions.json").read_text())
        r4_all = json.loads((TEST_EXP / f"stageB/{tag}_r4_subtracks.json").read_text())
        r1_scores = c2.load_scores(TEST_EXP / f"stageC1/{tag}_r1_r2_scores.jsonl")
        r4_scores = c2.load_scores(TEST_EXP / f"stageC1/{tag}_r4_scores.jsonl")
        r4_feats_all = pickle.load(open(TEST_EXP / f"stageC2/{tag}_r4_features.pkl", "rb"))
        contrast_all = pickle.load(open(TEST_EXP / f"preds/track_contrast_{tag}.pkl", "rb"))

        r1_by_sc = defaultdict(dict)
        for k, v in r1_scores.items():
            r1_by_sc[k.split("|", 1)[0]][k] = v
        r4_by_sc = defaultdict(dict)
        for k, v in r4_scores.items():
            r4_by_sc[k.split("|", 1)[0]][k] = v

        jobs = [
            (sc, tag, matcher.truth[sc], matcher.hw[sc],
             r1_all.get(sc, []), r3_all.get(sc, []), r4_all.get(sc, []),
             r1_by_sc[sc], r4_by_sc[sc], r4_feats_all[sc], contrast_all[sc])
            for sc in scenes
        ]
        arm_rows = defaultdict(dict)
        n_retained_parents_total = 0
        with ProcessPoolExecutor(max_workers=24) as ex:
            for sc, n_rp, res_dict in ex.map(_process_one_test_scene_exp2, jobs):
                n_retained_parents_total += n_rp
                for arm_k, rows in res_dict.items():
                    arm_rows[arm_k][sc] = rows

        # Parity assertions against paper Table 2
        ev_r5d = eval_records(arm_rows["R5_D_full"], matcher, scenes, False)
        ev_r5d_ty = eval_records(arm_rows["R5_D_full"], matcher, scenes, True)
        exp_sc = 40.79 if sp == "varied" else 31.95
        exp_ty = 28.29 if sp == "varied" else 22.83
        print(f"PARITY CHECK {tag}: R5_D Scene AP={ev_r5d['ap']:.2f}% (exp {exp_sc}), Type AP={ev_r5d_ty['ap']:.2f}% (exp {exp_ty}), kept_2v_parents={n_retained_parents_total}")
        assert abs(ev_r5d["ap"] - exp_sc) < 0.02, (tag, ev_r5d["ap"], exp_sc)
        assert abs(ev_r5d_ty["ap"] - exp_ty) < 0.02, (tag, ev_r5d_ty["ap"], exp_ty)

        t1_hits = eval_records(arm_rows["T1"], matcher, scenes, False)["hits_set"]
        sp_res = {"retained_two_visit_parents_count": n_retained_parents_total, "arms": {}, "paired_comparisons": {}}

        ordered_arms = [
            "B0", "T1", "R1_link", "R2_score", "R3_fill", "R4_split",
            "S_orig_fixed_nocontrast", "S_fixed_m0_only", "S_fixed_mp_only", "S_fixed_both_contrast",
            "S_marg_nocontrast", "S_marg_m0_only", "S_marg_mp_only", "R5_D_full",
            "SoftNMS_gauss", "SoftNMS_linear",
            "R4_keep_2v_parent", "R5_D_keep_2v_parent",
            "R5_D_no_fallback", "R5_D_fixed_edge_lookup",
        ]
        print(f"\n  {'Arm':26s} | {'ScAP':>6s} | {'TyAP':>6s} | {'Trk':>5s} | {'Hits':>4s} | {'G':>3s} | {'L':>3s} | {'FP':>4s}")
        for arm in ordered_arms:
            es = eval_records(arm_rows[arm], matcher, scenes, False)
            et = eval_records(arm_rows[arm], matcher, scenes, True)
            g = len(es["hits_set"] - t1_hits)
            l = len(t1_hits - es["hits_set"])
            sp_res["arms"][arm] = dict(
                scene_ap=round(es["ap"], 4),
                type_ap=round(et["ap"], 4),
                tracks=es["n_tracks"],
                hits=es["hits"],
                gained_vs_t1=g,
                lost_vs_t1=l,
                fp=es["fp"],
                unchanged_preds=es["unchanged_preds"],
                unchanged_nonempty=es["unchanged_nonempty"],
            )
            print(f"  {arm:26s} | {es['ap']:6.2f} | {et['ap']:6.2f} | {es['n_tracks']:5d} | {es['hits']:4d} | {g:3d} | {l:3d} | {es['fp']:4d}")

        # Key paired bootstrap comparisons
        pairs = [
            ("R5_D_full", "S_orig_fixed_nocontrast", "Full vs R5_orig (combined)"),
            ("S_marg_nocontrast", "S_orig_fixed_nocontrast", "Isolated: Marginal area only (no contrast)"),
            ("S_fixed_m0_only", "S_orig_fixed_nocontrast", "Isolated: m^0 selection contrast only (fixed area)"),
            ("S_fixed_mp_only", "S_orig_fixed_nocontrast", "Isolated: m_p post-rescoring only (fixed area)"),
            ("S_marg_m0_only", "S_marg_nocontrast", "Isolated: +m^0 on marginal area"),
            ("S_marg_mp_only", "S_marg_nocontrast", "Isolated: +m_p on marginal area"),
            ("R5_D_full", "S_marg_m0_only", "Isolated: +m_p on (marginal area + m^0)"),
            ("R5_D_full", "S_marg_nocontrast", "Both contrasts (m^0 + m_p) holding marginal area fixed"),
            ("R5_D_full", "SoftNMS_gauss", "Conflict-aware selector vs Gaussian Soft-NMS"),
            ("R5_D_keep_2v_parent", "R5_D_full", "Retain 2-visit parent on split vs R5_D"),
            ("R5_D_keep_2v_parent", "T1", "Retain 2-visit parent on split vs T1"),
            ("R5_D_fixed_edge_lookup", "R5_D_full", "Fixed within_edges lookup vs frozen R5_D"),
            ("R5_D_no_fallback", "R5_D_full", "No mandatory fallback vs R5_D"),
        ]
        print("\n  --- Paired Bootstrap Comparisons (2000 draws, seed 2026) ---")
        for a, b, desc in pairs:
            cs = paired_boot_delta(arm_rows[a], arm_rows[b], matcher, scenes, False)
            ct = paired_boot_delta(arm_rows[a], arm_rows[b], matcher, scenes, True)
            sp_res["paired_comparisons"][f"{a}_minus_{b}"] = dict(desc=desc, scene_ap=cs, type_ap=ct)
            print(f"  {desc:56s} | ScAP {cs['delta']:+6.2f} {cs['ci95']} | TyAP {ct['delta']:+6.2f} {ct['ci95']}")

        # Zero-change abstention threshold sweep on SD-V test (for diagnostic transparency; also test val-fixed tau)
        if sp == "varied":
            print("\n  --- Zero-Change Scene Abstention Threshold Sweep on SD-V Test (150 scenes, 8 unchanged) ---")
            ab_rows = []
            for tau in [0.0, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
                filt_rows = {}
                for sc in scenes:
                    rs = arm_rows["R5_D_no_fallback"][sc]
                    max_s = max((r["score"] for r in rs), default=0.0)
                    filt_rows[sc] = [] if max_s < tau else rs
                es = eval_records(filt_rows, matcher, scenes, False)
                ab_rows.append(dict(
                    tau_scene=tau,
                    scene_ap=round(es["ap"], 4),
                    hits=es["hits"],
                    fp=es["fp"],
                    unchanged_nonempty=es["unchanged_nonempty"],
                    unchanged_preds=es["unchanged_preds"],
                ))
                print(f"    tau={tau:4.2f} | ScAP={es['ap']:6.2f}% | Hits={es['hits']:3d} | FP={es['fp']:3d} | unchanged_nonempty={es['unchanged_nonempty']}/8 (preds={es['unchanged_preds']})")
            report["zero_change_abstention"]["test_varied"] = ab_rows

        report["splits"][tag] = sp_res

    out_path = OUT_DIR / "exp2_stage2_ablations.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
