#!/usr/bin/env python3
"""Stage D3 (CPU-only, ZERO GT):
  1. --mode verify_val: Reproduce historical R4, R5_orig (R4+S), and R5-D on dev10 (10) & val/kitchen55 (55)
     using our exact Stage C2 + Stage D3 functions, verifying 0.0 drift in masks/IDs/scores AND
     replaying official AP/IoU (dev10: D=62.07% / px=41.36%, kitchen55: D=37.76% / px=19.94%).
  2. --mode freeze_test: Freeze ONLY the 2 pre-registered test arms (R5_orig and R5-D) on
     test/varied (150) & test/kitchen (100) BEFORE any test GT access or evaluation, with full
     SHA256 manifests and hard structural invariants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from stageC2_assemble_r4_and_features import (  # noqa: E402
    assemble_r4_one_scene,
    decode_mask,
    extract_r4_features_one_scene,
    load_scores,
)

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
FRAMES_ROOT = SCENEDIFF_OFFICIAL / "cache/scenediff_frames"
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
DEV10_JSON = SCENEDIFF_OFFICIAL / "repos/STILL/data/dev_scenes.json"

# Locked S constants (from scenediff_innov2_selection_reid_r5_r6/PLAN.md §3)
S_U_NULL = 0.09
S_CONFLICT_GAMMA = 0.65
S_AREA_BETA = 3.0
S_PX_UNION_CAP = 0.28
S_PX_OVERRIDE_MULT = 2.0

# Locked R5-D / C_nobg constants (from scenediff_innov2_r5_refine_4b/PLAN.md & PLAN_D_EXPLORATORY.md)
BETA_MULT = 0.60
MULT_LO = 0.55
MULT_HI = 1.45
NULL_RESCUE_DELTA = 0.15
NULL_RESCUE_MIN_SR4 = 0.005

C_AREA_WEIGHT = 4.0
C_TAU_BASE = 0.09
C_LAMBDA_PX = 1.5
C_NEG_DELTA_CUT = -0.10
C_NEG_PROTECT_U = 0.22


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_and_hash_atomic(pred: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pred, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return sha256_file(path)


def clone_obj_entry(obj_dict: dict) -> dict:
    out = {}
    for vk in ("video_1", "video_2"):
        if vk in obj_dict and obj_dict[vk]:
            out[vk] = {}
            for fk, ent in obj_dict[vk].items():
                out[vk][fk] = {
                    "mask": dict(ent["mask"]) if isinstance(ent["mask"], dict) else ent["mask"].copy(),
                    "mask_size": int(ent["mask_size"]),
                    "cost": float(ent["cost"]),
                }
    return out


def compute_frame_unions(pred_dict: dict):
    unions = {"video_1": {}, "video_2": {}}
    for oid, val in pred_dict.items():
        if not isinstance(oid, int):
            continue
        for vk in ("video_1", "video_2"):
            for fk, ent in val.get(vk, {}).items():
                f = int(fk)
                m = decode_mask(ent["mask"])
                if f not in unions[vk]:
                    unions[vk][f] = m.copy()
                else:
                    unions[vk][f] |= m
    return unions


def assert_unions_identical(u_a: dict, u_b: dict, label: str):
    for vk in ("video_1", "video_2"):
        assert set(u_a[vk].keys()) == set(u_b[vk].keys()), f"{label} frame key mismatch on {vk}"
        for f in u_a[vk].keys():
            if not np.array_equal(u_a[vk][f], u_b[vk][f]):
                diff = int(np.logical_xor(u_a[vk][f], u_b[vk][f]).sum())
                raise AssertionError(f"{label} pixel union mismatch on {vk}[{f}]: diff_px={diff}")


def count_sides(pred: dict):
    v1 = v2 = both = masks = 0
    for oid, val in pred.items():
        if not isinstance(oid, int):
            continue
        f1 = val.get("video_1", {})
        f2 = val.get("video_2", {})
        masks += len(f1) + len(f2)
        if f1 and f2:
            both += 1
        elif f1:
            v1 += 1
        elif f2:
            v2 += 1
    return {"total": v1 + v2 + both, "v1_only": v1, "v2_only": v2, "cross_side": both, "frame_masks": masks}


def predecode_masks(d4: dict, all_oids: list[int]) -> dict[int, dict[tuple[str, int], np.ndarray]]:
    obj_masks = {}
    for oid in all_oids:
        om = {}
        for vk in ("video_1", "video_2"):
            for fk, ent in d4[oid].get(vk, {}).items():
                om[(vk, int(fk))] = decode_mask(ent["mask"])
        obj_masks[oid] = om
    return obj_masks


def run_S_competitive(sc_feat: dict, d4: dict, obj_masks: dict | None = None):
    """Exact locked original R5 (R4+S) competitive selection."""
    H, W = int(d4["H"]), int(d4["W"])
    n1, n2 = int(sc_feat["n1"]), int(sc_feat["n2"])
    n_tot_frames = max(n1 + n2, 1)
    n_r0 = int(sc_feat["n_r0"])
    b_cand = int(np.clip(round(1.15 * n_r0 + 2), 4, 16))
    tracks = sc_feat["tracks"]
    conflicts = sc_feat["conflicts"]
    all_oids = sorted(tracks.keys())
    if obj_masks is None:
        obj_masks = predecode_masks(d4, all_oids)

    drop_reasons = {}
    pool = []
    for oid in all_oids:
        if tracks[oid]["null_reject"]:
            drop_reasons[oid] = "null_reject_floor"
        else:
            pool.append(oid)

    selected = []
    cur_union = {}
    cur_union_px = 0
    px_denom = float(n_tot_frames * H * W)
    skipped_px_cap = []

    while pool and len(selected) < b_cand:
        best_oid = None
        best_key = None
        best_u_eff = -1.0
        for oid in pool:
            tr = tracks[oid]
            max_conf = 0.0
            for sid in selected:
                cval = conflicts.get((oid, sid), 0.0)
                if cval > max_conf:
                    max_conf = cval
            u_eff = float(tr["u_raw"]) * (1.0 - S_CONFLICT_GAMMA * max_conf)
            eff_score = u_eff / (1.0 + S_AREA_BETA * float(tr["a_mean"]))
            key = (eff_score, u_eff, float(tr["s_r4"]), -oid)
            if best_key is None or key > best_key:
                best_key, best_oid, best_u_eff = key, oid, u_eff

        if best_oid is None or best_u_eff < S_U_NULL:
            for rem in pool:
                drop_reasons[rem] = "below_u_null_after_competition"
            pool = []
            break

        add_px = 0
        for key_f, m in obj_masks[best_oid].items():
            add_px += int(np.logical_and(m, ~cur_union[key_f]).sum()) if key_f in cur_union else int(m.sum())
        new_union_frac = float(cur_union_px + add_px) / px_denom
        if new_union_frac > S_PX_UNION_CAP and best_u_eff < S_PX_OVERRIDE_MULT * S_U_NULL:
            drop_reasons[best_oid] = "px_union_budget_exceeded"
            skipped_px_cap.append(best_oid)
            pool.remove(best_oid)
            continue

        selected.append(best_oid)
        pool.remove(best_oid)
        for key_f, m in obj_masks[best_oid].items():
            if key_f in cur_union:
                cur_union_px += int(np.logical_and(m, ~cur_union[key_f]).sum())
                cur_union[key_f] = cur_union[key_f] | m
            else:
                cur_union_px += int(m.sum())
                cur_union[key_f] = m.copy()

    for rem in pool:
        drop_reasons[rem] = "scene_candidate_cap"

    fallback_used = False
    if not selected and all_oids:
        fb = max(all_oids, key=lambda oid: (tracks[oid]["u_raw"], tracks[oid]["s_r4"], -oid))
        selected = [fb]
        drop_reasons.pop(fb, None)
        fallback_used = True

    return sorted(selected), drop_reasons, {
        "n_r0": n_r0,
        "b_cand": b_cand,
        "n_r4": len(all_oids),
        "n_kept": len(selected),
        "fallback_single_kept": fallback_used,
        "final_union_frac": round(float(cur_union_px) / px_denom, 6),
    }


def compute_track_contrast(sc_s1: dict, vlm_scores: dict[str, dict]) -> tuple[dict[int, dict], dict]:
    """Exact locked dual-channel object-vs-background & constant-baseline contrast on identical valid set."""
    track_dino = sc_s1["track_dino"]
    rep_meta = sc_s1["rep_meta_by_oid"]
    out = {}
    cov = Counter()

    for oid in sorted(track_dino.keys()):
        td = track_dino[oid]
        dino_valid = bool(td["dino_ring_valid"])
        if dino_valid:
            d_obj = float(td["d_obj"])
            d_ring = float(td["d_ring"])
            delta_dino_bg = float(td["delta_dino"])
            delta_dino_nobg = max(-1.0, min(1.0, (d_obj - 0.25) / 0.75))
        else:
            d_obj = float(td["d_obj"]) if td["d_obj"] is not None else None
            d_ring = None
            delta_dino_bg = 0.0
            delta_dino_nobg = 0.0

        reps = rep_meta.get(oid, [])
        paired_ws, paired_bg, paired_nobg, paired_pobj, paired_pbg = [], [], [], [], []
        for rm in reps:
            if rm.get("obj_vlm_valid") and rm.get("bg_vlm_valid"):
                ro = vlm_scores.get(rm["qid_obj"])
                rb = vlm_scores.get(rm["qid_bg"])
                if ro is not None and rb is not None:
                    po = float(ro["p"][1])
                    pb = float(rb["p"][1])
                    w = max(float(rm.get("obj_vis", 0.5)) * float(rm.get("bg_vis", 0.5)), 0.05)
                    paired_ws.append(w)
                    paired_pobj.append(po)
                    paired_pbg.append(pb)
                    paired_bg.append(po - pb)
                    paired_nobg.append(po - 0.50)

        vlm_valid = len(paired_ws) > 0
        if vlm_valid:
            wsum = sum(paired_ws)
            p_obj_m = sum(w * x for w, x in zip(paired_ws, paired_pobj)) / wsum
            p_bg_m = sum(w * x for w, x in zip(paired_ws, paired_pbg)) / wsum
            delta_vlm_bg = sum(w * x for w, x in zip(paired_ws, paired_bg)) / wsum
            delta_vlm_nobg = sum(w * x for w, x in zip(paired_ws, paired_nobg)) / wsum
        else:
            p_obj_m = None
            p_bg_m = None
            delta_vlm_bg = 0.0
            delta_vlm_nobg = 0.0

        if dino_valid and vlm_valid:
            delta_comb_bg = 0.5 * delta_dino_bg + 0.5 * delta_vlm_bg
            delta_comb_nobg = 0.5 * delta_dino_nobg + 0.5 * delta_vlm_nobg
            ev_mode = "both"
        elif dino_valid:
            delta_comb_bg = delta_dino_bg
            delta_comb_nobg = delta_dino_nobg
            ev_mode = "dino_only"
        elif vlm_valid:
            delta_comb_bg = delta_vlm_bg
            delta_comb_nobg = delta_vlm_nobg
            ev_mode = "vlm_only"
        else:
            delta_comb_bg = 0.0
            delta_comb_nobg = 0.0
            ev_mode = "fallback_neutral"

        cov[ev_mode] += 1
        has_ev = ev_mode != "fallback_neutral"
        mult_bg = float(np.clip(math.exp(BETA_MULT * delta_comb_bg), MULT_LO, MULT_HI)) if has_ev else 1.0
        mult_nobg = float(np.clip(math.exp(BETA_MULT * delta_comb_nobg), MULT_LO, MULT_HI)) if has_ev else 1.0

        out[oid] = {
            "ev_mode": ev_mode,
            "has_ev": has_ev,
            "dino_valid": dino_valid,
            "vlm_valid": vlm_valid,
            "d_obj": d_obj,
            "d_ring": d_ring,
            "p_obj_m": round(p_obj_m, 5) if p_obj_m is not None else None,
            "p_bg_m": round(p_bg_m, 5) if p_bg_m is not None else None,
            "delta_dino_bg": round(delta_dino_bg, 6),
            "delta_vlm_bg": round(delta_vlm_bg, 6),
            "delta_comb_bg": round(delta_comb_bg, 6),
            "mult_bg": round(mult_bg, 6),
            "delta_dino_nobg": round(delta_dino_nobg, 6),
            "delta_vlm_nobg": round(delta_vlm_nobg, 6),
            "delta_comb_nobg": round(delta_comb_nobg, 6),
            "mult_nobg": round(mult_nobg, 6),
        }
    return out, dict(cov)


def build_eligible_pool(tracks: dict, contrast: dict, use_bg: bool):
    pool, rescued, rejected_null = [], [], []
    d_key = "delta_comb_bg" if use_bg else "delta_comb_nobg"
    for oid in sorted(tracks.keys()):
        tr = tracks[oid]
        ct = contrast[oid]
        if not tr["null_reject"]:
            pool.append(oid)
        else:
            if ct["has_ev"] and float(ct[d_key]) >= NULL_RESCUE_DELTA and float(tr["s_r4"]) >= NULL_RESCUE_MIN_SR4:
                pool.append(oid)
                rescued.append(oid)
            else:
                rejected_null.append(oid)
    return pool, rescued, rejected_null


def run_step_C_adaptive_px(sc_feat: dict, d4: dict, obj_masks: dict, contrast: dict, use_bg: bool):
    """Exact locked Step C adaptive marginal-pixel-cost selection (C_nobg when use_bg=False)."""
    H, W = int(d4["H"]), int(d4["W"])
    hw = float(H * W)
    n1, n2 = int(sc_feat["n1"]), int(sc_feat["n2"])
    px_denom = float(max(n1 + n2, 1) * H * W)
    n_r0 = int(sc_feat["n_r0"])
    b_cand = int(np.clip(round(1.15 * n_r0 + 2), 4, 16))
    tracks = sc_feat["tracks"]
    conflicts = sc_feat["conflicts"]
    all_oids = sorted(tracks.keys())
    m_key = "mult_bg" if use_bg else "mult_nobg"
    d_key = "delta_comb_bg" if use_bg else "delta_comb_nobg"

    pool, rescued, rejected_null = build_eligible_pool(tracks, contrast, use_bg)
    drop_reasons = {oid: "null_reject_floor" for oid in rejected_null}

    selected = []
    selected_u_eff = {}
    cur_union = {}
    cur_union_px = 0

    rem = list(pool)
    while rem and len(selected) < b_cand:
        best_oid, best_key, best_meta = None, None, None
        to_prune_now = []
        for oid in rem:
            tr = tracks[oid]
            ct = contrast[oid]
            u_b = float(tr["u_raw"]) * float(ct[m_key])
            max_c = max((conflicts.get((oid, sid), 0.0) for sid in selected), default=0.0)
            u_eff = u_b * (1.0 - S_CONFLICT_GAMMA * max_c)

            add_px = 0
            for kf, m in obj_masks[oid].items():
                add_px += int(np.logical_and(m, ~cur_union[kf]).sum()) if kf in cur_union else int(m.sum())
            len_i = max(len(obj_masks[oid]), 1)
            delta_a = float(add_px) / (float(len_i) * hw)

            if ct["has_ev"] and float(ct[d_key]) < C_NEG_DELTA_CUT and u_eff < C_NEG_PROTECT_U:
                to_prune_now.append((oid, "neg_contrast_suppressed"))
                continue

            tau_req = C_TAU_BASE + C_LAMBDA_PX * delta_a
            if u_eff < tau_req:
                to_prune_now.append((oid, "below_marginal_px_gate"))
                continue

            new_union_frac = float(cur_union_px + add_px) / px_denom
            if new_union_frac > S_PX_UNION_CAP and u_eff < S_PX_OVERRIDE_MULT * S_U_NULL:
                to_prune_now.append((oid, "px_union_budget_exceeded"))
                continue

            priority = u_eff / (1.0 + C_AREA_WEIGHT * delta_a)
            key = (priority, u_eff, float(tr["s_r4"]) * float(ct[m_key]), -oid)
            if best_key is None or key > best_key:
                best_key, best_oid, best_meta = key, oid, (u_eff, delta_a, add_px)

        for oid_p, rsn in to_prune_now:
            drop_reasons[oid_p] = rsn
            rem.remove(oid_p)

        if best_oid is None:
            break

        u_eff_w, _, _ = best_meta
        selected.append(best_oid)
        selected_u_eff[best_oid] = float(u_eff_w)
        rem.remove(best_oid)
        for kf, m in obj_masks[best_oid].items():
            if kf in cur_union:
                cur_union_px += int(np.logical_and(m, ~cur_union[kf]).sum())
                cur_union[kf] = cur_union[kf] | m
            else:
                cur_union_px += int(m.sum())
                cur_union[kf] = m.copy()

    for oid_r in rem:
        drop_reasons[oid_r] = "scene_candidate_cap"

    fallback = False
    if not selected and all_oids:
        fb = max(all_oids, key=lambda oid: (float(tracks[oid]["u_raw"]) * float(contrast[oid][m_key]), -oid))
        selected = [fb]
        selected_u_eff[fb] = float(tracks[fb]["u_raw"]) * float(contrast[fb][m_key])
        drop_reasons.pop(fb, None)
        fallback = True

    return sorted(selected), selected_u_eff, drop_reasons, {
        "n_rescued_into_pool": len(rescued),
        "n_rescued_kept": len(set(rescued) & set(selected)),
        "fallback_single_kept": fallback,
        "final_union_frac": round(float(cur_union_px) / px_denom, 6),
    }


def build_subset_pred_with_mult(d4: dict, kept_oids: list[int], mult_by_oid: dict[int, float] | None):
    out = {"H": int(d4["H"]), "W": int(d4["W"])}
    new_to_orig = {}
    for new_oid, orig_oid in enumerate(sorted(kept_oids)):
        ent = clone_obj_entry(d4[orig_oid])
        if mult_by_oid is not None:
            mval = float(mult_by_oid[orig_oid])
            for vk in ("video_1", "video_2"):
                if vk in ent:
                    for fk in ent[vk]:
                        ent[vk][fk]["cost"] = float(ent[vk][fk]["cost"]) * mval
        out[new_oid] = ent
        new_to_orig[new_oid] = int(orig_oid)
    return out, new_to_orig


def validate_pred_structure(pred: dict, label: str) -> dict:
    """Assert consecutive 0..K-1 IDs, closed valid RLE masks matching H/W, finite non-negative costs."""
    assert "H" in pred and "W" in pred, f"{label}: missing H/W"
    H, W = int(pred["H"]), int(pred["W"])
    oids = sorted(k for k in pred.keys() if k not in ("H", "W"))
    assert oids == list(range(len(oids))), f"{label}: non-consecutive IDs {oids[:10]}"
    min_c, max_c, n_masks = float("inf"), float("-inf"), 0
    for oid in oids:
        ov = pred[oid]
        has_any = False
        for vk in ("video_1", "video_2"):
            for fk, ent in ov.get(vk, {}).items():
                has_any = True
                n_masks += 1
                c = float(ent["cost"])
                assert math.isfinite(c) and c >= 0.0, f"{label} o{oid} {vk}[{fk}]: bad cost {c}"
                min_c = min(min_c, c)
                max_c = max(max_c, c)
                m = decode_mask(ent["mask"])
                assert m.shape == (H, W), f"{label} o{oid} {vk}[{fk}]: shape {m.shape} != {(H, W)}"
                msz = int(m.sum())
                assert msz > 0 and msz == int(ent["mask_size"]), f"{label} o{oid} {vk}[{fk}]: mask_size {msz} vs {ent['mask_size']}"
        assert has_any, f"{label} o{oid}: empty track"
    return {
        "n_objs": len(oids),
        "n_masks": n_masks,
        "min_cost": round(min_c, 8) if n_masks else None,
        "max_cost": round(max_c, 8) if n_masks else None,
    }


def compare_preds_exact(pred_a: dict, pred_b: dict, label: str) -> float:
    """Assert exact same keys/masks and return max_abs_cost_diff."""
    assert int(pred_a["H"]) == int(pred_b["H"]) and int(pred_a["W"]) == int(pred_b["W"]), f"{label}: HW mismatch"
    ka = sorted(k for k in pred_a if k not in ("H", "W"))
    kb = sorted(k for k in pred_b if k not in ("H", "W"))
    assert ka == kb, f"{label}: oid mismatch {len(ka)} vs {len(kb)}"
    max_diff = 0.0
    for oid in ka:
        for vk in ("video_1", "video_2"):
            fa = pred_a[oid].get(vk, {})
            fb = pred_b[oid].get(vk, {})
            assert set(int(x) for x in fa.keys()) == set(int(x) for x in fb.keys()), f"{label} o{oid} {vk} frames mismatch"
            for fk in fa:
                ea = fa[fk]
                eb = fb[fk] if fk in fb else fb[int(fk)]
                ma = decode_mask(ea["mask"])
                mb = decode_mask(eb["mask"])
                assert np.array_equal(ma, mb), f"{label} o{oid} {vk}[{fk}] mask mismatch"
                max_diff = max(max_diff, abs(float(ea["cost"]) - float(eb["cost"])))
    return max_diff


def run_verify_val(out_dir: Path):
    """Stage 0A: Verify bit-exact val reproduction of R4, R5_orig, and R5-D across dev10 + val/kitchen55."""
    t0 = time.time()
    R4_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_recovery_r1_r4")
    R5_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_selection_reid_r5_r6")
    R5REF_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_r5_refine_4b")
    STAGEA_VAL = Path("/data3/pengrui/scenediff_innov2_recovery_r1_r4_cache/scene_cache")
    S1_VAL = Path("/data3/pengrui/scenediff_innov2_r5_refine_4b_cache/stage1_scene_contrast")
    T1_VAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov1_track_reliability_zs/outputs/preds/T1")

    sys.path.insert(0, str(R5REF_EXP / "scripts"))
    from stage4_eval_and_bootstrap_r5_refine import collect_per_scene_records_with_px  # noqa: E402
    from eval_b1 import compute_ap_from_pairs  # noqa: E402

    dev10 = json.loads(DEV10_JSON.read_text())
    val_kitchen = sorted(json.loads((RAW_ROOT / "splits/val_split.json").read_text())["kitchen"])

    expected = {
        "dev10": {"no_cls": 0.6207, "px_im_iou": 0.4136},
        "kitchen": {"no_cls": 0.3776, "px_im_iou": 0.1994},
    }

    report = {}
    for sp, t1_sub, scenes in (("dev10", "varied", dev10), ("kitchen", "kitchen", val_kitchen)):
        r1_by_sc = json.loads((R4_EXP / f"outputs/proposals/{sp}_r1_tracks.json").read_text())
        r3_by_sc = json.loads((R4_EXP / f"outputs/proposals/{sp}_r3_completions.json").read_text())
        r4_by_sc = json.loads((R4_EXP / f"outputs/proposals/{sp}_r4_subtracks.json").read_text())
        r1_scores = load_scores(R4_EXP / f"outputs/scores/{sp}_r1_r2_scores.jsonl")
        r4_scores = load_scores(R4_EXP / f"outputs/scores/{sp}_r4_scores.jsonl")
        vlm_contrast_scores = load_scores(R5REF_EXP / f"outputs/stage2/qwen4b_{sp}_contrast_scores.jsonl")

        max_d_r4 = max_d_r5 = max_d_r5d = 0.0
        tmp_d_dir = out_dir / f"val_replay_R5D_{sp}"
        for sc in scenes:
            t1_om = pickle.load(open(T1_VAL / t1_sub / sc / "object_masks.pkl", "rb"))
            sam_list = pickle.load(open(FRAMES_ROOT / sc / "sam_masks.pkl", "rb"))
            cache = pickle.load(open(STAGEA_VAL / f"{sc}.pkl", "rb"))
            sc_s1 = pickle.load(open(S1_VAL / sp / f"{sc}.pkl", "rb"))

            # 1) Rebuild R4 & verify vs historical R4
            om_r4, _ = assemble_r4_one_scene(
                sc, t1_om, sam_list, cache,
                r1_by_sc.get(sc, []), r3_by_sc.get(sc, []), r4_by_sc.get(sc, []),
                r1_scores, r4_scores,
            )
            hist_r4 = pickle.load(open(R4_EXP / f"outputs/preds/R4/{sp}/{sc}/object_masks.pkl", "rb"))
            max_d_r4 = max(max_d_r4, compare_preds_exact(om_r4, hist_r4, f"val_R4 {sp}/{sc}"))

            # 2) Extract R4 features & rebuild R5_orig (R4+S) -> verify vs historical R4+S
            sc_feat = extract_r4_features_one_scene(sc, om_r4, t1_om, cache, sam_list)
            all_oids = sorted(sc_feat["tracks"].keys())
            obj_masks = predecode_masks(om_r4, all_oids)
            kept_r5, _, _ = run_S_competitive(sc_feat, om_r4, obj_masks)
            pred_r5, _ = build_subset_pred_with_mult(om_r4, kept_r5, None)
            hist_r5 = pickle.load(open(R5_EXP / f"outputs/preds/R4+S/{sp}/{sc}/object_masks.pkl", "rb"))
            max_d_r5 = max(max_d_r5, compare_preds_exact(pred_r5, hist_r5, f"val_R5orig {sp}/{sc}"))

            # 3) Compute contrast & rebuild R5-D -> verify vs historical exploratory D
            contrast, _ = compute_track_contrast(sc_s1, vlm_contrast_scores)
            kept_cnobg, _, _, _ = run_step_C_adaptive_px(sc_feat, om_r4, obj_masks, contrast, use_bg=False)
            mult_bg = {oid: contrast[oid]["mult_bg"] for oid in all_oids}
            pred_d, _ = build_subset_pred_with_mult(om_r4, kept_cnobg, mult_bg)
            hist_d = pickle.load(open(R5REF_EXP / f"outputs/exploratory_D/preds/D/{sp}/{sc}/object_masks.pkl", "rb"))
            max_d_r5d = max(max_d_r5d, compare_preds_exact(pred_d, hist_d, f"val_R5D {sp}/{sc}"))
            save_and_hash_atomic(pred_d, tmp_d_dir / sc / "object_masks.pkl")

        # Replay official AP & px/im IoU on our rebuilt R5-D
        rec = collect_per_scene_records_with_px(tmp_d_dir, scenes)
        gt_o = sum(rec[s]["gt_objects"] for s in scenes)
        ap_nc = compute_ap_from_pairs([(c, y) for s in scenes for _, c, y in rec[s]["obj_no_cls"]], gt_o)
        tp = sum(rec[s]["px_tp"] for s in scenes)
        fp = sum(rec[s]["px_fp"] for s in scenes)
        fn = sum(rec[s]["px_fn"] for s in scenes)
        px_iou = float(tp) / float(max(tp + fp + fn, 1))
        assert max_d_r4 == 0.0 and max_d_r5 == 0.0 and max_d_r5d == 0.0, (
            f"Non-zero val drift on {sp}: r4={max_d_r4}, r5={max_d_r5}, d={max_d_r5d}"
        )
        assert abs(ap_nc - expected[sp]["no_cls"]) <= 1e-4, f"AP mismatch {sp}: {ap_nc} vs {expected[sp]['no_cls']}"
        assert abs(px_iou - expected[sp]["px_im_iou"]) <= 1e-4, f"px mismatch {sp}: {px_iou} vs {expected[sp]['px_im_iou']}"

        report[sp] = {
            "n_scenes": len(scenes),
            "max_abs_diff_R4_vs_hist": max_d_r4,
            "max_abs_diff_R5_orig_vs_hist": max_d_r5,
            "max_abs_diff_R5_D_vs_hist": max_d_r5d,
            "replayed_R5_D_obj_sc_ap_no_cls": round(ap_nc, 4),
            "expected_R5_D_obj_sc_ap_no_cls": expected[sp]["no_cls"],
            "replayed_R5_D_px_im_iou": round(px_iou, 4),
            "expected_R5_D_px_im_iou": expected[sp]["px_im_iou"],
            "exact_bit_match": True,
        }

    out_p = out_dir / "stage0A_val_cache_parity.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"wall_sec": round(time.time() - t0, 2), "splits": report}, indent=2))
    print(f"[STAGE 0A VAL PARITY PASSED] in {time.time()-t0:.2f}s -> {out_p}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


def run_freeze_test(
    exp_dir: Path,
    cache_dir: Path,
    splits_cfg: list[tuple[str, Path]],
):
    """Freeze ONLY R5_orig (R4+S) and R5-D on test splits BEFORE any GT access or evaluation."""
    t0 = time.time()
    preds_root = exp_dir / "outputs/preds"
    full_audit = {}

    for sp, scenes_json in splits_cfg:
        scenes = json.loads(scenes_json.read_text())
        feats_by_sc = pickle.load(open(exp_dir / f"outputs/stageC2/{sp}_r4_features.pkl", "rb"))
        vlm_scores = load_scores(exp_dir / f"outputs/stageD2/qwen4b_{sp}_contrast_scores.jsonl")
        r4_dir = cache_dir / "r4_intermediate" / sp
        s1_dir = cache_dir / "stageD1_contrast" / sp

        arm_shas = {"R5_orig": {}, "R5_D": {}}
        arm_totals = {
            a: {"total": 0, "v1_only": 0, "v2_only": 0, "cross_side": 0, "frame_masks": 0}
            for a in ("R5_orig", "R5_D")
        }
        cov_tot = Counter()
        r5_drop_reasons = Counter()
        d_drop_reasons = Counter()
        d_rescued_pool = d_rescued_kept = 0
        scenes_diff_vs_orig = 0
        fallback_r5 = fallback_d = 0
        max_cost_formula_err = 0.0
        min_cost_d, max_cost_d = float("inf"), float("-inf")
        delta_bg_vals, delta_nobg_vals, mult_bg_vals = [], [], []
        bg_q_all = bg_q_kept = obj_q_all = obj_q_kept = 0
        track_contrast_all = {}
        new_to_orig_maps = {"R5_orig": {}, "R5_D": {}}

        for sc in scenes:
            d4 = pickle.load(open(r4_dir / sc / "object_masks.pkl", "rb"))
            sc_feat = feats_by_sc[sc]
            sc_s1 = pickle.load(open(s1_dir / f"{sc}.pkl", "rb"))
            all_oids = sorted(sc_feat["tracks"].keys())
            obj_masks = predecode_masks(d4, all_oids)

            # 1) Pre-registered single intermediate control: original R5-4B (R4+S)
            kept_r5, dr_r5, st_r5 = run_S_competitive(sc_feat, d4, obj_masks)
            r5_drop_reasons.update(dr_r5.values())
            if st_r5["fallback_single_kept"]:
                fallback_r5 += 1
            pred_r5, map_r5 = build_subset_pred_with_mult(d4, kept_r5, None)
            validate_pred_structure(pred_r5, f"R5_orig {sp}/{sc}")

            # 2) ONLY main method: R5-D (C_nobg candidate selection on full R4 + R4_orig_cost * m_bg)
            contrast, sc_cov = compute_track_contrast(sc_s1, vlm_scores)
            track_contrast_all[sc] = contrast
            cov_tot.update(sc_cov)
            for oid in all_oids:
                if contrast[oid]["has_ev"]:
                    delta_bg_vals.append(contrast[oid]["delta_comb_bg"])
                    delta_nobg_vals.append(contrast[oid]["delta_comb_nobg"])
                mult_bg_vals.append(contrast[oid]["mult_bg"])

            kept_cnobg, _, dr_d, st_d = run_step_C_adaptive_px(sc_feat, d4, obj_masks, contrast, use_bg=False)
            d_drop_reasons.update(dr_d.values())
            d_rescued_pool += st_d["n_rescued_into_pool"]
            d_rescued_kept += st_d["n_rescued_kept"]
            if st_d["fallback_single_kept"]:
                fallback_d += 1
            if set(kept_cnobg) != set(kept_r5):
                scenes_diff_vs_orig += 1

            mult_bg = {oid: contrast[oid]["mult_bg"] for oid in all_oids}
            # Build C_nobg reference in-memory to assert bit-exact mask/ID/pixel-union identity with R5-D
            pred_cnobg_ref, map_cnobg = build_subset_pred_with_mult(d4, kept_cnobg, None)
            pred_d, map_d = build_subset_pred_with_mult(d4, kept_cnobg, mult_bg)
            assert map_d == map_cnobg, f"R5-D ID mapping mismatch vs C_nobg on {sc}"
            assert_unions_identical(compute_frame_unions(pred_d), compute_frame_unions(pred_cnobg_ref), f"R5-D vs C_nobg {sc}")
            v_d = validate_pred_structure(pred_d, f"R5_D {sp}/{sc}")
            if v_d["min_cost"] is not None:
                min_cost_d = min(min_cost_d, v_d["min_cost"])
                max_cost_d = max(max_cost_d, v_d["max_cost"])

            # Verify exact frame cost formula: R5-D cost == R4_orig_cost * m_bg (with fallback m_bg == 1.0)
            for new_oid, orig_oid in map_d.items():
                expected_m = float(mult_bg[orig_oid])
                if not contrast[orig_oid]["has_ev"]:
                    assert expected_m == 1.0, f"Neutral fallback violated on {sc} o{orig_oid}: {expected_m}"
                for vk in ("video_1", "video_2"):
                    for fk, ent_d in pred_d[new_oid].get(vk, {}).items():
                        c_r4 = float(d4[orig_oid][vk][fk]["cost"])
                        err = abs(float(ent_d["cost"]) - c_r4 * expected_m)
                        max_cost_formula_err = max(max_cost_formula_err, err)
                        assert err <= 1e-12, f"Cost formula mismatch {sc} o{orig_oid} {vk}[{fk}]: err={err}"

            # Query count accounting (read-only)
            kept_set = set(kept_cnobg)
            bg_q_all += len(sc_s1["queries_bg"])
            obj_q_all += len(sc_s1["queries_obj"])
            bg_q_kept += sum(1 for q in sc_s1["queries_bg"] if int(q["oid"]) in kept_set)
            obj_q_kept += sum(1 for q in sc_s1["queries_obj"] if int(q["oid"]) in kept_set)

            # Save frozen predictions & SHA256
            arm_shas["R5_orig"][sc] = save_and_hash_atomic(pred_r5, preds_root / "R5_orig" / sp / sc / "object_masks.pkl")
            arm_shas["R5_D"][sc] = save_and_hash_atomic(pred_d, preds_root / "R5_D" / sp / sc / "object_masks.pkl")
            new_to_orig_maps["R5_orig"][sc] = map_r5
            new_to_orig_maps["R5_D"][sc] = map_d

            for aname, apred in (("R5_orig", pred_r5), ("R5_D", pred_d)):
                cs = count_sides(apred)
                for k in arm_totals[aname]:
                    arm_totals[aname][k] += cs[k]

        assert len(arm_shas["R5_orig"]) == len(scenes) and len(arm_shas["R5_D"]) == len(scenes)
        (preds_root / f"track_contrast_{sp}.pkl").write_bytes(pickle.dumps(track_contrast_all, protocol=pickle.HIGHEST_PROTOCOL))
        (preds_root / f"oid_maps_{sp}.json").write_text(json.dumps(new_to_orig_maps, indent=2))

        def qstats(vals):
            if not vals:
                return {}
            a = np.asarray(vals, dtype=np.float64)
            return {
                "n": int(len(a)),
                "p10": round(float(np.percentile(a, 10)), 4),
                "p25": round(float(np.percentile(a, 25)), 4),
                "median": round(float(np.median(a)), 4),
                "mean": round(float(a.mean()), 4),
                "p75": round(float(np.percentile(a, 75)), 4),
                "p90": round(float(np.percentile(a, 90)), 4),
            }

        full_audit[sp] = {
            "n_scenes": len(scenes),
            "invariants_verified": {
                "zero_missing_scenes": True,
                "consecutive_ids_0_to_K_minus_1": True,
                "valid_closed_rle_masks_and_exact_sizes": True,
                "finite_nonnegative_costs": True,
                "R5_D_equals_C_nobg_masks_ids_pixel_union_bit_exact": True,
                "R5_D_neutral_fallback_mult_equals_1p0": True,
                "max_R5_D_cost_formula_abs_err": float(max_cost_formula_err),
            },
            "R5_D_cost_range": {
                "min": round(min_cost_d, 8) if min_cost_d < float("inf") else None,
                "max": round(max_cost_d, 8) if max_cost_d > float("-inf") else None,
            },
            "evidence_coverage": dict(cov_tot),
            "delta_comb_bg_stats": qstats(delta_bg_vals),
            "delta_comb_nobg_stats": qstats(delta_nobg_vals),
            "mult_bg_stats": qstats(mult_bg_vals),
            "R5_orig_stats": {
                "drop_reasons": dict(r5_drop_reasons),
                "fallback_single_kept_scenes": fallback_r5,
            },
            "R5_D_selection_stats": {
                "rescued_into_pool": d_rescued_pool,
                "rescued_kept": d_rescued_kept,
                "scenes_diff_vs_R5_orig": scenes_diff_vs_orig,
                "fallback_single_kept_scenes": fallback_d,
                "drop_reasons_C_nobg": dict(d_drop_reasons),
            },
            "bg_query_accounting": {
                "all_r4_obj_queries": obj_q_all,
                "all_r4_bg_queries": bg_q_all,
                "r5d_kept_only_obj_queries": obj_q_kept,
                "r5d_kept_only_bg_queries": bg_q_kept,
                "bg_queries_saved_if_deferred": bg_q_all - bg_q_kept,
                "bg_queries_saved_pct": round(100.0 * (bg_q_all - bg_q_kept) / max(bg_q_all, 1), 2),
            },
            "arm_totals": arm_totals,
            "sha256_manifests": arm_shas,
        }
        print(f"\n=== [Stage D3 FREEZE {sp}] ===", flush=True)
        print("  invariants:", full_audit[sp]["invariants_verified"], flush=True)
        print("  coverage:", dict(cov_tot), flush=True)
        print("  arm_totals:", arm_totals, flush=True)

    out_p = preds_root / "freeze_audit_test_r5d.json"
    out_p.write_text(json.dumps({"frozen_before_test_eval": True, "wall_sec": round(time.time() - t0, 2), "splits": full_audit}, indent=2))
    print(f"\n[STAGE D3 TEST FREEZE COMPLETE] in {time.time() - t0:.2f}s -> {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["verify_val", "freeze_test"])
    ap.add_argument("--exp-dir", default="/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
    ap.add_argument("--cache-dir", default="/data3/pengrui/scenediff_r5d_test_frozen_4b_cache")
    args = ap.parse_args()

    exp_dir = Path(args.exp_dir)
    cache_dir = Path(args.cache_dir)
    if args.mode == "verify_val":
        run_verify_val(exp_dir / "outputs/stage0_val_parity")
    else:
        splits_cfg = [
            ("test_varied", exp_dir / "outputs/stageA/test_varied_scenes.json"),
            ("test_kitchen", exp_dir / "outputs/stageA/test_kitchen_scenes.json"),
        ]
        run_freeze_test(exp_dir, cache_dir, splits_cfg)


if __name__ == "__main__":
    main()
