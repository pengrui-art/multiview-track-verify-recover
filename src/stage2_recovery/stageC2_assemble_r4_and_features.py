#!/usr/bin/env python3
"""Stage C2 (CPU-only, ZERO GT): Deterministically assemble intermediate R4 predictions
from frozen T1 (R0) + Stage A + Stage B + Stage C1 (Qwen3.5-4B scores), AND extract
exact R4 track features & S conflict graphs (bit-exact with scenediff_innov2_selection_reid_r5_r6,
without generating unused R6 Re-ID crops).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from pycocotools import mask as mask_utils

WORK_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
FRAMES_ROOT = WORK_OFFICIAL / "cache/scenediff_frames"


def encode_rle_from_bool(m_bool: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(m_bool.astype(np.uint8)))
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    return rle


def decode_mask(m) -> np.ndarray:
    if isinstance(m, dict):
        return mask_utils.decode(m).astype(bool)
    return np.asarray(m, dtype=bool)


def obj_mean_conf(obj_v: dict) -> float:
    cs = []
    for vk in ("video_1", "video_2"):
        if vk in obj_v:
            for fd in obj_v[vk].values():
                cs.append(float(fd["cost"]))
    return float(np.mean(cs)) if cs else 0.0


def load_scores(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing score file: {path}")
    out = {}
    with open(path) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            assert r["id"] not in out, f"Duplicate score id: {r['id']}"
            out[r["id"]] = r
    return out


def compute_cf_gate_and_r2_score(reg: dict, p_place: float | None, repro_score: float, l_over_t: float) -> tuple[float, float]:
    vis_sh = float(reg["cf_vis_share"])
    chg_ev = float(reg["cf_change_ev"])
    if vis_sh < 0.30:
        cf_gate = 0.25 * (vis_sh / 0.30)
        p_eff = float(p_place) if p_place is not None else 0.5
    else:
        cf_gate = vis_sh * (0.25 + 0.75 * chg_ev)
        p_eff = float(p_place) if p_place is not None else 0.5
    s_r2 = float(reg["c0_raw"]) * p_eff * cf_gate * (0.5 + 0.5 * float(repro_score)) * float(l_over_t)
    return cf_gate, s_r2


def make_track_entry(sam_list: list[np.ndarray], n1: int, v_i: int, members: list[list[int]], frame_costs: list[float]) -> dict:
    vk = "video_1" if v_i == 1 else "video_2"
    d = {vk: {}}
    for (f, r), c in zip(members, frame_costs):
        idx = f if v_i == 1 else (n1 + f)
        m_bool = (sam_list[idx] == r)
        d[vk][int(f)] = {
            "mask": encode_rle_from_bool(m_bool),
            "mask_size": int(m_bool.sum()),
            "cost": float(c),
        }
    return d


def assemble_r4_one_scene(
    sc: str,
    t1_om: dict,
    sam_list: list[np.ndarray],
    cache: dict,
    r1_tracks: list[dict],
    r3_comps: list[dict],
    r4_props: list[dict],
    r1_scores: dict[str, dict],
    r4_scores: dict[str, dict],
) -> tuple[dict, dict]:
    """Exact bit-identical R0 -> R1 -> R2 -> R3 -> R4 assembly for one scene."""
    regions = cache["regions"]
    n1, n2 = cache["n1"], cache["n2"]
    orig_oids = [int(k) for k in t1_om.keys() if k not in ("H", "W")]
    next_oid = (max(orig_oids) + 1) if orig_oids else 0

    om_r2 = copy.deepcopy(t1_om)
    sc_new_meta = []
    vlm_hits = vlm_misses = 0

    for tr in r1_tracks:
        oid_new = next_oid
        next_oid += 1
        v_i = int(tr["video"])
        n_v = int(tr["n_video_frames"])
        mems = tr["members"]
        r_v = round(float(len(mems) / max(n_v, 1)), 6)

        c_r2 = []
        for f, r in mems:
            reg = regions[(v_i, f, r)]
            qid = f"{sc}|{tr['r1_track_id']}|{v_i}:{f}:r{r}"
            s_rec = r1_scores.get(qid)
            p_pl = float(s_rec["p"][1]) if s_rec is not None else None
            if p_pl is not None:
                vlm_hits += 1
            else:
                vlm_misses += 1
            _, s2 = compute_cf_gate_and_r2_score(reg, p_pl, float(tr["repro_score"]), r_v)
            c_r2.append(s2)

        om_r2[oid_new] = make_track_entry(sam_list, n1, v_i, mems, c_r2)
        sc_new_meta.append({"oid": oid_new, "video": v_i, "members": mems})

    # R3 fixed-score completion
    om_r3 = copy.deepcopy(om_r2)
    by_oid_v: dict[tuple[int, int], list[dict]] = defaultdict(list)
    claimed_vfr: dict[tuple[int, int, int], int] = {}
    for cp in r3_comps:
        by_oid_v[(cp["oid"], cp["video"])].append(cp)
        claimed_vfr[(cp["video"], cp["frame"], cp["rid"])] = cp["oid"]

    r3_frames_added = 0
    r3_max_drift = 0.0
    for (oid, v_i), cplist in sorted(by_oid_v.items()):
        vk = "video_1" if v_i == 1 else "video_2"
        assert oid in om_r3 and vk in om_r3[oid]
        orig_conf = obj_mean_conf(t1_om[oid])
        for cp in cplist:
            f_m, ru = cp["frame"], cp["rid"]
            idx = f_m if v_i == 1 else (n1 + f_m)
            m_bool = (sam_list[idx] == ru)
            om_r3[oid][vk][int(f_m)] = {
                "mask": encode_rle_from_bool(m_bool),
                "mask_size": int(m_bool.sum()),
                "cost": float(orig_conf),
            }
            r3_frames_added += 1
        drift = abs(obj_mean_conf(om_r3[oid]) - orig_conf)
        r3_max_drift = max(r3_max_drift, drift)
        assert drift <= 1e-9

    r3_dropped = r3_trimmed = 0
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
            r3_dropped += 1
        else:
            for f_rm in hit_fs:
                del om_r3[oid_n][vk][int(f_rm)]
                r3_trimmed += 1

    # R4 multi-SAM parent split / static sibling trim
    om_r4 = copy.deepcopy(om_r3)
    r4_next_oid = (max(int(k) for k in om_r4.keys() if k not in ("H", "W")) + 1) if len(om_r4) > 2 else 0
    retired_parents = set()
    r4_splits = r4_trims = r4_children = 0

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
                    _, s2 = compute_cf_gate_and_r2_score(reg, p_pl, float(sub["repro_score"]), r_v)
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
        parent_orig_conf = obj_mean_conf(om_r4[p_oid])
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
                        "mask": encode_rle_from_bool(m_bool),
                        "mask_size": int(m_bool.sum()),
                        "cost": float(parent_orig_conf),
                    }
                om_r4[p_oid][vk] = new_side_dict
            r4_trims += 1
        else:
            assert p_oid not in retired_parents
            parent_snapshot = copy.deepcopy(om_r4[p_oid])
            del om_r4[p_oid]
            retired_parents.add(p_oid)
            for v_i in present_vs:
                vk = "video_1" if v_i == 1 else "video_2"
                if v_i in side_actions and side_actions[v_i][0] == "split_into_children":
                    for ch_sub in side_actions[v_i][1]:
                        c_oid = r4_next_oid
                        r4_next_oid += 1
                        om_r4[c_oid] = make_track_entry(sam_list, n1, v_i, ch_sub["members"], ch_sub["frame_costs_r2"])
                        r4_children += 1
                elif v_i in side_actions and side_actions[v_i][0] == "trim_static_sibling":
                    keep_sub = side_actions[v_i][1]
                    c_oid = r4_next_oid
                    r4_next_oid += 1
                    om_r4[c_oid] = make_track_entry(sam_list, n1, v_i, keep_sub["members"], [parent_orig_conf] * len(keep_sub["members"]))
                else:
                    c_oid = r4_next_oid
                    r4_next_oid += 1
                    om_r4[c_oid] = {vk: copy.deepcopy(parent_snapshot[vk])}
            r4_splits += 1

    meta = {
        "n_r0": len(orig_oids),
        "n_r4": len([k for k in om_r4 if k not in ("H", "W")]),
        "vlm_hits": vlm_hits,
        "vlm_misses": vlm_misses,
        "r3_frames_added": r3_frames_added,
        "r3_max_drift": r3_max_drift,
        "r3_dropped": r3_dropped,
        "r3_trimmed": r3_trimmed,
        "r4_splits": r4_splits,
        "r4_trims": r4_trims,
        "r4_children": r4_children,
    }
    return om_r4, meta


def bbox_iou(b1, b2) -> float:
    if b1 is None or b2 is None:
        return 0.0
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, float(b1[2]) - float(b1[0])) * max(0.0, float(b1[3]) - float(b1[1]))
    a2 = max(0.0, float(b2[2]) - float(b2[0])) * max(0.0, float(b2[3]) - float(b2[1]))
    return inter / max(a1 + a2 - inter, 1e-9)


def mask_bbox_1000(m: np.ndarray):
    ys, xs = np.where(m)
    if len(ys) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    H, W = m.shape
    return [
        float(xs.min()) * 1000.0 / float(W),
        float(ys.min()) * 1000.0 / float(H),
        float(xs.max() + 1) * 1000.0 / float(W),
        float(ys.max() + 1) * 1000.0 / float(H),
    ]


def extract_r4_features_one_scene(scene: str, d4: dict, d0: dict, c: dict, sam: list[np.ndarray]) -> dict:
    """Exact bit-identical feature & S-conflict extractor matching scenediff_innov2_selection_reid_r5_r6."""
    H, W = int(d4["H"]), int(d4["W"])
    n1, n2 = int(c["n1"]), int(c["n2"])
    n_r0 = len([k for k in d0 if isinstance(k, int)])
    o4s = sorted([k for k in d4 if isinstance(k, int)])

    # Exact historical lookup behavior (within_edges is dict {1:..., 2:...}; matches frozen R5 & R5-D bit-exact!)
    within_lookup = {}
    for e in c.get("within_edges", []):
        if isinstance(e, dict):
            ka = tuple(e["a"])
            kb = tuple(e["b"])
            sc_e = 0.5 * (float(e.get("proj_cov", e.get("bidir_cov", 0.5))) + float(e.get("dino_cos", 0.7)))
        elif isinstance(e, (list, tuple)) and len(e) >= 4:
            ka, kb = tuple(e[0]), tuple(e[1])
            sc_e = 0.5 * (float(e[2]) + float(e[3]))
        else:
            continue
        within_lookup[(ka, kb)] = sc_e
        within_lookup[(kb, ka)] = sc_e

    tracks = {}
    total_masks = 0
    mapped_masks = 0

    for oid in o4s:
        v1_f = d4[oid].get("video_1", {})
        v2_f = d4[oid].get("video_2", {})
        if v1_f and v2_f:
            side = "cross_side"
        elif v1_f:
            side = "v1_only"
        else:
            side = "v2_only"

        confs, c0s, cf_evs, cf_vis, areas, ars, borders = [], [], [], [], [], [], []
        frame_feats = {}
        frame_rks = {}
        frame_area_px = {}
        frame_vis_frac = {}
        own_bboxes = {1: {}, 2: {}}
        anchors_to_opp = {1: {}, 2: {}}

        for vk in ("video_1", "video_2"):
            v_idx = 1 if vk == "video_1" else 2
            for f_idx_raw, ent in sorted(d4[oid].get(vk, {}).items(), key=lambda x: int(x[0])):
                f_idx = int(f_idx_raw)
                total_masks += 1
                m = decode_mask(ent["mask"])
                apx = int(m.sum())
                af = float(apx) / float(H * W)
                confs.append(float(ent["cost"]))
                areas.append(af)
                frame_area_px[(v_idx, f_idx)] = apx

                bb = mask_bbox_1000(m)
                bw = max(1e-3, bb[2] - bb[0])
                bh = max(1e-3, bb[3] - bb[1])
                ars.append(bw / bh)
                own_bboxes[v_idx][f_idx] = bb

                sf = sam[f_idx if v_idx == 1 else n1 + f_idx]
                rids, cnts = np.unique(sf[m], return_counts=True)
                matched = []
                for rid, cnt in zip(rids.tolist(), cnts.tolist()):
                    rk = (v_idx, f_idx, int(rid))
                    if rk in c["regions"] and cnt >= 0.5 * c["regions"][rk]["area_px"]:
                        matched.append((cnt, rk, c["regions"][rk]))
                if not matched:
                    pos = [
                        (cnt, (v_idx, f_idx, int(rid)))
                        for rid, cnt in zip(rids.tolist(), cnts.tolist())
                        if (v_idx, f_idx, int(rid)) in c["regions"]
                    ]
                    if pos:
                        cnt, rk = max(pos, key=lambda x: x[0])
                        matched.append((cnt, rk, c["regions"][rk]))

                if matched:
                    mapped_masks += 1
                    wsum = float(sum(w for w, _, _ in matched))
                    c0_v = sum(w * float(reg["c0_raw"]) for w, _, reg in matched) / wsum
                    cf_v = sum(w * float(reg["cf_change_ev"]) for w, _, reg in matched) / wsum
                    vis_v = sum(w * float(reg["cf_vis_share"]) for w, _, reg in matched) / wsum
                    vf_v = sum(w * float(reg.get("vis_frac", vis_v)) for w, _, reg in matched) / wsum
                    c0s.append(c0_v)
                    cf_evs.append(cf_v)
                    cf_vis.append(vis_v)
                    frame_vis_frac[(v_idx, f_idx)] = vf_v
                    dom = max(matched, key=lambda x: x[0])[2]
                    borders.append(1.0 if int(dom.get("border_touches", 0)) >= 2 else 0.0)
                    if dom.get("anchor_frame") is not None and dom.get("anchor_bbox_1000") is not None:
                        anchors_to_opp[v_idx][int(dom["anchor_frame"])] = [float(x) for x in dom["anchor_bbox_1000"]]
                    vec = sum(w * reg["dino_feat_f16"].astype(np.float32) for w, _, reg in matched) / wsum
                    vec = vec / (float(np.linalg.norm(vec)) + 1e-8)
                    frame_feats[(v_idx, f_idx)] = vec
                    frame_rks[(v_idx, f_idx)] = [rk for _, rk, _ in matched]
                else:
                    frame_vis_frac[(v_idx, f_idx)] = 0.0

        len_v1 = len(v1_f)
        len_v2 = len(v2_f)
        len_tot = len_v1 + len_v2
        len_frac = max(len_v1 / max(n1, 1), len_v2 / max(n2, 1))
        if len_tot <= 1:
            stab = 0.50
        else:
            edge_scores = []
            for v_idx in (1, 2):
                f_list = sorted([f for (vv, f) in frame_rks.keys() if vv == v_idx])
                for idx_a in range(len(f_list)):
                    for idx_b in range(idx_a + 1, len(f_list)):
                        rks_a = frame_rks[(v_idx, f_list[idx_a])]
                        rks_b = frame_rks[(v_idx, f_list[idx_b])]
                        best_e = None
                        for ka in rks_a:
                            for kb in rks_b:
                                if (ka, kb) in within_lookup:
                                    val = within_lookup[(ka, kb)]
                                    if best_e is None or val > best_e:
                                        best_e = val
                        if best_e is not None:
                            edge_scores.append(best_e)
                        elif (v_idx, f_list[idx_a]) in frame_feats and (v_idx, f_list[idx_b]) in frame_feats:
                            dc = float(np.dot(frame_feats[(v_idx, f_list[idx_a])], frame_feats[(v_idx, f_list[idx_b])]))
                            edge_scores.append(0.5 * max(0.0, dc))
            stab = float(np.clip(np.mean(edge_scores), 0.0, 1.0)) if edge_scores else 0.50

        s_r4 = float(np.mean(confs)) if confs else 0.0
        c0_m = float(np.mean(c0s)) if c0s else 0.0
        cf_m = float(np.mean(cf_evs)) if cf_evs else 0.0
        vis_m = float(np.mean(cf_vis)) if cf_vis else 0.0
        a_mean = float(np.mean(areas)) if areas else 0.0
        a_med = float(np.median(areas)) if areas else 0.0
        ar_med = float(np.median(ars)) if ars else 1.0
        border_frac = float(np.mean(borders)) if borders else 0.0

        local_ev = 0.5 * float(np.clip(c0_m, 0.0, 1.0)) + 0.5 * float(np.clip(cf_m, 0.0, 1.0)) * float(
            np.clip(vis_m / 0.30, 0.25, 1.0)
        )
        e_trk = (0.35 + 0.65 * math.sqrt(max(len_frac, 0.0))) * (0.50 + 0.50 * stab)
        e_compact = (1.0 / (1.0 + max(0.0, a_mean - 0.06) / 0.06)) * (
            0.75 if (border_frac >= 0.5 and a_mean > 0.05) else 1.0
        )
        u_raw = (
            (max(s_r4, 1e-6) ** 0.50)
            * (max(local_ev, 1e-4) ** 0.25)
            * (max(e_trk, 1e-4) ** 0.15)
            * (max(e_compact, 1e-4) ** 0.10)
        )
        null_reject = bool(
            (s_r4 < 0.020)
            or (local_ev < 0.18 and s_r4 < 0.08)
            or (a_mean > 0.18 and s_r4 < 0.15)
        )

        if frame_feats:
            proto = np.mean(list(frame_feats.values()), axis=0)
            proto = (proto / (float(np.linalg.norm(proto)) + 1e-8)).astype(np.float32)
        else:
            proto = np.zeros(1280, dtype=np.float32)

        tracks[oid] = {
            "oid": oid,
            "side": side,
            "len_v1": len_v1,
            "len_v2": len_v2,
            "len_tot": len_tot,
            "len_frac": round(len_frac, 6),
            "s_r4": round(s_r4, 6),
            "c0_m": round(c0_m, 6),
            "cf_m": round(cf_m, 6),
            "vis_m": round(vis_m, 6),
            "local_ev": round(local_ev, 6),
            "stab": round(stab, 6),
            "e_trk": round(e_trk, 6),
            "a_mean": round(a_mean, 6),
            "a_med": round(a_med, 6),
            "ar_med": round(ar_med, 6),
            "border_frac": round(border_frac, 6),
            "e_compact": round(e_compact, 6),
            "u_raw": round(u_raw, 6),
            "null_reject": null_reject,
            "proto": proto,
            "own_bboxes": own_bboxes,
            "anchors_to_opp": anchors_to_opp,
        }

    conflicts = {}
    for idx_a in range(len(o4s)):
        oa = tracks[o4s[idx_a]]
        for idx_b in range(idx_a + 1, len(o4s)):
            ob = tracks[o4s[idx_b]]
            cos_ab = float(np.dot(oa["proto"], ob["proto"]))
            c_same = 0.0
            for v_idx in (1, 2):
                shared_f = set(oa["own_bboxes"][v_idx].keys()) & set(ob["own_bboxes"][v_idx].keys())
                for f in shared_f:
                    bi = bbox_iou(oa["own_bboxes"][v_idx][f], ob["own_bboxes"][v_idx][f])
                    if bi >= 0.45 and cos_ab >= 0.72:
                        c_same = max(c_same, 0.8 * bi)
                shared_opp = set(oa["anchors_to_opp"][v_idx].keys()) & set(ob["anchors_to_opp"][v_idx].keys())
                for of in shared_opp:
                    ai = bbox_iou(oa["anchors_to_opp"][v_idx][of], ob["anchors_to_opp"][v_idx][of])
                    if ai >= 0.35:
                        c_same = max(c_same, ai)

            c_static = 0.0
            if (oa["side"] == "v1_only" and ob["side"] == "v2_only") or (
                oa["side"] == "v2_only" and ob["side"] == "v1_only"
            ):
                u_t, w_t = (oa, ob) if oa["side"] == "v1_only" else (ob, oa)
                sp_iou = 0.0
                for f2, ab in u_t["anchors_to_opp"][1].items():
                    if f2 in w_t["own_bboxes"][2]:
                        sp_iou = max(sp_iou, bbox_iou(ab, w_t["own_bboxes"][2][f2]))
                for f1, ab in w_t["anchors_to_opp"][2].items():
                    if f1 in u_t["own_bboxes"][1]:
                        sp_iou = max(sp_iou, bbox_iou(ab, u_t["own_bboxes"][1][f1]))
                if sp_iou >= 0.35 and cos_ab >= 0.75 and max(oa["cf_m"], ob["cf_m"]) < 0.35:
                    c_static = sp_iou

            conf_val = max(c_same, c_static)
            if conf_val > 0.0:
                conflicts[(oa["oid"], ob["oid"])] = round(conf_val, 6)
                conflicts[(ob["oid"], oa["oid"])] = round(conf_val, 6)

    compact_tracks = {
        oid: {k: v for k, v in tr.items() if k not in ("proto", "own_bboxes", "anchors_to_opp")}
        for oid, tr in tracks.items()
    }
    return {
        "scene": scene,
        "H": H,
        "W": W,
        "n1": n1,
        "n2": n2,
        "n_r0": n_r0,
        "n_r4": len(o4s),
        "total_masks": total_masks,
        "mapped_masks": mapped_masks,
        "tracks": compact_tracks,
        "conflicts": conflicts,
    }


def _worker_scene(args_tup):
    sc, t1_dir_s, cache_dir_s, r1_tr, r3_cp, r4_pr, r1_sc_sub, r4_sc_sub, out_r4_dir_s = args_tup
    t1_om = pickle.load(open(Path(t1_dir_s) / sc / "object_masks.pkl", "rb"))
    sam_list = pickle.load(open(FRAMES_ROOT / sc / "sam_masks.pkl", "rb"))
    cache = pickle.load(open(Path(cache_dir_s) / f"{sc}.pkl", "rb"))

    om_r4, meta = assemble_r4_one_scene(sc, t1_om, sam_list, cache, r1_tr, r3_cp, r4_pr, r1_sc_sub, r4_sc_sub)
    dst = Path(out_r4_dir_s) / sc / "object_masks.pkl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(dst) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(om_r4, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, dst)

    feat = extract_r4_features_one_scene(sc, om_r4, t1_om, cache, sam_list)
    return sc, meta, feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--split-tag", required=True)
    ap.add_argument("--t1-dir", required=True)
    ap.add_argument("--scene-cache-dir", required=True)
    ap.add_argument("--prop-dir", required=True)
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--out-r4-dir", required=True)
    ap.add_argument("--out-feat-pkl", required=True)
    ap.add_argument("--audit-out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    scenes = json.loads(Path(args.scenes).read_text())
    prop_dir = Path(args.prop_dir)
    scores_dir = Path(args.scores_dir)

    r1_by_sc = json.loads((prop_dir / f"{args.split_tag}_r1_tracks.json").read_text())
    r3_by_sc = json.loads((prop_dir / f"{args.split_tag}_r3_completions.json").read_text())
    r4_by_sc = json.loads((prop_dir / f"{args.split_tag}_r4_subtracks.json").read_text())
    r1_scores_all = load_scores(scores_dir / f"{args.split_tag}_r1_r2_scores.jsonl")
    r4_scores_all = load_scores(scores_dir / f"{args.split_tag}_r4_scores.jsonl")

    # Partition scores by scene prefix for fast worker serialization
    r1_sc_map = defaultdict(dict)
    for k, v in r1_scores_all.items():
        r1_sc_map[k.split("|", 1)[0]][k] = v
    r4_sc_map = defaultdict(dict)
    for k, v in r4_scores_all.items():
        r4_sc_map[k.split("|", 1)[0]][k] = v

    tasks = [
        (
            sc,
            args.t1_dir,
            args.scene_cache_dir,
            r1_by_sc.get(sc, []),
            r3_by_sc.get(sc, []),
            r4_by_sc.get(sc, []),
            r1_sc_map.get(sc, {}),
            r4_sc_map.get(sc, {}),
            args.out_r4_dir,
        )
        for sc in scenes
    ]

    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as ex:
        results = list(ex.map(_worker_scene, tasks))

    feats_by_scene = {}
    tot = defaultdict(int)
    max_r3_drift = 0.0
    for sc, meta, feat in results:
        feats_by_scene[sc] = feat
        for k, v in meta.items():
            if k == "r3_max_drift":
                max_r3_drift = max(max_r3_drift, float(v))
            else:
                tot[k] += int(v)
        tot["total_r4_masks"] += feat["total_masks"]
        tot["mapped_r4_masks"] += feat["mapped_masks"]
        tot["total_S_conflicts"] += len(feat["conflicts"]) // 2

    out_feat = Path(args.out_feat_pkl)
    out_feat.parent.mkdir(parents=True, exist_ok=True)
    tmp_f = str(out_feat) + ".tmp"
    with open(tmp_f, "wb") as f:
        pickle.dump(feats_by_scene, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_f, out_feat)

    audit = {
        "split_tag": args.split_tag,
        "n_scenes": len(scenes),
        "totals": dict(tot),
        "max_r3_fixed_score_drift": max_r3_drift,
        "cache_mapping_pct": round(100.0 * tot["mapped_r4_masks"] / max(tot["total_r4_masks"], 1), 4),
        "wall_sec": round(time.time() - t0, 2),
    }
    Path(args.audit_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.audit_out).write_text(json.dumps(audit, indent=2))
    print(f"[stageC2 {args.split_tag}] DONE: {json.dumps(audit, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
