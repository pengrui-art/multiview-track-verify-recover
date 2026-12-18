#!/usr/bin/env python3
"""Stage B (CPU-only, ZERO GT): Build R1 unused-region cross-view tracks, R3 incomplete-B0 completion proposals,
R4 multi-SAM sub-track proposals, and exact STILL place-registered crop queries for frozen Qwen3.5-4B.

Exact locked logic from scenediff_innov2_recovery_r1_r4/scripts/build_r1_r3_r4_proposals.py,
parameterized for isolated test cache directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageDraw

WORK_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
FRAMES_ROOT = WORK_OFFICIAL / "cache/scenediff_frames"
B0_PRED_ROOT = WORK_OFFICIAL / "outputs/scenediff_pred"
STILL_SCRIPTS = WORK_OFFICIAL / "repos/STILL/scripts"
sys.path.insert(0, str(STILL_SCRIPTS))
from build_crops import GROW, MAX_PIX, MIN_SIDE, Q as Q_PLACE_VER  # noqa: E402


def make_crop_img(img_path: str, b1000: list[int], out_path: Path):
    if out_path.exists():
        return
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    cx, cy = (b1000[0] + b1000[2]) / 2000.0 * W, (b1000[1] + b1000[3]) / 2000.0 * H
    w = max((b1000[2] - b1000[0]) / 1000.0 * W * GROW, MIN_SIDE * W)
    h = max((b1000[3] - b1000[1]) / 1000.0 * H * GROW, MIN_SIDE * H)
    x0, y0 = max(0.0, cx - w / 2.0), max(0.0, cy - h / 2.0)
    x1, y1 = min(float(W), cx + w / 2.0), min(float(H), cy + h / 2.0)
    ImageDraw.Draw(im).rectangle(
        [b1000[0] / 1000.0 * W, b1000[1] / 1000.0 * H, b1000[2] / 1000.0 * W, b1000[3] / 1000.0 * H],
        outline="red",
        width=3,
    )
    c = im.crop((int(x0), int(y0), max(int(x0) + 1, int(x1)), max(int(y0) + 1, int(y1))))
    s = min(1.0, MAX_PIX / max(c.size))
    c = c.resize((max(28, int(c.size[0] * s)), max(28, int(c.size[1] * s))))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.jpg")
    c.save(tmp, quality=90)
    os.replace(tmp, out_path)


def cluster_nodes_one_per_frame(
    nodes: list[tuple[int, int]],
    edge_map: dict[tuple[tuple[int, int], tuple[int, int]], tuple[float, float]],
    node_priority: dict[tuple[int, int], float],
) -> list[dict]:
    node_set = set(nodes)
    adj: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = defaultdict(list)
    for (u, v), (piou, cd) in edge_map.items():
        if u in node_set and v in node_set and u[0] != v[0]:
            w = 0.5 * (piou + cd)
            adj[u].append((v, w))

    unassigned = set(nodes)
    ordered = sorted(nodes, key=lambda n: (-len(adj[n]), -node_priority.get(n, 0.0), n[0], n[1]))
    tracks = []
    for seed in ordered:
        if seed not in unassigned:
            continue
        members = [seed]
        used_frames = {seed[0]}
        unassigned.remove(seed)
        while True:
            best_cand = None
            best_score = -1.0
            cand_scores: dict[tuple[int, int], list[float]] = defaultdict(list)
            for m in members:
                for nb, w in adj[m]:
                    if nb in unassigned and nb[0] not in used_frames:
                        cand_scores[nb].append(w)
            for cand, ws in cand_scores.items():
                avg_w = float(np.mean(ws))
                sc = avg_w + 0.05 * len(ws)
                if sc > best_score or (sc == best_score and (best_cand is None or cand < best_cand)):
                    best_score = sc
                    best_cand = cand
            if best_cand is None:
                break
            members.append(best_cand)
            used_frames.add(best_cand[0])
            unassigned.remove(best_cand)

        members.sort()
        e_ws = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                ev = edge_map.get((members[i], members[j]))
                if ev is not None:
                    e_ws.append(0.5 * (ev[0] + ev[1]))
        mean_e = float(np.mean(e_ws)) if e_ws else 0.0
        tracks.append({"members": members, "mean_edge_sim": round(mean_e, 4)})
    return tracks


def is_valid_r1_seed(reg: dict) -> bool:
    if not reg["is_unused_native"]:
        return False
    if reg["area_px"] < 100:
        return False
    if reg["area_frac"] > 0.25:
        return False
    if reg["border_touches"] >= 3 and reg["area_frac"] > 0.12:
        return False
    return True


def process_scene_proposals(args: tuple[str, str, int, str, str]) -> dict:
    scene_name, crop_subdir, k_max, scene_cache_root_s, crop_root_s = args
    scene_cache_root = Path(scene_cache_root_s)
    crop_root = Path(crop_root_s)
    cache = pickle.load(open(scene_cache_root / f"{scene_name}.pkl", "rb"))
    b0_data = pickle.load(open(B0_PRED_ROOT / scene_name / "object_masks.pkl", "rb"))
    regions = cache["regions"]
    within_edges = cache["within_edges"]
    r3_links_raw = cache["r3_b0_to_unused"]
    n1, n2 = cache["n1"], cache["n2"]
    H, W = cache["H"], cache["W"]

    sdir = FRAMES_ROOT / scene_name
    v1_imgs = [str(p) for p in sorted((sdir / "video1_frames").glob("*.jpg"))]
    v2_imgs = [str(p) for p in sorted((sdir / "video2_frames").glob("*.jpg"))]

    # --- R1 ---
    r1_candidates = []
    for v_i, n_v in ((1, n1), (2, n2)):
        nodes = [(fi, rid) for (vv, fi, rid), reg in regions.items() if vv == v_i and is_valid_r1_seed(reg)]
        edge_map = {}
        for fa, ra, fb, rb, piou, cd in within_edges[v_i]:
            if piou >= 0.35 and cd >= 0.65:
                edge_map[((fa, ra), (fb, rb))] = (piou, cd)
                edge_map[((fb, rb), (fa, ra))] = (piou, cd)
        prio = {(fi, rid): regions[(v_i, fi, rid)]["c0_raw"] for (fi, rid) in nodes}
        raw_tracks = cluster_nodes_one_per_frame(nodes, edge_map, prio)

        for tr in raw_tracks:
            mems = tr["members"]
            if len(mems) < 2:
                continue
            c0s = [regions[(v_i, f, r)]["c0_raw"] for f, r in mems]
            viss = [regions[(v_i, f, r)]["vis_frac"] for f, r in mems]
            mean_c0 = float(np.mean(c0s))
            mean_vis = float(np.mean(viss))
            if mean_vis < 0.30 or mean_c0 < 0.20:
                continue
            r_len = len(mems) / float(max(n_v, 1))
            rank_sc = mean_c0 * r_len
            r1_candidates.append({
                "scene": scene_name,
                "video": v_i,
                "n_video_frames": n_v,
                "members": [[int(f), int(r)] for f, r in mems],
                "length": len(mems),
                "mean_c0_raw": round(mean_c0, 6),
                "mean_vis_frac": round(mean_vis, 4),
                "repro_score": tr["mean_edge_sim"],
                "r1_rank_score": round(rank_sc, 6),
            })

    r1_candidates.sort(key=lambda x: (-x["r1_rank_score"], -x["length"], x["video"], x["members"][0]))
    n_r1_before_cap = len(r1_candidates)
    r1_kept = r1_candidates[:k_max]
    for tid_i, tr in enumerate(r1_kept):
        tr["r1_track_id"] = f"r1_{tid_i}"

    crop_dir = crop_root / crop_subdir / scene_name
    r1_r2_queries = []
    for tr in r1_kept:
        v_i = tr["video"]
        src_imgs = v1_imgs if v_i == 1 else v2_imgs
        opp_imgs = v2_imgs if v_i == 1 else v1_imgs
        for f, r in tr["members"]:
            reg = regions[(v_i, f, r)]
            af = reg["anchor_frame"]
            ab = reg["anchor_bbox_1000"]
            sb = reg["bbox_1000"]
            if af is None or ab is None or ab[2] <= ab[0] or ab[3] <= ab[1] or sb[2] <= sb[0] or sb[3] <= sb[1]:
                continue
            if reg["cf_in_bounds"] < 0.15:
                continue
            qid = f"{scene_name}|{tr['r1_track_id']}|{v_i}:{f}:r{r}"
            h_hex = hashlib.sha1(qid.encode()).hexdigest()[:16]
            c_src = crop_dir / f"{h_hex}_a.jpg"
            c_opp = crop_dir / f"{h_hex}_bp.jpg"
            make_crop_img(src_imgs[f], sb, c_src)
            make_crop_img(opp_imgs[af], ab, c_opp)
            r1_r2_queries.append({
                "id": qid,
                "item": f"{scene_name}|{v_i}:{f}",
                "group": scene_name,
                "task": "crop",
                "gold": "same",
                "obj": tr["r1_track_id"],
                "kind": "r1_new",
                "query": {"video": v_i, "frame": f + 1, "bbox_2d": sb, "orig_frame": f, "rid": r},
                "anchor": {"frame": af + 1, "bbox_2d": ab, "vis_share": reg["cf_vis_share"], "in_bounds": reg["cf_in_bounds"]},
                "images": [str(c_src), str(c_opp)],
                "q": Q_PLACE_VER,
            })

    # --- R3 ---
    valid_r3 = [
        (oid, v_i, f_m, ru, piou, cd, piou * cd)
        for (oid, v_i, f_m, ru, piou, cd) in r3_links_raw
        if piou >= 0.40 and cd >= 0.72 and is_valid_r1_seed(regions[(v_i, f_m, ru)])
    ]
    valid_r3.sort(key=lambda x: (-x[6], -x[4], -x[5], x[0], x[1], x[2], x[3]))
    claimed_region = set()
    claimed_obj_frame = set()
    r3_completions = []
    for oid, v_i, f_m, ru, piou, cd, aff in valid_r3:
        if (v_i, f_m, ru) in claimed_region or (oid, v_i, f_m) in claimed_obj_frame:
            continue
        claimed_region.add((v_i, f_m, ru))
        claimed_obj_frame.add((oid, v_i, f_m))
        r3_completions.append({
            "scene": scene_name,
            "oid": int(oid),
            "video": int(v_i),
            "frame": int(f_m),
            "rid": int(ru),
            "proj_iou": float(piou),
            "cos_dino": float(cd),
            "affinity": round(float(aff), 4),
        })

    # --- R4 ---
    b0_oids = sorted(int(k) for k in b0_data.keys() if k not in ("H", "W"))
    oid_v_subregs: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    oid_v_frame_counts: dict[tuple[int, int, int], int] = defaultdict(int)
    for (v_i, fi, rid), reg in regions.items():
        if reg["is_unused_native"]:
            continue
        for p_oid in reg["parent_b0_oids"]:
            oid_v_subregs[(p_oid, v_i)].append((fi, rid))
            oid_v_frame_counts[(p_oid, v_i, fi)] += 1

    r4_parent_proposals = []
    r4_queries = []
    for oid in b0_oids:
        ov = b0_data[oid]
        has_v1 = "video_1" in ov and len(ov["video_1"]) > 0
        has_v2 = "video_2" in ov and len(ov["video_2"]) > 0
        is_cross_side = has_v1 and has_v2

        side_decomps = {}
        for v_i, n_v in ((1, n1), (2, n2)):
            vk = "video_1" if v_i == 1 else "video_2"
            if vk not in ov or not ov[vk]:
                continue
            has_multi_sam_frame = any(oid_v_frame_counts[(oid, v_i, int(fk))] >= 2 for fk in ov[vk].keys())
            if not has_multi_sam_frame:
                continue

            sub_nodes = [
                (f, r) for (f, r) in oid_v_subregs[(oid, v_i)]
                if regions[(v_i, f, r)]["area_px"] >= 100
            ]
            if len(sub_nodes) < 2:
                continue
            sub_set = set(sub_nodes)
            edge_map = {}
            for fa, ra, fb, rb, piou, cd in within_edges[v_i]:
                if (fa, ra) in sub_set and (fb, rb) in sub_set and piou >= 0.35 and cd >= 0.65:
                    edge_map[((fa, ra), (fb, rb))] = (piou, cd)
                    edge_map[((fb, rb), (fa, ra))] = (piou, cd)
            prio = {(f, r): regions[(v_i, f, r)]["c0_raw"] for (f, r) in sub_nodes}
            clusters = cluster_nodes_one_per_frame(sub_nodes, edge_map, prio)

            sub_infos = []
            tot_parent_px = sum(regions[(v_i, f, r)]["area_px"] for (f, r) in sub_nodes)
            for ci, cl in enumerate(clusters):
                mems = cl["members"]
                px_sum = sum(regions[(v_i, f, r)]["area_px"] for f, r in mems)
                feats = np.stack([regions[(v_i, f, r)]["dino_feat_f16"].astype(np.float32) for f, r in mems], axis=0)
                proto = feats.mean(axis=0)
                proto /= max(float(np.linalg.norm(proto)), 1e-8)
                sub_infos.append({
                    "sub_id": f"r4_o{oid}_v{v_i}_s{ci}",
                    "members": [[int(f), int(r)] for f, r in mems],
                    "length": len(mems),
                    "px_sum": int(px_sum),
                    "px_share": round(px_sum / max(tot_parent_px, 1), 4),
                    "mean_c0_raw": round(float(np.mean([regions[(v_i, f, r)]["c0_raw"] for f, r in mems])), 6),
                    "mean_cf_change_ev": round(float(np.mean([regions[(v_i, f, r)]["cf_change_ev"] for f, r in mems])), 4),
                    "mean_cf_vis_share": round(float(np.mean([regions[(v_i, f, r)]["cf_vis_share"] for f, r in mems])), 4),
                    "repro_score": cl["mean_edge_sim"],
                    "_proto": proto,
                })

            if len(sub_infos) < 2:
                continue
            multi_subs = [s for s in sub_infos if s["length"] >= 2]
            if not multi_subs:
                continue
            divergent = False
            min_pair_cos = 1.0
            max_pair_dc0 = 0.0
            max_pair_dcf = 0.0
            for i in range(len(sub_infos)):
                for j in range(i + 1, len(sub_infos)):
                    if sub_infos[i]["length"] < 2 and sub_infos[j]["length"] < 2:
                        continue
                    c_ij = float(np.dot(sub_infos[i]["_proto"], sub_infos[j]["_proto"]))
                    dc0 = abs(sub_infos[i]["mean_c0_raw"] - sub_infos[j]["mean_c0_raw"])
                    dcf = abs(sub_infos[i]["mean_cf_change_ev"] - sub_infos[j]["mean_cf_change_ev"])
                    min_pair_cos = min(min_pair_cos, c_ij)
                    max_pair_dc0 = max(max_pair_dc0, dc0)
                    max_pair_dcf = max(max_pair_dcf, dcf)
                    if c_ij < 0.72 or dcf >= 0.20 or dc0 >= 0.15:
                        divergent = True
            if not divergent:
                continue

            src_imgs = v1_imgs if v_i == 1 else v2_imgs
            opp_imgs = v2_imgs if v_i == 1 else v1_imgs
            clean_subs = []
            for s in sub_infos:
                sc = {k: v for k, v in s.items() if k != "_proto"}
                clean_subs.append(sc)
                if sc["length"] >= 2 or sc["px_share"] >= 0.15:
                    for f, r in sc["members"]:
                        reg = regions[(v_i, f, r)]
                        af, ab, sb = reg["anchor_frame"], reg["anchor_bbox_1000"], reg["bbox_1000"]
                        if af is None or ab is None or ab[2] <= ab[0] or ab[3] <= ab[1] or sb[2] <= sb[0] or sb[3] <= sb[1]:
                            continue
                        if reg["cf_in_bounds"] < 0.15:
                            continue
                        qid = f"{scene_name}|{sc['sub_id']}|{v_i}:{f}:r{r}"
                        h_hex = hashlib.sha1(qid.encode()).hexdigest()[:16]
                        c_src = crop_dir / f"{h_hex}_a.jpg"
                        c_opp = crop_dir / f"{h_hex}_bp.jpg"
                        make_crop_img(src_imgs[f], sb, c_src)
                        make_crop_img(opp_imgs[af], ab, c_opp)
                        r4_queries.append({
                            "id": qid,
                            "item": f"{scene_name}|{v_i}:{f}",
                            "group": scene_name,
                            "task": "crop",
                            "gold": "same",
                            "obj": sc["sub_id"],
                            "kind": "r4_sub",
                            "query": {"video": v_i, "frame": f + 1, "bbox_2d": sb, "orig_frame": f, "rid": r},
                            "anchor": {"frame": af + 1, "bbox_2d": ab, "vis_share": reg["cf_vis_share"], "in_bounds": reg["cf_in_bounds"]},
                            "images": [str(c_src), str(c_opp)],
                            "q": Q_PLACE_VER,
                        })

            side_decomps[str(v_i)] = {
                "video": v_i,
                "n_video_frames": n_v,
                "min_pair_cos": round(min_pair_cos, 4),
                "max_pair_dc0": round(max_pair_dc0, 4),
                "max_pair_dcf": round(max_pair_dcf, 4),
                "sub_tracks": clean_subs,
            }

        if side_decomps:
            r4_parent_proposals.append({
                "scene": scene_name,
                "parent_oid": oid,
                "is_cross_side": is_cross_side,
                "present_videos": [v for v, fl in ((1, has_v1), (2, has_v2)) if fl],
                "side_decomps": side_decomps,
            })

    return {
        "scene": scene_name,
        "H": H,
        "W": W,
        "n1": n1,
        "n2": n2,
        "n_r1_before_cap": n_r1_before_cap,
        "r1_tracks": r1_kept,
        "r1_r2_queries": r1_r2_queries,
        "r3_completions": r3_completions,
        "r4_parent_proposals": r4_parent_proposals,
        "r4_queries": r4_queries,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--split-tag", required=True)
    ap.add_argument("--scene-cache-dir", required=True)
    ap.add_argument("--crop-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--k-max", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    scenes = json.loads(Path(args.scenes).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(sc, args.split_tag, args.k_max, args.scene_cache_dir, args.crop_dir) for sc in scenes]
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as ex:
        results = list(ex.map(process_scene_proposals, tasks))

    r1_by_scene = {r["scene"]: r["r1_tracks"] for r in results}
    r3_by_scene = {r["scene"]: r["r3_completions"] for r in results}
    r4_by_scene = {r["scene"]: r["r4_parent_proposals"] for r in results}
    r1_queries = [q for r in results for q in r["r1_r2_queries"]]
    r4_queries = [q for r in results for q in r["r4_queries"]]

    (out_dir / f"{args.split_tag}_r1_tracks.json").write_text(json.dumps(r1_by_scene, indent=2))
    (out_dir / f"{args.split_tag}_r3_completions.json").write_text(json.dumps(r3_by_scene, indent=2))
    (out_dir / f"{args.split_tag}_r4_subtracks.json").write_text(json.dumps(r4_by_scene, indent=2))

    with open(out_dir / f"{args.split_tag}_r1_r2_queries.jsonl", "w") as f:
        for q in r1_queries:
            f.write(json.dumps(q) + "\n")
    with open(out_dir / f"{args.split_tag}_r4_queries.jsonl", "w") as f:
        for q in r4_queries:
            f.write(json.dumps(q) + "\n")

    summary = {
        "split_tag": args.split_tag,
        "n_scenes": len(scenes),
        "k_max_per_scene": args.k_max,
        "r1_total_before_cap": sum(r["n_r1_before_cap"] for r in results),
        "r1_total_kept_tracks": sum(len(r["r1_tracks"]) for r in results),
        "r1_total_frame_masks": sum(sum(t["length"] for t in r["r1_tracks"]) for r in results),
        "r1_scenes_with_new_tracks": sum(1 for r in results if len(r["r1_tracks"]) > 0),
        "r1_r2_crop_queries": len(r1_queries),
        "r3_total_completed_frames": sum(len(r["r3_completions"]) for r in results),
        "r3_unique_b0_objects_extended": sum(len({c["oid"] for c in r["r3_completions"]}) for r in results),
        "r3_scenes_with_completions": sum(1 for r in results if len(r["r3_completions"]) > 0),
        "r4_candidate_parents": sum(len(r["r4_parent_proposals"]) for r in results),
        "r4_cross_side_candidate_parents": sum(sum(1 for p in r["r4_parent_proposals"] if p["is_cross_side"]) for r in results),
        "r4_subtrack_crop_queries": len(r4_queries),
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / f"{args.split_tag}_proposal_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[stageB {args.split_tag}] DONE: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
