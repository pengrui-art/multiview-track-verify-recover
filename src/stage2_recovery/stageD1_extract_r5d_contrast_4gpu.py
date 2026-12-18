#!/usr/bin/env python3
"""Stage D1 (4-GPU, ZERO GT, exact float32 CPU-buffered DINOv3 + 65,536-px chunked dot product):
Extract independent cross-time object-vs-surrounding-background contrastive evidence for ALL R4 candidates:
  - Channel 1: Dense cross-time Pi3 + DINOv3 ViT-H/16+ semantic change on object mask vs
    scale-matched non-object surrounding ring (excluding all other R4 candidates).
  - Channel 2: Up to 2 representative frames/track + matched adjacent same-scale non-object
    background negative-control box + identical red-box crop rendering for frozen Qwen3.5-4B.

Reuses bit-exact Pi3 geometry cached by Stage A (`--pi3-geo-dir/<scene>.pt`) when present,
avoiding reloading/re-running Pi3 while guaranteeing 0.0 numerical drift.
Atomic per-scene .tmp -> os.replace checkpointing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mask_utils
import torch
import torch.nn.functional as F

WORK_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
FRAMES_ROOT = WORK_OFFICIAL / "cache/scenediff_frames"
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from stageA_extract_geo_dino_4gpu import build_scenediff_engine, project_frame_pair_gpu  # noqa: E402
from utils import get_img_coor, load_images_as_tensor_from_list  # noqa: E402

Q_PLACE_VER = (
    'Image 1 shows an object (inside the red box) in one capture of a scene. '
    'Image 2 shows the same place, marked by the red box, in the other capture. '
    'Answer "same" if this object is still at this place in image 2, or "changed" '
    'if it is not there (it was removed or moved away; if image 1 is from the later '
    'capture: it was not there before). Answer with one word.'
)

GROW = 1.8
MIN_SIDE = 0.18
MAX_PIX = 384


def decode_mask(m) -> np.ndarray:
    if isinstance(m, dict):
        return mask_utils.decode(m).astype(bool)
    return np.asarray(m, dtype=bool)


def bbox_px_from_mask(m: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(m)
    if ys.size == 0:
        return 0, 0, 1, 1
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def px_to_1000(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> list[int]:
    return [
        max(0, min(1000, int(round(1000.0 * x1 / max(W, 1))))),
        max(0, min(1000, int(round(1000.0 * y1 / max(H, 1))))),
        max(0, min(1000, int(round(1000.0 * x2 / max(W, 1))))),
        max(0, min(1000, int(round(1000.0 * y2 / max(H, 1))))),
    ]


def dilate_bool_gpu(m_t: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return m_t
    k = 2 * radius + 1
    x = m_t.float().unsqueeze(0).unsqueeze(0)
    y = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)
    return y[0, 0] > 0.5


def robust_proj_bbox_1000(u_vals: torch.Tensor, v_vals: torch.Tensor, W: int, H: int) -> list[int]:
    uf = u_vals.float()
    vf = v_vals.float()
    if uf.numel() >= 4:
        q = torch.tensor([0.05, 0.95], device=uf.device)
        qu = torch.quantile(uf, q)
        qv = torch.quantile(vf, q)
        x1, x2 = float(qu[0].item()), float(qu[1].item()) + 1.0
        y1, y2 = float(qv[0].item()), float(qv[1].item()) + 1.0
    else:
        x1, x2 = float(uf.min().item()), float(uf.max().item()) + 1.0
        y1, y2 = float(vf.min().item()), float(vf.max().item()) + 1.0
    x2 = max(x1 + 1.0, x2)
    y2 = max(y1 + 1.0, y2)
    return px_to_1000(x1, y1, x2, y2, W, H)


def render_redbox_crop(img_path: Path, bbox_1000: list[int], out_path: Path):
    if out_path.exists():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    x1 = max(0.0, min(W - 1.0, float(bbox_1000[0]) * W / 1000.0))
    y1 = max(0.0, min(H - 1.0, float(bbox_1000[1]) * H / 1000.0))
    x2 = max(x1 + 1.0, min(float(W), float(bbox_1000[2]) * W / 1000.0))
    y2 = max(y1 + 1.0, min(float(H), float(bbox_1000[3]) * H / 1000.0))

    bw = x2 - x1
    bh = y2 - y1
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    cw = min(float(W), max(bw * GROW, MIN_SIDE * W))
    ch = min(float(H), max(bh * GROW, MIN_SIDE * H))
    cx1 = max(0.0, min(float(W) - cw, cx - 0.5 * cw))
    cy1 = max(0.0, min(float(H) - ch, cy - 0.5 * ch))
    cx2 = min(float(W), cx1 + cw)
    cy2 = min(float(H), cy1 + ch)
    ix1, iy1 = int(math.floor(cx1)), int(math.floor(cy1))
    ix2, iy2 = max(ix1 + 1, int(math.ceil(cx2))), max(iy1 + 1, int(math.ceil(cy2)))
    assert 0 <= ix1 <= x1 + 1e-4 and x2 - 1e-4 <= ix2 <= W
    assert 0 <= iy1 <= y1 + 1e-4 and y2 - 1e-4 <= iy2 <= H

    crop = im.crop((ix1, iy1, ix2, iy2))
    cw_i, ch_i = crop.size
    scale = min(1.0, float(MAX_PIX) / float(max(cw_i, ch_i, 1)))
    if scale < 1.0:
        crop = crop.resize((max(1, int(round(cw_i * scale))), max(1, int(round(ch_i * scale)))), Image.BICUBIC)
    rx1 = max(0.0, (x1 - float(ix1)) * scale)
    ry1 = max(0.0, (y1 - float(iy1)) * scale)
    rx2 = min(float(crop.size[0] - 1), (x2 - float(ix1)) * scale)
    ry2 = min(float(crop.size[1] - 1), (y2 - float(iy1)) * scale)
    assert rx2 >= rx1 and ry2 >= ry1
    draw = ImageDraw.Draw(crop)
    width_px = max(2, int(round(min(crop.size) * 0.012)))
    draw.rectangle([rx1, ry1, rx2, ry2], outline=(255, 0, 0), width=width_px)
    tmp_p = out_path.with_suffix(".tmp.jpg")
    crop.save(tmp_p, quality=92)
    os.replace(tmp_p, out_path)


def extract_scene_contrast(
    sd,
    feat_cache: dict,
    split_tag: str,
    scene: str,
    r4_dir: Path,
    pi3_geo_dir: Path | None,
    out_pkl: Path,
    crop_dir: Path,
) -> dict:
    t0 = time.time()
    np.random.seed(42)
    torch.manual_seed(42)
    feat_cache.clear()
    torch.cuda.empty_cache()

    sdir = FRAMES_ROOT / scene
    v1_paths = sorted((sdir / "video1_frames").glob("*.jpg"))
    v2_paths = sorted((sdir / "video2_frames").glob("*.jpg"))
    n1, n2 = len(v1_paths), len(v2_paths)
    all_paths = v1_paths + v2_paths
    file_list = [str(p) for p in all_paths]

    d4 = pickle.load(open(r4_dir / scene / "object_masks.pkl", "rb"))
    o4s = sorted(k for k in d4 if isinstance(k, int))

    images = load_images_as_tensor_from_list(file_list)[None].to(sd.device)
    H, W = images.shape[-2:]
    assert (H, W) == (int(d4["H"]), int(d4["W"]))

    # Load exact Stage A Pi3 geometry cache if available; else run Pi3
    pi3_pt = (pi3_geo_dir / f"{scene}.pt") if pi3_geo_dir is not None else None
    used_pi3_cache = False
    if pi3_pt is not None and pi3_pt.exists():
        geo = torch.load(pi3_pt, map_location="cpu", weights_only=False)
        assert (int(geo["H"]), int(geo["W"]), int(geo["n1"]), int(geo["n2"])) == (H, W, n1, n2)
        intrinsic = geo["intrinsic"].to(sd.device)
        poses = geo["poses"].to(sd.device)
        depth_sq = geo["depth_sq"].to(sd.device)
        pi3_masks = geo["pi3_masks"].to(sd.device)
        used_pi3_cache = True
    else:
        if sd.geometry_model.model is None:
            sd.geometry_model._load_pi3_model()
        res = sd.geometry_model.estimate_depth_and_poses(images)
        intrinsic = sd.geometry_model.compute_intrinsics(res, file_list, H, W)
        depth_map, _, poses, _ = sd.geometry_model.normalize_scene_scale(
            res["point_map"][0].cpu().numpy(),
            res["depth_map"],
            res["poses"],
        )
        pi3_masks = sd.geometry_model.get_valid_depth_masks(res)
        depth_sq = depth_map[0, :, :, :, 0]
        del res
        torch.cuda.empty_cache()

    img_coors = get_img_coor(H, W).to(sd.device)

    # Exact float32 CPU-buffered DINOv3 dense normalized features
    dino_maps_cpu = []
    for idx in range(n1 + n2):
        img_np = images[0][idx].permute(1, 2, 0).cpu().numpy()
        f_map = sd.semantic_model.extract_features(img_np)
        f_norm = F.normalize(f_map.float(), dim=0).detach().cpu()
        dino_maps_cpu.append(f_norm)
        del f_map, f_norm
    feat_cache.clear()
    del images
    torch.cuda.empty_cache()

    frame_objs: dict[int, list[tuple[int, int, int, torch.Tensor, tuple[int, int, int, int], int]]] = {}
    r4_count_by_idx = [torch.zeros((H, W), dtype=torch.int16, device=sd.device) for _ in range(n1 + n2)]
    for oid in o4s:
        for v_i, vk in ((1, "video_1"), (2, "video_2")):
            for fk, ent in sorted(d4[oid].get(vk, {}).items(), key=lambda x: int(x[0])):
                fi = int(fk)
                idx = fi if v_i == 1 else (n1 + fi)
                m_np = decode_mask(ent["mask"])
                area_px = int(m_np.sum())
                if area_px <= 0:
                    continue
                bb_px = bbox_px_from_mask(m_np)
                m_t = torch.from_numpy(m_np).to(sd.device)
                r4_count_by_idx[idx] += m_t.to(torch.int16)
                frame_objs.setdefault(idx, []).append((oid, v_i, fi, m_t, bb_px, area_px))

    frame_evidence: dict[tuple[int, int, int], dict] = {}

    for src_idx, obj_list in sorted(frame_objs.items()):
        v_src = 1 if src_idx < n1 else 2
        opp_range = list(range(n1, n1 + n2)) if v_src == 1 else list(range(0, n1))
        valid_src = pi3_masks[src_idx]
        z_src = depth_sq[src_idx]
        f_src_dino = dino_maps_cpu[src_idx].to(sd.device)
        cnt_map = r4_count_by_idx[src_idx]

        obj_pre = []
        for oid, v_i, fi, m_t, bb_px, area_px in obj_list:
            sqrt_a = math.sqrt(float(area_px))
            r_gap = max(2, min(6, int(round(0.08 * sqrt_a))))
            r_pad = max(6, min(36, int(round(0.35 * sqrt_a))))
            m_inner = dilate_bool_gpu(m_t, r_gap)
            m_outer = dilate_bool_gpu(m_t, r_gap + r_pad)
            other_cands = (cnt_map - m_t.to(torch.int16)) > 0
            m_ring = m_outer & (~m_inner) & (~other_cands)

            obj_z_vals = z_src[m_t & valid_src]
            ring_z_vals = z_src[m_ring & valid_src]
            med_z_obj = float(torch.median(obj_z_vals).item()) if obj_z_vals.numel() >= 4 else None
            med_z_ring = float(torch.median(ring_z_vals).item()) if ring_z_vals.numel() >= 8 else None
            if med_z_obj is not None and med_z_ring is not None:
                rel_z_diff = abs(med_z_obj - med_z_ring) / max(med_z_obj, 0.5)
            else:
                rel_z_diff = 9.99

            obj_pre.append({
                "oid": oid,
                "v_i": v_i,
                "fi": fi,
                "m_t": m_t,
                "m_ring": m_ring,
                "bb_px": bb_px,
                "area_px": area_px,
                "ring_px": int(m_ring.sum().item()),
                "med_z_obj": med_z_obj,
                "med_z_ring": med_z_ring,
                "rel_z_diff": rel_z_diff,
                "valid_views": [],
                "best_obj_view": None,
            })

        for opp_idx in opp_range:
            f_opp = opp_idx - n1 if v_src == 1 else opp_idx
            u_i, v_i_p, in_b, z_proj, z_tgt = project_frame_pair_gpu(
                intrinsic[0, src_idx], poses[0, src_idx], z_src,
                intrinsic[0, opp_idx], poses[0, opp_idx], depth_sq[opp_idx],
                img_coors, H, W,
            )
            in_b_v = in_b & valid_src
            delta = torch.clamp(0.05 * torch.maximum(z_proj, z_tgt), min=0.02)
            is_occ = in_b_v & (z_tgt < z_proj - delta)
            is_vis = in_b_v & (~is_occ)

            dissim = torch.zeros((H, W), dtype=torch.float32, device=sd.device)
            vy, vx = torch.where(is_vis)
            if vy.numel() > 0:
                f_opp_dino = dino_maps_cpu[opp_idx].to(sd.device)
                ty = v_i_p[vy, vx]
                tx = u_i[vy, vx]
                n_vis_tot = vy.numel()
                chunk = 65536
                for st in range(0, n_vis_tot, chunk):
                    ed = min(st + chunk, n_vis_tot)
                    y_c, x_c = vy[st:ed], vx[st:ed]
                    cos_v = (f_src_dino[:, y_c, x_c] * f_opp_dino[:, ty[st:ed], tx[st:ed]]).sum(dim=0)
                    dissim[y_c, x_c] = torch.clamp(0.5 * (1.0 - cos_v), 0.0, 1.0)
                del f_opp_dino

            for rec in obj_pre:
                m_t = rec["m_t"]
                m_ring = rec["m_ring"]
                area_px = rec["area_px"]
                ring_px = rec["ring_px"]

                obj_ib_m = m_t & in_b_v
                obj_vis_m = m_t & is_vis
                n_obj_ib = int(obj_ib_m.sum().item())
                n_obj_vis = int(obj_vis_m.sum().item())
                if n_obj_vis == 0:
                    continue
                ib_obj = n_obj_ib / float(area_px)
                vis_obj = n_obj_vis / float(area_px)
                d_obj = float(dissim[obj_vis_m].mean().item())

                prev_best = rec["best_obj_view"]
                if prev_best is None or (vis_obj, ib_obj) > (prev_best[0], prev_best[1]):
                    opp_bb = robust_proj_bbox_1000(u_i[obj_ib_m], v_i_p[obj_ib_m], W, H)
                    rec["best_obj_view"] = (vis_obj, ib_obj, f_opp, d_obj, opp_bb)

                if vis_obj >= 0.30 and n_obj_vis >= 16 and ring_px >= 32 and rec["rel_z_diff"] <= 0.45:
                    ring_vis_m = m_ring & is_vis
                    n_ring_vis = int(ring_vis_m.sum().item())
                    vis_ring = n_ring_vis / float(ring_px)
                    if vis_ring >= 0.30 and n_ring_vis >= 32:
                        d_ring = float(dissim[ring_vis_m].mean().item())
                        joint_w = vis_obj * vis_ring
                        rec["valid_views"].append((joint_w, vis_obj, vis_ring, d_obj, d_ring, f_opp))

        del f_src_dino
        torch.cuda.empty_cache()

        for rec in obj_pre:
            vviews = sorted(rec["valid_views"], key=lambda x: -x[0])[:3]
            if vviews:
                wsum = sum(x[0] for x in vviews)
                d_obj_m = sum(x[0] * x[3] for x in vviews) / wsum
                d_ring_m = sum(x[0] * x[4] for x in vviews) / wsum
                vis_obj_m = sum(x[0] * x[1] for x in vviews) / wsum
                vis_ring_m = sum(x[0] * x[2] for x in vviews) / wsum
                delta_dino = max(-1.0, min(1.0, (d_obj_m - d_ring_m) / max(1.0 - d_ring_m, 0.20)))
                dino_ring_valid = True
            else:
                dino_ring_valid = False
                d_ring_m = None
                vis_ring_m = 0.0
                delta_dino = 0.0
                if rec["best_obj_view"] is not None and rec["best_obj_view"][0] >= 0.30:
                    vis_obj_m = rec["best_obj_view"][0]
                    d_obj_m = rec["best_obj_view"][3]
                else:
                    vis_obj_m = rec["best_obj_view"][0] if rec["best_obj_view"] is not None else 0.0
                    d_obj_m = None

            bov = rec["best_obj_view"]
            frame_evidence[(rec["oid"], rec["v_i"], rec["fi"])] = {
                "oid": rec["oid"],
                "video": rec["v_i"],
                "frame": rec["fi"],
                "area_px": rec["area_px"],
                "bb_px": rec["bb_px"],
                "bb_1000": px_to_1000(*rec["bb_px"], W, H),
                "med_z_obj": round(rec["med_z_obj"], 4) if rec["med_z_obj"] is not None else None,
                "rel_z_diff_ring": round(rec["rel_z_diff"], 4),
                "dino_ring_valid": dino_ring_valid,
                "n_valid_opp_views": len(vviews),
                "d_obj": round(d_obj_m, 6) if d_obj_m is not None else None,
                "d_ring": round(d_ring_m, 6) if d_ring_m is not None else None,
                "vis_obj": round(vis_obj_m, 4),
                "vis_ring": round(vis_ring_m, 4),
                "delta_dino": round(delta_dino, 6),
                "best_opp_frame": int(bov[2]) if bov is not None else None,
                "best_opp_vis": round(float(bov[0]), 4) if bov is not None else 0.0,
                "best_opp_ib": round(float(bov[1]), 4) if bov is not None else 0.0,
                "best_opp_bb_1000": bov[4] if bov is not None else None,
            }

    queries_obj = []
    queries_bg = []
    rep_meta_by_oid = {}
    proj_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_proj(src_idx: int, opp_idx: int):
        key = (src_idx, opp_idx)
        if key not in proj_cache:
            u_i, v_i_p, in_b, z_proj, z_tgt = project_frame_pair_gpu(
                intrinsic[0, src_idx], poses[0, src_idx], depth_sq[src_idx],
                intrinsic[0, opp_idx], poses[0, opp_idx], depth_sq[opp_idx],
                img_coors, H, W,
            )
            in_b_v = in_b & pi3_masks[src_idx]
            delta = torch.clamp(0.05 * torch.maximum(z_proj, z_tgt), min=0.02)
            is_vis = in_b_v & (~(z_tgt < z_proj - delta))
            proj_cache[key] = (u_i, v_i_p, in_b_v, is_vis)
        return proj_cache[key]

    mask_gpu_map = {(oid, v_i, fi): m_t for idx, lst in frame_objs.items() for oid, v_i, fi, m_t, _, _ in lst}
    compass_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    for oid in o4s:
        ev_v1 = [frame_evidence[(oid, 1, int(f))] for f in sorted(d4[oid].get("video_1", {}).keys(), key=int) if (oid, 1, int(f)) in frame_evidence]
        ev_v2 = [frame_evidence[(oid, 2, int(f))] for f in sorted(d4[oid].get("video_2", {}).keys(), key=int) if (oid, 2, int(f)) in frame_evidence]

        def rank_key(ev):
            return (ev["best_opp_vis"] >= 0.30 and ev["best_opp_ib"] >= 0.50, ev["area_px"] * max(ev["best_opp_vis"], 0.05), -ev["frame"])

        reps = []
        if ev_v1 and ev_v2:
            reps.append(max(ev_v1, key=rank_key))
            reps.append(max(ev_v2, key=rank_key))
        else:
            side_evs = ev_v1 if ev_v1 else ev_v2
            if side_evs:
                first = max(side_evs, key=rank_key)
                reps.append(first)
                if len(side_evs) >= 2:
                    rest = [e for e in side_evs if e["frame"] != first["frame"]]
                    second = max(
                        rest,
                        key=lambda e: (
                            e["best_opp_vis"] >= 0.30 and e["best_opp_ib"] >= 0.50,
                            abs(e["frame"] - first["frame"]) >= 2,
                            e["area_px"] * max(e["best_opp_vis"], 0.05),
                            -e["frame"],
                        ),
                    )
                    reps.append(second)

        oid_reps_info = []
        for ev in reps:
            v_i, fi = ev["video"], ev["frame"]
            f_opp = ev["best_opp_frame"]
            if f_opp is None or ev["best_opp_vis"] < 0.30 or ev["best_opp_ib"] < 0.50:
                oid_reps_info.append({"video": v_i, "frame": fi, "obj_vlm_valid": False, "bg_vlm_valid": False})
                continue

            src_idx = fi if v_i == 1 else (n1 + fi)
            opp_idx = (n1 + f_opp) if v_i == 1 else f_opp
            src_img = all_paths[src_idx]
            opp_img = all_paths[opp_idx]

            qid_obj = f"{scene}|o{oid}|{v_i}:{fi}->opp{f_opp}|obj"
            c_obj_src = crop_dir / split_tag / scene / f"o{oid}_v{v_i}_f{fi}_obj_src.jpg"
            c_obj_opp = crop_dir / split_tag / scene / f"o{oid}_v{v_i}_f{fi}_obj_opp.jpg"
            render_redbox_crop(src_img, ev["bb_1000"], c_obj_src)
            render_redbox_crop(opp_img, ev["best_opp_bb_1000"], c_obj_opp)
            queries_obj.append({
                "id": qid_obj,
                "item": f"{scene}|o{oid}|{v_i}:{fi}",
                "group": scene,
                "task": "crop",
                "role": "obj",
                "oid": oid,
                "video": v_i,
                "frame": fi,
                "opp_frame": f_opp,
                "images": [str(c_obj_src), str(c_obj_opp)],
                "q": Q_PLACE_VER,
            })

            x1, y1, x2, y2 = ev["bb_px"]
            bw = max(8, x2 - x1)
            bh = max(8, y2 - y1)
            u_i, v_i_p, in_b_v, is_vis = get_proj(src_idx, opp_idx)
            m_self = mask_gpu_map[(oid, v_i, fi)]
            other_cands = (r4_count_by_idx[src_idx] - m_self.to(torch.int16)) > 0
            valid_src = pi3_masks[src_idx]
            z_src = depth_sq[src_idx]
            med_z_obj = ev["med_z_obj"]

            best_bg = None
            for gap_f in (0.15, 0.30):
                gx = max(4, int(round(gap_f * bw)))
                gy = max(4, int(round(gap_f * bh)))
                for dx, dy in compass_dirs:
                    bx1 = x1 + dx * (bw + gx) if dx != 0 else x1
                    by1 = y1 + dy * (bh + gy) if dy != 0 else y1
                    bx2 = bx1 + bw
                    by2 = by1 + bh
                    if bx1 < 0 or by1 < 0 or bx2 > W or by2 > H:
                        continue
                    if m_self[by1:by2, bx1:bx2].any():
                        continue
                    box_area = float(bw * bh)
                    other_ov = float(other_cands[by1:by2, bx1:bx2].sum().item()) / box_area
                    if other_ov >= 0.10:
                        continue
                    v_sub = valid_src[by1:by2, bx1:bx2]
                    if float(v_sub.sum().item()) / box_area < 0.50:
                        continue
                    if med_z_obj is None:
                        continue
                    med_z_bg = float(torch.median(z_src[by1:by2, bx1:bx2][v_sub]).item())
                    rel_zd = abs(med_z_bg - med_z_obj) / max(med_z_obj, 0.5)
                    if rel_zd > 0.45:
                        continue
                    ib_sub = in_b_v[by1:by2, bx1:bx2]
                    vis_sub = is_vis[by1:by2, bx1:bx2]
                    bg_ib = float(ib_sub.sum().item()) / box_area
                    bg_vis = float(vis_sub.sum().item()) / box_area
                    if bg_ib < 0.50 or bg_vis < 0.30:
                        continue
                    score_bg = bg_vis - 0.5 * rel_zd - 2.0 * other_ov
                    if best_bg is None or score_bg > best_bg[0]:
                        bg_src_1000 = px_to_1000(bx1, by1, bx2, by2, W, H)
                        bg_opp_1000 = robust_proj_bbox_1000(u_i[by1:by2, bx1:bx2][ib_sub], v_i_p[by1:by2, bx1:bx2][ib_sub], W, H)
                        best_bg = (score_bg, bg_src_1000, bg_opp_1000, bg_vis, bg_ib, rel_zd, other_ov)
                if best_bg is not None:
                    break

            if best_bg is not None:
                _, bg_src_1000, bg_opp_1000, bg_vis, bg_ib, rel_zd, other_ov = best_bg
                qid_bg = f"{scene}|o{oid}|{v_i}:{fi}->opp{f_opp}|bg"
                c_bg_src = crop_dir / split_tag / scene / f"o{oid}_v{v_i}_f{fi}_bg_src.jpg"
                c_bg_opp = crop_dir / split_tag / scene / f"o{oid}_v{v_i}_f{fi}_bg_opp.jpg"
                render_redbox_crop(src_img, bg_src_1000, c_bg_src)
                render_redbox_crop(opp_img, bg_opp_1000, c_bg_opp)
                queries_bg.append({
                    "id": qid_bg,
                    "item": f"{scene}|o{oid}|{v_i}:{fi}|bg",
                    "group": scene,
                    "task": "crop",
                    "role": "bg",
                    "oid": oid,
                    "video": v_i,
                    "frame": fi,
                    "opp_frame": f_opp,
                    "images": [str(c_bg_src), str(c_bg_opp)],
                    "q": Q_PLACE_VER,
                })
                oid_reps_info.append({
                    "video": v_i,
                    "frame": fi,
                    "opp_frame": f_opp,
                    "obj_vlm_valid": True,
                    "bg_vlm_valid": True,
                    "qid_obj": qid_obj,
                    "qid_bg": qid_bg,
                    "obj_vis": ev["best_opp_vis"],
                    "bg_vis": round(bg_vis, 4),
                    "bg_rel_z_diff": round(rel_zd, 4),
                    "bg_other_ov": round(other_ov, 4),
                })
            else:
                oid_reps_info.append({
                    "video": v_i,
                    "frame": fi,
                    "opp_frame": f_opp,
                    "obj_vlm_valid": True,
                    "bg_vlm_valid": False,
                    "qid_obj": qid_obj,
                    "qid_bg": None,
                    "obj_vis": ev["best_opp_vis"],
                })

        rep_meta_by_oid[oid] = oid_reps_info

    track_dino = {}
    for oid in o4s:
        evs = [v for (o, _, _), v in frame_evidence.items() if o == oid]
        valid_ring = [e for e in evs if e["dino_ring_valid"]]
        valid_obj = [e for e in evs if e["d_obj"] is not None]
        if valid_ring:
            wsum = sum(e["vis_obj"] * e["vis_ring"] for e in valid_ring)
            d_obj = sum(e["vis_obj"] * e["vis_ring"] * e["d_obj"] for e in valid_ring) / wsum
            d_ring = sum(e["vis_obj"] * e["vis_ring"] * e["d_ring"] for e in valid_ring) / wsum
            delta_dino = sum(e["vis_obj"] * e["vis_ring"] * e["delta_dino"] for e in valid_ring) / wsum
            ring_valid = True
        else:
            ring_valid = False
            d_ring = None
            delta_dino = 0.0
            if valid_obj:
                wsum = sum(max(e["vis_obj"], 0.05) for e in valid_obj)
                d_obj = sum(max(e["vis_obj"], 0.05) * e["d_obj"] for e in valid_obj) / wsum
            else:
                d_obj = None

        track_dino[oid] = {
            "n_frames": len(evs),
            "n_dino_ring_valid_frames": len(valid_ring),
            "dino_ring_valid": ring_valid,
            "d_obj": round(d_obj, 6) if d_obj is not None else None,
            "d_ring": round(d_ring, 6) if d_ring is not None else None,
            "delta_dino": round(delta_dino, 6),
        }

    out = {
        "scene": scene,
        "split_tag": split_tag,
        "H": H,
        "W": W,
        "n1": n1,
        "n2": n2,
        "n_r4_objects": len(o4s),
        "used_pi3_cache": used_pi3_cache,
        "track_dino": track_dino,
        "rep_meta_by_oid": rep_meta_by_oid,
        "queries_obj": queries_obj,
        "queries_bg": queries_bg,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    tmp_pkl = out_pkl.with_suffix(".tmp.pkl")
    with open(tmp_pkl, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_pkl, out_pkl)
    del dino_maps_cpu
    torch.cuda.empty_cache()
    return out


def is_scene_done(out_pkl: Path) -> bool:
    if not out_pkl.exists():
        return False
    try:
        d = pickle.load(open(out_pkl, "rb"))
        for q in d.get("queries_obj", []) + d.get("queries_bg", []):
            for im_p in q.get("images", []):
                if not Path(im_p).exists():
                    return False
        return "track_dino" in d and "rep_meta_by_oid" in d
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-tag", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--r4-dir", required=True)
    ap.add_argument("--pi3-geo-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--crop-dir", required=True)
    ap.add_argument("--summary-out", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    scenes_all = json.loads(Path(args.scenes).read_text())
    k, n = map(int, args.shard.split("/"))
    my_scenes = [sc for i, sc in enumerate(scenes_all) if i % n == k]
    out_dir = Path(args.out_dir) / args.split_tag
    crop_dir = Path(args.crop_dir)
    r4_dir = Path(args.r4_dir)
    pi3_geo_dir = Path(args.pi3_geo_dir) if args.pi3_geo_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)

    sd = None
    feat_cache = None
    t0 = time.time()
    n_run = n_skip = n_pi3_cached = 0
    for sc in my_scenes:
        out_pkl = out_dir / f"{sc}.pkl"
        if (not args.force) and is_scene_done(out_pkl):
            n_skip += 1
            continue
        if sd is None:
            load_pi3 = pi3_geo_dir is None
            sd, feat_cache = build_scenediff_engine("cuda", load_pi3=load_pi3)
        res = extract_scene_contrast(sd, feat_cache, args.split_tag, sc, r4_dir, pi3_geo_dir, out_pkl, crop_dir)
        n_run += 1
        if res["used_pi3_cache"]:
            n_pi3_cached += 1
        print(
            f"[stageD1 {args.split_tag} shard={args.shard}] {sc}: "
            f"r4={res['n_r4_objects']} q_obj={len(res['queries_obj'])} q_bg={len(res['queries_bg'])} "
            f"pi3_cache={res['used_pi3_cache']} wall={res['wall_sec']}s",
            flush=True,
        )

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    summary = {
        "split_tag": args.split_tag,
        "shard": args.shard,
        "n_scenes_shard": len(my_scenes),
        "n_run": n_run,
        "n_skip": n_skip,
        "n_pi3_cached": n_pi3_cached,
        "peak_vram_gib": round(peak_gb, 3),
        "wall_sec": round(time.time() - t0, 2),
    }
    if args.summary_out:
        Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
