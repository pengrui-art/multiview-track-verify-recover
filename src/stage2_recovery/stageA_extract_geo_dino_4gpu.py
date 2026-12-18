#!/usr/bin/env python3
"""Stage A (4-GPU, ZERO GT, exact float32 CPU-buffered DINOv3):
Extract unlabeled SceneDiff geometry (Pi3), native SceneDiff cost maps & cluster_cost,
DINOv3 ViT-H/16+ descriptors, opposite-time counterfactual visibility, within-video
bidirectional projection edges, and R3 incomplete-B0 links.

Also saves lightweight per-scene Pi3 geometry (intrinsic, poses, depth_sq, pi3_masks)
to `--pi3-geo-dir/<scene>.pt` so Stage D1 reuses bit-exact geometry without reloading Pi3.
Atomic .tmp -> os.replace checkpointing per scene; safe resume.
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
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
import torch
import torch.nn.functional as F
import yaml

WORK_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
REPO_ROOT = WORK_OFFICIAL / "repos/scene_diff"
FRAMES_ROOT = WORK_OFFICIAL / "cache/scenediff_frames"
B0_PRED_ROOT = WORK_OFFICIAL / "outputs/scenediff_pred"
DINOV3_HF_DIR = WORK_OFFICIAL / "checkpoints/dinov3-vith16plus-pretrain-lvd1689m"
PI3_DIR = WORK_OFFICIAL / "checkpoints/Pi3"

sys.path.insert(0, str(REPO_ROOT))
from utils import get_img_coor, get_valid_points, load_images_as_tensor_from_list  # noqa: E402


def build_scenediff_engine(device: str = "cuda", load_pi3: bool = True):
    """Instantiate SceneDiff with verified local Pi3 & HF DINOv3 ViT-H/16+ (zero downloads)."""
    cfg_path = REPO_ROOT / "configs/scenediff_config.yml"
    config = yaml.safe_load(cfg_path.read_text())
    config["models"]["pi3"]["name"] = str(PI3_DIR)
    config["cache"]["use_cache"] = False
    config["cache"]["save_cache"] = False
    config["visualization"]["vis_pc"] = False
    config["visualization"]["save_detections"] = False
    config["visualization"]["save_gt_visualization"] = False

    import modules.semantic_model as sm
    from transformers import DINOv3ViTModel

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    feat_cache: dict = {}

    def load_hf(self):
        feat_cache.clear()
        if self.model is None:
            self.model = DINOv3ViTModel.from_pretrained(str(DINOV3_HF_DIR), local_files_only=True).to(self.device).eval()

    def cleanup_hf(self):
        feat_cache.clear()

    def feat_hf(img_np, model):
        key = (id(model), img_np.shape, hashlib.blake2b(np.ascontiguousarray(img_np).tobytes(), digest_size=16).digest())
        cached_cpu = feat_cache.get(key)
        if cached_cpu is not None:
            return cached_cpu.to(model.device)
        H, W = img_np.shape[:2]
        x = torch.tensor(img_np).float().permute(2, 0, 1)[None]
        h, w = math.ceil(H / 16) * 16, math.ceil(W / 16) * 16
        x = (F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False) - mean) / std
        with torch.no_grad():
            out = model(pixel_values=x.to(model.device)).last_hidden_state
        t = out[:, 1 + model.config.num_register_tokens :]
        t = t.reshape(1, h // 16, w // 16, -1).permute(0, 3, 1, 2)
        feat = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0]
        feat_cache[key] = feat.detach().cpu()
        return feat

    sm.SemanticModel._load_dinov3_model = load_hf
    sm.SemanticModel.cleanup = cleanup_hf
    sm.predict_dinov3_feat = feat_hf

    from modules.scenediff import SceneDiff

    sd = SceneDiff(config, device=device)
    if load_pi3:
        sd.geometry_model._load_pi3_model()
    sd.semantic_model._load_dinov3_model()
    return sd, feat_cache


def project_frame_pair_gpu(
    K_src: torch.Tensor,
    pose_src: torch.Tensor,
    depth_src: torch.Tensor,
    K_tgt: torch.Tensor,
    pose_tgt: torch.Tensor,
    depth_tgt: torch.Tensor,
    img_coors: torch.Tensor,
    H: int,
    W: int,
):
    pts_w = get_valid_points(depth_src.view(1, H, W), pose_src, img_coors, K_src).to(K_src.device)
    h_pts = torch.cat((pts_w, torch.ones_like(pts_w[..., :1])), dim=-1).view(-1, 4)
    pts_tgt = (torch.inverse(pose_tgt) @ h_pts.t().float()).t()[..., :3]
    uvz = (K_tgt @ pts_tgt.t()).t()
    z_proj = uvz[:, 2]
    z_safe = torch.where(z_proj.abs() > 1e-6, z_proj, torch.ones_like(z_proj))
    u = uvz[:, 0] / z_safe
    v = uvz[:, 1] / z_safe
    in_b = (z_proj > 1e-4) & (u >= 0) & (u < W - 0.5) & (v >= 0) & (v < H - 0.5)
    u_i = torch.clamp(torch.round(u).long(), 0, W - 1)
    v_i = torch.clamp(torch.round(v).long(), 0, H - 1)
    z_tgt = depth_tgt.view(H, W)[v_i, u_i]
    return u_i.view(H, W), v_i.view(H, W), in_b.view(H, W), z_proj.view(H, W), z_tgt.view(H, W)


def bbox_1000_from_mask(m_bool: np.ndarray) -> tuple[list[int], int]:
    H, W = m_bool.shape
    ys, xs = np.where(m_bool)
    if ys.size == 0:
        return [0, 0, 0, 0], 0
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    b1000 = [
        int(round(1000.0 * x1 / max(W, 1))),
        int(round(1000.0 * y1 / max(H, 1))),
        int(round(1000.0 * (x2 + 1) / max(W, 1))),
        int(round(1000.0 * (y2 + 1) / max(H, 1))),
    ]
    b1000 = [max(0, min(1000, b1000[0])), max(0, min(1000, b1000[1])), max(0, min(1000, b1000[2])), max(0, min(1000, b1000[3]))]
    touches = int(x1 <= 2) + int(x2 >= W - 3) + int(y1 <= 2) + int(y2 >= H - 3)
    return b1000, touches


def extract_one_scene(sd, feat_cache: dict, scene_name: str, out_pkl: Path, pi3_geo_pt: Path) -> dict:
    t0 = time.time()
    np.random.seed(42)
    torch.manual_seed(42)
    feat_cache.clear()
    torch.cuda.empty_cache()

    sdir = FRAMES_ROOT / scene_name
    v1_paths = sorted((sdir / "video1_frames").glob("*.jpg"))
    v2_paths = sorted((sdir / "video2_frames").glob("*.jpg"))
    n1, n2 = len(v1_paths), len(v2_paths)
    file_list = [str(p) for p in v1_paths + v2_paths]

    sam_list = pickle.load(open(sdir / "sam_masks.pkl", "rb"))
    assert len(sam_list) == n1 + n2
    b0_data = pickle.load(open(B0_PRED_ROOT / scene_name / "object_masks.pkl", "rb"))

    # Stage 1–4: Pi3 geometry (exact SceneDiff)
    images = load_images_as_tensor_from_list(file_list)[None].to(sd.device)
    H, W = images.shape[-2:]
    assert (H, W) == (int(b0_data["H"]), int(b0_data["W"])), f"HW mismatch {scene_name}: {(H, W)} vs {(b0_data['H'], b0_data['W'])}"
    assert sam_list[0].shape == (H, W)

    res = sd.geometry_model.estimate_depth_and_poses(images)
    intrinsic = sd.geometry_model.compute_intrinsics(res, file_list, H, W)
    depth_map, point_map, poses, voxel_size = sd.geometry_model.normalize_scene_scale(
        res["point_map"][0].cpu().numpy(),
        res["depth_map"],
        res["poses"],
    )
    pi3_masks = sd.geometry_model.get_valid_depth_masks(res)
    del res
    torch.cuda.empty_cache()

    depth_squeezed = depth_map[0, :, :, :, 0]  # (N, H, W)

    # Save exact lightweight Pi3 geometry cache atomically for Stage D1 reuse
    pi3_geo_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_geo = str(pi3_geo_pt) + ".tmp"
    torch.save(
        {
            "scene": scene_name,
            "H": H,
            "W": W,
            "n1": n1,
            "n2": n2,
            "intrinsic": intrinsic.detach().cpu(),
            "poses": poses.detach().cpu(),
            "depth_sq": depth_squeezed.detach().cpu(),
            "pi3_masks": pi3_masks.detach().cpu(),
        },
        tmp_geo,
    )
    os.replace(tmp_geo, pi3_geo_pt)

    grid_intrinsic = torch.tensor([2.0 / W, 0, -1, 0, 2.0 / H, -1], dtype=torch.float32, device=sd.device).reshape(2, 3)
    img_coors = get_img_coor(H, W).to(sd.device)
    sim_mat = sd._compute_similarity_matrix(poses, depth_map, intrinsic, grid_intrinsic, img_coors, H, W, n1, n2)
    sim_weights = sd._compute_similarity_weights(sim_mat)
    conf_list = sd._compute_confidence_maps(images, file_list)

    # Stage 6–8a: Exact native SceneDiff cost maps, voxelization, and per-SAM cluster_cost
    dummy_out = Path("/tmp/scenediff_unused_dummy")
    total_cost_maps, total_visible_maps = sd._compute_cost_maps(
        images, sam_list, poses, depth_map, intrinsic, conf_list,
        sim_weights, pi3_masks, img_coors, grid_intrinsic,
        H, W, dummy_out, scene_name, dummy_out,
    )
    pc1_res = sd._process_point_cloud_costs(point_map[:n1], total_cost_maps[:n1], total_visible_maps[:n1], voxel_size, H, W)
    pc2_res = sd._process_point_cloud_costs(point_map[n1:], total_cost_maps[n1:], total_visible_maps[n1:], voxel_size, H, W)
    cluster_cost_1, cluster_cost_2 = sd._compute_cluster_costs(pc1_res, pc2_res, sam_list, total_visible_maps, n1, n2, H, W)
    all_cluster_costs = torch.cat([cluster_cost_1, cluster_cost_2], dim=0)
    max_score = float(sd.config["detection"]["max_score"])

    # Gather L2-normalized per-frame DINOv3 feature maps in EXACT float32 on CPU
    dino_maps_cpu = []
    for idx in range(n1 + n2):
        img_np = images[0][idx].permute(1, 2, 0).cpu().numpy()
        f_map = sd.semantic_model.extract_features(img_np)
        f_norm_cpu = F.normalize(f_map.float(), dim=0).detach().cpu()
        dino_maps_cpu.append(f_norm_cpu)
        del f_map
    feat_cache.clear()
    del images
    torch.cuda.empty_cache()

    # Decode B0 frame masks and build native-grid B0 union & parent map
    b0_oids = sorted(k for k in b0_data.keys() if k not in ("H", "W"))
    b0_masks_by_v_f: dict[tuple[int, int], list[tuple[int, np.ndarray, float]]] = defaultdict(list)
    b0_union_by_idx: dict[int, np.ndarray] = {}
    b0_obj_dino_by_v: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
    for oid in b0_oids:
        ov = b0_data[oid]
        for v_i, vk in ((1, "video_1"), (2, "video_2")):
            if vk not in ov:
                continue
            for fk, mdict in ov[vk].items():
                fi = int(fk)
                idx = fi if v_i == 1 else (n1 + fi)
                m = mask_utils.decode(mdict["mask"]).astype(bool)
                b0_masks_by_v_f[(v_i, fi)].append((int(oid), m, float(mdict["cost"])))
                if idx not in b0_union_by_idx:
                    b0_union_by_idx[idx] = m.copy()
                else:
                    b0_union_by_idx[idx] |= m

    for idx in range(n1 + n2):
        v_i = 1 if idx < n1 else 2
        fi = idx if idx < n1 else (idx - n1)
        b0_list_f = b0_masks_by_v_f.get((v_i, fi), [])
        if not b0_list_f:
            continue
        f_norm = dino_maps_cpu[idx].to(sd.device)
        for oid, bm, _ in b0_list_f:
            m_t = torch.from_numpy(bm).to(sd.device)
            if m_t.any():
                feat_m = F.normalize(f_norm[:, m_t].mean(dim=1), dim=0)
                b0_obj_dino_by_v[(int(oid), v_i)].append(feat_m)
        del f_norm
    b0_proto_dino: dict[tuple[int, int], torch.Tensor] = {}
    for k_ov, flist in b0_obj_dino_by_v.items():
        b0_proto_dino[k_ov] = F.normalize(torch.stack(flist, dim=0).mean(dim=0), dim=0)

    # Build per-SAM region descriptors & check c0_raw calibration
    regions: dict[tuple[int, int, int], dict] = {}
    reg_dino_gpu: dict[tuple[int, int, int], torch.Tensor] = {}
    max_c0_calib_err = 0.0
    n_c0_calib_checked = 0

    for idx in range(n1 + n2):
        v_i = 1 if idx < n1 else 2
        fi = idx if idx < n1 else (idx - n1)
        sam_np = sam_list[idx]
        b0_u = b0_union_by_idx.get(idx)
        cc_np = all_cluster_costs[idx].detach().cpu().numpy()
        vis_np = total_visible_maps[idx].detach().cpu().numpy().astype(bool)
        f_norm = dino_maps_cpu[idx].to(sd.device)

        u_rids = [int(r) for r in np.unique(sam_np) if r >= 0]
        b0_list_f = b0_masks_by_v_f.get((v_i, fi), [])

        for rid in u_rids:
            m = (sam_np == rid)
            area_px = int(m.sum())
            if area_px <= 0:
                continue
            b1000, touches = bbox_1000_from_mask(m)
            inter_b0 = int(np.logical_and(m, b0_u).sum()) if b0_u is not None else 0
            is_unused = (inter_b0 == 0)
            parent_oids = []
            if not is_unused:
                for oid, bm, b_cost in b0_list_f:
                    ov_o = int(np.logical_and(m, bm).sum())
                    if ov_o > 0:
                        parent_oids.append(oid)
                        if ov_o == area_px and int(bm.sum()) == area_px:
                            c0_check = float(cc_np[m].mean() / max_score)
                            max_c0_calib_err = max(max_c0_calib_err, abs(c0_check - b_cost))
                            n_c0_calib_checked += 1

            c0_raw = float(cc_np[m].mean() / max_score)
            vis_frac = float(vis_np[m].mean())
            m_t = torch.from_numpy(m).to(sd.device)
            rf = F.normalize(f_norm[:, m_t].mean(dim=1), dim=0)
            key = (v_i, fi, rid)
            reg_dino_gpu[key] = rf
            regions[key] = {
                "video": v_i,
                "frame": fi,
                "rid": rid,
                "area_px": area_px,
                "area_frac": round(area_px / float(H * W), 6),
                "bbox_1000": b1000,
                "border_touches": touches,
                "is_unused_native": is_unused,
                "parent_b0_oids": sorted(parent_oids),
                "c0_raw": round(c0_raw, 6),
                "vis_frac": round(vis_frac, 4),
                "dino_feat_f16": rf.detach().cpu().to(torch.float16).numpy(),
                "anchor_frame": None,
                "anchor_bbox_1000": None,
                "cf_in_bounds": 0.0,
                "cf_vis_share": 0.0,
                "cf_occ_frac": 0.0,
                "cf_free_frac": 0.0,
                "cf_replace_frac": 0.0,
                "cf_still_frac": 0.0,
                "cf_change_ev": 0.0,
            }
        del f_norm

    # 1) Opposite-time counterfactual projection stats for EVERY SAM region
    for src_idx in range(n1 + n2):
        v_src = 1 if src_idx < n1 else 2
        f_src = src_idx if src_idx < n1 else (src_idx - n1)
        opp_range = range(n1, n1 + n2) if v_src == 1 else range(0, n1)
        sam_src_t = torch.from_numpy(sam_list[src_idx]).to(sd.device)
        valid_src = pi3_masks[src_idx]
        f_src_dino = dino_maps_cpu[src_idx].to(sd.device)
        src_rids = [int(r) for r in np.unique(sam_list[src_idx]) if r >= 0]
        if not src_rids:
            del f_src_dino
            continue

        reg_pix = {}
        for rid in src_rids:
            m_t = (sam_src_t == rid)
            ys_t, xs_t = torch.where(m_t)
            reg_pix[rid] = (ys_t, xs_t, m_t.sum().item())

        best_cf = {rid: None for rid in src_rids}

        for opp_idx in opp_range:
            f_opp = opp_idx - n1 if v_src == 1 else opp_idx
            u_i, v_i_p, in_b, z_proj, z_tgt = project_frame_pair_gpu(
                intrinsic[0, src_idx], poses[0, src_idx], depth_squeezed[src_idx],
                intrinsic[0, opp_idx], poses[0, opp_idx], depth_squeezed[opp_idx],
                img_coors, H, W,
            )
            in_b_v = in_b & valid_src
            delta = torch.clamp(0.05 * torch.maximum(z_proj, z_tgt), min=0.02)
            is_free = in_b_v & (z_tgt > z_proj + delta)
            is_same_d = in_b_v & (torch.abs(z_tgt - z_proj) <= delta)
            is_occ = in_b_v & (z_tgt < z_proj - delta)

            sd_y, sd_x = torch.where(is_same_d)
            is_rep = torch.zeros((H, W), dtype=torch.bool, device=sd.device)
            is_stl = torch.zeros((H, W), dtype=torch.bool, device=sd.device)
            if sd_y.numel() > 0:
                opp_dino = dino_maps_cpu[opp_idx].to(sd.device)
                ty = v_i_p[sd_y, sd_x]
                tx = u_i[sd_y, sd_x]
                n_sd = sd_y.numel()
                chunk = 65536
                for st in range(0, n_sd, chunk):
                    ed = min(st + chunk, n_sd)
                    yc, xc = sd_y[st:ed], sd_x[st:ed]
                    cos_sd = (f_src_dino[:, yc, xc] * opp_dino[:, ty[st:ed], tx[st:ed]]).sum(dim=0)
                    is_rep[yc, xc] = (cos_sd < 0.55)
                    is_stl[yc, xc] = (cos_sd >= 0.55)
                del opp_dino

            for rid in src_rids:
                ys_t, xs_t, n_tot = reg_pix[rid]
                if n_tot == 0:
                    continue
                ib = in_b_v[ys_t, xs_t]
                n_ib = int(ib.sum().item())
                if n_ib == 0:
                    continue
                fr_n = int(is_free[ys_t, xs_t].sum().item())
                rp_n = int(is_rep[ys_t, xs_t].sum().item())
                st_n = int(is_stl[ys_t, xs_t].sum().item())
                oc_n = int(is_occ[ys_t, xs_t].sum().item())
                ib_f = n_ib / float(n_tot)
                vis_sh = (fr_n + rp_n + st_n) / float(n_tot)
                occ_f = oc_n / float(n_tot)
                free_f = fr_n / float(n_tot)
                rep_f = rp_n / float(n_tot)
                stl_f = st_n / float(n_tot)
                score_tup = (vis_sh, ib_f)
                prev = best_cf[rid]
                if prev is None or score_tup > prev[0]:
                    us_ib = u_i[ys_t, xs_t][ib].float()
                    vs_ib = v_i_p[ys_t, xs_t][ib].float()
                    if us_ib.numel() >= 4:
                        q_u = torch.quantile(us_ib, torch.tensor([0.05, 0.95], device=sd.device))
                        q_v = torch.quantile(vs_ib, torch.tensor([0.05, 0.95], device=sd.device))
                        ax1, ax2 = float(q_u[0].item()), float(q_u[1].item())
                        ay1, ay2 = float(q_v[0].item()), float(q_v[1].item())
                    else:
                        ax1, ax2 = float(us_ib.min().item()), float(us_ib.max().item())
                        ay1, ay2 = float(vs_ib.min().item()), float(vs_ib.max().item())
                    ab1000 = [
                        max(0, min(1000, int(round(1000.0 * ax1 / max(W, 1))))),
                        max(0, min(1000, int(round(1000.0 * ay1 / max(H, 1))))),
                        max(0, min(1000, int(round(1000.0 * (ax2 + 1.0) / max(W, 1))))),
                        max(0, min(1000, int(round(1000.0 * (ay2 + 1.0) / max(H, 1))))),
                    ]
                    best_cf[rid] = (score_tup, f_opp, ab1000, ib_f, vis_sh, occ_f, free_f, rep_f, stl_f)

        for rid, rec in best_cf.items():
            if rec is None:
                continue
            _, f_opp, ab1000, ib_f, vis_sh, occ_f, free_f, rep_f, stl_f = rec
            d = regions[(v_src, f_src, rid)]
            d["anchor_frame"] = int(f_opp)
            d["anchor_bbox_1000"] = ab1000
            d["cf_in_bounds"] = round(ib_f, 4)
            d["cf_vis_share"] = round(vis_sh, 4)
            d["cf_occ_frac"] = round(occ_f, 4)
            d["cf_free_frac"] = round(free_f, 4)
            d["cf_replace_frac"] = round(rep_f, 4)
            d["cf_still_frac"] = round(stl_f, 4)
            d["cf_change_ev"] = round((free_f + rep_f) / max(vis_sh, 1e-4), 4) if vis_sh > 1e-4 else 0.0
        del f_src_dino
    del dino_maps_cpu
    torch.cuda.empty_cache()

    # 2) Within-video bidirectional projection overlap edges (for R1, R3, R4)
    within_edges = {1: [], 2: []}
    r3_b0_to_unused = []

    for v_i, offset, n_v in ((1, 0, n1), (2, n1, n2)):
        proj_maps: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        sam_t_list = [torch.from_numpy(sam_list[offset + f]).to(sd.device) for f in range(n_v)]
        for a in range(n_v):
            for b in range(n_v):
                if a == b:
                    continue
                u_i, v_p, in_b, z_p, z_t = project_frame_pair_gpu(
                    intrinsic[0, offset + a], poses[0, offset + a], depth_squeezed[offset + a],
                    intrinsic[0, offset + b], poses[0, offset + b], depth_squeezed[offset + b],
                    img_coors, H, W,
                )
                d_ok = in_b & pi3_masks[offset + a] & (torch.abs(z_p - z_t) <= 0.08 * torch.maximum(z_p, z_t))
                proj_maps[(a, b)] = (u_i, v_p, d_ok)

        for a in range(n_v):
            sam_a = sam_t_list[a]
            rids_a = [int(r) for r in np.unique(sam_list[offset + a]) if r >= 0]
            if not rids_a:
                continue
            max_ra = max(rids_a) + 1
            for b in range(a + 1, n_v):
                sam_b = sam_t_list[b]
                rids_b = [int(r) for r in np.unique(sam_list[offset + b]) if r >= 0]
                if not rids_b:
                    continue
                max_rb = max(rids_b) + 1

                u_ab, v_ab, ok_ab = proj_maps[(a, b)]
                valid_ab = ok_ab & (sam_a >= 0)
                n_ib_a = torch.bincount(sam_a[valid_ab], minlength=max_ra) if valid_ab.any() else torch.zeros(max_ra, dtype=torch.long, device=sd.device)
                tgt_lbl_ab = sam_b[v_ab, u_ab]
                both_ab = valid_ab & (tgt_lbl_ab >= 0)
                fwd_counts = {}
                if both_ab.any():
                    codes = sam_a[both_ab] * max_rb + tgt_lbl_ab[both_ab]
                    uc, cnts = torch.unique(codes, return_counts=True)
                    for c_val, cnt_val in zip(uc.tolist(), cnts.tolist()):
                        if cnt_val >= 10:
                            fwd_counts[(c_val // max_rb, c_val % max_rb)] = cnt_val

                u_ba, v_ba, ok_ba = proj_maps[(b, a)]
                valid_ba = ok_ba & (sam_b >= 0)
                n_ib_b = torch.bincount(sam_b[valid_ba], minlength=max_rb) if valid_ba.any() else torch.zeros(max_rb, dtype=torch.long, device=sd.device)
                tgt_lbl_ba = sam_a[v_ba, u_ba]
                both_ba = valid_ba & (tgt_lbl_ba >= 0)
                rev_counts = {}
                if both_ba.any():
                    codes = sam_b[both_ba] * max_ra + tgt_lbl_ba[both_ba]
                    uc, cnts = torch.unique(codes, return_counts=True)
                    for c_val, cnt_val in zip(uc.tolist(), cnts.tolist()):
                        if cnt_val >= 10:
                            rev_counts[(c_val % max_ra, c_val // max_ra)] = cnt_val

                n_ib_a_cpu = n_ib_a.tolist()
                n_ib_b_cpu = n_ib_b.tolist()
                for (ra, rb) in set(fwd_counts.keys()) & set(rev_counts.keys()):
                    area_a = regions[(v_i, a, ra)]["area_px"]
                    area_b = regions[(v_i, b, rb)]["area_px"]
                    if n_ib_a_cpu[ra] < 0.30 * area_a or n_ib_b_cpu[rb] < 0.30 * area_b:
                        continue
                    fc = fwd_counts[(ra, rb)] / float(max(n_ib_a_cpu[ra], 1))
                    rc = rev_counts[(ra, rb)] / float(max(n_ib_b_cpu[rb], 1))
                    p_iou = 0.5 * (fc + rc)
                    if p_iou >= 0.25:
                        cd = float((reg_dino_gpu[(v_i, a, ra)] * reg_dino_gpu[(v_i, b, rb)]).sum().item())
                        within_edges[v_i].append((a, ra, b, rb, round(p_iou, 4), round(cd, 4)))

        for oid in b0_oids:
            vk = "video_1" if v_i == 1 else "video_2"
            ov = b0_data[oid]
            if vk not in ov or len(ov[vk]) == 0 or len(ov[vk]) >= n_v:
                continue
            if (int(oid), v_i) not in b0_proto_dino:
                continue
            oid_feat = b0_proto_dino[(int(oid), v_i)]
            present_fs = sorted(int(fk) for fk in ov[vk].keys())
            missing_fs = [f for f in range(n_v) if f not in set(present_fs)]
            b0_masks_t = {
                f: torch.from_numpy(mask_utils.decode(ov[vk][f]["mask"]).astype(bool)).to(sd.device)
                for f in present_fs
            }
            b0_areas = {f: int(m_t.sum().item()) for f, m_t in b0_masks_t.items()}

            for f_miss in missing_fs:
                sam_m = sam_t_list[f_miss]
                unused_rids = [
                    r for r in (int(x) for x in np.unique(sam_list[offset + f_miss]) if x >= 0)
                    if regions[(v_i, f_miss, r)]["is_unused_native"] and regions[(v_i, f_miss, r)]["area_px"] >= 100
                ]
                if not unused_rids:
                    continue
                max_rm = max(unused_rids) + 1
                best_proj_by_r: dict[int, float] = {}
                for f_p in present_fs:
                    bm = b0_masks_t[f_p]
                    ba = b0_areas[f_p]
                    if ba == 0:
                        continue
                    u_pm, v_pm, ok_pm = proj_maps[(f_p, f_miss)]
                    val_pm = ok_pm & bm
                    n_ib_p = int(val_pm.sum().item())
                    if n_ib_p < 0.30 * ba:
                        continue
                    lbl_pm = sam_m[v_pm, u_pm]
                    hit_pm = val_pm & (lbl_pm >= 0)
                    if not hit_pm.any():
                        continue
                    fwd_c = torch.bincount(lbl_pm[hit_pm], minlength=max_rm).tolist()

                    u_mp, v_mp, ok_mp = proj_maps[(f_miss, f_p)]
                    val_mp = ok_mp & (sam_m >= 0)
                    n_ib_m = torch.bincount(sam_m[val_mp], minlength=max_rm).tolist() if val_mp.any() else [0] * max_rm
                    hit_mp = val_mp & bm[v_mp, u_mp]
                    rev_c = torch.bincount(sam_m[hit_mp], minlength=max_rm).tolist() if hit_mp.any() else [0] * max_rm

                    for ru in unused_rids:
                        if ru >= len(fwd_c) or fwd_c[ru] < 10 or rev_c[ru] < 10:
                            continue
                        ua = regions[(v_i, f_miss, ru)]["area_px"]
                        if n_ib_m[ru] < 0.30 * ua:
                            continue
                        fc = fwd_c[ru] / float(max(n_ib_p, 1))
                        rc = rev_c[ru] / float(max(n_ib_m[ru], 1))
                        piou = 0.5 * (fc + rc)
                        if piou > best_proj_by_r.get(ru, 0.0):
                            best_proj_by_r[ru] = piou

                for ru, piou in best_proj_by_r.items():
                    if piou >= 0.30:
                        cd = float((oid_feat * reg_dino_gpu[(v_i, f_miss, ru)]).sum().item())
                        if cd >= 0.60:
                            r3_b0_to_unused.append((int(oid), v_i, f_miss, ru, round(piou, 4), round(cd, 4)))

    payload = {
        "scene": scene_name,
        "H": H,
        "W": W,
        "n1": n1,
        "n2": n2,
        "voxel_size": float(voxel_size),
        "max_c0_calib_err": round(float(max_c0_calib_err), 6),
        "n_c0_calib_checked": n_c0_calib_checked,
        "regions": regions,
        "within_edges": within_edges,
        "r3_b0_to_unused": r3_b0_to_unused,
        "wall_sec": round(time.time() - t0, 2),
    }
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_pkl) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, out_pkl)
    feat_cache.clear()
    torch.cuda.empty_cache()
    return {
        "scene": scene_name,
        "n_frames": n1 + n2,
        "n_regions": len(regions),
        "n_unused": sum(1 for r in regions.values() if r["is_unused_native"]),
        "n_within_edges": len(within_edges[1]) + len(within_edges[2]),
        "n_r3_links": len(r3_b0_to_unused),
        "max_c0_calib_err": round(float(max_c0_calib_err), 6),
        "n_c0_calib_checked": n_c0_calib_checked,
        "wall_sec": round(time.time() - t0, 2),
    }


def is_cache_complete(out_pkl: Path, pi3_geo_pt: Path) -> tuple[bool, dict | None]:
    if not (out_pkl.exists() and pi3_geo_pt.exists()):
        return False, None
    try:
        d = pickle.load(open(out_pkl, "rb"))
        g = torch.load(pi3_geo_pt, map_location="cpu", weights_only=False)
        if d.get("scene") == g.get("scene") and "regions" in d and "depth_sq" in g:
            return True, d
    except Exception:
        return False, None
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--pi3-geo-dir", required=True)
    ap.add_argument("--summary-out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    all_scenes = json.loads(Path(args.scenes).read_text())
    k, n = map(int, args.shard.split("/"))
    my_scenes = all_scenes[k::n]
    cache_dir = Path(args.cache_dir)
    pi3_geo_dir = Path(args.pi3_geo_dir)
    print(f"[stageA shard={args.shard}] Assigned {len(my_scenes)}/{len(all_scenes)} scenes", flush=True)

    sd = None
    feat_cache = None
    stats = []
    n_run = 0
    n_skip = 0
    for i, sc in enumerate(my_scenes, 1):
        out_pkl = cache_dir / f"{sc}.pkl"
        pi3_pt = pi3_geo_dir / f"{sc}.pt"
        ok, d = (False, None) if args.force else is_cache_complete(out_pkl, pi3_pt)
        if ok:
            n_skip += 1
            st = {
                "scene": sc,
                "n_frames": d["n1"] + d["n2"],
                "n_regions": len(d["regions"]),
                "n_unused": sum(1 for r in d["regions"].values() if r["is_unused_native"]),
                "n_within_edges": len(d["within_edges"][1]) + len(d["within_edges"][2]),
                "n_r3_links": len(d["r3_b0_to_unused"]),
                "max_c0_calib_err": d["max_c0_calib_err"],
                "n_c0_calib_checked": d["n_c0_calib_checked"],
                "wall_sec": 0.0,
                "cached": True,
            }
        else:
            if sd is None:
                sd, feat_cache = build_scenediff_engine(device="cuda", load_pi3=True)
            st = extract_one_scene(sd, feat_cache, sc, out_pkl, pi3_pt)
            n_run += 1
        stats.append(st)
        print(f"[stageA shard={args.shard}] ({i}/{len(my_scenes)}) {sc}: {json.dumps(st)}", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
    out = {
        "shard": args.shard,
        "n_scenes": len(my_scenes),
        "n_run": n_run,
        "n_skip": n_skip,
        "peak_vram_gib": peak_vram,
        "wall_sec": round(time.time() - t0, 2),
        "max_c0_calib_err": max((s["max_c0_calib_err"] for s in stats), default=0.0),
        "scenes": stats,
    }
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    tmp_s = str(args.summary_out) + ".tmp"
    Path(tmp_s).write_text(json.dumps(out, indent=2))
    os.replace(tmp_s, args.summary_out)
    print(f"[stageA shard={args.shard}] DONE run={n_run} skip={n_skip} peak_vram={peak_vram}GiB wall={out['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
