#!/usr/bin/env python3
"""4-GPU resumable real-data Pi3 (Stages 1-4) + SAM (Stage 5) preprocessor for SceneDiff and RC-3D.

Produces reusable `sam_masks.pkl` in the exact native format & location expected by
`yuqunw/scene_diff/modules/scenediff.py` (Stage 5) and verifies Pi3 geometry stages
(depth, poses, intrinsics, scale normalization, similarity matrix, confidence maps)
on every scene/pair without requiring DINOv3.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

WORK_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
REPO_ROOT = WORK_ROOT / "repos/scene_diff"
FRAMES_ROOT = WORK_ROOT / "cache/scenediff_frames"
RC3D_ITEMS = WORK_ROOT / "data/rc3d/items_rc3d.jsonl"
RC3D_CACHE_ROOT = WORK_ROOT / "cache/rc3d_sam"

sys.path.insert(0, str(REPO_ROOT))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_scenediff_tasks(config, splits: str, sets: str):
    val_sp = json.loads(Path(config["dataset"]["splits"]["val"]).read_text())
    test_sp = json.loads(Path(config["dataset"]["splits"]["test"]).read_text())
    val_sp["all"] = val_sp["varied"] + val_sp["kitchen"]
    test_sp["all"] = test_sp["varied"] + test_sp["kitchen"]
    if splits == "val":
        scenes = val_sp[sets]
    elif splits == "test":
        scenes = test_sp[sets]
    else:
        scenes = val_sp[sets] + test_sp[sets]

    tasks = []
    for scene_name in scenes:
        sdir = FRAMES_ROOT / scene_name
        done_meta = sdir / ".frames_done.json"
        if not done_meta.exists():
            raise FileNotFoundError(f"{scene_name}: missing {done_meta}; run extract_scenediff_frames.py first")
        meta = json.loads(done_meta.read_text())
        if meta.get("resample_rate") != 30:
            raise ValueError(f"{scene_name}: unexpected resample_rate={meta.get('resample_rate')}")
        f1 = sorted((sdir / "video1_frames").glob("*.jpg"))
        f2 = sorted((sdir / "video2_frames").glob("*.jpg"))
        if len(f1) != meta["n1"] or len(f2) != meta["n2"]:
            raise ValueError(f"{scene_name}: cached frame count mismatch ({len(f1)},{len(f2)}) vs ({meta['n1']},{meta['n2']})")
        if any(int(p.stem) % 30 != 0 for p in f1 + f2):
            raise ValueError(f"{scene_name}: cached frames not 30-step sampled")
        tasks.append({
            "id": scene_name,
            "file_list": f1 + f2,
            "n1": len(f1),
            "n2": len(f2),
            "sam_cache": sdir / "sam_masks.pkl",
            "audit_path": sdir / "pi3_sam_audit.json",
        })
    return tasks


def load_rc3d_tasks():
    tasks = []
    for line in RC3D_ITEMS.read_text().splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        safe_id = it["id"].replace("/", "__")
        cdir = RC3D_CACHE_ROOT / safe_id
        tasks.append({
            "id": it["id"],
            "file_list": [Path(p) for p in it["images"]],
            "n1": it["n1"],
            "n2": it["n2"],
            "sam_cache": cdir / "sam_masks.pkl",
            "audit_path": cdir / "pi3_sam_audit.json",
        })
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(WORK_ROOT / "configs/scenediff_official.yml"))
    ap.add_argument("--benchmark", default="scenediff", choices=["scenediff", "rc3d"])
    ap.add_argument("--splits", default="all", choices=["val", "test", "all"])
    ap.add_argument("--sets", default="all", choices=["varied", "kitchen", "all"])
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-pi3", action="store_true", help="Only run SAM mask caching")
    args = ap.parse_args()

    set_seed(args.seed)
    config = yaml.safe_load(Path(args.config).read_text())

    if args.benchmark == "scenediff":
        tasks = load_scenediff_tasks(config, args.splits, args.sets)
    else:
        tasks = load_rc3d_tasks()

    if args.limit > 0:
        tasks = tasks[: args.limit]
    tasks = tasks[args.shard_index :: args.shard_count]

    from modules.scenediff import SceneDiff
    from utils import get_img_coor, load_images_as_tensor_from_list

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[precompute_pi3_sam] benchmark={args.benchmark} shard={args.shard_index}/{args.shard_count} "
        f"tasks={len(tasks)} device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})",
        flush=True,
    )

    sd = SceneDiff(config, device=device)

    # Keep Pi3 and SAM loaded persistently across tasks on this GPU shard to avoid reload overhead
    if not args.skip_pi3:
        sd.geometry_model._load_pi3_model()
    sd.mask_model._initialize_sam()

    ok, skipped, failed = 0, 0, 0
    t_all = time.time()

    for idx, task in enumerate(tasks, start=1):
        sam_cache: Path = task["sam_cache"]
        audit_path: Path = task["audit_path"]
        if sam_cache.exists() and audit_path.exists():
            skipped += 1
            continue

        file_list = task["file_list"]
        n1, n2 = task["n1"], task["n2"]
        if n1 == 0 or n2 == 0:
            print(f"[ERROR] {task['id']}: empty frames n1={n1}, n2={n2}", flush=True)
            failed += 1
            continue

        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            images = load_images_as_tensor_from_list(file_list)[None].to(device)
            H, W = images.shape[-2:]

            pi3_info = {}
            if not args.skip_pi3:
                t_pi3 = time.time()
                res = sd.geometry_model.estimate_depth_and_poses(images)
                intrinsic = sd.geometry_model.compute_intrinsics(res, file_list, H, W)
                depth_map, point_map, poses, voxel_size = sd.geometry_model.normalize_scene_scale(
                    res["point_map"][0].cpu().numpy(),
                    res["depth_map"],
                    res["poses"],
                )
                pi3_masks = sd.geometry_model.get_valid_depth_masks(res)
                grid_intrinsic = torch.tensor(
                    [2.0 / W, 0, -1, 0, 2.0 / H, -1], device=device
                ).reshape(2, 3)
                img_coors = get_img_coor(H, W).to(device)
                sim_mat = sd._compute_similarity_matrix(
                    poses, depth_map, intrinsic, grid_intrinsic, img_coors, H, W, n1, n2
                )
                sim_w = sd._compute_similarity_weights(sim_mat)
                conf_list = sd._compute_confidence_maps(images, file_list)
                torch.cuda.synchronize()
                pi3_info = {
                    "pi3_sec": round(time.time() - t_pi3, 3),
                    "voxel_size": float(voxel_size),
                    "valid_depth_ratio": round(float(pi3_masks.float().mean().item()), 4),
                    "sim_v1_to_v2_nonzero": int((sim_w["1_to_2"] > 0).sum().item()) if isinstance(sim_w, dict) and "1_to_2" in sim_w else -1,
                    "conf_count": len(conf_list),
                }
                del res, intrinsic, depth_map, point_map, poses, pi3_masks, sim_mat, sim_w, conf_list

            t_sam = time.time()
            masks_list = sd.mask_model.load_or_generate_masks(file_list, H, W, sam_cache)
            sam_stats = sd.mask_model.get_mask_statistics(masks_list)
            sam_sec = round(time.time() - t_sam, 3)

            peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
            audit = {
                "id": task["id"],
                "benchmark": args.benchmark,
                "n1": n1,
                "n2": n2,
                "H": int(H),
                "W": int(W),
                "pi3": pi3_info,
                "sam_sec": sam_sec,
                "sam_avg_regions_per_img": round(float(sam_stats["avg_regions_per_image"]), 2),
                "sam_cache_bytes": sam_cache.stat().st_size if sam_cache.exists() else 0,
                "total_sec": round(time.time() - t0, 3),
                "peak_vram_mb": peak_mb,
            }
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_a = audit_path.with_suffix(".json.tmp")
            tmp_a.write_text(json.dumps(audit, indent=2))
            tmp_a.replace(audit_path)
            ok += 1
            print(
                f"[shard {args.shard_index}] [{idx}/{len(tasks)}] {task['id']} "
                f"({n1}+{n2}f, {H}x{W}) pi3={pi3_info.get('pi3_sec', 0):.1f}s "
                f"sam={sam_sec:.1f}s regions={audit['sam_avg_regions_per_img']:.1f} "
                f"vram={peak_mb:.0f}MiB",
                flush=True,
            )
            del images, masks_list
            torch.cuda.empty_cache()
        except Exception as e:
            failed += 1
            import traceback
            print(f"[ERROR] [shard {args.shard_index}] {task['id']}: {e}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()

    sd.cleanup()
    print(
        f"[precompute_pi3_sam DONE] shard={args.shard_index}/{args.shard_count} "
        f"ok={ok} skipped={skipped} failed={failed} elapsed={time.time()-t_all:.1f}s",
        flush=True,
    )
    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
