#!/usr/bin/env python3
"""Official SceneDiff 4-GPU sharded resumable inference runner (SceneDiff benchmark & RC-3D two-image).

Strictly requires the exact official DINOv3 ViT-H/16+ checkpoint:
  - Native Meta `.pth`: checkpoints/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth (SHA-256 prefix `7c1da9a5` verified!)
  - OR official HuggingFace directory: checkpoints/dinov3-vith16plus-pretrain-lvd1689m/ (architecture & safetensors verified!)
Refuses to run with any substitute model.
Never masks inference exceptions or missing files as empty predictions; failed items are logged,
excluded from completed outputs, and trigger a non-zero exit code so retries re-run them.
"""
import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from pycocotools import mask as mask_utils

WORK_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
REPO_ROOT = WORK_ROOT / "repos/scene_diff"
FRAMES_ROOT = WORK_ROOT / "cache/scenediff_frames"
RC3D_ITEMS = WORK_ROOT / "data/rc3d/items_rc3d.jsonl"
RC3D_CACHE_ROOT = WORK_ROOT / "cache/rc3d_sam"
EXPECTED_DINOV3_SHA256_PREFIX = "7c1da9a5"
EXPECTED_DINOV3_HF_SAFETENSORS_SHA256 = "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"

sys.path.insert(0, str(REPO_ROOT))


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_configure_dinov3(config):
    """Verify exact official DINOv3 ViT-H/16+ weights (SHA-256 prefix 7c1da9a5 for Meta .pth)."""
    pth_path = Path(config["models"]["dinov3"]["weight_url"])
    hf_dir = WORK_ROOT / "checkpoints/dinov3-vith16plus-pretrain-lvd1689m"

    if pth_path.exists() and pth_path.is_file():
        digest = compute_sha256(pth_path)
        if not digest.startswith(EXPECTED_DINOV3_SHA256_PREFIX):
            raise ValueError(
                f"DINOv3 checkpoint SHA-256 mismatch for {pth_path}: got {digest}, "
                f"expected prefix {EXPECTED_DINOV3_SHA256_PREFIX}!"
            )
        print(f"[DINOv3] Verified official Meta .pth weights: {pth_path} (sha256={digest})", flush=True)
        return {"source": "meta_pth", "path": str(pth_path), "sha256": digest}

    if hf_dir.exists() and (hf_dir / "config.json").exists():
        hcfg = json.loads((hf_dir / "config.json").read_text())
        st_path = hf_dir / "model.safetensors"
        if (
            st_path.exists()
            and hcfg.get("model_type") == "dinov3_vit"
            and hcfg.get("hidden_size") == 1280
            and hcfg.get("num_hidden_layers") == 32
            and hcfg.get("patch_size") == 16
        ):
            st_digest = compute_sha256(st_path)
            if st_digest != EXPECTED_DINOV3_HF_SAFETENSORS_SHA256:
                raise ValueError(
                    f"DINOv3 HF model.safetensors SHA-256 mismatch: got {st_digest}, "
                    f"expected {EXPECTED_DINOV3_HF_SAFETENSORS_SHA256}!"
                )
            print(f"[DINOv3] Verified official HF/ModelScope ViT-H/16+ directory: {hf_dir} (sha256={st_digest})", flush=True)
            import modules.semantic_model as sm
            from transformers import DINOv3ViTModel

            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            feat_cache = {}
            orig_cleanup = sm.SemanticModel.cleanup

            def load_hf(self):
                feat_cache.clear()
                if self.model is None:
                    self.model = DINOv3ViTModel.from_pretrained(str(hf_dir), local_files_only=True).to(self.device).eval()
                    print(f"[SemanticModel] Loaded official DINOv3 ViT-H/16+ from {hf_dir}", flush=True)

            def cleanup_hf(self):
                feat_cache.clear()
                return orig_cleanup(self)

            def feat_hf(img_np, model):
                # Bit-exact per-scene memoization in CPU RAM: SceneDiff Stage 6/7 calls extract_features
                # up to ~10x on the exact same img_np bytes per scene; downstream callers are read-only.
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
            return {"source": "hf_vith16plus", "path": str(hf_dir), "sha256": st_digest}

    raise FileNotFoundError(
        f"Official DINOv3 ViT-H/16+ weights missing or invalid!\n"
        f"Expected either:\n"
        f"  1) {pth_path} (SHA-256 prefix {EXPECTED_DINOV3_SHA256_PREFIX})\n"
        f"  2) {hf_dir}/ (facebook/dinov3-vith16plus-pretrain-lvd1689m)\n"
        f"Refusing to substitute another model."
    )


def load_verified_cached_frames(scene_name: str):
    """Load pre-extracted 1fps (already [::30] resampled) frames without double-downsampling."""
    sdir = FRAMES_ROOT / scene_name
    done_meta = sdir / ".frames_done.json"
    if not done_meta.exists():
        raise FileNotFoundError(f"{scene_name}: missing {done_meta}; run extract_scenediff_frames.py first")
    meta = json.loads(done_meta.read_text())
    if meta.get("resample_rate") != 30:
        raise ValueError(f"{scene_name}: unexpected resample_rate={meta.get('resample_rate')}")
    f1 = sorted((sdir / "video1_frames").glob("*.jpg"))
    f2 = sorted((sdir / "video2_frames").glob("*.jpg"))
    if len(f1) != meta["n1"] or len(f2) != meta["n2"] or len(f1) == 0 or len(f2) == 0:
        raise ValueError(f"{scene_name}: frame count mismatch disk=({len(f1)},{len(f2)}) vs meta=({meta['n1']},{meta['n2']})")
    # Verify frames are already 30-step sampled so we never double-downsample
    if any(int(p.stem) % 30 != 0 for p in f1 + f2):
        raise ValueError(f"{scene_name}: cached frame filenames are not 30-step sampled; refusing to proceed")
    return f1, f2


def is_valid_object_masks_pkl(pkl_path: Path) -> bool:
    if not pkl_path.exists() or pkl_path.stat().st_size == 0:
        return False
    try:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        return isinstance(data, dict) and "H" in data and "W" in data
    except Exception:
        return False


def run_scenediff_benchmark(args, config, model):
    val_sp = json.loads(Path(config["dataset"]["splits"]["val"]).read_text())
    test_sp = json.loads(Path(config["dataset"]["splits"]["test"]).read_text())
    val_sp["all"] = val_sp["varied"] + val_sp["kitchen"]
    test_sp["all"] = test_sp["varied"] + test_sp["kitchen"]
    if args.splits == "val":
        scenes = val_sp[args.sets]
    elif args.splits == "test":
        scenes = test_sp[args.sets]
    else:
        scenes = val_sp[args.sets] + test_sp[args.sets]

    if args.limit > 0:
        scenes = scenes[: args.limit]
    scenes = scenes[args.shard_index :: args.shard_count]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_log = out_dir / f"scenediff_failed_shard{args.shard_index}.jsonl"

    ok, skipped, failed = 0, 0, 0
    for idx, scene_name in enumerate(scenes, start=1):
        pred_pkl = out_dir / scene_name / "object_masks.pkl"
        if is_valid_object_masks_pkl(pred_pkl):
            skipped += 1
            continue
        elif pred_pkl.exists():
            print(f"[WARN] Removing corrupted {pred_pkl} before retry", flush=True)
            pred_pkl.unlink()

        t0 = time.time()
        try:
            f1, f2 = load_verified_cached_frames(scene_name)
            model.process_scene(f1 + f2, len(f1), len(f2), out_dir)
            if not is_valid_object_masks_pkl(pred_pkl):
                raise RuntimeError(f"process_scene finished without valid {pred_pkl}")
            ok += 1
            print(f"[shard {args.shard_index}] [{idx}/{len(scenes)}] DONE {scene_name} ({len(f1)}+{len(f2)}f, {time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            failed += 1
            tb = traceback.format_exc()
            print(f"[ERROR] [shard {args.shard_index}] {scene_name}: {type(e).__name__}: {e}", flush=True)
            print(tb, flush=True)
            with open(fail_log, "a") as ff:
                ff.write(json.dumps({"scene": scene_name, "error": f"{type(e).__name__}: {e}", "ts": time.time()}) + "\n")
            if pred_pkl.exists():
                pred_pkl.unlink()
        torch.cuda.empty_cache()

    print(f"[run_scenediff_official] shard={args.shard_index}/{args.shard_count} ok={ok} skipped={skipped} failed={failed}", flush=True)
    if failed > 0:
        raise SystemExit(1)


def run_rc3d_benchmark(args, config, model):
    import modules.mask_model as mm
    orig_load = mm.MaskModel.load_or_generate_masks

    items = [json.loads(l) for l in RC3D_ITEMS.read_text().splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    items = items[args.shard_index :: args.shard_count]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"rc3d_pred_shard{args.shard_index}.jsonl"
    fail_jsonl = out_dir / f"rc3d_failed_shard{args.shard_index}.jsonl"

    done_ids = {}
    if shard_jsonl.exists():
        for lineno, line in enumerate(shard_jsonl.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                raise ValueError(f"Non-ok record in {shard_jsonl}:{lineno}: {r.get('id')}")
            if r["id"] in done_ids:
                raise ValueError(f"Duplicate ID in {shard_jsonl}: {r['id']}")
            done_ids[r["id"]] = r

    ok, skipped, failed = 0, 0, 0
    for idx, it in enumerate(items, start=1):
        if it["id"] in done_ids:
            skipped += 1
            continue
        safe_id = it["id"].replace("/", "__")
        sam_cache = RC3D_CACHE_ROOT / safe_id / "sam_masks.pkl"

        def per_pair_sam(self, file_list, H, W, cache_path=None):
            return orig_load(self, file_list, H, W, sam_cache)

        mm.MaskModel.load_or_generate_masks = per_pair_sam
        t0 = time.time()
        try:
            img_paths = [Path(p) for p in it["images"]]
            for p in img_paths:
                if not p.exists():
                    raise FileNotFoundError(f"Missing RC-3D image: {p}")

            with tempfile.TemporaryDirectory(dir=out_dir, prefix=f"_rc3d_{safe_id}_") as tmp:
                om = model.process_scene(img_paths, it["n1"], it["n2"], Path(tmp))
                if om is None:
                    pkls = list(Path(tmp).glob("*/object_masks.pkl"))
                    if not pkls:
                        raise RuntimeError(f"SceneDiff returned None and produced no object_masks.pkl for {it['id']}")
                    with open(pkls[0], "rb") as pf:
                        om = pickle.load(pf)
                if not isinstance(om, dict) or "H" not in om or "W" not in om:
                    raise RuntimeError(f"Invalid object_masks structure for {it['id']}: keys={list(om.keys()) if isinstance(om, dict) else type(om)}")

            pred = []
            for oid, d in om.items():
                if oid in ("H", "W"):
                    continue
                kind = "moved" if ("video_1" in d and "video_2" in d) else ("removed" if "video_1" in d else "added")
                for vk, frames in d.items():
                    v = 1 if vk == "video_1" else 2
                    for f, m in frames.items():
                        mk = mask_utils.decode(m["mask"])
                        ys, xs = np.where(mk)
                        if len(xs) == 0:
                            continue
                        hh, ww = mk.shape
                        pred.append({
                            "change": kind,
                            "label": "object",
                            "video": v,
                            "frame": int(f) + 1,
                            "bbox_2d": [
                                round(1000 * int(xs.min()) / ww),
                                round(1000 * int(ys.min()) / hh),
                                round(1000 * int(xs.max() + 1) / ww),
                                round(1000 * int(ys.max() + 1) / hh),
                            ],
                            "conf": float(m["cost"]),
                        })
            row = {
                "id": it["id"],
                "group": it["group"],
                "status": "ok",
                "gt": it["gt"],
                "pred": pred,
                "elapsed_sec": round(time.time() - t0, 2),
            }
            with open(shard_jsonl, "a") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
            ok += 1
            print(f"[RC-3D shard {args.shard_index}] [{idx}/{len(items)}] DONE {it['id']}: {len(pred)} preds ({row['elapsed_sec']}s)", flush=True)
        except Exception as e:
            failed += 1
            tb = traceback.format_exc()
            print(f"[RC-3D ERROR] [shard {args.shard_index}] {it['id']}: {type(e).__name__}: {e}", flush=True)
            print(tb, flush=True)
            with open(fail_jsonl, "a") as ff:
                ff.write(json.dumps({"id": it["id"], "error": f"{type(e).__name__}: {e}", "ts": time.time()}) + "\n")
        torch.cuda.empty_cache()

    print(f"[RC-3D shard {args.shard_index}] ok={ok} skipped={skipped} failed={failed}", flush=True)
    if failed > 0:
        raise SystemExit(1)


def install_verified_fast_mask_nms():
    """Patch utils.mask_nms at runtime with GPU float32 (no-TF32) exact vectorized version.
    Verified pixel-exact equal across 6 real SceneDiff/RC-3D frames (outputs/fast_mask_nms_verification.json).
    Does not modify repos/scene_diff/.
    """
    import utils as sd_utils

    def fast_mask_nms_gpu(masks, scores, iou_thr=0.7, score_thr=0.1, inner_thr=0.2, **kwargs):
        orig_device = masks.device
        scores, idx = scores.sort(0, descending=True)
        num_masks = idx.shape[0]
        if num_masks == 0:
            return idx

        masks_ord = masks[idx.view(-1)]
        device = torch.device("cuda" if torch.cuda.is_available() else orig_device)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            m = masks_ord.reshape(num_masks, -1).to(device=device, dtype=torch.float32)
            inter = torch.matmul(m, m.t())
            areas = m.sum(dim=1)
            union = areas.unsqueeze(1) + areas.unsqueeze(0) - inter
            iou_matrix = inter / union

            r_i = inter / areas.unsqueeze(1)
            r_j = inter / areas.unsqueeze(0)
            triu_mask = torch.ones((num_masks, num_masks), dtype=torch.bool, device=device).triu(diagonal=0)
            cond_u = triu_mask & (r_i < 0.5) & (r_j >= 0.85)
            cond_l = triu_mask & (r_i >= 0.85) & (r_j < 0.5)
            inner_vals = 1.0 - r_j * r_i

            inner_iou_matrix = torch.zeros((num_masks, num_masks), dtype=torch.float32, device=device)
            inner_iou_matrix = torch.where(cond_u, inner_vals, inner_iou_matrix)
            inner_iou_matrix = torch.where(cond_l.t(), inner_vals.t(), inner_iou_matrix)

            iou_matrix.triu_(diagonal=1)
            iou_max, _ = iou_matrix.max(dim=0)
            inner_iou_max_u, _ = torch.triu(inner_iou_matrix, diagonal=1).max(dim=0)
            inner_iou_max_l, _ = torch.tril(inner_iou_matrix, diagonal=1).max(dim=0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        iou_max = iou_max.to(orig_device)
        inner_iou_max_u = inner_iou_max_u.to(orig_device)
        inner_iou_max_l = inner_iou_max_l.to(orig_device)

        keep = iou_max <= iou_thr
        keep_conf = scores > score_thr
        keep_inner_u = inner_iou_max_u <= 1 - inner_thr
        keep_inner_l = inner_iou_max_l <= 1 - inner_thr

        if keep_conf.ndim < 3:
            num_top_k = scores.shape[0]
            if keep_conf.sum() == 0:
                keep_conf[scores.topk(num_top_k).indices] = True
            if keep_inner_u.sum() == 0:
                keep_inner_u[scores.topk(num_top_k).indices] = True
            if keep_inner_l.sum() == 0:
                keep_inner_l[scores.topk(num_top_k).indices] = True
        else:
            if keep_conf.sum() == 0:
                keep_conf[scores.topk(3).indices, 0] = True
            if keep_inner_u.sum() == 0:
                keep_inner_u[scores.topk(3).indices, 0] = True
            if keep_inner_l.sum() == 0:
                keep_inner_l[scores.topk(3).indices, 0] = True

        keep *= keep_conf
        keep *= keep_inner_u
        keep *= keep_inner_l
        return idx[keep]

    sd_utils.mask_nms = fast_mask_nms_gpu
    print("[Acceleration] Enabled pixel-exact GPU float32 (no-TF32) mask_nms", flush=True)


def install_cpu_voxel_feature_buffer():
    """Patch SceneDiff.aggregate_features_to_voxels at runtime so feat_list is buffered in CPU RAM
    before the upstream CPU scatter_mean(feat_flat.cpu(), voxel_indices.cpu(), dim=0).cuda().
    Bit-exact equivalent to upstream lines 341-358, preventing >20 GiB VRAM spikes on long videos.
    Does not modify repos/scene_diff/.
    """
    from modules.scenediff import SceneDiff
    from torch_scatter import scatter_mean

    def aggregate_features_to_voxels_cpu_buf(self, images, voxel_indices, H, W):
        n_images = images.shape[0]
        feat_list = torch.zeros(n_images, H, W, self.feature_dim, dtype=torch.float32)
        for i in range(n_images):
            img_np = images[i].permute(1, 2, 0).cpu().numpy()
            feat = self.semantic_model.extract_features(img_np)
            feat_list[i] = feat.permute(1, 2, 0).detach().cpu()
            del feat
        feat_flat = feat_list.view(-1, self.feature_dim)
        voxel_features = scatter_mean(feat_flat, voxel_indices.cpu(), dim=0).to(self.device)
        del feat_list, feat_flat
        return voxel_features

    SceneDiff.aggregate_features_to_voxels = aggregate_features_to_voxels_cpu_buf
    print("[Memory] Enabled bit-exact CPU-buffered aggregate_features_to_voxels", flush=True)


def install_4k_safe_sam_batching():
    """Dynamically lower SamAutomaticMaskGenerator.points_per_batch from 64 to 8 only for >4MP (e.g. 4K)
    images to avoid >28 GiB VRAM spikes in SAM upsampling. Each point prompt in SAM is independent,
    so outputs are mathematically identical at full native resolution. Does not modify repos/scene_diff/."""
    from modules.mask_model import MaskModel

    orig_predict = MaskModel.predict_mask

    def predict_mask_4k_safe(self, image, mask_generator, min_size=100):
        orig_ppb = mask_generator.points_per_batch
        if image.shape[0] * image.shape[1] > 4_000_000:
            mask_generator.points_per_batch = 8
            torch.cuda.empty_cache()
        try:
            return orig_predict(self, image, mask_generator, min_size=min_size)
        finally:
            mask_generator.points_per_batch = orig_ppb
            if image.shape[0] * image.shape[1] > 4_000_000:
                torch.cuda.empty_cache()

    MaskModel.predict_mask = predict_mask_4k_safe
    print("[Memory] Enabled 4K-safe SAM points_per_batch=8 fallback (>4MP images)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(WORK_ROOT / "configs/scenediff_official.yml"))
    ap.add_argument("--benchmark", default="scenediff", choices=["scenediff", "rc3d"])
    ap.add_argument("--splits", default="val", choices=["val", "test", "all"])
    ap.add_argument("--sets", default="varied", choices=["varied", "kitchen", "all"])
    ap.add_argument("--output-dir", default=str(WORK_ROOT / "outputs/scenediff_pred"))
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_random_seed(args.seed)
    install_verified_fast_mask_nms()
    install_cpu_voxel_feature_buffer()
    install_4k_safe_sam_batching()
    config = yaml.safe_load(Path(args.config).read_text())
    config["output"]["output_dir"] = args.output_dir
    verify_and_configure_dinov3(config)

    from modules.scenediff import SceneDiff
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SceneDiff(config, device=device)

    if args.benchmark == "scenediff":
        run_scenediff_benchmark(args, config, model)
    else:
        run_rc3d_benchmark(args, config, model)
    model.cleanup()


if __name__ == "__main__":
    main()
