#!/usr/bin/env python3
"""Faithful STILL pi3_anchor.py using local frozen Pi3 checkpoint (zero downloads, 4-GPU shardable)."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

SCENEDIFF_CODE = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/repos/scene_diff")
PI3_CKPT = "/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/checkpoints/Pi3"


def fit_k(lp, conf):
    import torch
    H, W = lp.shape[:2]
    v, u = torch.meshgrid(
        torch.arange(H, device=lp.device, dtype=torch.float32) + 0.5,
        torch.arange(W, device=lp.device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    m = conf & (lp[..., 2] > 1e-4)
    x, y = (lp[..., 0] / lp[..., 2])[m], (lp[..., 1] / lp[..., 2])[m]
    A = torch.stack([x, torch.ones_like(x)], 1)
    fx, cx = torch.linalg.lstsq(A, u[m][:, None]).solution[:, 0].tolist()
    A = torch.stack([y, torch.ones_like(y)], 1)
    fy, cy = torch.linalg.lstsq(A, v[m][:, None]).solution[:, 0].tolist()
    return fx, fy, cx, cy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="")
    args = ap.parse_args()

    t0 = time.time()
    os.chdir(SCENEDIFF_CODE)
    sys.path.insert(0, str(SCENEDIFF_CODE))
    sys.path.insert(0, str(SCENEDIFF_CODE / "submodules/Pi3"))

    import torch
    from pi3.models.pi3 import Pi3
    from utils import load_images_as_tensor_from_list

    model = Pi3.from_pretrained(PI3_CKPT).to("cuda").eval()
    by = defaultdict(list)
    with open(args.queries) as f:
        for line in f:
            q = json.loads(line)
            by[q["item"]].append(q)
    items = sorted(by)
    if args.shard:
        k, n = map(int, args.shard.split("/"))
        items = items[k::n]

    out_path = Path(args.out)
    out = {}
    if out_path.exists():
        try:
            out = json.load(open(out_path))
        except Exception:
            out = {}

    done_items = 0
    anchored_ge_03 = 0
    for ii, key in enumerate(items):
        qs = by[key]
        if all(q["id"] in out for q in qs):
            done_items += 1
            continue
        imgs, n1 = qs[0]["images"], qs[0]["n1"]
        x = load_images_as_tensor_from_list(imgs)[None].to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r = model(x)
        pts = r["points"][0].float()
        lp = r["local_points"][0].float()
        conf = torch.sigmoid(r["conf"][0, ..., 0].float()) > 0.1
        T = r["camera_poses"][0].float()
        N, H, W = pts.shape[:3]
        K = [fit_k(lp[i], conf[i]) for i in range(N)]
        Tinv = torch.linalg.inv(T)
        for q in qs:
            v, f_idx, b = q["query"]["video"], q["query"]["frame"], q["query"]["bbox_2d"]
            i = (f_idx - 1) if v == 1 else n1 + f_idx - 1
            x0, y0 = int(b[0] / 1000 * W), int(b[1] / 1000 * H)
            x1 = max(x0 + 1, int(round(b[2] / 1000 * W)))
            y1 = max(y0 + 1, int(round(b[3] / 1000 * H)))
            P = pts[i, y0:y1, x0:x1][conf[i, y0:y1, x0:x1]]
            others = range(n1, N) if v == 1 else range(0, n1)
            best = (0.0, None, None)
            for j in others:
                if len(P) < 10:
                    break
                Pc = (Tinv[j, :3, :3] @ P.T).T + Tinv[j, :3, 3]
                z = Pc[:, 2]
                fx, fy, cx, cy = K[j]
                u = fx * Pc[:, 0] / z.clamp(min=1e-6) + cx
                w = fy * Pc[:, 1] / z.clamp(min=1e-6) + cy
                inside = (z > 1e-4) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
                if inside.sum() == 0:
                    continue
                ui, wi = u[inside].long().clamp(0, W - 1), w[inside].long().clamp(0, H - 1)
                dz = lp[j, wi, ui, 2]
                vis = z[inside] <= dz * 1.05
                share = float(vis.sum()) / len(P)
                if share > best[0]:
                    uu, ww = u[inside][vis], w[inside][vis]
                    qx = torch.quantile(uu, torch.tensor([0.05, 0.95], device=uu.device)).tolist()
                    qy = torch.quantile(ww, torch.tensor([0.05, 0.95], device=ww.device)).tolist()
                    box = [
                        round(1000 * qx[0] / W),
                        round(1000 * qy[0] / H),
                        round(1000 * qx[1] / W),
                        round(1000 * qy[1] / H),
                    ]
                    best = (share, (j - n1 + 1) if v == 1 else j + 1, [min(1000, max(0, c)) for c in box])
            out[q["id"]] = [best[1], best[2], round(best[0], 4)]
            if best[0] >= 0.3 and best[1] is not None:
                anchored_ge_03 += 1
        done_items += 1
        if done_items % 40 == 0:
            print(f"[pi3 shard={args.shard}] {done_items}/{len(items)} items, {len(out)} queries ({time.time()-t0:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, out_path)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"[pi3 shard={args.shard}] DONE {len(out)} queries, peak_vram={peak_gb:.2f} GiB, wall={time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
