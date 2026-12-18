#!/usr/bin/env python3
"""Exact frozen T1 query & local place-only crop builder for SceneDiff test/varied (150) & test/kitchen (100).

STRICT PROTOCOL FIDELITY:
  - Identical frame sampling & bbox extraction to scenediff_b0_vlm_4b/scripts/build_val_queries.py.
  - Identical red-box crop generation & filtering to scenediff_b0_vlm_4b/scripts/build_place_crops.py
    (PI3_MIN=0.3, GROW=1.6, MIN_SIDE=0.15, MAX_PIX=384, quality=90, Q_PLACE_VER).
  - ZERO test GT access (gold='unknown', kind=None).
  - Writes crops exclusively to /data3/pengrui/scenediff_t1_test_frozen_crops/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
STILL_SCRIPTS = SCENEDIFF_OFFICIAL / "repos/STILL/scripts"
RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
PRED_DIR = SCENEDIFF_OFFICIAL / "outputs/scenediff_pred"
FRAMES_DIR = SCENEDIFF_OFFICIAL / "cache/scenediff_frames"

ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_t1_test_frozen")
CROP_ROOT = Path("/data3/pengrui/scenediff_t1_test_frozen_crops")

sys.path.insert(0, str(STILL_SCRIPTS))
from build_crops import GROW, MAX_PIX, MIN_SIDE, PI3_MIN, Q as Q_PLACE_VER  # noqa: E402
from build_verify import Q as Q_SCENE_VER  # noqa: E402
from still_common import dump, load  # noqa: E402

CROP_DIR = CROP_ROOT
PI3_ANC = {}


def uniform(n: int, k: int = 5) -> list[int]:
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, min(k, n))})


def subset_frames(n: int, f: int, k: int = 5) -> list[int]:
    s = uniform(n, k)
    if f not in s:
        s[int(np.argmin([abs(x - f) for x in s]))] = f
    return sorted(set(s))


def build_test_queries(subset_name: str, seqs: list[str], out_path: Path) -> dict:
    out = []
    skipped_empty = 0
    total_objs = 0
    total_masks = 0
    for seq in seqs:
        om = pickle.load(open(PRED_DIR / seq / "object_masks.pkl", "rb"))
        frames = {
            v: sorted(str(p) for p in (FRAMES_DIR / seq / f"video{v}_frames").glob("*.jpg"))
            for v in (1, 2)
        }
        assert frames[1] and frames[2], f"Missing cached frames for {seq}"
        for oid, d in om.items():
            if oid in ("H", "W"):
                continue
            total_objs += 1
            for vk, fr in d.items():
                v = 1 if vk == "video_1" else 2
                w = 3 - v
                for f_key, m in fr.items():
                    total_masks += 1
                    f = int(f_key)
                    mk = mu.decode(m["mask"])
                    ys, xs = np.where(mk)
                    if len(xs) == 0:
                        skipped_empty += 1
                        continue
                    hh, ww = mk.shape
                    b = [
                        round(1000 * int(xs.min()) / ww),
                        round(1000 * int(ys.min()) / hh),
                        round(1000 * (int(xs.max()) + 1) / ww),
                        round(1000 * (int(ys.max()) + 1) / hh),
                    ]
                    if b[2] <= b[0] or b[3] <= b[1]:
                        skipped_empty += 1
                        continue
                    sv, sw = subset_frames(len(frames[v]), f), uniform(len(frames[w]))
                    imgs = {v: [frames[v][i] for i in sv], w: [frames[w][i] for i in sw]}
                    fl = sv.index(f) + 1
                    out.append(dict(
                        id=f"{seq}|o{oid}|{v}:{f}",
                        item=f"{seq}|{v}:{f}",
                        group=seq,
                        task="bin3",
                        gold="unknown",  # ZERO test GT access
                        images=imgs[1] + imgs[2],
                        n1=len(imgs[1]),
                        n2=len(imgs[2]),
                        obj=oid,
                        kind=None,
                        query=dict(video=v, frame=fl, bbox_2d=b, score=float(m["cost"]), orig_frame=f),
                        q=Q_SCENE_VER.format(v=v, f=fl, b=b, w=w),
                    ))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dump(out, out_path)
    return dict(
        subset=subset_name,
        scenes=len(seqs),
        objects=total_objs,
        total_masks=total_masks,
        queries=len(out),
        unique_items=len({x["item"] for x in out}),
        skipped_empty_or_degen=skipped_empty,
        out_path=str(out_path),
    )


def make_crop(path: str, b: list[int], out: Path) -> None:
    if out.exists():
        return
    im = Image.open(path).convert("RGB")
    W, H = im.size
    cx, cy = (b[0] + b[2]) / 2000 * W, (b[1] + b[3]) / 2000 * H
    w = max((b[2] - b[0]) / 1000 * W * GROW, MIN_SIDE * W)
    h = max((b[3] - b[1]) / 1000 * H * GROW, MIN_SIDE * H)
    x0, y0, x1, y1 = max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)
    ImageDraw.Draw(im).rectangle(
        [b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H],
        outline="red",
        width=3,
    )
    c = im.crop((int(x0), int(y0), int(x1), int(y1)))
    s = min(1.0, MAX_PIX / max(c.size))
    c = c.resize((max(28, int(c.size[0] * s)), max(28, int(c.size[1] * s))))
    tmp = out.with_suffix(f".tmp.{os.getpid()}.jpg")
    c.save(tmp, quality=90)
    os.replace(tmp, out)


def process_one_crop(q: dict) -> dict | None:
    r = PI3_ANC.get(q["id"])
    if not r or r[0] is None or r[2] < PI3_MIN or r[1][2] <= r[1][0] or r[1][3] <= r[1][1]:
        return None
    g, a = r[0], r[1]
    v, f, b = q["query"]["video"], q["query"]["frame"], q["query"]["bbox_2d"]
    src = q["images"][(f - 1) if v == 1 else q["n1"] + f - 1]
    dst = q["images"][(q["n1"] + g - 1) if v == 1 else g - 1]
    h = hashlib.sha1(q["id"].encode()).hexdigest()
    c1, c2 = CROP_DIR / f"{h}_a.jpg", CROP_DIR / f"{h}_bp.jpg"
    make_crop(src, b, c1)
    make_crop(dst, a, c2)
    return dict(
        id=q["id"],
        item=q["item"],
        group=q["group"],
        task="crop",
        gold="unknown",
        gold3="unknown",
        obj=q["obj"],
        kind=None,
        query=q["query"],
        anchor=dict(frame=g, bbox_2d=a, vis_share=r[2]),
        images=[str(c1), str(c2)],
        q=Q_PLACE_VER,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["queries", "crops"])
    ap.add_argument("--subset", choices=["varied", "kitchen"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    qdir = ROOT / "outputs/queries"
    qdir.mkdir(parents=True, exist_ok=True)

    if args.mode == "queries":
        test_sp = json.loads((RAW_ROOT / "splits/test_split.json").read_text())
        val_sp = json.loads((RAW_ROOT / "splits/val_split.json").read_text())
        val_all = set(val_sp["varied"]) | set(val_sp["kitchen"])
        assert len(test_sp["varied"]) == 150 and len(test_sp["kitchen"]) == 100
        assert not ((set(test_sp["varied"]) | set(test_sp["kitchen"])) & val_all), "Split overlap!"
        s_var = build_test_queries("test_varied", test_sp["varied"], qdir / "items_test_varied.jsonl")
        s_kit = build_test_queries("test_kitchen", test_sp["kitchen"], qdir / "items_test_kitchen.jsonl")
        summary = {"test_varied": s_var, "test_kitchen": s_kit}
        (qdir / "test_query_build_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    else:
        assert args.subset is not None
        global CROP_DIR
        CROP_DIR = CROP_ROOT / f"test_{args.subset}"
        CROP_DIR.mkdir(parents=True, exist_ok=True)
        PI3_ANC.clear()
        PI3_ANC.update(json.loads((qdir / f"pi3_anchor_test_{args.subset}.json").read_text()))
        qs = load(str(qdir / f"items_test_{args.subset}.jsonl"))
        with Pool(args.workers) as pool:
            rows = [r for r in pool.imap(process_one_crop, qs, chunksize=32) if r]
        out_path = qdir / f"items_cropP_test_{args.subset}.jsonl"
        dump(rows, str(out_path))
        st = dict(
            subset=f"test_{args.subset}",
            queries=len(qs),
            anchored=len(rows),
            fallback_no_crop=len(qs) - len(rows),
            coverage=round(len(rows) / max(len(qs), 1), 4),
            crop_dir=str(CROP_DIR),
            out=str(out_path),
        )
        (qdir / f"crop_build_summary_test_{args.subset}.json").write_text(json.dumps(st, indent=2))
        print(json.dumps(st, indent=2), flush=True)


if __name__ == "__main__":
    main()
