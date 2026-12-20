#!/usr/bin/env python3
"""Extract official 1-fps (30fps resample[::30]) frames for all 355 SceneDiff scenes into isolated cache.

Faithfully follows yuqunw/scene_diff utils.py:process_video_to_frames & scripts/predict_multiview.py
without mutating the raw dataset directory.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

RAW_ROOT = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark")
OUT_ROOT = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official/cache/scenediff_frames")
FFMPEG_BIN = "ffmpeg"
RESAMPLE_RATE = 30


def extract_one_scene(scene_name: str):
    t0 = time.time()
    raw_dir = RAW_ROOT / "data" / scene_name
    out_dir = OUT_ROOT / scene_name
    done_marker = out_dir / ".frames_done.json"

    if done_marker.exists():
        meta = json.loads(done_marker.read_text())
        return scene_name, meta["n1"], meta["n2"], 0.0, "cached"

    video_files = sorted(
        x for x in os.listdir(raw_dir)
        if x.lower().endswith((".mp4", ".mov", ".avi"))
    )
    if len(video_files) < 2:
        raise RuntimeError(f"{scene_name}: fewer than 2 videos found: {video_files}")

    v1_path = raw_dir / video_files[0]
    v2_path = raw_dir / video_files[1]
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = []
    for idx, vpath in enumerate([v1_path, v2_path], start=1):
        dst_dir = out_dir / f"video{idx}_frames"
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=f"_tmp_v{idx}_") as tmp_dir:
            cmd = [
                FFMPEG_BIN,
                "-loglevel", "error",
                "-threads", "2",
                "-i", str(vpath),
                "-q:v", "2",
                "-r", "30",
                "-start_number", "0",
                os.path.join(tmp_dir, "%05d.jpg"),
            ]
            subprocess.run(cmd, check=True)
            all_jpgs = sorted(Path(tmp_dir).glob("*.jpg"))
            kept = all_jpgs[::RESAMPLE_RATE]
            for f in kept:
                shutil.move(str(f), str(dst_dir / f.name))
            counts.append((len(all_jpgs), len(kept)))

    meta = {
        "scene": scene_name,
        "video1": video_files[0],
        "video2": video_files[1],
        "total_30fps_v1": counts[0][0],
        "total_30fps_v2": counts[1][0],
        "n1": counts[0][1],
        "n2": counts[1][1],
        "resample_rate": RESAMPLE_RATE,
    }
    tmp_done = out_dir / ".frames_done.json.tmp"
    tmp_done.write_text(json.dumps(meta, indent=2))
    tmp_done.replace(done_marker)
    return scene_name, meta["n1"], meta["n2"], time.time() - t0, "extracted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="all", choices=["val", "test", "all"])
    ap.add_argument("--sets", default="all", choices=["varied", "kitchen", "all"])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    seqs = []
    if args.splits in ("val", "all"):
        sp = json.loads((RAW_ROOT / "splits/val_split.json").read_text())
        seqs += sp["varied"] if args.sets == "varied" else (sp["kitchen"] if args.sets == "kitchen" else sp["varied"] + sp["kitchen"])
    if args.splits in ("test", "all"):
        sp = json.loads((RAW_ROOT / "splits/test_split.json").read_text())
        seqs += sp["varied"] if args.sets == "varied" else (sp["kitchen"] if args.sets == "kitchen" else sp["varied"] + sp["kitchen"])

    if args.limit > 0:
        seqs = seqs[: args.limit]

    print(f"Extracting frames for {len(seqs)} scenes with {args.workers} workers...", flush=True)
    t0 = time.time()
    done = 0
    errors = []
    summary = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(extract_one_scene, s): s for s in seqs}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                scene_name, n1, n2, dt, status = fut.result()
                done += 1
                summary[scene_name] = {"n1": n1, "n2": n2, "status": status}
                if done % 25 == 0 or done == len(seqs):
                    print(f"  [{done}/{len(seqs)}] elapsed={time.time()-t0:.1f}s last={scene_name} ({n1}+{n2} frames, {status})", flush=True)
            except Exception as e:
                errors.append((s, str(e)))
                print(f"  ERROR {s}: {e}", flush=True)

    manifest_path = OUT_ROOT / "frames_manifest.json"
    manifest_path.write_text(json.dumps({
        "total_scenes": len(seqs),
        "succeeded": done,
        "errors": errors,
        "elapsed_sec": round(time.time() - t0, 2),
        "scenes": summary,
    }, indent=2))
    print(f"Done: {done}/{len(seqs)} succeeded, {len(errors)} errors in {time.time()-t0:.1f}s", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
