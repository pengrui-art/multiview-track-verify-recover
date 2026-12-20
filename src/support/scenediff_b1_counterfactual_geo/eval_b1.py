#!/usr/bin/env python3
"""Official paired evaluation, ranking diagnostics & 2000-resample scene bootstrap for B0 -> B1."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
SCENEDIFF_REPO = SCENEDIFF_OFFICIAL / "repos/scene_diff"
OFFICIAL_EVAL_WRAPPER = SCENEDIFF_OFFICIAL / "scripts/eval_scenediff_official.py"
GT_DIR = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark/data")
VAL_SPLIT_JSON = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark/splits/val_split.json")
PY_BIN = SCENEDIFF_OFFICIAL / ".venv/bin/python"

EXPECTED_B0_OBJ_SC_NO_CLS = {"varied": 0.4463, "kitchen": 0.1511}

sys.path.insert(0, str(SCENEDIFF_REPO))
sys.path.insert(0, str(SCENEDIFF_REPO / "scripts"))
import evaluate_multiview as em  # noqa: E402


def run_official_eval_cli(pred_dir: Path, subset: str, method_out_dir: Path) -> dict:
    method_out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY_BIN), str(OFFICIAL_EVAL_WRAPPER),
        "--mode", "eval",
        "--pred-dir", str(pred_dir),
        "--out-dir", str(method_out_dir),
        "--splits", "val",
        "--sets", subset,
    ]
    subprocess.run(cmd, check=True)
    return json.loads((method_out_dir / f"eval_val_{subset}.json").read_text())


def collect_per_scene_records(pred_dir: Path, scene_names: list[str]) -> dict:
    args = types.SimpleNamespace(
        pred_dir=str(pred_dir), gt_dir=str(GT_DIR), video_dir=str(GT_DIR),
        resample_rate=30, max_length=1024, iou_threshold=0.5,
        duplicate_match_threshold=1, per_frame_duplicate_match_threshold=1,
    )
    per_scene = {}
    for scene_name in scene_names:
        pdir = em.get_prediction_dir(args.pred_dir, scene_name)
        gdir = Path(args.gt_dir) / scene_name
        pred_data, gt_data = em.load_scene_data(pdir, gdir)
        target_hw = em.get_target_hw_from_gt(gt_data, args.max_length)
        if target_hw is not None:
            H, W = target_hw
        else:
            src_h, src_w = pred_data.get("H", 1024), pred_data.get("W", 576)
            scale = float(args.max_length) / float(max(src_h, src_w))
            H, W = max(1, int(round(src_h * scale))), max(1, int(round(src_w * scale)))
        scene_gt_objects, scene_gt_labels, scene_gt_by_label = em.extract_ground_truth(gt_data, H, W, args.resample_rate)
        scene_region_dets = em.extract_detections(pred_data, H, W)
        scene_gt_matched = {k: 0 for k in scene_gt_objects.keys()}
        reg_infos = []
        em.match_detections_to_gt(scene_region_dets, scene_gt_objects, scene_gt_labels, scene_gt_matched, reg_infos, scene_name, args)
        pred_filtered = {k: v for k, v in pred_data.items() if k not in ("H", "W")}
        obj_nc, obj_wc = [], []
        em.evaluate_object_level(pred_filtered, scene_gt_objects, scene_gt_labels, obj_nc, obj_wc, scene_name, H, W, args)
        per_scene[scene_name] = {
            "gt_regions": int(len(scene_gt_objects)),
            "gt_objects": int(scene_gt_by_label[0] + scene_gt_by_label[1]),
            "reg_infos": [(float(d["confidence"]), bool(d["gt_matched"])) for d in reg_infos],
            "obj_no_cls": [(str(d["obj_id"]), float(d["confidence"]), bool(d["matched"])) for d in obj_nc],
            "obj_with_cls": [(str(d["obj_id"]), float(d["confidence"]), bool(d["matched"])) for d in obj_wc],
        }
    return per_scene


def compute_ap_from_pairs(pairs: list[tuple[float, bool]], total_gt: int) -> float:
    if total_gt <= 0 or not pairs:
        return 0.0
    ordered = sorted(pairs, key=lambda x: x[0], reverse=True)
    tp = np.array([1.0 if m else 0.0 for _, m in ordered], dtype=np.float64)
    fp = 1.0 - tp
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    return float(em.calculate_voc_ap(tp_c / float(total_gt), tp_c / np.maximum(tp_c + fp_c, 1e-12)))


def compute_ranking_diagnostics(base_scenes: dict, meth_scenes: dict, scene_names: list[str]) -> dict:
    def flatten(sd):
        rows, gt_tot = [], 0
        for s in scene_names:
            gt_tot += sd[s]["gt_objects"]
            for oid, c, m in sd[s]["obj_no_cls"]:
                rows.append((f"{s}::{oid}", c, m))
        return rows, gt_tot

    b_rows, gt_tot = flatten(base_scenes)
    m_rows, _ = flatten(meth_scenes)
    m_sorted = sorted(m_rows, key=lambda x: x[1], reverse=True)
    tp_arr = np.array([1.0 if m else 0.0 for _, _, m in m_sorted], dtype=np.float64)
    fp_arr = 1.0 - tp_arr
    tp_c, fp_c = np.cumsum(tp_arr), np.cumsum(fp_arr)
    rec = tp_c / max(gt_tot, 1)
    prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)
    prec_env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else np.array([])

    p_at_k = {f"P@{k}": round(float(tp_arr[:min(k, len(tp_arr))].mean()), 4) if len(tp_arr) else 0.0 for k in (50, 100, 150, 200)}
    p_at_r = {}
    for r_thr in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
        idx = np.where(rec >= r_thr)[0]
        p_at_r[f"P@R={r_thr:.2f}"] = round(float(prec_env[idx[0]]), 4) if len(idx) else None

    n_pos, n_neg = int(tp_arr.sum()), int(fp_arr.sum())
    auroc = None
    if n_pos > 0 and n_neg > 0:
        confs = np.array([c for _, c, _ in m_rows], dtype=np.float64)
        labels = np.array([1 if m else 0 for _, _, m in m_rows], dtype=np.int32)
        order = np.argsort(confs, kind="mergesort")
        ranks = np.empty(len(confs), dtype=np.float64)
        sc = confs[order]
        i = 0
        while i < len(sc):
            j = i
            while j + 1 < len(sc) and sc[j + 1] == sc[i]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        auroc = float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    b_map = {k: c for k, c, _ in b_rows}
    m_map = {k: c for k, c, _ in m_rows}
    keys = sorted(set(b_map) & set(m_map))
    b_vec = np.array([b_map[k] for k in keys], dtype=np.float64)
    m_vec = np.array([m_map[k] for k in keys], dtype=np.float64)
    b_ord = {k: r for r, k in enumerate(sorted(keys, key=lambda x: -b_map[x]))}
    m_ord = {k: r for r, k in enumerate(sorted(keys, key=lambda x: -m_map[x]))}
    return {
        "num_candidates": len(m_rows), "total_gt_objects": gt_tot, "tp": n_pos, "fp": n_neg,
        "max_recall": round(float(n_pos / max(gt_tot, 1)), 4),
        "auroc_tp_vs_fp": round(auroc, 4) if auroc is not None else None,
        "score_changed_frac": round(float(np.mean(np.abs(b_vec - m_vec) > 1e-9)), 4) if keys else 0.0,
        "rank_changed_frac": round(float(np.mean([b_ord[k] != m_ord[k] for k in keys])), 4) if keys else 0.0,
        "kendall_tau_vs_baseline": round(float(kendalltau(b_vec, m_vec).statistic), 4) if len(keys) > 2 else 1.0,
        "spearman_rho_vs_baseline": round(float(spearmanr(b_vec, m_vec).statistic), 4) if len(keys) > 2 else 1.0,
        "precision_at_k": p_at_k,
        "precision_at_recall": p_at_r,
    }


def paired_scene_bootstrap(sa_map: dict, sb_map: dict, scene_names: list[str], n_boot: int = 2000, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    n = len(scene_names)
    d_nc, d_wc, d_im = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        gt_o, gt_r = 0, 0
        anc, bnc, awc, bwc, aim, bim = [], [], [], [], [], []
        for idx in idxs:
            s = scene_names[int(idx)]
            sa, sb = sa_map[s], sb_map[s]
            gt_o += sa["gt_objects"]; gt_r += sa["gt_regions"]
            anc.extend((c, m) for _, c, m in sa["obj_no_cls"]); bnc.extend((c, m) for _, c, m in sb["obj_no_cls"])
            awc.extend((c, m) for _, c, m in sa["obj_with_cls"]); bwc.extend((c, m) for _, c, m in sb["obj_with_cls"])
            aim.extend(sa["reg_infos"]); bim.extend(sb["reg_infos"])
        d_nc[b] = compute_ap_from_pairs(bnc, gt_o) - compute_ap_from_pairs(anc, gt_o)
        d_wc[b] = compute_ap_from_pairs(bwc, gt_o) - compute_ap_from_pairs(awc, gt_o)
        d_im[b] = compute_ap_from_pairs(bim, gt_r) - compute_ap_from_pairs(aim, gt_r)

    def sm(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"mean_delta": round(float(arr.mean()), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4), "p_gt_0": round(float(np.mean(arr > 0.0)), 4)}

    return {"n_boot": n_boot, "seed": seed, "obj_sc_ap_without_class": sm(d_nc), "obj_sc_ap_with_class": sm(d_wc), "obj_im_ap": sm(d_im)}


def aggregate_runtime(diag_dir: Path, scene_names: list[str]) -> dict:
    tot_objs, tot_sec, max_vram = 0, 0.0, 0.0
    counts = Counter()
    view_counts = []
    m_mv_list, m_sv_list, m_mm_list = [], [], []
    for s in scene_names:
        d = json.loads((diag_dir / f"{s}.json").read_text())
        tot_objs += int(d["num_objects"])
        tot_sec += float(d["elapsed_sec"])
        max_vram = max(max_vram, float(d.get("peak_vram_mib", 0.0)))
        counts.update(d["counts"])
        for o in d["objects"].values():
            m_mv_list.append(float(o["m_mv_consensus"]))
            m_sv_list.append(float(o["m_single_view"]))
            m_mm_list.append(float(o["m_mv_mean"]))
            for sl in o["side_logs"].values():
                if "num_distinct_views" in sl:
                    view_counts.append(int(sl["num_distinct_views"]))
    return {
        "num_scenes": len(scene_names),
        "total_objects": tot_objs,
        "sum_scene_gpu_seconds": round(tot_sec, 2),
        "avg_scene_gpu_seconds": round(tot_sec / max(len(scene_names), 1), 2),
        "peak_vram_mib": round(max_vram, 1),
        "mv_modified_rate": round(counts.get("obj_mv_modified", 0) / max(tot_objs, 1), 4),
        "mv_fallback_rate": round(counts.get("obj_mv_fallback", 0) / max(tot_objs, 1), 4),
        "sv_modified_rate": round(counts.get("obj_sv_modified", 0) / max(tot_objs, 1), 4),
        "sv_fallback_rate": round(counts.get("obj_sv_fallback", 0) / max(tot_objs, 1), 4),
        "avg_distinct_views_per_side": round(float(np.mean(view_counts)), 2) if view_counts else 0.0,
        "multi_view_ge2_side_frac": round(float(np.mean([v >= 2 for v in view_counts])), 4) if view_counts else 0.0,
        "m_mv_summary": {"min": round(float(np.min(m_mv_list)), 4), "median": round(float(np.median(m_mv_list)), 4), "max": round(float(np.max(m_mv_list)), 4)} if m_mv_list else {},
        "detailed_counts": dict(sorted(counts.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=["varied", "kitchen"], required=True)
    parser.add_argument("--out-root", type=Path,
                        default=Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_b1_counterfactual_geo"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    scene_names = list(json.loads(VAL_SPLIT_JSON.read_text())[args.subset])
    eval_dir = args.out_root / "outputs/eval" / args.subset
    eval_dir.mkdir(parents=True, exist_ok=True)

    methods = {
        "b0_baseline": SCENEDIFF_OFFICIAL / "outputs/scenediff_pred",
        "b1_multiview_consensus": args.out_root / "outputs/pred_b1_multiview_consensus",
        "b1_single_view": args.out_root / "outputs/pred_b1_single_view",
        "b1_multiview_mean": args.out_root / "outputs/pred_b1_multiview_mean",
    }

    official_scores, ps_records = {}, {}
    for name, pdir in methods.items():
        print(f"\n[eval] Running official evaluator for {name} on val/{args.subset}...", flush=True)
        res = run_official_eval_cli(pdir, args.subset, eval_dir / name)
        assert res["not_predicted_scenes"] == 0 and res["scenes_evaluated"] == len(scene_names)
        if name == "b0_baseline":
            exp = EXPECTED_B0_OBJ_SC_NO_CLS[args.subset]
            assert abs(res["obj_sc_ap_without_class"] - exp) < 1e-4, f"B0 mismatch: {res['obj_sc_ap_without_class']} vs {exp}"
            print(f"[eval] B0 exact reproduction VERIFIED: {res['obj_sc_ap_without_class']:.4f} == {exp:.4f}", flush=True)
        official_scores[name] = res

        ps = collect_per_scene_records(pdir, scene_names)
        gt_o = sum(ps[s]["gt_objects"] for s in scene_names)
        gt_r = sum(ps[s]["gt_regions"] for s in scene_names)
        ap_nc = compute_ap_from_pairs([(c, m) for s in scene_names for _, c, m in ps[s]["obj_no_cls"]], gt_o)
        ap_wc = compute_ap_from_pairs([(c, m) for s in scene_names for _, c, m in ps[s]["obj_with_cls"]], gt_o)
        ap_im = compute_ap_from_pairs([p for s in scene_names for p in ps[s]["reg_infos"]], gt_r)
        assert abs(round(ap_nc, 4) - res["obj_sc_ap_without_class"]) <= 1e-4
        assert abs(round(ap_wc, 4) - res["obj_sc_ap_with_class"]) <= 1e-4
        assert abs(round(ap_im, 4) - res["obj_im_ap"]) <= 1e-4
        ps_records[name] = ps

    def ddict(a, b):
        return {k: round(float(b[k] - a[k]), 4) for k in ("px_im_iou", "obj_im_ap", "obj_sc_ap_without_class", "obj_sc_ap_with_class")}

    deltas = {
        "b1_mv_minus_b0": ddict(official_scores["b0_baseline"], official_scores["b1_multiview_consensus"]),
        "b1_sv_minus_b0": ddict(official_scores["b0_baseline"], official_scores["b1_single_view"]),
        "b1_mm_minus_b0": ddict(official_scores["b0_baseline"], official_scores["b1_multiview_mean"]),
        "b1_mv_minus_sv": ddict(official_scores["b1_single_view"], official_scores["b1_multiview_consensus"]),
        "b1_mv_minus_mm": ddict(official_scores["b1_multiview_mean"], official_scores["b1_multiview_consensus"]),
    }

    bootstrap = {
        "b1_mv_minus_b0": paired_scene_bootstrap(ps_records["b0_baseline"], ps_records["b1_multiview_consensus"], scene_names, n_boot=args.n_boot),
        "b1_sv_minus_b0": paired_scene_bootstrap(ps_records["b0_baseline"], ps_records["b1_single_view"], scene_names, n_boot=args.n_boot),
        "b1_mm_minus_b0": paired_scene_bootstrap(ps_records["b0_baseline"], ps_records["b1_multiview_mean"], scene_names, n_boot=args.n_boot),
        "b1_mv_minus_sv": paired_scene_bootstrap(ps_records["b1_single_view"], ps_records["b1_multiview_consensus"], scene_names, n_boot=args.n_boot),
        "b1_mv_minus_mm": paired_scene_bootstrap(ps_records["b1_multiview_mean"], ps_records["b1_multiview_consensus"], scene_names, n_boot=args.n_boot),
    }

    ranking = {name: compute_ranking_diagnostics(ps_records["b0_baseline"], ps_records[name], scene_names) for name in methods}
    runtime = aggregate_runtime(args.out_root / "outputs/diagnostics" / args.subset, scene_names)

    summary = {
        "subset": f"val/{args.subset}",
        "scene_count": len(scene_names),
        "dedup_params_total_B": 2.4404,
        "added_neural_params_M": 0.0,
        "official_scores": official_scores,
        "paired_deltas": deltas,
        "paired_bootstrap_95ci": bootstrap,
        "ranking_diagnostics": ranking,
        "runtime_and_coverage": runtime,
    }
    out_json = eval_dir / f"paired_summary_val_{args.subset}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[eval] Wrote summary -> {out_json}", flush=True)

    print("\n" + "=" * 100)
    print(f"B0 -> B1 PAIRED RESULTS: val/{args.subset} ({len(scene_names)} scenes)")
    print("=" * 100)
    for name in ("b0_baseline", "b1_multiview_consensus", "b1_single_view", "b1_multiview_mean"):
        s, r = official_scores[name], ranking[name]
        print(
            f"{name:24s} | px/im={s['px_im_iou']:.4f} | obj/im={s['obj_im_ap']:.4f} | "
            f"obj/sc(no_cls)={s['obj_sc_ap_without_class']:.4f} | obj/sc(cls)={s['obj_sc_ap_with_class']:.4f} | "
            f"AUROC={r['auroc_tp_vs_fp']} | P@100={r['precision_at_k']['P@100']} | ktau={r['kendall_tau_vs_baseline']}"
        )
    print("-" * 100)
    for k, d in deltas.items():
        ci = bootstrap[k]["obj_sc_ap_without_class"]
        print(
            f"{k:24s} | d_obj/sc(no_cls)={d['obj_sc_ap_without_class']:+.4f} "
            f"95%CI=[{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}] (p>0={ci['p_gt_0']:.3f}) | "
            f"d_cls={d['obj_sc_ap_with_class']:+.4f} | d_im={d['obj_im_ap']:+.4f}"
        )
    print("=" * 100)


if __name__ == "__main__":
    main()
