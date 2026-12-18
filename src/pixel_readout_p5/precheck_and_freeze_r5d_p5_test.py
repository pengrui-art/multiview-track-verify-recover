#!/usr/bin/env python3
"""Phase 1 (STRICTLY ZERO-GT, ZERO-TEST-SCORES, ZERO-RC3D, PURE CPU):
Unified P3 -> P4 -> P5 implementation shared verbatim between:
  1. Synthetic unit tests (Otsu/LOTO/polarity/P5 competition boundaries).
  2. 65-scene Validation Zero-Drift Parity Check (dev10 + val/kitchen55) against
     scenediff_pixel_p5_competition_4b/outputs/frozen_p5_manifest.json (exact kept IDs,
     retained masks, track counts, and serialized SHA256s).
  3. Historical Test R5-D Frozen SHA256 Verification (150 test/varied + 100 test/kitchen).
  4. 250-scene Test R5-D + P5 Generation & Unified Freeze BEFORE any test GT access.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import numpy as np

# Isolated output directory (ONLY write here)
EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_p5_test_frozen_4b")

# Strictly read-only upstream paths (ZERO GT, ZERO eval dirs)
SCENEDIFF_OFFICIAL = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_official")
RAW_SPLITS = Path("/data2/ACL2026/benchmark/data/raw/scenediff/scenediff_benchmark/splits")
TEST_SPLIT_JSON = RAW_SPLITS / "test_split.json"
VAL_SPLIT_JSON = RAW_SPLITS / "val_split.json"
DEV10_JSON = SCENEDIFF_OFFICIAL / "repos/STILL/data/dev_scenes.json"

# Validation read-only caches & frozen reference
VAL_P5_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_pixel_p5_competition_4b")
VAL_R4_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_recovery_r1_r4")
VAL_R5_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_selection_reid_r5_r6")
VAL_R5_REFINE_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_innov2_r5_refine_4b")
VAL_CACHE_S1 = Path("/data3/pengrui/scenediff_innov2_r5_refine_4b_cache/stage1_scene_contrast")

# Test read-only unlabeled caches (from scenediff_r5d_test_frozen_4b)
TEST_R5D_EXP = Path("/data2/ACL2026/benchmark/results/pr_ext/scenediff_r5d_test_frozen_4b")
TEST_R5D_CACHE = Path("/data3/pengrui/scenediff_r5d_test_frozen_4b_cache")


# ==============================================================================
# Core helpers & UNIFIED locked P3 -> P4 -> P5 implementation (Val & Test shared)
# ==============================================================================
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def track_mask_signature(ov: dict) -> tuple:
    """Exact canonical whole-track per-side per-frame full RLE mask signature."""
    sig = []
    for vk in ("video_1", "video_2"):
        vd = ov.get(vk, {})
        if not isinstance(vd, dict):
            continue
        for fk in sorted(vd.keys()):
            rle = vd[fk]["mask"]
            cnt = rle["counts"]
            if isinstance(cnt, str):
                cnt = cnt.encode("utf-8")
            sig.append((vk, int(fk), tuple(rle["size"]), bytes(cnt)))
    return tuple(sig)


def verify_retained_bit_exact(src_om: dict, dst_om: dict, kept_oids: list) -> None:
    """Hard assertion that dst_om preserves H/W, exact kept keys, and bit-exact masks & frame costs."""
    assert dst_om.get("H") == src_om.get("H") and dst_om.get("W") == src_om.get("W"), "H/W mismatch"
    dst_oids = [k for k in dst_om.keys() if k not in ("H", "W")]
    assert set(dst_oids) == set(kept_oids) and len(dst_oids) == len(kept_oids), "Kept OID set mismatch"
    for oid in kept_oids:
        s_ov = src_om[oid]
        d_ov = dst_om[oid]
        assert set(d_ov.keys()) == set(s_ov.keys()), f"Track keys mismatch for {oid}"
        for vk in ("video_1", "video_2"):
            if vk not in s_ov:
                continue
            assert set(d_ov[vk].keys()) == set(s_ov[vk].keys()), f"Frame keys mismatch for {oid}/{vk}"
            for fk, s_fd in s_ov[vk].items():
                d_fd = d_ov[vk][fk]
                assert d_fd["cost"] == s_fd["cost"], f"Cost mismatch for {oid}/{vk}/{fk}"
                assert d_fd["mask"] == s_fd["mask"], f"Mask mismatch for {oid}/{vk}/{fk}"


def otsu_equal_weight_split(
    scores_by_idx: dict[int, float],
    zero_anchor: bool,
) -> dict:
    """Exact equal-weight 1D Otsu two-way split on non-negative raw scores (ties grouped together).
    If zero_anchor=True, inserts ONE virtual track with score=0.0, weight=1.0 (outputs no pixels).
    Tie-breaker ("keep more on ties"): smallest split m (lowest threshold tau) within 1e-15*max(1,|best_J|).
    """
    if not scores_by_idx:
        return {
            "high_idx": set(),
            "low_idx": set(),
            "tau": None,
            "degenerate_reason": "empty_input",
            "single_real_score": False,
            "zero_only_low": False,
            "n_tied_max": 0,
            "best_between_var": 0.0,
        }

    for idx, s in scores_by_idx.items():
        if not math.isfinite(s):
            raise ValueError(f"Non-finite score for track {idx}: {s}")
        if s < 0.0:
            raise ValueError(f"Negative score encountered (violates non-negative assumption): {s}")

    n_real_distinct = len(set(scores_by_idx.values()))
    single_real_score = n_real_distinct == 1

    by_score: dict[float, float] = {}
    if zero_anchor:
        by_score[0.0] = by_score.get(0.0, 0.0) + 1.0
    for s in scores_by_idx.values():
        by_score[s] = by_score.get(s, 0.0) + 1.0

    u = np.array(sorted(by_score.keys()), dtype=np.float64)
    W = np.array([by_score[float(v)] for v in u], dtype=np.float64)
    K = len(u)

    if K == 1:
        return {
            "high_idx": set(scores_by_idx.keys()),
            "low_idx": set(),
            "tau": float(u[0]),
            "degenerate_reason": "single_pool_level_keep_all",
            "single_real_score": single_real_score,
            "zero_only_low": False,
            "n_tied_max": 0,
            "best_between_var": 0.0,
        }

    W_tot = float(W.sum())
    wu = W * u
    cum_w = np.cumsum(W)
    cum_wu = np.cumsum(wu)
    tot_wu = float(cum_wu[-1])

    w_low = cum_w[:-1]
    w_high = W_tot - w_low
    p_low = w_low / W_tot
    p_high = w_high / W_tot
    mu_low = cum_wu[:-1] / w_low
    mu_high = (tot_wu - cum_wu[:-1]) / w_high
    J = p_low * p_high * (mu_high - mu_low) ** 2

    best_J = float(np.max(J))
    tol = 1e-15 * max(1.0, abs(best_J))
    tied_indices = np.where(J >= best_J - tol)[0]
    best_idx = int(tied_indices[0])  # smallest m -> lowest tau -> keep MORE ("keep more on ties")
    best_m = best_idx + 1
    tau = float(u[best_m])

    high_idx = {idx for idx, s in scores_by_idx.items() if s >= tau}
    low_idx = set(scores_by_idx.keys()) - high_idx
    zero_only_low = bool(zero_anchor and len(low_idx) == 0 and u[0] == 0.0 and tau > 0.0)

    return {
        "high_idx": high_idx,
        "low_idx": low_idx,
        "tau": tau,
        "degenerate_reason": "single_real_score_keep_all" if single_real_score else None,
        "single_real_score": single_real_score,
        "zero_only_low": zero_only_low,
        "n_tied_max": int(len(tied_indices)),
        "best_between_var": float(J[best_idx]),
    }


def apply_p3_arm(
    scores_by_idx: dict[int, float],
    zero_anchor: bool,
    leave_one_protect: bool,
) -> dict:
    """Apply Z (leave_one_protect=False) or P3 (leave_one_protect=True) with bidirectional LOTO check."""
    base = otsu_equal_weight_split(scores_by_idx, zero_anchor=zero_anchor)
    full_high = set(base["high_idx"])
    full_low = set(base["low_idx"])

    if not leave_one_protect or len(scores_by_idx) <= 1:
        kept_idx = set(full_high)
        protected_idx = set()
        n_loto_subsets_eval = 0
    else:
        sub_highs: dict[int, set[int]] = {}
        union_kept = set(full_high)
        for j in scores_by_idx.keys():
            sub_scores = {k: v for k, v in scores_by_idx.items() if k != j}
            sub_res = otsu_equal_weight_split(sub_scores, zero_anchor=zero_anchor)
            sub_highs[j] = sub_res["high_idx"]
            union_kept |= sub_res["high_idx"]

        explicit_kept = set(full_high)
        for i in full_low:
            always_low = True
            for j in scores_by_idx.keys():
                if j == i:
                    continue
                if i in sub_highs[j]:
                    always_low = False
                    break
            if not always_low:
                explicit_kept.add(i)

        assert union_kept == explicit_kept, f"Union vs explicit LOTO mismatch: {union_kept} != {explicit_kept}"
        kept_idx = union_kept
        protected_idx = kept_idx - full_high
        n_loto_subsets_eval = len(scores_by_idx)

    # Hard check: exact tied scores receive identical decision
    by_s: dict[float, set[bool]] = {}
    for idx, s in scores_by_idx.items():
        by_s.setdefault(s, set()).add(idx in kept_idx)
    for s, decs in by_s.items():
        assert len(decs) == 1, f"Tie-group inconsistency at score={s}: {decs}"

    return {
        "kept_idx": kept_idx,
        "dropped_idx": set(scores_by_idx.keys()) - kept_idx,
        "full_high_idx": full_high,
        "protected_idx": protected_idx,
        "base_tau": base["tau"],
        "degenerate_reason": base["degenerate_reason"],
        "single_real_score": base["single_real_score"],
        "zero_only_low_base": base["zero_only_low"],
        "n_tied_max_base": base["n_tied_max"],
        "n_loto_subsets_eval": n_loto_subsets_eval,
    }


def polarity(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "unknown"
    if val > 0.5:
        return "support"
    if val < 0.5:
        return "oppose"
    return "unknown"  # exact equality == 0.5 -> unknown


def passes_p5_competition(v_val: float | None, e_val: float | None, n_real: int) -> bool:
    """Strict locked P5 rule: E > 0.5 AND finite V > N / (1 + N) (equivalent to V/(1-V) > N; tie/missing -> False)."""
    if n_real <= 0:
        return False
    if e_val is None or not math.isfinite(e_val) or not (e_val > 0.5):
        return False
    if v_val is None or not math.isfinite(v_val):
        return False
    thr = float(n_real) / float(1 + n_real)
    return bool(v_val > thr)


def load_stage2_obj_scores_and_verify_stage1(
    s2_path: Path,
    s1_dir: Path,
    scenes: list[str],
    split_tag: str,
) -> tuple[dict[tuple[str, int], list[dict]], dict]:
    """Load ONLY |obj p_changed (= p[1]) from Stage 2/D2 JSONL, strictly ignoring |bg,
    and hard-assert exact ID set equality against Stage 1/D1 obj_vlm_valid."""
    obj_p_by_sc_oid: dict[tuple[str, int], list[dict]] = {}
    s2_obj_ids: set[str] = set()
    s2_bg_ignored = 0
    raw_masses: list[float] = []

    for ln in s2_path.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        qid = str(r["id"])
        kind = r.get("kind")
        if kind == "obj" or qid.endswith("|obj"):
            assert kind == "obj" and qid.endswith("|obj"), f"Inconsistent obj record on {split_tag}: {qid}"
            p_vec = r["p"]
            assert len(p_vec) == 3 and all(math.isfinite(float(x)) for x in p_vec), f"Bad p vector: {qid}"
            p_changed = float(p_vec[1])
            assert 0.0 <= p_changed <= 1.0, f"p_changed out of [0,1]: {qid} {p_changed}"
            assert qid not in s2_obj_ids, f"Duplicate |obj query id: {qid}"
            s2_obj_ids.add(qid)
            if "raw_mass" in r and r["raw_mass"] is not None:
                raw_masses.append(float(r["raw_mass"]))
            obj_p_by_sc_oid.setdefault((str(r["group"]), int(r["obj"])), []).append({
                "id": qid,
                "p_same": float(p_vec[0]),
                "p_changed": p_changed,
                "p_unseen": float(p_vec[2]),
            })
        else:
            assert kind == "bg" and qid.endswith("|bg"), f"Unexpected non-obj/bg kind on {split_tag}: {qid}"
            s2_bg_ignored += 1

    # Cross-check exact set equality with Stage 1/D1 obj_vlm_valid
    s1_valid_obj_ids: set[str] = set()
    for sc in scenes:
        sc_s1 = pickle.loads((s1_dir / f"{sc}.pkl").read_bytes())
        for oid, reps in sc_s1["rep_meta_by_oid"].items():
            for rm in reps:
                if rm.get("obj_vlm_valid"):
                    s1_valid_obj_ids.add(str(rm["qid_obj"]))

    assert s2_obj_ids == s1_valid_obj_ids, (
        f"Stage2 |obj ID set != Stage1 obj_vlm_valid on {split_tag}: "
        f"only_s2={len(s2_obj_ids - s1_valid_obj_ids)}, only_s1={len(s1_valid_obj_ids - s2_obj_ids)}"
    )

    stats = {
        "n_obj_queries_loaded": len(s2_obj_ids),
        "n_bg_queries_ignored": s2_bg_ignored,
        "stage2_equals_stage1_obj_vlm_valid": True,
        "mean_raw_mass": round(float(np.mean(raw_masses)), 6) if raw_masses else None,
        "min_raw_mass": round(float(np.min(raw_masses)), 6) if raw_masses else None,
    }
    return obj_p_by_sc_oid, stats


def run_p5_on_scene(
    sc: str,
    d_om: dict,
    r4_om: dict,
    sc_feats: dict,
    obj_p_by_sc_oid: dict[tuple[str, int], list[dict]],
    expected_oid_map: dict[str, int] | None = None,
) -> dict:
    """UNIFIED single-scene R5-D -> P3 -> P4 -> P5 processor shared identically across Val & Test."""
    H, W = d_om.get("H"), d_om.get("W")
    d_oids = [k for k in d_om.keys() if k not in ("H", "W")]
    N_real = len(d_oids)
    thr_c = float(N_real) / float(1 + N_real) if N_real > 0 else 1.0

    # Build R4 whole-track full-mask signature index
    r4_sig_to_oids: dict[tuple, list] = {}
    for r4_oid, r4_ov in r4_om.items():
        if r4_oid in ("H", "W"):
            continue
        r4_sig_to_oids.setdefault(track_mask_signature(r4_ov), []).append(r4_oid)

    # Original R5-D per-track scores (arithmetic mean of all video_1 + video_2 frame costs)
    scores_by_idx: dict[int, float] = {}
    scores_by_oid: dict[object, float] = {}
    for idx, d_oid in enumerate(d_oids):
        ov = d_om[d_oid]
        costs = [float(fd["cost"]) for vk in ("video_1", "video_2") for fd in ov.get(vk, {}).values()]
        assert costs and all(math.isfinite(c) and c >= 0.0 for c in costs), f"Invalid costs in {sc}/{d_oid}"
        s_i = float(np.mean(costs))
        scores_by_idx[idx] = s_i
        scores_by_oid[d_oid] = s_i

    # Z & P3 splits
    z_res = apply_p3_arm(scores_by_idx, zero_anchor=True, leave_one_protect=False)
    p3_res = apply_p3_arm(scores_by_idx, zero_anchor=True, leave_one_protect=True)
    z_oids = {d_oids[i] for i in z_res["kept_idx"]}
    p3_oids = {d_oids[i] for i in p3_res["kept_idx"]}
    assert z_oids.issubset(p3_oids)
    disputed_oids = p3_oids - z_oids
    low_oids = set(d_oids) - p3_oids

    # Exact whole-track 1-to-1 R5-D -> R4 mapping + E & V extraction
    pol_E: dict[object, str] = {}
    pol_V: dict[object, str] = {}
    e_val_map: dict[object, float | None] = {}
    v_val_map: dict[object, float | None] = {}
    r4_oid_map: dict[object, object] = {}
    track_meta_tmp: dict[object, dict] = {}

    n_renumbered = 0
    max_e_err = 0.0
    n_e_missing = 0
    n_v_missing = 0
    v_q_hist = Counter()
    n_e_eq_0p5 = 0
    n_v_eq_0p5 = 0
    n_v_rounding_flips = 0
    n_exact_ties_thr = 0
    min_abs_margin_thr = float("inf")

    for d_oid in d_oids:
        sig = track_mask_signature(d_om[d_oid])
        matches = r4_sig_to_oids.get(sig, [])
        assert len(matches) == 1, f"Non-unique R5-D->R4 whole-track mask mapping in {sc} d_oid={d_oid}: matches={matches}"
        r4_oid = matches[0]
        r4_oid_map[d_oid] = r4_oid
        if expected_oid_map is not None:
            exp_r4 = expected_oid_map.get(str(d_oid))
            assert exp_r4 is not None and int(exp_r4) == int(r4_oid), (
                f"oid_maps cross-check mismatch in {sc} d_oid={d_oid}: mask_match={r4_oid} vs oid_maps={exp_r4}"
            )
        renumbered = bool(r4_oid != d_oid)
        if renumbered:
            n_renumbered += 1

        # E = local_ev from R4 features (with formula parity verification)
        ft = sc_feats.get(r4_oid)
        if ft is None or ft.get("local_ev") is None or not math.isfinite(float(ft["local_ev"])):
            e_cached = None
            e_calc = None
            e_err = None
            n_e_missing += 1
        else:
            c0_m = float(ft["c0_m"])
            cf_m = float(ft["cf_m"])
            vis_m = float(ft["vis_m"])
            e_cached = float(ft["local_ev"])
            e_calc = (
                0.5 * float(np.clip(c0_m, 0.0, 1.0))
                + 0.5 * float(np.clip(cf_m, 0.0, 1.0)) * float(np.clip(vis_m / 0.30, 0.25, 1.0))
            )
            e_err = abs(e_calc - e_cached)
            max_e_err = max(max_e_err, e_err)
            assert e_err <= 1e-6, f"local_ev formula mismatch in {sc} r4_oid={r4_oid}: calc={e_calc} vs cached={e_cached}"
            assert polarity(e_cached) == polarity(e_calc), (
                f"local_ev polarity mismatch in {sc} r4_oid={r4_oid}: cached={e_cached} calc={e_calc}"
            )
            if e_cached == 0.5:
                n_e_eq_0p5 += 1

        e_val_map[d_oid] = e_cached
        pol_E[d_oid] = polarity(e_cached)

        # V = arithmetic mean of valid |obj representative-frame p_changed (= p[1]), max 2 frames
        v_recs = obj_p_by_sc_oid.get((sc, int(r4_oid)), [])
        assert len(v_recs) <= 2, f"More than 2 |obj queries in {sc} r4_oid={r4_oid}: {len(v_recs)}"
        v_q_hist[len(v_recs)] += 1
        if v_recs:
            v_mean = float(np.mean([r["p_changed"] for r in v_recs]))
            assert math.isfinite(v_mean)
            if v_mean == 0.5:
                n_v_eq_0p5 += 1
        else:
            v_mean = None
            n_v_missing += 1

        v_val_map[d_oid] = v_mean
        pol_V[d_oid] = polarity(v_mean)

        track_meta_tmp[d_oid] = {
            "d_oid": d_oid,
            "r4_oid": r4_oid,
            "renumbered": renumbered,
            "score": scores_by_oid[d_oid],
            "E_local_ev": e_cached,
            "E_formula_calc": e_calc,
            "E_abs_err": e_err,
            "V_p_changed_mean": v_mean,
            "v_n_queries": len(v_recs),
            "v_query_ids": [r["id"] for r in v_recs],
            "pol_E": pol_E[d_oid],
            "pol_V": pol_V[d_oid],
        }

    # P4 double-oppose veto on H_Z + P4 addable pool D_P4 + P5 competition gate
    vetoed_from_Z = {oid for oid in z_oids if (pol_E[oid] == "oppose" and pol_V[oid] == "oppose")}
    p4_veto_set = set(z_oids) - vetoed_from_Z

    d_p4_set = {oid for oid in disputed_oids if (pol_E[oid] == "support" and pol_V[oid] == "support")}
    p4_set = p4_veto_set | d_p4_set

    p5_added_set: set = set()
    p5_rejected_from_d_p4_set: set = set()
    for oid in d_oids:
        if oid not in d_p4_set:
            continue
        v_ex = v_val_map[oid]
        e_ex = e_val_map[oid]
        dec_ex = passes_p5_competition(v_ex, e_ex, N_real)
        v_r8 = round(v_ex, 8) if v_ex is not None else None
        dec_r8 = passes_p5_competition(v_r8, e_ex, N_real)
        if dec_ex != dec_r8:
            n_v_rounding_flips += 1
        if v_ex is not None:
            min_abs_margin_thr = min(min_abs_margin_thr, abs(v_ex - thr_c))
            if v_ex == thr_c:
                n_exact_ties_thr += 1
        if dec_ex:
            p5_added_set.add(oid)
        else:
            p5_rejected_from_d_p4_set.add(oid)

    p5_set = p4_veto_set | p5_added_set
    # Hard structural inclusion assertion: P4_veto <= P5 <= P4
    assert p4_veto_set.issubset(p5_set) and p5_set.issubset(p4_set), (
        f"Inclusion violation in {sc}: veto={p4_veto_set}, p5={p5_set}, p4={p4_set}"
    )

    # Assemble per-track detailed audit (preserving original d_oids order)
    tracks_audit = {}
    for d_oid in d_oids:
        if d_oid in z_oids:
            part = "Z_high"
            dec = "vetoed_Z" if d_oid in vetoed_from_Z else "kept_Z"
        elif d_oid in disputed_oids:
            part = "D_disputed"
            if d_oid in p5_added_set:
                dec = "added_P5"
            elif d_oid in d_p4_set:
                dec = "rejected_P5_from_D_P4"
            else:
                dec = "rejected_P4_from_D"
        else:
            part = "L_low"
            dec = "dropped_L"

        kept_flag = d_oid in p5_set
        assert kept_flag == (dec in ("kept_Z", "added_P5"))
        tm = track_meta_tmp[d_oid]
        tracks_audit[str(d_oid)] = {
            "d_oid": d_oid,
            "r4_oid": tm["r4_oid"],
            "renumbered": tm["renumbered"],
            "score": round(float(tm["score"]), 10),
            "N_real": N_real,
            "p5_v_threshold": round(thr_c, 10),
            "E_local_ev": round(float(tm["E_local_ev"]), 10) if tm["E_local_ev"] is not None else None,
            "E_abs_err": float(tm["E_abs_err"]) if tm["E_abs_err"] is not None else None,
            "V_p_changed_mean": round(float(tm["V_p_changed_mean"]), 10) if tm["V_p_changed_mean"] is not None else None,
            "v_n_queries": tm["v_n_queries"],
            "v_query_ids": tm["v_query_ids"],
            "pol_E": tm["pol_E"],
            "pol_V": tm["pol_V"],
            "partition": part,
            "in_D_P4": bool(d_oid in d_p4_set),
            "decision": dec,
            "kept_in_P5": kept_flag,
        }

    # Build filtered P5 object_masks dict (bit-exact masks & costs, preserves original key order)
    kept_list = [oid for oid in d_oids if oid in p5_set]
    dropped_list = [oid for oid in d_oids if oid not in p5_set]
    out_om = {"H": H, "W": W}
    for oid in kept_list:
        out_om[oid] = d_om[oid]
    verify_retained_bit_exact(d_om, out_om, kept_list)

    return {
        "out_om": out_om,
        "scene_record": {
            "scene": sc,
            "H": H,
            "W": W,
            "N_real_tracks": N_real,
            "base_Z_tau": round(float(z_res["base_tau"]), 10) if z_res["base_tau"] is not None else None,
            "p5_v_threshold_N_over_1_plus_N": round(thr_c, 10),
            "z_high_oids": [o for o in d_oids if o in z_oids],
            "disputed_D_oids": [o for o in d_oids if o in disputed_oids],
            "low_L_oids": [o for o in d_oids if o in low_oids],
            "vetoed_from_Z_oids": [o for o in d_oids if o in vetoed_from_Z],
            "p4_veto_oids": [o for o in d_oids if o in p4_veto_set],
            "d_p4_pool_oids": [o for o in d_oids if o in d_p4_set],
            "p4_kept_oids": [o for o in d_oids if o in p4_set],
            "p5_added_oids": [o for o in d_oids if o in p5_added_set],
            "p5_rejected_from_d_p4_oids": [o for o in d_oids if o in p5_rejected_from_d_p4_set],
            "p5_kept_oids": kept_list,
            "p5_dropped_oids": dropped_list,
            "n_kept_P5": len(kept_list),
            "n_dropped_P5": len(dropped_list),
            "empty_input_P0": bool(N_real == 0),
            "empty_after_filter_P5": bool(len(kept_list) == 0),
            "n_renumbered": n_renumbered,
            "tracks": tracks_audit,
        },
        "scene_diag": {
            "n_renumbered": n_renumbered,
            "max_e_err": max_e_err,
            "n_e_missing": n_e_missing,
            "n_v_missing": n_v_missing,
            "v_q_hist": dict(v_q_hist),
            "n_e_eq_0p5": n_e_eq_0p5,
            "n_v_eq_0p5": n_v_eq_0p5,
            "n_v_rounding_flips": n_v_rounding_flips,
            "n_exact_ties_thr": n_exact_ties_thr,
            "min_abs_margin_thr": min_abs_margin_thr,
            "n_score_ties_scene": int(len(set(scores_by_oid.values())) < len(scores_by_oid)),
        },
    }


def run_synthetic_unit_tests() -> dict:
    # 1. Empty scene
    assert otsu_equal_weight_split({}, zero_anchor=True)["high_idx"] == set()
    assert apply_p3_arm({}, zero_anchor=True, leave_one_protect=True)["kept_idx"] == set()

    # 2. Polarity boundaries
    assert polarity(0.500001) == "support"
    assert polarity(0.499999) == "oppose"
    assert polarity(0.5) == "unknown"
    assert polarity(None) == "unknown"
    assert polarity(float("nan")) == "unknown"

    # 3. P5 competition boundaries & algebraic equivalence V/(1-V) > N <=> V > N/(1+N)
    assert passes_p5_competition(0.800001, 0.6, 4) is True
    assert passes_p5_competition(0.8, 0.6, 4) is False
    assert passes_p5_competition(0.799999, 0.6, 4) is False
    assert passes_p5_competition(None, 0.6, 4) is False
    assert passes_p5_competition(float("nan"), 0.6, 4) is False
    assert passes_p5_competition(0.99, 0.5, 4) is False
    assert passes_p5_competition(0.99, 0.4, 4) is False
    for N in (1, 3, 10, 16):
        thr = N / (1.0 + N)
        for v in (thr - 1e-6, thr, thr + 1e-6, 0.999):
            lhs = (v / (1.0 - v)) > N if v < 1.0 else True
            rhs = v > thr
            assert lhs == rhs

    return {"all_synthetic_unit_tests": "PASS"}


def verify_val_65_zero_drift() -> dict:
    """Run the EXACT unified run_p5_on_scene on all 65 historical validation scenes (dev10 + kitchen55)
    and assert 100% identical kept IDs, masks, track counts, and serialized SHA256s vs frozen_p5_manifest.json."""
    ref_m_path = VAL_P5_EXP / "outputs/frozen_p5_manifest.json"
    ref_expected_sha = (VAL_P5_EXP / "outputs/frozen_p5_manifest.sha256").read_text().strip().split()[0]
    ref_actual_sha = sha256_file(ref_m_path)
    assert ref_actual_sha == ref_expected_sha, f"Val P5 manifest SHA mismatch: {ref_actual_sha} != {ref_expected_sha}"
    ref_m = json.loads(ref_m_path.read_text())

    dev10 = json.loads(DEV10_JSON.read_text())
    val_sp = json.loads(VAL_SPLIT_JSON.read_text())
    kitchen55 = sorted(val_sp["kitchen"])
    assert dev10 == ref_m["splits"]["dev10"] and kitchen55 == ref_m["splits"]["kitchen55"]

    split_audit = {}
    for sp_name, up_sp, seqs in (("dev10", "dev10", dev10), ("kitchen55", "kitchen", kitchen55)):
        d_dir = VAL_R5_REFINE_EXP / "outputs/exploratory_D/preds/D" / up_sp
        r4_dir = VAL_R4_EXP / "outputs/preds/R4" / up_sp
        feat_path = VAL_R5_EXP / "outputs/features" / f"{up_sp}_r4_features_and_edges.pkl"
        s2_path = VAL_R5_REFINE_EXP / "outputs/stage2" / f"qwen4b_{up_sp}_contrast_scores.jsonl"
        s1_dir = VAL_CACHE_S1 / up_sp

        feats_by_sc = pickle.loads(feat_path.read_bytes())
        obj_p_by_sc_oid, s2_stats = load_stage2_obj_scores_and_verify_stage1(s2_path, s1_dir, seqs, f"val_{sp_name}")

        n_tracks = n_kept = n_veto = n_add = n_d_p4 = n_renum = 0
        n_sha_exact = 0
        max_e_err = 0.0

        for sc in seqs:
            d_om = pickle.loads((d_dir / sc / "object_masks.pkl").read_bytes())
            r4_om = pickle.loads((r4_dir / sc / "object_masks.pkl").read_bytes())
            res = run_p5_on_scene(sc, d_om, r4_om, feats_by_sc[sc]["tracks"], obj_p_by_sc_oid, expected_oid_map=None)
            rec = res["scene_record"]
            diag = res["scene_diag"]

            ref_sc = ref_m["scene_details"][sp_name][sc]
            assert rec["N_real_tracks"] == ref_sc["N_real_tracks"], f"Val N mismatch {sp_name}/{sc}"
            assert rec["p4_veto_oids"] == ref_sc["p4_veto_oids"], f"Val p4_veto mismatch {sp_name}/{sc}"
            assert rec["d_p4_pool_oids"] == ref_sc["d_p4_pool_oids"], f"Val d_p4 mismatch {sp_name}/{sc}"
            assert rec["p5_added_oids"] == ref_sc["p5_added_oids"], f"Val p5_added mismatch {sp_name}/{sc}"
            assert rec["p5_kept_oids"] == ref_sc["arms"]["P5"]["kept_oids"], f"Val p5_kept mismatch {sp_name}/{sc}"
            assert rec["p5_dropped_oids"] == ref_sc["arms"]["P5"]["dropped_oids"], f"Val p5_dropped mismatch {sp_name}/{sc}"
            assert rec["empty_after_filter_P5"] == ref_sc["arms"]["P5"]["empty_after_filter"]

            # Verify bit-exact match vs saved historical val P5 pkl AND exact serialized SHA256 match
            hist_p5_pkl = VAL_P5_EXP / "outputs/preds/P5" / sp_name / sc / "object_masks.pkl"
            hist_p5_om = pickle.loads(hist_p5_pkl.read_bytes())
            verify_retained_bit_exact(hist_p5_om, res["out_om"], rec["p5_kept_oids"])

            re_bytes = pickle.dumps(res["out_om"], protocol=pickle.HIGHEST_PROTOCOL)
            re_sha = sha256_bytes(re_bytes)
            ref_sha = ref_m["output_sha256"]["P5"][sp_name][sc]
            assert re_sha == ref_sha, f"Val serialized SHA256 mismatch {sp_name}/{sc}: {re_sha} != {ref_sha}"
            n_sha_exact += 1

            n_tracks += rec["N_real_tracks"]
            n_kept += rec["n_kept_P5"]
            n_veto += len(rec["vetoed_from_Z_oids"])
            n_add += len(rec["p5_added_oids"])
            n_d_p4 += len(rec["d_p4_pool_oids"])
            n_renum += diag["n_renumbered"]
            max_e_err = max(max_e_err, diag["max_e_err"])

        split_audit[sp_name] = {
            "n_scenes": len(seqs),
            "n_tracks_total": n_tracks,
            "n_kept_P5": n_kept,
            "n_vetoed_from_Z": n_veto,
            "n_d_p4_pool": n_d_p4,
            "n_added_P5": n_add,
            "n_renumbered_1to1_mapped": n_renum,
            "max_local_ev_formula_err": max_e_err,
            "exact_kept_id_mask_count_match": True,
            "exact_serialized_sha256_matches": f"{n_sha_exact}/{len(seqs)}",
            "stage2_obj_audit": s2_stats,
        }

    return {
        "status": "PASS_ZERO_DRIFT",
        "ref_manifest_path": str(ref_m_path),
        "ref_manifest_sha256": ref_actual_sha,
        "total_val_scenes_checked": 65,
        "splits": split_audit,
    }


def main() -> None:
    t0 = time.time()
    out_dir = EXP / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Running synthetic unit tests ===", flush=True)
    synth = run_synthetic_unit_tests()
    print("  Synthetic tests:", json.dumps(synth), flush=True)

    print("=== [2/4] Running 65-scene Validation Zero-Drift Parity Check (same unified code) ===", flush=True)
    val_parity = verify_val_65_zero_drift()
    for sp_name, st in val_parity["splits"].items():
        print(
            f"  [VAL PARITY {sp_name:9s}] kept={st['n_kept_P5']:3d}/{st['n_tracks_total']:3d} "
            f"(veto={st['n_vetoed_from_Z']}, add={st['n_added_P5']}/{st['n_d_p4_pool']}, renum={st['n_renumbered_1to1_mapped']}) "
            f"SHA256 exact={st['exact_serialized_sha256_matches']} -> PASS",
            flush=True,
        )

    print("=== [3/4] Verifying historical Test R5-D frozen SHA256 manifests (250 scenes, ZERO GT) ===", flush=True)
    fa_path = TEST_R5D_EXP / "outputs/preds/freeze_audit_test_r5d.json"
    freeze_audit_hist = json.loads(fa_path.read_text())
    assert freeze_audit_hist.get("frozen_before_test_eval") is True

    test_split = json.loads(TEST_SPLIT_JSON.read_text())
    split_specs = [
        ("test_varied", "varied", sorted(test_split["varied"])),
        ("test_kitchen", "kitchen", sorted(test_split["kitchen"])),
    ]
    assert len(split_specs[0][2]) == 150 and len(split_specs[1][2]) == 100

    input_audit = {
        "historical_freeze_audit_json": {"path": str(fa_path), "sha256": sha256_file(fa_path)},
        "splits": {},
    }

    for sp_tag, official_set, seqs in split_specs:
        stageA_scenes = json.loads((TEST_R5D_EXP / f"outputs/stageA/{sp_tag}_scenes.json").read_text())
        assert sorted(stageA_scenes) == seqs, f"Scene list mismatch vs official test_split.json on {sp_tag}"

        hist_shas = freeze_audit_hist["splits"][sp_tag]["sha256_manifests"]["R5_D"]
        assert sorted(hist_shas.keys()) == seqs, f"Historical SHA manifest scene keys mismatch on {sp_tag}"

        d_dir = TEST_R5D_EXP / "outputs/preds/R5_D" / sp_tag
        n_verified = 0
        for sc in seqs:
            p = d_dir / sc / "object_masks.pkl"
            assert p.exists(), f"Missing historical test R5-D file: {p}"
            got_sha = sha256_file(p)
            assert got_sha == hist_shas[sc], f"Historical R5-D SHA mismatch on {sp_tag}/{sc}: {got_sha} != {hist_shas[sc]}"
            n_verified += 1

        feat_p = TEST_R5D_EXP / f"outputs/stageC2/{sp_tag}_r4_features.pkl"
        s2_p = TEST_R5D_EXP / f"outputs/stageD2/qwen4b_{sp_tag}_contrast_scores.jsonl"
        oid_map_p = TEST_R5D_EXP / f"outputs/preds/oid_maps_{sp_tag}.json"
        input_audit["splits"][sp_tag] = {
            "official_set": official_set,
            "n_scenes": len(seqs),
            "historical_R5_D_sha256_verified": f"{n_verified}/{len(seqs)}",
            "R5_D_pred_dir": str(d_dir),
            "R4_pred_dir": str(TEST_R5D_CACHE / "r4_intermediate" / sp_tag),
            "stageD1_dir": str(TEST_R5D_CACHE / "stageD1_contrast" / sp_tag),
            "r4_features_pkl": {"path": str(feat_p), "sha256": sha256_file(feat_p)},
            "stageD2_scores_jsonl": {"path": str(s2_p), "sha256": sha256_file(s2_p)},
            "oid_maps_json": {"path": str(oid_map_p), "sha256": sha256_file(oid_map_p)},
        }
        print(f"  [HIST TEST SHA {sp_tag:12s}] Verified {n_verified}/{len(seqs)} frozen R5-D SHA256s -> PASS", flush=True)

    print("=== [4/4] Generating & Freezing unique 250-scene Test R5-D + P5 predictions (ZERO GT) ===", flush=True)
    manifest = {
        "phase": "phase1_test_R5_D_P5_frozen_before_eval",
        "method": "R5_D_plus_P5",
        "base_method": "R5_D_frozen_Qwen35_4B",
        "gt_accessed": False,
        "test_eval_scores_accessed": False,
        "rc3d_accessed": False,
        "cross_scene_thresholds_used": False,
        "other_test_arms_used": False,
        "dual_output_protocol": (
            "P5 modifies ONLY the px/im binary mask copy. Headline AP metrics (obj/sc no_cls, "
            "obj/sc with_cls, obj/im) ALWAYS use unmodified full-candidate frozen R5-D P0 official test scores."
        ),
        "val_65_zero_drift_verified": True,
        "val_65_ref_manifest_sha256": val_parity["ref_manifest_sha256"],
        "splits": {sp_tag: seqs for sp_tag, _, seqs in split_specs},
        "scene_details": {},
        "output_sha256": {"P5": {}},
    }

    test_split_audits = {}

    for sp_tag, official_set, seqs in split_specs:
        d_dir = TEST_R5D_EXP / "outputs/preds/R5_D" / sp_tag
        r4_dir = TEST_R5D_CACHE / "r4_intermediate" / sp_tag
        s1_dir = TEST_R5D_CACHE / "stageD1_contrast" / sp_tag
        feat_p = TEST_R5D_EXP / f"outputs/stageC2/{sp_tag}_r4_features.pkl"
        s2_p = TEST_R5D_EXP / f"outputs/stageD2/qwen4b_{sp_tag}_contrast_scores.jsonl"
        oid_map_p = TEST_R5D_EXP / f"outputs/preds/oid_maps_{sp_tag}.json"

        feats_by_sc = pickle.loads(feat_p.read_bytes())
        oid_maps_all = json.loads(oid_map_p.read_text())["R5_D"]
        obj_p_by_sc_oid, s2_stats = load_stage2_obj_scores_and_verify_stage1(s2_p, s1_dir, seqs, sp_tag)

        manifest["scene_details"][sp_tag] = {}
        manifest["output_sha256"]["P5"][sp_tag] = {}

        tot_tracks = 0
        tot_z = 0
        tot_d = 0
        tot_l = 0
        tot_veto = 0
        tot_p4_veto = 0
        tot_d_p4 = 0
        tot_p5_add = 0
        tot_p5_rej_d_p4 = 0
        tot_p5_kept = 0
        tot_renum = 0
        tot_empty_p0 = 0
        tot_empty_p5 = 0
        tot_e_missing = 0
        tot_v_missing = 0
        tot_e_eq_0p5 = 0
        tot_v_eq_0p5 = 0
        tot_v_round_flips = 0
        tot_ties_thr = 0
        tot_score_tie_scenes = 0
        max_e_err = 0.0
        min_abs_margin_thr = float("inf")
        v_q_hist = Counter()
        dec_hist = Counter()
        pol_joint_all = Counter()
        pol_joint_Z = Counter()
        pol_joint_D = Counter()
        n_scenes_diff_p0 = 0
        n_scenes_with_veto = 0
        n_scenes_with_p5_add = 0
        empty_p5_scenes = []
        empty_p0_scenes = []

        for sc in seqs:
            d_om = pickle.loads((d_dir / sc / "object_masks.pkl").read_bytes())
            r4_om = pickle.loads((r4_dir / sc / "object_masks.pkl").read_bytes())
            res = run_p5_on_scene(
                sc=sc,
                d_om=d_om,
                r4_om=r4_om,
                sc_feats=feats_by_sc[sc]["tracks"],
                obj_p_by_sc_oid=obj_p_by_sc_oid,
                expected_oid_map=oid_maps_all[sc],
            )
            rec = res["scene_record"]
            diag = res["scene_diag"]

            # Atomic write + reload bit-exact check + SHA256
            dst_path = out_dir / "preds" / "P5" / sp_tag / sc / "object_masks.pkl"
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dst_path.with_suffix(".pkl.tmp")
            with open(tmp_path, "wb") as f:
                pickle.dump(res["out_om"], f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, dst_path)

            reloaded = pickle.loads(dst_path.read_bytes())
            verify_retained_bit_exact(d_om, reloaded, rec["p5_kept_oids"])
            out_sha = sha256_file(dst_path)

            rec["output_sha256"] = out_sha
            manifest["scene_details"][sp_tag][sc] = rec
            manifest["output_sha256"]["P5"][sp_tag][sc] = out_sha

            # Aggregate audit counters
            tot_tracks += rec["N_real_tracks"]
            tot_z += len(rec["z_high_oids"])
            tot_d += len(rec["disputed_D_oids"])
            tot_l += len(rec["low_L_oids"])
            tot_veto += len(rec["vetoed_from_Z_oids"])
            tot_p4_veto += len(rec["p4_veto_oids"])
            tot_d_p4 += len(rec["d_p4_pool_oids"])
            tot_p5_add += len(rec["p5_added_oids"])
            tot_p5_rej_d_p4 += len(rec["p5_rejected_from_d_p4_oids"])
            tot_p5_kept += rec["n_kept_P5"]
            tot_renum += diag["n_renumbered"]
            tot_e_missing += diag["n_e_missing"]
            tot_v_missing += diag["n_v_missing"]
            tot_e_eq_0p5 += diag["n_e_eq_0p5"]
            tot_v_eq_0p5 += diag["n_v_eq_0p5"]
            tot_v_round_flips += diag["n_v_rounding_flips"]
            tot_ties_thr += diag["n_exact_ties_thr"]
            tot_score_tie_scenes += diag["n_score_ties_scene"]
            max_e_err = max(max_e_err, diag["max_e_err"])
            min_abs_margin_thr = min(min_abs_margin_thr, diag["min_abs_margin_thr"])
            v_q_hist.update(diag["v_q_hist"])

            if rec["empty_input_P0"]:
                tot_empty_p0 += 1
                empty_p0_scenes.append(sc)
            if rec["empty_after_filter_P5"]:
                tot_empty_p5 += 1
                empty_p5_scenes.append(sc)
            if rec["n_dropped_P5"] > 0:
                n_scenes_diff_p0 += 1
            if rec["vetoed_from_Z_oids"]:
                n_scenes_with_veto += 1
            if rec["p5_added_oids"]:
                n_scenes_with_p5_add += 1

            for tr in rec["tracks"].values():
                dec_hist[tr["decision"]] += 1
                jkey = f"E:{tr['pol_E']}|V:{tr['pol_V']}"
                pol_joint_all[jkey] += 1
                if tr["partition"] == "Z_high":
                    pol_joint_Z[jkey] += 1
                elif tr["partition"] == "D_disputed":
                    pol_joint_D[jkey] += 1

        assert tot_p5_kept == tot_p4_veto + tot_p5_add
        assert tot_tracks == tot_z + tot_d + tot_l
        assert len(manifest["output_sha256"]["P5"][sp_tag]) == len(seqs)

        test_split_audits[sp_tag] = {
            "official_set": official_set,
            "n_scenes": len(seqs),
            "n_tracks_total_P0": tot_tracks,
            "n_exact_1to1_mask_mapped": tot_tracks,
            "n_exact_oid_maps_cross_checked": tot_tracks,
            "n_renumbered_R5D_vs_R4": tot_renum,
            "n_Z_high": tot_z,
            "n_D_disputed": tot_d,
            "n_L_low": tot_l,
            "n_vetoed_from_Z": tot_veto,
            "n_P4_veto_kept": tot_p4_veto,
            "n_D_P4_pool": tot_d_p4,
            "n_P5_added_from_D_P4": tot_p5_add,
            "n_P5_rejected_from_D_P4": tot_p5_rej_d_p4,
            "n_P5_kept_total": tot_p5_kept,
            "n_P5_dropped_total": tot_tracks - tot_p5_kept,
            "kept_fraction_pct": round(100.0 * tot_p5_kept / max(tot_tracks, 1), 2),
            "empty_input_P0_scenes": tot_empty_p0,
            "empty_input_P0_scene_names": empty_p0_scenes,
            "empty_after_filter_P5_scenes": tot_empty_p5,
            "empty_after_filter_P5_scene_names": empty_p5_scenes,
            "n_scenes_P5_diff_P0": n_scenes_diff_p0,
            "n_scenes_with_veto": n_scenes_with_veto,
            "n_scenes_with_p5_add": n_scenes_with_p5_add,
            "E_local_ev_audit": {
                "max_formula_abs_err": max_e_err,
                "n_missing_or_nonfinite": tot_e_missing,
                "n_exact_eq_0p5": tot_e_eq_0p5,
            },
            "V_obj_vlm_audit": {
                "stage2_obj_audit": s2_stats,
                "n_missing_0_queries": tot_v_missing,
                "v_query_count_hist": {str(k): int(v) for k, v in sorted(v_q_hist.items())},
                "n_exact_eq_0p5": tot_v_eq_0p5,
                "n_exact_ties_at_N_over_1_plus_N": tot_ties_thr,
                "n_v_rounding_flips_at_8dec": tot_v_round_flips,
                "min_abs_margin_V_to_thr_in_D_P4": (
                    round(min_abs_margin_thr, 10) if math.isfinite(min_abs_margin_thr) else None
                ),
            },
            "n_scenes_with_exact_score_ties": tot_score_tie_scenes,
            "decision_counts": dict(dec_hist),
            "polarity_joint_all": dict(pol_joint_all),
            "polarity_joint_Z_high": dict(pol_joint_Z),
            "polarity_joint_D_disputed": dict(pol_joint_D),
        }
        print(
            f"  [FROZEN {sp_tag:12s}] P0={tot_tracks:4d} -> Z={tot_z:4d} (veto={tot_veto:2d}) + "
            f"P5_add={tot_p5_add:3d}/{tot_d_p4:3d} (D={tot_d:3d}) => P5={tot_p5_kept:4d}/{tot_tracks:4d} "
            f"({test_split_audits[sp_tag]['kept_fraction_pct']:.2f}%) | empty(P0={tot_empty_p0}, P5={tot_empty_p5}) | "
            f"renum={tot_renum} | max_E_err={max_e_err:.2e} | V_miss={tot_v_missing}",
            flush=True,
        )

    # Write frozen manifest + SHA256 + audit JSON
    m_path = out_dir / "frozen_r5d_p5_test_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2))
    m_sha = sha256_file(m_path)
    (out_dir / "frozen_r5d_p5_test_manifest.sha256").write_text(f"{m_sha}  {m_path}\n")

    full_audit = {
        "phase": "phase1_precheck_and_freeze_complete",
        "wall_sec": round(time.time() - t0, 2),
        "gt_accessed": False,
        "test_eval_scores_accessed": False,
        "rc3d_accessed": False,
        "synthetic_unit_tests": synth,
        "val_65_zero_drift_parity": val_parity,
        "historical_test_inputs_audit": input_audit,
        "test_250_freeze_audit": test_split_audits,
        "frozen_manifest_path": str(m_path),
        "frozen_manifest_sha256": m_sha,
    }
    audit_path = out_dir / "test_precheck_and_freeze_audit.json"
    audit_path.write_text(json.dumps(full_audit, indent=2))
    print(f"\n[PHASE 1 PRECHECK & 250-SCENE FREEZE COMPLETE] in {full_audit['wall_sec']}s", flush=True)
    print(f"  Frozen manifest: {m_path} (SHA256={m_sha})", flush=True)
    print(f"  Audit JSON     : {audit_path}", flush=True)


if __name__ == "__main__":
    main()
