#!/usr/bin/env python3
"""Run all self-contained offline audits for the paper without GPUs or datasets."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(title: str, cmd: list[str], cwd: Path) -> None:
    print(f"\n=== {title} ===")
    print("$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(cwd), check=False)
    if res.returncode != 0:
        raise SystemExit(f"FAILED ({res.returncode}): {title}")


def verify_identity_and_moves() -> None:
    print("\n=== Section 5.9: Identity & 26-Move Audit JSON Check ===")
    ia = json.loads(
        (ROOT / "experiments/identity_and_move_audit/identity_audit.json").read_text()
    )
    nm = json.loads(
        (ROOT / "experiments/identity_and_move_audit/new_moves.json").read_text()
    )

    sdv_b0 = ia["test_varied"]["stages"]["B0"]["hits"]
    sdv_r5 = ia["test_varied"]["stages"]["R5_D"]["hits"]
    sdk_b0 = ia["test_kitchen"]["stages"]["B0"]["hits"]
    sdk_r5 = ia["test_kitchen"]["stages"]["R5_D"]["hits"]
    assert (sdv_b0, sdv_r5) == (211, 238), f"Unexpected SD-V hits: {(sdv_b0, sdv_r5)}"
    assert (sdk_b0, sdk_r5) == (118, 150), f"Unexpected SD-K hits: {(sdk_b0, sdk_r5)}"

    matches = json.loads(
        (ROOT / "experiments/identity_decomposition/matches.json").read_text()
    )
    for split, pairs in matches.items():
        gains = set()
        for scene, pair in pairs.items():
            pre = {t[3] for t in pair["T1"]}
            post = {t[3] for t in pair["Full"]}
            gains.update((scene, gt) for gt in post - pre if gt and pair["gt"][gt] == 1)
        rows = nm["splits"]["test_" + split]["newly_covered_moves"]
        assert gains == {(r["scene"], r["gt"]) for r in rows}
        for r in rows:
            tracks = pairs[r["scene"]]["Full"]
            hit = max((t for t in tracks if t[3] == r["gt"]), key=lambda t: t[1])
            assert (hit[0], hit[2] + 1) == (r["credited_track"], r["credited_visits"])
            if hit[2] == 0:
                assert not any(t[4] == r["gt"] for t in tracks)
                assert (r["best_two_visit_iou"] or 0) <= 0.5

    c_v = nm["splits"]["test_varied"]["counts"]
    c_k = nm["splits"]["test_kitchen"]["counts"]
    total_gained = c_v["gained"] + c_k["gained"]
    total_lost = c_v["lost"] + c_k["lost"]
    one_visit_moves = (
        c_v["new_moves_credited_on_one_visit"] + c_k["new_moves_credited_on_one_visit"]
    )
    two_visit_above = (
        c_v["any_two_visit_iou_above_threshold"]
        + c_k["any_two_visit_iou_above_threshold"]
    )
    assert (total_gained, total_lost) == (70, 11)
    assert one_visit_moves == 26
    assert two_visit_above == 0
    print(
        f"PASS: SD-V {sdv_b0}->{sdv_r5}, SD-K {sdk_b0}->{sdk_r5} "
        f"(+{total_gained}/-{total_lost}, net +{total_gained - total_lost}); "
        f"one-visit newly credited moves = {one_visit_moves}, "
        f"two-visit candidates > 0.5 IoU = {two_visit_above}/{one_visit_moves}."
    )


def verify_rc3d_summary() -> None:
    print("\n=== Table 7: RC-3D Zero-Shot Transfer Summary Check ===")
    rc = json.loads(
        (ROOT / "experiments/table7_rc3d_transfer/rc3d_summary.json").read_text()
    )
    assert rc["audit"]["n_pairs"] == 100
    assert rc["audit"]["n_gt"] == 200
    b0 = rc["results"]["B0"]["Both"]["ap50_pct"]
    t1 = rc["results"]["T1"]["Both"]["ap50_pct"]
    full = rc["results"]["Full"]["Both"]["ap50_pct"]
    assert abs(b0 - 58.877498) < 1e-4
    assert abs(t1 - 62.310584) < 1e-4
    assert abs(full - 63.027825) < 1e-4
    assert rc["results"]["B0"]["Both"]["tp"] == 148
    assert rc["results"]["T1"]["Both"]["tp"] == 148
    assert rc["results"]["Full"]["Both"]["tp"] == 148
    from hashlib import sha256
    folder = ROOT / "experiments/table7_rc3d_transfer"
    manifest = (folder / "freeze.json").read_bytes()
    assert sha256(manifest).hexdigest() == rc["audit"]["freeze_hash"]
    for name in ("B0", "T1", "Full"):
        key = f"frozen/{name}.jsonl"
        data = (folder / key).read_bytes()
        assert sha256(data).hexdigest() == json.loads(manifest)["sha256"]["outputs/" + key]
        assert len({json.loads(line)["id"] for line in data.splitlines()}) == 100
    print(
        f"PASS: RC-3D Both AP50 (%) = B0 {b0:.2f} -> T1 {t1:.2f} -> R5_D {full:.2f} "
        f"(148 of 200 GT boxes matched across 100 pairs)."
    )


def main() -> None:
    if not __debug__:
        raise SystemExit("Audits require Python assertions. Disable -O and PYTHONOPTIMIZE.")
    for name in ("replay", "ap_accounting", "localization"):
        run_step(f"Tables 2–4: {name}", [sys.executable, f"{name}.py"],
                 ROOT / "experiments/identity_decomposition")
    run_step(
        "Table 3: Same-Model Dual-View Verification Control Audit",
        [sys.executable, "table2_audit.py"],
        ROOT / "experiments/table3_dual_control",
    )
    run_step(
        "Table 8: 250-Scene Computational Cost Audit",
        [sys.executable, "table7_audit.py"],
        ROOT / "experiments/table8_computational_cost",
    )
    verify_identity_and_moves()
    verify_rc3d_summary()
    print("\nALL OFFLINE AUDITS PASSED.")


if __name__ == "__main__":
    main()
