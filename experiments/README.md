# Experiment Records and Manuscript Table Mapping

To preserve exact filename compatibility with frozen audit scripts and SHA-256 manifests, original archive filenames (`table2_*`, `table5_*`, `table7_*`) are retained untouched inside clearly labeled directories:

| Directory | Manuscript Reference | Offline Audit / Contents |
| :--- | :--- | :--- |
| `table3_dual_control/` | **Table 3** (Same-model dual-view verification control on 250 SceneDiff test scenes) | `table2_audit.py` replays all 6,626 frame observations (`table2_observations.csv`), per-track scores (`table2_tracks.csv`), APs, and 2,000-draw paired scene bootstrap CIs (`table2_results.json`). |
| `table4_5_validation/` | **Tables 4 & 6** (Validation verification & recovery ablations on SD-V and SD-K) | `validation_replay.py`, `validation.csv`, and `validation.json`. |
| `table6_matched_budget/` | **Table 8** (Matched-budget signal attribution on validation splits) | `table5_replay.py`, `table5_results.csv`, `table5_results.json`, `table5_scenes.csv`. |
| `table7_rc3d_transfer/` | **Table 9** (Zero-shot cross-dataset transfer on 100 RC-3D pairs) | `rc3d_summary.json` (with paired bootstrap CIs and SHA-256 annotation digests) and `rc3d_per_pair.csv`. |
| `table8_computational_cost/` | **Table 10** (250-scene runtime, peak VRAM, and VLM query cost) | `table7_audit.py` re-verifies all 250 scene timings and memory peaks from `table7_stages.csv`, `accuracy_queries.csv`, `manifest.json`, `table7_scenes.csv`, and `table7_results.json`. |
| `identity_and_move_audit/` | **Section 5.9** (Matched-instance identity and 26-move one-visit audit) | `identity_audit.py`, `identity_audit.json`, `check_new_moves.py`, and `new_moves.json`. |
| `revision_diagnostics/` | **Tables 5, 7, A.2, A.3** (Evidential/meta-fusion, support normalizations, de-confounded Stage 2b controls, Soft-NMS, split-parent retention, zero-change abstention, and 105-scene validation hyperparameter sensitivity) | `exp1_stage1_fusion_and_support.{py,json}`, `exp2_stage2_ablations.{py,json}`, `exp3_val_sensitivity_and_timing.{py,json}`. |

Run `python3 scripts/verify_offline_audits.py` from the repository root to execute all self-contained offline verifications.
