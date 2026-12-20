# Experiment index

The filenames retain the names used in the original runs. The table numbers below refer to the submitted manuscript.

| Directory | Paper | What can be checked |
| --- | --- | --- |
| [identity_decomposition](identity_decomposition) | Tables 2–4 and A.4 (test), Sections 5.2–5.4 and 5.9, Appendix A | Recompute the local main results, fixed-track controls, changes in object coverage by type, precision contributions and paired intervals. |
| [table3_dual_control](table3_dual_control) | Tables 3 and 4 | Reconstruct global and local controls from observation and track CSV files with `table2_audit.py`. |
| [table4_5_validation](table4_5_validation) | Tables 4 and A.2 | Validation results and original replay script. Regeneration requires model outputs and benchmark labels. |
| [table6_matched_budget](table6_matched_budget) | Table A.3 | Validation site evidence controls and calibration results. Full replay uses cached tracks and features. |
| [revision_diagnostics](revision_diagnostics) | Tables 5, 6 and A.5, Section 5.9 | Fusion rules, model sizes, recovery, parent retention, abstention and sensitivity results. The cached pool allows only smaller new-track limits of 6 and 8 against 12. The final selection cap is separate. |
| [identity_and_move_audit](identity_and_move_audit) | Section 5.9 | Stored move and identity audits. Repeating the search over every two-visit mask requires original masks. |
| [table7_rc3d_transfer](table7_rc3d_transfer) | Table 7 | Predictions, per-pair results and original freeze manifest. The portable replay checks the three released JSONL digests. The manifest also records intermediate files from the original run, excluded from this release. |
| [table8_computational_cost](table8_computational_cost) | Table 8 | `table7_audit.py` aggregates 4,250 stage measurements for 250 pairs. Accuracy and timing used separate proposal runs. |

## Reading the evaluation records

* In `identity_decomposition/matches.json`, the keys are split and pair ID. The `gt` mapping records the binary category of each annotation. Each T1 or Full row is [track ID, score, predicted category, best match ID, best same-category match ID]. A null match means that no eligible annotation passed the strict stacked IoU threshold of 0.5. Category 1 is a move and 0 combines additions and removals. IDs are local to the video pair. B0 uses the same masks and assignments as T1.
* `localization.json` stores the number of annotated frame regions, a list of [confidence, matched] entries per method and per-pair pixel counts [TP, FP, FN]. P5 has pixel counts only. The official evaluator resolves duplicate region matches before export. The offline checks start from these assignments. They do not rerun mask matching or video inference.
* `replay.py` pools the ranked lists by split and uses 2,000 paired draws with seed 2026. The Kitchen sensitivity analysis resamples 77 connected components defined by shared capture IDs. `ap_accounting.py` partitions the interpolated precision contributions into gained, lost and retained identities. `localization.py` pools the pixel counts and frame detections and resamples the Image AP difference. The checks compare with stored results without overwriting them.
* `audit_masks.py` and `export_localization.py` are export utilities for an existing SceneDiff experiment tree with predictions and labels. `val_turnover.py` uses the original validation caches. They are separate from the offline checks. Use only trusted inputs for scripts that read pickle files.
