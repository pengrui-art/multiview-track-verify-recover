# Reliability-Aware Track Verification and Proposal Recovery for Multiview Object Change Detection

Official code, evaluation protocols, and offline audit records for:

> **Reliability-aware track verification and proposal recovery for multiview object change detection**
> **Rui Peng**
> College of Artificial Intelligence, Zhejiang A&F University, Hangzhou, China
> Contact: `pengrui130@gmail.com`

![Graphical Abstract](assets/graphical_abstract.png)
*Graphical abstract illustrating frozen two-stage reliability-aware verification and proposal recovery on multiview SceneDiff scenes (images sourced from the SceneDiff benchmark).*

---

## Overview

Multiview object change detection compares two unposed video visits of the same 3D scene to identify objects that appeared, disappeared, or moved. Existing pipelines built on frozen 3D foundation models suffer from two distinct failure modes:

1. **Ranking corruption**: one-frame or weakly supported false-positive tracks frequently outrank genuinely changed objects, suppressing scene-level Average Precision (AP).
2. **Proposal omission**: missed detections or over-merged candidate tracks leave true changed objects absent from the candidate set altogether, imposing an upper bound on recall that reranking alone cannot break.

This repository provides a **training-free, two-stage inference-time framework** built entirely on frozen foundation models ($\pi^3$ geometry, SAM ViT-H segmentation, DINOv3 ViT-H/16+ appearance features, and zero-shot Qwen3.5-4B without task fine-tuning or LoRA):

- **Stage 1 — Reliability-Aware Track Verification (`T1`)**: fuses local aligned cross-visit verification with per-visit track frame support ($L_p/T_{v_p}$), promoting persistently visible true changes and demoting short-lived false positives.
- **Stage 2 — Geometric-Semantic Proposal Recovery (`R5_D`)**: repairs proposal omissions via temporal gap filling (`Fill`), cross-frame track linking (`Link`), and multi-object track splitting (`Split`), scored by fused 3D depth vacancy + DINOv3 appearance contrast + local VLM comparison and contextual contrast gating.
- **Decoupled Pixel Readout (`P5`)**: an optional scene-adaptive Otsu foreground-threshold readout that elevates pixel-level IoU without modifying track-level AP rankings.

---

## Key Results

### Main Benchmark Results on SceneDiff Test Splits (Table 2 & Table 3)

| Method | Setup | SD-V Scene AP (%) | SD-V Pixel IoU (%) | SD-K Scene AP (%) | SD-K Pixel IoU (%) | Cached Runtime / Scene | Peak VRAM (Cached) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Local SceneDiff Baseline (`B0`) | Frozen | 24.01 | 37.03 | 12.07 | 19.40 | 0.20 ms | 0.00 GiB |
| Global + Local Verification (no support) | Frozen 4B | 29.61 | 37.03 | 17.72 | 19.40 | 14.37 s | 15.41 GiB |
| Global + Local + Track Support | Frozen 4B | 38.78 | 37.03 | 23.77 | 19.40 | 14.37 s | 15.41 GiB |
| Local Verification + Track Support (`T1`) | Frozen 4B | 37.77 | 37.03 | 26.21 | 19.40 | 5.83 s | 9.84 GiB |
| Full Pipeline (`R5_D`, unfiltered pixel union) | Frozen 4B | **40.79** | **51.66** | **31.95** | 23.13 | 69.74 s | 14.59 GiB |
| Full Pipeline + Decoupled Pixel Filter (`R5_D + P5`) | Frozen 4B | **40.79** | 48.50 | **31.95** | **37.85** | 69.74 s | 14.59 GiB |

- **Zero-shot Cross-Dataset Transfer on RC-3D (100 pairs, 200 boxes, Table 9)**: `B0` 58.88% $\rightarrow$ `T1` 62.31% (+3.43 pt, 95% CI [1.36, 5.31]) $\rightarrow$ `R5_D` **63.03%** (+4.15 pt over `B0`, preserving all 148/148 matched GT boxes while pruning 582 false-positive boxes).
- **Evidential Fusion, VLM Scaling, De-Confounded Controls, & Split-Parent Retention (Tables 5, 7, A.2–A.3)**:
  - Frozen Qwen3.5 scaling across `0.8B` (34.97% / 22.05%), `2B` (36.93% / 23.36%), `4B` (37.77% / 26.21%), and `9B` (37.40% / 26.31%) confirms saturation at 4B.
  - Retaining retired two-visit parent tracks during splitting yields a statistically significant **+1.32 [0.34, 2.54]** Type AP recovery on SD-V (`28.29%` $\rightarrow$ `29.60%`) and raises SD-K Type AP to `23.21%`.
  - Validation pixel-filter confirmation across all 105 validation scenes (`SD-K val`: `19.94%` $\rightarrow$ `38.37%`; `dev10`: plain Otsu `36.30%` $\rightarrow$ P5 LOO `41.76%`) and one-at-a-time hyperparameter sensitivity sweeps confirm flat, non-brittle behavior around every frozen parameter.
- **Instance Identity & Move Audit (Section 5.9)**: Across 250 SceneDiff test scenes, `R5_D` increases matched changed instances from `211` $\rightarrow$ `238` on SD-V (`+36 / -9`) and `118` $\rightarrow$ `150` on SD-K (`+34 / -2`), yielding a net gain of **+59 matched objects** (`+70` gained, `-11` lost; 26 of 70 are single-visit matches on moved objects, with `0/26` two-visit candidates exceeding the 0.5 IoU threshold).

---

## Repository Structure

```text
.
├── assets/
│   └── graphical_abstract.png         # Paper graphical abstract (1600 px PNG preview)
├── scripts/
│   └── verify_offline_audits.py       # One-command offline verification of audit tables & counts
├── src/
│   ├── stage1_verification/           # Stage 1: aligned crop extraction & T1 reliability fusion
│   ├── stage2_recovery/               # Stage 2: Pi3/DINOv3 extraction, Fill/Link/Split, contrast gating
│   ├── pixel_readout_p5/              # Decoupled Otsu pixel-readout module (P5)
│   └── rc3d_transfer/                 # Zero-shot transfer & paired bootstrap evaluation on RC-3D
├── experiments/
│   ├── README.md                      # Mapping between archived experiment records & manuscript tables
│   ├── table3_dual_control/           # Table 3: same-model dual-view control & offline audit (6,626 obs.)
│   ├── table4_5_validation/           # Tables 4 & 6: validation ablations & replay scripts
│   ├── table6_matched_budget/         # Table 8: matched-budget signal attribution on validation
│   ├── table7_rc3d_transfer/          # Table 9: RC-3D summary JSON & per-pair evaluation CSV
│   ├── table8_computational_cost/     # Table 10: 250-scene timing, VRAM, query logs & audit script
│   ├── identity_and_move_audit/       # Section 5.9: instance identity & 26-move one-visit audit records
│   └── revision_diagnostics/          # Tables 5, 7, A.2–A.3: evidential/meta-fusion, de-confounded, split-parent & sensitivity audits
└── figures_data/                      # Precision-Recall CSV exports & Fig. 5 plotting script
```

---

## Quick Start: Offline Verification (No GPU or Datasets Required)

All frozen audit records, per-track observations, timing measurements, and identity counts can be independently re-verified offline on CPU in a few seconds (requires **Python 3.10+** and **NumPy**):

```bash
python3 scripts/verify_offline_audits.py
```

This runs:
1. `experiments/table3_dual_control/table2_audit.py` — rebuilds all track scores from the 6,626 per-frame observations in `table2_observations.csv`, checks SHA-256 provenance records, and re-verifies Table 3 APs and paired bootstrap confidence intervals.
2. `experiments/table8_computational_cost/table7_audit.py` — re-aggregates all 250 test-scene timing, peak-memory, and VLM query logs from `table7_stages.csv` against `table7_scenes.csv` and `table7_results.json`.
3. Cross-checks the frozen JSON audit records for Section 5.9 (`identity_audit.json`, `new_moves.json`) and Table 7 (`rc3d_summary.json`).

---

## Reproducing the Full Pipeline

Running end-to-end inference from raw videos requires the external benchmarks and frozen pretrained checkpoints (not redistributed in this repository due to third-party licenses):

1. **Benchmarks**:
   - [SceneDiff](https://github.com/facebookresearch/SceneDiff) (`SD-V` and `SD-K` validation & test splits)
   - [RC-3D](https://github.com/shantanusachdeva/CYWS-3D) / STILL box-projection evaluation protocol
2. **Frozen Pretrained Models**:
   - **$\pi^3$** (frozen multiview 3D reconstruction backbone from SceneDiff)
   - **SAM ViT-H** (frozen per-frame proposal masks)
   - **DINOv3 ViT-H/16+** (frozen region-level appearance descriptors)
   - **Qwen3.5-4B** (`enable_thinking=False`, zero-shot, no fine-tuning / no LoRA)

> **Path Note**: Archived end-to-end runner scripts inside `src/` and `experiments/` preserve the exact environment variable defaults and path placeholders used during the original frozen runs so that every algorithmic step remains transparent. Before re-running inference on your own hardware, update the input/cache/model paths at the top of the corresponding script or pass them via CLI arguments.

---

## Citation

If you find this work or audit suite useful in your research, please cite:

```bibtex
@article{peng2026reliability,
  title   = {Reliability-aware track verification and proposal recovery for multiview object change detection},
  author  = {Peng, Rui},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Submitted manuscript}
}
```

## License

The code and audit records in this repository are released under the [MIT License](LICENSE). Third-party benchmarks (SceneDiff, RC-3D) and foundation models ($\pi^3$, SAM, DINOv3, Qwen3.5-4B) remain subject to their respective original licenses.
