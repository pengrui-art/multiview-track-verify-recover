# Reliability-aware track verification and proposal recovery for multiview object change detection

Rui Peng · College of Artificial Intelligence, Zhejiang A&F University · pengrui130@gmail.com

![Overview of verification and recovery on a SceneDiff office pair](assets/graphical_abstract.png)

The detector compares two RGB videos recorded at the same site. Verification weights a local comparison across visits by the fraction of frames supporting each track within a visit. Recovery uses geometry, appearance and site evidence to link unused regions, complete tracks and separate merged objects. The main method uses frozen pretrained weights.

## Reproduce the main results on CPU

Run from the repository root, or the root of the extracted supplementary archive. Use Python 3.11 or 3.12 with NumPy. No network, GPU, checkpoint or original video is needed for these checks. Keep Python assertions enabled.

```bash
python3 -m pip install numpy==1.26.4
python3 scripts/verify_offline_audits.py
```

The script recomputes track rankings, scene and type AP, matched object counts, image AP, pixel IoU, the AP decomposition and selected paired intervals from released evaluation records. It also checks scores against 6,626 initial observations and recomputes runtime, query and memory summaries. For the two-visit search on 26 moves and the RC-3D summary it checks saved counts. See the [experiment index](experiments/README.md) for inputs, limitations and provenance.

| SceneDiff test results | Varied scene AP | Kitchen scene AP | Varied hits | Kitchen hits |
| --- | ---: | ---: | ---: | ---: |
| Local SceneDiff (B0) | 24.01 | 12.07 | 211 | 118 |
| Local comparison alone | 26.84 | 18.78 | 211 | 118 |
| Track support alone | 35.79 | 23.38 | 211 | 118 |
| Verification (T1) | 37.77 | 26.21 | 211 | 118 |
| Verification and recovery (Full or R5_D) | 40.79 | 31.95 | 238 | 150 |

Recovery gains 70 objects and loses 11 under type-agnostic matching. With the change category required, it covers 41 more additions or removals and 19 fewer moves. Scene AP increases by 3.02 points on Varied (paired 95% interval −0.50 to 7.28) and 5.74 on Kitchen (1.80 to 10.24). Stage 1 costs a median 5.83 seconds per video pair with cached proposals.

We developed recovery on 10 Varied and 55 Kitchen validation pairs and extended the analysis to 40 further Varied validation pairs. The pixel filter (P5) was developed separately after the upstream test results were known. It affects only the binary maps. Additional test ablations and threshold sweeps are retrospective. The reported method retains the frozen operating point.

## Recompute RC-3D box AP50

Download the original [RC-3D archive](https://thor.robots.ox.ac.uk/cyws-3d/rc3d.tar) from the [CYWS-3D authors](https://github.com/ragavsachdeva/CYWS-3D). Supply the unmodified tar file to the standard-library replay.

```bash
python3 src/rc3d_transfer/replay_portable.py /path/to/rc3d.tar
```

The script checks the archive and prediction digests, reads the annotations directly from the tar file and recomputes all nine AP50 values. Pooled AP50 is 58.88, 62.31 and 63.03 for B0, T1 and Full. All three match 148 of 200 boxes.

## Inference, data and terms

[Inference instructions](INFERENCE.md) describe the separate GPU workflow, the upstream repositories and the models. Original videos, images, masks, model weights and large intermediate caches are obtained or generated separately. The supplementary archive contains the same source files and audit records as the corresponding Git commit.

Our code is released under the [MIT license](LICENSE). Helpers adapted from [SceneDiff](https://github.com/yuqunw/scene_diff) and [STILL](https://github.com/Oran9er/STILL) retain their [SceneDiff](src/support/LICENSE.SceneDiff) and [STILL](src/support/LICENSE.STILL) notices. The illustrative office frames in the graphical abstract are from SceneDiff. Original datasets, models and third-party code remain subject to their providers' terms.
