"""Recompute SceneDiff Image AP and pooled Pixel IoU from evaluator records."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "varied": ([44.56, 48.77, 52.81], [37.03, 37.03, 51.66, 48.50], [1.23, 6.59]),
    "kitchen": ([21.27, 28.67, 39.10], [19.40, 19.40, 23.13, 37.85], [6.60, 14.77]),
}


def image_ap(rows, n_regions):
    ranked = rows[np.argsort(-rows[:, 0], kind="stable")]
    tp = ranked[:, 1].astype(bool)
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return 100 * envelope[tp].sum() / n_regions


def summarize(split, data):
    counts = np.array([item["gt_regions"] for item in data.values()])
    pixels, ap, parts = [], [], {}
    for name in ("B0", "T1", "Full", "P5"):
        totals = np.sum([item[name]["pixels"] for item in data.values()], axis=0)
        pixels.append(round(float(100 * totals[0] / totals.sum()), 2))
        if name != "P5":
            parts[name] = [np.asarray(item[name]["regions"], dtype=float).reshape(-1, 2)
                           for item in data.values()]
            ap.append(round(float(image_ap(np.concatenate(parts[name]), counts.sum())), 2))
    print(split, "Image AP (B0/T1/Full)", ap, "Pixel IoU (B0/T1/Full/P5)", pixels)
    ref_ap, ref_px, ref_ci = EXPECTED[split]
    assert ap == ref_ap and pixels == ref_px
    rng = np.random.default_rng(2026)
    differences = []
    for sample in rng.integers(len(data), size=(2000, len(data))):
        n_gt = counts[sample].sum()
        full, t1 = (image_ap(np.concatenate([parts[key][i] for i in sample]), n_gt)
                    for key in ("Full", "T1"))
        differences.append(full - t1)
    ci = np.percentile(differences, [2.5, 97.5]).round(2).tolist()
    print("Image AP change (Full minus T1), 95% CI", ci)
    assert ci == ref_ci


if __name__ == "__main__":
    records = json.loads((HERE / "localization.json").read_text())
    matches = json.loads((HERE / "matches.json").read_text())
    assert set(records) == set(matches) == set(EXPECTED)
    for split, data in records.items():
        assert list(data) == list(matches[split])
        summarize(split, data)
