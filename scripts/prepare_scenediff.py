"""Stage the SceneDiff test runners under a new root. No downloads or inference."""
import argparse
from pathlib import Path
import re

SRC = Path(__file__).resolve().parents[1] / "src"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="a new directory on a large local disk")
    root = parser.parse_args().destination.resolve()
    if not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(root)):
        parser.error("Use a simple path without spaces or shell metacharacters.")
    root.mkdir(parents=True, exist_ok=False)
    base = root / "benchmark/results/pr_ext"
    folders = {
        SRC / "stage1_verification": "scenediff_t1_test_frozen",
        SRC / "stage2_recovery": "scenediff_r5d_test_frozen_4b",
        SRC / "pixel_readout_p5": "scenediff_r5d_p5_test_frozen_4b",
    }
    for directory in (SRC / "support").iterdir():
        if directory.is_dir() and directory.name.startswith("scenediff_"):
            folders[directory] = directory.name
    for source, experiment in folders.items():
        for path in source.iterdir():
            if path.suffix not in {".py", ".sh", ".yml"}:
                continue
            target = base / experiment / ("configs" if path.suffix == ".yml" else "scripts")
            target.mkdir(parents=True, exist_ok=True)
            text = path.read_text().replace("/data2/ACL2026/benchmark", str(root / "benchmark"))
            text = text.replace("/data3/pengrui/", str(root / "storage") + "/")
            (target / path.name).write_text(text)
    for path in ("benchmark/data/raw/scenediff", "storage/models/Qwen", "storage/venvs",
                 "benchmark/results/pr_ext/scenediff_official/repos",
                 "benchmark/results/pr_ext/scenediff_official/checkpoints"):
        (root / path).mkdir(parents=True, exist_ok=True)
    print("Created", root)
    print("Install external inputs as described in INFERENCE.md before running the stages.")


if __name__ == "__main__":
    main()
