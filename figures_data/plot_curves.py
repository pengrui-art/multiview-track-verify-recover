"""Check the six CSV envelopes and export the manuscript's Figure 5.

Run with Python 3.10+, pdflatex and pdftoppm. LaTeX for the paper itself only
needs curves.tex and the six CSV files. The wrapper omits the caption.
"""

import csv
import itertools
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAPPER = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,txfonts}
\input{layout}
\renewenvironment{figure*}[1][]{\begin{minipage}{522pt}}{\end{minipage}}
\renewcommand{\caption}[1]{\unskip}
\begin{document}%
\input{figures/curves}%
\end{document}
"""


def envelope(split, stage):
    with (HERE / f"test_{split}_{stage}.csv").open() as source:
        points = [(float(r["recall"]), float(r["precision"])) for r in csv.DictReader(source)]
    assert points[0][0] == 0
    # Precision belongs to the interval ending at each recorded recall.
    area = 0
    for (prev, last), (recall, precision) in itertools.pairwise(points):
        assert prev < recall <= 100 and 0 <= precision <= last <= 100
        area += (recall - prev) * precision / 100
    return points[-1][0], area


def check_panels():
    panels = [
        line for line in (HERE / "curves.tex").read_text().splitlines() if line.startswith(r"\prpanel{")
    ]
    assert len(panels) == 2
    for line in panels:
        split, _, *labels = re.findall(r"\{([^{}]+)\}", line)
        values = [envelope(split, stage) for stage in ("B0", "T1", "R5_D")]
        start, fixed, end = [v[0] for v in values]
        assert start == fixed
        expected = [f"{start:.8f}", f"{end:.8f}", f"{end - start:.1f}"] + [
            f"{ap:.2f}" for _, ap in values
        ]
        assert labels == expected, (split, labels, expected)
        print(split, "recall endpoints, gain (pp), scene AP (%)", *labels)


if __name__ == "__main__":
    check_panels()
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        tex = temp / "curves.tex"
        tex.write_text(WRAPPER)
        subprocess.run(
            [
                "pdflatex",
                "-halt-on-error",
                "-interaction=batchmode",
                f"-output-directory={work}",
                str(tex),
            ],
            check=True,
            cwd=HERE.parent,
        )
        assert "Overfull" not in (temp / "curves.log").read_text()
        pdf = temp / "curves.pdf"
        subprocess.run(
            ["pdftoppm", "-singlefile", "-r", "600", "-png", str(pdf), str(temp / "curves")], check=True
        )
        for suffix in ("pdf", "png"):
            shutil.copyfile(temp / f"curves.{suffix}", HERE / f"curves.{suffix}")
