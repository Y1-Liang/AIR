"""Write the paper and measured columns for every appendix method."""

import argparse
import csv
import json
from pathlib import Path

from appendix_pdf import PAPER, LABELS

# The AIR reference rows are shared with the PDF generator.
METHODS = ("vanilla", "vcd", "memvr", "visaug")
BASELINES = {
    "table8": {
        "llava": [
            [6.8, 2.9, 22.9, 52.4],
            [8.2, 4.0, 21.7, 50.0],
            [6.6, 2.9, 22.8, 52.3],
            [7.0, 3.1, 23.0, 52.4],
        ],
        "qwen": [
            [6.6, 2.9, 21.4, 52.1],
            [6.6, 2.9, 21.6, 52.0],
            [7.0, 3.2, 21.3, 52.3],
            [6.6, 3.0, 21.4, 51.7],
        ],
    },
    "table9": {
        "coco": [
            [84.5, 81.9, 84.0, 81.4, 83.0, 80.5],
            [84.7, 82.1, 84.2, 81.6, 83.1, 80.6],
        ],
        "aokvqa": [
            [86.2, 84.5, 86.2, 84.5, 81.2, 80.0],
            [86.8, 85.3, 86.8, 85.3, 81.6, 80.6],
        ],
        "gqa": [
            [86.1, 84.3, 85.1, 83.3, 82.1, 80.5],
            [86.3, 84.5, 85.2, 83.4, 82.2, 80.7],
        ],
    },
    "table10": {
        "llava": [
            [1863.89, 1506.03, 357.86],
            [1822.04, 1484.90, 337.14],
            [1890.95, 1512.38, 378.57],
            [1746.55, 1423.69, 322.86],
        ],
        "qwen": [
            [1818.06, 1475.20, 342.86],
            [1814.87, 1465.94, 348.93],
            [1802.14, 1464.64, 337.50],
            [1801.61, 1472.33, 329.28],
        ],
        "glm": [
            [2161.28, 1681.64, 479.64],
            [2153.72, 1668.72, 485.00],
            [2161.28, 1681.64, 479.64],
            [2161.53, 1681.89, 479.64],
        ],
    },
}
COLUMNS = {
    "table8": ["CHAIRs", "CHAIRi", "BLEU (reproduced proxy)", "Recall"],
    "table9": [
        f"{s} {v}" for s in ("Random", "Popular", "Adversarial") for v in ("Acc", "F1")
    ],
    "table10": ["Overall", "Perception", "Cognition"],
}
NAMES = {
    "air": "AIR",
    "vanilla": "Vanilla",
    "visaug": "VAF (local approximation)",
    "memvr": "MemVR",
    "vcd": "VCD",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results/appendix.json"))
    p.add_argument("--output", type=Path, default=Path("results/appendix.csv"))
    a = p.parse_args()
    report = json.loads(a.input.read_text(encoding="utf8"))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "Table",
                "Model",
                "Dataset",
                "Method",
                "Metric",
                "Direction",
                "Paper",
                "Reproduced",
                "Delta",
            ]
        )
        for t, groups in BASELINES.items():
            prec = 2 if t == "table10" else 1
            for k, baseline in groups.items():
                names = ("vanilla", "memvr") if t == "table9" else METHODS
                methods = dict(zip(names, baseline, strict=True))
                methods["air"] = PAPER[t][k]
                model = "Qwen-VL-Chat" if t == "table9" else LABELS[t][k]
                dataset = (
                    LABELS[t][k]
                    if t == "table9"
                    else "MME" if t == "table10" else "MS COCO"
                )
                for name, ref in methods.items():
                    values = report[t][k][name]
                    for label, x, y in zip(COLUMNS[t], ref, values, strict=True):
                        w.writerow(
                            [
                                t[5:],
                                model,
                                dataset,
                                NAMES[name],
                                label,
                                "lower" if label.startswith("CHAIR") else "higher",
                                f"{x:.{prec}f}",
                                f"{y:.{prec}f}",
                                f"{round(y-x, prec) or 0.0:.{prec}f}",
                            ]
                        )


if __name__ == "__main__":
    main()
