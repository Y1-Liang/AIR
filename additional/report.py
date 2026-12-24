"""Build a comparison from a tables.sh run without changing bundled evidence."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from additional.experiment import ROOT, TASKS
from additional.tables import report, MODELS, METHODS
from additional.compare import compare


def assemble(mode, out):
    folder = out / "report"
    folder.mkdir(exist_ok=True)
    published = json.loads((ROOT / "additional/evidence/summary.json").read_text())
    scores = {}
    for key in MODELS:
        for method in METHODS:
            group = "air" if method == "air" else "refs"
            path = out / (key + "-" + group)
            for task in TASKS:
                stem = f"{key}_{task}_{method}"
                rec = json.loads((path / (stem + ".metrics.json")).read_text())
                if mode == "score":
                    src = ROOT / "additional/evidence"
                    rec["run"] = published[stem]["run"]
                    for k in ("sha256", "n", "rows_with_injection"):
                        if rec[k] != published[stem][k]:
                            raise ValueError(f"Different {stem} {k}: {rec[k]}")
                    a, b = rec["measured"], published[stem]["measured"]
                    if len(a) != len(b) or any(
                        not math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                        for x, y in zip(a, b)
                    ):
                        raise ValueError(f"Different {stem} scores: {a} vs {b}")
                else:
                    src = path
                    rec["run"] = path.name
                pred = src / (stem + ".jsonl")
                if [hashlib.sha256(pred.read_bytes()).hexdigest()] != rec["sha256"]:
                    raise ValueError(f"Hash mismatch: {stem}")
                shutil.copyfile(pred, folder / pred.name)
                scores[stem] = rec
    (folder / "summary.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf8"
    )
    report(folder, ROOT / "additional/history/results/historical_scores.csv")
    if (ROOT / "additional/history/answers.zip").is_file():
        compare(folder)
    else:
        print("Historical answers are optional. Skipping text agreement.")
    print("Verified", len(scores), "sets.", folder / "tables.md", folder / "tables.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["score", "run"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    assemble(a.mode, a.out)
