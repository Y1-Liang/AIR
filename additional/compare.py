"""Measure agreement with archived AIR answers after generation and preset selection."""

import argparse
import csv
import json
import os
from pathlib import Path
import zipfile
from additional.experiment import ROOT
from additional.tables import MODELS, COLUMNS
from evaluate import read


def binary(text):
    key = text.strip().lower()[:4]
    return "yes" if "yes" in key else "no" if "no" in key else "other"


def compare(folder):
    with Path("additional/history/results/historical_scores.csv").open(
        encoding="utf-8-sig"
    ) as f:
        history = list(csv.DictReader(f))
    result = []
    with zipfile.ZipFile("additional/history/answers.zip") as z:
        for key, model in MODELS.items():
            for task, columns in COLUMNS.items():
                (file,) = [
                    r["source_file"]
                    for r in history
                    if r["model"] == model
                    and r["method"] == "AIR"
                    and r["task"] == task
                    and r[columns[0][2]]
                ]
                archived = [
                    json.loads(s) for s in z.read(file).splitlines() if s.strip()
                ]
                rows = sorted(
                    read(folder / f"{key}_{task}_air.jsonl"), key=lambda x: x["id"]
                )
                if len(rows) != len(archived):
                    raise ValueError(file)
                if task == "chair":
                    captions = {int(r["image_id"]): r["caption"] for r in archived}
                    old = [captions[r["image_id"]] for r in rows]
                else:
                    if not all(
                        str(r["question_id"]) == str(h["question_id"])
                        and r["text"] == h["prompt"]
                        for r, h in zip(rows, archived)
                    ):
                        raise ValueError("Input order or prompt mismatch: " + file)
                    old = [r["text"] for r in archived]
                new = [r["caption"] for r in rows]
                equal = sum(a.strip() == b.strip() for a, b in zip(new, old))
                norm = {
                    "chair": str.strip,
                    "mme": binary,
                    "mmbench": lambda x: x.strip().upper()[:1],
                }[task]
                normalized = sum(norm(a) == norm(b) for a, b in zip(new, old))
                result.append(
                    dict(
                        model=model,
                        task=task,
                        archive=file,
                        n=len(rows),
                        exact_text=equal,
                        normalized=normalized,
                        normalized_percent=100 * normalized / len(rows),
                    )
                )
    with (folder / "agreement.csv").open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=result[0].keys())
        out.writeheader()
        out.writerows(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("additional/evidence"))
    compare(p.parse_args().folder)
