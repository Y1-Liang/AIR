"""Recompute the published AIR and appendix scores using anonymized counts."""

import collections
import gzip
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def captions(rows):
    """Rows hold object counts, hypothesis/reference lengths and clipped matches."""
    h, objects, recalled, truth, length, reference, *matches = map(
        sum, zip(*rows, strict=True)
    )
    cumulative, bleu = 1.0, 0.0
    for i, correct in enumerate(matches):
        guesses = sum(max(row[4] - i, 0) for row in rows)
        cumulative *= (correct + 1e-15) / (guesses + 1e-9)
        bleu += 25 * cumulative ** (1 / (i + 1))
    bleu *= math.exp(min(0.0, 1 - (reference + 1e-9) / (length + 1e-15)))
    return [
        100 * sum(row[0] > 0 for row in rows) / len(rows),
        100 * h / objects,
        bleu,
        100 * recalled / truth,
    ]


def scores(task, rows, model, appendix):
    if task == "chair":
        return captions(rows)[: 4 if appendix else 3]
    if task == "mme":
        pairs = collections.defaultdict(list)
        for category, first, second in rows:
            pairs[category].append((first + second) / 2 + int(first and second))
        if len(rows) != 1187 or len(pairs) != 14:
            raise ValueError("Incomplete MME pairs")
        d = {k: 100 * statistics.mean(v) for k, v in pairs.items()}
        cog = sum(
            d[k]
            for k in "commonsense_reasoning numerical_calculation text_translation code_reasoning".split()
        )
        if appendix:
            return [sum(d.values()), sum(d.values()) - cog, cog]
        return [
            sum(d[k] for k in "existence count position color".split()),
            d["existence"],
            d["count"],
            d["position"],
            d["color"],
            cog,
        ]
    if task == "mmbench":
        if len(rows) != (1176 if model == "llava" else 1164):
            raise ValueError("Incomplete MMBench groups")
        return [100 * statistics.mean(all(group) for group in rows)]
    out = []
    for name in ("random", "popular", "adversarial"):
        c = collections.Counter(rows[name])
        if sum(c.values()) != 3000 or c["tp"] + c["fn"] != 1500:
            raise ValueError("Incomplete POPE split")
        out.extend(
            [
                100 * (c["tp"] + c["tn"]) / 3000,
                200 * c["tp"] / (2 * c["tp"] + c["fp"] + c["fn"]),
            ]
        )
    return out


def main():
    def read(name):
        return json.loads((ROOT / "results" / name).read_text(encoding="utf8"))

    main = read("main.json")["results"]
    appendix = read("appendix.json")
    with gzip.open(ROOT / "results/events.json.gz", "rt", encoding="utf8") as f:
        records = json.load(f)
    expected = {f"main/{k}" for k in main} | set(appendix["predictions"])
    if set(records) != expected or len(expected) != 53:
        raise ValueError("Expected 19 main runs and 34 appendix runs")
    for key, record in records.items():
        parts = key.split("/")
        if parts[0] == "main":
            row = main[parts[1]]
            reference = row["scores"] + (
                [row["bleu_proxy"]] if row["task"] == "chair" else []
            )
            digest = row["sha256"]
        else:
            table, name, method = parts
            reference = appendix[table][name][method]
            digest = appendix["predictions"][key]
        result = scores(
            record["task"], record["rows"], record["model"], parts[0] != "main"
        )
        if record["sha256"] != digest or not all(
            math.isclose(x, y, rel_tol=0, abs_tol=1e-7)
            for x, y in zip(result, reference, strict=True)
        ):
            raise ValueError(f"Mismatch for {key}: {result} vs {reference}")
        print(key, " ".join(f"{v:.2f}" for v in result))
    print("Verified 19 main and 34 appendix runs from scoring counts.")


if __name__ == "__main__":
    main()
