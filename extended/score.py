"""Score full prediction sets. Same MMBench v1.0 groups for all three models."""

import argparse
import collections
import csv
import json
import hashlib
from pathlib import Path
from evaluate import read, score, evaluator
from scoring.score_chair import coco_bleu

CATS = [
    "attribute_reasoning",
    "coarse_perception",
    "finegrained_perception (cross-instance)",
    "finegrained_perception (instance-level)",
    "logic_reasoning",
    "relation_reasoning",
]


def mmbench(path):
    rows = read(path)
    source = read("data/mmbench.jsonl")
    base = {r["question_id"]: r for r in source}
    answers = {r["question_id"]: r["caption"].strip().upper() for r in rows}
    if len(rows) != 4377 or set(answers) != set(base) or len(answers) != 4377:
        raise ValueError(f"Bad MMBench coverage in {path}")
    if any(r["text"] != base[r["question_id"]]["text"] for r in rows):
        raise ValueError("Prompt mismatch")
    cats = {k: collections.defaultdict(list) for k in CATS}
    with open(
        "additional/mmbench_audit/release1164/metadata.tsv",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        meta = list(csv.DictReader(f, delimiter="\t"))
    if len({int(r["index"]) for r in meta}) != len(meta) or len(meta) != 4329:
        raise ValueError("Require v1.0 metadata")
    for r in meta:
        i = int(r["index"])
        cats[r["l2_category_official"]][i % 1000000].append(
            answers[i] == r["answer_official"]
        )
    counts = [len(g) for g in cats.values()]
    if counts != [199, 296, 143, 293, 118, 115]:
        raise ValueError("Unexpected group sizes")
    correct = [sum(map(all, g.values())) for g in cats.values()]
    return [100 * c / n for c, n in zip(correct, counts)] + [
        100 * sum(correct) / sum(counts)
    ]


def chair(path):
    s = score("chair", [path])
    refs = evaluator(Path("data")).references
    rows = read(path)
    pairs = [
        (r["caption"].split(), [x.split() for x in refs[r["image_id"]]]) for r in rows
    ]
    return [s["CHAIRs"], s["CHAIRi"], 25 * sum(coco_bleu(pairs)), s["Recall"]]


def compare(out, main):
    paths = {}
    for model, k in [("llava", "l"), ("qwen", "q"), ("glm", "g")]:
        name = "" if model == "llava" else model + "_"
        for m in ["air", "vanilla", "memvr", "vcd", "visaug"]:
            folder = main / (name + "mmbench") if m == "air" else out / (k + "11")
            paths["11/" + model + "/" + m] = folder / (name + "mmbench_" + m + ".jsonl")
    for n in (64, 128, 256):
        for m in ("vanilla", "memvr", "air"):
            folder = main / "26" if n == 64 and m == "air" else out / f"len{n}_{m}"
            paths[f"19/{n}/{m}"] = folder / f"chair_{m}.jsonl"
    for name in ["matched", "random", "average", "noise", "random06", "noise06"]:
        paths["control/" + name] = out / name / "chair_air.jsonl"
    for model, key in (("llava", "l"), ("qwen", "q")):
        for m in ("air", "vanilla"):
            paths["17/" + model + "/" + m] = (
                out
                / ("adv_" + key)
                / (("qwen_" if key == "q" else "") + f"chair_{m}.jsonl")
            )
    result = {}
    for key, path in paths.items():
        if not path.exists():
            print("Missing", key)
            continue
        rows = read(path)
        if len(rows) != (4377 if key.startswith("11/") else 500):
            print("Incomplete", key, len(rows))
            continue
        if key.startswith("19/") and any(
            r["tokens"] > int(key.split("/")[1]) for r in rows
        ):
            raise ValueError("Length mismatch")
        values = mmbench(path) if key.startswith("11/") else chair(path)
        result[key] = {
            "values": values,
            "n": len(rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(key, *[round(v, 3) for v in values], flush=True)
    for k in ("random", "noise", "random06", "noise06"):
        anchor = main / "26" if k.endswith("06") else out / "matched"
        variant = out / k
        if "control/" + k not in result or not (anchor / "chair_air.jsonl").exists():
            continue
        left = {r["id"]: r for r in read(anchor / "chair_air.jsonl")}
        right = read(variant / "chair_air.jsonl")
        if len(left) != 500:
            continue
        for r in right:
            a, b = left[r["id"]]["patch"], r["patch"]
            if a["kept"] != b["kept"] or len(a["kept"]) != len(b["used"]):
                raise ValueError("Not a matched-count control")
        result["control/" + k].update(
            nonempty=sum(bool(r["patch"]["used"]) for r in right),
            changed=sum(r["caption"] != left[r["id"]]["caption"] for r in right),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--main", type=Path, required=True)
    a = p.parse_args()
    result = compare(a.out, a.main)
    (a.out / "extended.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Scored", len(result), "groups")
