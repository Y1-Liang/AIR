"""Score full prediction sets. Same MMBench v1.0 groups for all three models."""

import argparse
import collections
import csv
import json
import hashlib
import re
import statistics
from pathlib import Path
from evaluate import read, score, evaluator
from extended.controls import RANDOM_SEEDS
from scoring.score_chair import coco_bleu

CATS = [
    "attribute_reasoning",
    "coarse_perception",
    "finegrained_perception (cross-instance)",
    "finegrained_perception (instance-level)",
    "logic_reasoning",
    "relation_reasoning",
]


def _random_control_names(out):
    """Return numeric Table 18 random-control directories in seed order."""
    found = []
    for path in out.glob("random_*/chair_air.jsonl"):
        match = re.fullmatch(r"random_(\d+)", path.parent.name)
        if match:
            found.append((int(match.group(1)), path.parent.name))
    return [name for _, name in sorted(found)]


def _mean_random_values(individual):
    """Average each score column across the fixed random control seeds."""
    if not individual:
        raise ValueError("At least one random control is required")
    values = list(individual.values())
    return [
        statistics.fmean(row[index] for row in values)
        for index in range(len(values[0]))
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


def _validate_control_set(result, prefix, root, random_names, require_random=False):
    """Validate one matched AIR reference and its visual-control siblings."""
    if require_random and not random_names:
        expected = ", ".join(f"random_{seed}" for seed in RANDOM_SEEDS)
        raise ValueError(f"Table 18 requires random controls: {expected}")
    if random_names:
        expected = {f"random_{seed}" for seed in RANDOM_SEEDS}
        missing = sorted(expected - set(random_names))
        unexpected = sorted(set(random_names) - expected)
        if missing or unexpected:
            raise ValueError(
                "Table 18 requires random controls "
                f"{', '.join(sorted(expected))}; missing={missing}, "
                f"unexpected={unexpected}"
            )
    for kind in random_names + ["random", "noise", "average"]:
        key = prefix + "/" + kind
        if key not in result:
            continue
        anchor_key = prefix + "/matched"
        if anchor_key not in result:
            raise ValueError("Missing complete AIR caption set for visual controls")
        anchor, variant = root / "matched", root / kind
        reference = json.loads((anchor / "chair.config.json").read_text())
        config = json.loads((variant / "chair.config.json").read_text())
        for item in (reference, config):
            item.pop("out", None)
        if config.pop("control", None) != kind or config != reference:
            raise ValueError(f"Mismatched {kind} control and AIR generation options")
        left = {r["id"]: r for r in read(anchor / "chair_air.jsonl")}
        right = read(variant / "chair_air.jsonl")
        if len(left) != 500 or {r["id"] for r in right} != set(left):
            raise ValueError("Visual control image IDs differ from AIR")
        for r in right:
            original = left[r["id"]]
            a, b = original["patch"], r["patch"]
            used = b["used"]
            if (
                original["image"] != r["image"]
                or b.get("control") != kind
                or a["tau"] != b["tau"]
                or a["kept"] != b["kept"]
                or len(used) != (0 if kind == "average" else len(a["kept"]))
                or len(set(used)) != len(used)
                or not set(used).issubset(range(len(a["distances"])))
                or (kind == "noise" and used != a["kept"])
            ):
                raise ValueError(
                    f"Unmatched visual control for {kind} on image {r['id']}"
                )
        if kind != "average" and not any(
            r["patch"]["used"] and r["triggers"] for r in right
        ):
            raise ValueError(f"No crops were injected by the {kind} control")
        result[key].update(
            nonempty=sum(bool(r["patch"]["used"]) for r in right),
            changed=sum(r["caption"] != left[r["id"]]["caption"] for r in right),
        )
    if random_names:
        individual = {
            name: result[prefix + "/" + name]["values"]
            for name in sorted(random_names)
        }
        mean = _mean_random_values(individual)
        aggregate_key = prefix + "/random"
        result[aggregate_key] = {
            "values": mean,
            "n": 500,
            "seeds": [int(name.split("_", 1)[1]) for name in sorted(random_names)],
            "individual": individual,
        }
        print(aggregate_key + " mean", *[round(v, 3) for v in mean], flush=True)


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
    table18_out = out / "table18" if (out / "table18").is_dir() else out
    random_names = _random_control_names(table18_out)
    if table18_out == out:
        control_names = ["matched", "average", "noise"] + random_names
        if not random_names:
            control_names.insert(1, "random")
        for name in control_names:
            paths["control/" + name] = out / name / "chair_air.jsonl"
    else:
        # Table 21 keeps its historical top-level paths. Table 18 gets a
        # separate root so its P9 reference cannot be reused by Table 21.
        for name in ("matched", "average", "noise"):
            paths["control/" + name] = out / name / "chair_air.jsonl"
        for name in ["matched"] + random_names:
            paths["18/control/" + name] = table18_out / name / "chair_air.jsonl"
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
            raise ValueError(f"Incomplete predictions for {key}: {len(rows)} rows in {path}")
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
    if table18_out == out:
        _validate_control_set(result, "control", out, random_names)
    else:
        _validate_control_set(result, "control", out, [])
        _validate_control_set(
            result, "18/control", table18_out, random_names, require_random=True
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
