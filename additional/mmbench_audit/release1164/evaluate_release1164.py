"""Score both 20230712 answers and historical archives against MMBench v1.0 EN dev."""

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METADATA = HERE / "metadata.tsv"
TARGET11 = {
    "Qwen-VL-Chat": dict(
        vanilla=59.88, VCD=60.31, memvr=60.05, visaug=60.05, ours=60.05
    ),
    "glm-4v-9b": dict(vanilla=81.27, VCD=80.15, memvr=81.27, visaug=81.27, ours=81.27),
}


@lru_cache(None)
def source():
    with METADATA.open(encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f, delimiter="\t"))
    primary = [
        json.loads(l)
        for l in (ROOT / "data/mmbench.jsonl").read_text(encoding="utf8").splitlines()
    ]
    old = {r["question_id"]: r for r in primary}
    indexes = {int(r["index"]) for r in meta}
    if (
        len(meta) != 4329
        or len(indexes) != 4329
        or len(old) != 4377
        or not indexes <= old.keys()
    ):
        raise ValueError("MMBench version mismatch")
    for r in meta:
        if old[int(r["index"])]["label"] != r["answer_local_primary"]:
            raise ValueError("Old label mismatch")
    if sum(r["answer_official"] != r["answer_local_primary"] for r in meta) != 87:
        raise ValueError("Incorrect v1.0 label map")
    return meta, old


def evaluate_rows(predictions, *, old_labels=False):
    meta, old = source()
    by_id = {}
    for r in predictions:
        idx = int(r["question_id"])
        if idx in by_id or idx not in old:
            raise ValueError(f"Duplicate or unknown ID {idx}")
        if "caption" in r:
            answer = r["caption"].strip().upper()
            if r["text"] != old[idx]["text"]:
                raise ValueError(f"Input mismatch {idx}")
        else:
            if r["prompt"] != old[idx]["text"]:
                raise ValueError(f"Historical prompt mismatch {idx}")
            text = r["text"].strip().upper()
            answer = (
                text[:1]
                if len(text) == 1 or text[1:2] in (" ", ".", ")", ":", ";", ",", "-")
                else ""
            )
        by_id[idx] = answer
    if by_id.keys() != old.keys():
        raise ValueError("Expected all 4377 source answers")
    grouped = defaultdict(list)
    categories = {}
    nonletter = 0
    for r in meta:
        i = int(r["index"])
        g = i % 1_000_000
        label = r["answer_local_primary" if old_labels else "answer_official"]
        grouped[g].append(by_id[i] == label)
        nonletter += by_id[i] not in ("A", "B", "C", "D")
        categories[g] = r["l2_category_official"]
    if Counter(map(len, grouped.values())) != {2: 89, 3: 149, 4: 926}:
        raise ValueError("Incomplete CircularEval groups")
    correct = sum(map(all, grouped.values()))
    row_correct = sum(map(sum, grouped.values()))
    subscores = {}
    for c in sorted(set(categories.values())):
        values = [all(v) for g, v in grouped.items() if categories[g] == c]
        subscores[c] = dict(
            n=len(values), correct=sum(values), score=100 * sum(values) / len(values)
        )
    return dict(
        source="20230712 prompts",
        labels="20230712" if old_labels else "v1.0 EN dev",
        rows=len(meta),
        groups=len(grouped),
        correct_groups=correct,
        circular=100 * correct / len(grouped),
        row_correct=row_correct,
        row_acc=100 * row_correct / len(meta),
        nonletter=nonletter,
        categories=subscores,
    )


def historical():
    results = {}
    with zipfile.ZipFile(ROOT / "additional/history/answers.zip") as z:
        for model, targets in TARGET11.items():
            for method, paper in targets.items():
                key = model + "_" + method
                f = "mmbench/answers/mmbench_dev_20230712/" + key + ".jsonl"
                answers = [json.loads(x) for x in z.read(f).splitlines()]
                out = evaluate_rows(answers)
                out["index_only_old_labels"] = evaluate_rows(answers, old_labels=True)[
                    "circular"
                ]
                out["table11"] = paper
                out["match_at_2dp"] = round(out["circular"], 2) == paper
                results[key] = out
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pred",
        type=Path,
        help="One 4377-row file. Without this option re-score all 10 historical files.",
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.pred:
        result = evaluate_rows(
            [json.loads(l) for l in a.pred.read_text(encoding="utf8").splitlines()]
        )
    else:
        result = historical()
    text = json.dumps(result, indent=2) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text, encoding="utf8")
    else:
        print(text)
