"""Score 20230712 answers against MMBench v1.0 EN dev."""

import csv
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METADATA = HERE / "metadata.tsv"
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
        answer = r["caption"].strip().upper()
        if r["text"] != old[idx]["text"]:
            raise ValueError(f"Input mismatch {idx}")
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
