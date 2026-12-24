#!/usr/bin/env python3
"""Replay the public, per-sample AIR scoring events.

The checked-in ``results/events.json.gz`` file intentionally contains only
scoring facts: a group name, an ordinal row number, correctness and the small
counts needed by the published metric formulas.  It does not contain prompts,
labels, images, captions/model outputs or user-identifying data.

The normal command is dependency-free::

    python tools/replay.py

The optional build command reads the complete local evidence checkout and
rewrites the compressed event file::

    python tools/replay.py --build-from ../AIR-repro

Building CHAIR events needs the local NLTK resources shipped with AIR-repro;
replaying an already-built event file uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import io
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "air-replay-events-v1"
ROOT_MODEL = "llava"
ROOT_METHOD = "air"
ADDITIONAL_MODELS = ("qwen", "glm")
ADDITIONAL_METHODS = ("air", "vanilla", "memvr", "visaug", "vcd")
ROOT_TASKS = ("chair", "coco", "aokvqa", "gqa", "mme", "mmbench")
ADDITIONAL_TASKS = ("chair", "mme", "mmbench")
POPE_TASKS = ("coco", "aokvqa", "gqa")
TASK_SIZE = {"chair": 500, "mme": 2374, "mmbench": 4377}
TASK_SIZE.update({task: 9000 for task in POPE_TASKS})


def _group(model: str, task: str, method: str) -> tuple[str, str, str]:
    return model, task, method


def expected_groups() -> set[tuple[str, str, str]]:
    groups = {_group(ROOT_MODEL, task, ROOT_METHOD) for task in ROOT_TASKS}
    groups.update(
        _group(model, task, method)
        for model in ADDITIONAL_MODELS
        for task in ADDITIONAL_TASKS
        for method in ADDITIONAL_METHODS
    )
    return groups


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"expected an object at {path}:{line_number}")
            rows.append(item)
    return rows


def sorted_rows(path: Path, n: int) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != n:
        raise ValueError(f"{path}: expected {n} rows, found {len(rows)}")
    try:
        ordered = sorted(rows, key=lambda row: int(row["id"]))
        ids = [int(row["id"]) for row in ordered]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: rows must have integer ids") from exc
    if ids != list(range(n)):
        raise ValueError(f"{path}: ids are not exactly 0..{n - 1}")
    return ordered


def event_base(
    model: str, task: str, method: str, row: int, correct: bool
) -> dict[str, Any]:
    # Keep this deliberately small.  In particular, never add source IDs,
    # labels, text, image names, captions, or model answers here.
    return {
        "model": model,
        "task": task,
        "method": method,
        "row": row,
        "correct": bool(correct),
    }


def _chair_evaluator(source: Path, image_ids: set[int]):
    """Load the local CHAIR scorer only while building events."""

    scoring_dir = source / "scoring"
    nltk_data = scoring_dir / "nltk_data"
    if nltk_data.is_dir():
        # This is process-local and makes the documented local bundle work on
        # a clean machine without changing any source file.
        os.environ.setdefault("NLTK_DATA", str(nltk_data))
        try:
            import nltk  # type: ignore

            resource = str(nltk_data)
            if resource not in nltk.data.path:
                nltk.data.path.insert(0, resource)
        except ImportError as exc:
            raise RuntimeError(
                "building CHAIR events requires the local nltk package"
            ) from exc

    scoring_path = scoring_dir / "score_chair.py"
    if not scoring_path.is_file():
        raise FileNotFoundError(f"missing CHAIR scorer: {scoring_path}")
    # AIR-repro's scorer is a regular importable module, but importing it via
    # the source checkout avoids relying on the caller's current directory.
    sys.path.insert(0, str(source))
    try:
        from scoring.score_chair import ChairEvaluator  # type: ignore
    except Exception as exc:  # pragma: no cover - error text is user-facing
        raise RuntimeError(
            "could not import AIR-repro/scoring/score_chair.py; check NLTK_DATA"
        ) from exc
    evaluator = ChairEvaluator(source / "data" / "chair" / "subset", image_ids)
    # Caption tokenization is the expensive, repeated part when rebuilding the
    # 11 CHAIR groups over the same 500-image list.
    try:
        import functools

        evaluator.caption_to_words = functools.lru_cache(30000)(
            evaluator.caption_to_words
        )
    except Exception:
        pass
    return evaluator


def build_chair_events(
    source: Path,
    model: str,
    method: str,
    rows: list[dict[str, Any]],
    evaluator: Any,
) -> list[dict[str, Any]]:
    result = evaluator.evaluate(rows)
    sentences = result.get("sentences")
    if not isinstance(sentences, list) or len(sentences) != len(rows):
        raise ValueError(f"{model}/{method}/chair: scorer returned bad rows")
    events: list[dict[str, Any]] = []
    for row_number, sentence in enumerate(sentences):
        if not isinstance(sentence, dict):
            raise ValueError("CHAIR scorer returned a non-object sentence")
        metrics = sentence.get("metrics")
        generated = sentence.get("mscoco_generated_words")
        hallucinated = sentence.get("mscoco_hallucinated_words")
        if not isinstance(metrics, dict) or not isinstance(generated, list):
            raise ValueError("CHAIR scorer returned incomplete sentence details")
        if not isinstance(hallucinated, list):
            raise ValueError("CHAIR scorer returned incomplete hallucination details")
        chair_s = int(metrics.get("CHAIRs", 0))
        event = event_base(model, "chair", method, row_number, not bool(chair_s))
        # CHAIRi is the number of hallucinated object mentions divided by all
        # generated COCO object mentions.  Counts reveal no object words.
        event.update(
            {
                "hallucinated_mentions": len(hallucinated),
                "object_mentions": len(generated),
            }
        )
        events.append(event)
    return events


def pope_answer(caption: Any) -> str:
    """Match AIR-repro/evaluate.py's yes/no parsing without retaining text."""

    if not isinstance(caption, str):
        raise ValueError("POPE prediction is not text")
    first = caption.split(".")[0].replace(",", "")
    return "no" if set(first.split(" ")) & {"No", "no", "not"} else "yes"


def build_pope_events(
    model: str, method: str, task: str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows):
        label = row.get("label")
        split = row.get("split")
        if label not in ("yes", "no") or not isinstance(split, str):
            raise ValueError(f"{task}: invalid POPE scoring fields at row {row_number}")
        answer = pope_answer(row.get("caption"))
        actual_positive = label == "yes"
        predicted_positive = answer == "yes"
        if actual_positive and predicted_positive:
            outcome = "tp"
        elif not actual_positive and predicted_positive:
            outcome = "fp"
        elif not actual_positive and not predicted_positive:
            outcome = "tn"
        else:
            outcome = "fn"
        event = event_base(
            model, task, method, row_number, actual_positive == predicted_positive
        )
        event.update({"split": split, "outcome": outcome})
        events.append(event)
    return events


def build_mme_events(
    model: str, method: str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    # Pair ordinals are assigned per category in source-row order; they carry
    # no source question IDs and are enough to reproduce the MME formula.
    pair_numbers: dict[str, dict[str, int]] = collections.defaultdict(dict)
    next_pair: collections.Counter[str] = collections.Counter()
    events: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows):
        category = row.get("category")
        question_id = row.get("question_id")
        label = row.get("label")
        if not isinstance(category, str) or not isinstance(question_id, str):
            raise ValueError(f"mme: invalid grouping fields at row {row_number}")
        if label not in ("yes", "no"):
            raise ValueError(f"mme: invalid target class at row {row_number}")
        if question_id not in pair_numbers[category]:
            pair_numbers[category][question_id] = next_pair[category]
            next_pair[category] += 1
        answer = str(row.get("caption", "")).strip().lower()[:4]
        predicted = "yes" if "yes" in answer else "no" if "no" in answer else "other"
        event = event_base(model, "mme", method, row_number, predicted == label)
        event.update({"category": category, "pair": pair_numbers[category][question_id]})
        events.append(event)
    return events


def _mmbench_release_labels(source: Path) -> dict[int, tuple[str, str]]:
    """Return question index -> (official label, category) from the local audit."""

    metadata = source / "additional" / "mmbench_audit" / "release1164" / "metadata.tsv"
    if not metadata.is_file():
        raise FileNotFoundError(f"missing MMBench release metadata: {metadata}")
    labels: dict[int, tuple[str, str]] = {}
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            try:
                index = int(row["index"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"bad MMBench release metadata row: {row}") from exc
            label = row.get("answer_official")
            category = row.get("l2_category_official")
            if label not in ("A", "B", "C", "D") or not isinstance(category, str):
                raise ValueError(f"bad MMBench release label at index {index}")
            if index in labels:
                raise ValueError(f"duplicate MMBench release index {index}")
            labels[index] = (label, category)
    if len(labels) != 4329:
        raise ValueError(f"expected 4329 MMBench release rows, found {len(labels)}")
    return labels


def build_mmbench_events(
    model: str,
    method: str,
    rows: list[dict[str, Any]],
    release_labels: Mapping[int, tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    old_groups: dict[int, int] = {}
    next_old = 0
    release_groups: dict[int, int] = {}
    next_release = 0
    events: list[dict[str, Any]] = []
    for row_number, row in enumerate(rows):
        try:
            question_id = int(row["question_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"mmbench: invalid question index at row {row_number}") from exc
        label = row.get("label")
        if not isinstance(label, str):
            raise ValueError(f"mmbench: invalid target at row {row_number}")
        answer = str(row.get("caption", "")).strip().upper()
        old_group_key = question_id % 1_000_000
        if old_group_key not in old_groups:
            old_groups[old_group_key] = next_old
            next_old += 1
        event = event_base(model, "mmbench", method, row_number, answer == label)
        event.update(
            {
                "group": old_groups[old_group_key],
                "valid_choice": answer in ("A", "B", "C", "D"),
            }
        )
        if release_labels is not None and question_id in release_labels:
            release_label, release_category = release_labels[question_id]
            if old_group_key not in release_groups:
                release_groups[old_group_key] = next_release
                next_release += 1
            event.update(
                {
                    "release_group": release_groups[old_group_key],
                    "release_correct": answer == release_label,
                    "release_category": release_category,
                }
            )
        events.append(event)
    if next_old != 1176:
        raise ValueError(f"mmbench: expected 1176 legacy groups, found {next_old}")
    if release_labels is not None and next_release != 1164:
        raise ValueError(f"mmbench: expected 1164 release groups, found {next_release}")
    return events


def build_events(source: Path) -> list[dict[str, Any]]:
    source = source.resolve()
    evidence = source / "evidence"
    additional = source / "additional" / "evidence"
    required = [evidence, additional, source / "data"]
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError("AIR-repro source is missing: " + ", ".join(missing))

    events: list[dict[str, Any]] = []
    chair_files: list[tuple[str, str, Path]] = [(ROOT_MODEL, ROOT_METHOD, evidence / "chair.jsonl")]
    chair_files += [
        (model, method, additional / f"{model}_chair_{method}.jsonl")
        for model in ADDITIONAL_MODELS
        for method in ADDITIONAL_METHODS
    ]
    chair_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    all_image_ids: set[int] = set()
    for model, method, path in chair_files:
        rows = sorted_rows(path, 500)
        chair_rows[(model, method)] = rows
        try:
            all_image_ids.update(int(row["image_id"]) for row in rows)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid image_id") from exc
    evaluator = _chair_evaluator(source, all_image_ids)
    for model, method, _ in chair_files:
        events.extend(build_chair_events(source, model, method, chair_rows[(model, method)], evaluator))

    for task in POPE_TASKS:
        rows = sorted_rows(evidence / f"{task}.jsonl", 9000)
        events.extend(build_pope_events(ROOT_MODEL, ROOT_METHOD, task, rows))

    mme_rows = sorted_rows(evidence / "mme.jsonl", 2374)
    events.extend(build_mme_events(ROOT_MODEL, ROOT_METHOD, mme_rows))
    mmbench_rows = sorted_rows(evidence / "mmbench.jsonl", 4377)
    events.extend(build_mmbench_events(ROOT_MODEL, ROOT_METHOD, mmbench_rows))

    release_labels = _mmbench_release_labels(source)
    for model in ADDITIONAL_MODELS:
        for method in ADDITIONAL_METHODS:
            mme = sorted_rows(additional / f"{model}_mme_{method}.jsonl", 2374)
            events.extend(build_mme_events(model, method, mme))
            mmbench = sorted_rows(additional / f"{model}_mmbench_{method}.jsonl", 4377)
            events.extend(build_mmbench_events(model, method, mmbench, release_labels))
    return events


def write_events(path: Path, events: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema": SCHEMA, "events": list(events)}
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as text:
                json.dump(document, text, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                text.write("\n")


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing event file: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = handle.read()
    try:
        document = json.loads(payload)
    except json.JSONDecodeError:
        # Accept newline-delimited JSON as a convenience for future event
        # files, while writing one deterministic top-level JSON document.
        document = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if isinstance(document, dict):
        if document.get("schema") != SCHEMA:
            raise ValueError(f"unsupported event schema: {document.get('schema')!r}")
        events = document.get("events")
    else:
        events = document
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        raise ValueError("events file must contain a list of objects")
    return events


def _as_group(event: Mapping[str, Any]) -> tuple[str, str, str]:
    values = (event.get("model"), event.get("task"), event.get("method"))
    if not all(isinstance(value, str) for value in values):
        raise ValueError("event has an invalid model/task/method group")
    return values  # type: ignore[return-value]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("cannot average an empty collection")
    return statistics.mean(values)


def _validate_ordinals(events: Sequence[Mapping[str, Any]], n: int, key: str = "row") -> None:
    values = [event.get(key) for event in events]
    if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
        raise ValueError(f"events have invalid {key} ordinals")
    if sorted(values) != list(range(n)):
        raise ValueError(f"events have non-contiguous {key} ordinals")


def _score_pope(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    splits: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for event in events:
        split = event.get("split")
        outcome = event.get("outcome")
        if not isinstance(split, str) or outcome not in ("tp", "fp", "tn", "fn"):
            raise ValueError("POPE event has invalid split/outcome")
        expected_correct = outcome in ("tp", "tn")
        if event.get("correct") is not expected_correct:
            raise ValueError("POPE outcome does not agree with correct")
        splits[split].append(event)
    if set(splits) != {"random", "popular", "adversarial"}:
        raise ValueError(f"POPE has unexpected splits: {sorted(splits)}")
    result: dict[str, Any] = {}
    for split, items in splits.items():
        counts = collections.Counter(event["outcome"] for event in items)
        tp, fp, tn, fn = (counts[key] for key in ("tp", "fp", "tn", "fn"))
        n = len(items)
        result[split] = {
            "n": n,
            "accuracy": 100.0 * (tp + tn) / n,
            "f1": 200.0 * tp / (2 * tp + fp + fn),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
    result["n"] = sum(result[split]["n"] for split in splits)
    result["accuracy"] = _mean(result[split]["accuracy"] for split in splits)
    result["f1"] = _mean(result[split]["f1"] for split in splits)
    return result


def _score_mme(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    categories: dict[str, dict[int, list[bool]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for event in events:
        category = event.get("category")
        pair = event.get("pair")
        correct = event.get("correct")
        if not isinstance(category, str) or not isinstance(pair, int) or isinstance(pair, bool):
            raise ValueError("MME event has invalid category/pair")
        if not isinstance(correct, bool):
            raise ValueError("MME event has invalid correctness")
        categories[category][pair].append(correct)
    scores: dict[str, float] = {}
    for category, pairs in categories.items():
        if any(len(values) != 2 for values in pairs.values()):
            raise ValueError(f"MME category {category!r} does not have two rows per pair")
        scores[category] = 100.0 * _mean(
            sum(values) / 2.0 + int(all(values)) for values in pairs.values()
        )
    required = {
        "existence",
        "count",
        "position",
        "color",
        "commonsense_reasoning",
        "numerical_calculation",
        "text_translation",
        "code_reasoning",
    }
    if not required <= set(scores):
        raise ValueError("MME is missing one or more required categories")
    cognition_categories = "commonsense_reasoning numerical_calculation text_translation code_reasoning".split()
    hall_categories = "existence count position color".split()
    result: dict[str, Any] = dict(scores)
    result["hall"] = sum(scores[key] for key in hall_categories)
    result["cognition"] = sum(scores[key] for key in cognition_categories)
    result["perception"] = sum(scores.values()) - result["cognition"]
    result["categories"] = len(categories)
    result["pairs"] = sum(len(pairs) for pairs in categories.values())
    return result


def _score_mmbench(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[int, list[bool]] = collections.defaultdict(list)
    valid = 0
    for event in events:
        group = event.get("group")
        correct = event.get("correct")
        is_valid = event.get("valid_choice")
        if not isinstance(group, int) or isinstance(group, bool) or not isinstance(correct, bool):
            raise ValueError("MMBench event has invalid legacy fields")
        if not isinstance(is_valid, bool):
            raise ValueError("MMBench event has invalid valid_choice")
        groups[group].append(correct)
        valid += int(is_valid)
    if not groups:
        raise ValueError("MMBench has no groups")
    correct_groups = sum(all(values) for values in groups.values())
    result: dict[str, Any] = {
        "circular": 100.0 * correct_groups / len(groups),
        "correct_groups": correct_groups,
        "groups": len(groups),
        "row_acc": 100.0 * sum(sum(values) for values in groups.values()) / sum(map(len, groups.values())),
        "nonletter": len(events) - valid,
    }

    # Additional MMBench events also carry the release-1164 score.  Rows that
    # were excluded from that release simply have no release_group field.
    release_groups: dict[int, list[bool]] = collections.defaultdict(list)
    release_categories: dict[int, str] = {}
    release_valid = 0
    release_rows = 0
    for event in events:
        if "release_group" not in event:
            continue
        group = event.get("release_group")
        correct = event.get("release_correct")
        category = event.get("release_category")
        if not isinstance(group, int) or isinstance(group, bool) or not isinstance(correct, bool):
            raise ValueError("MMBench event has invalid release fields")
        if not isinstance(category, str):
            raise ValueError("MMBench event has invalid release category")
        release_groups[group].append(correct)
        release_categories[group] = category
        release_rows += 1
        release_valid += int(event["valid_choice"])
    if release_groups:
        if any(len(values) not in (2, 3, 4) for values in release_groups.values()):
            raise ValueError("MMBench release group has an invalid size")
        release_correct = sum(all(values) for values in release_groups.values())
        release_row_correct = sum(sum(values) for values in release_groups.values())
        release_subscores: dict[str, dict[str, Any]] = {}
        for category in sorted(set(release_categories.values())):
            values = [
                all(release_groups[group])
                for group, group_category in release_categories.items()
                if group_category == category
            ]
            release_subscores[category] = {
                "n": len(values),
                "correct": sum(values),
                "score": 100.0 * sum(values) / len(values),
            }
        result["release1164"] = {
            "rows": release_rows,
            "groups": len(release_groups),
            "correct_groups": release_correct,
            "circular": 100.0 * release_correct / len(release_groups),
            "row_correct": release_row_correct,
            "row_acc": 100.0 * release_row_correct / release_rows,
            "nonletter": release_rows - release_valid,
            "categories": release_subscores,
        }
    return result


def score_group(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not events:
        raise ValueError("empty event group")
    task = events[0].get("task")
    if any(event.get("task") != task for event in events):
        raise ValueError("mixed task in event group")
    if task == "chair":
        object_mentions = 0
        hallucinated_mentions = 0
        hallucinated_captions = 0
        for event in events:
            correct = event.get("correct")
            h = event.get("hallucinated_mentions")
            o = event.get("object_mentions")
            if not isinstance(correct, bool) or not isinstance(h, int) or not isinstance(o, int):
                raise ValueError("CHAIR event has invalid counts")
            if h < 0 or o < 0 or h > o:
                raise ValueError("CHAIR event has inconsistent counts")
            hallucinated_captions += int(not correct)
            hallucinated_mentions += h
            object_mentions += o
        return {
            "n": len(events),
            "CHAIRs": 100.0 * hallucinated_captions / len(events),
            "CHAIRi": 100.0 * hallucinated_mentions / object_mentions,
        }
    if task in POPE_TASKS:
        return _score_pope(events)
    if task == "mme":
        return dict(n=len(events), **_score_mme(events))
    if task == "mmbench":
        return dict(n=len(events), **_score_mmbench(events))
    raise ValueError(f"unsupported task: {task!r}")


def group_events(events: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], list[Mapping[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    for event in events:
        grouped[_as_group(event)].append(event)
    return grouped


def close(actual: Any, expected: Any, tolerance: float = 1e-7) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance)
    return actual == expected


def check_value(
    checks: list[str], name: str, actual: Any, expected: Any, tolerance: float = 1e-7
) -> None:
    if not close(actual, expected, tolerance):
        checks.append(f"{name}: got {actual!r}, expected {expected!r}")


def validate_event_shape(grouped: Mapping[tuple[str, str, str], Sequence[Mapping[str, Any]]]) -> None:
    expected = expected_groups()
    actual = set(grouped)
    unknown = actual - expected
    missing = expected - actual
    if unknown or missing:
        detail = []
        if missing:
            detail.append("missing=" + ",".join("/".join(x) for x in sorted(missing)))
        if unknown:
            detail.append("unknown=" + ",".join("/".join(x) for x in sorted(unknown)))
        raise ValueError("event group inventory mismatch (" + "; ".join(detail) + ")")
    for group, events in grouped.items():
        task = group[1]
        n = TASK_SIZE[task]
        _validate_ordinals(events, n)
        if task == "mme":
            _score_mme(events)  # validates pair sizes and required categories
        elif task == "mmbench":
            _score_mmbench(events)  # validates legacy and release group shapes


def compare_summaries(
    grouped: Mapping[tuple[str, str, str], Sequence[Mapping[str, Any]]], repo: Path
) -> tuple[int, list[str]]:
    failures: list[str] = []
    root_path = repo / "evidence" / "summary.json"
    additional_path = repo / "additional" / "evidence" / "summary.json"
    if not root_path.is_file():
        failures.append(f"missing summary: {root_path}")
    if not additional_path.is_file():
        failures.append(f"missing summary: {additional_path}")
    if failures:
        return 0, failures
    root = json.loads(root_path.read_text(encoding="utf-8"))
    additional = json.loads(additional_path.read_text(encoding="utf-8"))
    groups_ok = 0
    for model, task, method in sorted(grouped):
        summary = root.get(task) if model == ROOT_MODEL else additional.get(f"{model}_{task}_{method}")
        prefix = f"{model}/{task}/{method}"
        if not isinstance(summary, dict):
            failures.append(f"{prefix}: no matching summary entry")
            continue
        actual = score_group(grouped[(model, task, method)])
        local_failures: list[str] = []
        check_value(local_failures, "n", actual.get("n"), summary.get("n"))
        if task == "chair":
            check_value(local_failures, "CHAIRs", actual["CHAIRs"], summary.get("CHAIRs"), 1e-6)
            check_value(local_failures, "CHAIRi", actual["CHAIRi"], summary.get("CHAIRi"), 1e-6)
        elif task in POPE_TASKS:
            for split in ("random", "popular", "adversarial"):
                for key in ("n", "accuracy", "f1", "tp", "fp", "tn", "fn"):
                    check_value(
                        local_failures,
                        f"{split}.{key}",
                        actual[split].get(key),
                        summary.get(split, {}).get(key),
                        1e-6,
                    )
            for key in ("accuracy", "f1"):
                check_value(local_failures, key, actual.get(key), summary.get(key), 1e-6)
        elif task == "mme":
            for key in ("hall", "cognition", "perception"):
                check_value(local_failures, key, actual.get(key), summary.get(key), 1e-6)
            for category in (
                "existence",
                "count",
                "position",
                "color",
                "commonsense_reasoning",
                "numerical_calculation",
                "text_translation",
                "code_reasoning",
            ):
                check_value(local_failures, category, actual.get(category), summary.get(category), 1e-6)
        elif task == "mmbench":
            for key in ("circular", "correct_groups", "groups", "row_acc", "nonletter"):
                check_value(local_failures, key, actual.get(key), summary.get(key), 1e-6)
            expected_release = summary.get("release1164")
            release = actual.get("release1164")
            if isinstance(expected_release, dict):
                if not isinstance(release, dict):
                    local_failures.append("release1164: missing")
                else:
                    for key in (
                        "rows",
                        "groups",
                        "correct_groups",
                        "circular",
                        "row_correct",
                        "row_acc",
                        "nonletter",
                    ):
                        check_value(
                            local_failures,
                            f"release1164.{key}",
                            release.get(key),
                            expected_release.get(key),
                            1e-6,
                        )
                    expected_categories = expected_release.get("categories", {})
                    if isinstance(expected_categories, dict) and isinstance(release.get("categories"), dict):
                        for category, expected_category in expected_categories.items():
                            got_category = release["categories"].get(category)
                            if not isinstance(got_category, dict):
                                local_failures.append(f"release1164.categories.{category}: missing")
                                continue
                            for key in ("n", "correct", "score"):
                                check_value(
                                    local_failures,
                                    f"release1164.categories.{category}.{key}",
                                    got_category.get(key),
                                    expected_category.get(key),
                                    1e-6,
                                )
                measured = summary.get("measured")
                if isinstance(measured, list) and measured:
                    check_value(local_failures, "measured[0]", release.get("circular") if isinstance(release, dict) else None, measured[0], 1e-6)
                check_value(local_failures, "circular_v10", release.get("circular") if isinstance(release, dict) else None, summary.get("circular_v10"), 1e-6)
            else:
                measured = summary.get("measured")
                if isinstance(measured, list) and measured:
                    check_value(local_failures, "measured[0]", actual.get("circular"), measured[0], 1e-6)
        if local_failures:
            failures.extend(prefix + ": " + failure for failure in local_failures)
        else:
            groups_ok += 1
    return groups_ok, failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-from",
        type=Path,
        metavar="AIR-REPRO",
        help="rebuild results/events.json.gz from a complete local AIR-repro checkout",
    )
    parser.add_argument(
        "--events",
        type=Path,
        help="event file (default: <this repo>/results/events.json.gz)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        help="public repository root (default: parent of this script's directory)",
    )
    args = parser.parse_args(argv)
    repo = (args.repo or Path(__file__).resolve().parents[1]).resolve()
    event_path = (args.events or repo / "results" / "events.json.gz").resolve()
    try:
        if args.build_from is not None:
            events = build_events(args.build_from)
            write_events(event_path, events)
            print(f"built {len(events)} events -> {event_path}")
        events = read_events(event_path)
        grouped = group_events(events)
        validate_event_shape(grouped)
        groups_ok, failures = compare_summaries(grouped, repo)
        total_expected = len(expected_groups())
        print(f"events: {len(events)}; groups: {len(grouped)}/{total_expected}")
        print(f"summary checks: {groups_ok}/{total_expected} passed")
        if failures:
            for failure in failures[:20]:
                print(f"FAIL {failure}", file=sys.stderr)
            if len(failures) > 20:
                print(f"FAIL ... and {len(failures) - 20} more", file=sys.stderr)
            return 1
        print("PASS: event counts, groupings, and summary metrics match")
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, ZeroDivisionError) as exc:
        print(f"replay.py: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
