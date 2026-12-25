#!/usr/bin/env python3
"""Prepare and score the HallusionBench and V*Bench extensions.

The preparation command writes only portable relative image paths.  The score
command expects JSONL rows whose ``caption`` field is the model's *raw* answer
for that row.  HallusionBench's released official evaluator asks an external
GPT judge to decide whether a free-form answer agrees with the reference.  By
default this module uses a deterministic yes/no parser and reports that it is
an approximation; if prediction rows contain ``judge_correctness`` (0, 1, or
2), the same official judge semantics are used without making a network call.
V*Bench is an exact multiple-choice scorer: it extracts the chosen option
letter and compares it with the first-option ground truth used by the official
code.

Examples::

    python objective.py prepare \
      --hallusion-json tmp/_src_hallusion/HallusionBench.json \
      --hallusion-parquet tmp/_hf_hallusion/data \
      --vstar-dir tmp/_hf_vstar \
      --out tmp/extended_data/objective

    python objective.py score --benchmark hallusion \
      --data tmp/extended_data/objective/hallusion.jsonl \
      --predictions runs/hallusion.jsonl
    python objective.py score --benchmark vstar \
      --data tmp/extended_data/objective/vstar.jsonl \
      --predictions runs/vstar.jsonl
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping


HALLUSION_SOURCE_URL = "https://github.com/tianyi-lab/HallusionBench"
HALLUSION_IMAGE_URL = (
    "https://drive.google.com/file/d/1eeO1i0G9BSZTE1yd5XeFwmrbe1hwyf_0/view"
)
VSTAR_SOURCE_URL = "https://github.com/penghao-wu/vstar"
VSTAR_DATA_URL = "https://huggingface.co/datasets/craigwu/vstar_bench"
VSTAR_CATEGORIES = ("direct_attributes", "relative_position")

# A 1x1 opaque PNG used only for text-only Hallusion rows.  Their
# ``image_present`` field remains false and the scorer never consumes it.
_PLACEHOLDER_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(dict(row), ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")
    tmp.replace(path)


def posix_rel(value: Any) -> str:
    """Normalize a source-relative path and reject traversal."""

    text = str(value).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    path = PurePosixPath(text)
    if not text or text.startswith("/") or ".." in path.parts:
        raise ValueError(f"unsafe relative path: {value!r}")
    return path.as_posix()


def _copy_unique(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"missing source image: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)


def prepare_hallusion(
    source_json: Path,
    image_parquet: Path,
    out_root: Path,
    placeholder_for_text_only: bool = True,
) -> dict[str, Any]:
    """Materialize the official 1,129-row HallusionBench JSONL and images.

    ``image_parquet`` can be the converted Hugging Face directory or a single
    parquet file.  The benchmark JSON from the official repository supplies
    the row order and all annotations; the parquet mirror supplies image bytes
    when the original Google Drive archive is unavailable.
    """

    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - only preparation needs it
        raise RuntimeError(
            "prepare HallusionBench requires pandas and pyarrow"
        ) from exc

    source_rows = read_json(source_json)
    if not isinstance(source_rows, list):
        raise ValueError("HallusionBench JSON must contain a list")
    if len(source_rows) != 1129:
        raise ValueError(
            f"expected official HallusionBench 1,129 rows, got {len(source_rows)}"
        )

    parquet_paths = (
        [image_parquet]
        if image_parquet.is_file()
        else sorted(image_parquet.glob("*.parquet"))
    )
    parquet_paths = [p for p in parquet_paths if p.name.startswith("image-")]
    if not parquet_paths:
        raise FileNotFoundError(f"no image-*.parquet found under {image_parquet}")

    image_bytes: dict[str, bytes] = {}
    for parquet_path in parquet_paths:
        frame = pd.read_parquet(parquet_path, columns=["filename", "image"])
        for filename, image in zip(frame["filename"], frame["image"]):
            if not isinstance(filename, str) or not filename:
                continue
            raw = image.get("bytes") if isinstance(image, dict) else None
            if raw:
                image_bytes[filename] = bytes(raw)

    image_dir = out_root / "hallusion" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for filename, raw in image_bytes.items():
        rel = posix_rel(filename)
        destination = image_dir / Path(rel)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)

    placeholder_rel = "hallusion/images/_no_image.png"
    if placeholder_for_text_only:
        (out_root / placeholder_rel).parent.mkdir(parents=True, exist_ok=True)
        (out_root / placeholder_rel).write_bytes(_PLACEHOLDER_PNG)

    output_rows: list[dict[str, Any]] = []
    missing_images: list[str] = []
    text_only = 0
    for idx, row in enumerate(source_rows):
        if not isinstance(row, dict):
            raise ValueError(f"Hallusion row {idx} is not an object")
        source_filename = row.get("filename")
        image_present = isinstance(source_filename, str) and bool(source_filename)
        if image_present:
            source_filename = posix_rel(source_filename)
            if source_filename not in {posix_rel(key) for key in image_bytes}:
                missing_images.append(source_filename)
            image_rel = f"hallusion/images/{source_filename}"
        else:
            text_only += 1
            image_rel = placeholder_rel if placeholder_for_text_only else None

        gt_answer = str(row.get("gt_answer", ""))
        if gt_answer not in {"0", "1"}:
            raise ValueError(
                f"Hallusion row {idx} has non-binary gt_answer: {gt_answer!r}"
            )
        question = str(row.get("question", "")).strip()
        if not question:
            raise ValueError(f"Hallusion row {idx} has an empty question")
        output_rows.append(
            {
                "id": idx,
                "image": image_rel,
                "text": question + "\nAnswer with exactly one word: yes or no.",
                "label": gt_answer,
                "label_text": "yes" if gt_answer == "1" else "no",
                "dataset": "hallusion",
                "category": row.get("category"),
                "subcategory": row.get("subcategory"),
                "set_id": str(row.get("set_id")),
                "figure_id": str(row.get("figure_id")),
                "question_id": str(row.get("question_id")),
                "visual_input": str(row.get("visual_input")),
                "sample_note": row.get("sample_note"),
                "gt_answer": gt_answer,
                "gt_answer_details": row.get("gt_answer_details"),
                "source_filename": row.get("filename"),
                "image_present": image_present,
                "source": HALLUSION_SOURCE_URL,
            }
        )

    if missing_images:
        sample = ", ".join(missing_images[:5])
        raise ValueError(
            f"{len(missing_images)} Hallusion images missing from parquet; examples: {sample}"
        )
    destination = out_root / "hallusion.jsonl"
    write_jsonl(destination, output_rows)
    manifest = {
        "dataset": "hallusion",
        "rows": len(output_rows),
        "unique_images": len(image_bytes),
        "image_rows": len(output_rows) - text_only,
        "text_only_rows": text_only,
        "source": HALLUSION_SOURCE_URL,
        "image_source": HALLUSION_IMAGE_URL,
        "image_mirror": "MM-Hallu/hallusionbench parquet; annotations remain official HallusionBench.json",
        "placeholder_for_text_only": placeholder_for_text_only,
    }
    return manifest


def _annotation_for(source_root: Path, image_rel: str) -> dict[str, Any]:
    image_path = source_root / Path(posix_rel(image_rel))
    annotation_path = image_path.with_suffix(".json")
    if not annotation_path.is_file():
        raise FileNotFoundError(f"missing V*Bench annotation: {annotation_path}")
    value = read_json(annotation_path)
    if not isinstance(value, dict):
        raise ValueError(f"V*Bench annotation is not an object: {annotation_path}")
    return value


def prepare_vstar(source_root: Path, out_root: Path) -> dict[str, Any]:
    """Materialize the paper's 191 official V*Bench samples."""

    question_path = source_root / "test_questions.jsonl"
    rows = read_jsonl(question_path)
    if len(rows) != 191:
        raise ValueError(f"expected official V*Bench 191 rows, got {len(rows)}")
    destination_images = out_root / "vstar" / "images"
    output_rows: list[dict[str, Any]] = []
    copied: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)
    for idx, row in enumerate(rows):
        category = str(row.get("category", ""))
        if category not in VSTAR_CATEGORIES:
            raise ValueError(
                f"unexpected official V*Bench category at row {idx}: {category!r}"
            )
        source_image = posix_rel(row.get("image", ""))
        source_path = source_root / Path(source_image)
        destination_rel = f"vstar/images/{source_image}"
        if source_image not in copied:
            _copy_unique(source_path, out_root / destination_rel)
            copied.add(source_image)
        annotation = _annotation_for(source_root, source_image)
        options = annotation.get("options")
        if not isinstance(options, list) or not options:
            raise ValueError(f"V*Bench row {idx} has no options")
        label = str(row.get("label", "")).strip().upper()
        if label not in {chr(65 + i) for i in range(len(options))}:
            raise ValueError(f"V*Bench row {idx} has invalid label {label!r}")
        text = str(row.get("text", "")).strip()
        if not text:
            question = str(annotation.get("question", "")).strip()
            text = (
                question
                + "\n"
                + "\n".join(
                    f"({chr(65 + i)}) {option}" for i, option in enumerate(options)
                )
                + "\nAnswer with the option's letter from the given choices directly."
            )
        output_rows.append(
            {
                "id": idx,
                "image": destination_rel,
                "text": text,
                "label": label,
                "dataset": "vstar",
                "category": category,
                "question_id": str(row.get("question_id", idx)),
                "target_object": annotation.get("target_object", []),
                "bbox": annotation.get("bbox", []),
                "options": options,
                "source_image": source_image,
                "source": VSTAR_SOURCE_URL,
                "annotation_source": VSTAR_DATA_URL,
            }
        )
        category_counts[category] += 1

    destination = out_root / "vstar.jsonl"
    write_jsonl(destination, output_rows)
    return {
        "dataset": "vstar",
        "rows": len(output_rows),
        "unique_images": len(copied),
        "category_counts": dict(category_counts),
        "source": VSTAR_SOURCE_URL,
        "data_source": VSTAR_DATA_URL,
        "excluded_non_paper_folders": ["GPT4V-hard", "OCR"],
    }


def _prediction_caption(row: Mapping[str, Any]) -> str:
    for key in ("caption", "model_prediction", "prediction", "text"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def _prediction_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows = read_jsonl(path)
    result: dict[int, dict[str, Any]] = {}
    for position, row in enumerate(rows):
        raw_id = row.get("id", position)
        try:
            key = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"prediction row {position} has a non-integer id: {raw_id!r}"
            ) from exc
        if key in result:
            raise ValueError(f"duplicate prediction id: {key}")
        result[key] = row
    return result


def _require_complete_predictions(
    data: list[dict[str, Any]], predictions: Mapping[int, Any]
) -> None:
    """Fail closed: a score is invalid unless every data id appears once."""

    expected = {int(row["id"]) for row in data}
    actual = set(predictions)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing ids (first 10): {missing[:10]}")
        if extra:
            details.append(f"unexpected ids (first 10): {extra[:10]}")
        raise ValueError(
            "prediction JSONL must contain exactly one row for every data id; "
            + "; ".join(details)
        )


def _parse_yes_no(caption: str) -> int:
    """Return 1 for yes, 0 for no, 2 for unclear/ambiguous."""

    matches = list(
        re.finditer(
            r"\b(cannot\s+tell|can't\s+tell|uncertain|unknown|yes|no)\b",
            caption.lower(),
        )
    )
    if not matches:
        return 2
    first = matches[0].group(1)
    if first in {"cannot tell", "can't tell", "uncertain", "unknown"}:
        return 2
    return 1 if first == "yes" else 0


def _parse_choice(caption: str, options: list[Any] | None = None) -> str | None:
    text = caption.strip()
    if options:
        lower = text.lower()
        for index, option in enumerate(options):
            if isinstance(option, str) and option.lower() in lower:
                return chr(65 + index)
    patterns = (
        r"\b(?:answer|choice|option)\s*(?:is|:)?\s*\(?([A-D])\)?\b",
        r"^\s*\(?([A-D])\)?(?:\s|[.):]|$)",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    )
    upper = text.upper()
    for pattern in patterns:
        match = re.search(pattern, upper)
        if match:
            return match.group(1)
    return None


def _pct(correct: int, total: int) -> float | None:
    return None if total == 0 else 100.0 * correct / total


def score_hallusion(data_path: Path, predictions_path: Path) -> dict[str, Any]:
    data = read_jsonl(data_path)
    predictions = _prediction_rows(predictions_path)
    _require_complete_predictions(data, predictions)
    evaluated: list[dict[str, Any]] = []
    judge_rows = 0
    for position, row in enumerate(data):
        row_id = int(row["id"])
        prediction = predictions.get(row_id, {})
        external = prediction.get("judge_correctness", prediction.get("correctness"))
        try:
            judge_value = int(external) if external is not None else None
        except (TypeError, ValueError):
            judge_value = None
        if judge_value in {0, 1, 2}:
            # Official ``assign_correctness`` maps the judge's 0/1/2
            # (incorrect/correct/unclear) to a binary score; only a VS
            # no-figure row treats ``unclear`` as correct.
            correctness = int(
                judge_value == 1
                or (
                    judge_value == 2
                    and row.get("category") == "VS"
                    and str(row.get("figure_id")) == "0"
                )
            )
            judge_rows += 1
            parsed = None
        else:
            parsed = _parse_yes_no(_prediction_caption(prediction))
            correctness = 1 if parsed == int(row["label"]) else 0
            if (
                parsed == 2
                and row.get("category") == "VS"
                and str(row.get("figure_id")) == "0"
            ):
                correctness = 1
        evaluated.append({**row, "parsed": parsed, "correct": correctness})

    mode = (
        "external_judge_correctness"
        if judge_rows == len(data)
        else "deterministic_binary_approximation"
    )
    question_correct = sum(int(r["correct"]) for r in evaluated)
    pair_groups: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    figure_groups: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    easy_groups: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    hard_groups: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for row in evaluated:
        pair_key = (
            str(row.get("category")),
            str(row.get("subcategory")),
            str(row.get("set_id")),
            str(row.get("question_id")),
        )
        figure_key = (
            str(row.get("category")),
            str(row.get("subcategory")),
            str(row.get("set_id")),
            str(row.get("figure_id")),
        )
        pair_groups[pair_key].append(int(row["correct"]))
        if not (row.get("category") == "VS" and str(row.get("figure_id")) == "0"):
            figure_groups[figure_key].append(int(row["correct"]))
        (hard_groups if str(row.get("visual_input")) == "2" else easy_groups)[
            pair_key
        ].append(int(row["correct"]))

    def all_correct(groups: Mapping[Any, list[int]]) -> tuple[int, int]:
        values = [int(all(items)) for items in groups.values()]
        return sum(values), len(values)

    pair_correct, pair_total = all_correct(pair_groups)
    figure_correct, figure_total = all_correct(figure_groups)
    easy_correct, easy_total = all_correct(easy_groups)
    hard_correct, hard_total = all_correct(hard_groups)
    result = {
        "benchmark": "hallusion",
        "mode": mode,
        "external_judge_used": judge_rows == len(data),
        "external_judge_required_for_official_free_form": True,
        "approximation_note": (
            "Official HallusionBench correctness uses an external GPT judge over the reference explanation. "
            "Without judge_correctness per row, this run deterministically parses the raw caption as yes/no; "
            "the reported metrics are therefore an approximation to the official free-form evaluation."
        ),
        "rows": len(data),
        "question_correct": question_correct,
        "aACC": _pct(question_correct, len(data)),
        "qACC": _pct(pair_correct, pair_total),
        "fACC": _pct(figure_correct, figure_total),
        "easyA": _pct(easy_correct, easy_total),
        "hardA": _pct(hard_correct, hard_total),
        "counts": {
            "question_total": len(data),
            "question_pair_correct": pair_correct,
            "question_pair_total": pair_total,
            "figure_correct": figure_correct,
            "figure_total": figure_total,
            "easy_pair_correct": easy_correct,
            "easy_pair_total": easy_total,
            "hard_pair_correct": hard_correct,
            "hard_pair_total": hard_total,
            "judge_rows": judge_rows,
        },
    }
    return result


def score_vstar(data_path: Path, predictions_path: Path) -> dict[str, Any]:
    data = read_jsonl(data_path)
    predictions = _prediction_rows(predictions_path)
    _require_complete_predictions(data, predictions)
    per_category: dict[str, list[int]] = defaultdict(list)
    invalid = 0
    for row in data:
        prediction = predictions.get(int(row["id"]), {})
        # Match exact textual choices against the displayed (shuffled) order.
        shown = re.findall(r"^\(([A-D])\)\s+(.+)$", row["text"], re.M)
        caption = _prediction_caption(prediction).strip()
        matches = [k for k, v in shown if v.strip().casefold() == caption.casefold()]
        parsed = matches[0] if len(matches) == 1 else _parse_choice(caption)
        correct = int(parsed == str(row.get("label", "")).upper())
        if parsed is None:
            invalid += 1
        per_category[str(row.get("category"))].append(correct)
    all_values = [value for values in per_category.values() for value in values]
    result = {
        "benchmark": "vstar",
        "mode": "displayed_letter_or_exact_option",
        "external_judge_used": False,
        "external_judge_required": False,
        "rows": len(all_values),
        "Attribute": _pct(
            sum(per_category.get("direct_attributes", [])),
            len(per_category.get("direct_attributes", [])),
        ),
        "Spatial": _pct(
            sum(per_category.get("relative_position", [])),
            len(per_category.get("relative_position", [])),
        ),
        "Overall": _pct(sum(all_values), len(all_values)),
        "invalid_or_unparsed": invalid,
        "counts": {
            category: {"correct": sum(values), "total": len(values)}
            for category, values in per_category.items()
        },
        "protocol_note": "Use the choice letter or exact option text in the displayed order.",
    }
    return result


def _prepare_command(args: argparse.Namespace) -> None:
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, Any] = {}
    if args.hallusion_json and args.hallusion_parquet:
        manifests["hallusion"] = prepare_hallusion(
            Path(args.hallusion_json),
            Path(args.hallusion_parquet),
            out_root,
            placeholder_for_text_only=not args.no_text_placeholder,
        )
    if args.vstar_dir:
        manifests["vstar"] = prepare_vstar(Path(args.vstar_dir), out_root)
    if not manifests:
        raise ValueError(
            "prepare needs --hallusion-json/--hallusion-parquet and/or --vstar-dir"
        )
    (out_root / "objective_manifest.json").write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifests, ensure_ascii=False, indent=2))


def _score_command(args: argparse.Namespace) -> None:
    data_path = Path(args.data)
    predictions_path = Path(args.predictions)
    result = (
        score_hallusion(data_path, predictions_path)
        if args.benchmark == "hallusion"
        else score_vstar(data_path, predictions_path)
    )
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser(
        "prepare", help="materialize JSONL and portable image trees"
    )
    prepare.add_argument("--hallusion-json", help="official HallusionBench.json")
    prepare.add_argument(
        "--hallusion-parquet", help="image parquet or directory from a public mirror"
    )
    prepare.add_argument("--vstar-dir", help="root of craigwu/vstar_bench")
    prepare.add_argument("--out", required=True, help="output data root")
    prepare.add_argument("--no-text-placeholder", action="store_true")
    prepare.set_defaults(func=_prepare_command)
    score = sub.add_parser(
        "score", help="score prediction JSONL rows with caption fields"
    )
    score.add_argument("--benchmark", choices=("hallusion", "vstar"), required=True)
    score.add_argument("--data", required=True, help="prepared benchmark JSONL")
    score.add_argument(
        "--predictions", required=True, help="JSONL with id and raw caption"
    )
    score.add_argument("--output", help="optional JSON summary path")
    score.set_defaults(func=_score_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:
        print(f"objective.py: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
