#!/usr/bin/env python3
"""Prepare public MMHal, MM-Vet, and LLaVA-Bench-in-the-Wild inputs.

The generated JSONL files use one stable schema::

    {"id": 0, "image": "mmvet/images/v1_0.png", "text": "...", ...}

``image`` is always relative to the output data root.  No model inference or
remote judge call is made here.  ``export-wild-judge`` additionally writes the
per-model answer files accepted by LLaVA's ``eval_gpt_review_bench.py``.  That
official reviewer uses an OpenAI-compatible GPT-4 endpoint; the exporter only
prepares its input and never needs credentials.

Examples (from the repository root)::

    python extended/open_data.py prepare-mmhal \
      --source data/raw/mmhal-bench_with_image.jsonl \
      --out tmp/extended_data/open
    python extended/open_data.py prepare-mmvet \
      --source data/raw/mm-vet/llava-mm-vet.jsonl \
      --image-dir data/raw/mm-vet/images \
      --out tmp/extended_data/open
    python extended/open_data.py prepare-wild \
      --questions raw/wild.jsonl --zip raw/wild.zip \
      --out tmp/extended_data/open
    python extended/open_data.py export-wild-judge \
      --questions tmp/extended_data/open/wild.jsonl \
      --answer air=runs/extended/wild/wild_air.jsonl \
      --out tmp/extended_data/open

For the last command, an answer file may either be a standard LLaVA answer
JSONL (``text`` plus ``question_id``), an AIR inference JSONL (``caption``),
or the combined ``wild_pairs.jsonl`` format (``air``/``vanilla`` fields).
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping


DATASET_WILD = "llava-bench-in-the-wild"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".part")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    temp_path.replace(path)


def safe_name(value: Any, fallback: str) -> str:
    name = _SAFE_NAME.sub("_", str(value)).strip("._")
    return name or fallback


def sniff_extension(data: bytes, hint: str | None = None) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    if hint:
        ext = Path(hint.split("?", 1)[0]).suffix.lower()
        if ext in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}:
            return ".jpg" if ext == ".jpeg" else ext
        mime = mimetypes.guess_type(hint)[0]
        if mime and mime.startswith("image/"):
            guessed = mimetypes.guess_extension(mime)
            if guessed:
                return guessed
    raise ValueError("unable to determine image format")


def decode_inline_image(value: Any, hint: str | None = None) -> bytes:
    if not isinstance(value, str) or not value:
        raise ValueError("MMHal row has no inline image data")
    encoded = value
    if value.startswith("data:"):
        try:
            header, encoded = value.split(",", 1)
        except ValueError as exc:
            raise ValueError("invalid image data URI") from exc
        if ";base64" not in header.lower():
            raise ValueError("image data URI is not base64 encoded")
    encoded = re.sub(r"\s+", "", encoded)
    encoded += "=" * ((-len(encoded)) % 4)
    try:
        data = base64.b64decode(encoded, validate=False)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 image") from exc
    if not data:
        raise ValueError("decoded image is empty")
    # A corrupt source should fail during preparation, not during inference.
    sniff_extension(data, hint)
    return data


def copy_image(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"image does not exist: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def prepare_mmhal(source: Path, out_root: Path) -> Path:
    rows = read_jsonl(source)
    output_rows: list[dict[str, Any]] = []
    image_dir = out_root / "mmhal" / "images"
    seen: set[str] = set()
    for idx, row in enumerate(rows):
        image_id = safe_name(row.get("image_id"), f"item_{idx:03d}")
        raw = decode_inline_image(row.get("image"), row.get("image_src"))
        extension = sniff_extension(raw, row.get("image_src"))
        filename = image_id + extension
        if filename in seen:
            raise ValueError(f"duplicate MMHal image filename: {filename}")
        seen.add(filename)
        (image_dir / filename).parent.mkdir(parents=True, exist_ok=True)
        (image_dir / filename).write_bytes(raw)

        record: dict[str, Any] = {
            "id": idx,
            "image": f"mmhal/images/{filename}",
            "text": row.get("question", row.get("text", "")),
            "dataset": "mmhal",
        }
        for key in (
            "question_type",
            "question_topic",
            "image_id",
            "image_src",
            "image_content",
            "gt_answer",
        ):
            if key in row:
                record[key] = row[key]
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(f"MMHal row {idx} has an empty question")
        output_rows.append(record)

    if len(output_rows) != 96:
        raise ValueError(
            f"MMHal official split should contain 96 rows, got {len(output_rows)}"
        )
    destination = out_root / "mmhal.jsonl"
    write_jsonl(destination, output_rows)
    return destination


def prepare_mmvet(source: Path, image_dir: Path, out_root: Path) -> Path:
    rows = read_jsonl(source)
    output_rows: list[dict[str, Any]] = []
    destination_images = out_root / "mmvet" / "images"
    copied: set[str] = set()
    for idx, row in enumerate(rows):
        source_image = row.get("image")
        if not isinstance(source_image, str) or not source_image:
            raise ValueError(f"MM-Vet row {idx} has no image filename")
        basename = Path(source_image).name
        if not basename or basename in {".", ".."}:
            raise ValueError(
                f"MM-Vet row {idx} has unsafe image filename: {source_image!r}"
            )
        if basename not in copied:
            copy_image(image_dir / basename, destination_images / basename)
            copied.add(basename)
        record: dict[str, Any] = {
            "id": idx,
            "image": f"mmvet/images/{basename}",
            "text": row.get("text", ""),
            "dataset": "mmvet",
        }
        for key in ("question_id", "category"):
            if key in row:
                record[key] = row[key]
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(f"MM-Vet row {idx} has an empty question")
        output_rows.append(record)

    if not output_rows:
        raise ValueError("MM-Vet source has no rows")
    destination = out_root / "mmvet.jsonl"
    write_jsonl(destination, output_rows)
    return destination


def _zip_image_bytes(archive: zipfile.ZipFile, filename: str) -> bytes:
    candidates = [filename, f"wild/{filename}"]
    names = set(archive.namelist())
    for candidate in candidates:
        if candidate in names:
            with archive.open(candidate) as handle:
                data = handle.read()
            if not data:
                raise ValueError(f"empty image in archive: {candidate}")
            return data
    raise FileNotFoundError(f"image {filename!r} is absent from archive")


def prepare_wild(
    questions: Path,
    out_root: Path,
    image_dir: Path | None = None,
    archive_path: Path | None = None,
) -> Path:
    rows = read_jsonl(questions)
    if image_dir is None and archive_path is None:
        raise ValueError("prepare-wild needs --image-dir or --zip")
    archive = zipfile.ZipFile(archive_path) if archive_path else None
    output_rows: list[dict[str, Any]] = []
    destination_images = out_root / "wild" / "images"
    try:
        for idx, row in enumerate(rows):
            source_image = row.get("image")
            if not isinstance(source_image, str) or not source_image:
                raise ValueError(f"Wild row {idx} has no image filename")
            basename = Path(source_image).name
            if archive is not None:
                raw = _zip_image_bytes(archive, basename)
                destination_images.mkdir(parents=True, exist_ok=True)
                (destination_images / basename).write_bytes(raw)
            else:
                copy_image(image_dir / basename, destination_images / basename)  # type: ignore[union-attr]
            record: dict[str, Any] = {
                "id": idx,
                "image": f"wild/images/{basename}",
                "text": row.get("text", ""),
                "dataset": DATASET_WILD,
            }
            for key in ("question_id", "category"):
                if key in row:
                    record[key] = row[key]
            if not isinstance(record["text"], str) or not record["text"].strip():
                raise ValueError(f"Wild row {idx} has an empty question")
            output_rows.append(record)
    finally:
        if archive is not None:
            archive.close()

    if len(output_rows) != 60:
        raise ValueError(
            f"LLaVA-Bench in the Wild split should contain 60 rows, got {len(output_rows)}"
        )
    destination = out_root / "wild.jsonl"
    write_jsonl(destination, output_rows)
    return destination


def _canonical_wild_image(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Wild question has no image path")
    path = Path(value)
    if path.parts[:2] == ("wild", "images"):
        return path.as_posix()
    return f"wild/images/{path.name}"


def _answer_text(row: Mapping[str, Any], model_name: str | None = None) -> str:
    if model_name and model_name in row:
        value = row[model_name]
    else:
        # AIR inference JSONL uses ``text`` for the prompt and ``caption`` for
        # the answer, so caption must precede text here.
        value = next(
            (
                row[key]
                for key in ("caption", "answer", "model_answer", "text")
                if key in row
            ),
            None,
        )
    if not isinstance(value, str):
        raise ValueError(
            f"answer row {row.get('question_id', row.get('id'))!r} has no text/caption"
        )
    return value.strip()


def _answer_rows(path: Path, model_name: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        qid = row.get("question_id", row.get("id"))
        if qid is None:
            raise ValueError(f"{path}: answer row has no question_id or id")
        key = str(qid)
        if key in result:
            raise ValueError(f"{path}: duplicate answer for question_id {qid}")
        result[key] = {
            "text": _answer_text(row, model_name if model_name in row else None),
            "answer_id": row.get("answer_id", f"{model_name}-{key}"),
            "model_id": row.get("model_id", model_name),
        }
    return result


def export_wild_judge(questions: Path, answer_specs: list[str], out_root: Path) -> Path:
    if len(answer_specs) < 1:
        raise ValueError("export-wild-judge needs at least one --answer NAME=JSONL")
    question_rows = read_jsonl(questions)
    answer_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in answer_specs:
        if "=" not in spec:
            raise ValueError(f"invalid --answer {spec!r}; expected NAME=JSONL")
        name, raw_path = spec.split("=", 1)
        name = safe_name(name, "model")
        if name in answer_maps:
            raise ValueError(f"duplicate model name: {name}")
        answer_maps[name] = _answer_rows(Path(raw_path), name)

    qids: set[str] = set()
    combined: list[dict[str, Any]] = []
    answer_dir = out_root / "wild_answers"
    for idx, question in enumerate(question_rows):
        qid = question.get("question_id", question.get("id"))
        if qid is None:
            raise ValueError(f"Wild question row {idx} has no question_id or id")
        key = str(qid)
        if key in qids:
            raise ValueError(f"duplicate Wild question_id {qid}")
        qids.add(key)
        answers: dict[str, str] = {}
        for name, values in answer_maps.items():
            if key not in values:
                raise ValueError(f"model {name!r} is missing Wild question_id {qid}")
            answers[name] = values[key]["text"]
        record: dict[str, Any] = {
            "id": idx,
            "question_id": qid,
            "image": _canonical_wild_image(question.get("image")),
            "text": question.get("text", ""),
            "category": question.get("category", ""),
            "dataset": DATASET_WILD,
            "answers": answers,
        }
        # Keep named fields for compatibility with the existing wild_pairs.jsonl.
        record.update(answers)
        combined.append(record)

    for name, values in answer_maps.items():
        if set(values) != qids:
            missing = sorted(qids - set(values), key=str)
            extra = sorted(set(values) - qids, key=str)
            raise ValueError(
                f"model {name!r} question IDs differ; missing={missing}, extra={extra}"
            )
        standard_rows = []
        for question in question_rows:
            qid = question.get("question_id", question.get("id"))
            value = values[str(qid)]
            standard_rows.append(
                {
                    "question_id": qid,
                    "answer_id": value["answer_id"],
                    "model_id": value["model_id"],
                    "text": value["text"],
                }
            )
        write_jsonl(answer_dir / f"{name}.jsonl", standard_rows)

    destination = out_root / "wild_judge.jsonl"
    write_jsonl(destination, combined)
    manifest = {
        "benchmark": DATASET_WILD,
        "questions": len(combined),
        "models": list(answer_maps),
        "combined": destination.name,
        "answer_files": [f"wild_answers/{name}.jsonl" for name in answer_maps],
        "official_reviewer": "LLaVA llava/eval/eval_gpt_review_bench.py",
        "requires_paid_api": True,
        "api_called_by_exporter": False,
    }
    (out_root / "wild_judge_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    mmhal = sub.add_parser(
        "prepare-mmhal", help="extract MMHal inline images and normalize questions"
    )
    mmhal.add_argument(
        "--source",
        type=Path,
        required=True,
        help="official MMHal JSONL with inline image data",
    )
    mmhal.add_argument(
        "--out", type=Path, required=True, help="private output data root"
    )

    mmvet = sub.add_parser(
        "prepare-mmvet", help="copy MM-Vet images and normalize questions"
    )
    mmvet.add_argument(
        "--source", type=Path, required=True, help="LLaVA MM-Vet question JSONL"
    )
    mmvet.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="directory containing source MM-Vet images",
    )
    mmvet.add_argument(
        "--out", type=Path, required=True, help="private output data root"
    )

    wild = sub.add_parser(
        "prepare-wild", help="copy the public Wild images and normalize questions"
    )
    wild.add_argument(
        "--questions", type=Path, required=True, help="Wild questions JSONL"
    )
    wild.add_argument(
        "--zip", dest="archive", type=Path, help="archive containing wild/*.jpg"
    )
    wild.add_argument("--image-dir", type=Path, help="directory containing Wild images")
    wild.add_argument(
        "--out", type=Path, required=True, help="private output data root"
    )

    judge = sub.add_parser(
        "export-wild-judge", help="export standard LLaVA judge answer files"
    )
    judge.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="normalized or raw Wild question JSONL",
    )
    judge.add_argument(
        "--answer",
        action="append",
        default=[],
        metavar="NAME=JSONL",
        help="answer JSONL; repeat for each model (text/caption or named field)",
    )
    judge.add_argument(
        "--out", type=Path, required=True, help="private output data root"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare-mmhal":
            destination = prepare_mmhal(args.source, args.out)
        elif args.command == "prepare-mmvet":
            destination = prepare_mmvet(args.source, args.image_dir, args.out)
        elif args.command == "prepare-wild":
            destination = prepare_wild(
                args.questions, args.out, args.image_dir, args.archive
            )
        elif args.command == "export-wild-judge":
            destination = export_wild_judge(args.questions, args.answer, args.out)
        else:  # pragma: no cover - argparse enforces the choices
            raise AssertionError(args.command)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
