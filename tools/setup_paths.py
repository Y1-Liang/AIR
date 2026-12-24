"""Prepare selected AIR inputs and write the local runtime path file.

The command accepts either the providers' raw benchmark directory or a
preprepared directory containing ``data/``, ``images/`` and (for MMBench)
``metadata.tsv``.  Images are never copied from a preprepared directory:
``IMAGES`` points at that directory directly.  Raw images are hard-linked by
default when possible and are otherwise copied with checksum verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import verify_images
from tools import prepare


DEFAULT_TASKS = tuple(task for task in prepare.TASKS if task != "wild")
MODEL_DIRS = ("Qwen-VL-Chat", "glm-4v-9b")
METADATA_RELATIVE = Path("additional/mmbench_audit/release1164/metadata.tsv")


def resolve(path: Path | str) -> Path:
    return Path(path).expanduser().resolve()


def normalise_tasks(values: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    values = list(values or DEFAULT_TASKS)
    unknown = [value for value in values if value not in (*prepare.TASKS, "all")]
    if unknown:
        raise ValueError(
            "unknown task(s): "
            + ", ".join(unknown)
            + "; choose from "
            + ", ".join(prepare.TASKS)
        )
    if "all" in values:
        return prepare.TASKS
    result = tuple(dict.fromkeys(values))
    if not result:
        raise ValueError("at least one task is required")
    return result


def source_and_tasks(args) -> tuple[Path, tuple[str, ...]]:
    positional = list(args.items)
    source = args.source
    if positional and source is None and positional[0] not in (*prepare.TASKS, "all"):
        source = Path(positional.pop(0))
    if source is None:
        source = ROOT / "raw"
    elif not source.is_absolute():
        source = Path.cwd() / source

    if args.tasks:
        if positional:
            raise ValueError("do not combine positional tasks with --tasks")
        values = args.tasks
    else:
        values = positional or list(DEFAULT_TASKS)
    return resolve(source), normalise_tasks(values)


def prepared_root(source: Path, mode: str, tasks: tuple[str, ...]) -> tuple[Path, str]:
    """Return the checkout-like root and ``raw``/``prepared`` classification."""

    if source.name == "data" and (source / "images.sha256").is_file():
        source = source.parent
    marker = source / "data" / "images.sha256"
    nested = source / "raw"
    nested_has_raw_marker = nested.is_dir() and any(
        (nested / name).exists()
        for name in ("annotations", "pope", "MME", "mmbench_dev_20230712.tsv")
    )
    has_prepared_data_dir = (source / "data").is_dir()
    has_raw_marker = any(
        (source / name).exists()
        for name in ("annotations", "pope", "MME", "mmbench_dev_20230712.tsv")
    )
    data = source / "data"
    has_generated_data = any(data.glob("*.jsonl")) or (data / "chair/subset").is_dir()
    prepared_outputs = []
    for task in tasks:
        if task == "chair":
            prepared_outputs.extend(
                data / f"chair/subset/{name}.json"
                for name in ("instances_val2014", "captions_val2014")
            )
        else:
            prepared_outputs.append(data / f"{task}.jsonl")
    missing_prepared_output = any(not path.is_file() for path in prepared_outputs)
    if (
        mode == "auto"
        and (nested_has_raw_marker or has_raw_marker)
        and (not has_generated_data or missing_prepared_output)
    ):
        # A fresh checkout has the public manifest under ``data/`` but no
        # normalized rows yet. Prefer a raw directory supplied beside it.
        return (nested if nested_has_raw_marker else source), "raw"
    if mode == "prepared" or (
        mode == "auto"
        and (marker.is_file() or (has_prepared_data_dir and not has_raw_marker))
    ):
        if not marker.is_file():
            raise FileNotFoundError(
                f"prepared root must contain {source / 'data' / 'images.sha256'}"
            )
        return source, "prepared"
    if mode == "raw":
        if not has_raw_marker and nested_has_raw_marker:
            return nested, "raw"
        return source, "raw"
    # A common invocation points at a parent directory containing ``raw/``.
    if nested_has_raw_marker:
        return nested, "raw"
    return source, "raw"


def require_raw_files(
    source: Path, tasks: tuple[str, ...], *, text_only: bool = False
) -> None:
    required: dict[str, tuple[Path, ...]] = {
        "chair": (
            source / "annotations/instances_val2014.json",
            source / "annotations/captions_val2014.json",
            source / "val2014",
        ),
        "coco": (
            source / "pope/coco/coco_pope_adversarial.json",
            source / "pope/coco/coco_pope_popular.json",
            source / "pope/coco/coco_pope_random.json",
            source / "val2014",
        ),
        "aokvqa": (
            source / "pope/aokvqa/aokvqa_pope_adversarial.json",
            source / "pope/aokvqa/aokvqa_pope_random.json",
            source / "pope/aokvqa/aokvqa_pope_popular.json",
            source / "val2014",
        ),
        "gqa": (
            source / "pope/gqa/gqa_pope_adversarial.json",
            source / "pope/gqa/gqa_pope_random.json",
            source / "pope/gqa/gqa_pope_popular.json",
            source / "gqa",
        ),
        "mme": (
            source / "MME/llava_mme.jsonl",
            source / "MME/MME_Benchmark_release_version",
        ),
        "mmbench": (
            source / "mmbench_dev_20230712.tsv",
            source / "MMBench_DEV_EN.tsv",
        ),
        "wild": (source / "wild/questions.jsonl", source / "wild/images"),
    }
    missing = []
    for task in tasks:
        for path in required[task]:
            if text_only and path.name in {"val2014", "gqa", "images"}:
                continue
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "raw source is missing required input(s):\n  " + "\n  ".join(missing)
        )


def copy_checked(source: Path, target: Path) -> None:
    """Copy one small prepared file without replacing different content."""

    if source.resolve() == target.resolve():
        return
    content = source.read_bytes()
    if target.exists():
        if target.is_file() and target.read_bytes() == content:
            return
        raise FileExistsError(f"Different existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(content)


def copy_prepared_data(source: Path, tasks: tuple[str, ...]) -> None:
    data = source / "data"
    if data.resolve() == (ROOT / "data").resolve():
        target_data = data
    else:
        target_data = ROOT / "data"

    manifest = data / "images.sha256"
    canonical_manifest = ROOT / "data/images.sha256"
    if not manifest.is_file():
        raise FileNotFoundError(f"prepared root is missing {manifest}")
    if manifest.read_bytes() != canonical_manifest.read_bytes():
        raise ValueError(f"Different image manifest: {manifest}")

    shuffled = data / "shuffled_img_files.txt"
    canonical_shuffled = ROOT / "data/shuffled_img_files.txt"
    if shuffled.exists() and shuffled.read_bytes() != canonical_shuffled.read_bytes():
        raise ValueError(f"Different CHAIR image list: {shuffled}")

    for task in tasks:
        if task == "chair":
            files = (
                data / "chair/subset/instances_val2014.json",
                data / "chair/subset/captions_val2014.json",
            )
        else:
            files = (data / f"{task}.jsonl",)
        for source_file in files:
            if not source_file.is_file():
                raise FileNotFoundError(f"prepared root is missing {source_file}")
            copy_checked(source_file, target_data / source_file.relative_to(data))

    if "mmbench" in tasks:
        candidates = (
            source / METADATA_RELATIVE,
            source / "metadata.tsv",
            data / "metadata.tsv",
        )
        metadata = next((path for path in candidates if path.is_file()), None)
        if metadata is None:
            raise FileNotFoundError(
                "MMBench requires metadata.tsv in the prepared root "
                f"(expected {source / METADATA_RELATIVE} or {source / 'metadata.tsv'})"
            )
        copy_checked(metadata, ROOT / METADATA_RELATIVE)


def validate_prepared_data(tasks: tuple[str, ...]) -> None:
    """Check normalized row digests before inference uses a prepared root."""

    os.chdir(ROOT)
    for task in tasks:
        if task == "chair":
            for name in ("instances_val2014", "captions_val2014"):
                path = ROOT / f"data/chair/subset/{name}.json"
                obj = json.loads(path.read_bytes())
                prepare.check(name, sorted(obj["annotations"], key=lambda x: x["id"]))
        else:
            rows = prepare.read(ROOT / f"data/{task}.jsonl")
            prepare.check(task, rows)

    if "mmbench" in tasks:
        # This performs the exact 4,377 / 4,329 row and label-map checks used by
        # the evaluator, without loading any image data.
        from additional.mmbench_audit.release1164 import evaluate_release1164

        evaluate_release1164.source.cache_clear()
        evaluate_release1164.source()


def selected_image_root(source: Path, kind: str, explicit: Path | None) -> Path:
    if explicit is not None:
        return resolve(explicit)
    if kind == "prepared" and (source / "images").is_dir():
        return (source / "images").resolve()
    return (ROOT / "images").resolve()


def configure_env(path: Path, values: dict[str, str], *, force: bool) -> None:
    """Add or update only the four path variables used by the shell wrappers."""

    desired = {
        key: f"export {key}={shlex.quote(value)}" for key, value in values.items()
    }
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# Local AIR paths; this file is ignored by git.\n"
            + "\n".join(desired.values())
            + "\n",
            encoding="utf8",
        )
        return

    text = path.read_text(encoding="utf8")
    lines = text.splitlines()
    positions: dict[str, list[int]] = {key: [] for key in desired}
    for i, line in enumerate(lines):
        for key in desired:
            if re.match(rf"^\s*(?:export\s+)?{re.escape(key)}=", line):
                positions[key].append(i)
    duplicates = [key for key, indexes in positions.items() if len(indexes) > 1]
    if duplicates:
        raise ValueError(
            ".runtime.env contains duplicate key(s): " + ", ".join(duplicates)
        )

    changed = False
    for key, replacement in desired.items():
        indexes = positions[key]
        if indexes:
            index = indexes[0]
            existing = re.sub(r"^export\s+", "", lines[index].strip())
            canonical = re.sub(r"^export\s+", "", replacement)
            if existing == canonical:
                continue
            if not force:
                raise FileExistsError(
                    f"{path} already sets {key} differently; rerun with --force to update"
                )
            lines[index] = replacement
            changed = True
        else:
            lines.append(replacement)
            changed = True
    if changed:
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf8")


def check_model_paths(
    model: Path | None, air_models: Path | None
) -> tuple[Path | None, Path | None]:
    model = resolve(model) if model is not None else None
    air_models = resolve(air_models) if air_models is not None else None
    if model is not None:
        if not model.is_dir():
            raise FileNotFoundError(f"LLaVA MODEL directory does not exist: {model}")
        if not (model / "config.json").is_file():
            raise FileNotFoundError(f"LLaVA MODEL is missing config.json: {model}")
    if air_models is not None:
        if not air_models.is_dir():
            raise FileNotFoundError(
                f"AIR_MODELS directory does not exist: {air_models}"
            )
        missing = [name for name in MODEL_DIRS if not (air_models / name).is_dir()]
        if len(missing) == len(MODEL_DIRS):
            raise FileNotFoundError(
                f"Expected Qwen-VL-Chat or glm-4v-9b in {air_models}"
            )
        for name in MODEL_DIRS:
            if (
                name not in missing
                and not (air_models / name / "config.json").is_file()
            ):
                raise FileNotFoundError(f"Missing config.json in {air_models/name}")
    return model, air_models


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "items",
        nargs="*",
        metavar="[SOURCE] [TASK ...]",
        help="optional source root followed by task names; use --tasks for clarity",
    )
    parser.add_argument(
        "--source",
        "--data",
        "--data-root",
        "--raw-root",
        "--prepared-root",
        "--root",
        type=Path,
    )
    parser.add_argument("--tasks", nargs="+", choices=(*prepare.TASKS, "all"))
    parser.add_argument("--mode", choices=("auto", "raw", "prepared"), default="auto")
    parser.add_argument(
        "--images", "--image-root", type=Path, help="image root to put in IMAGES"
    )
    parser.add_argument("--model", "--llava", "--llava-model", dest="model", type=Path)
    parser.add_argument(
        "--air-models", "--models", "--model-root", dest="air_models", type=Path
    )
    parser.add_argument(
        "--python",
        "--py",
        dest="python_path",
        type=Path,
        help="Python executable for run.sh and extra.sh (default: current interpreter)",
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".runtime.env")
    parser.add_argument(
        "--text-only", action="store_true", help="prepare/check annotations only"
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="copy raw images instead of trying hard links first",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="update differing path entries in .runtime.env",
    )
    parser.add_argument(
        "--no-env",
        action="store_true",
        help="validate data without writing .runtime.env",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        source, tasks = source_and_tasks(args)
        source, kind = prepared_root(source, args.mode, tasks)
        if kind == "raw":
            require_raw_files(source, tasks, text_only=args.text_only)

        model, air_models = check_model_paths(args.model, args.air_models)
        images = selected_image_root(source, kind, args.images)
        if kind == "raw":
            prepare.prepare_tasks(
                tasks,
                source,
                images,
                text_only=args.text_only,
                link_images=not args.copy_images,
            )
        else:
            copy_prepared_data(source, tasks)
            validate_prepared_data(tasks)
            if not args.text_only:
                verify_images(images, tasks)

        # Preserve venv/bin/python rather than following its symlink to base Python.
        python_path = Path(args.python_path or sys.executable).expanduser().absolute()
        if not python_path.is_file():
            raise FileNotFoundError(f"Python executable does not exist: {python_path}")
        values = {"PY": str(python_path)}
        if model is not None:
            values["MODEL"] = str(model)
        if air_models is not None:
            values["AIR_MODELS"] = str(air_models)
        values["IMAGES"] = str(images)
        if not args.no_env:
            env_file = args.env_file
            if not env_file.is_absolute():
                env_file = ROOT / env_file
            configure_env(resolve(env_file), values, force=args.force)

        print(f"Prepared source ({kind}): {source}")
        print("Tasks:", " ".join(tasks))
        print("IMAGES:", images)
        if not args.no_env:
            print("Runtime paths written to", resolve(env_file))
        return 0
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
    ) as exc:
        print(f"setup_paths: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
