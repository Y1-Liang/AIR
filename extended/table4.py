"""Generate paired AIR and vanilla answers for LLaVA-Bench in the Wild."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


QWEN_PRESET: dict[str, Any] = {
    "lo": 9,
    "hi": 16,
    "ratio": 0.29,
    "threshold": 0.75,
    "rule": "add",
    "enhance": 1.15,
    "suppress": 0.95,
    "batch": 16,
    "vision_batch": 6,
    "cap": 256,
    "dtype": "bfloat16",
    "ot_tau": 0.72,
    "prompt_template": "raw",
}

GLM_PRESET: dict[str, Any] = {
    "lo": 22,
    "hi": 35,
    "ratio": 0.11,
    "threshold": 0.75,
    "rule": "add",
    "enhance": 1.15,
    "suppress": 0.95,
    "batch": 12,
    "vision_batch": 2,
    "cap": 256,
    "dtype": "float16",
    "ot_tau": 0.70,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def load_rows(data_root: Path) -> tuple[Path, list[dict[str, Any]]]:
    rows_path = data_root / "wild.jsonl"
    rows = read_jsonl(rows_path)
    if len(rows) != 60:
        raise ValueError(f"Expected 60 Wild rows, got {len(rows)}")
    ids = [row.get("id") for row in rows]
    if ids != list(range(60)):
        raise ValueError("Wild rows must have consecutive ids from 0 through 59")
    seen_images: set[str] = set()
    for row in rows:
        image = row.get("image")
        text = row.get("text")
        if not isinstance(image, str) or not image:
            raise ValueError(f"Wild row {row['id']} has no image path")
        image_path = Path(image)
        if image_path.is_absolute() or ".." in image_path.parts:
            raise ValueError(f"Wild row {row['id']} has an unsafe image path")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Wild row {row['id']} has empty question text")
        full_image = data_root / image_path
        if not full_image.is_file():
            raise FileNotFoundError(full_image)
        seen_images.add(image)
    if len(seen_images) != 24:
        raise ValueError(f"Expected 24 Wild images, got {len(seen_images)}")
    return rows_path, rows


def source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_for(model: str, rows_path: Path, preset: dict[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(rows_path)
    return {
        "benchmark": "llava-bench-in-the-wild",
        "questions": len(rows),
        "model": model,
        "methods": ["air", "vanilla"],
        "max_new_tokens": preset["cap"],
        "decoding": "greedy",
        "question_text_sha256": hashlib.sha256(
            "\n".join(str(row["text"]) for row in rows).encode("utf-8")
        ).hexdigest(),
        "source_sha256": source_digest(rows_path),
        "preset": preset,
    }


def check_only(data_root: Path, model: str) -> None:
    rows_path, rows = load_rows(data_root)
    presets = {"qwen": QWEN_PRESET, "glm": GLM_PRESET}
    if model == "all":
        models = ("qwen", "glm")
    else:
        models = (model,)
    print(f"VALID {rows_path} rows={len(rows)} images=24")
    for name in models:
        cfg = config_for(name, rows_path, presets[name])
        p = cfg["preset"]
        print(
            f"SETTINGS {name} layers={p['lo']}:{p['hi']} threshold={p['threshold']} "
            f"ratio={p['ratio']} ot_tau={p['ot_tau']} cap={p['cap']} "
            f"batch={p['batch']} vision_batch={p['vision_batch']}"
        )


def output_paths(out_root: Path, model: str) -> dict[str, Path]:
    return {
        method: out_root / f"{model}_{method}.jsonl"
        for method in ("air", "vanilla")
    }


def load_saved(paths: dict[str, Path]) -> dict[str, dict[int, dict[str, Any]]]:
    saved: dict[str, dict[int, dict[str, Any]]] = {}
    for method, path in paths.items():
        rows = read_jsonl(path) if path.exists() else []
        values: dict[int, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row.get("id"), int) or row["id"] in values:
                raise ValueError(f"Invalid or duplicate id in {path}")
            values[row["id"]] = row
        saved[method] = values
    if any(path.exists() for path in paths.values()) and not all(
        path.exists() for path in paths.values()
    ):
        raise ValueError("AIR and vanilla outputs must be resumed together")
    return saved


def write_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError(f"Configuration mismatch in {path}")
    else:
        path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_qwen(data_root: Path, out_root: Path, models_root: Path) -> None:
    rows_path, rows = load_rows(data_root)
    preset = dict(QWEN_PRESET)
    out_root.mkdir(parents=True, exist_ok=True)
    paths = output_paths(out_root, "qwen")
    config_path = out_root / "qwen_t4.config.json"
    write_config(config_path, config_for("qwen", rows_path, preset))

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image

    from additional.backend import Engine

    model_dir = models_root / "Qwen-VL-Chat"
    engine = Engine("qwen", model_dir, preset["dtype"], preset["vision_batch"])
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[str(row["image"])].append(row)
    answers: dict[str, dict[int, dict[str, Any]]] = {"air": {}, "vanilla": {}}
    image_paths = list(grouped)
    with torch.inference_mode():
        for offset in range(0, len(image_paths), preset["batch"]):
            part = image_paths[offset : offset + preset["batch"]]
            images = {}
            for image_path in part:
                with Image.open(data_root / image_path) as image:
                    images[image_path] = image.convert("RGB")
            engine.prepare(images)
            buckets: dict[int, list[tuple[str, list[int], dict[str, Any]]]] = collections.defaultdict(list)
            for image_path in part:
                for row in grouped[image_path]:
                    tokens = engine.prompt(row["text"], preset["prompt_template"])
                    buckets[len(tokens)].append((image_path, tokens, row))
            for bucket in buckets.values():
                for block_start in range(0, len(bucket), preset["batch"]):
                    block = bucket[block_start : block_start + preset["batch"]]
                    image_names, token_lists, block_rows = zip(*block)
                    for method in ("air", "vanilla"):
                        generated = engine.generate(
                            image_names, token_lists, dict(preset, method=method)
                        )
                        for row, result in zip(block_rows, generated, strict=True):
                            answers[method][row["id"]] = dict(row, **result)
            print(
                "PROGRESS",
                "qwen",
                min(offset + len(part), len(image_paths)),
                len(image_paths),
                flush=True,
            )

    expected = set(range(60))
    if any(set(values) != expected for values in answers.values()):
        raise ValueError("Missing Qwen predictions")
    for method, path in paths.items():
        write_jsonl(path, [answers[method][index] for index in range(60)])
    print("WROTE", paths["air"], paths["vanilla"], flush=True)


def run_glm(data_root: Path, out_root: Path, models_root: Path) -> None:
    rows_path, rows = load_rows(data_root)
    preset = dict(GLM_PRESET)
    out_root.mkdir(parents=True, exist_ok=True)
    paths = output_paths(out_root, "glm")
    config_path = out_root / "glm_t4.config.json"
    write_config(config_path, config_for("glm", rows_path, preset))

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from PIL import Image

    from additional.backend import Engine

    model_dir = models_root / "glm-4v-9b"
    engine = Engine("glm", model_dir, preset["dtype"], preset["vision_batch"])
    images = {}
    image_paths = list(dict.fromkeys(str(row["image"]) for row in rows))
    for image_path in image_paths:
        with Image.open(data_root / image_path) as image:
            images[image_path] = image.convert("RGB")
    with torch.inference_mode():
        engine.prepare(images)
    groups: dict[int, list[tuple[str, list[int], dict[str, Any]]]] = collections.defaultdict(list)
    for row in rows:
        tokens = engine.prompt(row["text"])
        groups[len(tokens)].append((str(row["image"]), tokens, row))
    saved = load_saved(paths)
    with torch.inference_mode():
        for group in groups.values():
            for offset in range(0, len(group), preset["batch"]):
                block = group[offset : offset + preset["batch"]]
                image_names, token_lists, block_rows = zip(*block)
                for method in ("air", "vanilla"):
                    if all(row["id"] in saved[method] for row in block_rows):
                        continue
                    generated = engine.generate(
                        image_names, token_lists, dict(preset, method=method)
                    )
                    with paths[method].open("a", encoding="utf-8") as handle:
                        for row, result in zip(block_rows, generated, strict=True):
                            if row["id"] in saved[method]:
                                continue
                            item = dict(row, **result)
                            if not item.get("caption", "").strip():
                                raise ValueError(f"Empty GLM caption for id {row['id']}")
                            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                            saved[method][row["id"]] = item
            print(
                "PROGRESS",
                "glm",
                sum(len(value) for value in saved.values()),
                "/",
                120,
                flush=True,
            )
    expected = set(range(60))
    if any(set(values) != expected for values in saved.values()):
        raise ValueError("Missing GLM predictions")
    for method, path in paths.items():
        ordered = [saved[method][index] for index in range(60)]
        write_jsonl(path, ordered)
    print("WROTE", paths["air"], paths["vanilla"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen", "glm", "all"))
    parser.add_argument("--data", type=Path, required=True, help="prepared Wild data root")
    parser.add_argument("--out", type=Path, required=True, help="prediction output directory")
    parser.add_argument("--models-root", type=Path, required=True, help="local AIR model root")
    parser.add_argument("--check", action="store_true", help="validate inputs and print settings")
    args = parser.parse_args()
    data_root = args.data.resolve()
    out_root = args.out.resolve()
    models_root = args.models_root.resolve()
    if args.check:
        check_only(data_root, args.model)
        return
    if args.model in ("qwen", "all"):
        run_qwen(data_root, out_root, models_root)
    if args.model in ("glm", "all"):
        run_glm(data_root, out_root, models_root)


if __name__ == "__main__":
    main()
