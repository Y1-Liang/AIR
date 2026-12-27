"""Run and independently rescore the appendix benchmarks from local predictions."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

from benchmark_metrics import vector
from evaluate import evaluator, read, score

ROOT = Path(__file__).resolve().parent
TABLES = ["table8", "table9", "table10"]
METHODS = ["air", "vanilla", "memvr", "visaug", "vcd"]
DATASETS = ["coco", "aokvqa", "gqa"]


def jobs(table, out, air_only=False, main_dir=None):
    """Each entry describes one inference process and its prediction files."""
    methods = METHODS[:1] if air_only else METHODS
    if table == "table8":
        yield "llava", "chair", out / "l8", methods, ["--preset", "configs/llava_chair32.json"]
        yield "qwen", "chair", out / "q8", methods, ["--cap", "32"]
    elif table == "table9":
        for task in DATASETS:
            yield "qwen", task, out / ("t9_" + task), methods[:3], []
    else:
        for model in ("llava", "qwen", "glm"):
            prefix = model[0] + "10"
            if main_dir:
                name = "mme" if model == "llava" else model + "_mme"
                yield model, "mme", main_dir / name, ["air"], None
            elif model == "llava":
                yield model, "mme", out / prefix, methods, []
                continue
            else:
                yield model, "mme", out / prefix, ["air"], []
            if not air_only:
                args = [] if model == "llava" else ["--preset", "additional/base.json"]
                yield model, "mme", out / (prefix + "_refs"), methods[1:], args


def metrics(task, path):
    result = score(task, [path])
    if task == "chair":
        from scoring.score_chair import coco_bleu

        refs = evaluator(Path("data")).references
        rows = read(path)
        if any(not 0 < r["tokens"] <= 32 for r in rows):
            raise ValueError(
                f"Expected nonempty descriptions capped at 32 tokens in {path}"
            )
        pairs = [
            (r["caption"].split(), [s.split() for s in refs[r["image_id"]]])
            for r in rows
        ]
        return vector(result) + [25 * sum(coco_bleu(pairs)), result["Recall"]]
    if task == "mme":
        p, c = result["perception"], result["cognition"]
        return [p + c, p, c]
    return vector(result)


def run(tables, out, air_only=False, main_dir=None, action="run"):
    report = {"predictions": {}}
    for table in tables:
        report[table] = {}
        for model, task, folder, methods, args in jobs(table, out, air_only, main_dir):
            prefix = (
                ["bash", "run.sh"] if model == "llava" else ["bash", "extra.sh", model]
            )
            if args is not None and action != "score":
                cmd = (
                    prefix
                    + [task, "--out", str(folder)]
                    + args
                    + ["--methods"]
                    + methods
                )
                print(shlex.join(cmd), flush=True)
                if action == "run":
                    subprocess.run(cmd, check=True)
            if action == "commands":
                continue
            name = task if table == "table9" else model
            stem = task if model == "llava" else model + "_" + task
            for method in methods:
                file = folder / f"{stem}_{method}.jsonl"
                values = metrics(task, file)
                report[table].setdefault(name, {})[method] = values
                key = "/".join([table, name, method])
                report["predictions"][key] = hashlib.sha256(
                    file.read_bytes()
                ).hexdigest()
                print(key, " ".join(f"{v:.3f}" for v in values), flush=True)
    if action != "commands":
        out.mkdir(exist_ok=True, parents=True)
        label = "appendix" if len(tables) > 1 else tables[0]
        target = out / (label + ("-air" if air_only else "") + ".json")
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        print("Saved", target)
    return report


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", choices=TABLES + ["appendix"])
    p.add_argument("--out", type=Path, default=Path("runs/appendix"))
    p.add_argument("--action", choices=["run", "commands", "score"], default="run")
    p.add_argument("--air-only", action="store_true")
    p.add_argument(
        "--main-dir",
        type=Path,
        help="Use existing Table 3 AIR predictions for Table 10",
    )
    a = p.parse_args()
    run(
        TABLES if a.table == "appendix" else [a.table],
        a.out,
        a.air_only,
        a.main_dir,
        a.action,
    )


if __name__ == "__main__":
    main()
