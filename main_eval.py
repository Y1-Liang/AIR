"""Run AIR only for Tables 1, 2, 3 and 5 and audit patch decisions."""

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

from air_utils import GRID, SELECTOR, TAU
from evaluate import evaluator, read, score
from benchmark_metrics import vector
from additional.experiment import reported_metrics
from scoring.score_chair import coco_bleu


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def audit(folder, name, task, cfg, model):
    stem = task if model == "llava" else f"{model}_{task}"
    configs = sorted(folder.glob(stem + "*.config.json"))
    if not configs:
        raise ValueError(f"Missing config in {folder}")
    configs = [load(f) for f in configs]
    if sorted(c["shard"] for c in configs) != list(range(len(configs))):
        raise ValueError("Incomplete shard metadata")
    for c in configs:
        tau = cfg.get("ot_tau", TAU)
        if (
            c["selector"] != SELECTOR
            or c.get("ot_tau", TAU) != tau
            or c["methods"] != ["air"]
            or c["shards"] != len(configs)
        ):
            raise ValueError(f"Wrong run type for {name}")
        for key, value in cfg.items():
            if key != "method" and c[key] != value:
                raise ValueError(f"{name} {key} differs from the requested preset")
    path = folder / (stem + "_air.jsonl")
    metrics = load(path.with_suffix(".metrics.json"))
    rows = read(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != metrics.get("prediction_sha256", (metrics.get("sha256") or [None])[0]):
        raise ValueError(f"Prediction hash mismatch for {name}")
    actual = score(task, [path])
    values = vector(actual) if model == "llava" else reported_metrics(actual, rows)
    if len(values) != len(metrics["measured"]) or any(
        abs(x - y) > 1e-6 for x, y in zip(values, metrics["measured"])
    ):
        raise ValueError(f"Independent scoring mismatch for {name}")
    decisions = {}
    for row in rows:
        info = row["patch"]
        if info is None and not row["triggers"] and model != "llava":
            continue
        ds = info["distances"]
        if len(ds) != math.prod(GRID) or not all(
            math.isfinite(d) and d >= 0 for d in ds
        ):
            raise ValueError(f"Invalid distances in {name}")
        if info.get("tau", TAU) != tau or info["kept"] != [
            i for i, d in enumerate(ds) if d <= tau
        ]:
            raise ValueError(f"Threshold mismatch in {name}")
        if decisions.setdefault(row["image"], info) != info:
            raise ValueError(f"Inconsistent crop decisions for {name}")
    result = dict(
        model=model,
        task=task,
        n=len(rows),
        scores=values,
        sha256=digest,
        images=len({x["image"] for x in rows}),
        evaluated_images=len(decisions),
        images_with_patch=sum(bool(d["kept"]) for d in decisions.values()),
        patches_kept=sum(len(d["kept"]) for d in decisions.values()),
        min_distance=min(
            (min(d["distances"]) for d in decisions.values()), default=None
        ),
        triggered_rows=sum(x["triggers"] > 0 for x in rows),
        rows_with_crop_injection=sum(
            bool(x["triggers"] and x["patch"]["kept"]) for x in rows
        ),
        preset=cfg,
    )
    if task == "chair":
        refs = evaluator(Path("data")).references
        pairs = [
            (x["caption"].split(), [r.split() for r in refs[x["image_id"]]])
            for x in rows
        ]
        result["bleu_proxy"] = 25 * sum(coco_bleu(pairs))
        result["hallucinated_captions"] = actual["hallucinated_captions"]
    return result


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--chair-only", action="store_true",
        help="Run the shared LLaVA CHAIR anchor and Table 5 layer sweep",
    )
    parser.add_argument(
        "--glm-dir", type=Path, help="Existing merged multi-GPU GLM directory"
    )
    a = parser.parse_args()
    label = "llava_chair" if a.chair_only else "main"
    a.out = a.out or Path("runs") / "main"
    a.out.mkdir(parents=True, exist_ok=True)
    llava_path = "configs/llava.json"
    extra_path = "additional/presets.json"
    configs = load(llava_path)
    extra = load(extra_path)
    results = {}
    jobs = [
        "26",
        "16",
        "18",
        "20",
        "22",
        "24",
        "28",
        "30",
        "coco",
        "aokvqa",
        "gqa",
        "mme",
        "mmbench",
        "qwen_chair",
        "qwen_mme",
        "qwen_mmbench",
        "glm_chair",
        "glm_mme",
        "glm_mmbench",
    ]
    for name in jobs:
        if a.chair_only and not name.isdigit():
            continue
        folder = a.out / name
        if "_" in name:
            model, task = name.split("_")
            cfg = extra[model][task]
            cmd = ["bash", "extra.sh", model, task, "--preset", extra_path]
        else:
            model, task = "llava", "chair" if name.isdigit() else name
            cfg = configs[task].copy()
            cmd = ["bash", "run.sh", task]
            if task == "chair":
                cfg["layers"] = [int(name), configs["chair"]["layers"][1]]
                preset = a.out / (name + ".json")
                if not a.audit_only:
                    preset.write_text(
                        json.dumps({task: cfg}, indent=2), encoding="utf8"
                    )
                cmd += ["--preset", str(preset)]
            else:
                cmd += ["--preset", llava_path]
        if model == "glm" and a.glm_dir:
            folder = a.glm_dir
        elif not a.audit_only:
            subprocess.run(cmd + ["--out", str(folder)], check=True)
        results[name] = audit(folder, name, task, cfg, model)
        print(
            name,
            results[name]["scores"],
            results[name]["images_with_patch"],
            flush=True,
        )
    report = {"selector": SELECTOR, "results": results}
    (a.out / (label + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
