"""Qwen inference on the V* and transfer-stress inputs."""

import argparse
import collections
import json
import os
from pathlib import Path
import torch
from PIL import Image
from additional.backend import Engine
from additional.experiment import inputs
from evaluate import read


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["vstar", "chair"])
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    key = "mmbench" if a.task == "vstar" else "chair"
    c = json.loads(Path("additional/presets.json").read_text())["qwen"][key]
    model = Engine(
        "qwen",
        Path(os.environ["AIR_MODELS"]) / "Qwen-VL-Chat",
        c["dtype"],
        c["vision_batch"],
    )
    if key == "chair":
        rows = inputs("chair", c)
        methods = ["air", "vanilla"]
    else:
        rows = read(a.images / "vstar.jsonl")
        c.update(cap=1, batch=4)
        methods = ["air", "vanilla", "memvr"]
    a.out.mkdir(parents=True, exist_ok=True)
    out = {m: a.out / f"qwen_{a.task}_{m}.jsonl" for m in methods}
    seen = {
        m: {row["id"] for row in read(f)} if f.exists() else set()
        for m, f in out.items()
    }
    config_file = a.out / "config.json"
    settings = dict(c, images=str(a.images.resolve()), methods=methods)
    if config_file.exists() and json.loads(config_file.read_text()) != settings:
        raise ValueError("Different configuration in output directory")
    config_file.write_text(json.dumps(settings, indent=2))
    for i in range(0, len(rows), c["batch"]):
        part = rows[i : i + c["batch"]]
        if all(r["id"] in seen[m] for r in part for m in methods):
            continue
        model.prepare(
            {r["image"]: Image.open(a.images / r["image"]).convert("RGB") for r in part}
        )
        groups = collections.defaultdict(list)
        for r in part:
            tok = model.prompt(r["text"])
            groups[len(tok)].append((r["image"], tok, r))
        for group in groups.values():
            names, tokens, qs = zip(*group)
            for method in methods:
                answers = model.generate(names, tokens, dict(c, method=method))
                with out[method].open("a", encoding="utf8") as f:
                    for q, v in zip(qs, answers, strict=True):
                        if q["id"] not in seen[method]:
                            print(json.dumps(dict(q, **v)), file=f)
                            seen[method].add(q["id"])
        print("PROGRESS", min(i + c["batch"], len(rows)), len(rows), flush=True)
    if any(x != set(range(len(rows))) for x in seen.values()):
        raise ValueError("Missing predictions")
    print("COMPLETE")


if __name__ == "__main__":
    main()
