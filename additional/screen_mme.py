"""Qwen screening only. Keep the eight Table 3 categories; finalists must run full MME."""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from additional.experiment import ROOT, TARGETS, inputs, verify_images
from additional.weights import MODELS, verify
from evaluate import mme
from rank import vector

CATEGORIES = {
    "count",
    "color",
    "existence",
    "position",
    "commonsense_reasoning",
    "code_reasoning",
    "numerical_calculation",
    "text_translation",
}


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane")
    p.add_argument("--plan", type=Path, default=Path("additional/screen.json"))
    p.add_argument(
        "--models", type=Path, default=Path(os.getenv("AIR_MODELS", "models"))
    )
    p.add_argument("--images", type=Path, default=Path(os.getenv("IMAGES", "images")))
    p.add_argument("--out", type=Path, default=Path("runs/screen"))
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())[args.lane]
    cfg = json.loads(Path("additional/base.json").read_text())["qwen"]["mme"]
    cfg.update(plan["settings"])
    root = (args.models / MODELS["qwen"].split("/")[1]).resolve()
    verify_images(args.images, ["mme"])
    verify("qwen", root)
    import torch
    from PIL import Image
    from additional.backend import Engine

    e = Engine("qwen", root, cfg["dtype"], cfg["vision_batch"])
    args.out.mkdir(exist_ok=True, parents=True)
    batch = cfg["batch"]
    grouped = defaultdict(list)
    for q in inputs("mme", cfg):
        grouped[q["image"]].append(q)
    paths = list(grouped)
    blocks = []
    cache = {}
    imgs = {}
    with torch.inference_mode():
        # Keep the full-benchmark batch boundaries and order, including padding by
        # unrelated questions in a mixed bucket. Skip entirely irrelevant buckets.
        for start in range(0, len(paths), batch):
            part = paths[start : start + batch]
            if not any(q["category"] in CATEGORIES for k in part for q in grouped[k]):
                continue
            images = {k: Image.open(args.images / k).convert("RGB") for k in part}
            imgs.update(images)
            cache.update(zip(images, e.encode(list(images.values()))))
            buckets = defaultdict(list)
            for k in part:
                for q in grouped[k]:
                    tok = e.prompt(q["text"], cfg.get("template", "raw"))
                    buckets[len(tok)].append((k, tok, q))
            for bucket in buckets.values():
                for j in range(0, len(bucket), batch):
                    b = bucket[j : j + batch]
                    if any(q["category"] in CATEGORIES for _, _, q in b):
                        blocks.append(tuple(zip(*b)))
        e.images = imgs
        e.features = cache
        e.noisy = {}
        e.selected = {}
        print("CACHED", len(cache), len(blocks), flush=True)
        for name, overrides in plan["trials"].items():
            if not name.isidentifier() or set(overrides) - {
                "lo",
                "hi",
                "ratio",
                "threshold",
                "enhance",
                "suppress",
                "rule",
            }:
                raise ValueError(name)
            c = dict(cfg, **overrides)
            if c["rule"] not in ("add", "multiply") or not 0 <= c["lo"] < c["hi"] < len(
                e.layers
            ):
                raise ValueError(c)
            pred = args.out / (name + ".json")
            if pred.exists():
                if json.loads(pred.read_text())["config"] != c:
                    raise ValueError("Configuration changed: " + name)
                continue
            t = time.monotonic()
            rows = []
            for names, tokens, qs in blocks:
                res = e.generate(names, tokens, dict(c, method="air"))
                rows.extend(
                    dict(q, **r) for q, r in zip(qs, res) if q["category"] in CATEGORIES
                )
            rows.sort(key=lambda r: r["id"])
            if len(rows) != 500 or len({q["id"] for q in rows}) != 500:
                raise ValueError("Missing Table 3 question")
            values = vector(dict(task="mme", **mme(rows)))
            mae = sum(abs(v - p) for v, p in zip(values, TARGETS["qwen"]["mme"])) / 6
            record = dict(
                config=c,
                measured=values,
                mae=mae,
                injected=sum(r["triggers"] > 0 for r in rows),
                predictions=[
                    [r["id"], r["caption"], r["first_injection"], r["patch"]]
                    for r in rows
                ],
            )
            pred.write_text(json.dumps(record) + "\n")
            print(
                "PILOT",
                name,
                round(mae, 6),
                values,
                record["injected"],
                round(time.monotonic() - t, 2),
                flush=True,
            )
    print("SCREEN COMPLETE", args.lane, flush=True)


if __name__ == "__main__":
    main()
