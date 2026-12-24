"""Run a list of AIR candidates, caching only frozen vision features within a lane."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

from additional.experiment import ROOT, infer, verify_images
from additional.weights import MODELS, verify


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane")
    p.add_argument("--plan", type=Path, default=Path("additional/focus.json"))
    p.add_argument(
        "--models", type=Path, default=Path(os.getenv("AIR_MODELS", "models"))
    )
    p.add_argument("--images", type=Path, default=Path(os.getenv("IMAGES", "images")))
    p.add_argument("--out", type=Path, default=Path("runs/focused"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf8"))[args.lane]
    key = plan["model"]
    if not 0 <= args.shard < args.shards or (key != "glm" and args.shards != 1):
        p.error("Use valid shard indices and split only GLM CHAIR")
    task = {"glm": "chair", "qwen": "mme"}[key]
    cfg = json.loads(Path("additional/base.json").read_text())[key][task]
    cfg.update(plan["settings"])
    root = (args.models / MODELS[key].split("/")[1]).resolve()
    verify_images(args.images, [task])
    verify(key, root)
    import torch
    from additional.backend import Engine

    class Cached(Engine):
        def prepare(self, images):
            self.images = images
            if not hasattr(self, "originals"):
                self.originals = {}
                self.selected = {}
            if not all(k in self.originals for k in images):
                # Recreate the same vision mini-batch as a standalone invocation.
                batch = self.encode(list(images.values()))
                self.originals.update(zip(images, batch))
            self.features = self.originals
            self.noisy = {}

    engine = Cached(key, root, cfg["dtype"], cfg["vision_batch"])
    a = SimpleNamespace(
        model=key,
        images=args.images,
        methods=["air"],
        action="run",
        shards=args.shards,
        shard=args.shard,
        partition_batches=args.shards > 1,
    )
    initial = time.monotonic()
    for name, overrides in plan["trials"].items():
        if not set(overrides).issubset(
            {"lo", "hi", "ratio", "threshold", "enhance", "suppress", "rule"}
        ):
            raise ValueError("Changing the cache key requires a new lane")
        c = dict(cfg, **overrides)
        if c["rule"] not in ("add", "multiply") or not (
            0 <= c["lo"] < c["hi"] < len(engine.layers)
        ):
            raise ValueError(c)
        if not name.isidentifier():
            raise ValueError(name)
        out = args.out / name
        out.mkdir(exist_ok=True, parents=True)
        print("TRIAL", name, time.ctime(), flush=True)
        with torch.inference_mode():
            infer(a, task, c, root, out, engine)
        if args.shards > 1:
            (out / f"done.{args.shard}").touch()
            print("PART", name, args.shard, flush=True)
            continue
        m = json.loads((out / f"{key}_{task}_air.metrics.json").read_text())
        print(
            "RESULT",
            name,
            m["measured"],
            m["mae"],
            m["rows_with_injection"],
            round(time.monotonic() - initial, 1),
            flush=True,
        )
    print("LANE COMPLETE", args.lane, flush=True)


if __name__ == "__main__":
    main()
