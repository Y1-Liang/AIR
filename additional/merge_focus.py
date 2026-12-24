"""Join whole-batch GLM CHAIR sweeps, verifying every part against the plan."""

import argparse
import json
import os
from pathlib import Path

from additional.experiment import ROOT, evaluate, inputs
from evaluate import read


def merge(plan, parts, out, shards, available=False):
    base = json.loads(Path("additional/base.json").read_text())["glm"]["chair"]
    if shards < 2 or plan["model"] != "glm":
        raise ValueError("Expected a sharded GLM sweep")
    for name, overrides in plan["trials"].items():
        source = parts / name
        dest = out / name
        if not all((source / f"done.{i}").exists() for i in range(shards)):
            if available:
                continue
            raise ValueError(f"Incomplete trial {name}")
        opts = {**base, **plan["settings"], **overrides}
        expected = inputs("chair", opts)
        common = None
        merged = []
        for i in range(shards):
            cfg = json.loads((source / f"glm_chair.part{i}.config.json").read_text())
            required = dict(
                opts,
                model="glm",
                task="chair",
                methods=["air"],
                action="run",
                shards=shards,
                partition="batch",
            )
            if cfg.pop("shard") != i or any(cfg[k] != v for k, v in required.items()):
                raise ValueError(f"Unexpected settings for {name} part {i}")
            if common is not None and cfg != common:
                raise ValueError("Inconsistent paths or parameters")
            common = cfg
            rows = read(source / f"glm_chair_air.part{i}.jsonl")
            ref = [q for q in expected if (q["id"] // opts["batch"]) % shards == i]
            if len(rows) != len(ref) or any(
                r[k] != v for q, r in zip(ref, rows) for k, v in q.items()
            ):
                raise ValueError(f"Input mismatch for {name} part {i}")
            merged.extend(rows)
        merged.sort(key=lambda r: r["id"])
        dest.mkdir(exist_ok=True, parents=True)
        config = dest / "glm_chair.config.json"
        pred = dest / "glm_chair_air.jsonl"
        metrics = pred.with_suffix(".metrics.json")
        canonical = dict(common, shard=0, shards=1, merged_from=shards)
        payload = "".join(json.dumps(r) + "\n" for r in merged).encode()
        if config.exists() and json.loads(config.read_text()) != canonical:
            raise ValueError(f"Conflicting configuration at {dest}")
        if pred.exists() and pred.read_bytes() != payload:
            raise ValueError(f"Conflicting output at {dest}")
        if not config.exists():
            config.write_text(json.dumps(canonical, indent=2) + "\n")
        if not pred.exists():
            pred.write_bytes(payload)
        if not metrics.exists():
            m = evaluate("glm", "chair", "air", [pred], metrics)
            print("MERGED", name, m["measured"], m["mae"], flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lane")
    p.add_argument("--plan", type=Path, default=Path("additional/refine.json"))
    p.add_argument("--parts", type=Path, default=Path("runs/parts"))
    p.add_argument("--out", type=Path, default=Path("runs/focused"))
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--available", action="store_true", help="Skip incomplete runs")
    a = p.parse_args()
    merge(json.loads(a.plan.read_text())[a.lane], a.parts, a.out, a.shards, a.available)
