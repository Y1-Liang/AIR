"""Recompute and rank complete, independent Table 1/3 runs. No GPU required."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from additional.experiment import ROOT, TASKS, TARGETS, inputs, reported_metrics
from evaluate import read, score

METHODS = ("air", "vanilla", "memvr", "visaug", "vcd")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def collect(folder, dest, verify_only=False, closest=False):
    base = json.loads(Path("additional/base.json").read_text())
    base["qwen"]["mme"].setdefault("template", "raw")
    entries = []
    for path in sorted(folder.glob("*/*.config.json")):
        cfg = json.loads(path.read_text())
        if cfg["action"] != "run":
            continue
        model, task = cfg["model"], cfg["task"]
        if (model, task) == ("qwen", "mme"):
            cfg.setdefault("template", "raw")
            if cfg["template"] not in ("raw", "list"):
                raise ValueError(f"Unknown Qwen template in {path}")
        if cfg["shards"] != 1:
            raise ValueError("Use complete single-shard runs for ranking")
        preset = {k: cfg[k] for k in base[model][task]}
        for method in cfg["methods"]:
            stem = f"{model}_{task}_{method}"
            f = path.parent / (stem + ".jsonl")
            logged = json.loads(f.with_suffix(".metrics.json").read_text())
            m = score(task, [f])
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            if [digest] != logged["sha256"] or any(
                (
                    not math.isclose(logged[k], v, rel_tol=1e-10, abs_tol=1e-10)
                    if isinstance(v, (float, int))
                    else logged[k] != v
                )
                for k, v in m.items()
            ):
                raise ValueError(f"Score or checksum changed: {f}")
            rows = sorted(read(f), key=lambda x: x["id"])
            if any(
                any(row[k] != v for k, v in q.items())
                for q, row in zip(inputs(task, cfg), rows)
            ):
                raise ValueError(f"Input mismatch: {f}")
            triggers = sum(r["triggers"] > 0 for r in rows)
            if triggers != logged["rows_with_injection"]:
                raise ValueError(f"Injection count changed: {f}")
            augmented = 0
            if method == "air":
                for r in rows:
                    patch = r["patch"]
                    if not r["triggers"]:
                        if patch is not None:
                            raise ValueError(f"Patch without injection: {f}")
                    elif cfg["rule"] == "paper":
                        dist = patch["distances"]
                        if (
                            len(dist) != 12
                            or not all(math.isfinite(d) for d in dist)
                            or patch["kept"]
                            != [i for i, d in enumerate(dist) if d <= 0.06]
                        ):
                            raise ValueError(f"Invalid OT selection: {f}")
                        augmented += bool(patch["kept"])
                    else:
                        if not isinstance(patch, int) or not 0 <= patch < 6:
                            raise ValueError(f"Invalid AIR patch index: {f}")
                        augmented += 1
            actual = reported_metrics(m, rows)
            target = TARGETS[model][task] if method == "air" else []
            err = (
                sum(abs(a - b) for a, b in zip(actual, target)) / len(target)
                if target
                else None
            )
            if task == "mmbench":
                # Early logs predate the discovery of the benchmark label revision.
                orig = m["circular_v10"] if "release1164" in logged else m["circular"]
                if not math.isclose(orig, logged["measured"][0], abs_tol=1e-8):
                    raise ValueError(f"Original MMBench metric mismatch: {f}")
                logged.update(m, measured=actual)
                if target:
                    logged.update(mae=err, delta=[actual[0] - target[0]])
            if target and not math.isclose(err, logged["mae"], abs_tol=1e-8):
                raise ValueError(f"Target mismatch: {f}")
            eligible = method != "air" or (augmented > 0 and cfg["ratio"] > 0)
            selection = "baseline" if not target else "min_mae"
            value = err
            if not closest and target:
                if (model, task) == ("qwen", "mme"):
                    selection = "max_hall_plus_cognition"
                    value = actual[0] + actual[-1]
                elif (model, task) == ("glm", "chair"):
                    selection = "min_chairs_plus_chairi"
                    value = sum(actual)
            run = f.parent.name
            row = dict(
                model=model,
                task=task,
                method=method,
                run=run,
                eligible=eligible,
                n=m["n"],
                injected=triggers,
                with_patch=augmented,
                circular_1176=m.get("circular", ""),
                mae=err if err is not None else "",
                selection=selection,
                selection_value=value if value is not None else "",
                actual=" / ".join(f"{x:.6f}" for x in actual),
                paper=" / ".join(str(x) for x in target),
                sha256=digest,
                **preset,
            )
            entries.append((row, f, preset, logged))
            print(run, stem, row["actual"], flush=True)

    def order(entry):
        row = entry[0]
        value = row["selection_value"] or 0
        if row["selection"] == "max_hall_plus_cognition":
            value = -value
        return (
            row["model"],
            row["task"],
            row["method"],
            not row["eligible"],
            value,
            row["run"],
        )

    entries.sort(key=order)
    if not entries:
        raise ValueError(f"No full runs in {folder}")
    if verify_only:
        print(f"Checked {len(entries)} complete runs.")
        return
    dest.mkdir(exist_ok=True, parents=True)
    presets = {key: {} for key in base}
    selected, summary = {}, {}
    for model in base:
        for task in TASKS:
            for method in METHODS:
                stem = f"{model}_{task}_{method}"
                matches = [
                    (r, f, c, m)
                    for r, f, c, m in entries
                    if f.stem == stem and r["eligible"]
                ]
                if not matches:
                    raise ValueError("No complete eligible run for " + stem)
                row, f, c, m = matches[0]
                if method == "air":
                    presets[model][task] = c
                elif c != base[model][task]:
                    raise ValueError("Baseline parameters differ from base.json")
                selected[stem] = row["run"]
                summary[stem] = dict(
                    m, run=row["run"], preset=c, with_patch=row["with_patch"]
                )
                shutil.copyfile(f, dest / f.name)
    dump(dest / "selected.json", selected)
    dump(dest / "summary.json", summary)
    dump(dest / "presets.json", presets)
    with (dest / "ranking.csv").open("w", encoding="utf8", newline="") as h:
        w = csv.DictWriter(
            h, fieldnames=list(dict.fromkeys(k for r, *_ in entries for k in r))
        )
        w.writeheader()
        w.writerows(r for r, *_ in entries)
    print(f"Checked {len(entries)} runs and selected {len(summary)} sets.")


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("search/extra/additional/runs"))
    p.add_argument("--out", type=Path, default=Path("search/extra/checked"))
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--closest",
        action="store_true",
        help="Select by absolute deviation from the paper for all tasks",
    )
    a = p.parse_args()
    collect(a.folder, a.out, a.verify_only, a.closest)
