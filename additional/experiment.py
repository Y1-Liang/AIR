"""Table 1 and 3 reproduction on the original Qwen-VL-Chat and GLM-4V-9B."""

import argparse, collections, csv, gc, hashlib, json, os, time, shlex
from datetime import datetime
from pathlib import Path
from additional.weights import MODELS, verify
from evaluate import score, read
from run import verify_images
from rank import vector
from additional.mmbench_audit.release1164.evaluate_release1164 import evaluate_rows

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["chair", "mme", "mmbench"]
TARGETS = {
    "qwen": {
        "chair": [18.6, 5.9],
        "mme": [636.7, 185, 145, 126.7, 180, 352.1],
        "mmbench": [60.0],
    },
    "glm": {
        "chair": [11.6, 5.3],
        "mme": [703.3, 200, 173.3, 151.7, 178.3, 479.6],
        "mmbench": [81.3],
    },
}


def inputs(task, c):
    if task == "chair":
        return [
            dict(
                id=i,
                image="chair/val2014/" + name,
                image_id=int(Path(name).stem.split("_")[-1]),
                text=c["prompt"],
            )
            for i, name in enumerate(
                Path("data/shuffled_img_files.txt").read_text().splitlines()
            )
        ]
    return [
        dict(x, id=i, image=task + "/" + x["image"])
        for i, x in enumerate(read("data/" + task + ".jsonl"))
    ]


def reported_metrics(m, rows):
    if m["task"] == "mmbench":
        m["release1164"] = evaluate_rows(rows)
        m["circular_v10"] = m["release1164"]["circular"]
        return [m["circular_v10"]]
    return vector(m)


def evaluate(model, task, method, files, output):
    m = score(task, files)
    rows = [r for p in files for r in read(p)]
    m["model"] = model
    m["method"] = method
    m["measured"] = reported_metrics(m, rows)
    if method == "air":
        m["paper"] = TARGETS[model][task]
        m["delta"] = [x - y for x, y in zip(m["measured"], m["paper"])]
        m["mae"] = sum(abs(x) for x in m["delta"]) / len(m["delta"])
    m["sha256"] = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    m["rows_with_injection"] = sum(q["triggers"] > 0 for q in rows)
    m["first_step_layers"] = dict(
        collections.Counter(r["first_injection"] for r in rows)
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(m, indent=2) + "\n", encoding="utf8")
    print("SCORE", model, task, method, json.dumps(m), flush=True)
    return m


def infer(a, task, c, root, out, engine):
    from PIL import Image
    import torch

    rows = inputs(task, c)
    if a.action == "smoke":
        rows = rows[:2]
    grouped = collections.defaultdict(list)
    for q in rows:
        grouped[q["image"]].append(q)
    # Focused sweeps distribute entire mini-batches so the original batch
    # shapes and image order are identical to a single-device run.
    stride = c["batch"] if getattr(a, "partition_batches", False) else 1
    paths = [p for i, p in enumerate(grouped) if (i // stride) % a.shards == a.shard]
    t0 = time.monotonic()
    suffix = "" if a.shards == 1 else ".part" + str(a.shard)
    files = {m: out / f"{a.model}_{task}_{m}{suffix}.jsonl" for m in a.methods}
    config = out / f"{a.model}_{task}{suffix}.config.json"
    conf = dict(
        c,
        model=a.model,
        task=task,
        root=str(root),
        images=str(a.images),
        shard=a.shard,
        shards=a.shards,
        methods=a.methods,
        action=a.action,
    )
    if getattr(a, "partition_batches", False):
        conf["partition"] = "batch"
    if config.exists():
        previous = json.loads(config.read_text())
        if a.model == "qwen" and task == "mme" and "template" in conf:
            previous.setdefault("template", "raw")
        if previous != conf:
            raise ValueError("Refusing to mix configurations. Pick another --out.")
    elif any(p.exists() for p in files.values()):
        raise ValueError("Untracked predictions exist")
    config.write_text(json.dumps(conf, indent=2) + "\n")
    print("CONFIG", json.dumps(conf), flush=True)
    done = {
        m: {r["id"] for r in read(p)} if p.exists() else set() for m, p in files.items()
    }
    for offset in range(0, len(paths), c["batch"]):
        part = paths[offset : offset + c["batch"]]
        if all(q["id"] in done[m] for m in files for p in part for q in grouped[p]):
            continue
        images = {p: Image.open(a.images / p).convert("RGB") for p in part}
        engine.prepare(images)
        buckets = collections.defaultdict(list)
        for p in part:
            for q in grouped[p]:
                if a.model == "qwen" and task == "mme":
                    tok = engine.prompt(q["text"], c.get("template", "raw"))
                else:
                    tok = engine.prompt(q["text"])
                buckets[len(tok)].append((p, tok, q))
        for bucket in buckets.values():
            for j in range(0, len(bucket), c["batch"]):
                block = bucket[j : j + c["batch"]]
                names, tokens, qs = zip(*block)
                for method, pred in files.items():
                    if all(q["id"] in done[method] for q in qs):
                        continue
                    result = engine.generate(names, tokens, dict(c, method=method))
                    with pred.open("a", encoding="utf8") as f:
                        for q, r in zip(qs, result):
                            if q["id"] not in done[method]:
                                print(json.dumps(dict(q, **r)), file=f)
                                done[method].add(q["id"])
        print(
            "PROGRESS",
            task,
            offset + len(part),
            len(paths),
            {m: len(t) for m, t in done.items()},
            round(time.monotonic() - t0, 1),
            round(torch.cuda.max_memory_allocated() / 2**30, 1),
            flush=True,
        )
    expect = {q["id"] for p in paths for q in grouped[p]}
    if any(x != expect for x in done.values()):
        raise ValueError("Inconsistent prediction IDs")
    if a.action == "smoke":
        for m, f in files.items():
            ex = read(f)
            if not ex or not all(r["caption"] for r in ex):
                raise ValueError(f"Smoke failed: {m}")
            print(
                "SMOKE", m, [(r["caption"][:80], r["triggers"]) for r in ex], flush=True
            )
    elif a.shards == 1:
        for m, f in files.items():
            evaluate(a.model, task, m, [f], f.with_suffix(".metrics.json"))
    print("COMPLETE", a.model, task, flush=True)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=list(MODELS))
    p.add_argument("task", choices=TASKS + ["all"])
    p.add_argument(
        "--action",
        choices=["run", "commands", "verify", "smoke", "score", "merge"],
        default="run",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["air", "vanilla", "memvr", "visaug", "vcd"],
        default=["air"],
    )
    p.add_argument(
        "--models", type=Path, default=Path(os.getenv("AIR_MODELS", "models"))
    )
    p.add_argument("--images", type=Path, default=Path(os.getenv("IMAGES", "images")))
    p.add_argument("--preset", type=Path, default=Path("additional/presets.json"))
    p.add_argument(
        "--candidate", help="AIR run name from additional/evidence/ranking.csv"
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--layers", type=int, nargs=2)
    for k in ["ratio", "threshold", "enhance", "suppress"]:
        p.add_argument("--" + k, type=float)
    for k in ["batch", "vision-batch", "cap"]:
        p.add_argument("--" + k, type=int)
    p.add_argument("--rule", choices=["add", "multiply", "paper"])
    p.add_argument("--dtype", choices=["bfloat16", "float16"])
    p.add_argument("--prompt")
    p.add_argument("--template", choices=["raw", "list"], help="Qwen MME image prefix")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--partition-batches", action="store_true",
        help="Assign complete mini-batches to shards, preserving single-GPU grouping",
    )
    a = p.parse_args()
    if a.template and (a.model != "qwen" or a.task not in ("mme", "all")):
        p.error("--template only applies to Qwen MME")
    if a.shards < 1 or not 0 <= a.shard < a.shards:
        p.error("Invalid shard")
    if a.action == "merge" and not a.out:
        p.error("Set --out to the directory containing the parts")
    tasks = TASKS if a.task == "all" else [a.task]
    root = (a.models / MODELS[a.model].split("/")[1]).resolve()
    out = a.out or Path("runs") / (
        "extra-" + a.model + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    if a.action not in ["verify", "commands"]:
        out.mkdir(exist_ok=True, parents=True)
    print("Outputs", out, flush=True)
    presets = json.loads(a.preset.read_text(encoding="utf8"))[a.model]
    if a.model == "qwen":
        presets["mme"].setdefault("template", "raw")
    if a.candidate:
        if a.task == "all" or a.methods != ["air"] or a.action in ("score", "merge"):
            p.error(
                "Use --candidate for a single AIR task with run, commands, smoke or verify"
            )
        with Path("additional/evidence/ranking.csv").open(encoding="utf8") as f:
            matches = [
                r
                for r in csv.DictReader(f)
                if r["run"] == a.candidate
                and r["model"] == a.model
                and r["task"] == a.task
                and r["method"] == "air"
            ]
        if len(matches) != 1:
            p.error("Unknown or ambiguous candidate")
        presets[a.task] = {
            k: type(v)(matches[0][k] if k != "template" else matches[0].get(k, "raw"))
            for k, v in presets[a.task].items()
        }
    if a.action in ["verify", "smoke", "run"]:
        verify_images(a.images, tasks)
        verify(a.model, root)
        if a.action == "verify":
            print("Verified", root)
            return
    engine = None
    summary = {}
    for t in tasks:
        c = presets[t].copy()
        if a.layers:
            c["lo"], c["hi"] = a.layers
        for key in list(c):
            v = getattr(a, key, None)
            if v is not None:
                c[key] = v
        if (
            not 0 <= c["lo"] < c["hi"] <= (31 if a.model == "qwen" else 39)
            or min(c["batch"], c["vision_batch"], c["cap"]) < 1
        ):
            p.error("Invalid parameters")
        if (
            c["rule"] == "paper"
            and "visaug" in a.methods
            and a.action not in ("score", "merge")
        ):
            p.error(
                "The paper selection variant has no attention bias. For visaug use --preset additional/base.json"
            )
        if a.action == "commands":
            cmd = [
                "bash",
                "extra.sh",
                a.model,
                t,
                "--layers",
                str(c["lo"]),
                str(c["hi"]),
            ]
            for k, v in c.items():
                if k not in ("lo", "hi"):
                    cmd.extend(["--" + k.replace("_", "-"), str(v)])
            cmd += [
                "--models",
                str(a.models),
                "--images",
                str(a.images),
                "--out",
                str(out),
                "--shards",
                str(a.shards),
                "--shard",
                str(a.shard),
                "--methods",
                *a.methods,
            ]
            if a.partition_batches:
                cmd.append("--partition-batches")
            print(shlex.join(cmd))
        elif a.action in ("score", "merge"):
            for m in a.methods:
                name = f"{a.model}_{t}_{m}"
                if a.action == "merge":
                    files = [out / (name + f".part{i}.jsonl") for i in range(a.shards)]
                    confs = [
                        json.loads(
                            (out / f"{a.model}_{t}.part{i}.config.json").read_text()
                        )
                        for i in range(a.shards)
                    ]
                    for i, conf in enumerate(confs):
                        if (
                            conf.pop("shard") != i
                            or conf["shards"] != a.shards
                            or conf["action"] != "run"
                            or m not in conf["methods"]
                            or conf != confs[0]
                        ):
                            raise ValueError("Inconsistent shards")
                    rows = sorted(
                        [row for f in files for row in read(f)], key=lambda r: r["id"]
                    )
                    score(t, files)
                    f = out / (name + ".jsonl")
                    f.write_text(
                        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
                    )
                else:
                    f = Path("additional/evidence") / (name + ".jsonl")
                summary[name] = evaluate(
                    a.model, t, m, [f], out / (name + ".metrics.json")
                )
        else:
            import torch
            from additional.backend import Engine

            if engine is not None and str(engine.dtype) != "torch." + c["dtype"]:
                del engine
                gc.collect()
                torch.cuda.empty_cache()
                engine = None
            if engine is None:
                engine = Engine(a.model, root, c["dtype"], c["vision_batch"])
            engine.vision_batch = c["vision_batch"]
            with torch.inference_mode():
                infer(a, t, c, root, out, engine)
            if a.action == "run" and a.shards == 1:
                for m in a.methods:
                    name = f"{a.model}_{t}_{m}"
                    summary[name] = json.loads(
                        (out / (name + ".metrics.json")).read_text()
                    )
        if summary:
            (out / (a.model + "_" + a.task + ".summary.json")).write_text(
                json.dumps(summary, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
