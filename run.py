"""Run LLaVA inference or rescore predictions from an output directory."""

import argparse, hashlib, json, os, shlex, subprocess, sys
from datetime import datetime
from pathlib import Path
from evaluate import score
from benchmark_metrics import vector
from extended.controls import RANDOM_CONTROLS

ROOT = Path(__file__).resolve().parent
TASKS = ["chair", "coco", "aokvqa", "gqa", "mme", "mmbench"]
GROUPS = {"all": TASKS, "pope": TASKS[1:4], **{t: [t] for t in TASKS + ["wild"]}}


def verify_images(images, tasks):
    expected = {
        "chair": 500,
        "coco": 500,
        "aokvqa": 500,
        "gqa": 500,
        "mme": 1187,
        "mmbench": 1132,
        "wild": 24,
    }
    checked = {k: 0 for k in tasks}
    for line in Path("data/images.sha256").read_text(encoding="utf8").splitlines():
        h, name = line.split("  ", 1)
        key = name.split("/")[1 if name.startswith("pope/") else 0]
        if key not in checked:
            continue
        p = images / name
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing image {p}. Check --source in tools/setup_paths.py or set IMAGES."
            )
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise ValueError(f"Image checksum mismatch: {p}")
        checked[key] += 1
    if any(v != expected[k] for k, v in checked.items()):
        raise ValueError(f"Incomplete image manifest: {checked}")
    print("Verified images", checked, flush=True)


def cmd(task, cfg, model, images, out, tag, mode, limit=None):
    args = [
        sys.executable,
        "-u",
        "generate.py",
        "--task",
        task,
        "--model",
        str(model),
        "--images",
        str(images),
        "--out",
        str(out),
        "--tag",
        tag,
        "--layers",
        *map(str, cfg["layers"]),
    ]
    for key in (
        "ratio",
        "threshold",
        "enhance",
        "suppress",
        "max_tokens",
        "batch",
        "prefill",
        "vision",
        "persona",
    ):
        args += ["--" + key.replace("_", "-"), str(cfg[key])]
    args += ["--ot-tau", str(cfg.get("ot_tau", 0.06))]
    if cfg.get("include_last"):
        args.append("--include-last")
    if limit:
        args += ["--limit", str(limit)]
    args += ["--methods", mode]
    return args


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=list(GROUPS))
    p.add_argument("--preset", type=Path, default=Path("configs/llava.json"))
    p.add_argument("--ot-tau", type=float, help="Override the crop transport cutoff")
    p.add_argument(
        "--action",
        choices=["run", "score", "commands", "verify", "smoke"],
        default="run",
    )
    p.add_argument(
        "--model", type=Path, default=Path(os.getenv("MODEL", "models/llava-1.5-7b-hf"))
    )
    p.add_argument("--images", type=Path, default=Path(os.getenv("IMAGES", "images")))
    p.add_argument(
        "--out",
        type=Path,
        help="Use a new directory for new runs. Reuse a directory only to resume.",
    )
    p.add_argument(
        "--baseline", action="store_true", help="Run Vanilla instead of AIR."
    )
    p.add_argument("--max-tokens", type=int)
    p.add_argument(
        "--methods", nargs="+", choices=["air", "vanilla", "vcd", "memvr", "visaug"]
    )
    p.add_argument(
        "--control",
        choices=[
            "random",
            *RANDOM_CONTROLS,
            "average",
            "noise",
            "full",
            "ot_only",
            "reduced_only",
        ],
        help="Apply a visual control to the LLaVA AIR caption run",
    )
    a = p.parse_args()
    if a.control and (a.group != "chair" or a.baseline or a.methods not in (None, ["air"])):
        p.error("--control requires chair with AIR as the only method")
    if a.action == "score" and not a.out:
        p.error("Supply the original --out directory to rescore predictions")
    if a.max_tokens is not None and a.max_tokens < 1:
        p.error("--max-tokens must be positive")
    if a.methods and a.baseline:
        p.error("Use either --methods or --baseline")
    if a.ot_tau is not None and a.action == "score":
        p.error("Stored predictions cannot be rescored with a new OT threshold.")
    tasks = GROUPS[a.group]
    configs = json.loads(a.preset.read_text())
    out = a.out or Path("runs") / (
        a.group + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ.setdefault("OMP_NUM_THREADS", "3")
    if a.action in ["run", "verify", "smoke"]:
        if not (a.model / "config.json").is_file():
            p.error(
                f"Provide a local llava-hf/llava-1.5-7b-hf checkpoint via MODEL or --model. Tried {a.model}"
            )
        verify_images(a.images, tasks)
    if a.action == "verify":
        subprocess.run(
            [sys.executable, "download_model.py", "--model", str(a.model), "--check"],
            check=True,
        )
        return
    if a.action != "commands":
        out.mkdir(exist_ok=True, parents=True)
    summary = {}
    for task in tasks:
        cfg = configs[task].copy()
        if a.ot_tau is not None:
            cfg["ot_tau"] = a.ot_tau
        if not 0 <= cfg.get("ot_tau", 0.06) <= 2:
            p.error("OT threshold must be between 0 and 2")
        if a.max_tokens is not None:
            cfg["max_tokens"] = a.max_tokens
        methods = a.methods or ["vanilla" if a.baseline else cfg["method"]]
        mode = methods[0]
        tag = task + ("_smoke" if a.action == "smoke" else "")
        argv = cmd(
            task,
            cfg,
            a.model,
            a.images,
            out,
            tag,
            mode,
            2 if a.action == "smoke" else None,
        )
        argv += methods[1:]
        if a.control:
            argv += ["--control", a.control]
        if a.action == "commands":
            print(shlex.join(argv))
            continue
        if a.action != "score":
            print(shlex.join(argv), flush=True)
            subprocess.run(argv, check=True)
        for mode in methods:
            pred = out / f"{tag}_{mode}.jsonl"
            if a.action == "smoke":
                rows = [
                    json.loads(line)
                    for line in pred.read_text(encoding="utf8").splitlines()
                ]
                if len(rows) != 2 or any(not r["caption"] for r in rows):
                    raise ValueError("Smoke run failed")
                print(task, mode, "OK", rows[0]["caption"][:100])
                continue
            m = score(task, [pred])
            if task in TASKS:
                m["measured"] = vector(m)
            m["prediction_sha256"] = hashlib.sha256(pred.read_bytes()).hexdigest()
            m["method"] = mode
            summary[task if len(methods) == 1 else f"{task}_{mode}"] = m
            pred.with_suffix(".metrics.json").write_text(
                json.dumps(m, indent=2) + chr(10)
            )
            (out / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10))
            print(task, mode, json.dumps(m, ensure_ascii=False), flush=True)
    if a.action != "commands":
        print("Outputs", out.resolve())


if __name__ == "__main__":
    main()
