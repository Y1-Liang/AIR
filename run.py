"""Run independent inference + scoring or re-score a supplied evidence set."""

import argparse, csv, hashlib, json, os, shlex, subprocess, sys
from datetime import datetime
from pathlib import Path
from evaluate import score
from rank import TARGETS, vector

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
                f"Missing image {p}. Extract AIR-images.zip here or set IMAGES."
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
    p.add_argument("--preset", type=Path, default=Path("configs/best.json"))
    p.add_argument(
        "--candidate",
        help="Re-run a single trial by its run name in evidence/ranking.csv",
    )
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
    a = p.parse_args()
    tasks = GROUPS[a.group]
    configs = json.loads(a.preset.read_text())
    if a.candidate:
        if a.baseline or a.action == "score" or len(tasks) != 1:
            p.error("--candidate requires a single task and fresh AIR inference")
        with Path("evidence/ranking.csv").open(encoding="utf8") as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["task"] == a.group and r["run"] == a.candidate
            ]
        if len(rows) != 1:
            p.error("Unknown candidate for this task")
        r = rows[0]
        configs[a.group].update(
            layers=[int(r["lo"]), int(r["hi"])],
            method=r["method"],
            batch=int(r["batch"]),
            max_tokens=int(r["cap"]),
            prefill=r["prefill"],
            vision=r["vision"],
            include_last=r["last"] == "True",
            **{k: float(r[k]) for k in ("threshold", "ratio", "enhance", "suppress")},
        )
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
        if out.resolve() == (ROOT / "evidence").resolve():
            p.error("Use a separate output directory.")
        out.mkdir(exist_ok=True, parents=True)
    summary = {}
    for task in tasks:
        cfg = configs[task]
        mode = "vanilla" if a.baseline else cfg["method"]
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
        if a.action == "commands":
            print(shlex.join(argv))
            print(
                shlex.join(
                    [
                        sys.executable,
                        "evaluate.py",
                        "--task",
                        task,
                        "--pred",
                        str(out / f"{tag}_{mode}.jsonl"),
                        "--output",
                        str(out / f"{tag}_{mode}.metrics.json"),
                    ]
                )
            )
            continue
        if a.action == "score":
            if a.baseline or a.preset != Path("configs/best.json"):
                p.error("Evidence scoring uses the fixed best.json runs only.")
            pred = Path("evidence") / f"{task}.jsonl"
        else:
            print(shlex.join(argv), flush=True)
            subprocess.run(argv, check=True)
            pred = out / f"{tag}_{mode}.jsonl"
        if a.action == "smoke":
            rows = [
                json.loads(line)
                for line in pred.read_text(encoding="utf8").splitlines()
            ]
            if len(rows) != 2 or any(not r["caption"] for r in rows):
                raise ValueError("Smoke run failed")
            print(task, "OK", rows[0]["caption"][:100])
            continue
        m = score(
            task,
            [pred],
            details=out / "chair_details.json" if task == "chair" else None,
        )
        if task in TARGETS and not a.baseline:
            m["paper_AIR"] = TARGETS[task]
            m["measured"] = vector(m)
            m["delta"] = [
                round(v - u, 6) for v, u in zip(m["measured"], m["paper_AIR"])
            ]
        m["prediction_sha256"] = hashlib.sha256(pred.read_bytes()).hexdigest()
        summary[task] = m
        (out / f"{tag}_{mode}.metrics.json").write_text(json.dumps(m, indent=2) + "\n")
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(task, json.dumps(m, ensure_ascii=False), flush=True)
    if a.action != "commands":
        print("Outputs", out.resolve())


if __name__ == "__main__":
    main()
