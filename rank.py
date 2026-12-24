"""Rank full runs only. A row is a single globally fixed parameter setting."""

from pathlib import Path
import json, csv, argparse
from evaluate import score

TARGETS = {
    "chair": [18.4, 5.7],
    "coco": [89, 88.2, 87.1, 86.4, 83.9, 83.6],
    "aokvqa": [89.2, 88.9, 84.4, 84.7, 78, 79.7],
    "gqa": [89.7, 89.5, 83, 83.8, 80.4, 81.7],
    "mme": [638.3, 190, 155, 123.3, 170, 372.5],
    "mmbench": [64.7],
}


def vector(m):
    t = m["task"]
    if t == "chair":
        return [m["CHAIRs"], m["CHAIRi"]]
    if t == "mme":
        return [
            m[k]
            for k in ["hall", "existence", "count", "position", "color", "cognition"]
        ]
    if t == "mmbench":
        return [m["circular"]]
    return [
        m[s][k]
        for s in ["random", "popular", "adversarial"]
        for k in ["accuracy", "f1"]
    ]


def rank(folder, out, data):
    rows = []
    for path in sorted(folder.glob("*.config.json")):
        cfg = json.loads(path.read_text())
        t = cfg["task"]
        if t == "pope":
            t = Path(cfg["source"]).stem
        if t not in TARGETS:
            continue
        for method in cfg["methods"]:
            f = folder / (cfg["tag"] + "_" + method + ".jsonl")
            if not f.exists():
                continue
            n = {"chair": 500, "mme": 2374, "mmbench": 4377}.get(t, 9000)
            if sum(1 for _ in f.open(encoding="utf8")) != n:
                print("skipped partial", f.name, flush=True)
                continue
            metrics = f.with_suffix(".metrics.json")
            if metrics.exists() and metrics.stat().st_mtime > f.stat().st_mtime:
                m = json.loads(metrics.read_text())
            else:
                m = score(t, [f], data)
                metrics.write_text(json.dumps(m, indent=2))
            assert m["n"] == n
            y = vector(m)
            err = sum(abs(x - p) for x, p in zip(y, TARGETS[t])) / len(y)
            row = dict(
                task=t,
                run=f.stem,
                method=method,
                lo=cfg["layers"][0],
                hi=cfg["layers"][1],
                ratio=cfg["ratio"],
                threshold=cfg["threshold"],
                enhance=cfg["enhance"],
                suppress=cfg["suppress"],
                vision=cfg.get("vision", "sdpa"),
                prefill=cfg.get("prefill", "causal"),
                last=cfg["include_last"],
                batch=cfg["batch"],
                cap=cfg["settings"][-1],
                n=n,
                mae=round(err, 6),
                actual=" / ".join(f"{v:.4f}" for v in y),
            )
            print(f.stem, round(err, 4), row["actual"], flush=True)
            rows.append(row)
    rows.sort(key=lambda r: (r["task"], r["mae"], r["run"]))
    if rows:
        with out.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("runs"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("ranking.csv"))
    a = p.parse_args()
    rank(a.folder, a.out, a.data)
