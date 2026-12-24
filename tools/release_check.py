"""Check links, public file inventory and the selected full-run records."""
import csv
import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paths = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0"))
paths.discard("")
for name in sorted(paths):
    p = root / name
    if (p.suffix in {".zip", ".tgz", ".safetensors", ".jsonl", ".jpg", ".log", ".bin"}
            or name.startswith(("search/", "runs/", "images/", "models/", "raw/"))
            or p.stat().st_size > 20_000_000):
        raise ValueError(f"Review private or large file: {name}")
    if p.suffix == ".md":
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if "://" in link or link.startswith("#"):
                continue
            target = (p.parent / link.split("#")[0]).resolve().relative_to(root)
            if target.as_posix() not in paths and (target / "README.md").as_posix() not in paths:
                raise ValueError(f"Broken link in {name}: {link}")

for sub, count in (("evidence", 66), ("additional/evidence", 242)):
    d = root / sub
    with (d / "ranking.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != count:
        raise ValueError(f"Wrong candidate count in {d}")
    choices = json.loads((d / "selected.json").read_text())
    for task, selected in choices.items():
        if sub == "evidence":
            matches = [r for r in rows if r["task"] == task and r["run"] == selected + "_" + r["method"]]
        else:
            matches = [r for r in rows if r["run"] == selected and
                       "_".join(r[k] for k in ("model", "task", "method")) == task
                       and r["eligible"] == "True"]
        if len(matches) != 1:
            raise ValueError(f"Selection mismatch for {task} {selected}")
print(f"Checked {len(paths)} public files, documentation links and selected runs.")
