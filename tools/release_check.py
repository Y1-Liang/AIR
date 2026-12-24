"""Check links, public file inventory and benchmark configurations."""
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

def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))


llava = load("configs/best.json")
extra = load("additional/presets.json")
scores = load("additional/evidence/summary.json")
for task, record in load("evidence/summary.json").items():
    if task not in llava or record["task"] != task:
        raise ValueError(f"Missing or inconsistent LLaVA settings for {task}")
for model in ("qwen", "glm"):
    for task in ("chair", "mme", "mmbench"):
        key = f"{model}_{task}_air"
        if extra[model][task] != scores[key]["preset"]:
            raise ValueError(f"Configuration mismatch for {key}")
print(f"Checked {len(paths)} public files, documentation links and benchmark configurations.")
