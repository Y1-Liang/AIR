"""Check links, public file inventory and benchmark configurations."""

import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paths = set(
    subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
)
paths.discard("")
for name in sorted(paths):
    p = root / name
    if (
        p.suffix in {".zip", ".tgz", ".safetensors", ".jsonl", ".jpg", ".log", ".bin"}
        or name.startswith(("search/", "runs/", "images/", "models/", "raw/"))
        or p.stat().st_size > 20_000_000
    ):
        raise ValueError(f"Review private or large file: {name}")
    if p.suffix == ".md":
        for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
            if "://" in link or link.startswith("#"):
                continue
            target = (p.parent / link.split("#")[0]).resolve().relative_to(root)
            if (
                target.as_posix() not in paths
                and (target / "README.md").as_posix() not in paths
            ):
                raise ValueError(f"Broken link in {name}: {link}")


def load(name):
    return json.loads((root / name).read_text(encoding="utf8"))


llava = load("configs/llava.json")
extra = load("additional/presets.json")
expected = {"chair", "coco", "aokvqa", "gqa", "mme", "mmbench"}
if not expected <= llava.keys() or not expected <= extra["qwen"].keys():
    raise ValueError("Incomplete evaluation presets")
if not {"chair", "mme", "mmbench"} <= extra["glm"].keys():
    raise ValueError("Incomplete GLM presets")
for name in paths:
    if name.startswith(("results/", "outputs/", "evidence/")) or Path(name).suffix in {
        ".npz",
        ".pdf",
        ".png",
        ".csv",
        ".gz",
        ".npy",
        ".jpeg",
        ".tex",
    }:
        raise ValueError(f"Generated artifact in source tree: {name}")
print("Checked tracked files, documentation links and model presets.")
