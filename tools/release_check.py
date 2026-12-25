"""Check links, public file inventory and benchmark configurations."""

import hashlib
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
inputs = {
    "analysis/data/Figure1b.pdf": "03759369f191754ba73b19dba6f292fdea4af20259397d82f972f218e72e7b8b",
    "analysis/data/painting.jpeg": "84c5153ab512c5cd935877e7622d910f3594736327ddce01ac1c67d2c39b4746",
    "analysis/data/figure_b.npz": "30ce9d62f219571960ba9583328d9ad4bb471e4e4c78b057f9739c1a7d53ddd8",
}
for name, digest in inputs.items():
    if name not in paths or hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Missing or changed analysis input: {name}")
for name in paths - inputs.keys():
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
