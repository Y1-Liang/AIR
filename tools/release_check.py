"""Check links, public file inventory and benchmark configurations."""

import json
import math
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


llava = load("configs/best.json")
extra = load("additional/presets.json")
main = load("results/main.json")["results"]
appendix = load("results/appendix.json")
layers = {str(i) for i in range(16, 31, 2)}
expected = layers | {"coco", "aokvqa", "gqa", "mme", "mmbench"}
expected.update(f"{m}_{k}" for m in extra for k in ("chair", "mme", "mmbench"))
if set(main) != expected:
    raise ValueError("Incomplete main tables")
for name, record in main.items():
    model, task = record["model"], record["task"]
    preset = (llava if model == "llava" else extra[model])[task].copy()
    if name in layers:
        preset["layers"] = [int(name), 31]
    if preset != record["preset"]:
        raise ValueError(f"Preset mismatch for {name}")
    if (
        not 0
        <= record["rows_with_crop_injection"]
        <= record["triggered_rows"]
        <= record["n"]
    ):
        raise ValueError(f"Bad injection counts for {name}")
    if task == "mme":
        p = appendix["table10"][model]["air"]
        if not math.isclose(p[2], record["scores"][-1]) or not math.isclose(
            p[0], p[1] + p[2]
        ):
            raise ValueError(f"Inconsistent MME scores for {model}")
        if appendix["predictions"][f"table10/{model}/air"] != record["sha256"]:
            raise ValueError(f"Tables 3 and 10 use different predictions for {model}")
for table, groups in {
    "table8": ["llava", "qwen"],
    "table9": ["coco", "aokvqa", "gqa"],
    "table10": ["llava", "qwen", "glm"],
}.items():
    methods = {"air", "vanilla", "memvr"}
    if table != "table9":
        methods.update(["visaug", "vcd"])
    for group in groups:
        if set(appendix[table][group]) != methods:
            raise ValueError(f"Missing comparison in {table} {group}")
print("Verified the task presets and all three MME prediction identities.")
