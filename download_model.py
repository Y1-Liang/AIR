"""Download the exact inference files, or verify a local copy with --check."""

import argparse, hashlib, json, subprocess, os
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--model", type=Path, default=Path(os.getenv("MODEL", "models/llava-1.5-7b-hf"))
)
p.add_argument(
    "--base",
    default="https://modelscope.cn/models/llava-hf/llava-1.5-7b-hf/resolve/master",
)
p.add_argument("--check", action="store_true")
a = p.parse_args()
if not a.check:
    a.model.mkdir(parents=True, exist_ok=True)
manifest = Path(__file__).resolve().parent / "configs/model.json"
for name, (size, expected) in json.loads(manifest.read_text()).items():
    f = a.model / name
    new = not f.exists() and not a.check
    path = f.with_suffix(f.suffix + ".part") if new else f
    if new and (not path.exists() or path.stat().st_size < size):
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--speed-time",
                "60",
                "--speed-limit",
                "1024",
                "-C",
                "-",
                "-o",
                str(path),
                a.base.rstrip("/") + "/" + name,
            ],
            check=True,
        )
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f"Missing file or wrong size: {path}")
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit(
            f"SHA-256 mismatch: {path}. Check the revision and download source."
        )
    if new:
        path.rename(f)
    print("Verified", name, flush=True)
