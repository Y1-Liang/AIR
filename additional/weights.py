"""Fetch pinned, unquantized checkpoints. Files are verified before inference."""

import argparse, concurrent.futures as cf, hashlib, json, os, subprocess, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = {"qwen": "Qwen/Qwen-VL-Chat", "glm": "ZhipuAI/glm-4v-9b"}


def manifest(key):
    return json.loads((BASE / (MODELS[key].split("/")[1] + ".json")).read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(key, root, code_only=False):
    for file, (size, h) in manifest(key).items():
        if code_only and size > 100_000_000:
            continue
        p = root / file
        if not p.is_file() or p.stat().st_size != size or digest(p) != h:
            raise ValueError(f"Incorrect or missing checkpoint file {p}")


def fetch(root, key, workers):
    model = MODELS[key]
    paths = manifest(key)
    root.mkdir(parents=True, exist_ok=True)

    def one(name):
        size, h = paths[name]
        path = root / name
        if path.exists():
            if path.stat().st_size == size and digest(path) == h:
                print("Verified", path, flush=True)
                return
            raise ValueError(f"Existing file differs from manifest: {path}")
        part = root / (name + ".part")
        url = f"https://modelscope.cn/models/{model}/resolve/master/{name}"
        for retry in range(24):
            off = part.stat().st_size if part.is_file() else 0
            if off == size:
                break
            r = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "20",
                    "--speed-time",
                    "60",
                    "--speed-limit",
                    "8192",
                    "--retry",
                    "2",
                    "-C",
                    "-",
                    "-o",
                    str(part),
                    url,
                ]
            )
            if r.returncode == 0:
                break
            time.sleep(min(retry + 1, 15))
        if part.stat().st_size != size or digest(part) != h:
            raise ValueError(f"Invalid transfer {part}")
        part.rename(path)
        print("Downloaded", path, flush=True)

    with cf.ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, sorted(paths, key=lambda k: paths[k][0])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen", "glm", "both"])
    p.add_argument("--root", type=Path, default=Path(os.getenv("AIR_MODELS", "models")))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for key in MODELS if a.model == "both" else [a.model]:
        root = a.root / MODELS[key].split("/")[1]
        if a.check:
            verify(key, root)
        else:
            fetch(root, key, a.workers)
        print("Verified", key, flush=True)
