"""Prepare the exact evaluation inputs from local benchmark downloads."""

from pathlib import Path
import argparse
import base64
import csv
import hashlib
import json
import os
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import verify_images

CHECKS = json.loads((ROOT / "configs/input-checks.json").read_text())
TASKS = ("chair", "coco", "aokvqa", "gqa", "mme", "mmbench", "wild")
SHORT = "\nAnswer the question using a single word or phrase."


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f if x.strip()]


def check(name, rows):
    expected = CHECKS[name]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if [len(rows), digest] != expected:
        raise ValueError(
            f"{name}: version or order mismatch ({len(rows)} rows, {digest}). "
            "See docs/DATA.md for the pinned source."
        )
    print(name, len(rows), "verified")


def save(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(
                f"Different existing file: {path}. Use a clean checkout."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(content)


def save_image(path, source, *, link=False):
    """Materialize one image without replacing a user-owned file.

    Hard links are useful when the raw benchmark and the checkout share a
    filesystem: they avoid a second copy of COCO/GQA.  Cross-device links are
    common (for example, a mounted dataset and a local checkout), so the
    operation falls back to the existing byte-checked writer with an explicit
    diagnostic.
    """

    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(source, path)
            return
        except OSError as exc:
            print(
                f"Cannot hard-link {source} -> {path} ({exc}); copying",
                file=sys.stderr,
            )
    save(path, source.read_bytes())


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def chair(src):
    names = Path("data/shuffled_img_files.txt").read_text().splitlines()
    ids = {int(Path(n).stem.split("_")[-1]) for n in names}
    if len(ids) != 500:
        raise ValueError("Expected 500 different CHAIR images")
    for name in ("instances_val2014", "captions_val2014"):
        p = src / "annotations" / (name + ".json")
        obj = json.loads(p.read_bytes())
        obj["images"] = [x for x in obj["images"] if x["id"] in ids]
        obj["annotations"] = [x for x in obj["annotations"] if x["image_id"] in ids]
        check(name, sorted(obj["annotations"], key=lambda x: x["id"]))
        save(Path("data/chair/subset") / p.name, json.dumps(obj).encode())


def pope(src, ds):
    order = (
        ("adversarial", "popular", "random")
        if ds == "coco"
        else ("adversarial", "random", "popular")
    )
    for split in order:
        for q in read(src / "pope" / ds / f"{ds}_pope_{split}.json"):
            row = dict(
                question_id=q["question_id"],
                image=ds + "/" + q["image"],
                text=q["text"].strip() + SHORT,
                label=q["label"],
            )
            if ds == "coco":
                yield dict(dataset=ds, split=split, **row)
            else:
                yield dict(row, dataset=ds, split=split)


def mme(src):
    def norm(s):
        return " ".join(
            s.replace("Please answer yes or no.", "").replace(SHORT.strip(), "").split()
        )

    root = src / "MME/MME_Benchmark_release_version"
    labels = {}
    for path in root.rglob("*.txt"):
        if path.name.startswith("."):
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            question, answer = line.strip().split("\t")
            key = path.relative_to(root).parts[0], path.stem, norm(question)
            labels[key] = answer.lower()
    for i, row in enumerate(read(src / "MME/llava_mme.jsonl")):
        p = Path(row["image"])
        yield dict(row, id=i, label=labels[p.parts[0], p.stem, norm(row["text"])])


def mmbench(src, images, text_only):
    from additional.mmbench_audit.release1164 import generate_metadata

    csv.field_size_limit(32 << 20)
    path = src / "mmbench_dev_20230712.tsv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
        "52d45f29876e56138d3d4feb169dc9a7323f6ed2ee3f439ae7e4af94192b3324"
    ):
        raise ValueError("Expected mmbench_dev_20230712.tsv with embedded images")
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            data = base64.b64decode(r["image"])
            image = hashlib.sha256(data).hexdigest() + ".jpg"
            if not text_only:
                save(images / "mmbench" / image, data)
            text = (
                r["hint"] + "\n" if r["hint"] not in ("", "nan", "None") else ""
            ) + r["question"]
            for opt in "ABCD":
                if not r[opt] or r[opt].lower() in ("nan", "none"):
                    break
                text += "\n" + opt + ". " + r[opt]
            text += "\nAnswer with the option's letter from the given choices directly."
            yield dict(
                question_id=int(r["index"]), image=image, label=r["answer"], text=text
            )
    # ``generate_metadata`` historically writes its output in place.  Generate
    # into a temporary directory first so a repeated preparation cannot
    # silently replace a metadata file supplied by a previous run.
    with TemporaryDirectory(prefix="air-mmbench-") as tmp:
        temp = Path(tmp)
        generate_metadata.main(src, temp / "metadata.tsv", temp / "provenance.txt")
        save(generate_metadata.OUTPUT, (temp / "metadata.tsv").read_bytes())


def images_for(task, src, images, *, link_images=False):
    for line in Path("data/images.sha256").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        p = Path(name)
        if (p.parts[1] if p.parts[0] == "pope" else p.parts[0]) != task:
            continue
        target = images / name
        if target.is_file() or task == "mmbench":
            continue
        if task in ("chair", "coco", "aokvqa"):
            source = src / "val2014" / p.name
        elif task == "gqa":
            source = src / "gqa" / p.name
        elif task == "wild":
            source = src / "wild/images" / p.name
        else:
            source = src / "MME/MME_Benchmark_release_version" / p.relative_to("mme")
        if link_images:
            # MMBench images are decoded from the TSV and have no source path
            # to link.  Other tasks use the original benchmark file.
            if digest_file(source) != digest:
                raise ValueError(f"Image mismatch: {source}")
            save_image(target, source, link=True)
        else:
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Image mismatch: {source}")
            save(target, data)
    verify_images(images, [task])


def prepare_tasks(tasks, src, images, *, text_only=False, link_images=False):
    """Prepare a selected task set from one raw benchmark root.

    This function is intentionally usable by ``setup_paths.py`` as well as
    the command-line entry point.  All output paths stay under the checkout,
    while ``images`` may be an external directory.
    """

    os.chdir(ROOT)
    src = Path(src).resolve()
    images = Path(images).resolve()
    for task in tasks:
        if task == "chair":
            chair(src)
        else:
            if task == "mme":
                rows = list(mme(src))
            elif task == "mmbench":
                rows = list(mmbench(src, images, text_only))
            elif task == "wild":
                rows = read(src / "wild/questions.jsonl")
            else:
                rows = list(pope(src, task))
            check(task, rows)
            save(
                Path("data") / (task + ".jsonl"),
                "".join(json.dumps(x) + "\n" for x in rows).encode(),
            )
        if not text_only:
            images_for(task, src, images, link_images=link_images)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tasks", nargs="+", choices=(*TASKS, "all"))
    p.add_argument("--source", type=Path, default=Path("raw"))
    p.add_argument(
        "--images", type=Path, default=Path(os.environ.get("IMAGES", "images"))
    )
    p.add_argument(
        "--text-only", action="store_true", help="Skip image copying and checks"
    )
    p.add_argument(
        "--link-images",
        action="store_true",
        help="Hard-link raw images when possible, falling back to a checked copy",
    )
    a = p.parse_args()
    src, images = a.source.resolve(), a.images.resolve()
    tasks = TASKS if "all" in a.tasks else a.tasks
    prepare_tasks(
        tasks,
        src,
        images,
        text_only=a.text_only,
        link_images=a.link_images,
    )


if __name__ == "__main__":
    main()
