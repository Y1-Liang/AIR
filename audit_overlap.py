"""Optional local cross-check, historical answers are never used for generation."""

from pathlib import Path
import argparse
from evaluate import read


def audit(folder, base):
    for prefix, ds, file in [
        ("legacy26", "chair", "ours_26_31"),
        ("last", "chair", "ours_26_31"),
        ("near", "chair", "ours_26_31"),
        ("legacyaok", "aokvqa", "ours_20_31"),
        ("legacygqa", "gqa", "ours_20_31"),
        ("legacyco", "coco", "ours_st10_end21"),
        ("legacymme", "mme", "ours"),
        ("legacymb", "mmbench", "llava-v1.5-7b_ours_24"),
        ("mme18", "mme", "ours"),
    ]:
        if ds == "chair":
            a = read(base / "chair/answers/llava-v1.5-7b" / (file + ".jsonl"))
            d = {q["image_id"]: q["caption"] for q in a}
            key = lambda q: q["image_id"]
        elif ds == "mme":
            a = read(base / "MME/answers/llava-v1.5-7b" / (file + ".jsonl"))
            d = {(q["question_id"], q["prompt"]): q["text"] for q in a}
            key = lambda q: (q["question_id"], q["text"])
        elif ds == "mmbench":
            a = read(base / "mmbench/answers/mmbench_dev_20230712" / (file + ".jsonl"))
            d = {q["question_id"]: q["text"] for q in a}
            key = lambda q: q["question_id"]
        else:
            a = read(
                base
                / "pope"
                / ("" if ds == "coco" else ds)
                / "answers/llava-v1.5-7b"
                / (file + ".jsonl")
            )
            ref = read(Path("data") / (ds + ".jsonl"))
            ref = sorted(
                enumerate(ref),
                key=lambda v: ["adversarial", "popular", "random"].index(v[1]["split"]),
            )
            assert len(a) == len(ref) == 9000 and all(
                q["prompt"].splitlines()[0].strip().replace("imange", "image")
                == r["text"].splitlines()[0].strip().replace("imange", "image")
                for q, (_, r) in zip(a, ref)
            )
            d = {i: q["text"] for q, (i, r) in zip(a, ref)}
            key = lambda q: q["id"]
        for f in sorted(folder.glob(prefix + "*.jsonl")):
            x = read(f)
            diff = sum(q["caption"] != d[key(q)] for q in x)
            print(
                f.name,
                len(x),
                "different",
                diff,
                "agreement",
                round(100 * (1 - diff / len(x)), 2),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("search/runs"))
    p.add_argument(
        "--archive", type=Path, required=True, help="Original evaluation directory"
    )
    a = p.parse_args()
    audit(a.folder, a.archive)
