"""Strict, offline scoring for complete AIR prediction sets."""

from pathlib import Path
import collections, json, statistics, functools, argparse


def read(f):
    return [
        json.loads(l)
        for l in Path(f).read_text(encoding="utf8").splitlines()
        if l.strip()
    ]


def mme(qs):
    cats = collections.defaultdict(lambda: collections.defaultdict(list))
    for q in qs:
        s = q["caption"].strip().lower()[:4]
        ans = "yes" if "yes" in s else "no" if "no" in s else "other"
        cats[q["category"]][q["question_id"]].append(ans == q["label"])
    res = {}
    for c, groups in cats.items():
        assert all(len(v) == 2 for v in groups.values())
        res[c] = 100 * statistics.mean(
            sum(pair) / 2 + int(all(pair)) for pair in groups.values()
        )
    hall = sum(res[k] for k in "existence count position color".split())
    cog = sum(
        res[k]
        for k in "commonsense_reasoning numerical_calculation text_translation code_reasoning".split()
    )
    return dict(hall=hall, cognition=cog, perception=sum(res.values()) - cog, **res)


def mb(qs):
    groups = collections.defaultdict(list)
    for q in qs:
        groups[q["question_id"] % 1000000].append(
            q["caption"].strip().upper() == q["label"]
        )
    assert len(groups) == 1176
    return dict(
        circular=100 * statistics.mean(all(v) for v in groups.values()),
        correct_groups=sum(all(v) for v in groups.values()),
        groups=len(groups),
        row_acc=100 * statistics.mean(t for v in groups.values() for t in v),
        nonletter=sum(q["caption"].strip().upper() not in list("ABCD") for q in qs),
    )


def pope(qs):
    cnt = collections.Counter()
    for q in qs:
        assert q["label"] in ("yes", "no")
        ans = (
            "no"
            if set(q["caption"].split(".")[0].replace(",", "").split(" "))
            & {"No", "no", "not"}
            else "yes"
        )
        cnt["T" if q["label"] == ans else "F", "P" if ans == "yes" else "N"] += 1
    tp, fp, tn, fn = [cnt[tuple(k)] for k in ["TP", "FP", "TN", "FN"]]
    return dict(
        n=len(qs),
        accuracy=100 * (tp + tn) / len(qs),
        f1=200 * tp / (2 * tp + fp + fn),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


@functools.lru_cache(None)
def evaluator(data):
    from scoring.score_chair import ChairEvaluator

    e = ChairEvaluator(data / "chair/subset")
    e.caption_to_words = functools.lru_cache(30000)(e.caption_to_words)
    return e


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score(task, files, data=Path("data"), details=None):
    x = sorted([q for f in files for q in read(f)], key=lambda q: q["id"])
    n = {"chair": 500, "mme": 2374, "mmbench": 4377, "wild": 60}.get(task, 9000)
    check(
        [r["id"] for r in x] == list(range(n)),
        f"{task}: expected IDs 0..{n-1} exactly once, read {len(x)} rows",
    )
    check(all(isinstance(q["caption"], str) for q in x), "Non-text prediction")
    ret = dict(task=task, n=n)
    if task == "chair":
        check(all(q["caption"].strip() for q in x), "Empty CHAIR caption")
        names = (data / "shuffled_img_files.txt").read_text().splitlines()
        check(len(set(names)) == len(names) == n, "Invalid image list")
        for r, name in zip(x, names):
            check(
                r["image_id"] == int(Path(name).stem.split("_")[-1])
                and Path(r["image"]).name == name,
                "Mismatched CHAIR image",
            )
        result = evaluator(data).evaluate(x)
        if details:
            details.parent.mkdir(parents=True, exist_ok=True)
            details.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        ret.update({k: 100 * v for k, v in result["overall_metrics"].items()})
        ret["hallucinated_captions"] = sum(
            s["metrics"]["CHAIRs"] for s in result["sentences"]
        )
        return ret
    src = read(data / (task + ".jsonl"))
    check(len(src) == n, "Unexpected source row count")
    ispope = task in ("coco", "aokvqa", "gqa")
    for r, s in zip(x, src):
        suffix = " Please just answer yes or no." if ispope else ""
        check(
            r["text"] == s["text"] + suffix
            and r["image"] == ("pope" if ispope else task) + "/" + s["image"],
            "Mismatched prompt or image at " + str(r["id"]),
        )
        for k in ["question_id", "label", "split", "dataset", "category"]:
            if k in s:
                check(r.get(k) == s[k], "Invalid " + k + " at " + str(r["id"]))
    if ispope:
        for split in ["random", "popular", "adversarial"]:
            items = [q for q in x if q["split"] == split]
            check(
                collections.Counter(q["label"] for q in items)
                == {"yes": 1500, "no": 1500},
                "Bad label counts",
            )
            ret[split] = pope(items)
        for k in ["accuracy", "f1"]:
            ret[k] = statistics.mean(
                ret[s][k] for s in ["random", "popular", "adversarial"]
            )
    elif task == "mme":
        ret.update(mme(x))
    elif task == "mmbench":
        ret.update(mb(x))
    else:
        ret["status"] = "answers only, external judge required"
    return ret


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--task",
        required=True,
        choices=["chair", "coco", "aokvqa", "gqa", "mme", "mmbench", "wild"],
    )
    p.add_argument("--pred", nargs="+", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--details", type=Path)
    a = p.parse_args()
    out = score(a.task, a.pred, a.data, a.details)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(json.dumps(out, ensure_ascii=False))
