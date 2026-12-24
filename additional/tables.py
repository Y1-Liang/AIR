"""Combine scores for display only. No inference or preset selection reads this report."""

import argparse
import csv
import json
import os
from pathlib import Path

from additional.experiment import ROOT
from evaluate import read, evaluator
from scoring.score_chair import coco_bleu
from additional.mmbench_audit.release1164.evaluate_release1164 import historical

MODELS = {"qwen": "Qwen-VL-Chat", "glm": "glm-4v-9b"}
METHODS = {
    "vanilla": "Vanilla",
    "vcd": "VCD",
    "memvr": "MemVR",
    "visaug": "VAF",
    "air": "AIR",
}
COLUMNS = {
    "chair": [
        ("CHAIRs", "CHAIRs", "paper_chairs"),
        ("CHAIRi", "CHAIRi", "paper_chairi"),
    ],
    "mme": [
        (k, "mme_" + k, "paper_mme_" + k)
        for k in ("hall", "existence", "count", "position", "color", "cognition")
    ],
    "mmbench": [("circular", "mmbench_circular", "paper_mmbench_circular")],
}


def report(folder, history):
    # Published summary scores suffice when the optional archive is absent.
    v10 = (historical() if (ROOT / "additional/history/answers.zip").is_file()
           else json.loads((ROOT / "additional/mmbench_audit/release1164/archive_scores.json").read_text()))
    summary = json.loads((folder / "summary.json").read_text())
    refs = evaluator(Path("data")).references
    with Path("additional/history/bleu_probe.csv").open(encoding="utf-8-sig",newline="") as f:
        proxy = {
            (r["model"], r["method"]): float(r["score"])
            for r in csv.DictReader(f)
            if r["tokenization"] == "ws_case"
            and r["family"] == "coco_corpus"
            and r["order"] == "avg1-4"
        }
    with history.open(encoding="utf-8-sig",newline="") as f:
        archived = list(csv.DictReader(f))
    records = []
    lines = [
        "# 表 1 与表 3 复算对照",
        "",
        "每格依次为 **论文 / 独立推理 / 历史回答重评**。独立推理中的 VAF* 使用仅修改注意力的近似实现。MMBench 采用 20230712 提示、v1.0 英文开发集的 1,164 组编号与标签。CSV 同时列出旧版 1,176 组结果。",
        "",
        "BLEU† 一列首项是论文值，后两项采用按空白切分、保留大小写的 COCO 语料级 BLEU-1 至 BLEU-4 均值。它是近似口径，未用于选参。CSV 另列小写 PTB 分词的四阶分数。",
        "",
    ]
    for key, model in MODELS.items():
        lines.extend(
            [
                "## " + model,
                "",
                "|方法|CHAIRs ↓|CHAIRi ↓|BLEU† ↑|Hall ↑|存在|计数|位置|颜色|认知 ↑|MMBench ↑|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method, label in METHODS.items():
            cells = [label + ("*" if method == "visaug" else "")]
            for task, cols in COLUMNS.items():
                rec = summary[f"{key}_{task}_{method}"]
                (hist,) = [
                    r
                    for r in archived
                    if r["model"] == model
                    and r["task"] == task
                    and r["method"] == label
                    and r[cols[0][-1]]
                    and r["status"].startswith("scored")
                ]
                base = dict(
                    model=model,
                    task=task,
                    method=method,
                    paper_method=label,
                    run=rec["run"],
                    source_file=hist["source_file"],
                    n=rec["n"],
                )
                for field, old, target in cols:
                    p, v, h = float(hist[target]), rec[field], float(hist[old])
                    if task == "mmbench":
                        records.append(
                            dict(**base, metric="circular_1176", rerun=v, history=h)
                        )
                        field = "circular_v10_1164"
                        base["n"] = rec["release1164"]["rows"]
                        v = rec["circular_v10"]
                        h = v10[Path(hist["source_file"]).stem]["circular"]
                    records.append(
                        dict(
                            **base,
                            metric=field,
                            paper=p,
                            rerun=v,
                            history=h,
                            delta=v - p,
                        )
                    )
                    cells.append(f"{p:.1f} / {v:.2f} / {h:.2f}")
                if task == "chair":
                    rows = read(folder / f"{key}_chair_{method}.jsonl")
                    pairs = [
                        (r["caption"].split(), [s.split() for s in refs[r["image_id"]]])
                        for r in rows
                    ]
                    bleu = 25 * sum(coco_bleu(pairs))
                    prior = proxy[(model, label)]
                    cells.append(f"{hist['paper_bleu']} / {bleu:.2f} / {prior:.2f}")
                    records.append(
                        dict(
                            **base,
                            metric="BLEU_ws_case_mean_proxy",
                            rerun=bleu,
                            history=prior,
                        )
                    )
                    records.append(
                        dict(**base, metric="BLEU_paper", paper=hist["paper_bleu"])
                    )
                    for i in range(1, 5):
                        k = f"Bleu_{i}"
                        records.append(
                            dict(**base, metric=k, rerun=rec[k], history=hist[k])
                        )
            lines.append("|" + "|".join(cells) + "|")
        lines.append("")
    with (folder / "tables.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    (folder / "tables.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf8")


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("additional/evidence"))
    p.add_argument(
        "--history",
        type=Path,
        default=Path("additional/history/results/historical_scores.csv"),
    )
    a = p.parse_args()
    report(a.folder, a.history)
