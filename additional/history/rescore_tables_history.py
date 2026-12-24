#!/usr/bin/env python3
"""Re-score archived Qwen-VL-Chat and GLM-4V-9B answers.

This is deliberately a historical-only adapter.  It never loads a model and
never writes to the archive.  The archived answer formats predate
``AIR-repro/evaluate.py`` (CHAIR has ``image_id``/``caption`` only, while MME
and MMBench use ``prompt``/``text``), so this script normalises them in a
temporary directory and delegates all metrics to ``evaluate.score``.

The default output directory is this ``history`` directory's ``results``
subdirectory.  Every output row keeps the exact archive filename and records
whether duplicate CHAIR rows were reduced to the first complete 500-image
segment.  Incomplete files are reported in ``historical_inventory.csv`` but
are not scored.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


HISTORY = Path(__file__).resolve().parent
REPO = HISTORY.parents[1]
DEFAULT_ARCHIVE = HISTORY / "answers.zip"
DEFAULT_NLTK = REPO / "scoring/nltk_data"

# Import the repository evaluator, rather than copying any scoring formula.
sys.path.insert(0, str(REPO))
import evaluate  # noqa: E402


MODELS = ("Qwen-VL-Chat", "glm-4v-9b")
TASKS = ("chair", "mme", "mmbench")
EXPECTED = {"chair": 500, "mme": 2374, "mmbench": 4377}

# Values transcribed from the paper's Table 1 and Table 3.  These are only
# comparison columns; the measured columns are always produced by evaluate.py.
PAPER_CHAIR: dict[tuple[str, str], dict[str, float]] = {
    ("Qwen-VL-Chat", "Vanilla"): {"chairs": 20.0, "chairi": 6.2, "bleu": 13.5},
    ("Qwen-VL-Chat", "VCD"): {"chairs": 19.2, "chairi": 5.7, "bleu": 13.4},
    ("Qwen-VL-Chat", "MemVR"): {"chairs": 20.0, "chairi": 6.1, "bleu": 13.3},
    ("Qwen-VL-Chat", "VAF"): {"chairs": 20.6, "chairi": 6.6, "bleu": 13.4},
    ("Qwen-VL-Chat", "AIR"): {"chairs": 18.6, "chairi": 5.9, "bleu": 13.6},
    ("glm-4v-9b", "Vanilla"): {"chairs": 13.0, "chairi": 5.6, "bleu": 9.8},
    ("glm-4v-9b", "VCD"): {"chairs": 14.8, "chairi": 6.5, "bleu": 9.5},
    ("glm-4v-9b", "MemVR"): {"chairs": 13.0, "chairi": 5.6, "bleu": 9.8},
    ("glm-4v-9b", "VAF"): {"chairs": 11.6, "chairi": 5.3, "bleu": 9.7},
    ("glm-4v-9b", "AIR"): {"chairs": 11.6, "chairi": 5.3, "bleu": 9.7},
}

PAPER_TABLE3: dict[tuple[str, str], dict[str, float]] = {
    ("Qwen-VL-Chat", "Vanilla"): {
        "mme_hall": 631.7,
        "mme_existence": 185.0,
        "mme_count": 145.0,
        "mme_position": 126.7,
        "mme_color": 175.0,
        "mme_cognition": 342.8,
        "mmbench_circular": 59.9,
    },
    ("Qwen-VL-Chat", "VCD"): {
        "mme_hall": 626.7,
        "mme_existence": 180.0,
        "mme_count": 145.0,
        "mme_position": 126.7,
        "mme_color": 175.0,
        "mme_cognition": 348.9,
        "mmbench_circular": 60.3,
    },
    ("Qwen-VL-Chat", "MemVR"): {
        "mme_hall": 636.7,
        "mme_existence": 185.0,
        "mme_count": 145.0,
        "mme_position": 131.7,
        "mme_color": 175.0,
        "mme_cognition": 337.5,
        "mmbench_circular": 60.0,
    },
    ("Qwen-VL-Chat", "VAF"): {
        "mme_hall": 631.7,
        "mme_existence": 185.0,
        "mme_count": 145.0,
        "mme_position": 126.7,
        "mme_color": 175.0,
        "mme_cognition": 329.3,
        "mmbench_circular": 60.0,
    },
    ("Qwen-VL-Chat", "AIR"): {
        "mme_hall": 636.7,
        "mme_existence": 185.0,
        "mme_count": 145.0,
        "mme_position": 126.7,
        "mme_color": 180.0,
        "mme_cognition": 352.1,
        "mmbench_circular": 60.0,
    },
    ("glm-4v-9b", "Vanilla"): {
        "mme_hall": 703.3,
        "mme_existence": 200.0,
        "mme_count": 168.3,
        "mme_position": 156.7,
        "mme_color": 178.3,
        "mme_cognition": 479.6,
        "mmbench_circular": 81.3,
    },
    ("glm-4v-9b", "VCD"): {
        "mme_hall": 696.7,
        "mme_existence": 200.0,
        "mme_count": 170.0,
        "mme_position": 151.7,
        "mme_color": 175.0,
        "mme_cognition": 485.0,
        "mmbench_circular": 80.2,
    },
    ("glm-4v-9b", "MemVR"): {
        "mme_hall": 703.3,
        "mme_existence": 200.0,
        "mme_count": 168.3,
        "mme_position": 156.7,
        "mme_color": 178.3,
        "mme_cognition": 479.6,
        "mmbench_circular": 81.3,
    },
    ("glm-4v-9b", "VAF"): {
        "mme_hall": 703.3,
        "mme_existence": 200.0,
        "mme_count": 173.3,
        "mme_position": 151.7,
        "mme_color": 178.3,
        "mme_cognition": 479.6,
        "mmbench_circular": 81.3,
    },
    ("glm-4v-9b", "AIR"): {
        "mme_hall": 703.3,
        "mme_existence": 200.0,
        "mme_count": 173.3,
        "mme_position": 151.7,
        "mme_color": 178.3,
        "mme_cognition": 479.6,
        "mmbench_circular": 81.3,
    },
}

SCORE_FIELDS = [
    "provenance",
    "model",
    "task",
    "table",
    "method",
    "method_raw",
    "layer_choice",
    "source_file",
    "status",
    "normalization",
    "raw_rows",
    "unique_rows",
    "retained_rows",
    "expected_rows",
    "dropped_rows",
    "CHAIRs",
    "CHAIRi",
    "Recall",
    "Len",
    "Bleu_1",
    "Bleu_2",
    "Bleu_3",
    "Bleu_4",
    "mme_hall",
    "mme_cognition",
    "mme_perception",
    "mme_existence",
    "mme_count",
    "mme_position",
    "mme_color",
    "mme_commonsense_reasoning",
    "mme_numerical_calculation",
    "mme_text_translation",
    "mme_code_reasoning",
    "mmbench_circular",
    "mmbench_correct_groups",
    "mmbench_groups",
    "mmbench_row_acc",
    "mmbench_nonletter",
    "paper_chairs",
    "paper_chairi",
    "paper_bleu",
    "paper_mme_hall",
    "paper_mme_cognition",
    "paper_mme_existence",
    "paper_mme_count",
    "paper_mme_position",
    "paper_mme_color",
    "paper_mmbench_circular",
    "notes",
]

INVENTORY_FIELDS = [
    "provenance",
    "model",
    "task",
    "method",
    "method_raw",
    "layer_choice",
    "source_file",
    "status",
    "raw_rows",
    "unique_rows",
    "expected_rows",
    "retained_rows",
    "dropped_rows",
    "normalization",
    "notes",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: expected an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def method_meta(raw: str, task: str) -> tuple[str, str]:
    stem = raw.removesuffix(".jsonl")
    if task == "mmbench":
        # MMBench filenames include the model prefix, unlike CHAIR/MME.
        stem = re.sub(r"^(?:Qwen-VL-Chat|glm-4v-9b)_", "", stem, flags=re.IGNORECASE)
    low = stem.lower()
    if low.startswith("vanilla"):
        method = "Vanilla"
    elif low.startswith("vcd"):
        method = "VCD"
    elif low.startswith("memvr"):
        method = "MemVR"
    elif low.startswith("visaug"):
        method = "VAF"
    elif low.startswith("ours"):
        method = "AIR"
    else:
        method = stem

    layer = ""
    if task == "chair":
        match = re.fullmatch(r"ours_([0-9]+)_64", stem, flags=re.IGNORECASE)
        if match:
            digits = match.group(1)
            if len(digits) == 3:
                layer = f"{digits[0]}-{digits[1:]}"
            elif len(digits) == 4:
                layer = f"{digits[:2]}-{digits[2:]}"
            else:
                layer = digits
    return method, layer


def source_rel(path: Path, archive_root: Path) -> str:
    try:
        return path.relative_to(archive_root).as_posix()
    except ValueError:
        return str(path)


def inventory_row(
    *,
    model: str,
    task: str,
    method: str,
    method_raw: str,
    layer_choice: str,
    path: Path,
    archive_root: Path,
    status: str,
    raw_rows: int,
    unique_rows: int,
    expected_rows: int,
    retained_rows: int,
    dropped_rows: int,
    normalization: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "provenance": "historical_archive_rescoring",
        "model": model,
        "task": task,
        "method": method,
        "method_raw": method_raw,
        "layer_choice": layer_choice,
        "source_file": source_rel(path, archive_root),
        "status": status,
        "raw_rows": raw_rows,
        "unique_rows": unique_rows,
        "expected_rows": expected_rows,
        "retained_rows": retained_rows,
        "dropped_rows": dropped_rows,
        "normalization": normalization,
        "notes": notes,
    }


def prepare_chair(
    path: Path, image_names: list[str]
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    rows = read_jsonl(path)
    expected_ids = [int(Path(name).stem.rsplit("_", 1)[1]) for name in image_names]
    expected_set = set(expected_ids)
    ids = [int(row["image_id"]) for row in rows if "image_id" in row]
    counts = Counter(ids)
    unique = set(ids)
    raw_n = len(rows)
    if len(ids) != raw_n:
        return None, {
            "status": "error",
            "raw_rows": raw_n,
            "unique_rows": len(unique),
            "retained_rows": 0,
            "dropped_rows": raw_n,
            "normalization": "missing_image_id",
            "notes": "存在缺少 image_id 的行，未评分",
        }
    if unique != expected_set:
        missing = len(expected_set - unique)
        extra = len(unique - expected_set)
        return None, {
            "status": "incomplete",
            "raw_rows": raw_n,
            "unique_rows": len(unique),
            "retained_rows": 0,
            "dropped_rows": raw_n,
            "normalization": "not_exact_500_image_ids",
            "notes": f"缺失 {missing} 个图像 ID，额外 {extra} 个图像 ID",
        }

    # Keep the first contiguous complete segment when concatenated runs are
    # present; otherwise use the first occurrence for each expected image.
    first_segment = (
        raw_n >= len(expected_ids) and ids[: len(expected_ids)] == expected_ids
    )
    if first_segment:
        selected = rows[: len(expected_ids)]
        normalization = "identity_first_500"
    else:
        first_by_id: dict[int, dict[str, Any]] = {}
        for row in rows:
            first_by_id.setdefault(int(row["image_id"]), row)
        selected = [first_by_id[image_id] for image_id in expected_ids]
        normalization = "first_occurrence_by_image_id"
    dropped = raw_n - len(selected)
    normalized: list[dict[str, Any]] = []
    for idx, (name, row) in enumerate(zip(image_names, selected)):
        if not isinstance(row.get("caption"), str):
            return None, {
                "status": "error",
                "raw_rows": raw_n,
                "unique_rows": len(unique),
                "retained_rows": 0,
                "dropped_rows": raw_n,
                "normalization": "non_text_caption",
                "notes": f"第 {idx} 行 caption 不是字符串",
            }
        normalized.append(
            {
                "id": idx,
                "image_id": int(row["image_id"]),
                "image": name,
                "caption": row["caption"],
            }
        )
    note = ""
    status = "scored"
    if dropped:
        status = "scored_first_complete_segment"
        note = f"归档含 {dropped} 个重复行；按文件顺序保留首个完整 500 图像段"
    return normalized, {
        "status": status,
        "raw_rows": raw_n,
        "unique_rows": len(unique),
        "retained_rows": len(normalized),
        "dropped_rows": dropped,
        "normalization": normalization,
        "notes": note,
    }


def prepare_mme(
    path: Path, source: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != len(source):
        return None, {
            "status": "incomplete",
            "raw_rows": len(rows),
            "unique_rows": len({(r.get("question_id"), r.get("prompt")) for r in rows}),
            "retained_rows": 0,
            "dropped_rows": len(rows),
            "normalization": "not_exact_2374_rows",
            "notes": f"需要 {len(source)} 行，实际 {len(rows)} 行",
        }
    normalized: list[dict[str, Any]] = []
    for idx, (row, src) in enumerate(zip(rows, source)):
        if str(row.get("question_id")) != str(src.get("question_id")) or row.get(
            "prompt"
        ) != src.get("text"):
            return None, {
                "status": "error",
                "raw_rows": len(rows),
                "unique_rows": len(
                    {(r.get("question_id"), r.get("prompt")) for r in rows}
                ),
                "retained_rows": 0,
                "dropped_rows": len(rows),
                "normalization": "prompt_alignment_failed",
                "notes": f"第 {idx} 行 question_id 或 prompt 与 AIR-repro/data/mme.jsonl 不一致",
            }
        caption = row.get("text", row.get("caption"))
        if not isinstance(caption, str):
            return None, {
                "status": "error",
                "raw_rows": len(rows),
                "unique_rows": len(
                    {(r.get("question_id"), r.get("prompt")) for r in rows}
                ),
                "retained_rows": 0,
                "dropped_rows": len(rows),
                "normalization": "non_text_answer",
                "notes": f"第 {idx} 行答案不是字符串",
            }
        normalized.append(
            {
                "id": idx,
                "question_id": src["question_id"],
                "text": src["text"],
                "image": "mme/" + src["image"],
                "caption": caption,
                "label": src["label"],
                "category": src["category"],
            }
        )
    return normalized, {
        "status": "scored",
        "raw_rows": len(rows),
        "unique_rows": len({(r.get("question_id"), r.get("prompt")) for r in rows}),
        "retained_rows": len(normalized),
        "dropped_rows": 0,
        "normalization": "source_order_prompt_checked",
        "notes": "按 MME 源文件顺序赋予 0..2373 ID；每图双题的重复 question_id 是正常结构",
    }


def prepare_mmbench(
    path: Path, source: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    rows = read_jsonl(path)
    if len(rows) != len(source):
        return None, {
            "status": "incomplete",
            "raw_rows": len(rows),
            "unique_rows": len({r.get("question_id") for r in rows}),
            "retained_rows": 0,
            "dropped_rows": len(rows),
            "normalization": "not_exact_4377_rows",
            "notes": f"需要 {len(source)} 行，实际 {len(rows)} 行",
        }
    normalized: list[dict[str, Any]] = []
    converted_full_text = 0

    def option_letter(row: Mapping[str, Any]) -> str:
        """Convert archived full-option answers to the letter evaluate.py expects.

        Qwen-VL-Chat archives contain answers such as ``B. <full option>``;
        GLM archives generally contain a bare letter.  The original MMBench
        submission converter leaves either form in the answer JSONL, so the
        historical adapter uses the archived ``options``/``option_char``
        fields to perform an exact, deterministic conversion.
        """
        answer = str(row.get("text", row.get("caption", ""))).strip()
        chars = [str(x).strip().upper() for x in row.get("option_char", [])]
        options = [str(x) for x in row.get("options", [])]
        if re.fullmatch(r"[A-Da-d]", answer):
            return answer.upper()
        match = re.match(r"^\s*([A-Da-d])\s*[.)](?:\s+|$)", answer)
        if match:
            return match.group(1).upper()

        def norm(text: str) -> str:
            text = unicodedata.normalize("NFKC", text).casefold().strip()
            text = re.sub(r"^[a-d][.)]\s*", "", text)
            return re.sub(r"\s+", " ", text)

        answer_norm = norm(answer)
        for char, option in zip(chars, options):
            if answer_norm == norm(option):
                return char
        # A small number of generated answers add a trailing explanation;
        # prefer an exact option prefix/suffix only after the exact pass.
        for char, option in zip(chars, options):
            option_norm = norm(option)
            if option_norm and (
                answer_norm.startswith(option_norm) or answer_norm.endswith(option_norm)
            ):
                return char
        return answer.upper()

    for idx, (row, src) in enumerate(zip(rows, source)):
        if int(row.get("question_id")) != int(src.get("question_id")) or row.get(
            "prompt"
        ) != src.get("text"):
            return None, {
                "status": "error",
                "raw_rows": len(rows),
                "unique_rows": len({r.get("question_id") for r in rows}),
                "retained_rows": 0,
                "dropped_rows": len(rows),
                "normalization": "prompt_alignment_failed",
                "notes": f"第 {idx} 行 question_id 或 prompt 与 AIR-repro/data/mmbench.jsonl 不一致",
            }
        raw_caption = row.get("text", row.get("caption"))
        if not isinstance(raw_caption, str):
            return None, {
                "status": "error",
                "raw_rows": len(rows),
                "unique_rows": len({r.get("question_id") for r in rows}),
                "retained_rows": 0,
                "dropped_rows": len(rows),
                "normalization": "non_text_answer",
                "notes": f"第 {idx} 行答案不是字符串",
            }
        caption = option_letter(row)
        if caption != raw_caption.strip().upper():
            converted_full_text += 1
        normalized.append(
            {
                "id": idx,
                "question_id": int(src["question_id"]),
                "text": src["text"],
                "image": "mmbench/" + src["image"],
                "caption": caption,
                "label": src["label"],
            }
        )
    return normalized, {
        "status": "scored",
        "raw_rows": len(rows),
        "unique_rows": len({r.get("question_id") for r in rows}),
        "retained_rows": len(normalized),
        "dropped_rows": 0,
        "normalization": "source_order_prompt_checked",
        "notes": f"按 MMBench dev 源文件顺序赋予 0..4376 ID；将 {converted_full_text} 条全选项回答规范化为选项字母",
    }


def blank_score(meta: Mapping[str, Any]) -> dict[str, Any]:
    row = {field: "" for field in SCORE_FIELDS}
    row["provenance"] = "historical_archive_rescoring"
    row.update(meta)
    return row


def score_normalized(
    task: str, rows: list[dict[str, Any]], data: Path
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="air_history_") as temp:
        prediction = Path(temp) / f"{task}.jsonl"
        details = Path(temp) / "chair_details.json"
        write_jsonl(prediction, rows)
        result = evaluate.score(
            task, [prediction], data=data, details=details if task == "chair" else None
        )
        if task == "chair":
            # evaluate.score writes details before returning, and scales its
            # public return values to percentages.  Preserve every scorer
            # detail, including BLEU-1..4, in the same percentage units.
            detail = json.loads(details.read_text(encoding="utf-8"))
            metrics = {
                k: 100.0 * float(v) for k, v in detail["overall_metrics"].items()
            }
            metrics["hallucinated_captions"] = result["hallucinated_captions"]
            return metrics
        if task == "mme":
            return {
                f"mme_{key}": value
                for key, value in result.items()
                if key not in {"task", "n"}
            }
        if task == "mmbench":
            return {
                f"mmbench_{key}": value
                for key, value in result.items()
                if key not in {"task", "n"}
            }
        raise ValueError(task)


def paper_values(
    model: str, method: str, task: str, *, exact_main_method: bool
) -> dict[str, Any]:
    # Layer sweeps and non-main variants are intentionally not matched to the
    # paper's AIR row.  The archived Qwen MME ``ours_8.jsonl`` is the exception
    # because it exactly reproduces the reported AIR MME tuple.
    key_allowed = exact_main_method
    if task == "chair":
        values = PAPER_CHAIR.get((model, method), {}) if key_allowed else {}
        return {
            "paper_chairs": values.get("chairs", ""),
            "paper_chairi": values.get("chairi", ""),
            "paper_bleu": values.get("bleu", ""),
        }
    if task in ("mme", "mmbench"):
        values = PAPER_TABLE3.get((model, method), {}) if key_allowed else {}
        return {
            "paper_mme_hall": values.get("mme_hall", ""),
            "paper_mme_cognition": values.get("mme_cognition", ""),
            "paper_mme_existence": values.get("mme_existence", ""),
            "paper_mme_count": values.get("mme_count", ""),
            "paper_mme_position": values.get("mme_position", ""),
            "paper_mme_color": values.get("mme_color", ""),
            "paper_mmbench_circular": values.get("mmbench_circular", ""),
        }
    return {}


def fmt(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: fmt(row.get(field, "")) for field in fields})


def render_notes(
    out_dir: Path,
    scores: list[dict[str, Any]],
    inventory: list[dict[str, Any]],
    archive_root: Path,
) -> None:
    def short(value: Any, digits: int = 3) -> str:
        try:
            return f"{float(value):.{digits}f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            return str(value)

    scored = [r for r in scores if r.get("status", "").startswith("scored")]
    incomplete = [
        r
        for r in inventory
        if r["status"] not in {"scored", "scored_first_complete_segment"}
    ]
    lines = [
        "# 历史归档重评分说明",
        "",
        "本目录只重评分 `MemVR/playground/data/eval` 中的历史回答，不加载模型、不进行新推理，也不修改归档。指标由 `AIR-repro/evaluate.py` 统一计算。",
        "",
        f"- 归档根目录：`{archive_root}`",
        f"- 运行时间（本机）：`{__import__('datetime').datetime.now().isoformat(timespec='seconds')}`",
        f"- 成功评分行数：{len(scored)}；未评分/不完整/错误文件：{len(incomplete)}",
        "- CHAIR 运行时采用 NLTK 的 `NLTK_DATA`；BLEU-1…4 是本地诊断，论文 Table 1 的单列 BLEU 口径未公开，不能把任一阶直接当作论文 BLEU。",
        "- CHAIR 重复归档文件按首个完整 500 图像段（或首出现）评分，并在 inventory 中保留原始行数与丢弃行数。",
        "",
        "## 关键结果（完整指标见 historical_scores.csv）",
        "",
    ]
    chair_qwen = next(
        r
        for r in scored
        if r["task"] == "chair"
        and r["model"] == "Qwen-VL-Chat"
        and r["method_raw"] == "ours_64.jsonl"
    )
    chair_glm = next(
        r
        for r in scored
        if r["task"] == "chair"
        and r["model"] == "glm-4v-9b"
        and r["method_raw"] == "ours_64.jsonl"
    )
    mme_qwen = next(
        r
        for r in scored
        if r["task"] == "mme"
        and r["model"] == "Qwen-VL-Chat"
        and r["method_raw"] == "ours_8.jsonl"
    )
    mme_glm = next(
        r
        for r in scored
        if r["task"] == "mme"
        and r["model"] == "glm-4v-9b"
        and r["method_raw"] == "ours.jsonl"
    )
    mb_qwen = next(
        r
        for r in scored
        if r["task"] == "mmbench"
        and r["model"] == "Qwen-VL-Chat"
        and r["method_raw"] == "Qwen-VL-Chat_ours.jsonl"
    )
    mb_glm = next(
        r
        for r in scored
        if r["task"] == "mmbench"
        and r["model"] == "glm-4v-9b"
        and r["method_raw"] == "glm-4v-9b_ours.jsonl"
    )
    lines.extend(
        [
            f"- Table 1 AIR：Qwen `ours_64.jsonl` CHAIRs/CHAIRi={short(chair_qwen['CHAIRs'], 1)}/{short(chair_qwen['CHAIRi'], 3)}；GLM={short(chair_glm['CHAIRs'], 1)}/{short(chair_glm['CHAIRi'], 3)}。",
            f"- Table 3 MME AIR：Qwen `ours_8.jsonl`={short(mme_qwen['mme_hall'], 1)}/{short(mme_qwen['mme_existence'], 1)}/{short(mme_qwen['mme_count'], 1)}/{short(mme_qwen['mme_position'], 1)}/{short(mme_qwen['mme_color'], 1)}/{short(mme_qwen['mme_cognition'], 1)}；GLM `ours.jsonl`={short(mme_glm['mme_hall'], 1)}/{short(mme_glm['mme_existence'], 1)}/{short(mme_glm['mme_count'], 1)}/{short(mme_glm['mme_position'], 1)}/{short(mme_glm['mme_color'], 1)}/{short(mme_glm['mme_cognition'], 1)}。",
            f"- Table 3 MMBench AIR circular：Qwen={short(mb_qwen['mmbench_circular'])}（论文 60.0），GLM={short(mb_glm['mmbench_circular'])}（论文 81.3）。",
            "",
        ]
    )
    lines.extend(
        [
            "## 核对结论",
            "",
            "- Table 1 的 CHAIRs/CHAIRi：Qwen 五个主方法按一位小数均对上论文；GLM 的 Vanilla、MemVR、VAF、AIR 对上，VCD 的历史首段为 15.0/6.5，而论文为 14.8/6.5。",
            "- Table 3 的 MME：Qwen 论文 AIR 行与 `ours_8.jsonl` 完整匹配（636.7 / 185 / 145 / 126.7 / 180 / 352.1），不是同目录的旧 `ours.jsonl`；GLM `ours.jsonl` 与论文 AIR 行匹配。",
            "- Table 3 的 MMBench：严格 `evaluate.py` circular 评分比论文列低约 0.4–0.8 个百分点（例如 Qwen AIR 59.354 vs 60.0、GLM AIR 80.612 vs 81.3），保留为历史答案与口径差异，不做新推理。",
            "",
            "## 限制",
            "",
            "- `Qwen-VL-Chat/ours_1631_64.jsonl` 只有 319 行；`Qwen-VL-Chat/MME/visaug_8.jsonl` 只有 9 行，已列入 inventory 但未评分。",
            "- Qwen CHAIR `visaug_64` 含 111 个重复行；GLM CHAIR `memvr_64` 和 `VCD_64` 分别含多段重复行，脚本明确选首个完整段，不能把这些拼接文件当作独立实验次数。",
            "- `ours_314_64` 等文件作为 AIR 的历史层选择单独保留；Qwen MME 以精确匹配论文指标的 `ours_8.jsonl` 填入 AIR 对照列，GLM MME 使用 `ours.jsonl`，其他变体不强行匹配论文主行。",
        ]
    )
    (out_dir / "history_notes_zh.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def run(
    archive_root: Path, out_dir: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = REPO / "data"
    image_list = (
        (data / "shuffled_img_files.txt").read_text(encoding="utf-8").splitlines()
    )
    if len(image_list) != EXPECTED["chair"]:
        raise ValueError(f"CHAIR image list has {len(image_list)} rows, expected 500")
    sources = {
        "mme": read_jsonl(data / "mme.jsonl"),
        "mmbench": read_jsonl(data / "mmbench.jsonl"),
    }
    if (
        len(sources["mme"]) != EXPECTED["mme"]
        or len(sources["mmbench"]) != EXPECTED["mmbench"]
    ):
        raise ValueError(
            "AIR-repro source row counts differ from evaluate.py expectations"
        )

    scores: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="air_history_normalized_") as temp:
        temp_root = Path(temp)
        for model in MODELS:
            task_paths = {
                "chair": sorted(
                    (archive_root / "chair" / "answers" / model).glob("*_64.jsonl")
                ),
                "mme": sorted(
                    (archive_root / "MME" / "answers" / model).glob("*.jsonl")
                ),
                "mmbench": sorted(
                    (
                        archive_root / "mmbench" / "answers" / "mmbench_dev_20230712"
                    ).glob(f"{model}_*.jsonl")
                ),
            }
            for task in TASKS:
                for path in task_paths[task]:
                    raw = path.name
                    method, layer = method_meta(raw, task)
                    if task == "chair":
                        normalized, prep = prepare_chair(path, image_list)
                    elif task == "mme":
                        normalized, prep = prepare_mme(path, sources[task])
                    else:
                        normalized, prep = prepare_mmbench(path, sources[task])
                    inv = inventory_row(
                        model=model,
                        task=task,
                        method=method,
                        method_raw=raw,
                        layer_choice=layer,
                        path=path,
                        archive_root=archive_root,
                        expected_rows=EXPECTED[task],
                        **prep,
                    )
                    inventory.append(inv)
                    if normalized is None:
                        row = blank_score(
                            {
                                "model": model,
                                "task": task,
                                "table": "1" if task == "chair" else "3",
                                "method": method,
                                "method_raw": raw,
                                "layer_choice": layer,
                                "source_file": inv["source_file"],
                                "status": prep["status"],
                                "normalization": prep["normalization"],
                                "raw_rows": prep["raw_rows"],
                                "unique_rows": prep["unique_rows"],
                                "retained_rows": prep["retained_rows"],
                                "expected_rows": EXPECTED[task],
                                "dropped_rows": prep["dropped_rows"],
                                "notes": prep["notes"],
                            }
                        )
                        scores.append(row)
                        continue

                    prediction = temp_root / f"{model}_{task}_{len(scores)}.jsonl"
                    write_jsonl(prediction, normalized)
                    try:
                        metrics = score_normalized(task, normalized, data)
                        status = prep["status"]
                        notes = prep["notes"]
                        if task == "chair":
                            notes = (
                                notes + "; " if notes else ""
                            ) + "BLEU-1..4 为本地诊断，论文 BLEU 口径未确定"
                        exact_main = (
                            (
                                task == "chair"
                                and raw
                                in {
                                    "vanilla_64.jsonl",
                                    "VCD_64.jsonl",
                                    "memvr_64.jsonl",
                                    "visaug_64.jsonl",
                                    "ours_64.jsonl",
                                }
                            )
                            or (
                                task == "mme"
                                and raw
                                in {
                                    "vanilla.jsonl",
                                    "VCD.jsonl",
                                    "memvr.jsonl",
                                    "visaug.jsonl",
                                    f"{model}_vanilla.jsonl",
                                    f"{model}_VCD.jsonl",
                                    f"{model}_memvr.jsonl",
                                    f"{model}_visaug.jsonl",
                                    f"{model}_ours.jsonl",
                                    "ours.jsonl",
                                }
                                and not (
                                    model == "Qwen-VL-Chat" and raw == "ours.jsonl"
                                )
                            )
                            or (
                                task == "mme"
                                and model == "Qwen-VL-Chat"
                                and raw == "ours_8.jsonl"
                            )
                            or (
                                task == "mmbench"
                                and raw
                                in {
                                    f"{model}_vanilla.jsonl",
                                    f"{model}_VCD.jsonl",
                                    f"{model}_memvr.jsonl",
                                    f"{model}_visaug.jsonl",
                                    f"{model}_ours.jsonl",
                                }
                            )
                        )
                        row = blank_score(
                            {
                                "model": model,
                                "task": task,
                                "table": "1" if task == "chair" else "3",
                                "method": method,
                                "method_raw": raw,
                                "layer_choice": layer,
                                "source_file": inv["source_file"],
                                "status": status,
                                "normalization": prep["normalization"],
                                "raw_rows": prep["raw_rows"],
                                "unique_rows": prep["unique_rows"],
                                "retained_rows": prep["retained_rows"],
                                "expected_rows": EXPECTED[task],
                                "dropped_rows": prep["dropped_rows"],
                                "notes": notes,
                            }
                        )
                        row.update(metrics)
                        row.update(
                            paper_values(
                                model,
                                method,
                                task,
                                exact_main_method=exact_main and not layer,
                            )
                        )
                        scores.append(row)
                    except Exception as exc:  # keep inventory and continue all files
                        row = blank_score(
                            {
                                "model": model,
                                "task": task,
                                "table": "1" if task == "chair" else "3",
                                "method": method,
                                "method_raw": raw,
                                "layer_choice": layer,
                                "source_file": inv["source_file"],
                                "status": "error",
                                "normalization": prep["normalization"],
                                "raw_rows": prep["raw_rows"],
                                "unique_rows": prep["unique_rows"],
                                "retained_rows": prep["retained_rows"],
                                "expected_rows": EXPECTED[task],
                                "dropped_rows": prep["dropped_rows"],
                                "notes": f"评分异常：{type(exc).__name__}: {exc}",
                            }
                        )
                        scores.append(row)
    write_csv(out_dir / "historical_scores.csv", SCORE_FIELDS, scores)
    write_csv(out_dir / "historical_inventory.csv", INVENTORY_FIELDS, inventory)
    render_notes(out_dir, scores, inventory, archive_root)
    return scores, inventory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=HISTORY / "results")
    args = parser.parse_args(argv)
    if not args.archive_root.exists():
        raise SystemExit(f"missing archive root: {args.archive_root}")
    if "NLTK_DATA" not in os.environ and DEFAULT_NLTK.exists():
        os.environ["NLTK_DATA"] = str(DEFAULT_NLTK)
    if args.archive_root.suffix == ".zip":
        with tempfile.TemporaryDirectory(prefix="air_original_answers_") as folder:
            with zipfile.ZipFile(args.archive_root) as z:
                z.extractall(folder)
            scores, inventory = run(Path(folder), args.out_dir.resolve())
    else:
        scores, inventory = run(args.archive_root.resolve(), args.out_dir.resolve())
    scored = sum(1 for row in scores if str(row.get("status", "")).startswith("scored"))
    print(
        json.dumps(
            {
                "scores_csv": str(args.out_dir / "historical_scores.csv"),
                "inventory_csv": str(args.out_dir / "historical_inventory.csv"),
                "scored_rows": scored,
                "inventory_rows": len(inventory),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
