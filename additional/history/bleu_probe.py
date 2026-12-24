#!/usr/bin/env python3
"""Probe standard BLEU definitions against the paper's Table 1 values.

The probe reads only the fixed historical CHAIR answers and COCO references.
It deliberately uses a pre-declared grid of ordinary tokenizers, corpus or
sentence aggregation, NLTK smoothing methods, and n-gram orders.  It does not
fit a scale, tune a threshold, or alter any existing AIR-repro file.

Outputs (in this directory by default): ``bleu_probe.csv`` and ``BLEU.md``.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction as _Fraction
import json
import math
import os
import re
import statistics
import sys
import unicodedata
import warnings
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_ARCHIVE = HERE / "answers.zip"
DEFAULT_NLTK = REPO / "scoring/nltk_data"
sys.path.insert(0, str(REPO))

import nltk  # noqa: E402
from nltk.translate.bleu_score import (
    SmoothingFunction,
    corpus_bleu,
    sentence_bleu,
)  # noqa: E402
import nltk.translate.bleu_score as _nltk_bleu  # noqa: E402

from scoring import score_chair  # noqa: E402


class _CompatFraction(_Fraction):
    """Accept NLTK 3.8's private ``_normalize`` keyword on Python 3.12+."""

    def __new__(cls, numerator=0, denominator=None, *, _normalize=True):
        del _normalize
        if denominator is None:
            return super().__new__(cls, numerator)
        return super().__new__(cls, numerator, denominator)


# NLTK 3.8.1 calls Fraction(..., _normalize=False), which is removed from the
# Python 3.12 Fraction signature.  This compatibility shim changes no BLEU
# arithmetic; it only accepts and ignores that historical private flag.
_nltk_bleu.Fraction = _CompatFraction


PAPER_TARGETS: dict[tuple[str, str], float] = {
    # Table 1, rounded to one decimal in the paper.
    ("LLaVA-1.5-7B", "Vanilla"): 14.5,
    ("LLaVA-1.5-7B", "MemVR"): 14.4,
    ("LLaVA-1.5-7B", "VAF"): 14.6,
    ("LLaVA-1.5-7B", "AIR"): 14.4,
    ("Qwen-VL-Chat", "Vanilla"): 13.5,
    ("Qwen-VL-Chat", "VCD"): 13.4,
    ("Qwen-VL-Chat", "MemVR"): 13.3,
    ("Qwen-VL-Chat", "VAF"): 13.4,
    ("Qwen-VL-Chat", "AIR"): 13.6,
    ("glm-4v-9b", "Vanilla"): 9.8,
    ("glm-4v-9b", "VCD"): 9.5,
    ("glm-4v-9b", "MemVR"): 9.8,
    ("glm-4v-9b", "VAF"): 9.7,
    ("glm-4v-9b", "AIR"): 9.7,
}

SOURCES: dict[tuple[str, str], str] = {
    ("LLaVA-1.5-7B", "Vanilla"): "chair/answers/llava-v1.5-7b/vanilla_64.jsonl",
    ("LLaVA-1.5-7B", "MemVR"): "chair/answers/llava-v1.5-7b/memvr_64.jsonl",
    ("LLaVA-1.5-7B", "VAF"): "chair/answers/llava-v1.5-7b/visaug_64.jsonl",
    ("LLaVA-1.5-7B", "AIR"): "chair/answers/llava-v1.5-7b/ours_64.jsonl",
    ("Qwen-VL-Chat", "Vanilla"): "chair/answers/Qwen-VL-Chat/vanilla_64.jsonl",
    ("Qwen-VL-Chat", "VCD"): "chair/answers/Qwen-VL-Chat/VCD_64.jsonl",
    ("Qwen-VL-Chat", "MemVR"): "chair/answers/Qwen-VL-Chat/memvr_64.jsonl",
    ("Qwen-VL-Chat", "VAF"): "chair/answers/Qwen-VL-Chat/visaug_64.jsonl",
    ("Qwen-VL-Chat", "AIR"): "chair/answers/Qwen-VL-Chat/ours_64.jsonl",
    ("glm-4v-9b", "Vanilla"): "chair/answers/glm-4v-9b/vanilla_64.jsonl",
    ("glm-4v-9b", "VCD"): "chair/answers/glm-4v-9b/VCD_64.jsonl",
    ("glm-4v-9b", "MemVR"): "chair/answers/glm-4v-9b/memvr_64.jsonl",
    ("glm-4v-9b", "VAF"): "chair/answers/glm-4v-9b/visaug_64.jsonl",
    ("glm-4v-9b", "AIR"): "chair/answers/glm-4v-9b/ours_64.jsonl",
}

TOKENIZERS = (
    "ws_lower",
    "ws_case",
    "nltk_lower",
    "nltk_case",
    "ptb_lower",
    "ptb_case",
    "ptb_keep_lower",
    "wordnet_lower",
)
SMOOTHINGS = ("none", "m1", "m2", "m3", "m4", "m5", "m6", "m7")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"non-object row in {path}")
                rows.append(value)
    return rows


def load_predictions(
    path: Path, expected_ids: Sequence[int]
) -> tuple[list[str], dict[str, int]]:
    rows = read_jsonl(path)
    by_id: dict[int, dict[str, Any]] = {}
    for row in rows:
        if "image_id" not in row or not isinstance(row.get("caption"), str):
            raise ValueError(f"bad CHAIR row in {path}")
        by_id.setdefault(int(row["image_id"]), row)
    if set(by_id) != set(expected_ids):
        raise ValueError(f"{path}: image IDs do not cover the fixed 500-image list")
    captions = [by_id[image_id]["caption"] for image_id in expected_ids]
    return captions, {
        "raw_rows": len(rows),
        "unique_rows": len(by_id),
        "dropped_rows": len(rows) - len(by_id),
    }


def make_tokenizer(name: str, evaluator: Any) -> Callable[[str], list[str]]:
    treebank = nltk.tokenize.TreebankWordTokenizer()

    def whitespace(text: str, lower: bool) -> list[str]:
        return text.lower().split() if lower else text.split()

    def nltk_words(text: str, lower: bool) -> list[str]:
        return nltk.word_tokenize(text.lower() if lower else text)

    def ptb(text: str, lower: bool, remove_punct: bool) -> list[str]:
        value = text.lower() if lower else text
        tokens = treebank.tokenize(value)
        if not remove_punct:
            return tokens
        punctuation = score_chair.COCO_PUNCTUATIONS_LOWER
        return [token for token in tokens if token.lower() not in punctuation]

    if name == "ws_lower":
        return lambda text: whitespace(text, True)
    if name == "ws_case":
        return lambda text: whitespace(text, False)
    if name == "nltk_lower":
        return lambda text: nltk_words(text, True)
    if name == "nltk_case":
        return lambda text: nltk_words(text, False)
    if name == "ptb_lower":
        return lambda text: ptb(text, True, True)
    if name == "ptb_case":
        return lambda text: ptb(text, False, True)
    if name == "ptb_keep_lower":
        return lambda text: ptb(text, True, False)
    if name == "wordnet_lower":
        return lambda text: evaluator.tokenizer.lemmatize(
            nltk.word_tokenize(text.lower())
        )
    raise ValueError(name)


def smoothing_fn(name: str) -> Callable[..., Any] | None:
    if name == "none":
        return None
    return getattr(SmoothingFunction(), "method" + name[1:])


def weights(order: int) -> tuple[float, ...]:
    return tuple([1.0 / order] * order + [0.0] * (4 - order))


def nltk_score(
    references: list[list[list[str]]],
    hypotheses: list[list[str]],
    aggregate: str,
    order: int,
    smoothing: str,
) -> float:
    smooth = smoothing_fn(smoothing)
    w = weights(order)
    if aggregate == "corpus":
        return 100.0 * corpus_bleu(
            references, hypotheses, weights=w, smoothing_function=smooth
        )
    values = [
        sentence_bleu(refs, hyp, weights=w, smoothing_function=smooth)
        for refs, hyp in zip(references, hypotheses)
    ]
    return 100.0 * statistics.mean(values)


def coco_scores(
    references: list[list[list[str]]], hypotheses: list[list[str]]
) -> list[float]:
    pairs = list(zip(hypotheses, references))
    return [100.0 * value for value in score_chair.coco_bleu(pairs)]


def avg(values: Iterable[float]) -> float:
    return statistics.mean(list(values))


def safe_score(
    references: list[list[list[str]]],
    hypotheses: list[list[str]],
    aggregate: str,
    order: int,
    smoothing: str,
) -> float:
    try:
        value = nltk_score(references, hypotheses, aggregate, order, smoothing)
        if math.isfinite(value):
            return value
    except (AssertionError, ValueError, ZeroDivisionError):
        pass
    return float("nan")


def probe_run(archive_root: Path, out_dir: Path) -> list[dict[str, Any]]:
    data = REPO / "data"
    image_names = (
        (data / "shuffled_img_files.txt").read_text(encoding="utf-8").splitlines()
    )
    expected_ids = [int(Path(name).stem.rsplit("_", 1)[1]) for name in image_names]
    evaluator = score_chair.ChairEvaluator(data / "chair/subset")

    all_rows: list[dict[str, Any]] = []
    for (model, method), relative in SOURCES.items():
        path = archive_root / relative
        captions, inventory = load_predictions(path, expected_ids)
        references_raw = [evaluator.references[image_id] for image_id in expected_ids]
        for tokenizer_name in TOKENIZERS:
            tokenize = make_tokenizer(tokenizer_name, evaluator)
            references = [[tokenize(ref) for ref in refs] for refs in references_raw]
            hypotheses = [tokenize(caption) for caption in captions]

            # NLTK corpus and sentence-level BLEU, all ordinary n-gram orders
            # and all built-in smoothing methods.
            for aggregate in ("corpus", "sentence_mean"):
                for smoothing in SMOOTHINGS:
                    # All four orders are useful without smoothing.  For
                    # smoothing methods, the standard target is BLEU-4; this
                    # keeps the probe broad without repeating thousands of
                    # unnecessary lower-order calls.
                    orders = range(1, 5) if smoothing == "none" else (4,)
                    for order in orders:
                        value = safe_score(
                            references,
                            hypotheses,
                            "corpus" if aggregate == "corpus" else "sentence",
                            order,
                            smoothing,
                        )
                        all_rows.append(
                            {
                                "model": model,
                                "method": method,
                                "archive_file": relative,
                                "raw_rows": inventory["raw_rows"],
                                "dropped_rows": inventory["dropped_rows"],
                                "tokenization": tokenizer_name,
                                "family": "nltk_" + aggregate,
                                "smoothing": smoothing,
                                "order": order,
                                "formula": f"nltk_{aggregate}_n{order}_{smoothing}",
                                "score": value,
                                "paper_target": PAPER_TARGETS[(model, method)],
                            }
                        )

                    # A common non-standard report is the arithmetic average
                    # of BLEU-1..4; include it explicitly as a diagnostic.
                    if smoothing == "none":
                        order_values = [
                            safe_score(
                                references,
                                hypotheses,
                                "corpus" if aggregate == "corpus" else "sentence",
                                order,
                                smoothing,
                            )
                            for order in range(1, 5)
                        ]
                        value = (
                            avg(order_values)
                            if all(math.isfinite(v) for v in order_values)
                            else float("nan")
                        )
                        all_rows.append(
                            {
                                "model": model,
                                "method": method,
                                "archive_file": relative,
                                "raw_rows": inventory["raw_rows"],
                                "dropped_rows": inventory["dropped_rows"],
                                "tokenization": tokenizer_name,
                                "family": "nltk_" + aggregate,
                                "smoothing": smoothing,
                                "order": "avg1-4",
                                "formula": f"nltk_{aggregate}_avg1-4_{smoothing}",
                                "score": value,
                                "paper_target": PAPER_TARGETS[(model, method)],
                            }
                        )

            # COCO/pycocoevalcap-style cumulative BLEU, using the same
            # deterministic implementation shipped in AIR-repro.
            cumulative = coco_scores(references, hypotheses)
            for order, value in enumerate(cumulative, 1):
                all_rows.append(
                    {
                        "model": model,
                        "method": method,
                        "archive_file": relative,
                        "raw_rows": inventory["raw_rows"],
                        "dropped_rows": inventory["dropped_rows"],
                        "tokenization": tokenizer_name,
                        "family": "coco_corpus",
                        "smoothing": "none",
                        "order": order,
                        "formula": f"coco_corpus_n{order}",
                        "score": value,
                        "paper_target": PAPER_TARGETS[(model, method)],
                    }
                )
            all_rows.append(
                {
                    "model": model,
                    "method": method,
                    "archive_file": relative,
                    "raw_rows": inventory["raw_rows"],
                    "dropped_rows": inventory["dropped_rows"],
                    "tokenization": tokenizer_name,
                    "family": "coco_corpus",
                    "smoothing": "none",
                    "order": "avg1-4",
                    "formula": "coco_corpus_avg1-4",
                    "score": avg(cumulative),
                    "paper_target": PAPER_TARGETS[(model, method)],
                }
            )

    for row in all_rows:
        score = row["score"]
        target = row["paper_target"]
        row["rounded_1dp"] = (
            round(score, 1) if isinstance(score, float) and math.isfinite(score) else ""
        )
        row["abs_error"] = (
            abs(score - target)
            if isinstance(score, float) and math.isfinite(score)
            else ""
        )
        row["match_1dp"] = bool(row["rounded_1dp"] == target)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "method",
        "archive_file",
        "raw_rows",
        "dropped_rows",
        "tokenization",
        "family",
        "smoothing",
        "order",
        "formula",
        "score",
        "rounded_1dp",
        "paper_target",
        "abs_error",
        "match_1dp",
    ]
    with (out_dir / "bleu_probe.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return all_rows


def write_report(out_dir: Path, rows: list[dict[str, Any]], archive_root: Path) -> None:
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for row in rows:
        grouped[
            (
                row["tokenization"],
                row["family"],
                row["smoothing"],
                str(row["order"]),
                row["formula"],
                "all",
            )
        ].append(row)

    summaries = []
    for key, values in grouped.items():
        finite = [float(row["abs_error"]) for row in values if row["abs_error"] != ""]
        if not finite:
            continue
        summaries.append(
            {
                "key": key,
                "mae": statistics.mean(finite),
                "max_error": max(finite),
                "matches": sum(bool(row["match_1dp"]) for row in values),
                "n": len(values),
            }
        )
    summaries.sort(key=lambda item: (item["mae"], item["max_error"], -item["matches"]))

    # For each archived model/method, report the closest pre-declared formula.
    pair_best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["abs_error"] == "":
            continue
        key = (row["model"], row["method"])
        if key not in pair_best or float(row["abs_error"]) < float(
            pair_best[key]["abs_error"]
        ):
            pair_best[key] = row

    lines = [
        "# BLEU formula probe",
        "",
        "This probe uses only historical CHAIR answer files and the fixed 500-image COCO references. It does not run inference, modify existing files, or tune a formula to individual rows.",
        "",
        f"- Archive root: `{archive_root}`",
        f"- Sources: {len(PAPER_TARGETS)} complete model/method rows (LLaVA has no archived VCD CHAIR-64 file, so it is intentionally omitted).",
        "- Paper targets are the one-decimal BLEU values in Table 1: LLaVA 14.5/14.4/14.6/14.4, Qwen 13.5/13.4/13.3/13.4/13.6, GLM 9.8/9.5/9.8/9.7/9.7.",
        "- Tokenizers tested: whitespace, NLTK word tokenization, PTB/Treebank with and without punctuation, case-sensitive/lowercase, and a WordNet-lemmatized diagnostic.",
        "- Aggregations tested: NLTK corpus BLEU, mean sentence BLEU, built-in NLTK smoothing methods 1–7 and none, n = 1…4, arithmetic mean BLEU-1…4, and the repository's COCO-style cumulative BLEU implementation.",
        "",
        "## Best global standard variants",
        "",
        "| rank | tokenizer | family | smoothing | order | MAE | max error | 1-decimal matches | n |",
        "|---:|---|---|---|---|---:|---:|---:|---:|",
    ]
    for rank, item in enumerate(summaries[:15], 1):
        tokenizer, family, smoothing, order, formula, _ = item["key"]
        lines.append(
            f"| {rank} | {tokenizer} | {family} | {smoothing} | {order} | {item['mae']:.3f} | {item['max_error']:.3f} | {item['matches']} | {item['n']} |"
        )

    lines.extend(
        [
            "",
            "## Closest pre-declared formula per row",
            "",
            "| model | method | formula | score | paper | absolute error |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for key in sorted(pair_best):
        row = pair_best[key]
        lines.append(
            f"| {row['model']} | {row['method']} | `{row['formula']}` | {float(row['score']):.3f} | {float(row['paper_target']):.1f} | {float(row['abs_error']):.3f} |"
        )

    best = summaries[0] if summaries else None
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
        ]
    )
    if best is None:
        lines.append("No finite BLEU scores were produced.")
    else:
        tokenizer, family, smoothing, order, formula, _ = best["key"]
        lines.append(
            f"The closest fixed standard variant is `{formula}` ({tokenizer}; MAE {best['mae']:.3f}), but it matches only {best['matches']}/{best['n']} rows at one decimal and has maximum error {best['max_error']:.3f}. No single tested standard formula reproduces all model/method Table 1 values."
        )
        lines.append(
            "The paper's BLEU column therefore remains definitionally unresolved from these archives. In particular, COCO-style cumulative BLEU-4 is much lower than the paper values, while arithmetic averages of BLEU-1…4 are closer but still do not provide a uniform match across LLaVA, Qwen, and GLM."
        )
    lines.extend(
        [
            "",
            "See `bleu_probe.csv` for every tokenizer/aggregation/smoothing/order result, including raw row counts and duplicate rows retained by first occurrence.",
        ]
    )
    (out_dir / "BLEU.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    if "NLTK_DATA" not in os.environ and DEFAULT_NLTK.exists():
        os.environ["NLTK_DATA"] = str(DEFAULT_NLTK)
    warnings.filterwarnings("ignore", module="nltk.translate.bleu_score")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.archive_root.suffix == ".zip":
        with tempfile.TemporaryDirectory(prefix="air_bleu_") as folder:
            with zipfile.ZipFile(args.archive_root) as z:
                z.extractall(folder)
            rows = probe_run(Path(folder), args.out_dir.resolve())
    else:
        rows = probe_run(args.archive_root.resolve(), args.out_dir.resolve())
    write_report(args.out_dir.resolve(), rows, args.archive_root.resolve())
    print(
        json.dumps(
            {
                "rows": len(rows),
                "csv": str(args.out_dir / "bleu_probe.csv"),
                "report": str(args.out_dir / "BLEU.md"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
