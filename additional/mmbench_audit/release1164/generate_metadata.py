#!/usr/bin/env python3
"""Extract official MMBench-Dev EN v1.0 metadata and compare it with the old table.

The input TSV is intentionally not copied to the output: it contains the image
field.  The output contains only textual metadata and comparison flags.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from pathlib import Path


OFFICIAL_URL = (
    "https://opencompass.openxlab.space/utils/benchmarks/MMBench/" "MMBench_DEV_EN.tsv"
)
EXPECTED_MD5 = "b6caf1133a01c6bb705cf753bb527ed8"
ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).with_name("metadata.tsv")

PROMPT_FIELDS = ("question", "hint", "A", "B", "C", "D")


def digest_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def norm(value: str | None) -> str:
    # Treat CRLF/LF as the same original prompt; preserve all other text.
    return (value or "").replace("\r\n", "\n").replace("\r", "\n")


def main(
    source: Path = ROOT / "raw",
    output: Path = OUTPUT,
    summary: Path = ROOT / "runs/metadata_provenance.txt",
) -> None:
    csv.field_size_limit(32 << 20)
    OFFICIAL = source / "MMBench_DEV_EN.tsv"
    PRIMARY = source / "mmbench_dev_20230712.tsv"
    summary.parent.mkdir(exist_ok=True, parents=True)
    if not OFFICIAL.exists():
        raise SystemExit(f"missing official TSV: {OFFICIAL}")
    if not PRIMARY.exists():
        raise SystemExit(f"missing primary TSV: {PRIMARY}")

    observed_md5 = digest_md5(OFFICIAL)
    if observed_md5 != EXPECTED_MD5:
        raise SystemExit(
            f"official TSV MD5 mismatch: expected {EXPECTED_MD5}, got {observed_md5}"
        )

    official_rows = read_tsv(OFFICIAL)
    primary_rows = read_tsv(PRIMARY)
    official_by_index = {row["index"]: row for row in official_rows}
    primary_by_index = {row["index"]: row for row in primary_rows}
    if len(official_by_index) != len(official_rows):
        raise SystemExit("official TSV has duplicate index values")
    if len(primary_by_index) != len(primary_rows):
        raise SystemExit("primary TSV has duplicate index values")

    out_fields = [
        "index",
        "answer_official",
        "answer_local_primary",
        "answer_match",
        "l2_category_official",
        "l2_category_local_primary",
        "l2_category_match",
        "prompt_match",
        "prompt_diff_fields",
        "local_present",
        "category_official",
        "category_local_primary",
        "source_official",
        "source_local_primary",
        "split_official",
        "split_local_primary",
        "question_official",
        "hint_official",
        "A_official",
        "B_official",
        "C_official",
        "D_official",
        "question_local_primary",
        "hint_local_primary",
        "A_local_primary",
        "B_local_primary",
        "C_local_primary",
        "D_local_primary",
    ]
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=out_fields, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for off in official_rows:
            idx = off["index"]
            old = primary_by_index.get(idx)
            prompt_diff = []
            if old is not None:
                prompt_diff = [
                    field
                    for field in PROMPT_FIELDS
                    if norm(off.get(field)) != norm(old.get(field))
                ]
            answer_match = old is not None and norm(off.get("answer")) == norm(
                old.get("answer")
            )
            l2_match = old is not None and norm(off.get("l2-category")) == norm(
                old.get("l2-category")
            )
            writer.writerow(
                {
                    "index": idx,
                    "answer_official": off.get("answer", ""),
                    "answer_local_primary": old.get("answer", "") if old else "",
                    "answer_match": str(answer_match).lower(),
                    "l2_category_official": off.get("l2-category", ""),
                    "l2_category_local_primary": (
                        old.get("l2-category", "") if old else ""
                    ),
                    "l2_category_match": str(l2_match).lower(),
                    "prompt_match": str(old is not None and not prompt_diff).lower(),
                    "prompt_diff_fields": ",".join(prompt_diff),
                    "local_present": str(old is not None).lower(),
                    "category_official": off.get("category", ""),
                    "category_local_primary": old.get("category", "") if old else "",
                    "source_official": off.get("source", ""),
                    "source_local_primary": old.get("source", "") if old else "",
                    "split_official": off.get("split", ""),
                    "split_local_primary": old.get("split", "") if old else "",
                    "question_official": off.get("question", ""),
                    "hint_official": off.get("hint", ""),
                    "A_official": off.get("A", ""),
                    "B_official": off.get("B", ""),
                    "C_official": off.get("C", ""),
                    "D_official": off.get("D", ""),
                    "question_local_primary": old.get("question", "") if old else "",
                    "hint_local_primary": old.get("hint", "") if old else "",
                    "A_local_primary": old.get("A", "") if old else "",
                    "B_local_primary": old.get("B", "") if old else "",
                    "C_local_primary": old.get("C", "") if old else "",
                    "D_local_primary": old.get("D", "") if old else "",
                }
            )

    official_ids = set(official_by_index)
    primary_ids = set(primary_by_index)
    extra_ids = sorted(primary_ids - official_ids, key=lambda x: int(x))
    missing_ids = sorted(official_ids - primary_ids, key=lambda x: int(x))
    answer_mismatch = [
        idx
        for idx in official_by_index
        if idx in primary_by_index
        and norm(official_by_index[idx].get("answer"))
        != norm(primary_by_index[idx].get("answer"))
    ]
    l2_mismatch = [
        idx
        for idx in official_by_index
        if idx in primary_by_index
        and norm(official_by_index[idx].get("l2-category"))
        != norm(primary_by_index[idx].get("l2-category"))
    ]
    prompt_mismatch = [
        idx
        for idx in official_by_index
        if idx in primary_by_index
        and any(
            norm(official_by_index[idx].get(field))
            != norm(primary_by_index[idx].get(field))
            for field in PROMPT_FIELDS
        )
    ]
    answer_transitions = Counter(
        f"{primary_by_index[idx].get('answer', '')}->{official_by_index[idx].get('answer', '')}"
        for idx in official_by_index
        if idx in primary_by_index
    )
    answer_mismatch_groups = {int(idx) % 1_000_000 for idx in answer_mismatch}
    extra_groups = sorted({int(idx) % 1_000_000 for idx in extra_ids})
    extra_group_counts = Counter(int(idx) % 1_000_000 for idx in extra_ids)
    with summary.open("w", encoding="utf-8", newline="") as f:
        f.write(f"official_url\t{OFFICIAL_URL}\n")
        f.write(f"official_local_path\t{OFFICIAL.name}\n")
        f.write("official_tsv_in_release\tfalse (metadata only)\n")
        f.write(f"official_md5\t{observed_md5}\n")
        f.write(f"official_rows\t{len(official_rows)}\n")
        f.write(f"official_unique_indexes\t{len(official_by_index)}\n")
        f.write(
            f"official_unique_groups\t{len({int(x) % 1_000_000 for x in official_by_index})}\n"
        )
        f.write(f"primary_rows\t{len(primary_rows)}\n")
        f.write(f"primary_unique_indexes\t{len(primary_by_index)}\n")
        f.write(f"official_rows_absent_from_primary\t{len(missing_ids)}\n")
        f.write(f"primary_rows_absent_from_official\t{len(extra_ids)}\n")
        f.write(f"answer_mismatches_on_shared_indexes\t{len(answer_mismatch)}\n")
        f.write(f"answer_mismatch_groups\t{len(answer_mismatch_groups)}\n")
        f.write(
            "answer_transition_counts\t"
            + ",".join(
                f"{key}:{answer_transitions[key]}" for key in sorted(answer_transitions)
            )
            + "\n"
        )
        f.write(f"l2_category_mismatches_on_shared_indexes\t{len(l2_mismatch)}\n")
        f.write(f"prompt_mismatches_on_shared_indexes\t{len(prompt_mismatch)}\n")
        f.write(f"official_only_indexes\t{','.join(missing_ids)}\n")
        f.write(f"primary_only_indexes\t{','.join(extra_ids)}\n")
        f.write(f"primary_only_group_ids\t{','.join(map(str, extra_groups))}\n")
        f.write(
            "primary_only_group_row_counts\t"
            + ",".join(f"{group}:{extra_group_counts[group]}" for group in extra_groups)
            + "\n"
        )
        f.write("prompt_fields_compared\tquestion,hint,A,B,C,D\n")
        f.write("output_excludes_field\timage\n")

    print(f"official_rows={len(official_rows)}")
    print(f"primary_rows={len(primary_rows)}")
    print(
        f"official_unique_groups={len({int(x) % 1_000_000 for x in official_by_index})}"
    )
    print(f"answer_mismatches={len(answer_mismatch)}")
    print(f"l2_category_mismatches={len(l2_mismatch)}")
    print(f"prompt_mismatches={len(prompt_mismatch)}")
    print(f"primary_only_rows={len(extra_ids)}")
    print(f"primary_only_groups={extra_groups}")


if __name__ == "__main__":
    main()
