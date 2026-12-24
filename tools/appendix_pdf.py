#!/usr/bin/env python3
"""Generate a compact, one-page AIR Tables 8--10 comparison in LaTeX.

The PDF selects the AIR rows from a complete evaluation report.  The paper values are
kept here from the corresponding tables in the ICLR AIR paper so that the
output always compares like-for-like.  The accepted top-level shape is::

    {
      "table8": {"llava": {"air": [CHAIRs, CHAIRi, BLEU, Recall]}, ...},
      "table9": {"coco": {"air": [AccR, F1R, AccP, F1P, AccA, F1A]}, ...},
      "table10": {"llava": {"air": [Overall, Perception, Cognition]}, ...}
    }

Only the three named tables and their air fields are consumed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# Paper values transcribed from Tables 8, 9, and 10 of the paper.
# The output deliberately includes AIR only; baseline metrics remain in the JSON report.
PAPER = {
    "table8": {
        "llava": [6.8, 2.9, 23.0, 52.8],
        "qwen": [5.8, 2.8, 21.7, 52.0],
    },
    "table9": {
        "coco": [84.7, 82.1, 84.2, 81.6, 83.2, 80.6],
        "aokvqa": [86.8, 85.3, 86.8, 85.3, 81.7, 80.7],
        "gqa": [86.5, 84.7, 85.3, 83.6, 82.4, 81.0],
    },
    "table10": {
        "llava": [1876.67, 1504.17, 372.50],
        "qwen": [1829.01, 1476.87, 352.14],
        "glm": [2161.53, 1681.89, 479.64],
    },
}

LABELS = {
    "table8": {
        "llava": "LLaVA-1.5-7B",
        "qwen": "Qwen-VL-Chat",
    },
    "table9": {
        "coco": "MS COCO",
        "aokvqa": "A-OKVQA",
        "gqa": "GQA",
    },
    "table10": {
        "llava": "LLaVA-1.5-7B",
        "qwen": "Qwen-VL-Chat",
        "glm": "GLM-4V-9B",
    },
}

METRIC_COUNTS = {"table8": 4, "table9": 6, "table10": 3}


def _number(value: Any, *, where: str) -> float:
    """Return a finite numeric value with a useful input error."""

    if isinstance(value, bool):
        raise ValueError(f"{where}: booleans are not numeric values")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: expected a number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{where}: value must be finite, got {value!r}")
    return result


def _reproduced_values(raw: Any, *, table: str, model: str) -> list[float]:
    """Read a metric vector in published column order."""
    expected = METRIC_COUNTS[table]
    where = f"{table}.{model}.air"
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(f"{where}: expected an array of {expected} metrics")
    if len(raw) != expected:
        raise ValueError(f"{where}: expected {expected} metrics, got {len(raw)}")

    values: list[float] = []
    for index, item in enumerate(raw):
        item_where = f"{where}[{index}]"
        values.append(_number(item, where=item_where))
    return values


def _load_values(data: Mapping[str, Any]) -> dict[str, dict[str, list[float]]]:
    """Extract only the documented AIR fields, ignoring all other keys."""

    result: dict[str, dict[str, list[float]]] = {}
    for table, models in PAPER.items():
        table_data = data.get(table)
        if not isinstance(table_data, Mapping):
            raise ValueError(f"missing {table!r} object")
        result[table] = {}
        for model in models:
            model_data = table_data.get(model)
            if not isinstance(model_data, Mapping) or "air" not in model_data:
                raise ValueError(f"missing {table}.{model}.air")
            result[table][model] = _reproduced_values(
                model_data["air"], table=table, model=model
            )
    return result


def _tex(value: Any) -> str:
    """Escape the small set of text characters used in labels and captions."""

    text = str(value)
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "\\": r"\textbackslash{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _rows(
    table: str,
    values: Mapping[str, Sequence[float]],
    *,
    paper_decimals: int,
    reproduced_decimals: int,
) -> Iterable[str]:
    """Yield paired paper/reproduced rows for one table."""

    first = True
    for model, paper_values in PAPER[table].items():
        if not first:
            yield r"\midrule"
        first = False
        reproduced = values[model]
        label = _tex(LABELS[table][model])
        paper_cells = " & ".join(_fmt(v, paper_decimals) for v in paper_values)
        reproduced_cells = " & ".join(_fmt(v, reproduced_decimals) for v in reproduced)
        yield f"{label} & Paper & {paper_cells} \\\\"
        yield rf"\sh  & Reproduced & {reproduced_cells} \\"


def _table8(values: Mapping[str, Sequence[float]]) -> str:
    body = "\n".join(_rows("table8", values, paper_decimals=1, reproduced_decimals=1))
    return rf"""\capline{{Table 8}}{{CHAIR on MS COCO with a 32-token cap and an approximate BLEU score.}}
\begin{{tb}}{{llrrrr}}
Model & Source & CHAIR$_S$ $\downarrow$ & CHAIR$_I$ $\downarrow$ & BLEU $\uparrow$ & Recall $\uparrow$\\
\midrule
{body}
\end{{tb}}
"""


def _table9(values: Mapping[str, Sequence[float]]) -> str:
    body = "\n".join(_rows("table9", values, paper_decimals=1, reproduced_decimals=1))
    return rf"""\capline{{Table 9}}{{POPE benchmark with Qwen-VL-Chat.}}
\begin{{tb}}{{llrrrrrr}}
& & \multicolumn{{2}}{{c}}{{Random}} & \multicolumn{{2}}{{c}}{{Popular}} & \multicolumn{{2}}{{c}}{{Adversarial}}\\
\cmidrule(lr){{3-4}}\cmidrule(lr){{5-6}}\cmidrule(lr){{7-8}}
Dataset & Source & Accuracy $\uparrow$ & F1 $\uparrow$ & Accuracy $\uparrow$ & F1 $\uparrow$ & Accuracy $\uparrow$ & F1 $\uparrow$\\
\midrule
{body}
\end{{tb}}
"""


def _table10(values: Mapping[str, Sequence[float]]) -> str:
    body = "\n".join(_rows("table10", values, paper_decimals=2, reproduced_decimals=2))
    return rf"""\capline{{Table 10}}{{MME across LLaVA-1.5-7B, Qwen-VL-Chat, and GLM-4V-9B.}}
\begin{{tb}}{{llrrr}}
Model & Source & Overall $\uparrow$ & Perception $\uparrow$ & Cognition $\uparrow$\\
\midrule
{body}
\end{{tb}}
"""


def render(data: Mapping[str, Any]) -> str:
    """Render validated input to a polished one-page LaTeX document."""

    values = _load_values(data)
    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=13mm,top=11mm,bottom=11mm,headheight=13pt,headsep=8pt,footskip=18pt]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{newtxtext,newtxmath,booktabs,array,graphicx,fancyhdr}}
\usepackage[table]{{xcolor}}
\usepackage[hidelinks,pdftitle={{AIR | Tables 8--10 paper and reproduced results}}]{{hyperref}}
\pagestyle{{fancy}}\fancyhf{{}}\renewcommand{{\headrulewidth}}{{0.4pt}}
\fancyhead[L]{{\small\textbf{{AIR}}\quad Look Carefully\enspace\textcolor{{gray}}{{/}}\enspace ICLR 2026}}
\fancyhead[R]{{\small\itshape Tables 8--10}}
\fancyfoot[L]{{\footnotesize\href{{https://github.com/Y1-Liang/AIR}}{{github.com/Y1-Liang/AIR}}}}
\fancyfoot[R]{{\footnotesize\thepage}}
\setlength{{\parindent}}{{0pt}}\setlength{{\tabcolsep}}{{4.7pt}}
\newcommand{{\capline}}[2]{{\par{{\large\textbf{{#1}}\quad #2}}\par\vspace{{3pt}}}}
\newcommand{{\sh}}{{\rowcolor[gray]{{.925}}}}
\newsavebox{{\tabbox}}
\newenvironment{{tb}}[1]{{\par\begin{{lrbox}}{{\tabbox}}\begin{{tabular}}{{#1}}\toprule}}{{\bottomrule\end{{tabular}}\end{{lrbox}}\noindent\makebox[\linewidth]{{\ifdim\wd\tabbox>\linewidth\resizebox{{\linewidth}}{{!}}{{\usebox{{\tabbox}}}}\else\usebox{{\tabbox}}\fi}}\par}}
\begin{{document}}
\thispagestyle{{empty}}
\renewcommand{{\arraystretch}}{{1.32}}
{{\centering\LARGE\textbf{{AIR}}\par\smallskip}}
{{\centering\normalsize Paper and reproduced results\par\vspace{{6pt}}}}
\hrule\vspace{{8pt}}
{_table8(values['table8'])}
\vfill
{_table9(values['table9'])}
\vfill
{_table10(values['table10'])}
\vfill
\end{{document}}
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate one-page AIR Tables 8--10 comparison LaTeX"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/appendix.json"),
        help="JSON with reproduced AIR metric arrays (default: results/appendix.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/AIR-Appendix.tex"),
        help="LaTeX output path (default: results/AIR-Appendix.tex)",
    )
    args = parser.parse_args(argv)

    try:
        with args.input.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, Mapping):
            raise ValueError("input JSON must contain an object")
        latex = render(data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(latex, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
