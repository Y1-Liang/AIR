"""Rescore the eight Table 3 MME categories and compare against promoted full runs."""

import argparse
import csv
import json
import os
from pathlib import Path

from additional.compare import binary
from additional.experiment import ROOT, TARGETS, inputs
from additional.screen_mme import CATEGORIES
from evaluate import mme, read
from rank import vector

CONTROLS = {"t_sa_1": "t_qa_6", "t_sb_1": "t_qc_9", "t_sc_1": "t_qc_1"}


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("search/extra/additional"))
    p.add_argument("--out", type=Path, default=Path("search/extra/screening.csv"))
    p.add_argument(
        "--plans", nargs="+", type=Path, default=[Path("additional/screen.json")]
    )
    a = p.parse_args()
    base = json.loads(Path("additional/base.json").read_text())["qwen"]["mme"]
    questions = [q for q in inputs("mme", base) if q["category"] in CATEGORIES]
    if len(questions) != 500:
        raise ValueError("Unexpected Table 3 question count")
    records = []
    seen = set()
    for path in a.plans:
        for lane in json.loads(path.read_text()).values():
            for name, overrides in lane["trials"].items():
                if name in seen:
                    raise ValueError(f"Duplicate pilot {name}")
                seen.add(name)
                cfg = {**base, **lane["settings"], **overrides}
                log = json.loads(
                    (a.folder / "focus_screen" / (name + ".json")).read_text()
                )
                preds = log["predictions"]
                if log["config"] != cfg or [r[0] for r in preds] != [
                    q["id"] for q in questions
                ]:
                    raise ValueError(f"{name} inputs or settings differ")
                if any(
                    not isinstance(text, str)
                    or (patch is not None and patch not in range(6))
                    for _, text, _, patch in preds
                ):
                    raise ValueError(f"{name} invalid answer or patch")
                rows = [dict(q, caption=r[1]) for r, q in zip(preds, questions)]
                measured = vector(dict(task="mme", **mme(rows)))
                err = (
                    sum(abs(x - y) for x, y in zip(measured, TARGETS["qwen"]["mme"]))
                    / 6
                )
                injected = sum(r[3] is not None for r in preds)
                if (
                    measured != log["measured"]
                    or err != log["mae"]
                    or injected != log["injected"]
                ):
                    raise ValueError(f"{name} scores or injection count differ")
                cfg.setdefault("template", "raw")
                link = CONTROLS.get(name, name)
                run = a.folder / "runs" / link
                compare = {}
                if run.exists():
                    settings = json.loads((run / "qwen_mme.config.json").read_text())
                    settings.setdefault("template", "raw")
                    diff = {k for k in cfg if cfg[k] != settings[k]}
                    if diff and not (name in CONTROLS and diff == {"cap"}):
                        raise ValueError(f"{name} config mismatch with {link}: {diff}")
                    full = sorted(
                        read(run / "qwen_mme_air.jsonl"), key=lambda r: r["id"]
                    )
                    if [r["id"] for r in full] != list(range(2374)):
                        raise ValueError(f"{link} is not complete")
                    comparable = [full[r[0]] for r in preds]
                    full_values = vector(dict(task="mme", **mme(full)))
                    compare = dict(
                        full_run=link,
                        full_cap=settings["cap"],
                        full_mae=sum(
                            abs(x - y)
                            for x, y in zip(full_values, TARGETS["qwen"]["mme"])
                        )
                        / 6,
                        full_hall=full_values[0],
                        full_cognition=full_values[-1],
                        same_decision=sum(
                            binary(r[1]) == binary(f["caption"])
                            for r, f in zip(preds, comparable)
                        ),
                        same_text=sum(
                            r[1] == f["caption"] for r, f in zip(preds, comparable)
                        ),
                        same_first_layer=sum(
                            r[2] == f["first_injection"]
                            for r, f in zip(preds, comparable)
                        ),
                        same_patch=sum(
                            r[3] == f["patch"] for r, f in zip(preds, comparable)
                        ),
                    )
                    print(name, compare)
                    # A pilot and a full run are two distinct inferences. Keep
                    # differences visible. check_focus.sh checks these counts
                    # against the archived screening.csv and ranks full runs only.
                    if name in CONTROLS and compare["same_decision"] != len(preds):
                        raise ValueError(f"{name} control decisions changed")
                records.append(
                    dict(
                        run=name,
                        n=len(rows),
                        injected=injected,
                        mae=err,
                        **dict(
                            zip(
                                (
                                    "hall",
                                    "existence",
                                    "count",
                                    "position",
                                    "color",
                                    "cognition",
                                ),
                                measured,
                            )
                        ),
                        **cfg,
                        **compare,
                    )
                )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in records for k in r))
        )
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r["mae"], r["run"])))
    print(f"Verified {len(records)} screened runs of {len(questions)} questions.")


if __name__ == "__main__":
    main()
