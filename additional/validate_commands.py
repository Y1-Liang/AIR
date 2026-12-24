"""Check that candidate and default AIR commands expand to the saved parameters."""

from pathlib import Path
import contextlib
import csv
import io
import json
import shlex
from unittest.mock import patch

from additional.experiment import ROOT, main


def validate():
    folder = ROOT / "additional/evidence"
    chosen = json.loads((folder / "selected.json").read_text())
    presets = json.loads((ROOT / "additional/presets.json").read_text())
    tested = 0
    defaults = set()
    with (folder / "ranking.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["method"] != "air":
                continue
            model, task, name = row["model"], row["task"], row["run"]
            tests = [["--candidate", name]]
            if chosen[f"{model}_{task}_air"] == name:
                tests.append([])
                defaults.add((model, task))
            for flags in tests:
                buf = io.StringIO()
                args = ["extra.sh", model, task, "--action", "commands", *flags]
                with patch("sys.argv", args), contextlib.redirect_stdout(buf):
                    main()
                cmd = shlex.split(buf.getvalue().splitlines()[-1])
                if cmd[:4] != ["bash", "extra.sh", model, task]:
                    raise ValueError(cmd)
                for k in presets[model][task]:
                    if k in ("lo", "hi"):
                        value = cmd[cmd.index("--layers") + (1 if k == "lo" else 2)]
                    else:
                        value = cmd[cmd.index("--" + k.replace("_", "-")) + 1]
                    # CSV can spell the same numeric coefficient as 2 or 2.0.
                    cast = type(presets[model][task][k])
                    if cast(value) != cast(row[k]):
                        raise ValueError(f"{name} {k} got {value}, expected {row[k]}")
                tested += 1
    if len(defaults) != 6:
        raise ValueError(defaults)
    print("Verified", tested, "command expansions, including all six AIR defaults.")


if __name__ == "__main__":
    validate()
