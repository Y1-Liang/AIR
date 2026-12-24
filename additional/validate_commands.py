"""Check that default AIR commands expand to the saved parameters."""

import contextlib
import io
import json
import shlex
from unittest.mock import patch

from additional.experiment import ROOT, main


def validate():
    presets = json.loads((ROOT / "additional/presets.json").read_text())
    tested = 0
    for model in ("qwen", "glm"):
        for task in ("chair", "mme", "mmbench"):
            buf = io.StringIO()
            args = ["extra.sh", model, task, "--action", "commands"]
            with patch("sys.argv", args), contextlib.redirect_stdout(buf):
                main()
            cmd = shlex.split(buf.getvalue().splitlines()[-1])
            if cmd[:4] != ["bash", "extra.sh", model, task]:
                raise ValueError(cmd)
            for k, expected in presets[model][task].items():
                if k in ("lo", "hi"):
                    value = cmd[cmd.index("--layers") + (1 if k == "lo" else 2)]
                else:
                    value = cmd[cmd.index("--" + k.replace("_", "-")) + 1]
                if type(expected)(value) != expected:
                    raise ValueError(f"{model} {task} {k} got {value}, expected {expected}")
            tested += 1
    print("Verified", tested, "command expansions, including all six AIR defaults.")


if __name__ == "__main__":
    validate()
