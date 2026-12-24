#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
exec "${PY:-python}" -u run.py "$@"
