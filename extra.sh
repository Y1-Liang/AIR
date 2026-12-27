#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec "${PY:-python}" -u -m additional.experiment "$@"
