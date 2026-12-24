#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
mode=${1:-score}
out="${2:-runs/tables-$(date +%Y%m%d-%H%M%S)-$$}"
if [[ "$mode" != score && "$mode" != run ]]; then
    echo "Usage: bash tables.sh {score|run} [output_directory]" >&2
    exit 2
fi
mkdir -p "$out"
for model in qwen glm; do
    bash extra.sh "$model" all --action "$mode" --out "$out/$model-air" --methods air
    bash extra.sh "$model" all --action "$mode" --out "$out/$model-refs" --preset additional/base.json --methods vanilla memvr visaug vcd
done
"${PY:-python}" -m additional.report "$mode" "$out"
