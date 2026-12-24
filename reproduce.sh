#!/usr/bin/env bash
# Run from any directory. All relative data and model paths use the repo root.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
py="${PY:-python}"
mode="${1:-check}"
out="${2:-runs/${mode}-$(date +%Y%m%d-%H%M%S)-$$}"
case "$mode" in
    check)
        "$py" tools/replay.py
        "$py" -m additional.validate_commands
        ;;
    commands|verify|smoke)
        bash run.sh all --action "$mode" --out "$out/llava"
        for model in qwen glm; do
            bash extra.sh "$model" all --action "$mode" --out "$out/$model"
        done
        ;;
    run|score)
        if [[ $mode = score && ! -f additional/evidence/glm_chair_air.jsonl ]]; then
            echo "Raw predictions are local only. See docs/LOCAL.md or use bash reproduce.sh check." >&2
            exit 2
        fi
        bash run.sh all --action "$mode" --out "$out/llava"
        bash tables.sh "$mode" "$out/additional"
        printf 'LLaVA metrics  %s\nQwen and GLM  %s\n' "$out/llava/summary.json" "$out/additional/report/tables.md"
        ;;
    *)
        echo 'Usage: bash reproduce.sh {check|commands|verify|smoke|run|score} [output-directory]' >&2
        exit 2
        ;;
esac
