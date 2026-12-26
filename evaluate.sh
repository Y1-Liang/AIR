#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f .runtime.env ]]; then source ./.runtime.env; fi
py="${PY:-python}"
mode="${1:-check}"
out="${2:-runs/$mode}"
case "$mode" in
    check)
        "$py" -m additional.validate_commands
        ;;
    verify|smoke|commands)
        bash run.sh all --action "$mode" --out "$out/llava"
        for model in qwen glm; do
            bash extra.sh "$model" all --action "$mode" --out "$out/$model"
        done
        bash extra.sh qwen pope --action "$mode" --out "$out/qwen-pope"
        if [[ "$mode" == commands ]]; then
            "$py" appendix.py appendix --action commands --out "$out/appendix"
        fi
        ;;
    main|run|all)
        "$py" main_eval.py --out "$out/main"
        if [[ "$mode" == all ]]; then
            "$py" appendix.py appendix --main-dir "$out/main" --out "$out/appendix"
        fi
        ;;
    table6)
        for variant in full ot_only reduced_only; do
            bash run.sh chair --preset configs/llava_chair_p9.json \
                --methods air --control "$variant" --out "$out/$variant"
        done
        bash run.sh chair --preset configs/llava_chair_p9.json \
            --methods air --out "$out/air"
        ;;
    table8|table9|table10|appendix)
        "$py" appendix.py "$mode" --out "$out"
        ;;
    *)
        echo "Usage: bash evaluate.sh {check|verify|smoke|commands|main|table6|table8|table9|table10|appendix|all} [directory]" >&2
        exit 2
        ;;
esac
