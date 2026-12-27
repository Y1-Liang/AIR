#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f .runtime.env ]]; then source .runtime.env; fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false

py="${PY:-python}"
data="${1:?Usage: bash extended/table4.sh <prepared Wild root> <output directory>}"
out="${2:?Usage: bash extended/table4.sh <prepared Wild root> <output directory>}"
: "${MODEL:?Set MODEL to the LLaVA-1.5-7B HF checkpoint}"
: "${AIR_MODELS:?Set AIR_MODELS to the Qwen-VL-Chat and GLM-4V-9B model root}"

rows="$data/wild.jsonl"
if [[ ! -f "$rows" ]]; then
    echo "Missing prepared Wild questions: $rows" >&2
    exit 2
fi
mkdir -p "$out"

mkdir -p "$out/llava"
"$py" -u generate.py \
    --task wild \
    --rows "$rows" \
    --images "$data" \
    --tag wild \
    --layers 22 31 \
    --threshold 0.72 \
    --ratio 0.30 \
    --ot-tau 0.455 \
    --enhance 1.20 \
    --suppress 0.94 \
    --include-last \
    --prefill causal \
    --persona human \
    --max-tokens 256 \
    --batch 12 \
    --methods air vanilla \
    --out "$out/llava"
cp "$out/llava/wild_air.jsonl" "$out/llava_air.jsonl"
cp "$out/llava/wild_vanilla.jsonl" "$out/llava_vanilla.jsonl"

"$py" -u extended/table4.py qwen \
    --data "$data" \
    --out "$out" \
    --models-root "$AIR_MODELS"
"$py" -u extended/table4.py glm \
    --data "$data" \
    --out "$out" \
    --models-root "$AIR_MODELS"
