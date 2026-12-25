#!/usr/bin/env bash
# Only local checkpoints and prepared benchmark directories are used.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .runtime.env ]];then source .runtime.env;fi
size="$1"
task="$2"
root="$3"
out="$4"
mode="$5"
case "$size" in
  7B) model="$MODEL";;
  13B) model="${MODEL13:?set MODEL13 to the LLaVA-1.5-13B-HF checkpoint}";;
  *) exit 2;;
esac
case "$task" in
  hallusion) folder="$root/objective";;
  object|amber) folder="$root/amber";;
  *) exit 2;;
esac
args=(--model "$model")
case "$mode" in
  base) args+=(--methods vanilla);;
  sentinel) args+=(--adapter "$root/sentinel/LLaVA-v1.5-${size}-SENTINEL" --methods vanilla air);;
  *) exit 2;;
esac
if [[ "$size" == 13B ]];then
  batch=8
  if [[ "$task" == amber && "$mode" == sentinel ]];then batch=24;fi
  args+=(--layers 34 39 --batch "$batch")
fi
if [[ -n "${AIR_BATCH:-}" ]];then args+=(--batch "$AIR_BATCH");fi
bash extended/bench.sh "$task" "$folder" "$out/${size}_${mode}_$task" "${args[@]}"
