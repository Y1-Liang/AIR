#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .runtime.env ]];then source .runtime.env;fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
py="${PY:-python}"
task="$1"
base="$2"
out="$3"
shift 3
args=(--task wild --threshold 0.74 --ratio 0.32 --layers 26 31 --prefill bidirectional --persona user --include-last --batch 16)
methods=(air vanilla memvr vcd)
case "$task" in
    hallusion|vstar)
        args=(--task mmbench --threshold 0.85 --ratio 0.16 --layers 24 31 --prefill causal --persona human --batch 12)
        cap=1
        if [[ "$task" == vstar ]];then methods=(air vanilla memvr);fi;;
    mmhal|mmvet) cap=128;;
    amber|object) cap=64;methods=(vanilla air);;
    *) echo 'Expected hallusion, vstar, mmhal, mmvet, amber or object';exit 2;;
esac
"$py" -u generate.py "${args[@]}" --rows "$base/$task.jsonl" --images "$base" --tag "$task" --out "$out" --max-tokens "$cap" --methods "${methods[@]}" "$@"
