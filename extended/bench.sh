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
    hallusion)
        args=(--task mmbench --layers 5 16 --threshold 0.59 --ratio 0.75 --ot-tau 0.49
              --memvr-layers 8 23 --memvr-threshold 0.7
              --enhance 1.75 --suppress 0.79 --prefill causal --include-last --persona human --batch 12)
        cap=1;;
    hallusion20|vstar)
        args=(--task mmbench --threshold 0.85 --ratio 0.16 --layers 24 31 --prefill causal --persona human --batch 12)
        cap=1
        if [[ "$task" == vstar ]]; then methods=(air vanilla memvr); else task=hallusion; fi;;
    mmhal)
        args=(--task wild --layers 12 26 --threshold 0.66 --ratio 0.34 --ot-tau 0.47
              --memvr-layers 12 27 --memvr-threshold 0.64
              --enhance 1.38 --suppress 0.88 --prefill causal --include-last --persona user --batch 16)
        cap=128;;
    mmvet)
        args=(--task wild --layers 22 31 --threshold 0.68 --ratio 0.39 --ot-tau 0.48
              --memvr-layers 22 31 --memvr-threshold 0.72
              --enhance 1.3 --suppress 0.91 --prefill causal --include-last --persona user --batch 16)
        cap=128;;
    wild)
        args=(--task wild --layers 18 29 --threshold 0.74 --ratio 0.2 --ot-tau 0.45
              --memvr-layers 18 29 --memvr-threshold 0.74
              --enhance 1.15 --suppress 0.95 --prefill causal --include-last --persona human --batch 12)
        cap=256;;
    amber|object) cap=64;methods=(vanilla air);;
    *) echo 'Expected hallusion, vstar, mmhal, mmvet, wild, amber or object';exit 2;;
esac
# A paired or adapter run supplies its own method list.
method_args=(--methods "${methods[@]}")
for arg in "$@"; do
    if [[ "$arg" == --methods ]]; then method_args=(); break; fi
done
"$py" -u generate.py "${args[@]}" --rows "$base/$task.jsonl" --images "$base" --tag "$task" --out "$out" --max-tokens "$cap" "${method_args[@]}" "$@"
