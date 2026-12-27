#!/usr/bin/env bash
# Generate paired predictions locally. Scoring is a separate step.
set -euo pipefail
cd "$(dirname "$0")/.."

table="${1:?Usage: bash extended/answers.sh <4|12|14|15|16|20|compare|all> <data root> [output root]}"
data="${2:?Specify the prepared extended data root}"
out="${3:-runs/answers}"

generate_pairs() {
    local task size mode
    case "$1" in
        4) bash extended/table4.sh "$data/open" "$out/table4";;
        12) bash extended/bench.sh hallusion "$data/objective" "$out/hallusion" --methods air vanilla;;
        14|15|16)
            case "$1" in
                14) task=mmhal;;
                15) task=mmvet;;
                16) task=wild;;
            esac
            bash extended/bench.sh "$task" "$data/open" "$out/$task" --methods air vanilla;;
        20)
            for size in 7B 13B; do
                for task in object hallusion; do
                    for mode in base sentinel; do
                        bash extended/table20.sh "$size" "$task" "$data" "$out/t20" "$mode"
                    done
                done
            done;;
        *) echo "Expected 4, 12, 14, 15, 16, 20, compare or all" >&2; exit 2;;
    esac
}

if [[ "$table" == compare ]]; then
    out="${3:-runs/comparison}"
    # The four-method tables use the same presets as the individual extended runs.
    for number in 12 14 15 16; do bash extended/run.sh "$number" "$data" "$out"; done
elif [[ "$table" == all ]]; then
    for number in 4 12 14 15 16 20; do generate_pairs "$number"; done
else
    generate_pairs "$table"
fi
